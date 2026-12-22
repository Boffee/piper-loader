//! Public and internal entry descriptors, packed-record validation,
//! configuration, and accounting types for [`super::HostStore`].

use std::sync::Arc;

use crate::direct_io::check_disjoint_ranges;
use crate::error::{LoaderError, Result};
use crate::host_memory::default_ram_budgets;
use crate::safetensors::{FileFingerprint, SliceLayout};

pub const DEFAULT_CHUNK_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_NUM_IO_BUFFERS: usize = 4;
pub const DEFAULT_IO_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Opaque ID for a weight, packed record, or mutable state entry in `HostStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntryId(pub u64);

/// One ranged read target for [`super::HostStore::read_cpu_ranges`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CpuReadRange {
    pub(super) id: EntryId,
    pub(super) src_offset: usize,
    pub(super) dst_offset: usize,
    pub(super) len: usize,
}

/// One source field inside a contiguous 1-DMA packed record.
#[derive(Debug, Clone)]
pub enum PackedFieldSource {
    File {
        fp: Arc<FileFingerprint>,
        layout: SliceLayout,
        nbytes: usize,
    },
    Memory(Arc<Vec<u8>>),
}

/// Field placement inside a packed record buffer.
#[derive(Debug, Clone)]
pub struct PackedField {
    pub record_offset: usize,
    pub nbytes: usize,
    pub source: PackedFieldSource,
}

/// Backing storage descriptor for a registered `HostStore` entry.
#[derive(Debug, Clone)]
pub enum EntryBacking {
    File {
        fp: Arc<FileFingerprint>,
        layout: SliceLayout,
        nbytes: usize,
    },
    Memory(Arc<Vec<u8>>),
    PackedRecord {
        record_stride_bytes: usize,
        fields: Vec<PackedField>,
    },
    /// Mutable, non-discardable runtime state stored exclusively in host RAM.
    State {
        nbytes: usize,
    },
}

impl EntryBacking {
    #[must_use]
    pub fn nbytes(&self) -> usize {
        match self {
            Self::File { nbytes, .. } | Self::State { nbytes } => *nbytes,
            Self::Memory(v) => v.len(),
            Self::PackedRecord {
                record_stride_bytes,
                ..
            } => *record_stride_bytes,
        }
    }

    #[must_use]
    pub const fn is_state(&self) -> bool {
        matches!(self, Self::State { .. })
    }

    #[must_use]
    pub const fn is_discardable(&self) -> bool {
        !self.is_state()
    }
}

/// Validated registry entry storing precomputed packed-record tightness and
/// decaying 3-bit access frequency (`0..=7`, agnostic to `pinned`, `pageable`, or Disk).
#[derive(Clone)]
pub(super) struct RegisteredEntry {
    pub(super) backing: EntryBacking,
    pub(super) packed_full_tight_cover: bool,
    pub(super) freq: u8,
    /// Owning `HostStateMap` reservation ID (`0` for weights and standalone state entries).
    pub(super) state_owner: u64,
}

impl RegisteredEntry {
    pub(super) fn validate(backing: EntryBacking) -> Result<Self> {
        if backing.is_state() {
            return Err(LoaderError::InvalidArgument(
                "State entries must be created via HostStateMap".into(),
            ));
        }
        let nbytes = backing.nbytes();
        if nbytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "entry byte size ({nbytes}) exceeds isize::MAX"
            )));
        }
        let packed_full_tight_cover = match &backing {
            EntryBacking::PackedRecord {
                record_stride_bytes,
                fields,
            } => validate_packed_fields(*record_stride_bytes, fields)?,
            EntryBacking::File { .. } | EntryBacking::Memory(_) | EntryBacking::State { .. } => {
                false
            }
        };
        Ok(Self {
            backing,
            packed_full_tight_cover,
            freq: 0,
            state_owner: 0,
        })
    }

    pub(super) fn new_state(nbytes: usize, freq: u8, state_owner: u64) -> Self {
        Self {
            backing: EntryBacking::State { nbytes },
            packed_full_tight_cover: false,
            freq,
            state_owner,
        }
    }

    #[must_use]
    pub(super) fn nbytes(&self) -> usize {
        self.backing.nbytes()
    }

    #[must_use]
    pub(super) const fn is_state(&self) -> bool {
        self.backing.is_state()
    }

    #[must_use]
    pub(super) const fn is_discardable(&self) -> bool {
        self.backing.is_discardable()
    }
}

/// Configuration for `HostStore`.
#[derive(Debug, Clone)]
pub struct HostStoreConfig {
    pub max_pinned_bytes: usize,
    pub max_pageable_bytes: usize,
    pub chunk_bytes: usize,
    pub num_io_buffers: usize,
    pub io_buffer_bytes: usize,
    pub direct_io: bool,
}

impl Default for HostStoreConfig {
    fn default() -> Self {
        let (pinned, pageable) = default_ram_budgets();
        Self {
            max_pinned_bytes: pinned,
            max_pageable_bytes: pageable,
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            num_io_buffers: DEFAULT_NUM_IO_BUFFERS,
            io_buffer_bytes: DEFAULT_IO_BUFFER_BYTES,
            direct_io: true,
        }
    }
}

/// Snapshot of `HostStore` accounting and cache hits.
#[derive(Debug, Clone, Default)]
pub struct HostStoreStats {
    pub pinned_used_bytes: usize,
    pub pinned_reserved_bytes: usize,
    pub pageable_used_bytes: usize,
    pub pageable_reserved_bytes: usize,
    pub state_used_bytes: usize,
    pub io_buffer_reserved_bytes: usize,
    pub max_pinned_bytes: usize,
    pub max_pageable_bytes: usize,
    pub num_pinned_entries: usize,
    pub num_pageable_entries: usize,
    pub num_state_entries: usize,
    pub pinned_hits: u64,
    pub pageable_hits: u64,
    pub disk_reads: u64,
    pub promotions: u64,
    pub demotions: u64,
}

pub(super) fn packed_field_actual_len(field: &PackedField) -> usize {
    match &field.source {
        PackedFieldSource::File { nbytes, .. } => *nbytes,
        PackedFieldSource::Memory(src) => src.len(),
    }
}

/// Validate all `PackedField` ranges against `record_stride_bytes` and reject overlaps.
/// Returns `true` iff sorted disjoint fields tightly cover `[0..record_stride_bytes)` with no gaps.
fn validate_packed_fields(record_stride_bytes: usize, fields: &[PackedField]) -> Result<bool> {
    let (mut prev_end, mut sorted_disjoint, mut full_tight_cover) = (0usize, true, true);
    for f in fields {
        let end = f.record_offset.checked_add(f.nbytes).ok_or_else(|| {
            LoaderError::InvalidArgument("packed field offset + nbytes overflowed".into())
        })?;
        if end > record_stride_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "packed field range [{}..{end}) exceeds record_stride_bytes {record_stride_bytes}",
                f.record_offset
            )));
        }
        let actual = packed_field_actual_len(f);
        if actual > f.nbytes {
            return Err(LoaderError::InvalidArgument(format!(
                "packed field {actual}B exceeds field {}B",
                f.nbytes
            )));
        }
        if f.record_offset < prev_end {
            sorted_disjoint = false;
        }
        full_tight_cover &= f.record_offset == prev_end && actual == f.nbytes;
        prev_end = prev_end.max(end);
    }
    full_tight_cover &= sorted_disjoint && prev_end == record_stride_bytes;
    if !sorted_disjoint {
        let mut ranges: Vec<(usize, usize)> = fields
            .iter()
            .filter_map(|f| {
                let actual = packed_field_actual_len(f);
                (actual > 0).then_some((f.record_offset, f.record_offset + actual))
            })
            .collect();
        check_disjoint_ranges(&mut ranges, "packed record fields")?;
    }
    Ok(full_tight_cover)
}
