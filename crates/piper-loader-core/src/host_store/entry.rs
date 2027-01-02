//! Public and internal entry descriptors, normalized field backing,
//! configuration, and accounting types for [`super::HostStore`].

use std::sync::Arc;

use crate::error::{LoaderError, Result};
use crate::host_memory::resolve_default_ram_budgets;
use crate::safetensors::{FileFingerprint, FileTensor, SliceLayout};

pub const DEFAULT_CHUNK_BYTES: usize = 256 * 1024 * 1024;

/// Opaque ID for a read-only weight or packed record entry in `HostStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntryId(pub u64);

/// One contiguous byte span within a registered `HostStore` weight entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntrySpan {
    pub entry_id: EntryId,
    pub source_offset: usize,
    pub destination_offset: usize,
    pub size_bytes: usize,
}

/// Public alias kept for Wave-1 FFI compatibility (`src/mailbox.rs` and `lib.rs`).
pub type WeightSpan = EntrySpan;

/// One source field inside a contiguous 1-DMA packed record.
#[derive(Debug, Clone)]
pub enum PackedFieldSource {
    File {
        fingerprint: Arc<FileFingerprint>,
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
        fingerprint: Arc<FileFingerprint>,
        layout: SliceLayout,
        nbytes: usize,
    },
    Memory(Arc<Vec<u8>>),
    PackedRecord {
        record_stride_bytes: usize,
        fields: Vec<PackedField>,
    },
}

impl EntryBacking {
    #[must_use]
    pub fn nbytes(&self) -> usize {
        match self {
            Self::File { nbytes, .. } => *nbytes,
            Self::Memory(bytes) => bytes.len(),
            Self::PackedRecord {
                record_stride_bytes,
                ..
            } => *record_stride_bytes,
        }
    }
}

type FileIdentityTuple = (u64, u64, u64, i128);

/// Canonical OS-identity key for atomic [`FileTensor`] deduplication in `RamCache`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct FileTensorKey(Box<[(FileIdentityTuple, SliceLayout, u64)]>);

impl FileTensorKey {
    pub(super) fn from_tensor(tensor: &FileTensor) -> Self {
        Self(
            tensor
                .segments
                .iter()
                .map(|seg| {
                    let fp = &seg.fingerprint;
                    (
                        (
                            fp.identity_high,
                            fp.identity_low,
                            fp.size_bytes,
                            fp.modified_nanoseconds,
                        ),
                        seg.layout.clone(),
                        seg.nbytes,
                    )
                })
                .collect(),
        )
    }
}

/// Normalized source for one disjoint field inside a [`RegisteredEntry`].
#[derive(Clone)]
pub(super) enum FieldSource {
    File {
        fingerprint: Arc<FileFingerprint>,
        layout: SliceLayout,
        nbytes: usize,
    },
    Memory(Arc<[u8]>),
}

impl FieldSource {
    #[inline]
    pub(super) fn nbytes(&self) -> usize {
        match self {
            Self::File { nbytes, .. } => *nbytes,
            Self::Memory(bytes) => bytes.len(),
        }
    }
}

/// One validated, non-empty, sorted disjoint field inside a [`RegisteredEntry`].
#[derive(Clone)]
pub(super) struct EntryField {
    pub(super) offset: usize,
    pub(super) source: FieldSource,
}

/// Step-1 (`frequency <= 1`) host RAM placement hint for a registered entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum PlacementHint {
    #[default]
    Pinned,
    Pageable,
    DiskAdaptive,
    DiskRolling,
}

impl PlacementHint {
    #[inline]
    pub(super) const fn admission_for(self, frequency: u8) -> Self {
        match self {
            Self::DiskRolling => Self::DiskRolling,
            _ if frequency > 1 => Self::Pinned,
            hint => hint,
        }
    }

    #[inline]
    pub(super) const fn is_disk(self) -> bool {
        matches!(self, Self::DiskAdaptive | Self::DiskRolling)
    }
}

fn arc_vec_to_slice(bytes: Arc<Vec<u8>>) -> Arc<[u8]> {
    match Arc::try_unwrap(bytes) {
        Ok(vec) => Arc::from(vec),
        Err(shared) => Arc::from(shared.as_slice()),
    }
}

/// Immutable, validated, normalized entry backing storing sorted disjoint [`EntryField`]s (`O(1)` clone).
#[derive(Clone)]
pub(super) struct RegisteredEntry {
    total_bytes: usize,
    tight_cover: bool,
    has_file: bool,
    single_full_file: bool,
    fields: Arc<[EntryField]>,
}

impl RegisteredEntry {
    pub(super) fn from_backing(backing: EntryBacking) -> Result<Self> {
        let total_bytes = backing.nbytes();
        if total_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "entry byte size ({total_bytes}) exceeds isize::MAX"
            )));
        }
        match backing {
            EntryBacking::File {
                fingerprint,
                layout,
                nbytes,
            } => {
                let fields: Arc<[EntryField]> = if nbytes == 0 {
                    Arc::from([])
                } else {
                    Arc::from([EntryField {
                        offset: 0,
                        source: FieldSource::File {
                            fingerprint,
                            layout,
                            nbytes,
                        },
                    }])
                };
                Ok(Self {
                    total_bytes: nbytes,
                    tight_cover: true,
                    has_file: true,
                    single_full_file: !fields.is_empty(),
                    fields,
                })
            }
            EntryBacking::Memory(bytes) => {
                let shared = arc_vec_to_slice(bytes);
                let fields: Arc<[EntryField]> = if shared.is_empty() {
                    Arc::from([])
                } else {
                    Arc::from([EntryField {
                        offset: 0,
                        source: FieldSource::Memory(shared),
                    }])
                };
                Ok(Self {
                    total_bytes,
                    tight_cover: true,
                    has_file: false,
                    single_full_file: false,
                    fields,
                })
            }
            EntryBacking::PackedRecord {
                record_stride_bytes,
                fields,
            } => Self::from_packed(record_stride_bytes, fields),
        }
    }

    pub(super) fn from_file_tensor(tensor: &FileTensor) -> Result<Self> {
        let total_bytes = usize::try_from(tensor.nbytes)
            .ok()
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                LoaderError::InvalidArgument("file tensor nbytes exceeds isize::MAX".into())
            })?;
        if tensor.segments.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "empty FileTensor segments".into(),
            ));
        }
        let mut fields = Vec::with_capacity(tensor.segments.len());
        let mut cursor = 0usize;
        for seg in tensor.segments.as_ref() {
            let nbytes = usize::try_from(seg.nbytes).map_err(|_| {
                LoaderError::InvalidArgument("file tensor nbytes exceeds addressable memory".into())
            })?;
            let next = cursor.checked_add(nbytes).ok_or_else(|| {
                LoaderError::InvalidArgument("file tensor segment offset overflowed".into())
            })?;
            if next > total_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "segment byte sum ({next}) exceeds tensor nbytes ({total_bytes})"
                )));
            }
            if nbytes > 0 {
                fields.push(EntryField {
                    offset: cursor,
                    source: FieldSource::File {
                        fingerprint: Arc::clone(&seg.fingerprint),
                        layout: seg.layout.clone(),
                        nbytes,
                    },
                });
            }
            cursor = next;
        }
        if cursor != total_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "segment byte sum ({cursor}) != tensor nbytes ({total_bytes})"
            )));
        }
        Ok(Self {
            total_bytes,
            tight_cover: true,
            has_file: true,
            single_full_file: fields.len() == 1,
            fields: Arc::from(fields),
        })
    }

    fn from_packed(record_stride_bytes: usize, raw_fields: Vec<PackedField>) -> Result<Self> {
        let mut normalized = Vec::with_capacity(raw_fields.len());
        let mut has_file = false;
        for field in raw_fields {
            let end = field
                .record_offset
                .checked_add(field.nbytes)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("packed field offset + nbytes overflowed".into())
                })?;
            if end > record_stride_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "packed field range [{}..{end}) exceeds record_stride_bytes {record_stride_bytes}",
                    field.record_offset
                )));
            }
            let source = match field.source {
                PackedFieldSource::File {
                    fingerprint,
                    layout,
                    nbytes,
                } => {
                    has_file = true;
                    FieldSource::File {
                        fingerprint,
                        layout,
                        nbytes,
                    }
                }
                PackedFieldSource::Memory(bytes) => FieldSource::Memory(arc_vec_to_slice(bytes)),
            };
            let actual = source.nbytes();
            if actual > field.nbytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "packed field {actual}B exceeds field {}B",
                    field.nbytes
                )));
            }
            if actual > 0 {
                normalized.push(EntryField {
                    offset: field.record_offset,
                    source,
                });
            }
        }
        normalized.sort_unstable_by_key(|field| field.offset);
        let (mut previous_end, mut covered_bytes) = (0usize, 0usize);
        for field in &normalized {
            if field.offset < previous_end {
                return Err(LoaderError::InvalidArgument(format!(
                    "overlapping destination ranges in packed record fields: [..{previous_end}) and [{}..{})",
                    field.offset,
                    field.offset + field.source.nbytes()
                )));
            }
            let size = field.source.nbytes();
            previous_end = field.offset + size;
            covered_bytes += size;
        }
        Ok(Self {
            total_bytes: record_stride_bytes,
            tight_cover: covered_bytes == record_stride_bytes,
            has_file,
            single_full_file: false,
            fields: Arc::from(normalized),
        })
    }

    #[inline]
    pub(super) const fn nbytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub(super) const fn tight_cover(&self) -> bool {
        self.tight_cover
    }

    #[inline]
    pub(super) const fn has_file_backing(&self) -> bool {
        self.has_file
    }

    #[inline]
    pub(super) const fn is_single_full_file(&self) -> bool {
        self.single_full_file
    }

    #[inline]
    pub(super) fn fields(&self) -> &[EntryField] {
        &self.fields
    }

    #[inline]
    pub(super) fn get_single_memory(&self) -> Option<&Arc<[u8]>> {
        if !self.tight_cover {
            return None;
        }
        match self.fields.as_ref() {
            [
                EntryField {
                    offset: 0,
                    source: FieldSource::Memory(bytes),
                },
            ] if bytes.len() == self.total_bytes => Some(bytes),
            _ => None,
        }
    }
}

/// Configuration for `HostStore`.
#[derive(Debug, Clone)]
pub struct HostStoreConfig {
    pub max_pinned_bytes: usize,
    pub max_pageable_bytes: usize,
    pub chunk_bytes: usize,
    pub direct_io: bool,
}

impl Default for HostStoreConfig {
    fn default() -> Self {
        let (pinned, pageable) = resolve_default_ram_budgets();
        Self {
            max_pinned_bytes: pinned,
            max_pageable_bytes: pageable,
            chunk_bytes: DEFAULT_CHUNK_BYTES,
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
    pub max_pinned_bytes: usize,
    pub max_pageable_bytes: usize,
    pub num_pinned_entries: usize,
    pub num_pageable_entries: usize,
    pub pinned_hits: u64,
    pub pageable_hits: u64,
    pub disk_reads: u64,
    pub promotions: u64,
    pub demotions: u64,
}
