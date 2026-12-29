//! Compile-time GPU-API-free CPU ranged reader, backing lowering, and parallel
//! host-to-host memcpy over [`RamCache`] and [`DirectFileReader`].
//!
//! No function in this module takes `&dyn GpuRuntime`, structurally guaranteeing
//! zero CUDA/HIP runtime calls when invoked inside `MailboxStager` worker threads.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

use super::entry::{
    CpuReadRange, EntryBacking, EntryId, PackedFieldSource, RegisteredEntry, get_packed_field_bytes,
};
use super::ram_cache::{EntryReadLease, RamCache, RamTier};
use crate::direct_io::{DirectFileReader, validate_disjoint_ranges};
use crate::error::{LoaderError, Result};
use crate::io_pool::{IoPool, SendMutPointer};
use crate::safetensors::{FileFingerprint, SliceLayout};

/// Minimum total host-to-host byte count before splitting host copy work across `IoPool`.
const PARALLEL_COPY_THRESHOLD: usize = 512 * 1024;
/// Per-task span size when parallelizing large RAM copies across `IoPool` workers.
const PARALLEL_COPY_SPAN_BYTES: usize = 256 * 1024;

#[derive(Clone, Copy)]
struct SendConstPointer(*const u8);

// SAFETY: `SendConstPointer` is only used inside `copy_spans_parallel`, where every source
// pointer is kept live and immutable for the entire duration of `IoPool::run_parallel`
// by live `EntryReadLease`s or cloned `Arc<Vec<u8>>` backings on the caller stack.
unsafe impl Send for SendConstPointer {}
// SAFETY: Same lifetime and immutability invariant as `Send` above.
unsafe impl Sync for SendConstPointer {}

#[derive(Clone, Copy)]
struct HostCopySpan {
    source: SendConstPointer,
    destination_offset: usize,
    size_bytes: usize,
}

/// Copy strictly disjoint source spans into `destination`, parallelizing across `IoPool` when
/// total copy bytes exceed `PARALLEL_COPY_THRESHOLD`.
///
/// # Safety
/// - Every `HostCopySpan` must have `source` readable for `size_bytes` bytes and live/immutable
///   for the full duration of this call.
/// - Every `[destination_offset .. destination_offset + size_bytes)` must lie within `destination`
///   and be pairwise disjoint.
unsafe fn copy_spans_parallel(destination: &mut [u8], spans: &[HostCopySpan]) -> Result<()> {
    if spans.is_empty() {
        return Ok(());
    }
    let total_bytes: usize = spans.iter().map(|span| span.size_bytes).sum();
    if total_bytes < PARALLEL_COPY_THRESHOLD || IoPool::get_global().num_workers() <= 1 {
        for span in spans {
            // SAFETY: Caller guarantees valid readable `span.source`, in-bounds non-overlapping
            // `destination`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    span.source.0,
                    destination.as_mut_ptr().add(span.destination_offset),
                    span.size_bytes,
                );
            }
        }
        return Ok(());
    }

    let mut split_spans: Vec<HostCopySpan> =
        Vec::with_capacity(spans.len() + total_bytes.div_ceil(PARALLEL_COPY_SPAN_BYTES));
    for span in spans {
        let mut offset = 0usize;
        while offset < span.size_bytes {
            let take = (span.size_bytes - offset).min(PARALLEL_COPY_SPAN_BYTES);
            split_spans.push(HostCopySpan {
                // SAFETY: `offset + take <= span.size_bytes`, staying within the valid source span.
                source: SendConstPointer(unsafe { span.source.0.add(offset) }),
                destination_offset: span.destination_offset + offset,
                size_bytes: take,
            });
            offset += take;
        }
    }
    let destination_base = SendMutPointer(destination.as_mut_ptr());
    IoPool::get_global().run_parallel(split_spans.len(), 1, |index, _scratch| {
        let base = destination_base;
        let part = split_spans[index];
        // SAFETY: `part.source` is valid and immutable until `run_parallel` joins all workers;
        // every part's `[part.destination_offset .. part.destination_offset + part.size_bytes)`
        // is strictly disjoint and in bounds.
        unsafe {
            std::ptr::copy_nonoverlapping(
                part.source.0,
                base.0.add(part.destination_offset),
                part.size_bytes,
            );
        }
        Ok(())
    })
}

/// Cache interaction mode for [`read_ranges_gpu_api_free`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CpuReadMode {
    /// Pure CPU read (`HostStore::read_cpu_region`): reads cached hits without modifying
    /// stats, frequency, LRU, or admitting misses.
    ReadOnly,
    /// GPU target staging (`run_gpu_targets`): counts stats on hits/misses;
    /// caller runs `admit_or_promote_batch` right after with pinned chunk allocation allowed.
    CountStatsOnly,
    /// `MailboxStager` worker thread (`read_cpu_ranges`): counts stats, updates frequency
    /// and LRU on hits/misses, and admits qualifying misses (full or segmented head reads)
    /// using existing pinned chunks or pageable RAM with zero GPU API calls.
    WorkerCache,
}

pub(super) fn read_backing_range_with(
    reader: &DirectFileReader,
    registered: &RegisteredEntry,
    source_offset: usize,
    destination: &mut [u8],
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(LoaderError::State("transfer cancelled".into()));
    }
    let (mut host_copies, mut file_reads) = (Vec::new(), Vec::new());
    lower_backing_range(
        registered,
        source_offset,
        destination,
        0,
        destination.len(),
        &mut host_copies,
        &mut file_reads,
    )?;
    // SAFETY: `registered` outlives `copy_spans_parallel`; spans were validated disjoint at
    // registration.
    unsafe { copy_spans_parallel(destination, &host_copies)? };
    if !file_reads.is_empty() {
        reader.read_scatter_ranges(destination, &file_reads, cancel)?;
    }
    Ok(())
}

struct PartialAdmit {
    id: EntryId,
    registered: RegisteredEntry,
    slices: Vec<(usize, usize, usize)>,
}

enum PartialAdmitPayload {
    Memory(Arc<Vec<u8>>),
    Owned(Vec<u8>),
}

impl PartialAdmitPayload {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Memory(bytes) => bytes,
            Self::Owned(bytes) => bytes,
        }
    }
}

fn read_partial_admits(
    reader: &DirectFileReader,
    destination: &mut [u8],
    partial_admits: Vec<PartialAdmit>,
) -> Result<Vec<(EntryId, PartialAdmitPayload)>> {
    let mut admitted_partials: Vec<(EntryId, PartialAdmitPayload)> =
        Vec::with_capacity(partial_admits.len());
    for partial in partial_admits {
        if let EntryBacking::Memory(bytes) = &partial.registered.backing {
            for &(source_offset, destination_offset, size_bytes) in &partial.slices {
                destination[destination_offset..destination_offset + size_bytes]
                    .copy_from_slice(&bytes[source_offset..source_offset + size_bytes]);
            }
            admitted_partials.push((partial.id, PartialAdmitPayload::Memory(Arc::clone(bytes))));
            continue;
        }
        #[allow(clippy::slow_vector_initialization)]
        let mut full = Vec::new();
        if full.try_reserve_exact(partial.registered.nbytes()).is_ok() {
            full.resize(partial.registered.nbytes(), 0);
            read_backing_range_with(reader, &partial.registered, 0, &mut full, None)?;
            for &(source_offset, destination_offset, size_bytes) in &partial.slices {
                destination[destination_offset..destination_offset + size_bytes]
                    .copy_from_slice(&full[source_offset..source_offset + size_bytes]);
            }
            admitted_partials.push((partial.id, PartialAdmitPayload::Owned(full)));
        } else {
            for &(source_offset, destination_offset, size_bytes) in &partial.slices {
                read_backing_range_with(
                    reader,
                    &partial.registered,
                    source_offset,
                    &mut destination[destination_offset..destination_offset + size_bytes],
                    None,
                )?;
            }
        }
    }
    Ok(admitted_partials)
}

/// Hit/miss breakdown observed during one [`read_ranges_gpu_api_free`] call.
#[derive(Clone, Copy, Default)]
pub(super) struct CpuReadStats {
    pub(super) pinned_hits: u64,
    pub(super) pageable_hits: u64,
    pub(super) disk_reads: u64,
}

/// Compile-time GPU-API-free ranged reader over `RamCache` (Pinned/Pageable) + `DirectFileReader`.
///
/// Never takes `&dyn GpuRuntime`, structurally guaranteeing zero CUDA/HIP runtime calls when
/// invoked inside `MailboxStager` or `HostPrefetch` worker threads.
pub(super) fn read_ranges_gpu_api_free(
    cache: &Mutex<RamCache>,
    reader: &DirectFileReader,
    destination: &mut [u8],
    targets: &[CpuReadRange],
    mode: CpuReadMode,
    cancel: Option<&AtomicBool>,
) -> Result<CpuReadStats> {
    if targets.is_empty() {
        return Ok(CpuReadStats::default());
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(LoaderError::State("transfer cancelled".into()));
    }

    let count_stats = mode != CpuReadMode::ReadOnly;
    let update_cache = mode == CpuReadMode::WorkerCache;

    let mut leases: Vec<EntryReadLease<'_>> = Vec::new();
    let mut host_copies: Vec<HostCopySpan> = Vec::new();
    let mut misses: Vec<(EntryId, RegisteredEntry, usize, usize, usize, bool)> = Vec::new();
    let mut partial_admits: Vec<PartialAdmit> = Vec::new();
    let mut destination_ranges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    let (mut add_pinned_hits, mut add_pageable_hits) = (0u64, 0u64);

    {
        let mut guard = cache.lock();
        for &target in targets {
            let entry_bytes = guard.get_entry_bytes(target.id)?;
            let source_end = target
                .source_offset
                .checked_add(target.size_bytes)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("source offset + length overflowed".into())
                })?;
            if source_end > entry_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "source slice [{}..{source_end}) exceeds entry length {entry_bytes}B",
                    target.source_offset
                )));
            }
            let destination_end = target
                .destination_offset
                .checked_add(target.size_bytes)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("destination offset + length overflowed".into())
                })?;
            if destination_end > destination.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "destination slice [{}..{destination_end}) exceeds buffer length {} (read {}B)",
                    target.destination_offset,
                    destination.len(),
                    target.size_bytes,
                )));
            }
            if target.size_bytes == 0 {
                continue;
            }
            destination_ranges.push((target.destination_offset, destination_end));
            // Count frequency and cache hits once per logical entry (`source_offset == 0`),
            // matching `RamCache::lookup_mailbox_read` on CUDA zero-copy paths.
            let is_logical_head = target.source_offset == 0;
            if count_stats && is_logical_head {
                guard.record_access(target.id, entry_bytes);
            }
            if let Some((tier, pointer)) = guard.lookup_any_cached(target.id, update_cache) {
                if is_logical_head {
                    match tier {
                        RamTier::Pinned => add_pinned_hits += 1,
                        RamTier::Pageable => add_pageable_hits += 1,
                    }
                }
                leases.reserve(1);
                host_copies.reserve(1);
                leases.push(EntryReadLease::acquire(cache, &mut guard, target.id));
                // SAFETY: `target.source_offset + target.size_bytes <= entry_bytes` was checked
                // above and `pointer` points to a live cached span of `entry_bytes` bytes leased by
                // `EntryReadLease`.
                let source = SendConstPointer(unsafe { pointer.add(target.source_offset) });
                host_copies.push(HostCopySpan {
                    source,
                    destination_offset: target.destination_offset,
                    size_bytes: target.size_bytes,
                });
            } else if let Some(partial) = partial_admits
                .iter_mut()
                .find(|candidate| candidate.id == target.id)
            {
                partial.slices.push((
                    target.source_offset,
                    target.destination_offset,
                    target.size_bytes,
                ));
            } else {
                let is_full = target.source_offset == 0 && target.size_bytes == entry_bytes;
                let registered = guard.get_backing(target.id)?;
                if update_cache
                    && !is_full
                    && target.source_offset == 0
                    && guard.should_admit_miss(target.id, entry_bytes, false, false)?
                {
                    partial_admits.push(PartialAdmit {
                        id: target.id,
                        registered,
                        slices: vec![(0, target.destination_offset, target.size_bytes)],
                    });
                } else {
                    misses.push((
                        target.id,
                        registered,
                        target.source_offset,
                        target.destination_offset,
                        target.size_bytes,
                        is_full,
                    ));
                }
            }
        }
    }

    validate_disjoint_ranges(&mut destination_ranges, "read_cpu_ranges")?;

    let mut file_reads: Vec<FileReadRange<'_>> = Vec::new();
    for (_, registered, source_offset, destination_offset, size_bytes, _) in &misses {
        lower_backing_range(
            registered,
            *source_offset,
            destination,
            *destination_offset,
            *size_bytes,
            &mut host_copies,
            &mut file_reads,
        )?;
    }

    if !host_copies.is_empty() {
        // SAFETY: Every `HostCopySpan` is backed either by a live `EntryReadLease` in `leases` or
        // an owned `Arc<Vec<u8>>` in `misses`, and `validate_disjoint_ranges` +
        // `validate_packed_fields` guarantee all destination ranges are in-bounds and pairwise
        // disjoint.
        unsafe { copy_spans_parallel(destination, &host_copies)? };
    }
    let no_misses = misses.is_empty() && partial_admits.is_empty();
    if !leases.is_empty() {
        let mut guard = cache.lock();
        for lease in leases {
            lease.release_locked(&mut guard);
        }
        if count_stats && no_misses && (add_pinned_hits > 0 || add_pageable_hits > 0) {
            guard.record_stats(add_pinned_hits, add_pageable_hits, 0);
        }
    }

    if no_misses {
        return Ok(CpuReadStats {
            pinned_hits: add_pinned_hits,
            pageable_hits: add_pageable_hits,
            disk_reads: 0,
        });
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(LoaderError::State("transfer cancelled".into()));
    }
    let num_misses = (misses.len() + partial_admits.len()) as u64;
    if !file_reads.is_empty() {
        reader.read_scatter_ranges(destination, &file_reads, cancel)?;
    }
    let admitted_partials = read_partial_admits(reader, destination, partial_admits)?;
    let retired = {
        let mut guard = cache.lock();
        if count_stats {
            guard.record_stats(add_pinned_hits, add_pageable_hits, num_misses);
        }
        if update_cache {
            let mut admit_entries: Vec<(EntryId, &[u8])> = misses
                .iter()
                .filter(|(_, _, _, _, _, is_full)| *is_full)
                .map(|&(id, _, _, destination_offset, size_bytes, _)| {
                    (
                        id,
                        &destination[destination_offset..destination_offset + size_bytes],
                    )
                })
                .collect();
            for (id, payload) in &admitted_partials {
                admit_entries.push((*id, payload.as_slice()));
            }
            guard.admit_from_worker(&admit_entries);
            guard.take_retired_pageable()
        } else {
            Vec::new()
        }
    };
    drop(retired);
    Ok(CpuReadStats {
        pinned_hits: add_pinned_hits,
        pageable_hits: add_pageable_hits,
        disk_reads: num_misses,
    })
}

type FileReadRange<'a> = (
    &'a FileFingerprint,
    &'a SliceLayout,
    usize,
    usize,
    usize,
    bool,
);

/// Lower logical byte range `[source_offset..source_offset + size_bytes)` of `registered` into
/// `host_copies` and `file_reads` targeting `destination[destination_offset..destination_offset + size_bytes]`,
/// zeroing uncovered `PackedRecord` padding.
fn lower_backing_range<'a>(
    registered: &'a RegisteredEntry,
    source_offset: usize,
    destination: &mut [u8],
    destination_offset: usize,
    size_bytes: usize,
    host_copies: &mut Vec<HostCopySpan>,
    file_reads: &mut Vec<FileReadRange<'a>>,
) -> Result<()> {
    let source_end = source_offset
        .checked_add(size_bytes)
        .ok_or_else(|| LoaderError::InvalidArgument("backing source offset overflowed".into()))?;
    if source_end > registered.nbytes() {
        return Err(LoaderError::InvalidArgument(format!(
            "source slice [{source_offset}..{source_end}) exceeds backing length {}",
            registered.nbytes()
        )));
    }
    let destination_end = destination_offset.checked_add(size_bytes).ok_or_else(|| {
        LoaderError::InvalidArgument("backing destination offset overflowed".into())
    })?;
    if destination_end > destination.len() {
        return Err(LoaderError::InvalidArgument(format!(
            "destination slice [{destination_offset}..{destination_end}) exceeds buffer length {}",
            destination.len()
        )));
    }
    if size_bytes == 0 {
        return Ok(());
    }
    match &registered.backing {
        EntryBacking::File {
            fingerprint,
            layout,
            nbytes,
        } => {
            file_reads.push((
                fingerprint.as_ref(),
                layout,
                source_offset,
                destination_offset,
                size_bytes,
                source_offset == 0 && size_bytes == *nbytes,
            ));
        }
        EntryBacking::Memory(source) => {
            // SAFETY: `source_offset + size_bytes <= source.len()` checked by caller; `registered`
            // outlives copy.
            let pointer = SendConstPointer(unsafe { source.as_ptr().add(source_offset) });
            host_copies.push(HostCopySpan {
                source: pointer,
                destination_offset,
                size_bytes,
            });
        }
        EntryBacking::PackedRecord { fields, .. } => {
            if !registered.packed_full_tight_cover {
                destination[destination_offset..destination_offset + size_bytes].fill(0);
            }
            for field in fields {
                let actual = get_packed_field_bytes(field);
                if actual == 0 {
                    continue;
                }
                let (field_start, field_end) = (field.record_offset, field.record_offset + actual);
                if field_end > source_offset && field_start < source_end {
                    let overlap_start = source_offset.max(field_start);
                    let overlap_end = source_end.min(field_end);
                    let (take, in_field, in_destination) = (
                        overlap_end - overlap_start,
                        overlap_start - field_start,
                        destination_offset + (overlap_start - source_offset),
                    );
                    match &field.source {
                        PackedFieldSource::Memory(source) => {
                            // SAFETY: `in_field + take <= actual == source.len()`; `registered`
                            // outlives copy.
                            let pointer =
                                SendConstPointer(unsafe { source.as_ptr().add(in_field) });
                            host_copies.push(HostCopySpan {
                                source: pointer,
                                destination_offset: in_destination,
                                size_bytes: take,
                            });
                        }
                        PackedFieldSource::File {
                            fingerprint,
                            layout,
                            ..
                        } => {
                            file_reads.push((
                                fingerprint.as_ref(),
                                layout,
                                in_field,
                                in_destination,
                                take,
                                false,
                            ));
                        }
                    }
                }
            }
        }
        EntryBacking::State { .. } => {
            return Err(LoaderError::State(
                "state entry missing from HostStore RAM cache".into(),
            ));
        }
    }
    Ok(())
}
