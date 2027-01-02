//! Compile-time GPU-API-free CPU ranged reader and normalized backing lowering
//! over [`RamCache`] and [`DirectFileReader`].
//!
//! No function in this module takes `&dyn GpuRuntime`, structurally guaranteeing
//! zero CUDA/HIP runtime calls when invoked inside `MailboxStager` worker threads.

use std::sync::Arc;

use parking_lot::Mutex;

use super::entry::{EntryId, EntrySpan, FieldSource, RegisteredEntry};
use super::ram_cache::{EntryReadLease, RamCache, RamTier};
use crate::direct_io::{DirectFileReader, FileRead, validate_disjoint_ranges};
use crate::error::{LoaderError, Result};

/// Maximum total full-entry bytes admitted via `read_partial_admits` in a single `MailboxStager`
/// doorbell so oversized tensors (>64 MiB) or multi-entry doorbells stream chunk-by-chunk instead
/// of stalling past the GPU 5 s `ack_timeout` on slow storage or allocating multi-GB scratch Vecs.
const MAX_PARTIAL_ADMIT_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy)]
pub(super) struct HostCopySpan {
    pub(super) source: *const u8,
    pub(super) destination_offset: usize,
    pub(super) size_bytes: usize,
}

/// Copy strictly disjoint source spans directly into `destination` on the caller thread.
///
/// # Safety
/// - Every `HostCopySpan` must have `source` readable for `size_bytes` bytes and live/immutable
///   for the full duration of this call.
/// - Every `[destination_offset .. destination_offset + size_bytes)` must lie within `destination`
///   and be pairwise disjoint.
pub(super) unsafe fn copy_host_spans(destination: &mut [u8], spans: &[HostCopySpan]) {
    for span in spans {
        // SAFETY: Caller guarantees valid readable `span.source` and in-bounds disjoint destination.
        unsafe {
            std::ptr::copy_nonoverlapping(
                span.source,
                destination.as_mut_ptr().add(span.destination_offset),
                span.size_bytes,
            );
        }
    }
}

/// Compile-time GPU-API-free pure CPU region reader writing strictly into each target's
/// `[destination_offset .. destination_offset + entry_bytes)` sub-range without reading,
/// modifying, or forming references to bytes outside those sub-ranges.
///
/// Validates `destination_bytes <= isize::MAX`, every `EntryId`, every destination bound, and
/// pairwise disjointness before writing a single byte, and accepts uninitialized destination
/// memory (e.g. `torch.empty`).
///
/// # Safety
/// If `destination_bytes > 0`, `destination` must be non-null and exclusively writable for
/// `destination_bytes <= isize::MAX` bytes for the duration of this call.
pub(super) unsafe fn read_region_raw_gpu_api_free(
    cache: &Mutex<RamCache>,
    reader: &DirectFileReader,
    destination: *mut u8,
    destination_bytes: usize,
    targets: &[(EntryId, usize)],
) -> Result<()> {
    if destination_bytes > isize::MAX as usize {
        return Err(LoaderError::InvalidArgument(
            "destination_bytes exceeds isize::MAX".into(),
        ));
    }
    if destination_bytes > 0
        && (destination.is_null()
            || (destination as usize)
                .checked_add(destination_bytes)
                .is_none())
    {
        return Err(LoaderError::InvalidArgument(
            "destination pointer must be non-null and non-wrapping".into(),
        ));
    }
    if targets.is_empty() {
        return Ok(());
    }

    let mut leases: Vec<EntryReadLease<'_>> = Vec::with_capacity(targets.len());
    let mut cached_copies: Vec<HostCopySpan> = Vec::with_capacity(targets.len());
    let mut misses: Vec<(RegisteredEntry, usize, usize)> = Vec::new();
    let mut destination_ranges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());

    {
        let mut guard = cache.lock();
        for &(entry_id, destination_offset) in targets {
            let entry_bytes = guard.get_entry_bytes(entry_id)?;
            let destination_end = destination_offset.checked_add(entry_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("destination offset + length overflowed".into())
            })?;
            if destination_end > destination_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "destination slice [{destination_offset}..{destination_end}) exceeds buffer length {destination_bytes} (read {entry_bytes}B)"
                )));
            }
            if entry_bytes == 0 {
                continue;
            }
            destination_ranges.push((destination_offset, destination_end));
            if let Some((_, pointer)) = guard.lookup_any_cached(entry_id, false) {
                leases.push(EntryReadLease::acquire(cache, &mut guard, entry_id));
                cached_copies.push(HostCopySpan {
                    source: pointer,
                    destination_offset,
                    size_bytes: entry_bytes,
                });
            } else {
                let registered = guard.get_backing(entry_id)?;
                misses.push((registered, destination_offset, entry_bytes));
            }
        }
    }

    validate_disjoint_ranges(&mut destination_ranges, "read_cpu_region")?;

    for span in &cached_copies {
        // SAFETY: `span.source` is protected by `leases` for `span.size_bytes` bytes;
        // `[span.destination_offset .. +span.size_bytes)` was validated in bounds and pairwise
        // disjoint above; `copy_nonoverlapping` handles uninitialized destination bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                span.source,
                destination.add(span.destination_offset),
                span.size_bytes,
            );
        }
    }
    if !leases.is_empty() {
        let mut guard = cache.lock();
        for lease in leases {
            lease.release_locked(&mut guard);
        }
    }

    if misses.is_empty() {
        return Ok(());
    }

    let mut miss_buffers: Vec<&mut [u8]> = Vec::with_capacity(misses.len());
    for &(_, destination_offset, size_bytes) in &misses {
        // SAFETY: Every `[destination_offset .. destination_offset + size_bytes)` range was
        // validated in bounds (`<= destination_bytes <= isize::MAX`) and pairwise disjoint above,
        // and `cached_copies` already finished so no other access overlaps. Zero-initializing only
        // this target sub-range before `from_raw_parts_mut` satisfies `&mut [u8]` validity without
        // touching bytes outside written sub-ranges.
        let sub_slice = unsafe {
            let sub_ptr = destination.add(destination_offset);
            std::ptr::write_bytes(sub_ptr, 0, size_bytes);
            std::slice::from_raw_parts_mut(sub_ptr, size_bytes)
        };
        miss_buffers.push(sub_slice);
    }

    let mut file_reads: Vec<FileRead<'_>> = Vec::new();
    for (buf_idx, ((registered, _, size_bytes), buf)) in
        misses.iter().zip(miss_buffers.iter_mut()).enumerate()
    {
        let mut mem_copies = Vec::new();
        lower_backing_into_buffer(
            registered,
            0,
            buf_idx,
            buf,
            0,
            *size_bytes,
            &mut mem_copies,
            &mut file_reads,
        )?;
        if !mem_copies.is_empty() {
            // SAFETY: `misses` owns `registered`; normalized fields are pairwise disjoint.
            unsafe { copy_host_spans(buf, &mem_copies) };
        }
    }
    if !file_reads.is_empty() {
        reader.read_scatter_buffers(&mut miss_buffers, &file_reads)?;
    }
    Ok(())
}

pub(super) fn read_backing_range_with(
    reader: &DirectFileReader,
    registered: &RegisteredEntry,
    source_offset: usize,
    destination: &mut [u8],
) -> Result<()> {
    let (mut host_copies, mut file_reads) = (Vec::new(), Vec::new());
    lower_backing_into_buffer(
        registered,
        source_offset,
        0,
        destination,
        0,
        destination.len(),
        &mut host_copies,
        &mut file_reads,
    )?;
    // SAFETY: `registered` outlives `copy_host_spans`; spans were validated disjoint at registration.
    unsafe { copy_host_spans(destination, &host_copies) };
    if !file_reads.is_empty() {
        reader.read_scatter_ranges(destination, &file_reads)?;
    }
    Ok(())
}

struct PartialAdmit {
    id: EntryId,
    registered: RegisteredEntry,
    slices: Vec<(usize, usize, usize)>,
}

enum PartialAdmitPayload {
    Memory(Arc<[u8]>),
    Owned(Vec<u8>),
}

impl PartialAdmitPayload {
    fn get_slice(&self) -> &[u8] {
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
        if let Some(bytes) = partial.registered.get_single_memory() {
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
            read_backing_range_with(reader, &partial.registered, 0, &mut full)?;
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
                )?;
            }
        }
    }
    Ok(admitted_partials)
}

fn validate_entry_span(
    target: EntrySpan,
    entry_bytes: usize,
    destination_len: usize,
) -> Result<usize> {
    let source_end = target
        .source_offset
        .checked_add(target.size_bytes)
        .ok_or_else(|| LoaderError::InvalidArgument("source offset + length overflowed".into()))?;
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
    if destination_end > destination_len {
        return Err(LoaderError::InvalidArgument(format!(
            "destination slice [{}..{destination_end}) exceeds buffer length {destination_len} (read {}B)",
            target.destination_offset, target.size_bytes,
        )));
    }
    Ok(destination_end)
}

/// Compile-time GPU-API-free ranged worker reader over `RamCache` (Pinned/Pageable) +
/// `DirectFileReader`, updating stats/frequency/LRU and admitting qualifying misses without
/// touching `GpuRuntime`.
pub(super) fn read_ranges_gpu_api_free(
    cache: &Mutex<RamCache>,
    reader: &DirectFileReader,
    destination: &mut [u8],
    targets: &[EntrySpan],
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }

    let mut leases: Vec<EntryReadLease<'_>> = Vec::with_capacity(targets.len());
    let mut host_copies: Vec<HostCopySpan> = Vec::with_capacity(targets.len());
    let mut misses: Vec<(EntryId, RegisteredEntry, usize, usize, usize, bool)> = Vec::new();
    let mut partial_admits: Vec<PartialAdmit> = Vec::new();
    let mut partial_admit_bytes: usize = 0;
    let mut destination_ranges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    let (mut add_pinned_hits, mut add_pageable_hits) = (0u64, 0u64);
    let mut batch_ids: Vec<EntryId> = targets.iter().map(|target| target.entry_id).collect();
    batch_ids.sort_unstable();
    batch_ids.dedup();

    {
        let mut guard = cache.lock();
        for &target in targets {
            let entry_bytes = guard.get_entry_bytes(target.entry_id)?;
            let destination_end = validate_entry_span(target, entry_bytes, destination.len())?;
            if target.size_bytes == 0 {
                continue;
            }
            destination_ranges.push((target.destination_offset, destination_end));
            // Count frequency and cache hits once per logical entry (`source_offset == 0`),
            // matching `RamCache::lookup_mapped_mailbox_read` on zero-copy paths.
            let is_logical_head = target.source_offset == 0;
            if is_logical_head {
                guard.record_access(target.entry_id, entry_bytes);
            }
            let cached_hit =
                guard.lookup_worker_cached(target.entry_id, &batch_ids, is_logical_head);
            if let Some((tier, pointer)) = cached_hit {
                if is_logical_head {
                    match tier {
                        RamTier::Pinned => add_pinned_hits += 1,
                        RamTier::Pageable => add_pageable_hits += 1,
                    }
                }
                leases.push(EntryReadLease::acquire(cache, &mut guard, target.entry_id));
                // SAFETY: `target.source_offset + target.size_bytes <= entry_bytes` was checked
                // above and `pointer` was resolved after any promotion mutation and points to the
                // live cached span of `entry_bytes` bytes leased by `EntryReadLease`.
                let source = unsafe { pointer.add(target.source_offset) };
                host_copies.push(HostCopySpan {
                    source,
                    destination_offset: target.destination_offset,
                    size_bytes: target.size_bytes,
                });
            } else if let Some(partial) = partial_admits
                .iter_mut()
                .find(|candidate| candidate.id == target.entry_id)
            {
                partial.slices.push((
                    target.source_offset,
                    target.destination_offset,
                    target.size_bytes,
                ));
            } else {
                let is_full = target.source_offset == 0 && target.size_bytes == entry_bytes;
                let registered = guard.get_backing(target.entry_id)?;
                if !is_full
                    && target.source_offset == 0
                    && partial_admit_bytes.saturating_add(entry_bytes) <= MAX_PARTIAL_ADMIT_BYTES
                    && guard.should_admit_miss(target.entry_id, entry_bytes, false, false)?
                {
                    partial_admit_bytes += entry_bytes;
                    partial_admits.push(PartialAdmit {
                        id: target.entry_id,
                        registered,
                        slices: vec![(0, target.destination_offset, target.size_bytes)],
                    });
                } else {
                    misses.push((
                        target.entry_id,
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

    let mut file_reads: Vec<FileRead<'_>> = Vec::new();
    for (_, registered, source_offset, destination_offset, size_bytes, _) in &misses {
        lower_backing_into_buffer(
            registered,
            *source_offset,
            0,
            destination,
            *destination_offset,
            *size_bytes,
            &mut host_copies,
            &mut file_reads,
        )?;
    }

    if !host_copies.is_empty() {
        // SAFETY: Every `HostCopySpan` is backed either by a live `EntryReadLease` in `leases` or
        // an owned `Arc<[u8]>` in `misses`, and `validate_disjoint_ranges` + registration checks
        // guarantee all destination ranges are in-bounds and pairwise disjoint.
        unsafe { copy_host_spans(destination, &host_copies) };
    }
    let no_misses = misses.is_empty() && partial_admits.is_empty();
    if !leases.is_empty() {
        let mut guard = cache.lock();
        for lease in leases {
            lease.release_locked(&mut guard);
        }
        if no_misses && (add_pinned_hits > 0 || add_pageable_hits > 0) {
            guard.record_stats(add_pinned_hits, add_pageable_hits, 0);
        }
    }

    if no_misses {
        return Ok(());
    }
    let logical_misses = misses
        .iter()
        .filter(|(_, _, source_offset, _, _, _)| *source_offset == 0)
        .count();
    let num_misses = (logical_misses + partial_admits.len()) as u64;
    if !file_reads.is_empty() {
        reader.read_scatter_ranges(destination, &file_reads)?;
    }
    let admitted_partials = read_partial_admits(reader, destination, partial_admits)?;
    let mut guard = cache.lock();
    guard.record_stats(add_pinned_hits, add_pageable_hits, num_misses);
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
        admit_entries.push((*id, payload.get_slice()));
    }
    guard.admit_from_worker(&admit_entries);
    Ok(())
}

/// Lower logical byte range `[source_offset..source_offset + size_bytes)` of normalized
/// `registered` into `host_copies` and `file_reads` targeting
/// `destination[destination_offset..destination_offset + size_bytes]` (tagged with
/// `destination_index` for multi-buffer scatter reads), zeroing uncovered gaps.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_backing_into_buffer<'a>(
    registered: &'a RegisteredEntry,
    source_offset: usize,
    destination_index: usize,
    destination: &mut [u8],
    destination_offset: usize,
    size_bytes: usize,
    host_copies: &mut Vec<HostCopySpan>,
    file_reads: &mut Vec<FileRead<'a>>,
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
    if !registered.tight_cover() {
        destination[destination_offset..destination_end].fill(0);
    }
    let single_full =
        registered.is_single_full_file() && source_offset == 0 && size_bytes == registered.nbytes();
    for field in registered.fields() {
        let field_start = field.offset;
        if field_start >= source_end {
            break;
        }
        let field_end = field_start + field.source.nbytes();
        if field_end <= source_offset {
            continue;
        }
        let overlap_start = source_offset.max(field_start);
        let overlap_end = source_end.min(field_end);
        let take = overlap_end - overlap_start;
        let in_field = overlap_start - field_start;
        let in_destination = destination_offset + (overlap_start - source_offset);
        match &field.source {
            FieldSource::Memory(source) => {
                // SAFETY: `in_field + take <= source.len()` and `registered` outlives copy.
                let source = unsafe { source.as_ptr().add(in_field) };
                host_copies.push(HostCopySpan {
                    source,
                    destination_offset: in_destination,
                    size_bytes: take,
                });
            }
            FieldSource::File {
                fingerprint,
                layout,
                ..
            } => {
                file_reads.push(FileRead {
                    fingerprint: fingerprint.as_ref(),
                    layout,
                    start_byte: in_field,
                    destination_index,
                    destination_offset: in_destination,
                    size_bytes: take,
                    require_full: single_full,
                });
            }
        }
    }
    Ok(())
}
