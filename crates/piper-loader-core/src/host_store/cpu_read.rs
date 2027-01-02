//! Compile-time GPU-API-free CPU ranged reader and normalized backing lowering
//! over [`RamCache`] and [`DirectFileReader`].
//!
//! No function in this module takes `&dyn GpuRuntime`, structurally guaranteeing
//! zero CUDA/HIP runtime calls when invoked inside `MailboxStager` worker threads.

use parking_lot::Mutex;

use super::entry::{EntryId, EntrySpan, FieldSource, RegisteredEntry};
use super::ram_cache::{CacheStep, EntryReadLease, RamCache, RamTier, UnpublishedSpanGuard};
use crate::direct_io::{DirectFileReader, FileRead, validate_disjoint_ranges};
use crate::error::{LoaderError, Result};
use crate::host_memory::validate_host_range;

/// Maximum total full-entry bytes admitted via partial head reads in a single `MailboxStager`
/// doorbell so oversized tensors (>64 MiB) or multi-entry doorbells stream chunk-by-chunk instead
/// of stalling past the GPU 5 s `ack_timeout` on slow storage.
const MAX_PARTIAL_ADMIT_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy)]
struct HostCopySpan {
    source: *const u8,
    destination_offset: usize,
    size_bytes: usize,
}

struct ReadTarget {
    entry_id: EntryId,
    source_offset: usize,
    destination_offset: usize,
    size_bytes: Option<usize>,
}

/// Copy strictly disjoint source spans directly into `destination` on the caller thread.
///
/// # Safety
/// - Every `HostCopySpan` must have `source` readable for `size_bytes` bytes and live/immutable
///   for the full duration of this call.
/// - Every `[destination_offset .. destination_offset + size_bytes)` must lie within `destination`
///   and be pairwise disjoint.
unsafe fn copy_host_spans(destination: &mut [u8], spans: &[HostCopySpan]) {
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

/// Scatter-read each `(registered, source_offset)` into its corresponding mutable buffer in one
/// coalesced [`DirectFileReader::read_scatter_buffers`] batch, copying in-memory fields inline.
pub(super) fn read_backings_into_buffers(
    reader: &DirectFileReader,
    entries: &[(&RegisteredEntry, usize)],
    buffers: &mut [&mut [u8]],
) -> Result<()> {
    debug_assert_eq!(entries.len(), buffers.len());
    if entries.is_empty() {
        return Ok(());
    }
    let mut file_reads: Vec<FileRead<'_>> = Vec::new();
    let mut mem_copies: Vec<HostCopySpan> = Vec::new();
    for (buf_idx, (&(registered, source_offset), buf)) in
        entries.iter().zip(buffers.iter_mut()).enumerate()
    {
        mem_copies.clear();
        lower_backing_into_buffer(
            registered,
            source_offset,
            buf_idx,
            buf,
            0,
            buf.len(),
            &mut mem_copies,
            &mut file_reads,
        )?;
        if !mem_copies.is_empty() {
            // SAFETY: `entries` outlives copy; normalized fields are pairwise disjoint.
            unsafe { copy_host_spans(buf, &mem_copies) };
        }
    }
    if !file_reads.is_empty() {
        reader.read_scatter_buffers(buffers, &file_reads)?;
    }
    Ok(())
}

pub(super) fn read_backing_range_with(
    reader: &DirectFileReader,
    registered: &RegisteredEntry,
    source_offset: usize,
    destination: &mut [u8],
) -> Result<()> {
    read_backings_into_buffers(reader, &[(registered, source_offset)], &mut [destination])
}

fn validate_target_bounds(
    source_offset: usize,
    destination_offset: usize,
    size_bytes: usize,
    entry_bytes: usize,
    destination_bytes: usize,
) -> Result<usize> {
    let source_end = source_offset
        .checked_add(size_bytes)
        .ok_or_else(|| LoaderError::InvalidArgument("source offset + length overflowed".into()))?;
    if source_end > entry_bytes {
        return Err(LoaderError::InvalidArgument(format!(
            "source slice [{source_offset}..{source_end}) exceeds entry length {entry_bytes}B"
        )));
    }
    let destination_end = destination_offset.checked_add(size_bytes).ok_or_else(|| {
        LoaderError::InvalidArgument("destination offset + length overflowed".into())
    })?;
    if destination_end > destination_bytes {
        return Err(LoaderError::InvalidArgument(format!(
            "destination slice [{destination_offset}..{destination_end}) exceeds buffer length {destination_bytes} (read {size_bytes}B)"
        )));
    }
    Ok(destination_end)
}

/// Unified compile-time GPU-API-free raw CPU span reader backing both `read_cpu_region_raw`
/// (`admit_and_track = false`, `destination_initialized = false`) and `MailboxStager` worker
/// `read_cpu_ranges` (`admit_and_track = true`, `destination_initialized = true`).
///
/// Qualifying worker misses reserve [`UnpublishedSpanGuard`] directly in `RamCache` (zero temp
/// buffer, zero double copy, zero TOCTOU) and scatter-read alongside unadmitted misses in one
/// `DirectFileReader::read_scatter_buffers` batch.
///
struct ReservedAdmit<'a> {
    guard: UnpublishedSpanGuard<'a>,
    slices: Vec<(usize, usize, usize)>,
}

/// Scatter-read admitted spans and unadmitted slices in ONE coalesced I/O batch.
///
/// # Safety
/// Every `(destination_offset, size_bytes)` in `unadmitted_misses` must be in bounds of
/// `destination`, exclusively writable, and pairwise disjoint.
unsafe fn read_cpu_misses_raw(
    reader: &DirectFileReader,
    destination: *mut u8,
    destination_initialized: bool,
    reserved_admits: &mut [ReservedAdmit<'_>],
    unadmitted_misses: &[(RegisteredEntry, usize, usize, usize)],
) -> Result<()> {
    let total_jobs = reserved_admits.len() + unadmitted_misses.len();
    let reserved_backings: Vec<RegisteredEntry> = reserved_admits
        .iter()
        .map(|admit| admit.guard.span().registered.clone())
        .collect();
    let mut jobs: Vec<(&RegisteredEntry, usize)> = Vec::with_capacity(total_jobs);
    let mut buffers: Vec<&mut [u8]> = Vec::with_capacity(total_jobs);
    for (reg, admit) in reserved_backings.iter().zip(reserved_admits.iter_mut()) {
        jobs.push((reg, 0));
        // SAFETY: Each `UnpublishedSpanGuard` exclusively owns a distinct RAM span.
        buffers.push(unsafe { admit.guard.get_mut_slice() });
    }
    for (reg, source_offset, destination_offset, size_bytes) in unadmitted_misses {
        jobs.push((reg, *source_offset));
        // SAFETY: Every `[destination_offset..+size_bytes)` range was validated in bounds and
        // pairwise disjoint, and `cached_copies` already finished. Zero-initializing only this
        // sub-range when `!destination_initialized` satisfies `&mut [u8]` validity.
        let sub_slice = unsafe {
            let sub_ptr = destination.add(*destination_offset);
            if !destination_initialized {
                std::ptr::write_bytes(sub_ptr, 0, *size_bytes);
            }
            std::slice::from_raw_parts_mut(sub_ptr, *size_bytes)
        };
        buffers.push(sub_slice);
    }
    read_backings_into_buffers(reader, &jobs, &mut buffers)
}

/// # Safety
/// If `destination_bytes > 0`, `destination` must be non-null and exclusively writable for
/// `destination_bytes <= isize::MAX` bytes for the duration of this call.
unsafe fn read_spans_raw_gpu_api_free(
    cache: &Mutex<RamCache>,
    reader: &DirectFileReader,
    destination: *mut u8,
    destination_bytes: usize,
    targets: &[ReadTarget],
    admit_and_track: bool,
    destination_initialized: bool,
) -> Result<()> {
    validate_host_range(destination as usize, destination_bytes)?;
    if targets.is_empty() {
        return Ok(());
    }

    let mut batch_ids: Vec<EntryId> = if admit_and_track {
        let mut ids: Vec<EntryId> = targets.iter().map(|t| t.entry_id).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    } else {
        Vec::new()
    };
    batch_ids.shrink_to_fit();

    // Declared outside `cache.lock()` so unwinds unlock the mutex before dropping RAII guards.
    let mut leases: Vec<EntryReadLease<'_>> = Vec::with_capacity(targets.len());
    let mut reserved_admits: Vec<ReservedAdmit<'_>> = Vec::new();
    let mut cached_copies: Vec<HostCopySpan> = Vec::with_capacity(targets.len());
    let mut unadmitted_misses: Vec<(RegisteredEntry, usize, usize, usize)> = Vec::new();
    let mut destination_ranges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    let (mut add_pinned_hits, mut add_pageable_hits, mut logical_unadmitted_misses) =
        (0u64, 0u64, 0usize);
    let mut partial_admit_bytes: usize = 0;

    {
        let mut guard = cache.lock();
        for target in targets {
            let entry_bytes = guard.get_entry_bytes(target.entry_id)?;
            let size_bytes = target.size_bytes.unwrap_or(entry_bytes);
            let destination_end = validate_target_bounds(
                target.source_offset,
                target.destination_offset,
                size_bytes,
                entry_bytes,
                destination_bytes,
            )?;
            if size_bytes == 0 {
                continue;
            }
            destination_ranges.push((target.destination_offset, destination_end));
            // Count frequency and hits once per logical entry (`source_offset == 0`),
            // matching `RamCache::lookup_mapped_mailbox_read` on zero-copy paths.
            let is_logical_head = target.source_offset == 0;
            if admit_and_track && is_logical_head {
                guard.record_access(target.entry_id, entry_bytes);
            }
            let cached_hit = if admit_and_track {
                guard.lookup_worker_cached(target.entry_id, &batch_ids, is_logical_head)
            } else {
                guard.lookup_any_cached(target.entry_id, false)
            };
            if let Some((tier, pointer)) = cached_hit {
                if admit_and_track && is_logical_head {
                    match tier {
                        RamTier::Pinned => add_pinned_hits += 1,
                        RamTier::Pageable => add_pageable_hits += 1,
                    }
                }
                leases.push(EntryReadLease::acquire(cache, &mut guard, target.entry_id));
                // SAFETY: `source_offset + size_bytes <= entry_bytes` checked above; `pointer`
                // stays live for `entry_bytes` under `EntryReadLease`.
                let source = unsafe { pointer.add(target.source_offset) };
                cached_copies.push(HostCopySpan {
                    source,
                    destination_offset: target.destination_offset,
                    size_bytes,
                });
            } else if admit_and_track
                && let Some(admit) = reserved_admits
                    .iter_mut()
                    .find(|admit| admit.guard.span().id == target.entry_id)
            {
                admit
                    .slices
                    .push((target.source_offset, target.destination_offset, size_bytes));
            } else {
                let is_full = is_logical_head && size_bytes == entry_bytes;
                let allow_admit = admit_and_track
                    && (is_full
                        || (is_logical_head
                            && partial_admit_bytes.saturating_add(entry_bytes)
                                <= MAX_PARTIAL_ADMIT_BYTES));
                if allow_admit
                    && let CacheStep::Done(Some(span)) = guard.reserve_unpublished_span(
                        target.entry_id,
                        false,
                        false,
                        false,
                        &batch_ids,
                    )?
                {
                    if !is_full {
                        partial_admit_bytes += entry_bytes;
                    }
                    reserved_admits.push(ReservedAdmit {
                        guard: UnpublishedSpanGuard::new(cache, span),
                        slices: vec![(target.source_offset, target.destination_offset, size_bytes)],
                    });
                    continue;
                }
                if admit_and_track && is_logical_head {
                    logical_unadmitted_misses += 1;
                }
                unadmitted_misses.push((
                    guard.get_backing(target.entry_id)?,
                    target.source_offset,
                    target.destination_offset,
                    size_bytes,
                ));
            }
        }
    }

    let label = if admit_and_track {
        "read_cpu_ranges"
    } else {
        "read_cpu_region"
    };
    validate_disjoint_ranges(&mut destination_ranges, label)?;

    for span in &cached_copies {
        // SAFETY: `span.source` is protected by `leases`; `[destination_offset..+size_bytes)`
        // was validated in bounds and pairwise disjoint above (`copy_nonoverlapping` accepts
        // uninitialized destination bytes).
        unsafe {
            std::ptr::copy_nonoverlapping(
                span.source,
                destination.add(span.destination_offset),
                span.size_bytes,
            );
        }
    }
    let no_misses = reserved_admits.is_empty() && unadmitted_misses.is_empty();
    if !leases.is_empty() {
        let mut guard = cache.lock();
        for lease in leases {
            lease.release_locked(&mut guard);
        }
        if no_misses && admit_and_track && (add_pinned_hits > 0 || add_pageable_hits > 0) {
            guard.record_stats(add_pinned_hits, add_pageable_hits, 0);
        }
    }
    if no_misses {
        return Ok(());
    }

    // SAFETY: All destination sub-ranges were validated in bounds and pairwise disjoint above.
    unsafe {
        read_cpu_misses_raw(
            reader,
            destination,
            destination_initialized,
            &mut reserved_admits,
            &unadmitted_misses,
        )?;
    }

    for admit in &reserved_admits {
        admit.guard.span().zero_alignment_tail();
        let src_base = admit.guard.span().destination as *const u8;
        for &(source_offset, destination_offset, size_bytes) in &admit.slices {
            // SAFETY: `span_guard` owns `[0..nbytes)` populated above; destination range is
            // validated in bounds and disjoint from all other written ranges and from RAM spans.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_base.add(source_offset),
                    destination.add(destination_offset),
                    size_bytes,
                );
            }
        }
    }

    if admit_and_track {
        let num_misses = (logical_unadmitted_misses + reserved_admits.len()) as u64;
        // Iterator declared outside `cache.lock()` so unwinds release mutex before dropping spans.
        let mut iter = reserved_admits.into_iter();
        let mut guard = cache.lock();
        guard.record_stats(add_pinned_hits, add_pageable_hits, num_misses);
        for admit in &mut iter {
            guard.commit_unpublished_span(admit.guard.take(), false);
        }
    }
    Ok(())
}

/// Compile-time GPU-API-free pure CPU region reader writing strictly into each target's
/// `[destination_offset .. destination_offset + entry_bytes)` sub-range without admitting into
/// RAM and accepting uninitialized destination memory (e.g. `torch.empty`).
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
    let mapped: Vec<ReadTarget> = targets
        .iter()
        .map(|&(entry_id, destination_offset)| ReadTarget {
            entry_id,
            source_offset: 0,
            destination_offset,
            size_bytes: None,
        })
        .collect();
    // SAFETY: Caller preconditions forwarded directly.
    unsafe {
        read_spans_raw_gpu_api_free(
            cache,
            reader,
            destination,
            destination_bytes,
            &mapped,
            false,
            false,
        )
    }
}

/// Compile-time GPU-API-free ranged worker reader over `RamCache` (Pinned/Pageable) +
/// `DirectFileReader`, updating stats/frequency/LRU and admitting qualifying misses directly into
/// unpublished RAM spans without touching `GpuRuntime`.
pub(super) fn read_ranges_gpu_api_free(
    cache: &Mutex<RamCache>,
    reader: &DirectFileReader,
    destination: &mut [u8],
    targets: &[EntrySpan],
) -> Result<()> {
    let mapped: Vec<ReadTarget> = targets
        .iter()
        .map(|t| ReadTarget {
            entry_id: t.entry_id,
            source_offset: t.source_offset,
            destination_offset: t.destination_offset,
            size_bytes: Some(t.size_bytes),
        })
        .collect();
    // SAFETY: `destination` is an exclusively borrowed initialized writable byte slice.
    unsafe {
        read_spans_raw_gpu_api_free(
            cache,
            reader,
            destination.as_mut_ptr(),
            destination.len(),
            &mapped,
            true,
            true,
        )
    }
}

/// Lower logical byte range `[source_offset..source_offset + size_bytes)` of normalized
/// `registered` into `host_copies` and `file_reads` targeting
/// `destination[destination_offset..destination_offset + size_bytes]` (tagged with
/// `destination_index` for multi-buffer scatter reads), zeroing uncovered gaps.
#[allow(clippy::too_many_arguments)]
fn lower_backing_into_buffer<'a>(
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
