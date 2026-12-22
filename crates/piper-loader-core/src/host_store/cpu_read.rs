//! Compile-time GPU-API-free CPU ranged reader, backing lowering, and parallel
//! host-to-host memcpy over [`RamCache`] and [`DirectFileReader`].
//!
//! No function in this module takes `&dyn GpuRuntime`, structurally guaranteeing
//! zero CUDA/HIP runtime calls when invoked inside `MailboxStager` worker threads.

use std::sync::Arc;

use parking_lot::Mutex;

use super::entry::{
    CpuReadRange, EntryBacking, EntryId, PackedFieldSource, RegisteredEntry,
    packed_field_actual_len,
};
use super::ram_cache::{EntryReadLease, RamCache, RamTier};
use crate::direct_io::{DirectFileReader, check_disjoint_ranges};
use crate::error::{LoaderError, Result};
use crate::io_pool::{IoPool, SendMutPtr};
use crate::safetensors::{FileFingerprint, SliceLayout};

/// Minimum total host-to-host byte count before splitting `memcpy` work across `IoPool`.
const PARALLEL_MEMCPY_THRESHOLD: usize = 512 * 1024;
/// Per-task slice size when parallelizing large RAM copies across `IoPool` workers.
const PARALLEL_MEMCPY_CHUNK_BYTES: usize = 256 * 1024;

#[derive(Clone, Copy)]
struct SendConstPtr(*const u8);

// SAFETY: `SendConstPtr` is only used inside `parallel_memcpy_into`, where every source
// pointer is kept live and immutable for the entire duration of `IoPool::parallel_for`
// by live `EntryReadLease`s or cloned `Arc<Vec<u8>>` backings on the caller stack.
unsafe impl Send for SendConstPtr {}
// SAFETY: Same lifetime and immutability invariant as `Send` above.
unsafe impl Sync for SendConstPtr {}

#[derive(Clone, Copy)]
struct MemCopySpan {
    src: SendConstPtr,
    dst_off: usize,
    len: usize,
}

/// Copy strictly disjoint source spans into `dst`, parallelizing across `IoPool` when total
/// copy bytes exceed `PARALLEL_MEMCPY_THRESHOLD`.
///
/// # Safety
/// - Every `MemCopySpan` must have `src` readable for `len` bytes and live/immutable for the
///   full duration of this call.
/// - Every `[dst_off .. dst_off + len)` must lie within `dst` and be pairwise disjoint.
unsafe fn parallel_memcpy_into(dst: &mut [u8], spans: &[MemCopySpan]) -> Result<()> {
    if spans.is_empty() {
        return Ok(());
    }
    let total_bytes: usize = spans.iter().map(|s| s.len).sum();
    if total_bytes < PARALLEL_MEMCPY_THRESHOLD || IoPool::global().num_workers() <= 1 {
        for sp in spans {
            // SAFETY: Caller guarantees valid readable `sp.src`, in-bounds non-overlapping `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(sp.src.0, dst.as_mut_ptr().add(sp.dst_off), sp.len);
            }
        }
        return Ok(());
    }

    let mut chunks: Vec<MemCopySpan> =
        Vec::with_capacity(spans.len() + total_bytes.div_ceil(PARALLEL_MEMCPY_CHUNK_BYTES));
    for sp in spans {
        let mut off = 0usize;
        while off < sp.len {
            let take = (sp.len - off).min(PARALLEL_MEMCPY_CHUNK_BYTES);
            chunks.push(MemCopySpan {
                // SAFETY: `off + take <= sp.len`, staying within the valid source span.
                src: SendConstPtr(unsafe { sp.src.0.add(off) }),
                dst_off: sp.dst_off + off,
                len: take,
            });
            off += take;
        }
    }
    let dst_base = SendMutPtr(dst.as_mut_ptr());
    IoPool::global().parallel_for(chunks.len(), 1, |idx, _scratch| {
        let base = dst_base;
        let ch = chunks[idx];
        // SAFETY: `ch.src` is valid and immutable until `parallel_for` joins all workers;
        // every chunk's `[ch.dst_off .. ch.dst_off + ch.len)` is strictly disjoint and in bounds.
        unsafe {
            std::ptr::copy_nonoverlapping(ch.src.0, base.0.add(ch.dst_off), ch.len);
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
    /// Coalesced GPU region staging (`transfer_region_to_gpu`): counts stats on hits/misses;
    /// caller runs `admit_or_promote_batch` right after with pinned chunk allocation allowed.
    CountStatsOnly,
    /// `MailboxStager` worker thread (`read_cpu_ranges`): counts stats, updates frequency
    /// and LRU on hits/misses, and admits qualifying misses (full or segmented head reads)
    /// using existing pinned chunks or pageable RAM with zero GPU API calls.
    WorkerCache,
}

pub(super) fn read_backing_range_with(
    reader: &DirectFileReader,
    reg: &RegisteredEntry,
    src_off: usize,
    dst: &mut [u8],
) -> Result<()> {
    let (mut mem_copies, mut file_reads) = (Vec::new(), Vec::new());
    lower_backing_range(
        reg,
        src_off,
        dst,
        0,
        dst.len(),
        &mut mem_copies,
        &mut file_reads,
    )?;
    // SAFETY: `reg` outlives `parallel_memcpy_into`; spans were validated disjoint at registration.
    unsafe { parallel_memcpy_into(dst, &mem_copies)? };
    if !file_reads.is_empty() {
        reader.read_scatter_ranges(dst, &file_reads)?;
    }
    Ok(())
}

struct PartialAdmit {
    id: EntryId,
    reg: RegisteredEntry,
    slices: Vec<(usize, usize, usize)>,
}

enum PartialAdmitPayload {
    Memory(Arc<Vec<u8>>),
    Owned(Vec<u8>),
}

impl PartialAdmitPayload {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Memory(b) => b,
            Self::Owned(b) => b,
        }
    }
}

/// Compile-time GPU-API-free ranged reader over `RamCache` (Pinned/Pageable) + `DirectFileReader`.
///
/// Never takes `&dyn GpuRuntime`, structurally guaranteeing zero CUDA/HIP runtime calls when
/// invoked inside `MailboxStager` worker threads.
pub(super) fn read_ranges_gpu_api_free(
    cache: &Mutex<RamCache>,
    reader: &DirectFileReader,
    dst: &mut [u8],
    targets: &[CpuReadRange],
    mode: CpuReadMode,
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }

    let count_stats = mode != CpuReadMode::ReadOnly;
    let update_cache = mode == CpuReadMode::WorkerCache;

    let mut leases: Vec<EntryReadLease<'_>> = Vec::new();
    let mut mem_copies: Vec<MemCopySpan> = Vec::new();
    let mut misses: Vec<(EntryId, RegisteredEntry, usize, usize, usize, bool)> = Vec::new();
    let mut partial_admits: Vec<PartialAdmit> = Vec::new();
    let mut dst_ranges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    let (mut add_pinned_hits, mut add_pageable_hits) = (0u64, 0u64);

    {
        let mut guard = cache.lock();
        for &t in targets {
            let entry_len = guard.entry_bytes(t.id)?;
            let src_end = t.src_offset.checked_add(t.len).ok_or_else(|| {
                LoaderError::InvalidArgument("source offset + length overflowed".into())
            })?;
            if src_end > entry_len {
                return Err(LoaderError::InvalidArgument(format!(
                    "source slice [{}..{src_end}) exceeds entry length {entry_len}B",
                    t.src_offset
                )));
            }
            let dst_end = t.dst_offset.checked_add(t.len).ok_or_else(|| {
                LoaderError::InvalidArgument("destination offset + length overflowed".into())
            })?;
            if dst_end > dst.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "destination slice [{}..{dst_end}) exceeds buffer length {} (read {}B)",
                    t.dst_offset,
                    dst.len(),
                    t.len,
                )));
            }
            if t.len == 0 {
                continue;
            }
            dst_ranges.push((t.dst_offset, dst_end));
            // Count frequency and cache hits once per logical entry (`src_offset == 0`),
            // matching `RamCache::lookup_mailbox_read` on CUDA zero-copy paths.
            let count_logical = count_stats && t.src_offset == 0;
            if count_logical {
                guard.record_access(t.id, entry_len);
            }
            if let Some((tier, ptr)) = guard.lookup_any_cached(t.id, update_cache) {
                if count_logical {
                    match tier {
                        RamTier::Pinned => add_pinned_hits += 1,
                        RamTier::Pageable => add_pageable_hits += 1,
                    }
                }
                leases.reserve(1);
                mem_copies.reserve(1);
                leases.push(EntryReadLease::acquire(cache, &mut guard, t.id));
                // SAFETY: `t.src_offset + t.len <= entry_len` was checked above and `ptr`
                // points to a live cached span of `entry_len` bytes leased by `EntryReadLease`.
                let src = SendConstPtr(unsafe { ptr.add(t.src_offset) });
                mem_copies.push(MemCopySpan {
                    src,
                    dst_off: t.dst_offset,
                    len: t.len,
                });
            } else if let Some(pa) = partial_admits.iter_mut().find(|p| p.id == t.id) {
                pa.slices.push((t.src_offset, t.dst_offset, t.len));
            } else {
                let is_full = t.src_offset == 0 && t.len == entry_len;
                let reg = guard.get_backing(t.id)?;
                if update_cache
                    && !is_full
                    && t.src_offset == 0
                    && guard.should_admit_miss(t.id, entry_len, false, false)?
                {
                    partial_admits.push(PartialAdmit {
                        id: t.id,
                        reg,
                        slices: vec![(0, t.dst_offset, t.len)],
                    });
                } else {
                    misses.push((t.id, reg, t.src_offset, t.dst_offset, t.len, is_full));
                }
            }
        }
    }

    check_disjoint_ranges(&mut dst_ranges, "read_cpu_ranges")?;

    let mut file_reads: Vec<FileReadRange<'_>> = Vec::new();
    for (_, reg, src_off, dst_off, len, _) in &misses {
        lower_backing_range(
            reg,
            *src_off,
            dst,
            *dst_off,
            *len,
            &mut mem_copies,
            &mut file_reads,
        )?;
    }

    if !mem_copies.is_empty() {
        // SAFETY: Every `MemCopySpan` is backed either by a live `EntryReadLease` in `leases` or an
        // owned `Arc<Vec<u8>>` in `misses`, and `check_disjoint_ranges` + `validate_packed_fields`
        // guarantee all destination ranges are in-bounds and pairwise disjoint.
        unsafe { parallel_memcpy_into(dst, &mem_copies)? };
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
    let miss_count = (misses.len() + partial_admits.len()) as u64;
    if !file_reads.is_empty() {
        reader.read_scatter_ranges(dst, &file_reads)?;
    }
    let mut admitted_partials: Vec<(EntryId, PartialAdmitPayload)> =
        Vec::with_capacity(partial_admits.len());
    for pa in partial_admits {
        if let EntryBacking::Memory(bytes) = &pa.reg.backing {
            for &(src_off, dst_off, len) in &pa.slices {
                dst[dst_off..dst_off + len].copy_from_slice(&bytes[src_off..src_off + len]);
            }
            admitted_partials.push((pa.id, PartialAdmitPayload::Memory(Arc::clone(bytes))));
            continue;
        }
        #[allow(clippy::slow_vector_initialization)]
        let mut full = Vec::new();
        if full.try_reserve_exact(pa.reg.nbytes()).is_ok() {
            full.resize(pa.reg.nbytes(), 0);
            read_backing_range_with(reader, &pa.reg, 0, &mut full)?;
            for &(src_off, dst_off, len) in &pa.slices {
                dst[dst_off..dst_off + len].copy_from_slice(&full[src_off..src_off + len]);
            }
            admitted_partials.push((pa.id, PartialAdmitPayload::Owned(full)));
        } else {
            for &(src_off, dst_off, len) in &pa.slices {
                read_backing_range_with(
                    reader,
                    &pa.reg,
                    src_off,
                    &mut dst[dst_off..dst_off + len],
                )?;
            }
        }
    }
    let retired = {
        let mut guard = cache.lock();
        if count_stats {
            guard.record_stats(add_pinned_hits, add_pageable_hits, miss_count);
        }
        if update_cache {
            let mut admit_items: Vec<(EntryId, &[u8])> = misses
                .iter()
                .filter(|(_, _, _, _, _, is_full)| *is_full)
                .map(|&(id, _, _, dst_off, len, _)| (id, &dst[dst_off..dst_off + len]))
                .collect();
            for (id, payload) in &admitted_partials {
                admit_items.push((*id, payload.as_slice()));
            }
            guard.admit_from_worker(&admit_items);
            guard.take_retired_pageable()
        } else {
            Vec::new()
        }
    };
    drop(retired);
    Ok(())
}

type FileReadRange<'a> = (
    &'a FileFingerprint,
    &'a SliceLayout,
    usize,
    usize,
    usize,
    bool,
);

/// Lower logical byte range `[src_off..src_off + len)` of `reg` into `mem_copies` and
/// `file_reads` targeting `dst[dst_off..dst_off + len]`, zeroing uncovered `PackedRecord` padding.
fn lower_backing_range<'a>(
    reg: &'a RegisteredEntry,
    src_off: usize,
    dst: &mut [u8],
    dst_off: usize,
    len: usize,
    mem_copies: &mut Vec<MemCopySpan>,
    file_reads: &mut Vec<FileReadRange<'a>>,
) -> Result<()> {
    let src_end = src_off
        .checked_add(len)
        .ok_or_else(|| LoaderError::InvalidArgument("backing source offset overflowed".into()))?;
    if src_end > reg.nbytes() {
        return Err(LoaderError::InvalidArgument(format!(
            "source slice [{src_off}..{src_end}) exceeds backing length {}",
            reg.nbytes()
        )));
    }
    let dst_end = dst_off.checked_add(len).ok_or_else(|| {
        LoaderError::InvalidArgument("backing destination offset overflowed".into())
    })?;
    if dst_end > dst.len() {
        return Err(LoaderError::InvalidArgument(format!(
            "destination slice [{dst_off}..{dst_end}) exceeds buffer length {}",
            dst.len()
        )));
    }
    if len == 0 {
        return Ok(());
    }
    match &reg.backing {
        EntryBacking::File { fp, layout, nbytes } => {
            file_reads.push((
                fp.as_ref(),
                layout,
                src_off,
                dst_off,
                len,
                src_off == 0 && len == *nbytes,
            ));
        }
        EntryBacking::Memory(src) => {
            // SAFETY: `src_off + len <= src.len()` checked by caller; `reg` outlives copy.
            let ptr = SendConstPtr(unsafe { src.as_ptr().add(src_off) });
            mem_copies.push(MemCopySpan {
                src: ptr,
                dst_off,
                len,
            });
        }
        EntryBacking::PackedRecord { fields, .. } => {
            if !reg.packed_full_tight_cover {
                dst[dst_off..dst_off + len].fill(0);
            }
            for f in fields {
                let actual = packed_field_actual_len(f);
                if actual == 0 {
                    continue;
                }
                let (f_start, f_end) = (f.record_offset, f.record_offset + actual);
                if f_end > src_off && f_start < src_end {
                    let lo = src_off.max(f_start);
                    let hi = src_end.min(f_end);
                    let (take, in_field, in_dst) =
                        (hi - lo, lo - f_start, dst_off + (lo - src_off));
                    match &f.source {
                        PackedFieldSource::Memory(src) => {
                            // SAFETY: `in_field + take <= actual == src.len()`; `reg` outlives copy.
                            let ptr = SendConstPtr(unsafe { src.as_ptr().add(in_field) });
                            mem_copies.push(MemCopySpan {
                                src: ptr,
                                dst_off: in_dst,
                                len: take,
                            });
                        }
                        PackedFieldSource::File { fp, layout, .. } => {
                            file_reads.push((fp.as_ref(), layout, in_field, in_dst, take, false));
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
