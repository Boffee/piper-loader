#[cfg(target_os = "linux")]
mod linux_uring;
#[cfg(windows)]
mod windows_iocp;

use std::fs::File;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

#[cfg(target_os = "linux")]
use linux_uring::PlatformAsyncReader;
#[cfg(windows)]
use windows_iocp::PlatformAsyncReader;

use crate::direct_io::{
    DIRECT_ALIGNMENT, DIRECT_ALIGNMENT_U64, advise_random, check_disjoint_ranges,
    open_file_maybe_direct, pread_direct_some, pread_exact,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::os_page_size;
use crate::io_pool::{IoPool, SendMutPtr, WorkerScratch};
use crate::safetensors::FileFingerprint;

/// Maximum byte length of one coalesced fixed-slot async `O_DIRECT` / overlapped read.
const MAX_ASYNC_OP_BYTES: usize = 16 * 1024;
#[cfg(any(target_os = "linux", windows))]
const ASYNC_QUEUE_DEPTH: usize = 128;

#[inline]
fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// One opened shard file held for the lifetime of a `RowStore`, with
/// lazy buffered fallback if `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` fails at runtime.
pub(crate) struct OpenedShardFile {
    pub(crate) fp: FileFingerprint,
    pub(crate) primary: File,
    pub(crate) primary_is_direct: AtomicBool,
    pub(crate) fallback: OnceLock<File>,
    fallback_lock: Mutex<()>,
}

impl OpenedShardFile {
    pub(crate) fn open(fp: FileFingerprint, direct_io: bool) -> Result<Self> {
        let (file, is_direct) = open_file_maybe_direct(&fp.path, direct_io)?;
        fp.verify_open_file(&file)?;
        if !is_direct {
            advise_random(&file);
        }
        Ok(Self {
            fp,
            primary: file,
            primary_is_direct: AtomicBool::new(is_direct),
            fallback: OnceLock::new(),
            fallback_lock: Mutex::new(()),
        })
    }

    fn buffered_fallback(&self) -> Result<&File> {
        if let Some(f) = self.fallback.get() {
            return Ok(f);
        }
        let _guard = self.fallback_lock.lock();
        if let Some(f) = self.fallback.get() {
            return Ok(f);
        }
        let (f, _) = open_file_maybe_direct(&self.fp.path, false)?;
        self.fp.verify_open_file(&f)?;
        advise_random(&f);
        let _ = self.fallback.set(f);
        self.primary_is_direct.store(false, Ordering::Release);
        Ok(self.fallback.get().expect("fallback populated above"))
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MissTask {
    pub(crate) file_idx: u32,
    pub(crate) offset: u64,
    pub(crate) dst_offset: usize,
    pub(crate) len: usize,
}

/// One 4 KiB-aligned disk read covering one or more sorted misses in `[miss_start..miss_end)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadOp {
    file_idx: u32,
    aligned_start: u64,
    aligned_len: usize,
    needed_end: usize,
    miss_start: usize,
    miss_end: usize,
}

/// Collapse sorted `misses` (ordered by `(file_idx, offset)`) into 4 KiB-aligned `ReadOp`s,
/// merging misses that share a 4 KiB page or touch adjacent pages up to `MAX_ASYNC_OP_BYTES`
/// with zero wasted gap bytes.
pub(crate) fn plan_read_ops(misses: &[MissTask]) -> Result<Vec<ReadOp>> {
    let page = os_page_size().max(DIRECT_ALIGNMENT);
    let max_len = (isize::MAX as usize) - (page - 1);
    let mut ops: Vec<ReadOp> = Vec::new();
    ops.try_reserve(misses.len().min(4096))
        .map_err(|_| LoaderError::InvalidArgument("read op plan allocation failed".into()))?;

    for (i, m) in misses.iter().enumerate() {
        let aligned_start = m.offset & !(DIRECT_ALIGNMENT_U64 - 1);
        let miss_end_off = m
            .offset
            .checked_add(m.len as u64)
            .ok_or_else(|| LoaderError::InvalidArgument("read miss offset overflowed".into()))?;
        let aligned_end = align_up_u64(miss_end_off, DIRECT_ALIGNMENT_U64)
            .ok_or_else(|| LoaderError::InvalidArgument("aligned read end overflowed".into()))?;
        let aligned_len = usize::try_from(aligned_end - aligned_start)
            .ok()
            .filter(|&n| n <= max_len)
            .ok_or_else(|| LoaderError::InvalidArgument("direct read size overflowed".into()))?;
        let needed_end = usize::try_from(miss_end_off - aligned_start)
            .ok()
            .filter(|&n| n <= aligned_len)
            .ok_or_else(|| LoaderError::InvalidArgument("read miss span overflowed".into()))?;

        if let Some(cur) = ops.last_mut() {
            let cur_end = cur.aligned_start + cur.aligned_len as u64;
            let merged_end = cur_end.max(aligned_end);
            if cur.file_idx == m.file_idx
                && aligned_start <= cur_end
                && merged_end - cur.aligned_start <= MAX_ASYNC_OP_BYTES as u64
            {
                cur.aligned_len = (merged_end - cur.aligned_start) as usize;
                cur.needed_end = cur
                    .needed_end
                    .max((miss_end_off - cur.aligned_start) as usize);
                cur.miss_end = i + 1;
                continue;
            }
        }
        ops.try_reserve(1)
            .map_err(|_| LoaderError::InvalidArgument("read op plan allocation failed".into()))?;
        ops.push(ReadOp {
            file_idx: m.file_idx,
            aligned_start,
            aligned_len,
            needed_end,
            miss_start: i,
            miss_end: i + 1,
        });
    }
    Ok(ops)
}

#[cfg(any(target_os = "linux", windows))]
struct AsyncSlots {
    free: [u8; ASYNC_QUEUE_DEPTH],
    nfree: usize,
    slot_to_op: [usize; ASYNC_QUEUE_DEPTH],
}

#[cfg(any(target_os = "linux", windows))]
impl AsyncSlots {
    fn new() -> Self {
        Self {
            free: std::array::from_fn(|i| i as u8),
            nfree: ASYNC_QUEUE_DEPTH,
            slot_to_op: [0; ASYNC_QUEUE_DEPTH],
        }
    }

    #[inline]
    fn take(&mut self, op_idx: usize) -> usize {
        self.nfree -= 1;
        let slot = self.free[self.nfree] as usize;
        self.slot_to_op[slot] = op_idx;
        slot
    }

    #[inline]
    fn release(&mut self, slot: usize) {
        self.free[self.nfree] = slot as u8;
        self.nfree += 1;
    }

    /// Scatter a completed async slot into `dst` if `bytes_read` covers all misses in the op,
    /// otherwise push the op index onto `fallback`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn finish(
        &mut self,
        slot: usize,
        bytes_read: Option<usize>,
        buf_base: *const u8,
        files: &[OpenedShardFile],
        ops: &[ReadOp],
        misses: &[MissTask],
        dst: &mut [u8],
        fallback: &mut Vec<usize>,
    ) {
        let op_idx = self.slot_to_op[slot];
        let op = ops[op_idx];
        let op_misses = &misses[op.miss_start..op.miss_end];
        let needed_end = op.needed_end;
        let valid_limit = usize::try_from(
            files[op.file_idx as usize]
                .fp
                .len
                .saturating_sub(op.aligned_start),
        )
        .unwrap_or(usize::MAX);
        if let Some(got) = bytes_read
            && got.min(valid_limit) >= needed_end
        {
            // SAFETY: Completion arrived for `slot`, so this slice is exclusively readable on the
            // caller thread and `needed_end <= op.aligned_len <= MAX_ASYNC_OP_BYTES`.
            let src = unsafe {
                std::slice::from_raw_parts(buf_base.add(slot * MAX_ASYNC_OP_BYTES), needed_end)
            };
            for m in op_misses {
                let rel = (m.offset - op.aligned_start) as usize;
                dst[m.dst_offset..m.dst_offset + m.len].copy_from_slice(&src[rel..rel + m.len]);
            }
        } else {
            fallback.push(op_idx);
        }
        self.release(slot);
    }
}

#[cfg(any(target_os = "linux", windows))]
fn partition_ops(
    ops: &[ReadOp],
    files: &[OpenedShardFile],
    mut is_eligible: impl FnMut(&ReadOp, &OpenedShardFile) -> bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut eligible = Vec::with_capacity(ops.len());
    let mut fallback = Vec::new();
    for (idx, op) in ops.iter().enumerate() {
        let f = &files[op.file_idx as usize];
        if op.aligned_len <= MAX_ASYNC_OP_BYTES
            && f.primary_is_direct.load(Ordering::Acquire)
            && is_eligible(op, f)
        {
            eligible.push(idx);
        } else {
            fallback.push(idx);
        }
    }
    (eligible, fallback)
}

#[inline]
unsafe fn scatter_ptr(src: &[u8], base_offset: u64, op_misses: &[MissTask], base_ptr: SendMutPtr) {
    for m in op_misses {
        let rel = (m.offset - base_offset) as usize;
        // SAFETY: Caller verified all miss ranges are disjoint and within `dst`, which stays live
        // until all workers drain.
        let dst_slice =
            unsafe { std::slice::from_raw_parts_mut(base_ptr.0.add(m.dst_offset), m.len) };
        dst_slice.copy_from_slice(&src[rel..rel + m.len]);
    }
}

/// Execute one `ReadOp` synchronously into `base_ptr` using `O_DIRECT` when active, falling back
/// to buffered `pread_exact` on short/failed direct reads.
unsafe fn read_single_op_ptr(
    file: &OpenedShardFile,
    op: ReadOp,
    op_misses: &[MissTask],
    base_ptr: SendMutPtr,
    scratch: &mut WorkerScratch,
) -> Result<()> {
    if file.primary_is_direct.load(Ordering::Acquire) {
        let needed_end = op.needed_end;
        let stage = scratch.bounce_mut(op.aligned_len)?;
        if let Ok(got) = pread_direct_some(&file.primary, file.fp.len, op.aligned_start, stage) {
            let valid_limit =
                usize::try_from(file.fp.len.saturating_sub(op.aligned_start)).unwrap_or(usize::MAX);
            if got.min(valid_limit) >= needed_end {
                // SAFETY: Caller verified disjoint in-bounds destination slices.
                unsafe { scatter_ptr(stage, op.aligned_start, op_misses, base_ptr) };
                return Ok(());
            }
        }
        let _ = file.buffered_fallback()?;
    }
    let f = file.fallback.get().unwrap_or(&file.primary);
    if op_misses.len() == 1 {
        let m = op_misses[0];
        // SAFETY: Caller verified `[m.dst_offset..m.dst_offset + m.len)` is disjoint & in bounds.
        let dst_slice =
            unsafe { std::slice::from_raw_parts_mut(base_ptr.0.add(m.dst_offset), m.len) };
        return pread_exact(f, m.offset, dst_slice);
    }
    let span_start = op_misses[0].offset;
    let span_end = op_misses
        .iter()
        .map(|m| m.offset + m.len as u64)
        .max()
        .unwrap_or(span_start);
    let span_len = usize::try_from(span_end - span_start)
        .map_err(|_| LoaderError::InvalidArgument("buffered read span overflowed".into()))?;
    let buf = scratch.bounce_mut(span_len)?;
    pread_exact(f, span_start, buf)?;
    // SAFETY: Caller verified disjoint in-bounds destination slices.
    unsafe { scatter_ptr(buf, span_start, op_misses, base_ptr) };
    Ok(())
}

fn verify_miss_bounds(misses: &[MissTask], dst_len: usize) -> Result<()> {
    for m in misses {
        let end = m.dst_offset.checked_add(m.len).ok_or_else(|| {
            LoaderError::InvalidArgument("miss destination offset overflowed".into())
        })?;
        if end > dst_len {
            return Err(LoaderError::InvalidArgument(format!(
                "miss destination range [{}..{end}) exceeds buffer length {dst_len}",
                m.dst_offset
            )));
        }
    }
    Ok(())
}

fn verify_disjoint_dst_ranges(misses: &[MissTask]) -> Result<()> {
    if misses.len() > 1 {
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        ranges
            .try_reserve_exact(misses.len())
            .map_err(|_| LoaderError::InvalidArgument("offset check allocation failed".into()))?;
        for m in misses {
            let end = m.dst_offset.checked_add(m.len).ok_or_else(|| {
                LoaderError::InvalidArgument("miss destination offset overflowed".into())
            })?;
            ranges.push((m.dst_offset, end));
        }
        check_disjoint_ranges(&mut ranges, "async_page_io")?;
    }
    Ok(())
}

fn read_ops_via_pool(
    files: &[OpenedShardFile],
    ops: &[ReadOp],
    op_indices: Option<&[usize]>,
    misses: &[MissTask],
    dst: &mut [u8],
) -> Result<()> {
    let count = op_indices.map_or(ops.len(), |v| v.len());
    if count == 0 {
        return Ok(());
    }
    verify_disjoint_dst_ranges(misses)?;
    let base_ptr = SendMutPtr(dst.as_mut_ptr());
    let pool = IoPool::global();
    let exec_one = |i: usize, scratch: &mut WorkerScratch| {
        let op = ops[op_indices.map_or(i, |v| v[i])];
        // SAFETY: Disjoint in-bounds destination slices verified above, and `parallel_for` drains
        // every worker before returning.
        unsafe {
            read_single_op_ptr(
                &files[op.file_idx as usize],
                op,
                &misses[op.miss_start..op.miss_end],
                base_ptr,
                scratch,
            )
        }
    };
    if count == 1 {
        return pool.with_caller_scratch(|scratch| exec_one(0, scratch));
    }
    pool.parallel_for(count, 1, exec_one)
}

/// Outcome of a platform async batch attempt; any remaining fallback op indices are executed
/// via `IoPool` after releasing the ring mutex.
#[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
enum AsyncBatchOutcome {
    Done,
    FallbackAll,
    FallbackOps(Vec<usize>),
}

// --- Fallback platform stub (macOS / BSD) -----------------------------------

#[cfg(not(any(target_os = "linux", windows)))]
struct PlatformAsyncReader;

#[cfg(not(any(target_os = "linux", windows)))]
impl PlatformAsyncReader {
    fn try_new(_files: &[OpenedShardFile]) -> Option<Self> {
        None
    }

    fn read_ops(
        &mut self,
        _files: &[OpenedShardFile],
        _ops: &[ReadOp],
        _misses: &[MissTask],
        _dst: &mut [u8],
    ) -> Result<AsyncBatchOutcome> {
        Ok(AsyncBatchOutcome::FallbackAll)
    }
}

/// High-QD async random-page reader for `RowStore`:
/// - Linux: `io_uring` (QD 128, 2 MiB registered aligned buffer + registered FDs)
/// - Windows: `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP (QD 128)
/// - Fallback (1-op, buffered, restricted containers, other OS): shared `IoPool`
pub(crate) struct AsyncPageReader {
    inner: Option<Mutex<PlatformAsyncReader>>,
}

impl AsyncPageReader {
    pub(crate) fn new(files: &[OpenedShardFile]) -> Self {
        Self {
            inner: PlatformAsyncReader::try_new(files).map(Mutex::new),
        }
    }

    pub(crate) fn read_ops(
        &self,
        files: &[OpenedShardFile],
        ops: &[ReadOp],
        misses: &[MissTask],
        dst: &mut [u8],
    ) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        verify_miss_bounds(misses, dst.len())?;
        // Single op avoids mutex acquisition and runs directly on the caller thread.
        if ops.len() == 1 {
            return read_ops_via_pool(files, ops, None, misses, dst);
        }
        if let Some(ref locked) = self.inner {
            let outcome = locked.lock().read_ops(files, ops, misses, dst)?;
            // Ring mutex is released before executing any `IoPool` fallback.
            return match outcome {
                AsyncBatchOutcome::Done => Ok(()),
                AsyncBatchOutcome::FallbackAll => read_ops_via_pool(files, ops, None, misses, dst),
                AsyncBatchOutcome::FallbackOps(fallback) => {
                    read_ops_via_pool(files, ops, Some(&fallback), misses, dst)
                }
            };
        }
        read_ops_via_pool(files, ops, None, misses, dst)
    }
}
