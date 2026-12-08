use std::fs::File;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

use crate::direct_io::{advise_random, open_file_maybe_direct, pread_direct_some, pread_exact};
use crate::error::{LoaderError, Result};
use crate::host_memory::os_page_size;
use crate::io_pool::{IoPool, WorkerScratch};
use crate::safetensors::FileFingerprint;

pub(crate) const DIRECT_ALIGNMENT: usize = 4096;
pub(crate) const DIRECT_ALIGNMENT_U64: u64 = DIRECT_ALIGNMENT as u64;
/// Maximum byte length of one coalesced fixed-slot async `O_DIRECT` / overlapped read.
pub(crate) const MAX_ASYNC_OP_BYTES: usize = 16 * 1024;
#[cfg(any(target_os = "linux", windows))]
const ASYNC_QUEUE_DEPTH: usize = 128;

#[inline]
fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// One opened shard file held for the lifetime of an `IndexedFileTensor`, with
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

    pub(crate) fn buffered_fallback(&self) -> Result<&File> {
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
    pub(crate) row_id: u64,
}

/// One 4 KiB-aligned disk read covering one or more sorted misses in `[miss_start..miss_end)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadOp {
    pub(crate) file_idx: u32,
    pub(crate) aligned_start: u64,
    pub(crate) aligned_len: usize,
    pub(crate) miss_start: usize,
    pub(crate) miss_end: usize,
}

/// Collapse sorted `misses` (ordered by `(file_idx, offset)`) into 4 KiB-aligned `ReadOp`s,
/// merging misses that share a 4 KiB page or touch adjacent pages up to `MAX_ASYNC_OP_BYTES`
/// with zero wasted gap bytes.
pub(crate) fn plan_read_ops(misses: &[MissTask], row_bytes: usize) -> Result<Vec<ReadOp>> {
    let page = os_page_size().max(DIRECT_ALIGNMENT);
    let max_len = (isize::MAX as usize) - (page - 1);
    let mut ops: Vec<ReadOp> = Vec::new();
    ops.try_reserve(misses.len().min(4096))
        .map_err(|_| LoaderError::InvalidArgument("read op plan allocation failed".into()))?;

    for (i, m) in misses.iter().enumerate() {
        let aligned_start = m.offset & !(DIRECT_ALIGNMENT_U64 - 1);
        let miss_end_off = m
            .offset
            .checked_add(row_bytes as u64)
            .ok_or_else(|| LoaderError::InvalidArgument("read miss offset overflowed".into()))?;
        let aligned_end = align_up_u64(miss_end_off, DIRECT_ALIGNMENT_U64)
            .ok_or_else(|| LoaderError::InvalidArgument("aligned read end overflowed".into()))?;
        let aligned_len = usize::try_from(aligned_end - aligned_start)
            .ok()
            .filter(|&n| n <= max_len)
            .ok_or_else(|| LoaderError::InvalidArgument("direct read size overflowed".into()))?;

        if let Some(cur) = ops.last_mut() {
            let cur_end = cur.aligned_start + cur.aligned_len as u64;
            let merged_end = cur_end.max(aligned_end);
            if cur.file_idx == m.file_idx
                && aligned_start <= cur_end
                && merged_end - cur.aligned_start <= MAX_ASYNC_OP_BYTES as u64
            {
                cur.aligned_len = (merged_end - cur.aligned_start) as usize;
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
        row_bytes: usize,
        dst: &mut [u8],
        fallback: &mut Vec<usize>,
    ) {
        let op_idx = self.slot_to_op[slot];
        let op = ops[op_idx];
        let op_misses = &misses[op.miss_start..op.miss_end];
        let needed_end =
            (op_misses[op_misses.len() - 1].offset - op.aligned_start) as usize + row_bytes;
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
                dst[m.dst_offset..m.dst_offset + row_bytes]
                    .copy_from_slice(&src[rel..rel + row_bytes]);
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

#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);

// SAFETY: `read_ops_via_pool` verifies every miss's `[dst_offset..dst_offset + row_bytes)` is
// strictly disjoint and in bounds of `dst`, and `IoPool::parallel_for` drains all workers before
// returning.
unsafe impl Send for SendMutPtr {}
// SAFETY: Same disjoint-destination and worker-drain invariant as `Send` above.
unsafe impl Sync for SendMutPtr {}

#[inline]
unsafe fn scatter_ptr(
    src: &[u8],
    base_offset: u64,
    op_misses: &[MissTask],
    row_bytes: usize,
    base_ptr: SendMutPtr,
) {
    for m in op_misses {
        let rel = (m.offset - base_offset) as usize;
        // SAFETY: Caller verified all miss ranges are disjoint and within `dst`, which stays live
        // until all workers drain.
        let dst_slice =
            unsafe { std::slice::from_raw_parts_mut(base_ptr.0.add(m.dst_offset), row_bytes) };
        dst_slice.copy_from_slice(&src[rel..rel + row_bytes]);
    }
}

/// Execute one `ReadOp` synchronously into `base_ptr` using `O_DIRECT` when active, falling back
/// to buffered `pread_exact` on short/failed direct reads.
unsafe fn read_single_op_ptr(
    file: &OpenedShardFile,
    op: ReadOp,
    op_misses: &[MissTask],
    row_bytes: usize,
    base_ptr: SendMutPtr,
    scratch: &mut WorkerScratch,
) -> Result<()> {
    let last = op_misses[op_misses.len() - 1];
    if file.primary_is_direct.load(Ordering::Acquire) {
        let needed_end = (last.offset - op.aligned_start) as usize + row_bytes;
        let stage = scratch.bounce_mut(op.aligned_len)?;
        if let Ok(got) = pread_direct_some(&file.primary, file.fp.len, op.aligned_start, stage) {
            let valid_limit =
                usize::try_from(file.fp.len.saturating_sub(op.aligned_start)).unwrap_or(usize::MAX);
            if got.min(valid_limit) >= needed_end {
                // SAFETY: Caller verified disjoint in-bounds destination slices.
                unsafe { scatter_ptr(stage, op.aligned_start, op_misses, row_bytes, base_ptr) };
                return Ok(());
            }
        }
        let _ = file.buffered_fallback()?;
    }
    let f = file.fallback.get().unwrap_or(&file.primary);
    if op_misses.len() == 1 {
        let m = op_misses[0];
        // SAFETY: Caller verified `[m.dst_offset..m.dst_offset + row_bytes)` is disjoint & in bounds.
        let dst_slice =
            unsafe { std::slice::from_raw_parts_mut(base_ptr.0.add(m.dst_offset), row_bytes) };
        return pread_exact(f, m.offset, dst_slice);
    }
    let span_start = op_misses[0].offset;
    let span_len = (last.offset - span_start) as usize + row_bytes;
    let buf = scratch.bounce_mut(span_len)?;
    pread_exact(f, span_start, buf)?;
    // SAFETY: Caller verified disjoint in-bounds destination slices.
    unsafe { scatter_ptr(buf, span_start, op_misses, row_bytes, base_ptr) };
    Ok(())
}

fn verify_miss_bounds(misses: &[MissTask], row_bytes: usize, dst_len: usize) -> Result<()> {
    for m in misses {
        let end = m.dst_offset.checked_add(row_bytes).ok_or_else(|| {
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

fn verify_disjoint_dst_ranges(misses: &[MissTask], row_bytes: usize) -> Result<()> {
    if misses.len() > 1 {
        let mut offs: Vec<usize> = Vec::new();
        offs.try_reserve_exact(misses.len())
            .map_err(|_| LoaderError::InvalidArgument("offset check allocation failed".into()))?;
        offs.extend(misses.iter().map(|m| m.dst_offset));
        offs.sort_unstable();
        for pair in offs.windows(2) {
            if pair[0] + row_bytes > pair[1] {
                return Err(LoaderError::InvalidArgument(
                    "overlapping miss destination ranges".into(),
                ));
            }
        }
    }
    Ok(())
}

fn read_ops_via_pool(
    files: &[OpenedShardFile],
    ops: &[ReadOp],
    op_indices: Option<&[usize]>,
    misses: &[MissTask],
    row_bytes: usize,
    dst: &mut [u8],
) -> Result<()> {
    let count = op_indices.map_or(ops.len(), |v| v.len());
    if count == 0 {
        return Ok(());
    }
    verify_disjoint_dst_ranges(misses, row_bytes)?;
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
                row_bytes,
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

// --- Linux io_uring backend -------------------------------------------------

#[cfg(target_os = "linux")]
mod platform {
    use std::os::unix::io::AsRawFd;
    use std::sync::atomic::Ordering;

    use io_uring::{IoUring, opcode, squeue, types};

    use super::{
        ASYNC_QUEUE_DEPTH, AsyncBatchOutcome, AsyncSlots, MAX_ASYNC_OP_BYTES, MissTask,
        OpenedShardFile, ReadOp, partition_ops,
    };
    use crate::error::{LoaderError, Result};
    use crate::host_memory::AlignedRegion;

    const MAX_REGISTERED_FILES: usize = 1024;

    #[inline]
    fn build_read_sqe(
        files: &[OpenedShardFile],
        op: ReadOp,
        slot_ptr: *mut u8,
        slot: usize,
        fixed_files: bool,
        fixed_buffers: bool,
    ) -> squeue::Entry {
        let len = op.aligned_len as u32;
        let entry = if fixed_buffers {
            if fixed_files {
                opcode::ReadFixed::new(types::Fixed(op.file_idx), slot_ptr, len, 0)
                    .offset(op.aligned_start)
                    .build()
            } else {
                let fd = types::Fd(files[op.file_idx as usize].primary.as_raw_fd());
                opcode::ReadFixed::new(fd, slot_ptr, len, 0)
                    .offset(op.aligned_start)
                    .build()
            }
        } else if fixed_files {
            opcode::Read::new(types::Fixed(op.file_idx), slot_ptr, len)
                .offset(op.aligned_start)
                .build()
        } else {
            let fd = types::Fd(files[op.file_idx as usize].primary.as_raw_fd());
            opcode::Read::new(fd, slot_ptr, len)
                .offset(op.aligned_start)
                .build()
        };
        entry.user_data(slot as u64)
    }

    pub(super) struct PlatformAsyncReader {
        /// Declared BEFORE `buf` so the ring closes before unmapping `buf` on Drop.
        ring: IoUring,
        buf: Option<AlignedRegion>,
        fixed_files: bool,
        fixed_buffers: bool,
        poisoned: bool,
    }

    struct RingDrainGuard<'a> {
        ring: &'a mut IoUring,
        inflight: &'a mut usize,
        poisoned: &'a mut bool,
    }

    impl Drop for RingDrainGuard<'_> {
        fn drop(&mut self) {
            if *self.poisoned {
                return;
            }
            while *self.inflight > 0 {
                // Reap any CQEs already sitting in the completion ring before waiting.
                for _ in self.ring.completion() {
                    *self.inflight = self.inflight.saturating_sub(1);
                }
                if *self.inflight == 0 {
                    break;
                }
                match self.ring.submit_and_wait(1) {
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        *self.poisoned = true;
                        break;
                    }
                }
            }
        }
    }

    impl Drop for PlatformAsyncReader {
        fn drop(&mut self) {
            if self.poisoned {
                // Never unmap DMA read buffers if kernel completions could not be drained.
                std::mem::forget(self.buf.take());
                return;
            }
            if self.fixed_buffers {
                let _ = self.ring.submitter().unregister_buffers();
            }
            if self.fixed_files {
                let _ = self.ring.submitter().unregister_files();
            }
        }
    }

    impl PlatformAsyncReader {
        pub(super) fn try_new(files: &[OpenedShardFile]) -> Option<Self> {
            if !files
                .iter()
                .any(|f| f.primary_is_direct.load(Ordering::Relaxed))
            {
                return None;
            }
            // Allocate `buf` BEFORE `ring` so any unexpected unwind drops `ring` before `buf`.
            let mut buf = AlignedRegion::allocate(ASYNC_QUEUE_DEPTH * MAX_ASYNC_OP_BYTES).ok()?;
            let ring = IoUring::new((ASYNC_QUEUE_DEPTH * 2) as u32).ok()?;
            let iov = libc::iovec {
                iov_base: buf.as_mut_ptr().cast(),
                iov_len: buf.len(),
            };
            // SAFETY: `buf` is owned by `Self` and dropped strictly after `ring` (or forgotten
            // if draining fails), keeping the registered iovec valid for the ring's lifetime.
            let fixed_buffers = unsafe { ring.submitter().register_buffers(&[iov]) }.is_ok();
            let fixed_files = !files.is_empty()
                && files.len() <= MAX_REGISTERED_FILES
                && ring
                    .submitter()
                    .register_files(
                        &files
                            .iter()
                            .map(|f| f.primary.as_raw_fd())
                            .collect::<Vec<_>>(),
                    )
                    .is_ok();
            Some(Self {
                ring,
                buf: Some(buf),
                fixed_files,
                fixed_buffers,
                poisoned: false,
            })
        }

        pub(super) fn read_ops(
            &mut self,
            files: &[OpenedShardFile],
            ops: &[ReadOp],
            misses: &[MissTask],
            row_bytes: usize,
            dst: &mut [u8],
        ) -> Result<AsyncBatchOutcome> {
            if self.poisoned || self.buf.is_none() {
                return Ok(AsyncBatchOutcome::FallbackAll);
            }
            let (eligible, mut fallback) = partition_ops(ops, files, |_, _| true);
            if eligible.is_empty() {
                return Ok(AsyncBatchOutcome::FallbackOps(fallback));
            }

            let buf_base = self.buf.as_mut().expect("buf checked above").as_mut_ptr();
            let mut slots = AsyncSlots::new();
            let (mut next_submit, mut completed, mut inflight) = (0usize, 0usize, 0usize);
            let (fixed_files, fixed_buffers) = (self.fixed_files, self.fixed_buffers);

            let guard = RingDrainGuard {
                ring: &mut self.ring,
                inflight: &mut inflight,
                poisoned: &mut self.poisoned,
            };

            while completed < eligible.len() {
                {
                    let mut sq = guard.ring.submission();
                    while next_submit < eligible.len()
                        && *guard.inflight < ASYNC_QUEUE_DEPTH
                        && !sq.is_full()
                    {
                        let op_idx = eligible[next_submit];
                        let slot = slots.take(op_idx);
                        // SAFETY: `slot < ASYNC_QUEUE_DEPTH` and `op.aligned_len <= MAX_ASYNC_OP_BYTES`,
                        // so `[slot * MAX_ASYNC_OP_BYTES .. +op.aligned_len]` is exclusively owned
                        // by this in-flight SQE inside `self.buf` until its CQE is reaped.
                        let slot_ptr = unsafe { buf_base.add(slot * MAX_ASYNC_OP_BYTES) };
                        let entry = build_read_sqe(
                            files,
                            ops[op_idx],
                            slot_ptr,
                            slot,
                            fixed_files,
                            fixed_buffers,
                        );
                        // SAFETY: `slot_ptr` stays live until CQE completion (`RingDrainGuard`),
                        // and `files` outlives `AsyncPageReader`.
                        unsafe { sq.push(&entry).expect("sq checked non-full") };
                        next_submit += 1;
                        *guard.inflight += 1;
                    }
                }

                let want = if next_submit == eligible.len() || *guard.inflight >= ASYNC_QUEUE_DEPTH
                {
                    (*guard.inflight).clamp(1, 16)
                } else {
                    1
                };
                loop {
                    match guard.ring.submit_and_wait(want) {
                        Ok(_) => break,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e.into()),
                    }
                }

                for cqe in guard.ring.completion() {
                    // Decrement immediately: `CompletionQueue::next` already popped this CQE.
                    *guard.inflight = guard.inflight.saturating_sub(1);
                    completed += 1;
                    let slot = cqe.user_data() as usize;
                    if slot >= ASYNC_QUEUE_DEPTH || slots.nfree >= ASYNC_QUEUE_DEPTH {
                        *guard.poisoned = true;
                        return Err(LoaderError::State(
                            "io_uring returned unexpected completion user_data".into(),
                        ));
                    }
                    let got = usize::try_from(cqe.result()).ok();
                    // SAFETY: CQE completed for `slot` within `self.buf`.
                    unsafe {
                        slots.finish(
                            slot,
                            got,
                            buf_base,
                            files,
                            ops,
                            misses,
                            row_bytes,
                            dst,
                            &mut fallback,
                        );
                    }
                }
            }
            drop(guard);

            Ok(if fallback.is_empty() {
                AsyncBatchOutcome::Done
            } else {
                AsyncBatchOutcome::FallbackOps(fallback)
            })
        }
    }
}

// --- Windows Overlapped + IOCP backend --------------------------------------

#[cfg(windows)]
mod platform {
    use std::cell::UnsafeCell;
    use std::fs::File;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use std::ptr;
    use std::sync::atomic::Ordering;

    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_IO_PENDING, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, ReadFile,
    };
    use windows_sys::Win32::System::IO::{
        CancelIoEx, CreateIoCompletionPort, GetQueuedCompletionStatusEx, OVERLAPPED,
        OVERLAPPED_ENTRY,
    };

    use super::{
        ASYNC_QUEUE_DEPTH, AsyncBatchOutcome, AsyncSlots, MAX_ASYNC_OP_BYTES, MissTask,
        OpenedShardFile, ReadOp, partition_ops,
    };
    use crate::error::{LoaderError, Result};
    use crate::host_memory::AlignedRegion;

    const WIN32_INFINITE: u32 = u32::MAX;

    struct OwnedWinHandle(HANDLE);

    // SAFETY: An IOCP handle is thread-safe and uniquely owned by `OwnedWinHandle`.
    unsafe impl Send for OwnedWinHandle {}

    impl Drop for OwnedWinHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: `self.0` is an exclusively owned valid Win32 IOCP handle.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    pub(super) struct PlatformAsyncReader {
        /// Close overlapped handles before closing IOCP, and close IOCP before freeing buffers.
        overlapped_files: Vec<Option<File>>,
        iocp: OwnedWinHandle,
        /// Wrapped in `UnsafeCell` so raw `*mut OVERLAPPED` pointers handed to Win32 `ReadFile`
        /// never alias an `&mut [OVERLAPPED]` while other slots are in flight.
        overlapped: Option<Box<[UnsafeCell<OVERLAPPED>; ASYNC_QUEUE_DEPTH]>>,
        buf: Option<AlignedRegion>,
        poisoned: bool,
    }

    // SAFETY: `PlatformAsyncReader` is accessed exclusively under a `Mutex`, owns its IOCP handle,
    // overlapped `File`s, heap-allocated `OVERLAPPED` array, and `AlignedRegion`, and never returns
    // with un-drained kernel I/O referencing `overlapped` or `buf` (leaking them if poisoned).
    unsafe impl Send for PlatformAsyncReader {}

    struct IocpDrainGuard<'a> {
        iocp: HANDLE,
        files: &'a [Option<File>],
        inflight: &'a mut usize,
        poisoned: &'a mut bool,
    }

    impl Drop for IocpDrainGuard<'_> {
        fn drop(&mut self) {
            if *self.inflight == 0 && !*self.poisoned {
                return;
            }
            for f in self.files.iter().flatten() {
                // SAFETY: `f` is a valid open overlapped file handle; null cancels all pending I/O.
                unsafe {
                    let _ = CancelIoEx(f.as_raw_handle() as HANDLE, ptr::null());
                }
            }
            if *self.poisoned {
                return;
            }
            let mut entries = [OVERLAPPED_ENTRY::default(); 32];
            while *self.inflight > 0 {
                let mut removed = 0u32;
                // SAFETY: `self.iocp` is valid and `entries` is writable for `entries.len()`.
                let ok = unsafe {
                    GetQueuedCompletionStatusEx(
                        self.iocp,
                        entries.as_mut_ptr(),
                        entries.len() as u32,
                        &mut removed,
                        WIN32_INFINITE,
                        0,
                    )
                };
                if ok == 0 || removed == 0 {
                    *self.poisoned = true;
                    break;
                }
                *self.inflight = self.inflight.saturating_sub(removed as usize);
            }
        }
    }

    impl Drop for PlatformAsyncReader {
        fn drop(&mut self) {
            if self.poisoned {
                // Never free OVERLAPPED structs or DMA buffers if kernel I/O could not be drained.
                std::mem::forget(self.overlapped.take());
                std::mem::forget(self.buf.take());
            }
        }
    }

    impl PlatformAsyncReader {
        pub(super) fn try_new(files: &[OpenedShardFile]) -> Option<Self> {
            if !files
                .iter()
                .any(|f| f.primary_is_direct.load(Ordering::Relaxed))
            {
                return None;
            }
            // SAFETY: Creating a fresh standalone IOCP with `INVALID_HANDLE_VALUE`.
            let raw_iocp =
                unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, ptr::null_mut(), 0, 1) };
            if raw_iocp.is_null() {
                return None;
            }
            let iocp = OwnedWinHandle(raw_iocp);

            let mut overlapped_files = Vec::with_capacity(files.len());
            let mut opened_any = false;
            for (idx, shard) in files.iter().enumerate() {
                let opened = shard
                    .primary_is_direct
                    .load(Ordering::Relaxed)
                    .then(|| {
                        std::fs::OpenOptions::new()
                            .read(true)
                            .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
                            .open(&shard.fp.path)
                            .ok()
                            .filter(|f| f.metadata().is_ok_and(|m| m.is_file()))
                            .filter(|f| shard.fp.verify_open_file(f).is_ok())
                    })
                    .flatten()
                    .filter(|f| {
                        // SAFETY: Associates valid overlapped handle `f` with `iocp.0`.
                        !unsafe {
                            CreateIoCompletionPort(f.as_raw_handle() as HANDLE, iocp.0, idx, 0)
                        }
                        .is_null()
                    });
                opened_any |= opened.is_some();
                overlapped_files.push(opened);
            }
            if !opened_any {
                return None;
            }
            let buf = AlignedRegion::allocate(ASYNC_QUEUE_DEPTH * MAX_ASYNC_OP_BYTES).ok()?;
            let overlapped = Box::new(std::array::from_fn(|_| {
                UnsafeCell::new(OVERLAPPED::default())
            }));
            Some(Self {
                overlapped_files,
                iocp,
                overlapped: Some(overlapped),
                buf: Some(buf),
                poisoned: false,
            })
        }

        pub(super) fn read_ops(
            &mut self,
            files: &[OpenedShardFile],
            ops: &[ReadOp],
            misses: &[MissTask],
            row_bytes: usize,
            dst: &mut [u8],
        ) -> Result<AsyncBatchOutcome> {
            if self.poisoned || self.buf.is_none() || self.overlapped.is_none() {
                return Ok(AsyncBatchOutcome::FallbackAll);
            }
            let ov_files = &self.overlapped_files;
            let (eligible, mut fallback) =
                partition_ops(ops, files, |op, _| ov_files[op.file_idx as usize].is_some());
            if eligible.is_empty() {
                return Ok(AsyncBatchOutcome::FallbackOps(fallback));
            }

            let buf_base = self.buf.as_mut().expect("buf checked").as_mut_ptr();
            // Shared `&[UnsafeCell<OVERLAPPED>]` so no `&mut [OVERLAPPED]` aliases kernel writes.
            let ov_slice = self.overlapped.as_ref().expect("overlapped checked");
            let ov_base = ov_slice[0].get() as usize;
            let ov_stride = std::mem::size_of::<UnsafeCell<OVERLAPPED>>();
            let mut slots = AsyncSlots::new();
            let (mut next_submit, mut inflight) = (0usize, 0usize);

            let guard = IocpDrainGuard {
                iocp: self.iocp.0,
                files: &self.overlapped_files,
                inflight: &mut inflight,
                poisoned: &mut self.poisoned,
            };

            let mut entries = [OVERLAPPED_ENTRY::default(); 32];
            while next_submit < eligible.len() || *guard.inflight > 0 {
                while next_submit < eligible.len() && *guard.inflight < ASYNC_QUEUE_DEPTH {
                    let op_idx = eligible[next_submit];
                    let op = ops[op_idx];
                    let slot = slots.take(op_idx);
                    next_submit += 1;

                    let mut ov = OVERLAPPED::default();
                    ov.Anonymous.Anonymous.Offset = op.aligned_start as u32;
                    ov.Anonymous.Anonymous.OffsetHigh = (op.aligned_start >> 32) as u32;
                    let ov_ptr = ov_slice[slot].get();
                    let h = guard.files[op.file_idx as usize]
                        .as_ref()
                        .expect("overlapped handle checked")
                        .as_raw_handle() as HANDLE;
                    // SAFETY: `slot` is idle, `ov_ptr` is heap-pinned, and `IocpDrainGuard` drains
                    // every accepted read before `ov_slice` or `buf` can drop.
                    let ok = unsafe {
                        ptr::write(ov_ptr, ov);
                        ReadFile(
                            h,
                            buf_base.add(slot * MAX_ASYNC_OP_BYTES),
                            op.aligned_len as u32,
                            ptr::null_mut(),
                            ov_ptr,
                        )
                    };
                    // SAFETY: Called immediately on the same thread after `ReadFile` returned `0`.
                    let pending = ok != 0 || unsafe { GetLastError() } == ERROR_IO_PENDING;
                    if pending {
                        *guard.inflight += 1;
                    } else {
                        slots.release(slot);
                        fallback.push(op_idx);
                    }
                }
                if *guard.inflight == 0 {
                    break;
                }

                let mut removed = 0u32;
                // SAFETY: `guard.iocp` is valid and `entries` is writable for `entries.len()`.
                let ok = unsafe {
                    GetQueuedCompletionStatusEx(
                        guard.iocp,
                        entries.as_mut_ptr(),
                        entries.len() as u32,
                        &mut removed,
                        WIN32_INFINITE,
                        0,
                    )
                };
                if ok == 0 || removed == 0 {
                    return Err(if ok == 0 {
                        std::io::Error::last_os_error().into()
                    } else {
                        LoaderError::State("GetQueuedCompletionStatusEx returned 0 entries".into())
                    });
                }
                // Subtract all dequeued packets up front so early Err/unwind never deadlocks Drop.
                *guard.inflight = guard.inflight.saturating_sub(removed as usize);

                for entry in &entries[..removed as usize] {
                    let ov_addr = entry.lpOverlapped as usize;
                    if ov_addr < ov_base
                        || !(ov_addr - ov_base).is_multiple_of(ov_stride)
                        || (ov_addr - ov_base) / ov_stride >= ASYNC_QUEUE_DEPTH
                        || slots.nfree >= ASYNC_QUEUE_DEPTH
                    {
                        *guard.poisoned = true;
                        return Err(LoaderError::State(
                            "IOCP returned unexpected OVERLAPPED pointer".into(),
                        ));
                    }
                    let slot = (ov_addr - ov_base) / ov_stride;
                    // `IO_STATUS_BLOCK.Status` is a 32-bit NTSTATUS in low 32 bits (`0` = SUCCESS).
                    let got = ((entry.Internal as u32) == 0)
                        .then_some(entry.dwNumberOfBytesTransferred as usize);
                    // SAFETY: Completion arrived for `slot` within `self.buf`.
                    unsafe {
                        slots.finish(
                            slot,
                            got,
                            buf_base,
                            files,
                            ops,
                            misses,
                            row_bytes,
                            dst,
                            &mut fallback,
                        );
                    }
                }
            }
            drop(guard);

            Ok(if fallback.is_empty() {
                AsyncBatchOutcome::Done
            } else {
                AsyncBatchOutcome::FallbackOps(fallback)
            })
        }
    }
}

// --- Fallback platform stub (macOS / BSD) -----------------------------------

#[cfg(not(any(target_os = "linux", windows)))]
mod platform {
    use super::{AsyncBatchOutcome, MissTask, OpenedShardFile, ReadOp};
    use crate::error::Result;

    pub(super) struct PlatformAsyncReader;

    impl PlatformAsyncReader {
        pub(super) fn try_new(_files: &[OpenedShardFile]) -> Option<Self> {
            None
        }

        pub(super) fn read_ops(
            &mut self,
            _files: &[OpenedShardFile],
            _ops: &[ReadOp],
            _misses: &[MissTask],
            _row_bytes: usize,
            _dst: &mut [u8],
        ) -> Result<AsyncBatchOutcome> {
            Ok(AsyncBatchOutcome::FallbackAll)
        }
    }
}

/// High-QD async random-page reader for `IndexedFileTensor`:
/// - Linux: `io_uring` (QD 128, 2 MiB registered aligned buffer + registered FDs)
/// - Windows: `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP (QD 128)
/// - Fallback (1-op, buffered, restricted containers, other OS): shared `IoPool`
pub(crate) struct AsyncPageReader {
    inner: Option<Mutex<platform::PlatformAsyncReader>>,
}

impl AsyncPageReader {
    pub(crate) fn new(files: &[OpenedShardFile]) -> Self {
        Self {
            inner: platform::PlatformAsyncReader::try_new(files).map(Mutex::new),
        }
    }

    pub(crate) fn read_ops(
        &self,
        files: &[OpenedShardFile],
        ops: &[ReadOp],
        misses: &[MissTask],
        row_bytes: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        verify_miss_bounds(misses, row_bytes, dst.len())?;
        // Single op avoids mutex acquisition and runs directly on the caller thread.
        if ops.len() == 1 {
            return read_ops_via_pool(files, ops, None, misses, row_bytes, dst);
        }
        if let Some(ref locked) = self.inner {
            let outcome = locked.lock().read_ops(files, ops, misses, row_bytes, dst)?;
            // Ring mutex is released before executing any `IoPool` fallback.
            return match outcome {
                AsyncBatchOutcome::Done => Ok(()),
                AsyncBatchOutcome::FallbackAll => {
                    read_ops_via_pool(files, ops, None, misses, row_bytes, dst)
                }
                AsyncBatchOutcome::FallbackOps(fallback) => {
                    read_ops_via_pool(files, ops, Some(&fallback), misses, row_bytes, dst)
                }
            };
        }
        read_ops_via_pool(files, ops, None, misses, row_bytes, dst)
    }
}
