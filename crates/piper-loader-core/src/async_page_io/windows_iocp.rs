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
    CancelIoEx, CreateIoCompletionPort, GetQueuedCompletionStatusEx, OVERLAPPED, OVERLAPPED_ENTRY,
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
                    !unsafe { CreateIoCompletionPort(f.as_raw_handle() as HANDLE, iocp.0, idx, 0) }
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
                    slots.finish(slot, got, buf_base, files, ops, misses, dst, &mut fallback);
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
