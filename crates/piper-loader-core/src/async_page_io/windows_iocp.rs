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
    ASYNC_QUEUE_DEPTH, AsyncBatchOutcome, AsyncSlots, MAX_ASYNC_OPERATION_BYTES, MissTask,
    OpenedShardFile, ReadOperation, partition_operations,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::AlignedRegion;

const WINDOWS_INFINITE: u32 = u32::MAX;

struct OwnedWindowsHandle(HANDLE);

// SAFETY: An IOCP handle is thread-safe and uniquely owned by `OwnedWindowsHandle`.
unsafe impl Send for OwnedWindowsHandle {}

impl Drop for OwnedWindowsHandle {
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
    iocp: OwnedWindowsHandle,
    /// Wrapped in `UnsafeCell` so raw `*mut OVERLAPPED` pointers handed to Win32 `ReadFile`
    /// never alias an `&mut [OVERLAPPED]` while other slots are in flight.
    overlapped: Option<Box<[UnsafeCell<OVERLAPPED>; ASYNC_QUEUE_DEPTH]>>,
    buffer: Option<AlignedRegion>,
    poisoned: bool,
}

// SAFETY: `PlatformAsyncReader` is accessed exclusively under a `Mutex`, owns its IOCP handle,
// overlapped `File`s, heap-allocated `OVERLAPPED` array, and `AlignedRegion`, and never returns
// with un-drained kernel I/O referencing `overlapped` or `buffer` (leaking them if poisoned).
unsafe impl Send for PlatformAsyncReader {}

struct IocpDrainGuard<'a> {
    iocp: HANDLE,
    files: &'a [Option<File>],
    in_flight: &'a mut usize,
    poisoned: &'a mut bool,
}

impl Drop for IocpDrainGuard<'_> {
    fn drop(&mut self) {
        if *self.in_flight == 0 && !*self.poisoned {
            return;
        }
        for file in self.files.iter().flatten() {
            // SAFETY: `file` is a valid open overlapped file handle; null cancels all pending I/O.
            unsafe {
                let _ = CancelIoEx(file.as_raw_handle() as HANDLE, ptr::null());
            }
        }
        if *self.poisoned {
            return;
        }
        let mut entries = [OVERLAPPED_ENTRY::default(); 32];
        while *self.in_flight > 0 {
            let mut removed = 0u32;
            // SAFETY: `self.iocp` is valid and `entries` is writable for `entries.len()`.
            let ok = unsafe {
                GetQueuedCompletionStatusEx(
                    self.iocp,
                    entries.as_mut_ptr(),
                    entries.len() as u32,
                    &mut removed,
                    WINDOWS_INFINITE,
                    0,
                )
            };
            if ok == 0 || removed == 0 {
                *self.poisoned = true;
                break;
            }
            *self.in_flight = self.in_flight.saturating_sub(removed as usize);
        }
    }
}

impl Drop for PlatformAsyncReader {
    fn drop(&mut self) {
        if self.poisoned {
            // Never free OVERLAPPED structs or DMA buffers if kernel I/O could not be drained.
            std::mem::forget(self.overlapped.take());
            std::mem::forget(self.buffer.take());
        }
    }
}

impl PlatformAsyncReader {
    pub(super) fn try_new(files: &[OpenedShardFile]) -> Option<Self> {
        if !files
            .iter()
            .any(|file| file.primary_is_direct.load(Ordering::Relaxed))
        {
            return None;
        }
        // SAFETY: Creating a fresh standalone IOCP with `INVALID_HANDLE_VALUE`.
        let raw_iocp =
            unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, ptr::null_mut(), 0, 1) };
        if raw_iocp.is_null() {
            return None;
        }
        let iocp = OwnedWindowsHandle(raw_iocp);

        let mut overlapped_files = Vec::with_capacity(files.len());
        let mut opened_any = false;
        for (index, shard) in files.iter().enumerate() {
            let opened = shard
                .primary_is_direct
                .load(Ordering::Relaxed)
                .then(|| {
                    std::fs::OpenOptions::new()
                        .read(true)
                        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
                        .open(&shard.fingerprint.path)
                        .ok()
                        .filter(|file| file.metadata().is_ok_and(|metadata| metadata.is_file()))
                        .filter(|file| shard.fingerprint.validate_open_file(file).is_ok())
                })
                .flatten()
                .filter(|file| {
                    // SAFETY: Associates valid overlapped handle `file` with `iocp.0`.
                    !unsafe {
                        CreateIoCompletionPort(file.as_raw_handle() as HANDLE, iocp.0, index, 0)
                    }
                    .is_null()
                });
            opened_any |= opened.is_some();
            overlapped_files.push(opened);
        }
        if !opened_any {
            return None;
        }
        let buffer = AlignedRegion::allocate(ASYNC_QUEUE_DEPTH * MAX_ASYNC_OPERATION_BYTES).ok()?;
        let overlapped = Box::new(std::array::from_fn(|_| {
            UnsafeCell::new(OVERLAPPED::default())
        }));
        Some(Self {
            overlapped_files,
            iocp,
            overlapped: Some(overlapped),
            buffer: Some(buffer),
            poisoned: false,
        })
    }

    pub(super) fn read_operations(
        &mut self,
        files: &[OpenedShardFile],
        operations: &[ReadOperation],
        misses: &[MissTask],
        destination: &mut [u8],
    ) -> Result<AsyncBatchOutcome> {
        if self.poisoned || self.buffer.is_none() || self.overlapped.is_none() {
            return Ok(AsyncBatchOutcome::FallbackAll);
        }
        let overlapped_files = &self.overlapped_files;
        let (eligible, mut fallback) = partition_operations(operations, files, |operation, _| {
            overlapped_files[operation.file_index as usize].is_some()
        });
        if eligible.is_empty() {
            return Ok(AsyncBatchOutcome::FallbackOperations(fallback));
        }

        let buffer_base = self
            .buffer
            .as_mut()
            .expect("buffer checked")
            .as_mut_pointer();
        // Shared `&[UnsafeCell<OVERLAPPED>]` so no `&mut [OVERLAPPED]` aliases kernel writes.
        let overlapped_slice = self.overlapped.as_ref().expect("overlapped checked");
        let overlapped_base = overlapped_slice[0].get() as usize;
        let overlapped_stride = std::mem::size_of::<UnsafeCell<OVERLAPPED>>();
        let mut slots = AsyncSlots::new();
        let (mut next_submit, mut in_flight) = (0usize, 0usize);

        let guard = IocpDrainGuard {
            iocp: self.iocp.0,
            files: &self.overlapped_files,
            in_flight: &mut in_flight,
            poisoned: &mut self.poisoned,
        };

        let mut entries = [OVERLAPPED_ENTRY::default(); 32];
        while next_submit < eligible.len() || *guard.in_flight > 0 {
            while next_submit < eligible.len() && *guard.in_flight < ASYNC_QUEUE_DEPTH {
                let operation_index = eligible[next_submit];
                let operation = operations[operation_index];
                let slot = slots.take(operation_index);
                next_submit += 1;

                let mut overlapped = OVERLAPPED::default();
                overlapped.Anonymous.Anonymous.Offset = operation.aligned_start as u32;
                overlapped.Anonymous.Anonymous.OffsetHigh = (operation.aligned_start >> 32) as u32;
                let overlapped_pointer = overlapped_slice[slot].get();
                let handle = guard.files[operation.file_index as usize]
                    .as_ref()
                    .expect("overlapped handle checked")
                    .as_raw_handle() as HANDLE;
                // SAFETY: `slot` is idle, `overlapped_pointer` is heap-pinned, and `IocpDrainGuard`
                // drains every accepted read before `overlapped_slice` or `buffer` can drop.
                let ok = unsafe {
                    ptr::write(overlapped_pointer, overlapped);
                    ReadFile(
                        handle,
                        buffer_base.add(slot * MAX_ASYNC_OPERATION_BYTES),
                        operation.aligned_bytes as u32,
                        ptr::null_mut(),
                        overlapped_pointer,
                    )
                };
                // SAFETY: Called immediately on the same thread after `ReadFile` returned `0`.
                let pending = ok != 0 || unsafe { GetLastError() } == ERROR_IO_PENDING;
                if pending {
                    *guard.in_flight += 1;
                } else {
                    slots.release(slot);
                    fallback.push(operation_index);
                }
            }
            if *guard.in_flight == 0 {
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
                    WINDOWS_INFINITE,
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
            *guard.in_flight = guard.in_flight.saturating_sub(removed as usize);

            for entry in &entries[..removed as usize] {
                let overlapped_address = entry.lpOverlapped as usize;
                if overlapped_address < overlapped_base
                    || !(overlapped_address - overlapped_base).is_multiple_of(overlapped_stride)
                    || (overlapped_address - overlapped_base) / overlapped_stride
                        >= ASYNC_QUEUE_DEPTH
                    || slots.num_free >= ASYNC_QUEUE_DEPTH
                {
                    *guard.poisoned = true;
                    return Err(LoaderError::State(
                        "IOCP returned unexpected OVERLAPPED pointer".into(),
                    ));
                }
                let slot = (overlapped_address - overlapped_base) / overlapped_stride;
                // `IO_STATUS_BLOCK.Status` is a 32-bit NTSTATUS in low 32 bits (`0` = SUCCESS).
                let got = ((entry.Internal as u32) == 0)
                    .then_some(entry.dwNumberOfBytesTransferred as usize);
                // SAFETY: Completion arrived for `slot` within `self.buffer`.
                unsafe {
                    slots.finish(
                        slot,
                        got,
                        buffer_base,
                        files,
                        operations,
                        misses,
                        destination,
                        &mut fallback,
                    );
                }
            }
        }
        drop(guard);

        Ok(if fallback.is_empty() {
            AsyncBatchOutcome::Done
        } else {
            AsyncBatchOutcome::FallbackOperations(fallback)
        })
    }
}
