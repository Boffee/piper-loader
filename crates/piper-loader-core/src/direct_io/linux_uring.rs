use std::borrow::Borrow;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};

use io_uring::{IoUring, opcode, squeue, types};

use super::os::OpenedShardFile;
use super::plan::{
    AsyncBatchOutcome, AsyncSlots, MAX_ASYNC_QUEUE_DEPTH, ReadOperation, ReadSpan,
    partition_operations,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::AlignedRegion;

const MAX_REGISTERED_FILES: usize = 1024;

#[inline]
fn build_read_sqe(
    file: &OpenedShardFile,
    local_file_index: u32,
    operation: ReadOperation,
    slot_pointer: *mut u8,
    slot: usize,
    fixed_files: bool,
    fixed_buffers: bool,
) -> squeue::Entry {
    let size_bytes = operation.aligned_bytes as u32;
    let entry = if fixed_buffers {
        if fixed_files {
            opcode::ReadFixed::new(types::Fixed(local_file_index), slot_pointer, size_bytes, 0)
                .offset(operation.aligned_start)
                .build()
        } else {
            let fd = types::Fd(file.primary.as_raw_fd());
            opcode::ReadFixed::new(fd, slot_pointer, size_bytes, 0)
                .offset(operation.aligned_start)
                .build()
        }
    } else if fixed_files {
        opcode::Read::new(types::Fixed(local_file_index), slot_pointer, size_bytes)
            .offset(operation.aligned_start)
            .build()
    } else {
        let fd = types::Fd(file.primary.as_raw_fd());
        opcode::Read::new(fd, slot_pointer, size_bytes)
            .offset(operation.aligned_start)
            .build()
    };
    entry.user_data(slot as u64)
}

pub(super) struct PlatformAsyncReader {
    /// Declared BEFORE `buffer` so the ring closes before unmapping `buffer` on Drop.
    ring: IoUring,
    buffer: Option<AlignedRegion>,
    slot_bytes: usize,
    queue_depth: usize,
    min_complete: usize,
    fixed_files: bool,
    fixed_buffers: bool,
    poisoned: bool,
}

struct RingDrainGuard<'a> {
    ring: &'a mut IoUring,
    in_flight: &'a mut usize,
    poisoned: &'a mut bool,
}

impl Drop for RingDrainGuard<'_> {
    fn drop(&mut self) {
        if *self.poisoned {
            return;
        }
        while *self.in_flight > 0 {
            // Reap any CQEs already sitting in the completion ring before waiting.
            for _ in self.ring.completion() {
                *self.in_flight = self.in_flight.saturating_sub(1);
            }
            if *self.in_flight == 0 {
                break;
            }
            match self.ring.submit_and_wait(1) {
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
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
            std::mem::forget(self.buffer.take());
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
    fn try_new_inner(
        fixed_file_fds: Option<&[i32]>,
        slot_bytes: usize,
        queue_depth: usize,
        min_complete: usize,
    ) -> Option<Self> {
        if cfg!(miri)
            || slot_bytes == 0
            || slot_bytes > i32::MAX as usize
            || queue_depth == 0
            || queue_depth > MAX_ASYNC_QUEUE_DEPTH
        {
            return None;
        }
        let total_bytes = queue_depth.checked_mul(slot_bytes)?;
        // Allocate `buffer` BEFORE `ring` so any unexpected unwind drops `ring` before `buffer`.
        let mut buffer = AlignedRegion::allocate(total_bytes).ok()?;
        let ring = IoUring::new((queue_depth * 2) as u32).ok()?;
        let iov = libc::iovec {
            iov_base: buffer.as_mut_pointer().cast(),
            iov_len: buffer.size_bytes(),
        };
        // SAFETY: `buffer` is owned by `Self` and dropped strictly after `ring` (or forgotten
        // if draining fails), keeping the registered iovec valid for the ring's lifetime.
        let fixed_buffers = unsafe { ring.submitter().register_buffers(&[iov]) }.is_ok();
        let fixed_files = fixed_file_fds.is_some_and(|fds| {
            !fds.is_empty()
                && fds.len() <= MAX_REGISTERED_FILES
                && ring.submitter().register_files(fds).is_ok()
        });
        Some(Self {
            ring,
            buffer: Some(buffer),
            slot_bytes,
            queue_depth,
            min_complete: min_complete.max(1),
            fixed_files,
            fixed_buffers,
            poisoned: false,
        })
    }

    pub(super) fn try_new(
        files: &[OpenedShardFile],
        slot_bytes: usize,
        queue_depth: usize,
        min_complete: usize,
    ) -> Option<Self> {
        if !files
            .iter()
            .any(|file| file.primary_is_direct.load(Ordering::Relaxed))
        {
            return None;
        }
        let fds: Vec<i32> = files.iter().map(|file| file.primary.as_raw_fd()).collect();
        Self::try_new_inner(Some(&fds), slot_bytes, queue_depth, min_complete)
    }

    pub(super) fn try_new_dynamic(
        slot_bytes: usize,
        queue_depth: usize,
        min_complete: usize,
    ) -> Option<Self> {
        Self::try_new_inner(None, slot_bytes, queue_depth, min_complete)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_operations<F: Borrow<OpenedShardFile>>(
        &mut self,
        files: &[F],
        file_index_base: usize,
        operations: &[ReadOperation],
        spans: &[ReadSpan],
        destination: &mut [u8],
        cancel: Option<&AtomicBool>,
    ) -> Result<AsyncBatchOutcome> {
        if self.poisoned || self.buffer.is_none() {
            return Ok(AsyncBatchOutcome::FallbackAll);
        }
        debug_assert!(!self.fixed_files || file_index_base == 0);
        let slot_bytes = self.slot_bytes;
        let queue_depth = self.queue_depth;
        let min_complete = self.min_complete;
        let (eligible, mut fallback) =
            partition_operations(operations, files, file_index_base, slot_bytes, |_, _| true);
        if eligible.is_empty() {
            return Ok(AsyncBatchOutcome::FallbackOperations(fallback));
        }

        let buffer_base = self
            .buffer
            .as_mut()
            .expect("buffer checked above")
            .as_mut_pointer();
        let mut slots = AsyncSlots::new(queue_depth, slot_bytes);
        let (mut next_submit, mut completed, mut in_flight) = (0usize, 0usize, 0usize);
        let (fixed_files, fixed_buffers) = (self.fixed_files, self.fixed_buffers);

        let guard = RingDrainGuard {
            ring: &mut self.ring,
            in_flight: &mut in_flight,
            poisoned: &mut self.poisoned,
        };

        while completed < eligible.len() {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                // `RingDrainGuard::drop` drains all already-in-flight SQEs before returning.
                return Err(LoaderError::State("transfer cancelled".into()));
            }
            {
                let mut submission_queue = guard.ring.submission();
                while next_submit < eligible.len()
                    && *guard.in_flight < queue_depth
                    && !submission_queue.is_full()
                {
                    let operation_index = eligible[next_submit];
                    let operation = operations[operation_index];
                    let local_file_index = operation.file_index as usize - file_index_base;
                    let slot = slots.take(operation_index);
                    // SAFETY: `slot < queue_depth` and `operation.aligned_bytes <= slot_bytes`,
                    // so `[slot * slot_bytes .. +operation.aligned_bytes]` is exclusively owned
                    // by this in-flight SQE inside `self.buffer` until its CQE is reaped.
                    let slot_pointer = unsafe { buffer_base.add(slot * slot_bytes) };
                    let entry = build_read_sqe(
                        files[local_file_index].borrow(),
                        local_file_index as u32,
                        operation,
                        slot_pointer,
                        slot,
                        fixed_files,
                        fixed_buffers,
                    );
                    // SAFETY: `slot_pointer` stays live until CQE completion (`RingDrainGuard`),
                    // and `files` stays live for the duration of this call.
                    unsafe { submission_queue.push(&entry).expect("sq checked non-full") };
                    next_submit += 1;
                    *guard.in_flight += 1;
                }
            }

            let want = if next_submit == eligible.len() || *guard.in_flight >= queue_depth {
                (*guard.in_flight).clamp(1, min_complete)
            } else {
                1
            };
            loop {
                match guard.ring.submit_and_wait(want) {
                    Ok(_) => break,
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(error.into()),
                }
            }

            for cqe in guard.ring.completion() {
                // Decrement immediately: `CompletionQueue::next` already popped this CQE.
                *guard.in_flight = guard.in_flight.saturating_sub(1);
                completed += 1;
                let slot = cqe.user_data() as usize;
                if !slots.is_in_flight(slot) {
                    *guard.poisoned = true;
                    return Err(LoaderError::State(
                        "io_uring returned unexpected completion user_data".into(),
                    ));
                }
                let got = usize::try_from(cqe.result()).ok();
                // SAFETY: CQE completed for `slot` within `self.buffer`.
                unsafe {
                    slots.finish(
                        slot,
                        got,
                        buffer_base,
                        files,
                        file_index_base,
                        operations,
                        spans,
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
