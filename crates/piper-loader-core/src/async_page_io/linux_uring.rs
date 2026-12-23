use std::os::unix::io::AsRawFd;
use std::sync::atomic::Ordering;

use io_uring::{IoUring, opcode, squeue, types};

use super::{
    ASYNC_QUEUE_DEPTH, AsyncBatchOutcome, AsyncSlots, MAX_ASYNC_OPERATION_BYTES, MissTask,
    OpenedShardFile, ReadOperation, partition_operations,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::AlignedRegion;

const MAX_REGISTERED_FILES: usize = 1024;

#[inline]
fn build_read_sqe(
    files: &[OpenedShardFile],
    operation: ReadOperation,
    slot_pointer: *mut u8,
    slot: usize,
    fixed_files: bool,
    fixed_buffers: bool,
) -> squeue::Entry {
    let size_bytes = operation.aligned_bytes as u32;
    let entry = if fixed_buffers {
        if fixed_files {
            opcode::ReadFixed::new(
                types::Fixed(operation.file_index),
                slot_pointer,
                size_bytes,
                0,
            )
            .offset(operation.aligned_start)
            .build()
        } else {
            let fd = types::Fd(files[operation.file_index as usize].primary.as_raw_fd());
            opcode::ReadFixed::new(fd, slot_pointer, size_bytes, 0)
                .offset(operation.aligned_start)
                .build()
        }
    } else if fixed_files {
        opcode::Read::new(types::Fixed(operation.file_index), slot_pointer, size_bytes)
            .offset(operation.aligned_start)
            .build()
    } else {
        let fd = types::Fd(files[operation.file_index as usize].primary.as_raw_fd());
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
    pub(super) fn try_new(files: &[OpenedShardFile]) -> Option<Self> {
        if !files
            .iter()
            .any(|file| file.primary_is_direct.load(Ordering::Relaxed))
        {
            return None;
        }
        // Allocate `buffer` BEFORE `ring` so any unexpected unwind drops `ring` before `buffer`.
        let mut buffer =
            AlignedRegion::allocate(ASYNC_QUEUE_DEPTH * MAX_ASYNC_OPERATION_BYTES).ok()?;
        let ring = IoUring::new((ASYNC_QUEUE_DEPTH * 2) as u32).ok()?;
        let iov = libc::iovec {
            iov_base: buffer.as_mut_pointer().cast(),
            iov_len: buffer.size_bytes(),
        };
        // SAFETY: `buffer` is owned by `Self` and dropped strictly after `ring` (or forgotten
        // if draining fails), keeping the registered iovec valid for the ring's lifetime.
        let fixed_buffers = unsafe { ring.submitter().register_buffers(&[iov]) }.is_ok();
        let fixed_files = !files.is_empty()
            && files.len() <= MAX_REGISTERED_FILES
            && ring
                .submitter()
                .register_files(
                    &files
                        .iter()
                        .map(|file| file.primary.as_raw_fd())
                        .collect::<Vec<_>>(),
                )
                .is_ok();
        Some(Self {
            ring,
            buffer: Some(buffer),
            fixed_files,
            fixed_buffers,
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
        if self.poisoned || self.buffer.is_none() {
            return Ok(AsyncBatchOutcome::FallbackAll);
        }
        let (eligible, mut fallback) = partition_operations(operations, files, |_, _| true);
        if eligible.is_empty() {
            return Ok(AsyncBatchOutcome::FallbackOperations(fallback));
        }

        let buffer_base = self
            .buffer
            .as_mut()
            .expect("buffer checked above")
            .as_mut_pointer();
        let mut slots = AsyncSlots::new();
        let (mut next_submit, mut completed, mut in_flight) = (0usize, 0usize, 0usize);
        let (fixed_files, fixed_buffers) = (self.fixed_files, self.fixed_buffers);

        let guard = RingDrainGuard {
            ring: &mut self.ring,
            in_flight: &mut in_flight,
            poisoned: &mut self.poisoned,
        };

        while completed < eligible.len() {
            {
                let mut submission_queue = guard.ring.submission();
                while next_submit < eligible.len()
                    && *guard.in_flight < ASYNC_QUEUE_DEPTH
                    && !submission_queue.is_full()
                {
                    let operation_index = eligible[next_submit];
                    let slot = slots.take(operation_index);
                    // SAFETY: `slot < ASYNC_QUEUE_DEPTH` and
                    // `operation.aligned_bytes <= MAX_ASYNC_OPERATION_BYTES`, so
                    // `[slot * MAX_ASYNC_OPERATION_BYTES .. +operation.aligned_bytes]` is
                    // exclusively owned by this in-flight SQE inside `self.buffer` until its CQE
                    // is reaped.
                    let slot_pointer = unsafe { buffer_base.add(slot * MAX_ASYNC_OPERATION_BYTES) };
                    let entry = build_read_sqe(
                        files,
                        operations[operation_index],
                        slot_pointer,
                        slot,
                        fixed_files,
                        fixed_buffers,
                    );
                    // SAFETY: `slot_pointer` stays live until CQE completion (`RingDrainGuard`),
                    // and `files` outlives `AsyncPageReader`.
                    unsafe { submission_queue.push(&entry).expect("sq checked non-full") };
                    next_submit += 1;
                    *guard.in_flight += 1;
                }
            }

            let want = if next_submit == eligible.len() || *guard.in_flight >= ASYNC_QUEUE_DEPTH {
                (*guard.in_flight).clamp(1, 16)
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
                if slot >= ASYNC_QUEUE_DEPTH || slots.num_free >= ASYNC_QUEUE_DEPTH {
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
