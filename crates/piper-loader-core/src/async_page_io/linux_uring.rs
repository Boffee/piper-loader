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

            let want = if next_submit == eligible.len() || *guard.inflight >= ASYNC_QUEUE_DEPTH {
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
