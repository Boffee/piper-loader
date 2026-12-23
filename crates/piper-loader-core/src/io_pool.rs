use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;

use parking_lot::{Condvar, Mutex};

use crate::error::{LoaderError, Result};
use crate::host_memory::{AlignedRegion, get_os_page_bytes};

const DEFAULT_MAX_WORKERS: usize = if cfg!(miri) { 3 } else { 16 };
const MAX_RETAINED_BOUNCE_BYTES: usize = 1024 * 1024;

static GLOBAL_IO_POOL: OnceLock<IoPool> = OnceLock::new();

thread_local! {
    static CALLER_SCRATCH: RefCell<WorkerScratch> = const { RefCell::new(WorkerScratch::new()) };
}

/// Per-worker reusable aligned bounce buffer for `O_DIRECT` / `FILE_FLAG_NO_BUFFERING`
/// positional reads.
#[derive(Default)]
pub struct WorkerScratch {
    bounce: Option<AlignedRegion>,
}

impl WorkerScratch {
    #[must_use]
    pub const fn new() -> Self {
        Self { bounce: None }
    }

    /// Ensure the worker's aligned bounce buffer is at least `aligned_bytes` bytes
    /// and return a mutable slice of exactly `aligned_bytes` bytes.
    pub fn prepare_bounce_mut(&mut self, aligned_bytes: usize) -> Result<&mut [u8]> {
        let page = get_os_page_bytes().max(4096);
        let max_bytes = (isize::MAX as usize) - (page - 1);
        if aligned_bytes == 0 || aligned_bytes > max_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce buffer size {aligned_bytes} must be in 1..={max_bytes}"
            )));
        }
        if self
            .bounce
            .as_ref()
            .is_none_or(|buffer| buffer.size_bytes() < aligned_bytes)
        {
            self.bounce = Some(AlignedRegion::allocate(aligned_bytes)?);
        }
        let region = self.bounce.as_mut().expect("bounce allocated above");
        // SAFETY: `region` is exclusively owned by this worker and
        // `aligned_bytes <= region.size_bytes() <= isize::MAX`.
        Ok(unsafe { std::slice::from_raw_parts_mut(region.as_mut_pointer(), aligned_bytes) })
    }

    fn trim_oversized(&mut self) {
        if self
            .bounce
            .as_ref()
            .is_some_and(|buffer| buffer.size_bytes() > MAX_RETAINED_BOUNCE_BYTES)
        {
            self.bounce = None;
        }
    }
}

type ErasedTaskCallback = dyn Fn(usize, &mut WorkerScratch) -> Result<()> + Sync + 'static;

/// Wrapper allowing disjoint raw destination pointers to be shared across [`IoPool::run_parallel`]
/// worker closures.
///
/// Callers must verify that every worker writes to strictly disjoint, in-bounds byte ranges of
/// a destination buffer that outlives the [`IoPool::run_parallel`] call.
#[derive(Clone, Copy)]
pub(crate) struct SendMutPointer(pub(crate) *mut u8);

// SAFETY: Callers verify disjoint destination byte ranges per worker and `IoPool::run_parallel`
// drains all workers before the backing destination buffer can be dropped or re-borrowed.
unsafe impl Send for SendMutPointer {}
// SAFETY: Same disjoint-range and worker-drain invariant as `Send` above.
unsafe impl Sync for SendMutPointer {}

struct PoolJob {
    /// Lifetime-erased borrowed closure; strictly valid until `ScopeGuard::drop`
    /// removes this job from the queue and drains `active_workers` to 0.
    callback: *const ErasedTaskCallback,
    num_tasks: usize,
    tasks_per_batch: usize,
    next_index: AtomicUsize,
    has_error: AtomicBool,
    first_error: Mutex<Option<LoaderError>>,
    active_workers: Mutex<usize>,
    done_condvar: Condvar,
}

// SAFETY: `callback` points to a `Sync` closure whose stack frame outlives all workers
// touching this `PoolJob` (enforced by `ScopeGuard::drop`).
unsafe impl Send for PoolJob {}
// SAFETY: Shared fields use atomics/mutexes, and `callback` is `Sync` and outlives all workers.
unsafe impl Sync for PoolJob {}

impl PoolJob {
    fn record_error(&self, error: LoaderError) {
        let mut first = self.first_error.lock();
        if first.is_none() {
            *first = Some(error);
        }
        self.has_error.store(true, Ordering::Release);
    }

    fn run_batches(&self, scratch: &mut WorkerScratch) {
        // SAFETY: Caller's `ScopeGuard` guarantees `self.callback` remains valid while
        // this worker (or caller) executes.
        let callback = unsafe { &*self.callback };
        loop {
            if self.has_error.load(Ordering::Acquire) {
                return;
            }
            if self.next_index.load(Ordering::Relaxed) >= self.num_tasks {
                return;
            }
            let start = self
                .next_index
                .fetch_add(self.tasks_per_batch, Ordering::Relaxed);
            if start >= self.num_tasks {
                return;
            }
            let end = start
                .saturating_add(self.tasks_per_batch)
                .min(self.num_tasks);
            for index in start..end {
                if self.has_error.load(Ordering::Acquire) {
                    return;
                }
                if let Err(error) = callback(index, scratch) {
                    self.record_error(error);
                    return;
                }
            }
        }
    }
}

struct WorkerGuard<'a> {
    job: &'a PoolJob,
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        let mut active = self.job.active_workers.lock();
        *active -= 1;
        if *active == 0 {
            self.job.done_condvar.notify_all();
        }
    }
}

struct ScopeGuard<'a> {
    pool: &'a IoPool,
    job: &'a Arc<PoolJob>,
    completed_normally: bool,
}

impl Drop for ScopeGuard<'_> {
    fn drop(&mut self) {
        if !self.completed_normally {
            // Unwinding: abort any remaining worker iterations early before draining.
            self.job.has_error.store(true, Ordering::Release);
        }
        {
            let mut queue = self.pool.queue.lock();
            queue.retain(|entry| !Arc::ptr_eq(entry, self.job));
        }
        // Wait for every worker that acquired this job before returning/unwinding.
        let mut active = self.job.active_workers.lock();
        while *active > 0 {
            self.job.done_condvar.wait(&mut active);
        }
    }
}

/// Process-wide parallel positional I/O worker pool shared across loaders.
///
/// Callers participate on their own thread alongside pool workers, so concurrent
/// callers can never deadlock even when all background workers are busy.
pub struct IoPool {
    queue: Arc<Mutex<VecDeque<Arc<PoolJob>>>>,
    work_condvar: Arc<Condvar>,
    num_workers: usize,
}

struct CallerScratchGuard<'a>(&'a mut WorkerScratch);

impl Drop for CallerScratchGuard<'_> {
    fn drop(&mut self) {
        self.0.trim_oversized();
    }
}

impl IoPool {
    /// Return the lazily initialized process-wide I/O worker pool.
    #[must_use]
    pub fn get_global() -> &'static Self {
        GLOBAL_IO_POOL.get_or_init(Self::create_default)
    }

    /// Run `callback` with this thread's reusable [`WorkerScratch`] (avoiding per-call
    /// aligned bounce allocation/munmap), trimming oversized buffers on exit.
    pub fn with_caller_scratch<R, F>(&self, callback: F) -> R
    where
        F: FnOnce(&mut WorkerScratch) -> R,
    {
        CALLER_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                let trim = CallerScratchGuard(&mut guard);
                callback(trim.0)
            } else {
                let mut scratch = WorkerScratch::new();
                callback(&mut scratch)
            }
        })
    }

    fn create_default() -> Self {
        let target = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, DEFAULT_MAX_WORKERS);
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let work_condvar = Arc::new(Condvar::new());
        let mut spawned = 0usize;
        for index in 1..target {
            let shared_queue = Arc::clone(&queue);
            let shared_condvar = Arc::clone(&work_condvar);
            if thread::Builder::new()
                .name(format!("piper-io-{index}"))
                .spawn(move || run_worker_loop(shared_queue, shared_condvar))
                .is_ok()
            {
                spawned += 1;
            }
        }
        Self {
            queue,
            work_condvar,
            num_workers: 1 + spawned,
        }
    }

    #[must_use]
    pub const fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// Execute `callback(index, &mut scratch)` for every `index` in `0..num_tasks` in parallel,
    /// stopping early on the first error.
    pub fn run_parallel<F>(
        &self,
        num_tasks: usize,
        tasks_per_batch: usize,
        callback: F,
    ) -> Result<()>
    where
        F: Fn(usize, &mut WorkerScratch) -> Result<()> + Sync,
    {
        if num_tasks == 0 {
            return Ok(());
        }
        if num_tasks > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "run_parallel num_tasks exceeds isize::MAX".into(),
            ));
        }
        let effective_tasks_per_batch = tasks_per_batch.clamp(1, 64);
        let num_batches = num_tasks.div_ceil(effective_tasks_per_batch);
        if num_batches <= 1 || self.num_workers == 1 {
            return self.with_caller_scratch(|local_scratch| {
                for index in 0..num_tasks {
                    callback(index, local_scratch)?;
                }
                Ok(())
            });
        }

        let trait_object: &(dyn Fn(usize, &mut WorkerScratch) -> Result<()> + Sync) = &callback;
        // SAFETY: `ScopeGuard::drop` removes `job` from `self.queue` and waits until
        // `active_workers == 0` before this function returns or unwinds, so workers
        // can never dereference `erased` past `callback`'s lifetime.
        let erased: *const ErasedTaskCallback = unsafe {
            std::mem::transmute::<
                *const (dyn Fn(usize, &mut WorkerScratch) -> Result<()> + Sync),
                *const ErasedTaskCallback,
            >(trait_object as *const _)
        };
        let job = Arc::new(PoolJob {
            callback: erased,
            num_tasks,
            tasks_per_batch: effective_tasks_per_batch,
            next_index: AtomicUsize::new(0),
            has_error: AtomicBool::new(false),
            first_error: Mutex::new(None),
            active_workers: Mutex::new(0),
            done_condvar: Condvar::new(),
        });
        let mut guard = ScopeGuard {
            pool: self,
            job: &job,
            completed_normally: false,
        };
        {
            let mut queue = self.queue.lock();
            queue.push_back(Arc::clone(&job));
            let needed = (num_batches - 1).min(self.num_workers - 1);
            if needed >= self.num_workers - 1 {
                self.work_condvar.notify_all();
            } else {
                for _ in 0..needed {
                    self.work_condvar.notify_one();
                }
            }
        }
        self.with_caller_scratch(|local_scratch| {
            job.run_batches(local_scratch);
        });
        guard.completed_normally = true;
        drop(guard);
        if let Some(error) = job.first_error.lock().take() {
            return Err(error);
        }
        Ok(())
    }
}

fn run_worker_loop(queue: Arc<Mutex<VecDeque<Arc<PoolJob>>>>, work_condvar: Arc<Condvar>) {
    let mut scratch = WorkerScratch::default();
    loop {
        let job = {
            let mut guard = queue.lock();
            loop {
                // Pick the front job that still has unclaimed tasks; drop finished ones.
                let mut picked = None;
                while let Some(front) = guard.front() {
                    if front.has_error.load(Ordering::Acquire)
                        || front.next_index.load(Ordering::Relaxed) >= front.num_tasks
                    {
                        guard.pop_front();
                        continue;
                    }
                    *front.active_workers.lock() += 1;
                    picked = Some(Arc::clone(front));
                    break;
                }
                if let Some(selected) = picked {
                    break selected;
                }
                scratch.trim_oversized();
                work_condvar.wait(&mut guard);
            }
        };
        let _done = WorkerGuard { job: &job };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            job.run_batches(&mut scratch);
        }))
        .is_err()
        {
            job.record_error(LoaderError::State("shared I/O pool worker panicked".into()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_batches_and_concurrent_callers_succeed() {
        let pool = IoPool::get_global();
        let num_tasks = if cfg!(miri) { 32usize } else { 200 };
        let task_bytes = if cfg!(miri) { 4usize } else { 16 };
        let mut threads = Vec::new();
        for thread_index in 0..4usize {
            threads.push(thread::spawn(move || {
                let mut buffer = vec![0u8; num_tasks * task_bytes];
                let base = SendMutPointer(buffer.as_mut_ptr());
                pool.run_parallel(num_tasks, 4, |index, _| {
                    let pointer = base;
                    // SAFETY: Each `index` in `0..num_tasks` is claimed once and targets a disjoint
                    // `task_bytes`-byte slice of `buffer`.
                    let destination = unsafe {
                        std::slice::from_raw_parts_mut(
                            pointer.0.add(index * task_bytes),
                            task_bytes,
                        )
                    };
                    for (offset, byte) in destination.iter_mut().enumerate() {
                        *byte = ((thread_index * 37 + index * 13 + offset) & 0xFF) as u8;
                    }
                    Ok(())
                })
                .unwrap();
                for index in 0..num_tasks {
                    for offset in 0..task_bytes {
                        assert_eq!(
                            buffer[index * task_bytes + offset],
                            ((thread_index * 37 + index * 13 + offset) & 0xFF) as u8
                        );
                    }
                }
            }));
        }
        for handle in threads {
            handle.join().unwrap();
        }
    }

    #[test]
    fn error_propagates_and_worker_scratch_reuses_bounce() {
        let pool = IoPool::get_global();
        let error = pool
            .run_parallel(64, 2, |index, _| {
                if index == 17 {
                    return Err(LoaderError::InvalidArgument("boom".into()));
                }
                Ok(())
            })
            .unwrap_err();
        assert!(error.to_string().contains("boom"));

        let mut scratch = WorkerScratch::default();
        let pointer1 = scratch.prepare_bounce_mut(4096).unwrap().as_ptr();
        let pointer2 = scratch.prepare_bounce_mut(4096).unwrap().as_ptr();
        assert_eq!(pointer1, pointer2);
    }
}
