use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;

use parking_lot::{Condvar, Mutex};

use crate::error::{LoaderError, Result};
use crate::host_memory::{AlignedRegion, os_page_size};

const DEFAULT_MAX_WORKERS: usize = 16;
const MAX_RETAINED_BOUNCE_BYTES: usize = 1024 * 1024;

static GLOBAL_IO_POOL: OnceLock<IoPool> = OnceLock::new();
static NEXT_BATCH_UID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static CALLER_SCRATCH: RefCell<WorkerScratch> = const { RefCell::new(WorkerScratch::new()) };
}

#[derive(Debug, Clone, Copy)]
struct CachedPage {
    batch_uid: u64,
    file_uid: u64,
    aligned_start: u64,
    valid_len: usize,
}

/// Per-worker reusable aligned bounce buffer and intra-batch 4 KiB page cache
/// for `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` positional reads.
#[derive(Default)]
pub struct WorkerScratch {
    bounce: Option<AlignedRegion>,
    cached_page: Option<CachedPage>,
}

impl WorkerScratch {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bounce: None,
            cached_page: None,
        }
    }

    /// Try copying `[prefix..span_end)` from this worker's cached aligned page
    /// if `(batch_uid, file_uid, aligned_start)` matches and `valid_len >= span_end`.
    #[inline]
    pub fn try_copy_cached_page(
        &self,
        batch_uid: u64,
        file_uid: u64,
        aligned_start: u64,
        prefix: usize,
        span_end: usize,
        dst: &mut [u8],
    ) -> bool {
        if prefix > span_end || dst.len() != span_end - prefix {
            return false;
        }
        let Some(page) = self.cached_page else {
            return false;
        };
        if page.batch_uid != batch_uid
            || page.file_uid != file_uid
            || page.aligned_start != aligned_start
            || page.valid_len < span_end
        {
            return false;
        }
        let Some(ref region) = self.bounce else {
            return false;
        };
        if region.len() < span_end {
            return false;
        }
        // SAFETY: `region` is exclusively owned by this worker and `span_end <= region.len()`.
        let buf = unsafe { std::slice::from_raw_parts(region.as_ptr(), span_end) };
        dst.copy_from_slice(&buf[prefix..span_end]);
        true
    }

    /// Ensure the worker's aligned bounce buffer is at least `aligned_len` bytes
    /// and return a mutable slice of exactly `aligned_len` bytes.
    pub fn bounce_mut(&mut self, aligned_len: usize) -> Result<&mut [u8]> {
        self.cached_page = None;
        let page = os_page_size().max(4096);
        let max_len = (isize::MAX as usize) - (page - 1);
        if aligned_len == 0 || aligned_len > max_len {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce buffer size {aligned_len} must be in 1..={max_len}"
            )));
        }
        if self.bounce.as_ref().is_none_or(|b| b.len() < aligned_len) {
            self.bounce = Some(AlignedRegion::allocate(aligned_len)?);
        }
        let region = self.bounce.as_mut().expect("bounce allocated above");
        // SAFETY: `region` is exclusively owned by this worker and `aligned_len <= region.len() <= isize::MAX`.
        Ok(unsafe { std::slice::from_raw_parts_mut(region.as_mut_ptr(), aligned_len) })
    }

    /// Record the aligned page currently stored in the worker's bounce buffer.
    #[inline]
    pub fn record_cached_page(
        &mut self,
        batch_uid: u64,
        file_uid: u64,
        aligned_start: u64,
        valid_len: usize,
    ) {
        let clamped = self.bounce.as_ref().map_or(0, |b| valid_len.min(b.len()));
        self.cached_page = Some(CachedPage {
            batch_uid,
            file_uid,
            aligned_start,
            valid_len: clamped,
        });
    }

    #[inline]
    pub fn clear_cached_page(&mut self) {
        self.cached_page = None;
    }

    fn trim_oversized(&mut self) {
        self.cached_page = None;
        if self
            .bounce
            .as_ref()
            .is_some_and(|b| b.len() > MAX_RETAINED_BOUNCE_BYTES)
        {
            self.bounce = None;
        }
    }
}

type ErasedTaskFn = dyn Fn(usize, &mut WorkerScratch) -> Result<()> + Sync + 'static;

struct PoolJob {
    /// Lifetime-erased borrowed closure; strictly valid until `ScopeGuard::drop`
    /// removes this job from the queue and drains `active_workers` to 0.
    func: *const ErasedTaskFn,
    num_items: usize,
    chunk_size: usize,
    next_idx: AtomicUsize,
    has_err: AtomicBool,
    first_err: Mutex<Option<LoaderError>>,
    active_workers: Mutex<usize>,
    done_cvar: Condvar,
}

// SAFETY: `func` points to a `Sync` closure whose stack frame outlives all workers
// touching this `PoolJob` (enforced by `ScopeGuard::drop`).
unsafe impl Send for PoolJob {}
unsafe impl Sync for PoolJob {}

impl PoolJob {
    fn record_err(&self, err: LoaderError) {
        let mut first = self.first_err.lock();
        if first.is_none() {
            *first = Some(err);
        }
        self.has_err.store(true, Ordering::Release);
    }

    fn run_chunks(&self, scratch: &mut WorkerScratch) {
        // SAFETY: Caller's `ScopeGuard` guarantees `self.func` remains valid while
        // this worker (or caller) executes.
        let func = unsafe { &*self.func };
        loop {
            if self.has_err.load(Ordering::Acquire) {
                return;
            }
            if self.next_idx.load(Ordering::Relaxed) >= self.num_items {
                return;
            }
            let start = self.next_idx.fetch_add(self.chunk_size, Ordering::Relaxed);
            if start >= self.num_items {
                return;
            }
            let end = start.saturating_add(self.chunk_size).min(self.num_items);
            for idx in start..end {
                if self.has_err.load(Ordering::Acquire) {
                    return;
                }
                if let Err(err) = func(idx, scratch) {
                    self.record_err(err);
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
            self.job.done_cvar.notify_all();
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
            self.job.has_err.store(true, Ordering::Release);
        }
        {
            let mut queue = self.pool.queue.lock();
            queue.retain(|j| !Arc::ptr_eq(j, self.job));
        }
        // Wait for every worker that acquired this job before returning/unwinding.
        let mut active = self.job.active_workers.lock();
        while *active > 0 {
            self.job.done_cvar.wait(&mut active);
        }
    }
}

/// Process-wide parallel positional I/O worker pool shared across loaders.
///
/// Callers participate on their own thread alongside pool workers, so concurrent
/// callers can never deadlock even when all background workers are busy.
pub struct IoPool {
    queue: Arc<Mutex<VecDeque<Arc<PoolJob>>>>,
    work_cvar: Arc<Condvar>,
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
    pub fn global() -> &'static Self {
        GLOBAL_IO_POOL.get_or_init(Self::new_default)
    }

    /// Return a fresh monotonic batch ID for intra-batch page caching.
    #[must_use]
    pub fn next_batch_uid() -> u64 {
        NEXT_BATCH_UID.fetch_add(1, Ordering::Relaxed)
    }

    /// Run `f` with this thread's reusable [`WorkerScratch`] (avoiding per-call
    /// aligned bounce allocation/munmap), trimming oversized buffers on exit.
    pub fn with_caller_scratch<R, F>(&self, f: F) -> R
    where
        F: FnOnce(&mut WorkerScratch) -> R,
    {
        CALLER_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                let trim = CallerScratchGuard(&mut guard);
                f(trim.0)
            } else {
                let mut scratch = WorkerScratch::new();
                f(&mut scratch)
            }
        })
    }

    fn new_default() -> Self {
        let target = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, DEFAULT_MAX_WORKERS);
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let work_cvar = Arc::new(Condvar::new());
        let mut spawned = 0usize;
        for idx in 1..target {
            let q = Arc::clone(&queue);
            let cv = Arc::clone(&work_cvar);
            if thread::Builder::new()
                .name(format!("piper-io-{idx}"))
                .spawn(move || worker_loop(q, cv))
                .is_ok()
            {
                spawned += 1;
            }
        }
        Self {
            queue,
            work_cvar,
            num_workers: 1 + spawned,
        }
    }

    #[must_use]
    pub const fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// Execute `f(idx, &mut scratch)` for every `idx` in `0..num_items` in parallel,
    /// stopping early on the first error.
    pub fn parallel_for<F>(&self, num_items: usize, chunk_size: usize, f: F) -> Result<()>
    where
        F: Fn(usize, &mut WorkerScratch) -> Result<()> + Sync,
    {
        if num_items == 0 {
            return Ok(());
        }
        if num_items > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "parallel_for num_items exceeds isize::MAX".into(),
            ));
        }
        let eff_chunk = chunk_size.clamp(1, 64);
        let num_chunks = num_items.div_ceil(eff_chunk);
        if num_chunks <= 1 || self.num_workers == 1 {
            return self.with_caller_scratch(|local_scratch| {
                for idx in 0..num_items {
                    f(idx, local_scratch)?;
                }
                Ok(())
            });
        }

        let trait_obj: &(dyn Fn(usize, &mut WorkerScratch) -> Result<()> + Sync) = &f;
        // SAFETY: `ScopeGuard::drop` removes `job` from `self.queue` and waits until
        // `active_workers == 0` before this function returns or unwinds, so workers
        // can never dereference `erased` past `f`'s lifetime.
        let erased: *const ErasedTaskFn = unsafe {
            std::mem::transmute::<
                *const (dyn Fn(usize, &mut WorkerScratch) -> Result<()> + Sync),
                *const ErasedTaskFn,
            >(trait_obj as *const _)
        };
        let job = Arc::new(PoolJob {
            func: erased,
            num_items,
            chunk_size: eff_chunk,
            next_idx: AtomicUsize::new(0),
            has_err: AtomicBool::new(false),
            first_err: Mutex::new(None),
            active_workers: Mutex::new(0),
            done_cvar: Condvar::new(),
        });
        let mut guard = ScopeGuard {
            pool: self,
            job: &job,
            completed_normally: false,
        };
        {
            let mut q = self.queue.lock();
            q.push_back(Arc::clone(&job));
            let needed = (num_chunks - 1).min(self.num_workers - 1);
            if needed >= self.num_workers - 1 {
                self.work_cvar.notify_all();
            } else {
                for _ in 0..needed {
                    self.work_cvar.notify_one();
                }
            }
        }
        self.with_caller_scratch(|local_scratch| {
            job.run_chunks(local_scratch);
        });
        guard.completed_normally = true;
        drop(guard);
        if let Some(err) = job.first_err.lock().take() {
            return Err(err);
        }
        Ok(())
    }

    /// Split `buf` into fixed-size `item_bytes` disjoint slices and run
    /// `f(idx, item_slice, &mut scratch)` across `0..buf.len() / item_bytes` in parallel.
    pub fn parallel_for_chunks_mut<F>(
        &self,
        buf: &mut [u8],
        item_bytes: usize,
        chunk_size: usize,
        f: F,
    ) -> Result<()>
    where
        F: Fn(usize, &mut [u8], &mut WorkerScratch) -> Result<()> + Sync,
    {
        if item_bytes == 0 || !buf.len().is_multiple_of(item_bytes) {
            return Err(LoaderError::InvalidArgument(format!(
                "buffer length {} is not a multiple of non-zero item_bytes {item_bytes}",
                buf.len()
            )));
        }
        let num_items = buf.len() / item_bytes;
        if num_items == 0 {
            return Ok(());
        }
        #[derive(Clone, Copy)]
        struct SendMutPtr(*mut u8);
        // SAFETY: Disjoint index ranges guarantee unique mutable access per worker, and
        // `parallel_for` drains all workers before `buf` is released.
        unsafe impl Send for SendMutPtr {}
        unsafe impl Sync for SendMutPtr {}

        let base_ptr = SendMutPtr(buf.as_mut_ptr());
        self.parallel_for(num_items, chunk_size, |idx, scratch| {
            let ptr = base_ptr;
            // SAFETY: `idx < num_items` is handed out at most once across all workers,
            // preserving strict provenance from `buf.as_mut_ptr()`; `[idx * item_bytes .. (idx + 1) * item_bytes)`
            // is uniquely owned and lies strictly inside `buf`, which stays live until `parallel_for` drains.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(ptr.0.add(idx * item_bytes), item_bytes) };
            f(idx, slice, scratch)
        })
    }
}

fn worker_loop(queue: Arc<Mutex<VecDeque<Arc<PoolJob>>>>, work_cvar: Arc<Condvar>) {
    let mut scratch = WorkerScratch::default();
    loop {
        let job = {
            let mut q = queue.lock();
            loop {
                // Pick the front job that still has unclaimed items; drop finished ones.
                let mut picked = None;
                while let Some(front) = q.front() {
                    if front.has_err.load(Ordering::Acquire)
                        || front.next_idx.load(Ordering::Relaxed) >= front.num_items
                    {
                        q.pop_front();
                        continue;
                    }
                    *front.active_workers.lock() += 1;
                    picked = Some(Arc::clone(front));
                    break;
                }
                if let Some(j) = picked {
                    break j;
                }
                scratch.trim_oversized();
                work_cvar.wait(&mut q);
            }
        };
        let _done = WorkerGuard { job: &job };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            job.run_chunks(&mut scratch);
        }))
        .is_err()
        {
            job.record_err(LoaderError::State("shared I/O pool worker panicked".into()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_chunks_and_concurrent_callers_succeed() {
        let pool = IoPool::global();
        let mut threads = Vec::new();
        for tid in 0..4usize {
            threads.push(thread::spawn(move || {
                let mut buf = vec![0u8; 200 * 16];
                pool.parallel_for_chunks_mut(&mut buf, 16, 4, |idx, dst, _| {
                    for (b, byte) in dst.iter_mut().enumerate() {
                        *byte = ((tid * 37 + idx * 13 + b) & 0xFF) as u8;
                    }
                    Ok(())
                })
                .unwrap();
                for idx in 0..200usize {
                    for b in 0..16usize {
                        assert_eq!(buf[idx * 16 + b], ((tid * 37 + idx * 13 + b) & 0xFF) as u8);
                    }
                }
            }));
        }
        for h in threads {
            h.join().unwrap();
        }
    }

    #[test]
    fn error_propagates_and_worker_scratch_caches_page() {
        let pool = IoPool::global();
        let mut buf = vec![0u8; 64 * 8];
        let err = pool
            .parallel_for_chunks_mut(&mut buf, 8, 2, |idx, _, _| {
                if idx == 17 {
                    return Err(LoaderError::InvalidArgument("boom".into()));
                }
                Ok(())
            })
            .unwrap_err();
        assert!(err.to_string().contains("boom"));

        let mut scratch = WorkerScratch::default();
        let b = IoPool::next_batch_uid();
        {
            let page = scratch.bounce_mut(4096).unwrap();
            page[128..144].fill(0x5A);
        }
        scratch.record_cached_page(b, 42, 4096, 4096);
        let mut out = [0u8; 16];
        assert!(scratch.try_copy_cached_page(b, 42, 4096, 128, 144, &mut out));
        assert_eq!(out, [0x5A; 16]);
        // Different batch_uid or file_uid must miss.
        assert!(!scratch.try_copy_cached_page(b + 1, 42, 4096, 128, 144, &mut out));
        assert!(!scratch.try_copy_cached_page(b, 43, 4096, 128, 144, &mut out));
    }
}
