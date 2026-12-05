use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex, RwLock};

use crate::direct_io::{advise_random, open_file_maybe_direct, pread_direct_some, pread_exact};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, StreamHandle};
use crate::host_memory::{AlignedRegion, align_up, os_page_size};
use crate::row_cache::{RowCacheStats, S3FifoRowCache};
use crate::safetensors::{DType, FileFingerprint, SliceLayout, TensorSlice};
use crate::ticket_ring::TicketRing;

const DIRECT_ALIGNMENT: usize = 4096;
const DIRECT_ALIGNMENT_U64: u64 = DIRECT_ALIGNMENT as u64;
const DEFAULT_MAX_WORKERS: usize = 16;

/// Configuration for [`IndexedFileTensor`].
#[derive(Debug, Clone, Copy)]
pub struct IndexedFileTensorConfig {
    pub direct_io: bool,
    pub cache_bytes: usize,
    pub staging_rows: usize,
}

impl Default for IndexedFileTensorConfig {
    fn default() -> Self {
        Self {
            direct_io: true,
            cache_bytes: 0,
            staging_rows: 1024,
        }
    }
}

/// Observable runtime counters for [`IndexedFileTensor`].
#[derive(Debug, Clone, Copy, Default)]
pub struct IndexedFileTensorStats {
    pub total_rows: u64,
    pub row_bytes: usize,
    pub open_files: usize,
    pub cache: RowCacheStats,
    pub disk_reads: u64,
    pub deduped_rows: u64,
    pub closed: bool,
}

#[derive(Debug, Clone, Copy)]
struct ShardEntry {
    start_row: u64,
    end_row: u64,
    file_idx: u32,
    base_offset: u64,
    row_stride_bytes: u64,
}

struct OpenedShardFile {
    fp: FileFingerprint,
    primary: File,
    primary_is_direct: AtomicBool,
    fallback: OnceLock<File>,
}

impl OpenedShardFile {
    fn open(fp: FileFingerprint, direct_io: bool) -> Result<Self> {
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
        })
    }

    fn buffered_fallback(&self) -> Result<&File> {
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
struct MissTask {
    file_idx: u32,
    offset: u64,
    dst_offset: usize,
    row_id: u64,
}

// --- Persistent parallel I/O worker pool ------------------------------------

struct ActiveBatch {
    files: Arc<[OpenedShardFile]>,
    tasks_ptr: *const MissTask,
    num_tasks: usize,
    dst_ptr: *mut u8,
    row_bytes: usize,
    chunk_size: usize,
    next_idx: AtomicUsize,
    remaining_workers: AtomicUsize,
    has_err: AtomicBool,
    first_err: Mutex<Option<LoaderError>>,
}

impl ActiveBatch {
    fn record_err(&self, err: LoaderError) {
        let mut e = self.first_err.lock();
        if e.is_none() {
            *e = Some(err);
        }
        self.has_err.store(true, Ordering::Release);
    }
}

// SAFETY: `tasks_ptr` is read-only during `execute`, every `MissTask` owns a disjoint
// `[dst_offset, dst_offset + row_bytes)` slice in `dst_ptr`, and `BatchCleanupGuard`
// waits until `remaining_workers == 0` even on unwind.
unsafe impl Send for ActiveBatch {}
unsafe impl Sync for ActiveBatch {}

struct PoolState {
    generation: u64,
    batch: Option<Arc<ActiveBatch>>,
    shutdown: bool,
}

struct WorkerPool {
    state: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    num_workers: usize,
}

struct WorkerDoneGuard<'a> {
    batch: &'a ActiveBatch,
    state: &'a (Mutex<PoolState>, Condvar, Condvar),
}

impl Drop for WorkerDoneGuard<'_> {
    fn drop(&mut self) {
        if self.batch.remaining_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = self.state.0.lock();
            self.state.2.notify_one();
        }
    }
}

struct BatchCleanupGuard<'a> {
    batch: &'a ActiveBatch,
    state: &'a (Mutex<PoolState>, Condvar, Condvar),
}

impl Drop for BatchCleanupGuard<'_> {
    fn drop(&mut self) {
        let mut g = self.state.0.lock();
        while self.batch.remaining_workers.load(Ordering::Acquire) != 0 {
            self.state.2.wait(&mut g);
        }
        g.batch = None;
    }
}

impl WorkerPool {
    fn new(num_workers: usize) -> Result<Self> {
        let count = num_workers.max(1);
        let pool = Self {
            state: Arc::new((
                Mutex::new(PoolState {
                    generation: 0,
                    batch: None,
                    shutdown: false,
                }),
                Condvar::new(),
                Condvar::new(),
            )),
            handles: Mutex::new(Vec::with_capacity(count.saturating_sub(1))),
            num_workers: count,
        };
        for idx in 1..count {
            let st = Arc::clone(&pool.state);
            let h = thread::Builder::new()
                .name(format!("piper-idx-io-{idx}"))
                .spawn(move || worker_loop(st))?;
            pool.handles.lock().push(h);
        }
        Ok(pool)
    }

    fn execute(
        &self,
        files: &Arc<[OpenedShardFile]>,
        tasks: &[MissTask],
        dst: &mut [u8],
        row_bytes: usize,
        bounce: &mut Option<AlignedRegion>,
    ) -> Result<()> {
        if tasks.is_empty() {
            return Ok(());
        }
        if tasks.len() == 1 || self.num_workers == 1 {
            for t in tasks {
                read_row_into(
                    &files[t.file_idx as usize],
                    t.offset,
                    &mut dst[t.dst_offset..t.dst_offset + row_bytes],
                    bounce,
                )?;
            }
            return Ok(());
        }

        let batch = Arc::new(ActiveBatch {
            files: Arc::clone(files),
            tasks_ptr: tasks.as_ptr(),
            num_tasks: tasks.len(),
            dst_ptr: dst.as_mut_ptr(),
            row_bytes,
            chunk_size: if tasks.len() >= self.num_workers * 16 {
                8
            } else {
                1
            },
            next_idx: AtomicUsize::new(0),
            remaining_workers: AtomicUsize::new(self.num_workers - 1),
            has_err: AtomicBool::new(false),
            first_err: Mutex::new(None),
        });
        {
            let mut g = self.state.0.lock();
            g.generation = g.generation.wrapping_add(1);
            g.batch = Some(Arc::clone(&batch));
            self.state.1.notify_all();
        }
        let cleanup = BatchCleanupGuard {
            batch: &batch,
            state: &self.state,
        };
        run_batch_slice(&batch, bounce);
        drop(cleanup);
        if let Some(err) = batch.first_err.lock().take() {
            return Err(err);
        }
        Ok(())
    }

    fn shutdown(&self) {
        {
            let mut g = self.state.0.lock();
            if g.shutdown {
                return;
            }
            g.shutdown = true;
            g.generation = g.generation.wrapping_add(1);
            self.state.1.notify_all();
        }
        for h in std::mem::take(&mut *self.handles.lock()) {
            let _ = h.join();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(state: Arc<(Mutex<PoolState>, Condvar, Condvar)>) {
    let mut bounce: Option<AlignedRegion> = None;
    let mut seen_gen = 0u64;
    loop {
        let batch = {
            let mut g = state.0.lock();
            while !g.shutdown && g.generation == seen_gen {
                state.1.wait(&mut g);
            }
            if g.shutdown {
                return;
            }
            seen_gen = g.generation;
            g.batch.clone()
        };
        if let Some(b) = batch {
            let _done = WorkerDoneGuard {
                batch: &b,
                state: &state,
            };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_batch_slice(&b, &mut bounce);
            }))
            .is_err()
            {
                b.record_err(LoaderError::State("indexed I/O worker panicked".into()));
            }
        }
    }
}

fn run_batch_slice(batch: &ActiveBatch, bounce: &mut Option<AlignedRegion>) {
    loop {
        if batch.has_err.load(Ordering::Acquire) {
            return;
        }
        let start = batch
            .next_idx
            .fetch_add(batch.chunk_size, Ordering::Relaxed);
        if start >= batch.num_tasks {
            break;
        }
        let end = (start + batch.chunk_size).min(batch.num_tasks);
        for i in start..end {
            if batch.has_err.load(Ordering::Acquire) {
                return;
            }
            // SAFETY: `i < batch.num_tasks`, `tasks_ptr` & `dst_ptr` stay alive until all workers exit,
            // and every task writes a unique disjoint `row_bytes` slice inside `dst_ptr`.
            let task = unsafe { *batch.tasks_ptr.add(i) };
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut(batch.dst_ptr.add(task.dst_offset), batch.row_bytes)
            };
            if let Err(err) = read_row_into(
                &batch.files[task.file_idx as usize],
                task.offset,
                dst_slice,
                bounce,
            ) {
                batch.record_err(err);
                return;
            }
        }
    }
}

fn read_row_into(
    file: &OpenedShardFile,
    offset: u64,
    dst: &mut [u8],
    bounce: &mut Option<AlignedRegion>,
) -> Result<()> {
    if !file.primary_is_direct.load(Ordering::Acquire) {
        return pread_exact(file.fallback.get().unwrap_or(&file.primary), offset, dst);
    }
    let aligned_start = offset & !(DIRECT_ALIGNMENT_U64 - 1);
    let prefix = (offset - aligned_start) as usize;
    let span_end = prefix
        .checked_add(dst.len())
        .filter(|&n| n <= (isize::MAX as usize) - (DIRECT_ALIGNMENT - 1))
        .ok_or_else(|| LoaderError::InvalidArgument("direct read size overflowed".into()))?;
    let aligned_len = align_up(span_end, DIRECT_ALIGNMENT);
    if bounce.as_ref().is_none_or(|b| b.len() < aligned_len) {
        *bounce = Some(AlignedRegion::allocate(aligned_len)?);
    }
    let stage = bounce.as_mut().expect("bounce allocated above");
    // SAFETY: `stage` is exclusively owned by this worker thread and `aligned_len <= stage.len()`.
    let stage_slice = unsafe { std::slice::from_raw_parts_mut(stage.as_mut_ptr(), aligned_len) };
    if let Ok(got) = pread_direct_some(&file.primary, file.fp.len, aligned_start, stage_slice)
        && got >= span_end
    {
        dst.copy_from_slice(&stage_slice[prefix..span_end]);
        return Ok(());
    }
    pread_exact(file.buffered_fallback()?, offset, dst)
}

// --- Core GatherEngine & GPU Async Runner -----------------------------------

struct GatherEngine {
    row_bytes: usize,
    total_rows: u64,
    shards: Vec<ShardEntry>,
    files: Arc<[OpenedShardFile]>,
    workers: WorkerPool,
    gather_lock: Mutex<Option<AlignedRegion>>,
    cache: Mutex<S3FifoRowCache>,
    disk_reads: AtomicU64,
    deduped_rows: AtomicU64,
}

impl GatherEngine {
    #[inline]
    fn resolve_row(&self, row_id: u64) -> (u32, u64) {
        let shard = &self.shards[self.shards.partition_point(|s| s.end_row <= row_id)];
        (
            shard.file_idx,
            shard.base_offset + (row_id - shard.start_row) * shard.row_stride_bytes,
        )
    }

    fn validate_indices(&self, raw: &[i64]) -> Result<Vec<u64>> {
        let mut out = Vec::with_capacity(raw.len());
        for &idx in raw {
            if idx < 0 || (idx as u64) >= self.total_rows {
                return Err(LoaderError::InvalidArgument(format!(
                    "row index {idx} out of bounds for {} rows",
                    self.total_rows
                )));
            }
            out.push(idx as u64);
        }
        Ok(out)
    }

    fn gather_validated(&self, indices: &[u64], dst: &mut [u8]) -> Result<()> {
        let expected = indices
            .len()
            .checked_mul(self.row_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("gather output size overflowed".into()))?;
        if dst.len() != expected {
            return Err(LoaderError::InvalidArgument(format!(
                "destination buffer size {} != expected {expected}",
                dst.len()
            )));
        }
        if indices.is_empty() {
            return Ok(());
        }

        // 1. Deduplicate repeated IDs; each unique row writes directly to its first output slot.
        let mut unique: Vec<(u64, usize)> = Vec::with_capacity(indices.len());
        let mut dups: Vec<(usize, usize)> = Vec::new();
        if indices.len() == 1 {
            unique.push((indices[0], 0));
        } else {
            let mut seen: HashMap<u64, usize> = HashMap::with_capacity(indices.len());
            for (pos, &row_id) in indices.iter().enumerate() {
                if let Some(&first_pos) = seen.get(&row_id) {
                    dups.push((first_pos, pos));
                } else {
                    seen.insert(row_id, pos);
                    unique.push((row_id, pos));
                }
            }
        }
        if !dups.is_empty() {
            self.deduped_rows
                .fetch_add(dups.len() as u64, Ordering::Relaxed);
        }

        // 2. Check optional S3-FIFO row cache; collect misses.
        let mut misses: Vec<MissTask> = Vec::new();
        let cache_enabled = {
            let mut cache = self.cache.lock();
            let enabled = cache.is_enabled();
            for &(row_id, first_pos) in &unique {
                let dst_off = first_pos * self.row_bytes;
                if !enabled || !cache.get_copy(row_id, &mut dst[dst_off..dst_off + self.row_bytes])
                {
                    let (file_idx, offset) = self.resolve_row(row_id);
                    misses.push(MissTask {
                        file_idx,
                        offset,
                        dst_offset: dst_off,
                        row_id,
                    });
                }
            }
            enabled
        };

        // 3. Sort misses by `(file_idx, offset)` and read in parallel across worker pool.
        if !misses.is_empty() {
            if misses.len() > 1 {
                misses.sort_unstable_by_key(|m| (m.file_idx, m.offset));
            }
            {
                let mut bounce = self.gather_lock.lock();
                self.workers
                    .execute(&self.files, &misses, dst, self.row_bytes, &mut bounce)?;
            }
            self.disk_reads
                .fetch_add(misses.len() as u64, Ordering::Relaxed);
            if cache_enabled {
                let mut cache = self.cache.lock();
                for m in &misses {
                    cache.insert(m.row_id, &dst[m.dst_offset..m.dst_offset + self.row_bytes]);
                }
            }
        }

        // 4. Fan out deduplicated rows within `dst`.
        for (src_pos, dst_pos) in dups {
            let src_off = src_pos * self.row_bytes;
            dst.copy_within(src_off..src_off + self.row_bytes, dst_pos * self.row_bytes);
        }
        Ok(())
    }
}

struct AsyncJob {
    id: u64,
    indices: Vec<u64>,
    dst_ptr: usize,
    copy_stream: StreamHandle,
    prev_compute_ticket: u64,
}

struct AsyncQueue {
    next_id: u64,
    pending: VecDeque<AsyncJob>,
    in_flight: HashSet<u64>,
    completed: HashMap<u64, Result<u64>>,
    shutdown: bool,
}

struct StagingSlot {
    region: AlignedRegion,
    busy_ticket: u64,
}

struct GpuAsync {
    tickets: Arc<TicketRing>,
    state: Arc<(Mutex<AsyncQueue>, Condvar, Condvar)>,
    runner: Mutex<Option<JoinHandle<()>>>,
}

struct StagingSyncGuard {
    tickets: Arc<TicketRing>,
    staging: Option<[StagingSlot; 2]>,
    poisoned: bool,
}

fn sync_device_for_ring(ring: &Arc<TicketRing>) -> bool {
    let rt = ring.runtime();
    match ring.device_id().or_else(|| rt.get_device().ok()) {
        Some(dev) => rt.device_synchronize(dev).is_ok(),
        None => false,
    }
}

impl Drop for StagingSyncGuard {
    fn drop(&mut self) {
        if !self.poisoned && self.tickets.sync_all().is_ok() {
            self.staging = None;
            return;
        }
        if sync_device_for_ring(&self.tickets) {
            self.staging = None;
        } else {
            // Never unpin/unmap host pages that an unquiesced GPU DMA may still read.
            std::mem::forget(self.staging.take());
        }
    }
}

fn quiesce_copy_stream_or_poison(
    ring: &Arc<TicketRing>,
    copy_stream: StreamHandle,
    poisoned: &mut bool,
) -> bool {
    let rt = ring.runtime();
    let stream_ok = DeviceGuard::enter_optional(rt.as_ref(), ring.device_id())
        .and_then(|_dev| rt.stream_synchronize(copy_stream))
        .is_ok();
    if stream_ok {
        return true;
    }
    let dev_ok = sync_device_for_ring(ring);
    if !dev_ok {
        *poisoned = true;
    }
    dev_ok
}

fn async_runner_loop(
    state: Arc<(Mutex<AsyncQueue>, Condvar, Condvar)>,
    engine: Arc<GatherEngine>,
    tickets: Arc<TicketRing>,
    staging: [StagingSlot; 2],
    staging_rows: usize,
) {
    let mut guard = StagingSyncGuard {
        tickets,
        staging: Some(staging),
        poisoned: false,
    };
    let mut slot_cursor = 0usize;
    loop {
        let job = {
            let mut q = state.0.lock();
            while q.pending.is_empty() && !q.shutdown {
                state.1.wait(&mut q);
            }
            match q.pending.pop_front() {
                Some(j) => j,
                None => break,
            }
        };
        let result = if guard.poisoned {
            Err(LoaderError::State(
                "IndexedFileTensor async runner is poisoned after GPU sync failure; close() required"
                    .into(),
            ))
        } else {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_async_gpu_job(
                    &job,
                    &engine,
                    &guard.tickets,
                    guard.staging.as_mut().expect("staging alive"),
                    staging_rows,
                    &mut slot_cursor,
                    &mut guard.poisoned,
                )
            })) {
                Ok(r) => r,
                Err(_) => {
                    quiesce_copy_stream_or_poison(
                        &guard.tickets,
                        job.copy_stream,
                        &mut guard.poisoned,
                    );
                    Err(LoaderError::State("async gather runner panicked".into()))
                }
            }
        };
        let mut q = state.0.lock();
        q.in_flight.remove(&job.id);
        q.completed.insert(job.id, result);
        state.2.notify_all();
    }
}

fn run_async_gpu_job(
    job: &AsyncJob,
    engine: &GatherEngine,
    ring: &Arc<TicketRing>,
    slots: &mut [StagingSlot; 2],
    staging_rows: usize,
    slot_cursor: &mut usize,
    poisoned: &mut bool,
) -> Result<u64> {
    let runtime = ring.runtime();
    let mut last_ticket = 0u64;
    let mut dst_off = 0usize;
    let mut waited_prev = false;
    let mut touched = [false; 2];

    let res: Result<u64> = (|| {
        for chunk in job.indices.chunks(staging_rows) {
            let chunk_bytes = chunk.len() * engine.row_bytes;
            let slot_idx = *slot_cursor & 1;
            let slot = &mut slots[slot_idx];
            *slot_cursor = slot_cursor.wrapping_add(1);
            if slot.busy_ticket != 0 {
                ring.sync_host(slot.busy_ticket)?;
                slot.busy_ticket = 0;
            }
            // SAFETY: `slot.region` is uniquely owned by this runner thread and its prior H2D
            // ticket was host-synced above; `chunk_bytes <= slot.region.len()`.
            let stage =
                unsafe { std::slice::from_raw_parts_mut(slot.region.as_mut_ptr(), chunk_bytes) };
            engine.gather_validated(chunk, stage)?;

            if !waited_prev && job.prev_compute_ticket != 0 {
                ring.wait_on_stream(job.copy_stream, job.prev_compute_ticket)?;
                waited_prev = true;
            }
            let dst_addr = job.dst_ptr.checked_add(dst_off).ok_or_else(|| {
                LoaderError::InvalidArgument("GPU destination pointer overflowed".into())
            })?;
            {
                let _dev = DeviceGuard::enter_optional(runtime.as_ref(), ring.device_id())?;
                // SAFETY: `dst_addr..dst_addr+chunk_bytes` lies within caller-owned GPU buffer,
                // `slot.region` is host-pinned, and `slot.busy_ticket` (or error sync below)
                // prevents overwrite until DMA completes.
                unsafe {
                    runtime.memcpy_h2d_async(
                        dst_addr,
                        slot.region.as_ptr(),
                        chunk_bytes,
                        job.copy_stream,
                    )?;
                }
            }
            touched[slot_idx] = true;
            let t = ring.stamp(job.copy_stream)?;
            slot.busy_ticket = t;
            last_ticket = t;
            dst_off += chunk_bytes;
        }
        Ok(last_ticket)
    })();

    if res.is_err()
        && (touched[0] || touched[1])
        && quiesce_copy_stream_or_poison(ring, job.copy_stream, poisoned)
    {
        for (slot, was_touched) in slots.iter_mut().zip(touched) {
            if was_touched {
                slot.busy_ticket = 0;
            }
        }
    }
    res
}

// --- Public IndexedFileTensor -----------------------------------------------

/// Disk-backed `dim=0` `index_select` engine over one or many sharded `FileSlice`s,
/// with optional bounded `O(1)` S3-FIFO row cache and async `TicketRing` H2D overlap.
pub struct IndexedFileTensor {
    dtype: DType,
    row_shape: Vec<usize>,
    row_bytes: usize,
    total_rows: u64,
    engine: RwLock<Option<Arc<GatherEngine>>>,
    close_lock: Mutex<()>,
    gpu: Option<GpuAsync>,
}

impl IndexedFileTensor {
    pub fn new(
        shards: Vec<(FileFingerprint, TensorSlice)>,
        tickets: Option<Arc<TicketRing>>,
        config: IndexedFileTensorConfig,
    ) -> Result<Self> {
        if shards.is_empty() || config.staging_rows == 0 {
            return Err(LoaderError::InvalidArgument(
                "IndexedFileTensor requires non-empty slices and staging_rows > 0".into(),
            ));
        }
        if config.cache_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "cache_bytes exceeds isize::MAX".into(),
            ));
        }
        let first = &shards[0].1;
        if first.shape.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "slices must have ndim >= 1".into(),
            ));
        }
        let dtype = first.dtype;
        let row_shape: Vec<usize> = first.shape[1..].to_vec();
        let row_bytes = row_shape
            .iter()
            .try_fold(dtype.elem_bytes(), |acc, &d| acc.checked_mul(d))
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                LoaderError::InvalidArgument("invalid or overflowing row shape".into())
            })?;

        let mut file_map: HashMap<FileFingerprint, u32> = HashMap::new();
        let mut opened_files: Vec<OpenedShardFile> = Vec::new();
        let mut shard_entries: Vec<ShardEntry> = Vec::new();
        let mut total_rows = 0u64;

        for (i, (fp, slice)) in shards.iter().enumerate() {
            if slice.shape.is_empty() || slice.dtype != dtype || slice.shape[1..] != row_shape[..] {
                return Err(LoaderError::InvalidArgument(format!(
                    "shard {i} dtype/trailing shape does not match shard 0"
                )));
            }
            let rows = slice.shape[0] as u64;
            let (base_offset, row_stride_bytes) = match &slice.layout {
                SliceLayout::Contiguous { offset } => (*offset, row_bytes as u64),
                SliceLayout::Strided2D {
                    offset,
                    chunk_bytes,
                    stride_bytes,
                    num_chunks,
                } if *chunk_bytes == row_bytes && *num_chunks == slice.shape[0] => {
                    (*offset, *stride_bytes)
                }
                _ => {
                    return Err(LoaderError::InvalidArgument(format!(
                        "shard {i} must be row-contiguous (contiguous or dim-1 strided 2-D)"
                    )));
                }
            };
            if rows > 0 {
                let last_off = (rows - 1)
                    .checked_mul(row_stride_bytes)
                    .and_then(|d| base_offset.checked_add(d))
                    .and_then(|o| o.checked_add(row_bytes as u64))
                    .ok_or_else(|| {
                        LoaderError::InvalidArgument("shard offset overflowed".into())
                    })?;
                if last_off > fp.len {
                    return Err(LoaderError::Checkpoint(format!(
                        "shard {i} end {last_off} exceeds file length {}",
                        fp.len
                    )));
                }
            }
            let file_idx = match file_map.get(fp) {
                Some(&idx) => idx,
                None => {
                    let idx = u32::try_from(opened_files.len())
                        .map_err(|_| LoaderError::InvalidArgument("too many shard files".into()))?;
                    opened_files.push(OpenedShardFile::open(fp.clone(), config.direct_io)?);
                    file_map.insert(fp.clone(), idx);
                    idx
                }
            };
            if rows > 0 {
                let end_row = total_rows
                    .checked_add(rows)
                    .filter(|&r| usize::try_from(r).is_ok())
                    .ok_or_else(|| LoaderError::InvalidArgument("row count overflowed".into()))?;
                shard_entries.push(ShardEntry {
                    start_row: total_rows,
                    end_row,
                    file_idx,
                    base_offset,
                    row_stride_bytes,
                });
                total_rows = end_row;
            }
        }

        let num_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(DEFAULT_MAX_WORKERS);
        let engine = Arc::new(GatherEngine {
            row_bytes,
            total_rows,
            shards: shard_entries,
            files: Arc::from(opened_files),
            workers: WorkerPool::new(num_workers)?,
            gather_lock: Mutex::new(None),
            cache: Mutex::new(S3FifoRowCache::new(row_bytes, config.cache_bytes)),
            disk_reads: AtomicU64::new(0),
            deduped_rows: AtomicU64::new(0),
        });

        let gpu = if let Some(ring) = tickets {
            let page = os_page_size().max(4096);
            let slot_bytes = config
                .staging_rows
                .checked_mul(row_bytes)
                .filter(|&b| b <= (isize::MAX as usize) - (page - 1))
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("staging_rows * row_bytes overflowed".into())
                })?;
            let rt = Arc::clone(ring.runtime());
            let staging = [
                StagingSlot {
                    region: AlignedRegion::allocate_pinned(slot_bytes, Arc::clone(&rt))?,
                    busy_ticket: 0,
                },
                StagingSlot {
                    region: AlignedRegion::allocate_pinned(slot_bytes, rt)?,
                    busy_ticket: 0,
                },
            ];
            let state = Arc::new((
                Mutex::new(AsyncQueue {
                    next_id: 1,
                    pending: VecDeque::new(),
                    in_flight: HashSet::new(),
                    completed: HashMap::new(),
                    shutdown: false,
                }),
                Condvar::new(),
                Condvar::new(),
            ));
            let runner = {
                let (st, eng, r, sr) = (
                    Arc::clone(&state),
                    Arc::clone(&engine),
                    Arc::clone(&ring),
                    config.staging_rows,
                );
                thread::Builder::new()
                    .name("piper-idx-async".into())
                    .spawn(move || async_runner_loop(st, eng, r, staging, sr))?
            };
            Some(GpuAsync {
                tickets: ring,
                state,
                runner: Mutex::new(Some(runner)),
            })
        } else {
            None
        };

        Ok(Self {
            dtype,
            row_shape,
            row_bytes,
            total_rows,
            engine: RwLock::new(Some(engine)),
            close_lock: Mutex::new(()),
            gpu,
        })
    }

    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }
    #[must_use]
    pub fn row_shape(&self) -> &[usize] {
        &self.row_shape
    }
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }
    #[must_use]
    pub const fn total_rows(&self) -> u64 {
        self.total_rows
    }
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        let mut s = Vec::with_capacity(1 + self.row_shape.len());
        s.push(self.total_rows as usize);
        s.extend_from_slice(&self.row_shape);
        s
    }

    pub fn index_select_cpu(&self, indices: &[i64], dst: &mut [u8]) -> Result<()> {
        let guard = self.engine.read();
        let engine = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("IndexedFileTensor is closed".into()))?;
        let validated = engine.validate_indices(indices)?;
        engine.gather_validated(&validated, dst)
    }

    /// # Safety
    /// `dst_ptr` must point to a valid writable GPU (or fake-runtime) buffer of
    /// `indices.len() * row_bytes` bytes that stays alive until `wait`/`abandon`/`close`.
    pub unsafe fn index_select_async(
        &self,
        indices: &[i64],
        dst_ptr: usize,
        dst_nbytes: usize,
        copy_stream: StreamHandle,
        compute_stream: StreamHandle,
    ) -> Result<u64> {
        let guard = self.engine.read();
        let engine = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("IndexedFileTensor is closed".into()))?;
        let gpu = self.gpu.as_ref().ok_or_else(|| {
            LoaderError::InvalidArgument(
                "index_select_async requires IndexedFileTensor initialized with a GPU device or TicketRing"
                    .into(),
            )
        })?;
        let validated = engine.validate_indices(indices)?;
        let expected = validated
            .len()
            .checked_mul(self.row_bytes)
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?;
        if dst_nbytes != expected {
            return Err(LoaderError::InvalidArgument(format!(
                "destination buffer size {dst_nbytes} != expected {expected}"
            )));
        }
        if validated.is_empty() {
            return Ok(0);
        }
        if dst_ptr == 0 || dst_ptr.checked_add(dst_nbytes).is_none() {
            return Err(LoaderError::InvalidArgument(
                "destination pointer must be non-null and non-wrapping".into(),
            ));
        }

        let capturing = {
            let rt = gpu.tickets.runtime();
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), gpu.tickets.device_id())?;
            rt.is_stream_capturing(compute_stream)? || rt.is_stream_capturing(copy_stream)?
        };
        if capturing {
            return Err(LoaderError::State(
                "cannot submit IndexedFileTensor.index_select_async while stream is capturing"
                    .into(),
            ));
        }
        let prev_compute_ticket = gpu.tickets.stamp(compute_stream)?;

        let mut q = gpu.state.0.lock();
        if q.shutdown {
            return Err(LoaderError::State("IndexedFileTensor is closed".into()));
        }
        let id = q.next_id;
        q.next_id = q.next_id.wrapping_add(1).max(1);
        q.in_flight.insert(id);
        q.pending.push_back(AsyncJob {
            id,
            indices: validated,
            dst_ptr,
            copy_stream,
            prev_compute_ticket,
        });
        gpu.state.1.notify_one();
        Ok(id)
    }

    pub fn wait(&self, job_id: u64, compute_stream: StreamHandle) -> Result<()> {
        if job_id == 0 {
            return Ok(());
        }
        let gpu = self.gpu.as_ref().ok_or_else(|| {
            LoaderError::InvalidArgument("wait requires GPU async IndexedFileTensor".into())
        })?;
        let capturing = {
            let rt = gpu.tickets.runtime();
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), gpu.tickets.device_id())?;
            rt.is_stream_capturing(compute_stream)?
        };
        if capturing {
            return Err(LoaderError::State(
                "cannot call IndexedFileTensor.wait while stream is capturing".into(),
            ));
        }
        let gpu_ticket = self.take_completed(gpu, job_id)??;
        if gpu_ticket != 0
            && let Err(err) = gpu.tickets.wait_on_stream(compute_stream, gpu_ticket)
        {
            gpu.state.0.lock().completed.insert(job_id, Ok(gpu_ticket));
            return Err(err);
        }
        Ok(())
    }

    pub fn abandon(&self, job_id: u64) -> Result<()> {
        if job_id == 0 {
            return Ok(());
        }
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(());
        };
        if let Ok(gpu_ticket) = self.take_completed(gpu, job_id)?
            && gpu_ticket != 0
        {
            gpu.tickets.sync_host(gpu_ticket)?;
        }
        Ok(())
    }

    fn take_completed(&self, gpu: &GpuAsync, job_id: u64) -> Result<Result<u64>> {
        let mut q = gpu.state.0.lock();
        loop {
            if let Some(res) = q.completed.remove(&job_id) {
                return Ok(res);
            }
            if !q.in_flight.contains(&job_id) {
                return Err(LoaderError::InvalidArgument(format!(
                    "unknown or already-awaited gather ticket {job_id}"
                )));
            }
            gpu.state.2.wait(&mut q);
        }
    }

    pub fn close(&self) -> Result<()> {
        let _close_guard = self.close_lock.lock();
        let taken = self.engine.write().take();
        if taken.is_none() {
            return Ok(());
        }
        let sync_res = if let Some(ref gpu) = self.gpu {
            {
                let mut q = gpu.state.0.lock();
                q.shutdown = true;
                gpu.state.1.notify_all();
                gpu.state.2.notify_all();
            }
            if let Some(h) = gpu.runner.lock().take() {
                let _ = h.join();
            }
            gpu.tickets.sync_all()
        } else {
            Ok(())
        };
        if let Some(eng) = taken {
            eng.workers.shutdown();
        }
        sync_res
    }

    #[must_use]
    pub fn stats(&self) -> IndexedFileTensorStats {
        let guard = self.engine.read();
        match guard.as_ref() {
            Some(eng) => IndexedFileTensorStats {
                total_rows: self.total_rows,
                row_bytes: self.row_bytes,
                open_files: eng.files.len(),
                cache: eng.cache.lock().stats(),
                disk_reads: eng.disk_reads.load(Ordering::Relaxed),
                deduped_rows: eng.deduped_rows.load(Ordering::Relaxed),
                closed: false,
            },
            None => IndexedFileTensorStats {
                total_rows: self.total_rows,
                row_bytes: self.row_bytes,
                open_files: 0,
                cache: RowCacheStats::default(),
                disk_reads: 0,
                deduped_rows: 0,
                closed: true,
            },
        }
    }
}

impl Drop for IndexedFileTensor {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_ffi::{FakeGpuRuntime, GpuRuntime};
    use crate::safetensors::SafetensorsIndex;
    use std::io::Write;

    fn write_st(path: &std::path::Path, dtype: &str, shape: &[usize], bytes: &[u8]) {
        let hdr = serde_json::json!({
            "w": {"dtype": dtype, "shape": shape, "data_offsets": [0, bytes.len()]}
        });
        let hb = serde_json::to_vec(&hdr).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        f.write_all(bytes).unwrap();
    }

    #[test]
    fn sharded_multi_file_gather_dedup_cache_and_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let row_bytes = 64usize;
        let mut expected_rows = Vec::new();
        let mut shards = Vec::new();
        for s in 0..40usize {
            let rows = (s % 5) + 1;
            let mut payload = Vec::with_capacity(rows * row_bytes);
            for r in 0..rows {
                let id = expected_rows.len();
                let row: Vec<u8> = (0..row_bytes)
                    .map(|b| ((id * 17 + b + r) & 0xFF) as u8)
                    .collect();
                payload.extend_from_slice(&row);
                expected_rows.push(row);
            }
            let p = dir.path().join(format!("s_{s:03}.safetensors"));
            write_st(&p, "U8", &[rows, row_bytes], &payload);
            let idx = SafetensorsIndex::open(&p, false).unwrap();
            let sl = idx.get("w").unwrap().clone();
            shards.push((idx.file(sl.file_id).unwrap().clone(), sl));
        }
        let total = expected_rows.len();

        for direct_io in [true, false] {
            let t = IndexedFileTensor::new(
                shards.clone(),
                None,
                IndexedFileTensorConfig {
                    direct_io,
                    cache_bytes: 32 * row_bytes,
                    staging_rows: 16,
                },
            )
            .unwrap();
            assert_eq!(t.stats().open_files, 40);
            let q = vec![(total - 1) as i64, 0, 17, 0, 55, 17, (total - 1) as i64, 3];
            let mut out = vec![0u8; q.len() * row_bytes];
            t.index_select_cpu(&q, &mut out).unwrap();
            for (pos, &r) in q.iter().enumerate() {
                assert_eq!(
                    &out[pos * row_bytes..(pos + 1) * row_bytes],
                    &expected_rows[r as usize][..]
                );
            }
            assert_eq!(t.stats().deduped_rows, 3);
            assert_eq!(t.stats().disk_reads, 5);

            t.index_select_cpu(&q, &mut out).unwrap();
            assert_eq!(t.stats().disk_reads, 5);
            assert!(
                t.index_select_cpu(&[-1], &mut vec![0u8; row_bytes])
                    .is_err()
            );
            assert!(
                t.index_select_cpu(&[total as i64], &mut vec![0u8; row_bytes])
                    .is_err()
            );
            t.close().unwrap();
            assert!(t.index_select_cpu(&[0], &mut vec![0u8; row_bytes]).is_err());
        }
    }

    #[test]
    fn async_gpu_chunking_abandon_and_partial_failure_sync() {
        let dir = tempfile::tempdir().unwrap();
        let row_bytes = 64usize;
        let payload: Vec<u8> = (0..(20 * row_bytes))
            .map(|i| ((i * 13) & 0xFF) as u8)
            .collect();
        let p = dir.path().join("t.safetensors");
        write_st(&p, "U8", &[20, row_bytes], &payload);
        let idx = SafetensorsIndex::open(&p, false).unwrap();
        let sl = idx.get("w").unwrap().clone();
        let fp = idx.file(sl.file_id).unwrap().clone();

        let fake = Arc::new(FakeGpuRuntime::new());
        let rt: Arc<dyn GpuRuntime> = fake.clone();
        let ring = Arc::new(TicketRing::new(rt, 64).unwrap());
        let t = IndexedFileTensor::new(
            vec![(fp, sl)],
            Some(ring),
            IndexedFileTensorConfig {
                direct_io: true,
                cache_bytes: 0,
                staging_rows: 4,
            },
        )
        .unwrap();

        let q: Vec<i64> = (0..13).map(|i| (i * 5) % 20).collect();
        let mut dst = vec![0u8; 13 * row_bytes];
        let job = unsafe {
            t.index_select_async(
                &q,
                dst.as_mut_ptr() as usize,
                dst.len(),
                StreamHandle(2),
                StreamHandle(1),
            )
            .unwrap()
        };
        t.wait(job, StreamHandle(1)).unwrap();
        assert_eq!(fake.stats().h2d_calls, 4);
        for (pos, &r) in q.iter().enumerate() {
            assert_eq!(
                &dst[pos * row_bytes..(pos + 1) * row_bytes],
                &payload[(r as usize) * row_bytes..(r as usize + 1) * row_bytes]
            );
        }

        // Partial multi-chunk H2D failure quiesces copy_stream before returning Err.
        fake.set_fail_h2d_on_call(2);
        let syncs_before = fake.stats().stream_syncs;
        let mut dst2 = vec![0u8; 8 * row_bytes];
        let fail_job = unsafe {
            t.index_select_async(
                &(0..8i64).collect::<Vec<_>>(),
                dst2.as_mut_ptr() as usize,
                dst2.len(),
                StreamHandle(2),
                StreamHandle(1),
            )
            .unwrap()
        };
        assert!(t.wait(fail_job, StreamHandle(1)).is_err());
        assert_eq!(fake.stats().stream_syncs, syncs_before + 1);
        // Re-waiting a failed job must still fail (never silently return ok).
        assert!(t.wait(fail_job, StreamHandle(1)).is_err());

        // Capture guard: wait() rejects capturing compute_stream without consuming the job.
        fake.set_fail_h2d_on_call(0);
        let mut dst_cap = vec![0u8; 2 * row_bytes];
        let cap_job = unsafe {
            t.index_select_async(
                &[1, 2],
                dst_cap.as_mut_ptr() as usize,
                dst_cap.len(),
                StreamHandle(2),
                StreamHandle(1),
            )
            .unwrap()
        };
        fake.set_capturing(true);
        assert!(t.wait(cap_job, StreamHandle(1)).is_err());
        fake.set_capturing(false);
        t.wait(cap_job, StreamHandle(1)).unwrap();
        assert_eq!(&dst_cap[..row_bytes], &payload[row_bytes..2 * row_bytes]);

        // Abandon drains cleanly after recovery.
        let mut dst3 = vec![0u8; 2 * row_bytes];
        let ab = unsafe {
            t.index_select_async(
                &[3, 19],
                dst3.as_mut_ptr() as usize,
                dst3.len(),
                StreamHandle(2),
                StreamHandle(1),
            )
            .unwrap()
        };
        t.abandon(ab).unwrap();
        assert_eq!(&dst3[..row_bytes], &payload[3 * row_bytes..4 * row_bytes]);
        t.close().unwrap();
        assert_eq!(fake.stats().registered_regions, 0);
    }
}
