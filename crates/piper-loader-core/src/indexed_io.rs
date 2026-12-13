use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex, RwLock};

use crate::async_page_io::{AsyncPageReader, MissTask, OpenedShardFile, plan_read_ops};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, StreamHandle, validate_gpu_range};
use crate::host_memory::{AlignedRegion, os_page_size};
use crate::row_cache::{RowCacheStats, S3FifoRowCache};
use crate::safetensors::{DType, FileFingerprint, SliceLayout, TensorSlice};
use crate::ticket_ring::TicketRing;

/// Default per-slot pinned staging budget (4 MiB per slot, 8 MiB double-buffered).
pub const DEFAULT_STAGING_BYTES: usize = 4 * 1024 * 1024;

const STACK_DEDUP_LIMIT: usize = 32;

static NEXT_TABLE_UID: AtomicU64 = AtomicU64::new(1);

/// Configuration for [`IndexedFileTensor`].
#[derive(Debug, Clone, Copy)]
pub struct IndexedFileTensorConfig {
    pub direct_io: bool,
    pub cache_bytes: usize,
    pub staging_bytes: usize,
}

impl Default for IndexedFileTensorConfig {
    fn default() -> Self {
        Self {
            direct_io: true,
            cache_bytes: 0,
            staging_bytes: DEFAULT_STAGING_BYTES,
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
    pub io_ops: u64,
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

/// Deduplicate `indices` into `(unique_row_id, first_pos)` and `(first_pos, dup_pos)` pairs,
/// using zero-allocation stack storage for small batches (`<= STACK_DEDUP_LIMIT`).
fn with_deduped<R>(
    indices: &[u64],
    f: impl FnOnce(&[(u64, usize)], &[(usize, usize)]) -> Result<R>,
) -> Result<R> {
    if indices.len() <= STACK_DEDUP_LIMIT {
        let mut unique = [(0u64, 0usize); STACK_DEDUP_LIMIT];
        let mut unique_len = 0usize;
        let mut dups = [(0usize, 0usize); STACK_DEDUP_LIMIT];
        let mut dups_len = 0usize;
        for (pos, &row_id) in indices.iter().enumerate() {
            if let Some(&(_, first_pos)) = unique[..unique_len].iter().find(|&&(k, _)| k == row_id)
            {
                dups[dups_len] = (first_pos, pos);
                dups_len += 1;
            } else {
                unique[unique_len] = (row_id, pos);
                unique_len += 1;
            }
        }
        return f(&unique[..unique_len], &dups[..dups_len]);
    }

    let mut unique: Vec<(u64, usize)> = Vec::new();
    unique
        .try_reserve_exact(indices.len())
        .map_err(|_| LoaderError::InvalidArgument("dedup buffer allocation failed".into()))?;
    let mut dups: Vec<(usize, usize)> = Vec::new();
    let mut seen: HashMap<u64, usize> = HashMap::new();
    seen.try_reserve(indices.len())
        .map_err(|_| LoaderError::InvalidArgument("dedup map allocation failed".into()))?;
    for (pos, &row_id) in indices.iter().enumerate() {
        if let Some(&first_pos) = seen.get(&row_id) {
            dups.try_reserve(1)
                .map_err(|_| LoaderError::InvalidArgument("dup list allocation failed".into()))?;
            dups.push((first_pos, pos));
        } else {
            seen.insert(row_id, pos);
            unique.push((row_id, pos));
        }
    }
    f(&unique, &dups)
}

// --- Core GatherEngine ------------------------------------------------------

struct GatherEngine {
    row_bytes: usize,
    total_rows: u64,
    shards: Vec<ShardEntry>,
    /// Declared BEFORE `files` so any Linux `io_uring` registered FDs drop before closing files.
    async_reader: AsyncPageReader,
    files: Arc<[OpenedShardFile]>,
    cache_enabled: bool,
    cache: Mutex<S3FifoRowCache>,
    disk_reads: AtomicU64,
    io_ops: AtomicU64,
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
        let mut out = Vec::new();
        out.try_reserve_exact(raw.len())
            .map_err(|_| LoaderError::InvalidArgument("indices allocation failed".into()))?;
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

    fn probe_cache_into(&self, items: &[(u64, usize)], dst: &mut [u8]) -> Result<Vec<MissTask>> {
        let mut misses = Vec::new();
        if self.cache_enabled {
            let mut cache = self.cache.lock();
            for &(row_id, dst_pos) in items {
                let dst_off = dst_pos * self.row_bytes;
                if !cache.get_copy(row_id, &mut dst[dst_off..dst_off + self.row_bytes]) {
                    let (file_idx, offset) = self.resolve_row(row_id);
                    misses.try_reserve(1).map_err(|_| {
                        LoaderError::InvalidArgument("miss list allocation failed".into())
                    })?;
                    misses.push(MissTask {
                        file_idx,
                        offset,
                        dst_offset: dst_off,
                        row_id,
                    });
                }
            }
        } else {
            misses
                .try_reserve_exact(items.len())
                .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
            for &(row_id, dst_pos) in items {
                let (file_idx, offset) = self.resolve_row(row_id);
                misses.push(MissTask {
                    file_idx,
                    offset,
                    dst_offset: dst_pos * self.row_bytes,
                    row_id,
                });
            }
        }
        Ok(misses)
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

        with_deduped(indices, |unique, dups| {
            let misses = self.probe_cache_into(unique, dst)?;
            self.read_misses(misses, dst)?;
            if !dups.is_empty() {
                for &(src_pos, dst_pos) in dups {
                    let src_off = src_pos * self.row_bytes;
                    dst.copy_within(src_off..src_off + self.row_bytes, dst_pos * self.row_bytes);
                }
                self.deduped_rows
                    .fetch_add(dups.len() as u64, Ordering::Relaxed);
            }
            Ok(())
        })
    }

    fn read_misses(&self, mut misses: Vec<MissTask>, dst: &mut [u8]) -> Result<()> {
        if misses.is_empty() {
            return Ok(());
        }
        if misses.len() > 1 {
            misses.sort_unstable_by_key(|m| (m.file_idx, m.offset));
        }

        let ops = plan_read_ops(&misses, self.row_bytes)?;
        self.async_reader
            .read_ops(&self.files, &ops, &misses, self.row_bytes, dst)?;

        self.disk_reads
            .fetch_add(misses.len() as u64, Ordering::Relaxed);
        self.io_ops.fetch_add(ops.len() as u64, Ordering::Relaxed);

        if self.cache_enabled {
            let mut cache = self.cache.lock();
            for m in &misses {
                cache.insert(m.row_id, &dst[m.dst_offset..m.dst_offset + self.row_bytes]);
            }
        }
        Ok(())
    }
}

// --- Async GPU GatherJob & Double-Buffered Runner ---------------------------

enum JobState {
    Pending,
    Done(Result<u64>),
    Waiting,
    Consumed,
}

/// Handle to an in-flight asynchronous gather + H2D transfer submitted to [`IndexedFileTensor`].
pub struct GatherJob {
    table_id: u64,
    state: Mutex<JobState>,
    done_cvar: Condvar,
}

impl GatherJob {
    fn new(table_id: u64) -> Self {
        Self {
            table_id,
            state: Mutex::new(JobState::Pending),
            done_cvar: Condvar::new(),
        }
    }

    fn complete(&self, result: Result<u64>) {
        let mut st = self.state.lock();
        *st = JobState::Done(result);
        self.done_cvar.notify_all();
    }

    fn take_ticket(&self) -> Option<Result<u64>> {
        let mut st = self.state.lock();
        loop {
            match std::mem::replace(&mut *st, JobState::Consumed) {
                state @ (JobState::Pending | JobState::Waiting) => {
                    *st = state;
                    self.done_cvar.wait(&mut st);
                }
                JobState::Done(Ok(ticket)) => {
                    *st = JobState::Waiting;
                    return Some(Ok(ticket));
                }
                JobState::Done(Err(err)) => {
                    self.done_cvar.notify_all();
                    return Some(Err(err));
                }
                JobState::Consumed => return None,
            }
        }
    }

    fn finish_consume(&self) {
        let mut st = self.state.lock();
        *st = JobState::Consumed;
        self.done_cvar.notify_all();
    }

    fn restore_ticket(&self, gpu_ticket: u64) {
        let mut st = self.state.lock();
        *st = JobState::Done(Ok(gpu_ticket));
        self.done_cvar.notify_all();
    }
}

struct TicketTransitionGuard<'a> {
    job: &'a GatherJob,
    gpu_ticket: Option<u64>,
}

impl TicketTransitionGuard<'_> {
    fn commit(mut self) {
        self.gpu_ticket = None;
        self.job.finish_consume();
    }
}

impl Drop for TicketTransitionGuard<'_> {
    fn drop(&mut self) {
        if let Some(ticket) = self.gpu_ticket.take() {
            self.job.restore_ticket(ticket);
        }
    }
}

struct GatherRequest {
    job: Option<Arc<GatherJob>>,
    indices: Vec<u64>,
    dst_ptr: usize,
    copy_stream: StreamHandle,
    prev_compute_ticket: u64,
}

impl Drop for GatherRequest {
    fn drop(&mut self) {
        // Completes queued or active requests if the runner ever unwinds unexpectedly.
        if let Some(job) = self.job.take() {
            job.complete(Err(LoaderError::State(
                "async gather runner exited before completing request".into(),
            )));
        }
    }
}

enum AsyncCommand {
    Gather(GatherRequest),
    ClearIdle(mpsc::Sender<Result<()>>),
}

struct StagingSlot {
    region: AlignedRegion,
    busy_ticket: u64,
}

fn allocate_staging_slots(ring: &Arc<TicketRing>, slot_bytes: usize) -> Result<[StagingSlot; 2]> {
    let rt = ring.runtime();
    let _dev = DeviceGuard::enter_optional(rt.as_ref(), ring.device_id())?;
    Ok([
        StagingSlot {
            region: AlignedRegion::allocate_pinned(slot_bytes, Arc::clone(rt))?,
            busy_ticket: 0,
        },
        StagingSlot {
            region: AlignedRegion::allocate_pinned(slot_bytes, Arc::clone(rt))?,
            busy_ticket: 0,
        },
    ])
}

/// Runner-owned double-buffered pinned staging with safe GPU-quiesced Drop.
struct StagingPool {
    tickets: Arc<TicketRing>,
    slot_bytes: usize,
    slots: Option<[StagingSlot; 2]>,
    cursor: usize,
    poisoned: bool,
}

impl StagingPool {
    fn new(tickets: Arc<TicketRing>, slot_bytes: usize) -> Result<Self> {
        let slots = allocate_staging_slots(&tickets, slot_bytes)?;
        Ok(Self {
            tickets,
            slot_bytes,
            slots: Some(slots),
            cursor: 0,
            poisoned: false,
        })
    }

    fn ensure_slots(&mut self) -> Result<()> {
        if self.slots.is_none() {
            let slots = allocate_staging_slots(&self.tickets, self.slot_bytes)?;
            self.slots = Some(slots);
            self.cursor = 0;
        }
        Ok(())
    }

    fn release_idle(&mut self) -> Result<()> {
        let Some(ref mut slots) = self.slots else {
            return Ok(());
        };
        for slot in slots.iter_mut() {
            if slot.busy_ticket != 0 {
                self.tickets.sync_host(slot.busy_ticket)?;
                slot.busy_ticket = 0;
            }
        }
        let rt = self.tickets.runtime();
        let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
        self.slots = None;
        self.cursor = 0;
        Ok(())
    }
}

impl Drop for StagingPool {
    fn drop(&mut self) {
        let Some(slots) = self.slots.take() else {
            return;
        };
        let rt = self.tickets.runtime();
        let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id());
        if !self.poisoned && self.tickets.sync_all().is_ok() {
            drop(slots);
            return;
        }
        if sync_device_for_ring(&self.tickets) {
            drop(slots);
        } else {
            // Never unpin/unmap host pages that an unquiesced GPU DMA may still read.
            std::mem::forget(slots);
        }
    }
}

struct GpuAsync {
    tickets: Arc<TicketRing>,
    tx: Mutex<Option<mpsc::Sender<AsyncCommand>>>,
    runner: Mutex<Option<JoinHandle<()>>>,
}

fn sync_device_for_ring(ring: &Arc<TicketRing>) -> bool {
    let rt = ring.runtime();
    match ring.device_id().or_else(|| rt.get_device().ok()) {
        Some(dev) => rt.device_synchronize(dev).is_ok(),
        None => false,
    }
}

fn quiesce_stream_or_poison(
    ring: &Arc<TicketRing>,
    stream: StreamHandle,
    poisoned: &mut bool,
) -> bool {
    let rt = ring.runtime();
    let stream_ok = DeviceGuard::enter_optional(rt.as_ref(), ring.device_id())
        .and_then(|_dev| rt.stream_synchronize(stream))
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

fn run_guarded<T>(
    pool: &mut StagingPool,
    on_panic: impl FnOnce(&mut StagingPool),
    f: impl FnOnce(&mut StagingPool) -> Result<T>,
) -> Result<T> {
    if pool.poisoned {
        return Err(LoaderError::State(
            "IndexedFileTensor async runner is poisoned after GPU sync failure; close() required"
                .into(),
        ));
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(pool))) {
        Ok(r) => r,
        Err(_) => {
            on_panic(pool);
            Err(LoaderError::State("async gather runner panicked".into()))
        }
    }
}

fn async_runner_loop(
    rx: mpsc::Receiver<AsyncCommand>,
    engine: Arc<GatherEngine>,
    mut pool: StagingPool,
    staging_rows: usize,
) {
    while let Ok(cmd) = rx.recv() {
        match cmd {
            AsyncCommand::Gather(mut req) => {
                let copy_stream = req.copy_stream;
                let result = run_guarded(
                    &mut pool,
                    |p| {
                        let tickets = Arc::clone(&p.tickets);
                        quiesce_stream_or_poison(&tickets, copy_stream, &mut p.poisoned);
                    },
                    |p| run_async_gpu_job(&req, &engine, p, staging_rows),
                );
                if let Some(job) = req.job.take() {
                    job.complete(result);
                }
            }
            AsyncCommand::ClearIdle(ack) => {
                let result = run_guarded(
                    &mut pool,
                    |p| p.poisoned = true,
                    |p| {
                        engine.cache.lock().clear();
                        p.release_idle()
                    },
                );
                let _ = ack.send(result);
            }
        }
    }
}

fn run_async_gpu_job(
    req: &GatherRequest,
    engine: &GatherEngine,
    pool: &mut StagingPool,
    staging_rows: usize,
) -> Result<u64> {
    let ring = Arc::clone(&pool.tickets);
    let runtime = ring.runtime();
    let mut last_ticket = 0u64;
    let mut dst_off = 0usize;
    let mut waited_prev = false;
    let mut touched = [false; 2];

    let res: Result<u64> = (|| {
        pool.ensure_slots()?;
        let slots = pool.slots.as_mut().expect("staging alive");
        let total = req.indices.len();
        let mut offset_rows = 0usize;
        while offset_rows < total {
            let chunk_rows = (total - offset_rows).min(staging_rows);
            let chunk_bytes = chunk_rows * engine.row_bytes;
            let slot_idx = pool.cursor & 1;
            let slot = &mut slots[slot_idx];
            pool.cursor = pool.cursor.wrapping_add(1);
            if slot.busy_ticket != 0 {
                ring.sync_host(slot.busy_ticket)?;
                slot.busy_ticket = 0;
            }
            // SAFETY: `slot.region` is uniquely owned by this runner thread and its prior H2D
            // ticket was host-synced above; `chunk_bytes <= slot.region.len()`.
            let stage =
                unsafe { std::slice::from_raw_parts_mut(slot.region.as_mut_ptr(), chunk_bytes) };
            engine.gather_validated(&req.indices[offset_rows..offset_rows + chunk_rows], stage)?;

            if !waited_prev && req.prev_compute_ticket != 0 {
                ring.wait_on_stream(req.copy_stream, req.prev_compute_ticket)?;
                waited_prev = true;
            }
            let dst_addr = req.dst_ptr.checked_add(dst_off).ok_or_else(|| {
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
                        req.copy_stream,
                    )?;
                }
            }
            touched[slot_idx] = true;
            let t = ring.stamp(req.copy_stream)?;
            slot.busy_ticket = t;
            last_ticket = t;
            dst_off += chunk_bytes;
            offset_rows += chunk_rows;
        }
        Ok(last_ticket)
    })();

    if res.is_err()
        && (touched[0] || touched[1])
        && quiesce_stream_or_poison(&ring, req.copy_stream, &mut pool.poisoned)
        && let Some(ref mut slots) = pool.slots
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
/// with coalesced high-QD async page reads (`io_uring` / Windows IOCP / `IoPool`),
/// optional bounded `O(1)` S3-FIFO row cache, and async `TicketRing` H2D overlap.
pub struct IndexedFileTensor {
    id: u64,
    dtype: DType,
    row_shape: Vec<usize>,
    row_bytes: usize,
    total_rows: u64,
    staging_rows: usize,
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
        if shards.is_empty() || config.staging_bytes == 0 {
            return Err(LoaderError::InvalidArgument(
                "IndexedFileTensor requires non-empty slices and staging_bytes > 0".into(),
            ));
        }
        if config.cache_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "cache_bytes exceeds isize::MAX".into(),
            ));
        }
        if config.staging_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "staging_bytes exceeds isize::MAX".into(),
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
            .filter(|&b| b > 0 && b <= isize::MAX as usize)
            .ok_or_else(|| {
                LoaderError::InvalidArgument("invalid or overflowing row shape".into())
            })?;

        let page = os_page_size().max(4096);
        let staging_rows = (config.staging_bytes / row_bytes).max(1);
        let slot_bytes = staging_rows
            .checked_mul(row_bytes)
            .filter(|&b| b <= (isize::MAX as usize) - (page - 1))
            .ok_or_else(|| {
                LoaderError::InvalidArgument("staging slot byte size overflowed".into())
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

        let cache = S3FifoRowCache::try_new(row_bytes, config.cache_bytes)?;
        let cache_enabled = cache.is_enabled();
        let files: Arc<[OpenedShardFile]> = Arc::from(opened_files);
        let async_reader = AsyncPageReader::new(&files);
        let engine = Arc::new(GatherEngine {
            row_bytes,
            total_rows,
            shards: shard_entries,
            async_reader,
            files,
            cache_enabled,
            cache: Mutex::new(cache),
            disk_reads: AtomicU64::new(0),
            io_ops: AtomicU64::new(0),
            deduped_rows: AtomicU64::new(0),
        });

        let gpu = if let Some(ring) = tickets {
            let pool = StagingPool::new(Arc::clone(&ring), slot_bytes)?;
            let (tx, rx) = mpsc::channel();
            let runner = {
                let eng = Arc::clone(&engine);
                thread::Builder::new()
                    .name("piper-idx-async".into())
                    .spawn(move || async_runner_loop(rx, eng, pool, staging_rows))?
            };
            Some(GpuAsync {
                tickets: ring,
                tx: Mutex::new(Some(tx)),
                runner: Mutex::new(Some(runner)),
            })
        } else {
            None
        };

        Ok(Self {
            id: NEXT_TABLE_UID.fetch_add(1, Ordering::Relaxed),
            dtype,
            row_shape,
            row_bytes,
            total_rows,
            staging_rows,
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
    pub const fn staging_rows(&self) -> usize {
        self.staging_rows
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
    ) -> Result<Option<Arc<GatherJob>>> {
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
            return Ok(None);
        }
        validate_gpu_range(dst_ptr, dst_nbytes)?;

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

        // Serialize `stamp(compute_stream)` + `tx.send` so concurrent submitters preserve
        // FIFO ordering on `copy_stream`.
        let tx_guard = gpu.tx.lock();
        let tx = tx_guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("IndexedFileTensor is closed".into()))?;
        let prev_compute_ticket = gpu.tickets.stamp(compute_stream)?;
        let job = Arc::new(GatherJob::new(self.id));
        tx.send(AsyncCommand::Gather(GatherRequest {
            job: Some(Arc::clone(&job)),
            indices: validated,
            dst_ptr,
            copy_stream,
            prev_compute_ticket,
        }))
        .map_err(|_| LoaderError::State("IndexedFileTensor async runner exited".into()))?;
        Ok(Some(job))
    }

    pub fn wait(&self, job: &GatherJob, compute_stream: StreamHandle) -> Result<()> {
        if job.table_id != self.id {
            return Err(LoaderError::InvalidArgument(
                "gather job does not belong to this IndexedFileTensor".into(),
            ));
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
        let gpu_ticket = job.take_ticket().ok_or_else(|| {
            LoaderError::InvalidArgument("gather job was already awaited or abandoned".into())
        })??;
        let transition = TicketTransitionGuard {
            job,
            gpu_ticket: Some(gpu_ticket),
        };
        if gpu_ticket != 0 {
            gpu.tickets.wait_on_stream(compute_stream, gpu_ticket)?;
        }
        transition.commit();
        Ok(())
    }

    pub fn abandon(&self, job: &GatherJob) -> Result<()> {
        if job.table_id != self.id {
            return Err(LoaderError::InvalidArgument(
                "gather job does not belong to this IndexedFileTensor".into(),
            ));
        }
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(());
        };
        if let Some(Ok(gpu_ticket)) = job.take_ticket() {
            let transition = TicketTransitionGuard {
                job,
                gpu_ticket: Some(gpu_ticket),
            };
            if gpu_ticket != 0 {
                gpu.tickets.sync_host(gpu_ticket)?;
            }
            transition.commit();
        }
        Ok(())
    }

    /// Clear cached rows and release idle pinned GPU staging buffers while keeping
    /// open shard file descriptors and the async runner ready for subsequent gathers.
    pub fn clear_idle(&self) -> Result<()> {
        if let Some(ref gpu) = self.gpu {
            let (ack_tx, ack_rx) = mpsc::channel();
            {
                let guard = self.engine.read();
                if guard.is_none() {
                    return Err(LoaderError::State("IndexedFileTensor is closed".into()));
                }
                let tx_guard = gpu.tx.lock();
                let tx = tx_guard
                    .as_ref()
                    .ok_or_else(|| LoaderError::State("IndexedFileTensor is closed".into()))?;
                tx.send(AsyncCommand::ClearIdle(ack_tx)).map_err(|_| {
                    LoaderError::State("IndexedFileTensor async runner exited".into())
                })?;
            }
            return ack_rx
                .recv()
                .map_err(|_| LoaderError::State("IndexedFileTensor async runner exited".into()))?;
        }
        let guard = self.engine.read();
        let engine = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("IndexedFileTensor is closed".into()))?;
        engine.cache.lock().clear();
        Ok(())
    }

    pub fn close(&self) -> Result<()> {
        let _close_guard = self.close_lock.lock();
        let taken = self.engine.write().take();
        if taken.is_none() {
            return Ok(());
        }
        let sync_res = if let Some(ref gpu) = self.gpu {
            drop(gpu.tx.lock().take());
            if let Some(h) = gpu.runner.lock().take() {
                let _ = h.join();
            }
            gpu.tickets.sync_all()
        } else {
            Ok(())
        };
        drop(taken);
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
                io_ops: eng.io_ops.load(Ordering::Relaxed),
                deduped_rows: eng.deduped_rows.load(Ordering::Relaxed),
                closed: false,
            },
            None => IndexedFileTensorStats {
                total_rows: self.total_rows,
                row_bytes: self.row_bytes,
                open_files: 0,
                cache: RowCacheStats::default(),
                disk_reads: 0,
                io_ops: 0,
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
    use std::fs::File;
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

    #[cfg_attr(
        miri,
        ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
    )]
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
                    cache_bytes: 16 * 1024,
                    staging_bytes: 16 * row_bytes,
                },
            )
            .unwrap();
            assert_eq!(t.stats().open_files, 40);
            assert_eq!(t.staging_rows(), 16);
            assert!(t.stats().cache.capacity_rows >= 32);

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
            assert!(t.stats().io_ops <= 5);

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

    #[cfg_attr(
        miri,
        ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
    )]
    #[test]
    fn coalesces_same_page_and_contiguous_pages_into_minimal_io_ops() {
        let dir = tempfile::tempdir().unwrap();
        let row_bytes = 128usize;
        let nrows = 512usize;
        let payload: Vec<u8> = (0..(nrows * row_bytes))
            .map(|i| ((i * 29 + i / row_bytes) & 0xFF) as u8)
            .collect();
        let p = dir.path().join("coal.safetensors");
        write_st(&p, "U8", &[nrows, row_bytes], &payload);
        let idx = SafetensorsIndex::open(&p, false).unwrap();
        let sl = idx.get("w").unwrap().clone();
        let fp = idx.file(sl.file_id).unwrap().clone();

        for direct_io in [true, false] {
            let t = IndexedFileTensor::new(
                vec![(fp.clone(), sl.clone())],
                None,
                IndexedFileTensorConfig {
                    direct_io,
                    cache_bytes: 0,
                    staging_bytes: 64 * 1024,
                },
            )
            .unwrap();

            let mut q: Vec<i64> = (0..16).map(|k| k * 5).collect();
            q.push((nrows - 1) as i64);
            let mut dst = vec![0u8; q.len() * row_bytes];
            t.index_select_cpu(&q, &mut dst).unwrap();
            for (pos, &r) in q.iter().enumerate() {
                assert_eq!(
                    &dst[pos * row_bytes..(pos + 1) * row_bytes],
                    &payload[(r as usize) * row_bytes..(r as usize + 1) * row_bytes]
                );
            }
            assert_eq!(t.stats().disk_reads, q.len() as u64);
            assert!(
                t.stats().io_ops <= 2,
                "expected <= 2 coalesced ops, got {}",
                t.stats().io_ops
            );

            let all_q: Vec<i64> = (0..nrows as i64).rev().collect();
            let mut all_dst = vec![0u8; all_q.len() * row_bytes];
            t.index_select_cpu(&all_q, &mut all_dst).unwrap();
            for (pos, &r) in all_q.iter().enumerate() {
                assert_eq!(
                    &all_dst[pos * row_bytes..(pos + 1) * row_bytes],
                    &payload[(r as usize) * row_bytes..(r as usize + 1) * row_bytes]
                );
            }
            let delta_ops = t.stats().io_ops - 2;
            assert!(
                delta_ops <= 6,
                "expected 512 rows to coalesce into <= 6 16KiB ops, got {delta_ops}"
            );
            t.close().unwrap();
        }
    }

    #[cfg_attr(
        miri,
        ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
    )]
    #[test]
    fn oversized_rows_and_truncated_file_handle_fallback_and_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let row_bytes = 24 * 1024usize;
        let nrows = 4usize;
        let payload: Vec<u8> = (0..(nrows * row_bytes))
            .map(|i| ((i * 19 + i / row_bytes) & 0xFF) as u8)
            .collect();
        let p = dir.path().join("big.safetensors");
        write_st(&p, "U8", &[nrows, row_bytes], &payload);
        let idx = SafetensorsIndex::open(&p, false).unwrap();
        let sl = idx.get("w").unwrap().clone();
        let fp = idx.file(sl.file_id).unwrap().clone();

        let t = IndexedFileTensor::new(
            vec![(fp, sl)],
            None,
            IndexedFileTensorConfig {
                direct_io: true,
                cache_bytes: 0,
                staging_bytes: 64 * 1024,
            },
        )
        .unwrap();
        let q = [3i64, 1, 0, 2];
        let mut dst = vec![0u8; q.len() * row_bytes];
        t.index_select_cpu(&q, &mut dst).unwrap();
        for (pos, &r) in q.iter().enumerate() {
            assert_eq!(
                &dst[pos * row_bytes..(pos + 1) * row_bytes],
                &payload[(r as usize) * row_bytes..(r as usize + 1) * row_bytes]
            );
        }

        let f_trunc = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f_trunc.set_len(4096).unwrap();
        drop(f_trunc);
        assert!(
            t.index_select_cpu(&[2, 3], &mut vec![0u8; 2 * row_bytes])
                .is_err()
        );
        t.close().unwrap();
    }

    #[cfg_attr(
        miri,
        ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
    )]
    #[test]
    fn async_gpu_chunking_cached_dedup_abandon_and_partial_failure_sync() {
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
                cache_bytes: 4096,
                staging_bytes: 4 * row_bytes,
            },
        )
        .unwrap();
        assert_eq!(t.staging_rows(), 4);
        assert_eq!(fake.stats().registered_regions, 2);

        let gather_into = |indices: &[i64], dst: &mut [u8]| {
            // SAFETY: `dst` is a live writable CPU buffer passed to `FakeGpuRuntime` in this test.
            unsafe {
                t.index_select_async(
                    indices,
                    dst.as_mut_ptr() as usize,
                    dst.len(),
                    StreamHandle(2),
                    StreamHandle(1),
                )
            }
        };

        // 13 indices spanning 4 chunks with only 4 unique rows: S3-FIFO RAM cache deduplicates
        // across chunks so each unique row reads from disk exactly once!
        let q: Vec<i64> = (0..13).map(|i| (i * 5) % 20).collect();
        let mut dst = vec![0u8; 13 * row_bytes];
        let job = gather_into(&q, &mut dst).unwrap().unwrap();
        t.wait(&job, StreamHandle(1)).unwrap();
        assert_eq!(fake.stats().h2d_calls, 4);
        assert_eq!(t.stats().disk_reads, 4);
        for (pos, &r) in q.iter().enumerate() {
            assert_eq!(
                &dst[pos * row_bytes..(pos + 1) * row_bytes],
                &payload[(r as usize) * row_bytes..(r as usize + 1) * row_bytes]
            );
        }

        // Empty async gather returns Ok(None).
        let empty = gather_into(&[], &mut []).unwrap();
        assert!(empty.is_none());

        // Partial multi-chunk H2D failure quiesces copy_stream before returning Err.
        fake.set_fail_h2d_on_call(2);
        let syncs_before = fake.stats().stream_syncs;
        let mut dst2 = vec![0u8; 8 * row_bytes];
        let fail_job = gather_into(&(0..8i64).collect::<Vec<_>>(), &mut dst2)
            .unwrap()
            .unwrap();
        assert!(t.wait(&fail_job, StreamHandle(1)).is_err());
        assert_eq!(fake.stats().stream_syncs, syncs_before + 1);
        assert!(t.wait(&fail_job, StreamHandle(1)).is_err());

        // Capture guard: wait() rejects capturing compute_stream without consuming the job.
        fake.set_fail_h2d_on_call(0);
        let mut dst_cap = vec![0u8; 2 * row_bytes];
        let cap_job = gather_into(&[11, 12], &mut dst_cap).unwrap().unwrap();
        fake.set_capturing(true);
        assert!(t.wait(&cap_job, StreamHandle(1)).is_err());
        fake.set_capturing(false);
        t.wait(&cap_job, StreamHandle(1)).unwrap();
        assert_eq!(
            &dst_cap[..row_bytes],
            &payload[11 * row_bytes..12 * row_bytes]
        );

        // Abandon drains cleanly after recovery.
        let mut dst3 = vec![0u8; 2 * row_bytes];
        let ab = gather_into(&[13, 19], &mut dst3).unwrap().unwrap();
        t.abandon(&ab).unwrap();
        assert_eq!(&dst3[..row_bytes], &payload[13 * row_bytes..14 * row_bytes]);
        t.close().unwrap();
        assert_eq!(fake.stats().registered_regions, 0);
    }

    #[cfg_attr(
        miri,
        ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
    )]
    #[test]
    fn clear_idle_releases_row_cache_and_pinned_staging_then_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let row_bytes = 64usize;
        let payload: Vec<u8> = (0..(16 * row_bytes))
            .map(|i| ((i * 29 + 7) & 0xFF) as u8)
            .collect();
        let p = dir.path().join("idle.safetensors");
        write_st(&p, "U8", &[16, row_bytes], &payload);
        let idx = SafetensorsIndex::open(&p, false).unwrap();
        let sl = idx.get("w").unwrap().clone();
        let fp = idx.file(sl.file_id).unwrap().clone();

        // 1. CPU-only IndexedFileTensor: clear_idle drops cached rows and re-warms cleanly.
        let cpu_t = IndexedFileTensor::new(
            vec![(fp.clone(), sl.clone())],
            None,
            IndexedFileTensorConfig {
                direct_io: false,
                cache_bytes: 4096,
                staging_bytes: 4 * row_bytes,
            },
        )
        .unwrap();
        let mut cpu_dst = vec![0u8; 3 * row_bytes];
        cpu_t.index_select_cpu(&[0, 5, 11], &mut cpu_dst).unwrap();
        assert_eq!(cpu_t.stats().cache.cached_rows, 3);
        cpu_t.clear_idle().unwrap();
        assert_eq!(cpu_t.stats().cache.cached_rows, 0);
        assert!(cpu_t.stats().cache.capacity_rows > 0);
        assert_eq!(cpu_t.stats().open_files, 1);
        // Re-gather after clear_idle re-reads from disk and re-populates cache.
        let reads_before = cpu_t.stats().disk_reads;
        cpu_t.index_select_cpu(&[0, 5, 11], &mut cpu_dst).unwrap();
        assert_eq!(cpu_t.stats().disk_reads, reads_before + 3);
        assert_eq!(cpu_t.stats().cache.cached_rows, 3);
        cpu_t.close().unwrap();
        assert!(cpu_t.clear_idle().is_err());

        // 2. Async GPU IndexedFileTensor: clear_idle drains in-flight work, unpins staging,
        // clears row cache, is idempotent, and lazily re-pins staging on the next async gather.
        let fake = Arc::new(FakeGpuRuntime::new());
        let rt: Arc<dyn GpuRuntime> = fake.clone();
        let ring = Arc::new(TicketRing::new(rt, 64).unwrap());
        let gpu_t = IndexedFileTensor::new(
            vec![(fp, sl)],
            Some(ring),
            IndexedFileTensorConfig {
                direct_io: true,
                cache_bytes: 4096,
                staging_bytes: 4 * row_bytes,
            },
        )
        .unwrap();
        assert_eq!(fake.stats().registered_regions, 2);

        let mut dst_inflight = vec![0u8; 6 * row_bytes];
        let q_inflight = [1i64, 3, 5, 7, 9, 15];
        // Submit an async gather and call clear_idle() BEFORE wait(): FIFO queue ordering
        // completes the gather and host-syncs DMA before unpinning staging!
        // SAFETY: `dst_inflight` stays live until after `wait()` completes below.
        let job = unsafe {
            gpu_t.index_select_async(
                &q_inflight,
                dst_inflight.as_mut_ptr() as usize,
                dst_inflight.len(),
                StreamHandle(2),
                StreamHandle(1),
            )
        }
        .unwrap()
        .unwrap();
        gpu_t.clear_idle().unwrap();
        assert_eq!(fake.stats().registered_regions, 0);
        assert_eq!(gpu_t.stats().cache.cached_rows, 0);
        assert_eq!(gpu_t.stats().open_files, 1);
        gpu_t.wait(&job, StreamHandle(1)).unwrap();
        for (pos, &r) in q_inflight.iter().enumerate() {
            assert_eq!(
                &dst_inflight[pos * row_bytes..(pos + 1) * row_bytes],
                &payload[(r as usize) * row_bytes..(r as usize + 1) * row_bytes]
            );
        }

        // Second clear_idle() is an idempotent no-op.
        gpu_t.clear_idle().unwrap();
        assert_eq!(fake.stats().registered_regions, 0);

        // If staging re-pinning fails after clear_idle(), the error propagates cleanly
        // without poisoning the runner, and subsequent gathers recover once pinning succeeds.
        fake.set_fail_host_register(true);
        let mut dst_fail = vec![0u8; 2 * row_bytes];
        // SAFETY: `dst_fail` stays live until after `wait()` completes below.
        let job_fail = unsafe {
            gpu_t.index_select_async(
                &[0, 1],
                dst_fail.as_mut_ptr() as usize,
                dst_fail.len(),
                StreamHandle(2),
                StreamHandle(1),
            )
        }
        .unwrap()
        .unwrap();
        assert!(gpu_t.wait(&job_fail, StreamHandle(1)).is_err());
        assert_eq!(fake.stats().registered_regions, 0);
        fake.set_fail_host_register(false);

        // Next async gather lazily re-allocates pinned staging slots and re-populates cache.
        let mut dst_after = vec![0u8; 3 * row_bytes];
        let q_after = [2i64, 8, 14];
        // SAFETY: `dst_after` stays live until after `wait()` completes below.
        let job2 = unsafe {
            gpu_t.index_select_async(
                &q_after,
                dst_after.as_mut_ptr() as usize,
                dst_after.len(),
                StreamHandle(2),
                StreamHandle(1),
            )
        }
        .unwrap()
        .unwrap();
        gpu_t.wait(&job2, StreamHandle(1)).unwrap();
        assert_eq!(fake.stats().registered_regions, 2);
        assert_eq!(gpu_t.stats().cache.cached_rows, 3);
        for (pos, &r) in q_after.iter().enumerate() {
            assert_eq!(
                &dst_after[pos * row_bytes..(pos + 1) * row_bytes],
                &payload[(r as usize) * row_bytes..(r as usize + 1) * row_bytes]
            );
        }

        gpu_t.close().unwrap();
        assert_eq!(fake.stats().registered_regions, 0);
        assert!(gpu_t.clear_idle().is_err());
    }
}
