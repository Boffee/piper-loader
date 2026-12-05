use std::collections::HashMap;
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex, RwLock};

use crate::direct_io::{advise_random, open_file_maybe_direct, pread_direct_some, pread_exact};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, StreamHandle};
use crate::host_memory::{AlignedRegion, align_up, os_page_size};
use crate::io_pool::{IoPool, WorkerScratch};
use crate::row_cache::{RowCacheStats, S3FifoRowCache};
use crate::safetensors::{DType, FileFingerprint, SliceLayout, TensorSlice};
use crate::ticket_ring::TicketRing;

/// Default per-slot pinned staging budget (4 MiB per slot, 8 MiB double-buffered).
pub const DEFAULT_STAGING_BYTES: usize = 4 * 1024 * 1024;

const DIRECT_ALIGNMENT: usize = 4096;
const DIRECT_ALIGNMENT_U64: u64 = DIRECT_ALIGNMENT as u64;
const MAX_MISS_WAVE_BYTES: usize = 16 * 1024 * 1024;
const MAX_GLOBAL_DEDUP_BYTES: usize = 32 * 1024 * 1024;
const MIN_GLOBAL_DEDUP_BYTES: usize = 64 * 1024;

static NEXT_FILE_UID: AtomicU64 = AtomicU64::new(1);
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
    uid: u64,
    fp: FileFingerprint,
    primary: File,
    primary_is_direct: AtomicBool,
    fallback: OnceLock<File>,
    fallback_lock: Mutex<()>,
}

impl OpenedShardFile {
    fn open(fp: FileFingerprint, direct_io: bool) -> Result<Self> {
        let (file, is_direct) = open_file_maybe_direct(&fp.path, direct_io)?;
        fp.verify_open_file(&file)?;
        if !is_direct {
            advise_random(&file);
        }
        Ok(Self {
            uid: NEXT_FILE_UID.fetch_add(1, Ordering::Relaxed),
            fp,
            primary: file,
            primary_is_direct: AtomicBool::new(is_direct),
            fallback: OnceLock::new(),
            fallback_lock: Mutex::new(()),
        })
    }

    fn buffered_fallback(&self) -> Result<&File> {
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
struct MissTask {
    file_idx: u32,
    offset: u64,
    dst_offset: usize,
    row_id: u64,
}

fn read_row_into(
    file: &OpenedShardFile,
    batch_uid: u64,
    offset: u64,
    dst: &mut [u8],
    scratch: &mut WorkerScratch,
) -> Result<()> {
    if !file.primary_is_direct.load(Ordering::Acquire) {
        return pread_exact(file.fallback.get().unwrap_or(&file.primary), offset, dst);
    }
    let aligned_start = offset & !(DIRECT_ALIGNMENT_U64 - 1);
    let prefix = (offset - aligned_start) as usize;
    let page = os_page_size().max(DIRECT_ALIGNMENT);
    let span_end = prefix
        .checked_add(dst.len())
        .filter(|&n| n <= (isize::MAX as usize) - (page - 1))
        .ok_or_else(|| LoaderError::InvalidArgument("direct read size overflowed".into()))?;
    if scratch.try_copy_cached_page(batch_uid, file.uid, aligned_start, prefix, span_end, dst) {
        return Ok(());
    }
    let aligned_len = align_up(span_end, DIRECT_ALIGNMENT);
    let stage = scratch.bounce_mut(aligned_len)?;
    if let Ok(got) = pread_direct_some(&file.primary, file.fp.len, aligned_start, stage)
        && got >= span_end
    {
        dst.copy_from_slice(&stage[prefix..span_end]);
        scratch.record_cached_page(batch_uid, file.uid, aligned_start, got);
        return Ok(());
    }
    scratch.clear_cached_page();
    pread_exact(file.buffered_fallback()?, offset, dst)
}

fn try_alloc_zeroed(len: usize, label: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| LoaderError::InvalidArgument(format!("{label} allocation failed")))?;
    buf.resize(len, 0);
    Ok(buf)
}

// --- Core GatherEngine ------------------------------------------------------

struct GatherEngine {
    row_bytes: usize,
    total_rows: u64,
    shards: Vec<ShardEntry>,
    files: Arc<[OpenedShardFile]>,
    cache_enabled: bool,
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

    fn probe_cache_into(
        &self,
        items: impl ExactSizeIterator<Item = (u64, usize)>,
        dst: &mut [u8],
    ) -> Result<Vec<MissTask>> {
        let mut misses = Vec::new();
        if self.cache_enabled {
            let mut cache = self.cache.lock();
            for (row_id, dst_pos) in items {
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
            for (row_id, dst_pos) in items {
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

    /// Gather already-unique row IDs into `dst` (which must be `unique_ids.len() * row_bytes`).
    fn gather_unique(&self, unique_ids: &[u64], dst: &mut [u8]) -> Result<()> {
        let misses = self.probe_cache_into(
            unique_ids
                .iter()
                .enumerate()
                .map(|(pos, &row_id)| (row_id, pos)),
            dst,
        )?;
        self.read_misses(misses, dst)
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
        let mut unique: Vec<(u64, usize)> = Vec::new();
        unique
            .try_reserve_exact(indices.len())
            .map_err(|_| LoaderError::InvalidArgument("dedup buffer allocation failed".into()))?;
        let mut dups: Vec<(usize, usize)> = Vec::new();
        if indices.len() == 1 {
            unique.push((indices[0], 0));
        } else {
            let mut seen: HashMap<u64, usize> = HashMap::new();
            seen.try_reserve(indices.len())
                .map_err(|_| LoaderError::InvalidArgument("dedup map allocation failed".into()))?;
            for (pos, &row_id) in indices.iter().enumerate() {
                if let Some(&first_pos) = seen.get(&row_id) {
                    dups.try_reserve(1).map_err(|_| {
                        LoaderError::InvalidArgument("dup list allocation failed".into())
                    })?;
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
        let misses = self.probe_cache_into(unique.iter().copied(), dst)?;

        // 3. Read misses sorted by `(file_idx, offset)` via the shared global IoPool.
        self.read_misses(misses, dst)?;

        // 4. Fan out deduplicated rows within `dst`.
        for (src_pos, dst_pos) in dups {
            let src_off = src_pos * self.row_bytes;
            dst.copy_within(src_off..src_off + self.row_bytes, dst_pos * self.row_bytes);
        }
        Ok(())
    }

    fn read_misses(&self, mut misses: Vec<MissTask>, dst: &mut [u8]) -> Result<()> {
        if misses.is_empty() {
            return Ok(());
        }
        if misses.len() > 1 {
            misses.sort_unstable_by_key(|m| (m.file_idx, m.offset));
        }

        let pool = IoPool::global();
        let batch_uid = IoPool::next_batch_uid();
        let wave_rows = (MAX_MISS_WAVE_BYTES / self.row_bytes).max(1);

        // Single miss or giant row (> MAX_MISS_WAVE_BYTES): read directly into `dst` with zero temp buffer.
        if misses.len() == 1 || wave_rows == 1 {
            pool.with_caller_scratch(|scratch| {
                for m in &misses {
                    read_row_into(
                        &self.files[m.file_idx as usize],
                        batch_uid,
                        m.offset,
                        &mut dst[m.dst_offset..m.dst_offset + self.row_bytes],
                        scratch,
                    )?;
                }
                Ok::<(), LoaderError>(())
            })?;
            self.disk_reads
                .fetch_add(misses.len() as u64, Ordering::Relaxed);
            if self.cache_enabled {
                let mut cache = self.cache.lock();
                for m in &misses {
                    cache.insert(m.row_id, &dst[m.dst_offset..m.dst_offset + self.row_bytes]);
                }
            }
            return Ok(());
        }

        // Multi-miss bounded waves: read in parallel into a safe contiguous wave buffer,
        // then scatter into `dst` and insert into the optional row cache.
        let max_wave = wave_rows.min(misses.len());
        let mut wave_buf = try_alloc_zeroed(max_wave * self.row_bytes, "miss wave buffer")?;

        for wave in misses.chunks(max_wave) {
            let wave_bytes = wave.len() * self.row_bytes;
            let chunk_size = if wave.len() >= pool.num_workers() * 8 {
                8
            } else {
                1
            };
            pool.parallel_for_chunks_mut(
                &mut wave_buf[..wave_bytes],
                self.row_bytes,
                chunk_size,
                |idx, row_dst, scratch| {
                    let m = wave[idx];
                    read_row_into(
                        &self.files[m.file_idx as usize],
                        batch_uid,
                        m.offset,
                        row_dst,
                        scratch,
                    )
                },
            )?;
            self.disk_reads
                .fetch_add(wave.len() as u64, Ordering::Relaxed);
            for (i, m) in wave.iter().enumerate() {
                let src = &wave_buf[i * self.row_bytes..(i + 1) * self.row_bytes];
                dst[m.dst_offset..m.dst_offset + self.row_bytes].copy_from_slice(src);
            }
            if self.cache_enabled {
                let mut cache = self.cache.lock();
                for (i, m) in wave.iter().enumerate() {
                    let src = &wave_buf[i * self.row_bytes..(i + 1) * self.row_bytes];
                    cache.insert(m.row_id, src);
                }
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

    fn begin_wait(&self) -> Result<Result<u64>> {
        let mut st = self.state.lock();
        loop {
            match std::mem::replace(&mut *st, JobState::Consumed) {
                state @ (JobState::Pending | JobState::Waiting) => {
                    *st = state;
                    self.done_cvar.wait(&mut st);
                }
                JobState::Done(Ok(ticket)) => {
                    *st = JobState::Waiting;
                    return Ok(Ok(ticket));
                }
                JobState::Done(Err(err)) => {
                    self.done_cvar.notify_all();
                    return Ok(Err(err));
                }
                JobState::Consumed => {
                    return Err(LoaderError::InvalidArgument(
                        "gather job was already awaited or abandoned".into(),
                    ));
                }
            }
        }
    }

    fn begin_abandon(&self) -> Option<Result<u64>> {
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

struct AsyncRequest {
    job: Option<Arc<GatherJob>>,
    indices: Vec<u64>,
    dst_ptr: usize,
    copy_stream: StreamHandle,
    prev_compute_ticket: u64,
}

impl Drop for AsyncRequest {
    fn drop(&mut self) {
        // Completes queued or active requests if the runner ever unwinds unexpectedly.
        if let Some(job) = self.job.take() {
            job.complete(Err(LoaderError::State(
                "async gather runner exited before completing request".into(),
            )));
        }
    }
}

struct StagingSlot {
    region: AlignedRegion,
    busy_ticket: u64,
}

struct GpuAsync {
    tickets: Arc<TicketRing>,
    tx: Mutex<Option<mpsc::Sender<AsyncRequest>>>,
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
        let rt = self.tickets.runtime();
        let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id());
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
    rx: mpsc::Receiver<AsyncRequest>,
    engine: Arc<GatherEngine>,
    tickets: Arc<TicketRing>,
    staging: [StagingSlot; 2],
    staging_rows: usize,
    slot_bytes: usize,
) {
    let mut guard = StagingSyncGuard {
        tickets,
        staging: Some(staging),
        poisoned: false,
    };
    let mut slot_cursor = 0usize;
    while let Ok(mut req) = rx.recv() {
        let result = if guard.poisoned {
            Err(LoaderError::State(
                "IndexedFileTensor async runner is poisoned after GPU sync failure; close() required"
                    .into(),
            ))
        } else {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_async_gpu_job(
                    &req,
                    &engine,
                    &guard.tickets,
                    guard.staging.as_mut().expect("staging alive"),
                    staging_rows,
                    slot_bytes,
                    &mut slot_cursor,
                    &mut guard.poisoned,
                )
            })) {
                Ok(r) => r,
                Err(_) => {
                    quiesce_copy_stream_or_poison(
                        &guard.tickets,
                        req.copy_stream,
                        &mut guard.poisoned,
                    );
                    Err(LoaderError::State("async gather runner panicked".into()))
                }
            }
        };
        if let Some(job) = req.job.take() {
            job.complete(result);
        }
    }
}

/// Optional cross-chunk global deduplication table for multi-chunk GPU gathers.
struct GlobalDedupPlan {
    unique_buf: Vec<u8>,
    pos_to_unique: Vec<u32>,
}

fn try_global_dedup(
    indices: &[u64],
    engine: &GatherEngine,
    slot_bytes: usize,
) -> Result<Option<GlobalDedupPlan>> {
    let dedup_cap = slot_bytes
        .saturating_mul(4)
        .clamp(MIN_GLOBAL_DEDUP_BYTES, MAX_GLOBAL_DEDUP_BYTES);
    let max_unique = (dedup_cap / engine.row_bytes).min(u32::MAX as usize);
    if max_unique == 0
        || indices.len().saturating_mul(std::mem::size_of::<u32>()) > MAX_GLOBAL_DEDUP_BYTES
    {
        return Ok(None);
    }
    let reserve_unique = indices.len().min(max_unique);
    let mut seen: HashMap<u64, u32> = HashMap::new();
    let mut unique_ids: Vec<u64> = Vec::new();
    let mut pos_to_unique: Vec<u32> = Vec::new();
    if seen.try_reserve(reserve_unique).is_err()
        || unique_ids.try_reserve_exact(reserve_unique).is_err()
        || pos_to_unique.try_reserve_exact(indices.len()).is_err()
    {
        return Ok(None);
    }
    for &row_id in indices {
        if let Some(&uidx) = seen.get(&row_id) {
            pos_to_unique.push(uidx);
        } else {
            if unique_ids.len() >= max_unique {
                return Ok(None);
            }
            let uidx = unique_ids.len() as u32;
            seen.insert(row_id, uidx);
            unique_ids.push(row_id);
            pos_to_unique.push(uidx);
        }
    }
    let dup_count = indices.len() - unique_ids.len();
    if dup_count == 0 {
        return Ok(None);
    }
    let Some(unique_bytes) = unique_ids.len().checked_mul(engine.row_bytes) else {
        return Ok(None);
    };
    let mut unique_buf = Vec::new();
    if unique_buf.try_reserve_exact(unique_bytes).is_err() {
        return Ok(None);
    }
    unique_buf.resize(unique_bytes, 0);
    engine
        .deduped_rows
        .fetch_add(dup_count as u64, Ordering::Relaxed);
    engine.gather_unique(&unique_ids, &mut unique_buf)?;
    Ok(Some(GlobalDedupPlan {
        unique_buf,
        pos_to_unique,
    }))
}

#[allow(clippy::too_many_arguments)]
fn run_async_gpu_job(
    req: &AsyncRequest,
    engine: &GatherEngine,
    ring: &Arc<TicketRing>,
    slots: &mut [StagingSlot; 2],
    staging_rows: usize,
    slot_bytes: usize,
    slot_cursor: &mut usize,
    poisoned: &mut bool,
) -> Result<u64> {
    let runtime = ring.runtime();
    let mut last_ticket = 0u64;
    let mut dst_off = 0usize;
    let mut waited_prev = false;
    let mut touched = [false; 2];

    let res: Result<u64> = (|| {
        // When a multi-chunk batch contains repeated IDs and unique rows fit within the
        // bounded dedup ceiling, gather each unique row once globally and stream chunks.
        let global_plan = if req.indices.len() > staging_rows {
            try_global_dedup(&req.indices, engine, slot_bytes)?
        } else {
            None
        };

        let total = req.indices.len();
        let mut offset_rows = 0usize;
        while offset_rows < total {
            let chunk_rows = (total - offset_rows).min(staging_rows);
            let chunk_bytes = chunk_rows * engine.row_bytes;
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
            if let Some(ref plan) = global_plan {
                for (i, &uidx) in plan.pos_to_unique[offset_rows..offset_rows + chunk_rows]
                    .iter()
                    .enumerate()
                {
                    let src_off = (uidx as usize) * engine.row_bytes;
                    let dst_row_off = i * engine.row_bytes;
                    stage[dst_row_off..dst_row_off + engine.row_bytes]
                        .copy_from_slice(&plan.unique_buf[src_off..src_off + engine.row_bytes]);
                }
            } else {
                engine
                    .gather_validated(&req.indices[offset_rows..offset_rows + chunk_rows], stage)?;
            }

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
        && quiesce_copy_stream_or_poison(ring, req.copy_stream, poisoned)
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
        let engine = Arc::new(GatherEngine {
            row_bytes,
            total_rows,
            shards: shard_entries,
            files: Arc::from(opened_files),
            cache_enabled,
            cache: Mutex::new(cache),
            disk_reads: AtomicU64::new(0),
            deduped_rows: AtomicU64::new(0),
        });

        let gpu = if let Some(ring) = tickets {
            let rt = ring.runtime();
            let staging = {
                let _dev = DeviceGuard::enter_optional(rt.as_ref(), ring.device_id())?;
                [
                    StagingSlot {
                        region: AlignedRegion::allocate_pinned(slot_bytes, Arc::clone(rt))?,
                        busy_ticket: 0,
                    },
                    StagingSlot {
                        region: AlignedRegion::allocate_pinned(slot_bytes, Arc::clone(rt))?,
                        busy_ticket: 0,
                    },
                ]
            };
            let (tx, rx) = mpsc::channel();
            let runner = {
                let (eng, r) = (Arc::clone(&engine), Arc::clone(&ring));
                thread::Builder::new()
                    .name("piper-idx-async".into())
                    .spawn(move || {
                        async_runner_loop(rx, eng, r, staging, staging_rows, slot_bytes)
                    })?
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

        let job = Arc::new(GatherJob::new(self.id));
        let tx_guard = gpu.tx.lock();
        let tx = tx_guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("IndexedFileTensor is closed".into()))?;
        tx.send(AsyncRequest {
            job: Some(Arc::clone(&job)),
            indices: validated,
            dst_ptr,
            copy_stream,
            prev_compute_ticket,
        })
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
        let gpu_ticket = job.begin_wait()??;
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
        if let Some(Ok(gpu_ticket)) = job.begin_abandon() {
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
    fn async_gpu_chunking_global_dedup_abandon_and_partial_failure_sync() {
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
                staging_bytes: 4 * row_bytes,
            },
        )
        .unwrap();
        assert_eq!(t.staging_rows(), 4);

        // 13 indices spanning 4 chunks with only 4 unique rows: cross-chunk global dedup
        // reads each unique row exactly once even with cache_bytes = 0!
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
            .unwrap()
        };
        t.wait(&job, StreamHandle(1)).unwrap();
        assert_eq!(fake.stats().h2d_calls, 4);
        assert_eq!(t.stats().disk_reads, 4);
        assert_eq!(t.stats().deduped_rows, 9);
        for (pos, &r) in q.iter().enumerate() {
            assert_eq!(
                &dst[pos * row_bytes..(pos + 1) * row_bytes],
                &payload[(r as usize) * row_bytes..(r as usize + 1) * row_bytes]
            );
        }

        // Empty async gather returns Ok(None).
        let empty = unsafe {
            t.index_select_async(&[], 0, 0, StreamHandle(2), StreamHandle(1))
                .unwrap()
        };
        assert!(empty.is_none());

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
            .unwrap()
        };
        assert!(t.wait(&fail_job, StreamHandle(1)).is_err());
        assert_eq!(fake.stats().stream_syncs, syncs_before + 1);
        // Re-waiting a failed job must still fail (never silently return ok).
        assert!(t.wait(&fail_job, StreamHandle(1)).is_err());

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
            .unwrap()
        };
        fake.set_capturing(true);
        assert!(t.wait(&cap_job, StreamHandle(1)).is_err());
        fake.set_capturing(false);
        t.wait(&cap_job, StreamHandle(1)).unwrap();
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
            .unwrap()
        };
        t.abandon(&ab).unwrap();
        assert_eq!(&dst3[..row_bytes], &payload[3 * row_bytes..4 * row_bytes]);
        t.close().unwrap();
        assert_eq!(fake.stats().registered_regions, 0);
    }
}
