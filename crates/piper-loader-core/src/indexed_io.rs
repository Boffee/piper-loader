use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex, RwLock};

use crate::async_page_io::{AsyncPageReader, MissTask, OpenedShardFile, plan_read_ops};
use crate::direct_io::check_disjoint_ranges;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, StreamHandle, validate_gpu_range};
use crate::host_memory::{AlignedRegion, os_page_size};
use crate::row_cache::{RowCacheStats, S3FifoRowCache};
use crate::safetensors::{DType, FileFingerprint, SliceLayout, TensorSlice};
use crate::ticket_ring::TicketRing;

/// Default per-slot pinned staging budget (4 MiB per slot, 8 MiB double-buffered).
pub const DEFAULT_STAGING_BYTES: usize = 4 * 1024 * 1024;

const STACK_DEDUP_LIMIT: usize = 32;
const FIELD_ALIGN: usize = 64;
const MAX_FIELDS: usize = 64;

#[inline]
fn align_up_64(n: usize) -> Option<usize> {
    n.checked_add(FIELD_ALIGN - 1)
        .map(|v| v & !(FIELD_ALIGN - 1))
}

fn validate_disjoint_ranges(ranges: &[(usize, usize)]) -> Result<()> {
    if ranges.len() <= 1 {
        return Ok(());
    }
    let mut spans = Vec::with_capacity(ranges.len());
    for &(start, len) in ranges {
        if len == 0 {
            continue;
        }
        let end = start
            .checked_add(len)
            .ok_or_else(|| LoaderError::InvalidArgument("destination range overflowed".into()))?;
        spans.push((start, end));
    }
    check_disjoint_ranges(&mut spans, "indexed_gather")
}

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

struct FieldSpec {
    row_bytes: usize,
    cache_offset: usize,
    shards: Vec<ShardEntry>,
}

impl FieldSpec {
    #[inline]
    fn resolve_row(&self, row_id: u64) -> (u32, u64) {
        let shard = &self.shards[self.shards.partition_point(|s| s.end_row <= row_id)];
        (
            shard.file_idx,
            shard.base_offset + (row_id - shard.start_row) * shard.row_stride_bytes,
        )
    }
}

fn compute_packed_field_offsets(
    fields: &[FieldSpec],
    num_rows: usize,
) -> Result<(Vec<usize>, usize)> {
    let mut offs = Vec::with_capacity(fields.len());
    let mut cursor = 0usize;
    for (idx, field) in fields.iter().enumerate() {
        let f_bytes = num_rows
            .checked_mul(field.row_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?;
        let end = cursor
            .checked_add(f_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?;
        offs.push(cursor);
        cursor = if idx + 1 < fields.len() {
            align_up_64(end)
                .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?
        } else {
            end
        };
    }
    if cursor > isize::MAX as usize {
        return Err(LoaderError::InvalidArgument(
            "gather byte size exceeds isize::MAX".into(),
        ));
    }
    Ok((offs, cursor))
}

struct ProbeMisses {
    rows: Vec<(u64, usize)>,
    tasks: Vec<MissTask>,
}

struct GatherEngine {
    fields: Vec<FieldSpec>,
    total_rows: u64,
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

    fn push_row_misses(
        &self,
        row_id: u64,
        dst_pos: usize,
        field_dst_offs: &[usize],
        misses: &mut Vec<MissTask>,
    ) -> Result<()> {
        misses
            .try_reserve(self.fields.len())
            .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
        for (f, field) in self.fields.iter().enumerate() {
            let (file_idx, offset) = field.resolve_row(row_id);
            misses.push(MissTask {
                file_idx,
                offset,
                dst_offset: field_dst_offs[f] + dst_pos * field.row_bytes,
                len: field.row_bytes,
            });
        }
        Ok(())
    }

    fn probe_cache_into(
        &self,
        items: &[(u64, usize)],
        dst: &mut [u8],
        field_dst_offs: &[usize],
    ) -> Result<ProbeMisses> {
        let mut rows = Vec::new();
        let mut tasks = Vec::new();
        if self.cache_enabled {
            let mut cache = self.cache.lock();
            for &(row_id, dst_pos) in items {
                if let Some(cached) = cache.get_slice(row_id) {
                    for (f, field) in self.fields.iter().enumerate() {
                        let dst_off = field_dst_offs[f] + dst_pos * field.row_bytes;
                        let src_off = field.cache_offset;
                        dst[dst_off..dst_off + field.row_bytes]
                            .copy_from_slice(&cached[src_off..src_off + field.row_bytes]);
                    }
                } else {
                    rows.try_reserve(1).map_err(|_| {
                        LoaderError::InvalidArgument("miss list allocation failed".into())
                    })?;
                    rows.push((row_id, dst_pos));
                    self.push_row_misses(row_id, dst_pos, field_dst_offs, &mut tasks)?;
                }
            }
        } else {
            rows.try_reserve_exact(items.len())
                .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
            let total_misses = items
                .len()
                .checked_mul(self.fields.len())
                .ok_or_else(|| LoaderError::InvalidArgument("miss count overflowed".into()))?;
            tasks
                .try_reserve_exact(total_misses)
                .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
            for &(row_id, dst_pos) in items {
                rows.push((row_id, dst_pos));
                self.push_row_misses(row_id, dst_pos, field_dst_offs, &mut tasks)?;
            }
        }
        Ok(ProbeMisses { rows, tasks })
    }

    fn gather_packed(
        &self,
        indices: &[u64],
        dst: &mut [u8],
        field_dst_offs: &[usize],
    ) -> Result<()> {
        if field_dst_offs.len() != self.fields.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "field_dst_offs length {} != expected {}",
                field_dst_offs.len(),
                self.fields.len()
            )));
        }
        let mut ranges = Vec::with_capacity(self.fields.len());
        for (f, field) in self.fields.iter().enumerate() {
            let need = indices.len().checked_mul(field.row_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("gather output size overflowed".into())
            })?;
            let end = field_dst_offs[f].checked_add(need).ok_or_else(|| {
                LoaderError::InvalidArgument("gather destination offset overflowed".into())
            })?;
            if end > dst.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "field {f} destination range [{}..{end}) exceeds buffer length {}",
                    field_dst_offs[f],
                    dst.len()
                )));
            }
            ranges.push((field_dst_offs[f], need));
        }
        validate_disjoint_ranges(&ranges)?;
        if indices.is_empty() {
            return Ok(());
        }

        with_deduped(indices, |unique, dups| {
            let probed = self.probe_cache_into(unique, dst, field_dst_offs)?;
            self.read_misses(&probed.rows, probed.tasks, dst, field_dst_offs)?;
            if !dups.is_empty() {
                for (f, field) in self.fields.iter().enumerate() {
                    let base = field_dst_offs[f];
                    let rb = field.row_bytes;
                    for &(src_pos, dst_pos) in dups {
                        let src_off = base + src_pos * rb;
                        dst.copy_within(src_off..src_off + rb, base + dst_pos * rb);
                    }
                }
                self.deduped_rows
                    .fetch_add(dups.len() as u64, Ordering::Relaxed);
            }
            Ok(())
        })
    }

    fn read_misses(
        &self,
        missed_rows: &[(u64, usize)],
        mut misses: Vec<MissTask>,
        dst: &mut [u8],
        field_dst_offs: &[usize],
    ) -> Result<()> {
        if misses.is_empty() {
            return Ok(());
        }
        if misses.len() > 1 {
            misses.sort_unstable_by_key(|m| (m.file_idx, m.offset));
        }

        let ops = plan_read_ops(&misses)?;
        self.async_reader
            .read_ops(&self.files, &ops, &misses, dst)?;

        self.disk_reads
            .fetch_add(missed_rows.len() as u64, Ordering::Relaxed);
        self.io_ops.fetch_add(ops.len() as u64, Ordering::Relaxed);

        if self.cache_enabled {
            let mut cache = self.cache.lock();
            for &(row_id, dst_pos) in missed_rows {
                cache.insert_with(row_id, |slot_buf| {
                    for (f, field) in self.fields.iter().enumerate() {
                        let src_off = field_dst_offs[f] + dst_pos * field.row_bytes;
                        let dst_off = field.cache_offset;
                        slot_buf[dst_off..dst_off + field.row_bytes]
                            .copy_from_slice(&dst[src_off..src_off + field.row_bytes]);
                    }
                });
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
    dst_ptrs: Vec<usize>,
    single_dma: bool,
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
    let mut waited_prev = false;
    let mut touched = [false; 2];

    let res: Result<u64> = (|| {
        pool.ensure_slots()?;
        let slots = pool.slots.as_mut().expect("staging alive");
        let total = req.indices.len();
        let mut offset_rows = 0usize;
        while offset_rows < total {
            let chunk_rows = (total - offset_rows).min(staging_rows);
            let (stage_offs, stage_total) =
                compute_packed_field_offsets(&engine.fields, chunk_rows)?;
            let slot_idx = pool.cursor & 1;
            let slot = &mut slots[slot_idx];
            pool.cursor = pool.cursor.wrapping_add(1);
            if slot.busy_ticket != 0 {
                ring.sync_host(slot.busy_ticket)?;
                slot.busy_ticket = 0;
            }
            // SAFETY: `slot.region` is uniquely owned by this runner thread and its prior H2D
            // ticket was host-synced above; `stage_total <= slot.region.len()`.
            let stage =
                unsafe { std::slice::from_raw_parts_mut(slot.region.as_mut_ptr(), stage_total) };
            engine.gather_packed(
                &req.indices[offset_rows..offset_rows + chunk_rows],
                stage,
                &stage_offs,
            )?;

            if !waited_prev && req.prev_compute_ticket != 0 {
                ring.wait_on_stream(req.copy_stream, req.prev_compute_ticket)?;
                waited_prev = true;
            }
            {
                let _dev = DeviceGuard::enter_optional(runtime.as_ref(), ring.device_id())?;
                if req.single_dma && offset_rows == 0 && chunk_rows == total {
                    // SAFETY: Caller verified `[dst_ptrs[0] .. +stage_total)` is a single packed
                    // GPU allocation matching `stage_offs`; `slot.region` is host-pinned and
                    // protected by `slot.busy_ticket` (or error sync below) until DMA completes.
                    unsafe {
                        runtime.memcpy_h2d_async(
                            req.dst_ptrs[0],
                            slot.region.as_ptr(),
                            stage_total,
                            req.copy_stream,
                        )?;
                    }
                    touched[slot_idx] = true;
                } else {
                    for (f, field) in engine.fields.iter().enumerate() {
                        let dst_off =
                            offset_rows.checked_mul(field.row_bytes).ok_or_else(|| {
                                LoaderError::InvalidArgument(
                                    "GPU destination offset overflowed".into(),
                                )
                            })?;
                        let dst_addr = req.dst_ptrs[f].checked_add(dst_off).ok_or_else(|| {
                            LoaderError::InvalidArgument(
                                "GPU destination pointer overflowed".into(),
                            )
                        })?;
                        let f_bytes = chunk_rows * field.row_bytes;
                        // SAFETY: `stage_offs[f] + f_bytes <= stage_total <= slot.region.len()`,
                        // `dst_addr..dst_addr+f_bytes` lies within caller-owned field GPU buffer,
                        // and `slot.busy_ticket` (or error sync below) protects `slot.region`.
                        unsafe {
                            runtime.memcpy_h2d_async(
                                dst_addr,
                                slot.region.as_ptr().add(stage_offs[f]),
                                f_bytes,
                                req.copy_stream,
                            )?;
                        }
                        touched[slot_idx] = true;
                    }
                }
            }
            let t = ring.stamp(req.copy_stream)?;
            slot.busy_ticket = t;
            last_ticket = t;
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

struct ParsedField {
    dtype: DType,
    row_shape: Vec<usize>,
    row_bytes: usize,
    total_rows: u64,
    shards: Vec<ShardEntry>,
}

#[allow(clippy::too_many_arguments)]
fn push_shard_segment(
    shard_idx: usize,
    fp: &FileFingerprint,
    layout: &SliceLayout,
    rows: u64,
    row_bytes: usize,
    direct_io: bool,
    file_map: &mut HashMap<FileFingerprint, u32>,
    opened_files: &mut Vec<OpenedShardFile>,
    shard_entries: &mut Vec<ShardEntry>,
    total_rows: &mut u64,
) -> Result<()> {
    let (base_offset, row_stride_bytes) = match layout {
        SliceLayout::Contiguous { offset } => (*offset, row_bytes as u64),
        SliceLayout::Strided2D {
            offset,
            chunk_bytes,
            stride_bytes,
            num_chunks,
        } if *chunk_bytes == row_bytes && *num_chunks as u64 == rows => (*offset, *stride_bytes),
        _ => {
            return Err(LoaderError::InvalidArgument(format!(
                "shard {shard_idx} must be row-contiguous (contiguous or dim-1 strided 2-D)"
            )));
        }
    };
    if rows > 0 {
        let last_off = (rows - 1)
            .checked_mul(row_stride_bytes)
            .and_then(|d| base_offset.checked_add(d))
            .and_then(|o| o.checked_add(row_bytes as u64))
            .ok_or_else(|| LoaderError::InvalidArgument("shard offset overflowed".into()))?;
        if last_off > fp.len {
            return Err(LoaderError::Checkpoint(format!(
                "shard {shard_idx} end {last_off} exceeds file length {}",
                fp.len
            )));
        }
    }
    let file_idx = match file_map.get(fp) {
        Some(&idx) => idx,
        None => {
            let idx = u32::try_from(opened_files.len())
                .map_err(|_| LoaderError::InvalidArgument("too many shard files".into()))?;
            opened_files.push(OpenedShardFile::open(fp.clone(), direct_io)?);
            file_map.insert(fp.clone(), idx);
            idx
        }
    };
    if rows > 0 {
        let end_row = (*total_rows)
            .checked_add(rows)
            .filter(|&r| usize::try_from(r).is_ok())
            .ok_or_else(|| LoaderError::InvalidArgument("row count overflowed".into()))?;
        shard_entries.push(ShardEntry {
            start_row: *total_rows,
            end_row,
            file_idx,
            base_offset,
            row_stride_bytes,
        });
        *total_rows = end_row;
    }
    Ok(())
}

fn parse_field_shards(
    shards: &[(FileFingerprint, TensorSlice)],
    direct_io: bool,
    file_map: &mut HashMap<FileFingerprint, u32>,
    opened_files: &mut Vec<OpenedShardFile>,
) -> Result<ParsedField> {
    if shards.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "IndexedFileTensor requires non-empty slices and staging_bytes > 0".into(),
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
        .ok_or_else(|| LoaderError::InvalidArgument("invalid or overflowing row shape".into()))?;

    let mut shard_entries: Vec<ShardEntry> = Vec::new();
    let mut total_rows = 0u64;
    for (i, (fp, slice)) in shards.iter().enumerate() {
        if slice.shape.is_empty() || slice.dtype != dtype || slice.shape[1..] != row_shape[..] {
            return Err(LoaderError::InvalidArgument(format!(
                "shard {i} dtype/trailing shape does not match shard 0"
            )));
        }
        if let Some(segs) = &slice.segments {
            let mut seg_rows_sum = 0u64;
            for seg in segs.iter() {
                if !seg.nbytes.is_multiple_of(row_bytes as u64) {
                    return Err(LoaderError::InvalidArgument(format!(
                        "shard {i} multi-segment FileSlice segments must align to whole dim-0 rows"
                    )));
                }
                let seg_rows = seg.nbytes / (row_bytes as u64);
                seg_rows_sum = seg_rows_sum
                    .checked_add(seg_rows)
                    .ok_or_else(|| LoaderError::InvalidArgument("row count overflowed".into()))?;
                push_shard_segment(
                    i,
                    seg.fp.as_ref(),
                    &seg.layout,
                    seg_rows,
                    row_bytes,
                    direct_io,
                    file_map,
                    opened_files,
                    &mut shard_entries,
                    &mut total_rows,
                )?;
            }
            if seg_rows_sum != slice.shape[0] as u64 {
                return Err(LoaderError::InvalidArgument(format!(
                    "shard {i} segment row sum ({seg_rows_sum}) != slice rows ({})",
                    slice.shape[0]
                )));
            }
        } else {
            push_shard_segment(
                i,
                fp,
                &slice.layout,
                slice.shape[0] as u64,
                row_bytes,
                direct_io,
                file_map,
                opened_files,
                &mut shard_entries,
                &mut total_rows,
            )?;
        }
    }
    Ok(ParsedField {
        dtype,
        row_shape,
        row_bytes,
        total_rows,
        shards: shard_entries,
    })
}

/// Disk-backed `dim=0` `index_select` engine over one or many sharded `FileSlice` fields,
/// with coalesced high-QD async page reads (`io_uring` / Windows IOCP / `IoPool`),
/// optional bounded `O(1)` S3-FIFO row cache, and async `TicketRing` H2D overlap.
pub struct IndexedFileTensor {
    id: u64,
    dtype: DType,
    row_shape: Vec<usize>,
    num_fields: usize,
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
        Self::new_fields(vec![shards], tickets, config)
    }

    pub fn new_fields(
        field_shards: Vec<Vec<(FileFingerprint, TensorSlice)>>,
        tickets: Option<Arc<TicketRing>>,
        config: IndexedFileTensorConfig,
    ) -> Result<Self> {
        if field_shards.is_empty() || config.staging_bytes == 0 {
            return Err(LoaderError::InvalidArgument(
                "IndexedFileTensor requires non-empty slices and staging_bytes > 0".into(),
            ));
        }
        if field_shards.len() > MAX_FIELDS {
            return Err(LoaderError::InvalidArgument(format!(
                "IndexedFileTensor supports at most {MAX_FIELDS} fields; got {}",
                field_shards.len()
            )));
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

        let mut file_map: HashMap<FileFingerprint, u32> = HashMap::new();
        let mut opened_files: Vec<OpenedShardFile> = Vec::new();
        let mut fields: Vec<FieldSpec> = Vec::with_capacity(field_shards.len());
        let mut first_dtype: Option<DType> = None;
        let mut first_row_shape: Option<Vec<usize>> = None;
        let mut expected_total_rows: Option<u64> = None;
        let mut record_bytes = 0usize;

        for (f_idx, shards) in field_shards.iter().enumerate() {
            let parsed =
                parse_field_shards(shards, config.direct_io, &mut file_map, &mut opened_files)?;
            match expected_total_rows {
                None => expected_total_rows = Some(parsed.total_rows),
                Some(exp) if exp != parsed.total_rows => {
                    return Err(LoaderError::InvalidArgument(format!(
                        "field {f_idx} total rows {} != field 0 total rows {exp}",
                        parsed.total_rows
                    )));
                }
                Some(_) => {}
            }
            if first_dtype.is_none() {
                first_dtype = Some(parsed.dtype);
                first_row_shape = Some(parsed.row_shape);
            }
            let cache_offset = record_bytes;
            record_bytes = record_bytes
                .checked_add(parsed.row_bytes)
                .filter(|&b| b <= isize::MAX as usize)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("combined field row bytes overflowed".into())
                })?;
            fields.push(FieldSpec {
                row_bytes: parsed.row_bytes,
                cache_offset,
                shards: parsed.shards,
            });
        }

        let num_fields = fields.len();
        let total_rows = expected_total_rows.unwrap_or(0);
        let page = os_page_size().max(4096);
        let pad_budget = (num_fields - 1) * FIELD_ALIGN;
        let staging_rows = (config.staging_bytes.saturating_sub(pad_budget) / record_bytes).max(1);
        let slot_bytes = staging_rows
            .checked_mul(record_bytes)
            .and_then(|b| b.checked_add(pad_budget))
            .filter(|&b| b <= (isize::MAX as usize) - (page - 1))
            .ok_or_else(|| {
                LoaderError::InvalidArgument("staging slot byte size overflowed".into())
            })?;

        let cache = S3FifoRowCache::try_new(record_bytes, config.cache_bytes)?;
        let cache_enabled = cache.is_enabled();
        let files: Arc<[OpenedShardFile]> = Arc::from(opened_files);
        let async_reader = AsyncPageReader::new(&files);
        let engine = Arc::new(GatherEngine {
            fields,
            total_rows,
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
            dtype: first_dtype.expect("at least one field"),
            row_shape: first_row_shape.expect("at least one field"),
            num_fields,
            row_bytes: record_bytes,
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
    pub const fn num_fields(&self) -> usize {
        self.num_fields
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
        if self.num_fields != 1 {
            return Err(LoaderError::InvalidArgument(
                "index_select_cpu requires a single-field IndexedFileTensor; use index_select_cpu_fields"
                    .into(),
            ));
        }
        self.index_select_cpu_fields(indices, &mut [dst])
    }

    pub fn index_select_cpu_fields(&self, indices: &[i64], dsts: &mut [&mut [u8]]) -> Result<()> {
        let guard = self.engine.read();
        let engine = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("IndexedFileTensor is closed".into()))?;
        if dsts.len() != engine.fields.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "destination field count {} != expected {}",
                dsts.len(),
                engine.fields.len()
            )));
        }
        let validated = engine.validate_indices(indices)?;
        for (f, field) in engine.fields.iter().enumerate() {
            let expected = validated
                .len()
                .checked_mul(field.row_bytes)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("gather output size overflowed".into())
                })?;
            if dsts[f].len() != expected {
                return Err(LoaderError::InvalidArgument(format!(
                    "field {f} destination buffer size {} != expected {expected}",
                    dsts[f].len()
                )));
            }
        }
        if validated.is_empty() {
            return Ok(());
        }
        if engine.fields.len() == 1 {
            return engine.gather_packed(&validated, dsts[0], &[0]);
        }

        let max_chunk = validated.len().min(self.staging_rows);
        let (_, max_buf_bytes) = compute_packed_field_offsets(&engine.fields, max_chunk)?;
        let mut tmp = Vec::new();
        tmp.try_reserve_exact(max_buf_bytes).map_err(|_| {
            LoaderError::InvalidArgument("cpu gather scratch allocation failed".into())
        })?;
        tmp.resize(max_buf_bytes, 0);

        let mut offset_rows = 0usize;
        while offset_rows < validated.len() {
            let chunk_rows = (validated.len() - offset_rows).min(max_chunk);
            let (chunk_offs, chunk_total) =
                compute_packed_field_offsets(&engine.fields, chunk_rows)?;
            engine.gather_packed(
                &validated[offset_rows..offset_rows + chunk_rows],
                &mut tmp[..chunk_total],
                &chunk_offs,
            )?;
            for (f, field) in engine.fields.iter().enumerate() {
                let rb = field.row_bytes;
                let src = &tmp[chunk_offs[f]..chunk_offs[f] + chunk_rows * rb];
                dsts[f][offset_rows * rb..(offset_rows + chunk_rows) * rb].copy_from_slice(src);
            }
            offset_rows += chunk_rows;
        }
        Ok(())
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
        if self.num_fields != 1 {
            return Err(LoaderError::InvalidArgument(
                "index_select_async requires a single-field IndexedFileTensor; use index_select_async_fields"
                    .into(),
            ));
        }
        // SAFETY: Same precondition as `index_select_async_fields` for 1 field.
        unsafe {
            self.index_select_async_fields(
                indices,
                &[(dst_ptr, dst_nbytes)],
                None,
                copy_stream,
                compute_stream,
            )
        }
    }

    /// # Safety
    /// Each `(ptr, nbytes)` in `dsts` must point to a valid, disjoint, writable GPU (or
    /// fake-runtime) buffer of `indices.len() * field_row_bytes[f]` bytes that stays alive
    /// until `wait`/`abandon`/`close`. If `single_dma_nbytes` is `Some(backing_nbytes)`,
    /// `[dsts[0].0 .. dsts[0].0 + backing_nbytes)` must be a single valid writable allocation
    /// containing all fields at their 64B-aligned packed offsets.
    pub unsafe fn index_select_async_fields(
        &self,
        indices: &[i64],
        dsts: &[(usize, usize)],
        single_dma_nbytes: Option<usize>,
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
        if dsts.len() != engine.fields.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "destination field count {} != expected {}",
                dsts.len(),
                engine.fields.len()
            )));
        }
        let validated = engine.validate_indices(indices)?;
        for (f, field) in engine.fields.iter().enumerate() {
            let expected = validated
                .len()
                .checked_mul(field.row_bytes)
                .filter(|&b| b <= isize::MAX as usize)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("gather byte size overflowed".into())
                })?;
            if dsts[f].1 != expected {
                return Err(LoaderError::InvalidArgument(format!(
                    "destination buffer size {} != expected {expected}",
                    dsts[f].1
                )));
            }
        }
        if validated.is_empty() {
            return Ok(None);
        }
        for &(ptr, nbytes) in dsts {
            validate_gpu_range(ptr, nbytes)?;
        }
        validate_disjoint_ranges(dsts)?;

        let mut single_dma = false;
        if let Some(backing_nbytes) = single_dma_nbytes {
            let (packed_offs, packed_total) =
                compute_packed_field_offsets(&engine.fields, validated.len())?;
            if packed_total > backing_nbytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "single_dma backing size {backing_nbytes} < required {packed_total}"
                )));
            }
            for (f, &off) in packed_offs.iter().enumerate() {
                if dsts[0].0.checked_add(off) != Some(dsts[f].0) {
                    return Err(LoaderError::InvalidArgument(format!(
                        "field {f} pointer does not match packed offset {off}"
                    )));
                }
            }
            validate_gpu_range(dsts[0].0, packed_total)?;
            single_dma = validated.len() <= self.staging_rows;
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
            dst_ptrs: dsts.iter().map(|&(p, _)| p).collect(),
            single_dma,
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

    fn write_multi_field_st(path: &std::path::Path, entries: &[(&str, &[usize], &[u8])]) {
        let mut hdr = serde_json::Map::new();
        let mut off = 0usize;
        for &(name, shape, bytes) in entries {
            hdr.insert(
                name.into(),
                serde_json::json!({
                    "dtype": "U8",
                    "shape": shape,
                    "data_offsets": [off, off + bytes.len()],
                }),
            );
            off += bytes.len();
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        for &(_, _, bytes) in entries {
            f.write_all(bytes).unwrap();
        }
    }

    #[cfg_attr(
        miri,
        ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
    )]
    #[test]
    fn multi_field_sharded_gather_single_dma_and_partial_field_failure() {
        let dir = tempfile::tempdir().unwrap();
        // 3 fields mirroring uniform Trellis: bitstreams (80B), block_scales (16B), scale (4B)
        // across 2 shard files (rows 0..6 in shard 0, rows 6..14 in shard 1).
        let f_bytes = [80usize, 16usize, 4usize];
        let shard_rows = [6usize, 8usize];
        let total_rows: usize = shard_rows.iter().sum();

        let make_field = |seed: usize, rows: usize, rb: usize| -> Vec<u8> {
            (0..(rows * rb))
                .map(|i| ((i.wrapping_mul(17 + seed * 13) + seed * 31) & 0xFF) as u8)
                .collect()
        };
        let mut ref_fields = [Vec::new(), Vec::new(), Vec::new()];
        let mut field_shards: [Vec<(FileFingerprint, TensorSlice)>; 3] =
            [Vec::new(), Vec::new(), Vec::new()];

        for (s_idx, &nrows) in shard_rows.iter().enumerate() {
            let p = dir.path().join(format!("shard_{s_idx}.safetensors"));
            let b0 = make_field(s_idx * 3, nrows, f_bytes[0]);
            let b1 = make_field(s_idx * 3 + 1, nrows, f_bytes[1]);
            let b2 = make_field(s_idx * 3 + 2, nrows, f_bytes[2]);
            write_multi_field_st(
                &p,
                &[
                    ("f0", &[nrows, f_bytes[0]], &b0),
                    ("f1", &[nrows, f_bytes[1]], &b1),
                    ("f2", &[nrows, f_bytes[2]], &b2),
                ],
            );
            let idx = SafetensorsIndex::open(&p, false).unwrap();
            for (fi, (name, bytes)) in [("f0", b0), ("f1", b1), ("f2", b2)].into_iter().enumerate()
            {
                let sl = idx.get(name).unwrap().clone();
                let fp = idx.file(sl.file_id).unwrap().clone();
                field_shards[fi].push((fp, sl));
                ref_fields[fi].extend_from_slice(&bytes);
            }
        }

        // Mismatched row counts across fields must fail cleanly.
        assert!(
            IndexedFileTensor::new_fields(
                vec![field_shards[0].clone(), vec![field_shards[1][0].clone()]],
                None,
                IndexedFileTensorConfig::default(),
            )
            .is_err()
        );

        let fake = Arc::new(FakeGpuRuntime::new());
        let rt: Arc<dyn GpuRuntime> = fake.clone();
        let ring = Arc::new(TicketRing::new(rt, 64).unwrap());
        let record_bytes: usize = f_bytes.iter().sum();
        // staging_rows = 4 (4 * 100 + 2 * 64 = 528 bytes)
        let t = IndexedFileTensor::new_fields(
            field_shards.to_vec(),
            Some(ring),
            IndexedFileTensorConfig {
                direct_io: true,
                cache_bytes: 8192,
                staging_bytes: 4 * record_bytes + 2 * FIELD_ALIGN,
            },
        )
        .unwrap();
        assert_eq!(t.num_fields(), 3);
        assert_eq!(t.row_bytes(), record_bytes);
        assert_eq!(t.total_rows(), total_rows as u64);
        assert_eq!(t.staging_rows(), 4);
        // All 3 fields share the same 2 shard files -> only 2 FDs opened.
        assert_eq!(t.stats().open_files, 2);

        let check_rows = |q: &[i64], got: [&[u8]; 3]| {
            for (f, rb) in f_bytes.iter().enumerate() {
                for (pos, &r) in q.iter().enumerate() {
                    let ru = r as usize;
                    assert_eq!(
                        &got[f][pos * rb..(pos + 1) * rb],
                        &ref_fields[f][ru * rb..(ru + 1) * rb]
                    );
                }
            }
        };

        // 1. CPU separate-buffer gather (multi-chunk > staging_rows) + cache warm.
        let q = [13i64, 0, 6, 0, 5, 13, 9];
        let mut c0 = vec![0u8; q.len() * f_bytes[0]];
        let mut c1 = vec![0u8; q.len() * f_bytes[1]];
        let mut c2 = vec![0u8; q.len() * f_bytes[2]];
        t.index_select_cpu_fields(&q, &mut [&mut c0, &mut c1, &mut c2])
            .unwrap();
        // Chunk 1 [13, 0, 6, 0] dedups `0` (1 dedup, 3 disk reads); Chunk 2 [5, 13, 9]
        // hits cached `13` and reads `5` & `9` (2 disk reads -> 5 total).
        assert_eq!(t.stats().disk_reads, 5);
        assert_eq!(t.stats().deduped_rows, 1);
        check_rows(&q, [&c0, &c1, &c2]);

        // 2. Single-chunk packed GPU gather -> 1 SINGLE H2D DMA for all 3 fields!
        let q_dec = [13i64, 6, 0];
        let o0 = 0usize;
        let o1 = align_up_64(q_dec.len() * f_bytes[0]).unwrap();
        let o2 = align_up_64(o1 + q_dec.len() * f_bytes[1]).unwrap();
        let packed_total = o2 + q_dec.len() * f_bytes[2];
        let mut packed = vec![0u8; packed_total];
        let base = packed.as_mut_ptr() as usize;
        let h2d_before = fake.stats().h2d_calls;
        let reads_before = t.stats().disk_reads;
        // SAFETY: `packed` stays live until after `wait()` completes below.
        let job_single = unsafe {
            t.index_select_async_fields(
                &q_dec,
                &[
                    (base + o0, q_dec.len() * f_bytes[0]),
                    (base + o1, q_dec.len() * f_bytes[1]),
                    (base + o2, q_dec.len() * f_bytes[2]),
                ],
                Some(packed_total),
                StreamHandle(2),
                StreamHandle(1),
            )
        }
        .unwrap()
        .unwrap();
        t.wait(&job_single, StreamHandle(1)).unwrap();
        assert_eq!(fake.stats().h2d_calls - h2d_before, 1);
        assert_eq!(t.stats().disk_reads, reads_before); // 100% cache hit!
        check_rows(
            &q_dec,
            [
                &packed[o0..o0 + q_dec.len() * f_bytes[0]],
                &packed[o1..o1 + q_dec.len() * f_bytes[1]],
                &packed[o2..o2 + q_dec.len() * f_bytes[2]],
            ],
        );

        // 3. Multi-chunk separate GPU buffers + overlapping/mismatched validation.
        let mut g0 = vec![0u8; q.len() * f_bytes[0]];
        let mut g1 = vec![0u8; q.len() * f_bytes[1]];
        let mut g2 = vec![0u8; q.len() * f_bytes[2]];
        // Overlapping field pointers must be rejected.
        assert!(
            // SAFETY: Rejected before DMA due to overlapping ranges.
            unsafe {
                t.index_select_async_fields(
                    &[0, 1],
                    &[
                        (g0.as_mut_ptr() as usize, 2 * f_bytes[0]),
                        (g0.as_mut_ptr() as usize + 16, 2 * f_bytes[1]),
                        (g2.as_mut_ptr() as usize, 2 * f_bytes[2]),
                    ],
                    None,
                    StreamHandle(2),
                    StreamHandle(1),
                )
            }
            .is_err()
        );
        // SAFETY: `g0`, `g1`, `g2` stay live until after `wait()` completes below.
        let job_multi = unsafe {
            t.index_select_async_fields(
                &q,
                &[
                    (g0.as_mut_ptr() as usize, g0.len()),
                    (g1.as_mut_ptr() as usize, g1.len()),
                    (g2.as_mut_ptr() as usize, g2.len()),
                ],
                None,
                StreamHandle(2),
                StreamHandle(1),
            )
        }
        .unwrap()
        .unwrap();
        t.wait(&job_multi, StreamHandle(1)).unwrap();
        assert_eq!(g0, c0);
        assert_eq!(g1, c1);
        assert_eq!(g2, c2);

        // 4. Partial H2D failure on field 1 (after field 0 submitted) quiesces copy_stream!
        fake.set_fail_h2d_on_call(2);
        let syncs_before = fake.stats().stream_syncs;
        // SAFETY: `g0`, `g1`, `g2` stay live until after `wait()` completes below.
        let fail_job = unsafe {
            t.index_select_async_fields(
                &[0, 1],
                &[
                    (g0.as_mut_ptr() as usize, 2 * f_bytes[0]),
                    (g1.as_mut_ptr() as usize, 2 * f_bytes[1]),
                    (g2.as_mut_ptr() as usize, 2 * f_bytes[2]),
                ],
                None,
                StreamHandle(2),
                StreamHandle(1),
            )
        }
        .unwrap()
        .unwrap();
        assert!(t.wait(&fail_job, StreamHandle(1)).is_err());
        assert_eq!(fake.stats().stream_syncs, syncs_before + 1);

        t.close().unwrap();
        assert_eq!(fake.stats().registered_regions, 0);
    }

    #[test]
    fn core_indexed_file_tensor_expands_multi_segment_cat_slices() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("s1.safetensors");
        let p2 = dir.path().join("s2.safetensors");
        let a_bytes: Vec<u8> = (0..6 * 8).map(|x| x as u8).collect();
        let b_bytes: Vec<u8> = (100..100 + 4 * 8).map(|x| x as u8).collect();
        write_st(&p1, "U8", &[6, 8], &a_bytes);
        write_st(&p2, "U8", &[4, 8], &b_bytes);
        let idx1 = SafetensorsIndex::open(&p1, false).unwrap();
        let idx2 = SafetensorsIndex::open(&p2, false).unwrap();
        let fp1 = idx1.file(0).unwrap().clone();
        let cat = TensorSlice::cat(
            &[
                (&idx1, idx1.get("w").unwrap()),
                (&idx2, idx2.get("w").unwrap()),
            ],
            0,
        )
        .unwrap();

        let table = IndexedFileTensor::new(
            vec![(fp1.clone(), cat.clone())],
            None,
            IndexedFileTensorConfig::default(),
        )
        .unwrap();
        let mut out = vec![0u8; 3 * 8];
        table.index_select_cpu(&[0, 5, 9], &mut out).unwrap();
        assert_eq!(&out[0..8], &a_bytes[0..8]);
        assert_eq!(&out[8..16], &a_bytes[5 * 8..6 * 8]);
        assert_eq!(&out[16..24], &b_bytes[3 * 8..4 * 8]);

        // Also narrowed exclusively into the second file while carrying fp1 as outer fp.
        let only_b = cat.narrow(0, 6, 4).unwrap();
        let table_b = IndexedFileTensor::new(
            vec![(fp1, only_b)],
            None,
            IndexedFileTensorConfig::default(),
        )
        .unwrap();
        let mut out_b = vec![0u8; 2 * 8];
        table_b.index_select_cpu(&[0, 3], &mut out_b).unwrap();
        assert_eq!(&out_b[0..8], &b_bytes[0..8]);
        assert_eq!(&out_b[8..16], &b_bytes[3 * 8..4 * 8]);
    }
}
