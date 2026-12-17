//! Unified CUDA/HIP Graph Host-Node staging engine over [`HostStore`].
//!
//! One [`GraphStager`] owns reusable non-timing stream events, a panic-safe/drain-safe
//! lifecycle barrier, and `Arc`-pinned task descriptors for both staging workloads:
//!
//! - **Dynamic GPU-indexed tables** ([`GraphStager::register_indexed`] +
//!   [`GraphStager::stage_indexed_chunk`]): reads GPU-written `(miss_items, num_misses)` from
//!   pinned host control memory and stages chunks through a 2-slot ping-pong bounce buffer
//!   overlapped with GPU scatter kernels.
//! - **Static weight batches** ([`GraphStager::stage_batch`]): chunks whole-module `WeightId`s
//!   through a 2-slot ping-pong bounce buffer with overlapped `HostNode -> memcpy_h2d_async`
//!   so offloaded dense/DiT blocks capture cleanly and survive cross-model `HostStore` eviction.
//!
//! Safety invariants:
//! - Callbacks invoke ONLY [`HostStore::read_cpu_ranges`] (compile-time guaranteed never to
//!   call [`GpuRuntime`]) and catch all panics without unwinding across FFI.
//! - [`GraphStager::close`] serializes under `op_lock`, disarms future callbacks, synchronizes
//!   the bound GPU device (retrying if a prior sync failed), and drains `in_flight == 0`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use parking_lot::{Condvar, Mutex};

use super::{CpuReadRange, HostStore, WeightId};
use crate::direct_io::check_disjoint_ranges;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, EventHandle, GpuRuntime, StreamHandle, validate_gpu_range};
use crate::table_pool::{TablePool, compute_packed_field_offsets};

/// Number of ping-pong bounce slots used to overlap host staging with GPU consumption.
pub const PING_PONG_SLOTS: usize = 2;

/// Contiguous writable initialized host memory span passed to [`GraphStager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostBufferSpan {
    pub ptr: *mut u8,
    pub nbytes: usize,
}

impl HostBufferSpan {
    /// Validate non-null (when `nbytes > 0`), non-wrapping, and `nbytes <= isize::MAX`.
    pub fn validate(self, label: &str) -> Result<()> {
        if self.nbytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "{label} length {} exceeds isize::MAX",
                self.nbytes
            )));
        }
        if self.nbytes > 0 {
            let addr = self.ptr as usize;
            if addr == 0 || addr.checked_add(self.nbytes).is_none() {
                return Err(LoaderError::InvalidArgument(format!(
                    "{label} pointer must be non-null and non-wrapping"
                )));
            }
        }
        Ok(())
    }
}

/// One table (fixed record or variable-length payload) registered via
/// [`GraphStager::register_indexed`].
#[derive(Debug, Clone)]
pub struct IndexedTableSpec {
    pub wids: Vec<WeightId>,
    pub bounce_stride: usize,
    pub bounce_slots: [HostBufferSpan; PING_PONG_SLOTS],
}

// --- Shared lifecycle, error latch, and ping-pong events ---------------------

const CLOSED_BIT: usize = 1usize << (usize::BITS - 1);
const MAX_IN_FLIGHT: usize = CLOSED_BIT - 1;

struct StageLifecycle {
    op_lock: Mutex<()>,
    state: AtomicUsize,
    device_synced: AtomicBool,
    drain_mtx: Mutex<()>,
    drain_cvar: Condvar,
    has_error: AtomicBool,
    first_error: Mutex<Option<String>>,
}

impl StageLifecycle {
    fn new() -> Self {
        Self {
            op_lock: Mutex::new(()),
            state: AtomicUsize::new(0),
            device_synced: AtomicBool::new(false),
            drain_mtx: Mutex::new(()),
            drain_cvar: Condvar::new(),
            has_error: AtomicBool::new(false),
            first_error: Mutex::new(None),
        }
    }

    fn is_closed(&self) -> bool {
        (self.state.load(Ordering::Acquire) & CLOSED_BIT) != 0
    }

    fn is_synced(&self) -> bool {
        self.device_synced.load(Ordering::Acquire)
    }

    fn try_enter(&self) -> Option<InFlightGuard<'_>> {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & CLOSED_BIT) != 0 || cur >= MAX_IN_FLIGHT {
                return None;
            }
            match self.state.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(InFlightGuard { lifecycle: self }),
                Err(actual) => cur = actual,
            }
        }
    }

    fn record_error(&self, msg: String) {
        let mut guard = self.first_error.lock();
        if guard.is_none() {
            *guard = Some(msg);
        }
        self.has_error.store(true, Ordering::Release);
    }

    fn check_error(&self) -> Result<()> {
        if !self.has_error.load(Ordering::Acquire) {
            return Ok(());
        }
        match self.first_error.lock().clone() {
            Some(msg) => Err(LoaderError::State(msg)),
            None => Ok(()),
        }
    }

    fn take_error(&self) -> Option<String> {
        let mut guard = self.first_error.lock();
        let err = guard.take();
        self.has_error.store(false, Ordering::Release);
        err
    }

    fn drain(&self) {
        if (self.state.load(Ordering::Acquire) & !CLOSED_BIT) > 0 {
            let mut guard = self.drain_mtx.lock();
            while (self.state.load(Ordering::Acquire) & !CLOSED_BIT) > 0 {
                self.drain_cvar.wait(&mut guard);
            }
        }
    }

    /// Caller MUST hold `self.op_lock`.
    fn close_locked(&self, runtime: &dyn GpuRuntime, device_id: i32) -> Result<()> {
        self.state.fetch_or(CLOSED_BIT, Ordering::AcqRel);
        self.drain();
        if !self.device_synced.load(Ordering::Acquire) {
            runtime.device_synchronize(device_id)?;
            self.device_synced.store(true, Ordering::Release);
        }
        self.drain();
        Ok(())
    }
}

struct InFlightGuard<'a> {
    lifecycle: &'a StageLifecycle,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let prev = self.lifecycle.state.fetch_sub(1, Ordering::AcqRel);
        if (prev & CLOSED_BIT) != 0 && (prev & !CLOSED_BIT) == 1 {
            let _guard = self.lifecycle.drain_mtx.lock();
            self.lifecycle.drain_cvar.notify_all();
        }
    }
}

struct StageEvents {
    runtime: Arc<dyn GpuRuntime>,
    device_id: i32,
    start: EventHandle,
    chunk_ready: [EventHandle; PING_PONG_SLOTS],
    bounce_free: [EventHandle; PING_PONG_SLOTS],
}

impl StageEvents {
    fn new(runtime: Arc<dyn GpuRuntime>, device_id: i32) -> Result<Self> {
        let res = {
            let _dev = DeviceGuard::enter(runtime.as_ref(), device_id)?;
            let mut created = Vec::with_capacity(5);
            let inner = (|| -> Result<[EventHandle; 5]> {
                let mut out = [EventHandle(0); 5];
                for ev_slot in &mut out {
                    let ev = runtime.event_create_disable_timing()?;
                    created.push(ev);
                    *ev_slot = ev;
                }
                Ok(out)
            })();
            if inner.is_err() {
                for ev in created {
                    let _ = runtime.event_destroy(ev);
                }
            }
            inner
        };
        let [start, r0, r1, f0, f1] = res?;
        Ok(Self {
            runtime,
            device_id,
            start,
            chunk_ready: [r0, r1],
            bounce_free: [f0, f1],
        })
    }

    /// Order `host_stream` before launching chunk `chunk_idx`:
    /// - `chunk_idx == 0`: forks `host_stream` from `stream` via `start`.
    /// - `chunk_idx >= 1`: records `bounce_free[(chunk_idx - 1) & 1]` on `stream`
    ///   (immediately after the previous chunk's GPU scatter/DMA consumed that slot), and
    ///   for `chunk_idx >= 2` waits `bounce_free[chunk_idx & 1]` on `host_stream`.
    fn emit_chunk_before(
        &self,
        stream: StreamHandle,
        host_stream: StreamHandle,
        chunk_idx: usize,
    ) -> Result<()> {
        if stream == host_stream {
            return Ok(());
        }
        if chunk_idx == 0 {
            self.runtime.event_record(self.start, stream)?;
            self.runtime.stream_wait_event(host_stream, self.start)?;
        } else {
            let prev_slot = (chunk_idx - 1) % PING_PONG_SLOTS;
            self.runtime
                .event_record(self.bounce_free[prev_slot], stream)?;
            if chunk_idx >= PING_PONG_SLOTS {
                let slot = chunk_idx % PING_PONG_SLOTS;
                self.runtime
                    .stream_wait_event(host_stream, self.bounce_free[slot])?;
            }
        }
        Ok(())
    }

    /// Join `host_stream`'s completed chunk `slot` back onto `stream`.
    fn emit_chunk_after(
        &self,
        stream: StreamHandle,
        host_stream: StreamHandle,
        slot: usize,
    ) -> Result<()> {
        if stream == host_stream {
            return Ok(());
        }
        self.runtime
            .event_record(self.chunk_ready[slot], host_stream)?;
        self.runtime
            .stream_wait_event(stream, self.chunk_ready[slot])
    }
}

impl Drop for StageEvents {
    fn drop(&mut self) {
        let _dev = DeviceGuard::enter(self.runtime.as_ref(), self.device_id).ok();
        let _ = self.runtime.event_destroy(self.start);
        for ev in self.chunk_ready.into_iter().chain(self.bounce_free) {
            let _ = self.runtime.event_destroy(ev);
        }
    }
}

fn validate_typed_ptr<T>(ptr: *const T, len: usize, label: &str) -> Result<(usize, usize)> {
    let elem_size = std::mem::size_of::<T>();
    let elem_align = std::mem::align_of::<T>();
    let byte_len = len
        .checked_mul(elem_size)
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| LoaderError::InvalidArgument(format!("{label} byte length overflowed")))?;
    let addr = ptr as usize;
    if len > 0
        && (addr == 0 || !addr.is_multiple_of(elem_align) || addr.checked_add(byte_len).is_none())
    {
        return Err(LoaderError::InvalidArgument(format!(
            "{label} pointer must be non-null, {elem_align}-byte aligned, and non-wrapping"
        )));
    }
    Ok((addr, addr + byte_len))
}

// --- Unified GraphStager -----------------------------------------------------

struct IndexedTable {
    wids: Vec<WeightId>,
    item_nbytes: Vec<usize>,
    bounce_stride: usize,
    bounce_slots: [HostBufferSpan; PING_PONG_SLOTS],
}

struct IndexedGroup {
    num_items: usize,
    miss_items_ptr: *const i32,
    miss_items_len: usize,
    num_misses_ptr: *const i32,
    tables: Vec<IndexedTable>,
}

// SAFETY: `IndexedGroup` is immutable after construction and all raw pointers refer to
// caller-owned initialized host buffers kept live until `GraphStager::close()` drains callbacks.
unsafe impl Send for IndexedGroup {}
// SAFETY: Same immutability and lifetime invariant as `Send`.
unsafe impl Sync for IndexedGroup {}

struct BatchH2dCopy {
    bounce_offset: usize,
    dst_gpu: usize,
    nbytes: usize,
}

struct ValidatedTableRanges {
    field_total_bytes: Vec<usize>,
    single_dma: Option<(Vec<usize>, usize)>,
}

/// Source of row indices for [`GraphStager::stage_table`].
#[derive(Clone)]
pub enum TableIdsSource {
    /// Live host pointer read via `read_volatile` inside the Host Node callback (pinned D2H
    /// buffer updated by GPU kernels; supported in both captured graphs and eager GPU-ids calls).
    HostPtr { ptr: *const u8, is_i32: bool },
    /// Pre-validated owned `u64` row indices (eager one-shot CPU-ids path; rejected during capture).
    Owned(Arc<[u64]>),
}

// SAFETY: `HostPtr` points to pinned host memory retained until `GraphStager::close()` drains
// callbacks; `Owned` is an immutable `Arc<[u64]>`.
unsafe impl Send for TableIdsSource {}
// SAFETY: `TableIdsSource` is immutable after construction.
unsafe impl Sync for TableIdsSource {}

enum StageTaskKind {
    Indexed {
        group: Arc<IndexedGroup>,
        miss_start: usize,
        miss_len: usize,
        bounce_slot: usize,
    },
    Batch {
        bounce: HostBufferSpan,
        targets: Vec<CpuReadRange>,
        h2d_copies: Vec<BatchH2dCopy>,
    },
    TableGather {
        pool: Arc<TablePool>,
        table_id: usize,
        ids: TableIdsSource,
        row_start: usize,
        chunk_rows: usize,
        bounce: HostBufferSpan,
        field_offs: Vec<usize>,
        h2d_copies: Vec<BatchH2dCopy>,
    },
}

impl StageTaskKind {
    fn h2d_transfer(&self) -> Option<(HostBufferSpan, &[BatchH2dCopy])> {
        match self {
            Self::Batch {
                bounce, h2d_copies, ..
            }
            | Self::TableGather {
                bounce, h2d_copies, ..
            } => Some((*bounce, h2d_copies)),
            Self::Indexed { .. } => None,
        }
    }
}

struct StageTask {
    stager: *const GraphStagerInner,
    kind: StageTaskKind,
}

// SAFETY: `stager` points to the owning `Arc<GraphStagerInner>`, which strictly outlives all
// `StageTask`s retained in `GraphStagerInner.state`; all host buffer pointers remain valid
// until `GraphStager::close()` synchronizes the GPU and drains `in_flight == 0`.
unsafe impl Send for StageTask {}
// SAFETY: `StageTask` fields are immutable after construction; `GraphStagerInner` is `Sync`.
unsafe impl Sync for StageTask {}

type IndexedTaskKey = (usize, usize, usize, usize);
type BatchCacheKey = (Vec<WeightId>, Vec<usize>, [(usize, usize); PING_PONG_SLOTS]);
type TableTaskKey = (
    u64,
    usize,
    usize,
    bool,
    usize,
    Vec<usize>,
    Option<usize>,
    [(usize, usize); PING_PONG_SLOTS],
);

#[derive(Default)]
struct StagerState {
    indexed_groups: Vec<Arc<IndexedGroup>>,
    indexed_tasks: HashMap<IndexedTaskKey, Arc<StageTask>>,
    batch_tasks: HashMap<BatchCacheKey, Vec<Arc<StageTask>>>,
    table_tasks: HashMap<TableTaskKey, Vec<Arc<StageTask>>>,
}

struct GraphStagerInner {
    host: Arc<HostStore>,
    device_id: i32,
    events: StageEvents,
    lifecycle: StageLifecycle,
    state: Mutex<StagerState>,
}

// SAFETY: Mutable state is synchronized via `lifecycle.op_lock`, atomics, and mutexes; all
// caller-supplied host buffer pointers remain live until `GraphStager::close()` drains GPU work.
unsafe impl Send for GraphStagerInner {}
// SAFETY: Same synchronization and lifetime invariants as `Send`.
unsafe impl Sync for GraphStagerInner {}

/// Unified Host-Node staging engine shared by indexed-table and static-batch offloads.
pub struct GraphStager {
    inner: Arc<GraphStagerInner>,
}

impl GraphStager {
    /// Construct a `GraphStager` bound to `device_id` (or the active GPU device when `None`).
    pub fn new(host: Arc<HostStore>, device_id: Option<i32>) -> Result<Self> {
        if !host.runtime().supports_host_func() {
            return Err(LoaderError::Gpu(
                "GpuRuntime does not support LaunchHostFunc".into(),
            ));
        }
        let resolved_dev = match device_id {
            Some(d) if d < 0 => {
                return Err(LoaderError::InvalidArgument(format!(
                    "device_id must be >= 0; got {d}"
                )));
            }
            Some(d) => d,
            None => host.runtime().get_device()?,
        };
        let events = StageEvents::new(Arc::clone(host.runtime()), resolved_dev)?;
        Ok(Self {
            inner: Arc::new(GraphStagerInner {
                host,
                device_id: resolved_dev,
                events,
                lifecycle: StageLifecycle::new(),
                state: Mutex::new(StagerState::default()),
            }),
        })
    }

    #[must_use]
    pub fn device_id(&self) -> i32 {
        self.inner.device_id
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.inner.lifecycle.is_closed()
    }

    #[must_use]
    pub fn is_synced(&self) -> bool {
        self.inner.lifecycle.is_synced()
    }

    pub fn check_error(&self) -> Result<()> {
        self.inner.lifecycle.check_error()
    }

    pub fn take_error(&self) -> Option<String> {
        self.inner.lifecycle.take_error()
    }

    /// Register a dynamic GPU-indexed table group and return its `group_id`.
    ///
    /// # Safety
    /// - `miss_items_ptr` (`miss_items_len` `i32`s), `num_misses_ptr` (1 `i32`), and every
    ///   [`HostBufferSpan`] in `tables` must point to live, initialized, mutually disjoint host
    ///   buffers (pinned host memory on CUDA/ROCm) that remain valid until [`GraphStager::close`]
    ///   completes (or until this stager is dropped).
    pub unsafe fn register_indexed(
        &self,
        num_items: usize,
        miss_items_ptr: *const i32,
        miss_items_len: usize,
        num_misses_ptr: *const i32,
        tables: Vec<IndexedTableSpec>,
    ) -> Result<usize> {
        let _op = self.inner.lifecycle.op_lock.lock();
        if self.is_closed() {
            return Err(LoaderError::State("GraphStager is closed".into()));
        }
        if num_items == 0 || miss_items_len == 0 || tables.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "register_indexed requires non-empty items, miss_items, and tables".into(),
            ));
        }

        let mut all_ranges = Vec::with_capacity(2 + tables.len() * PING_PONG_SLOTS);
        all_ranges.push(validate_typed_ptr(
            miss_items_ptr,
            miss_items_len,
            "miss_items",
        )?);
        all_ranges.push(validate_typed_ptr(num_misses_ptr, 1, "num_misses")?);

        let mut validated_tables = Vec::with_capacity(tables.len());
        for (t_idx, spec) in tables.into_iter().enumerate() {
            if spec.wids.len() != num_items {
                return Err(LoaderError::InvalidArgument(format!(
                    "table {t_idx} weight_ids length ({}) != num_items ({num_items})",
                    spec.wids.len()
                )));
            }
            let mut item_nbytes = Vec::with_capacity(num_items);
            for &wid in &spec.wids {
                let n = self.inner.host.weight_nbytes(wid)?;
                if n > spec.bounce_stride {
                    return Err(LoaderError::InvalidArgument(format!(
                        "table {t_idx} weight ({n}B) exceeds bounce_stride ({}B)",
                        spec.bounce_stride
                    )));
                }
                item_nbytes.push(n);
            }
            for (s_idx, span) in spec.bounce_slots.iter().enumerate() {
                span.validate(&format!("table {t_idx} bounce slot {s_idx}"))?;
                if span.nbytes > 0 {
                    let addr = span.ptr as usize;
                    all_ranges.push((addr, addr + span.nbytes));
                }
            }
            validated_tables.push(IndexedTable {
                wids: spec.wids,
                item_nbytes,
                bounce_stride: spec.bounce_stride,
                bounce_slots: spec.bounce_slots,
            });
        }
        check_disjoint_ranges(&mut all_ranges, "GraphStager indexed host buffers")?;

        let mut st = self.inner.state.lock();
        let group_id = st.indexed_groups.len();
        st.indexed_groups.push(Arc::new(IndexedGroup {
            num_items,
            miss_items_ptr,
            miss_items_len,
            num_misses_ptr,
            tables: validated_tables,
        }));
        Ok(group_id)
    }

    /// Enqueue chunk `chunk_idx` (`[miss_start .. miss_start + miss_len)`) of indexed group
    /// `group_id` into ping-pong bounce slot `chunk_idx & 1`.
    ///
    /// Automatically forks `host_stream` on `chunk_idx == 0`, records `bounce_free` on `stream`
    /// for the prior slot on `chunk_idx >= 1`, waits `bounce_free` on `chunk_idx >= 2`, and joins
    /// `host_stream` back onto `stream`.
    ///
    /// # Safety
    /// - `stream` and `host_stream` must be valid stream handles on `self.device_id()`.
    /// - Callers must pass consecutive `chunk_idx = 0, 1, 2, ...` on a consistent stream pair
    ///   (with GPU consumption of slot `chunk_idx & 1` enqueued on `stream` right after each
    ///   call), and destroy/stop replaying captured graphs before [`GraphStager::close`].
    pub unsafe fn stage_indexed_chunk(
        &self,
        stream: StreamHandle,
        host_stream: StreamHandle,
        group_id: usize,
        chunk_idx: usize,
        miss_start: usize,
        miss_len: usize,
    ) -> Result<()> {
        let _op = self.inner.lifecycle.op_lock.lock();
        if self.is_closed() {
            return Err(LoaderError::State("GraphStager is closed".into()));
        }
        self.check_error()?;
        if miss_start.checked_add(miss_len).is_none() {
            return Err(LoaderError::InvalidArgument(
                "miss_start + miss_len overflowed".into(),
            ));
        }
        if miss_len == 0 {
            return Ok(());
        }

        let slot = chunk_idx % PING_PONG_SLOTS;
        let task = {
            let mut st = self.inner.state.lock();
            let group = st.indexed_groups.get(group_id).cloned().ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown group_id {group_id}"))
            })?;
            for (t_idx, t) in group.tables.iter().enumerate() {
                let needed = miss_len.checked_mul(t.bounce_stride).ok_or_else(|| {
                    LoaderError::InvalidArgument("miss_len * bounce_stride overflowed".into())
                })?;
                if needed > t.bounce_slots[slot].nbytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "table {t_idx} bounce slot {slot} ({}B) < required {needed}B",
                        t.bounce_slots[slot].nbytes
                    )));
                }
            }
            let key = (group_id, miss_start, miss_len, slot);
            Arc::clone(st.indexed_tasks.entry(key).or_insert_with(|| {
                Arc::new(StageTask {
                    stager: Arc::as_ptr(&self.inner),
                    kind: StageTaskKind::Indexed {
                        group,
                        miss_start,
                        miss_len,
                        bounce_slot: slot,
                    },
                })
            }))
        };

        let rt = self.inner.host.runtime();
        let _dev = DeviceGuard::enter(rt.as_ref(), self.inner.device_id)?;
        self.inner
            .events
            .emit_chunk_before(stream, host_stream, chunk_idx)?;
        let task_ptr = Arc::as_ptr(&task).cast::<c_void>().cast_mut();
        // SAFETY: `task` is retained in `self.inner.state.indexed_tasks` until `close()` drains
        // GPU work and callbacks; `graph_stage_callback` never calls GPU APIs or unwinds.
        unsafe {
            rt.launch_host_func(host_stream, graph_stage_callback, task_ptr)?;
        }
        self.inner
            .events
            .emit_chunk_after(stream, host_stream, slot)
    }

    /// Submit ping-pong `HostNode (host_stream) -> memcpy_h2d_async (stream)` chunks for
    /// [`Self::stage_batch`] (cached) and [`Self::stage_table`] (cached when capturing, one-shot
    /// when eager).
    ///
    /// # Safety
    /// - Caller must hold `self.inner.lifecycle.op_lock` and have entered `DeviceGuard` for
    ///   `self.inner.device_id`.
    /// - When `oneshot` is `false`, every task in `tasks` must be retained inside
    ///   `self.inner.state` until [`GraphStager::close`] drains GPU work and callbacks.
    /// - All `bounce` and `dst_gpu` spans in `tasks` must satisfy the caller's validity contract.
    unsafe fn submit_h2d_tasks(
        &self,
        stream: StreamHandle,
        host_stream: StreamHandle,
        tasks: &[Arc<StageTask>],
        oneshot: bool,
        known_capturing: Option<bool>,
    ) -> Result<()> {
        let rt = self.inner.host.runtime();
        let mut submitted_any = false;
        let run = (|| -> Result<()> {
            for (chunk_idx, task) in tasks.iter().enumerate() {
                let slot = chunk_idx % PING_PONG_SLOTS;
                self.inner
                    .events
                    .emit_chunk_before(stream, host_stream, chunk_idx)?;
                if oneshot {
                    let task_ptr = Arc::into_raw(Arc::clone(task)).cast::<c_void>().cast_mut();
                    // SAFETY: `graph_stage_oneshot_callback` reclaims ownership via `Arc::from_raw`
                    // on completion; on launch error we reclaim immediately below.
                    let launch = unsafe {
                        rt.launch_host_func(host_stream, graph_stage_oneshot_callback, task_ptr)
                    };
                    if let Err(err) = launch {
                        // SAFETY: `launch_host_func` failed, so CUDA/HIP will never invoke callback.
                        unsafe {
                            drop(Arc::from_raw(task_ptr.cast::<StageTask>()));
                        }
                        return Err(err);
                    }
                } else {
                    let task_ptr = Arc::as_ptr(task).cast::<c_void>().cast_mut();
                    // SAFETY: Caller guarantees `task` is retained in `self.inner.state` until `close()`.
                    unsafe {
                        rt.launch_host_func(host_stream, graph_stage_callback, task_ptr)?;
                    }
                }
                submitted_any = true;
                self.inner
                    .events
                    .emit_chunk_after(stream, host_stream, slot)?;
                if let Some((bounce, h2d_copies)) = task.kind.h2d_transfer() {
                    for cp in h2d_copies {
                        // SAFETY: `bounce.ptr + cp.bounce_offset` was populated by the Host Node
                        // above and `cp.dst_gpu` is valid per caller contract.
                        unsafe {
                            rt.memcpy_h2d_async(
                                cp.dst_gpu,
                                bounce.ptr.add(cp.bounce_offset),
                                cp.nbytes,
                                stream,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        })();

        if run.is_err()
            && submitted_any
            && !known_capturing.unwrap_or_else(|| rt.is_stream_capturing(stream).unwrap_or(true))
        {
            if host_stream != stream {
                let _ = rt.stream_synchronize(host_stream);
            }
            let _ = rt.stream_synchronize(stream);
        }
        run
    }

    /// Stage a static batch of `wids` into `dst_gpu_ptrs` through two disjoint ping-pong
    /// `bounce_slots` using an overlapped `HostNode (host_stream) -> memcpy_h2d_async (stream)`
    /// DAG.
    ///
    /// # Safety
    /// - `stream` and `host_stream` must be valid stream handles on `self.device_id()`
    ///   (consistent pair across unsynchronized calls).
    /// - `bounce_slots` must be non-empty, initialized, disjoint host buffers (pinned on CUDA/ROCm)
    ///   kept live until [`GraphStager::close`] completes, and all captured graphs must be
    ///   destroyed or idle before [`GraphStager::close`].
    /// - Each `dst_gpu_ptrs[i]` must be a valid writable GPU allocation of at least
    ///   `host.weight_nbytes(wids[i])` bytes for the duration of execution / graph replays.
    pub unsafe fn stage_batch(
        &self,
        stream: StreamHandle,
        host_stream: StreamHandle,
        wids: &[WeightId],
        dst_gpu_ptrs: &[usize],
        bounce_slots: [HostBufferSpan; PING_PONG_SLOTS],
    ) -> Result<()> {
        let _op = self.inner.lifecycle.op_lock.lock();
        if self.is_closed() {
            return Err(LoaderError::State("GraphStager is closed".into()));
        }
        self.check_error()?;
        if wids.len() != dst_gpu_ptrs.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "wids length ({}) != dst_gpu_ptrs length ({})",
                wids.len(),
                dst_gpu_ptrs.len()
            )));
        }

        let tasks = self.get_or_plan_batch_tasks(wids, dst_gpu_ptrs, bounce_slots)?;
        if tasks.is_empty() {
            return Ok(());
        }

        let _dev = DeviceGuard::enter(self.inner.host.runtime().as_ref(), self.inner.device_id)?;
        // SAFETY: `_op` and `_dev` are held, `tasks` are cached in `batch_tasks` until `close()`,
        // and caller upholds stream/bounce/dst validity.
        unsafe { self.submit_h2d_tasks(stream, host_stream, &tasks, false, None) }
    }

    fn get_or_plan_batch_tasks(
        &self,
        wids: &[WeightId],
        dst_gpu_ptrs: &[usize],
        bounce_slots: [HostBufferSpan; PING_PONG_SLOTS],
    ) -> Result<Vec<Arc<StageTask>>> {
        let mut ranges = Vec::with_capacity(wids.len() + PING_PONG_SLOTS);
        for (idx, slot) in bounce_slots.iter().enumerate() {
            slot.validate(&format!("stage_batch bounce slot {idx}"))?;
            if slot.nbytes == 0 {
                return Err(LoaderError::InvalidArgument(format!(
                    "stage_batch bounce slot {idx} must be non-empty"
                )));
            }
            let addr = slot.ptr as usize;
            ranges.push((addr, addr + slot.nbytes));
        }
        let mut sizes = Vec::with_capacity(wids.len());
        for (&wid, &dst_gpu) in wids.iter().zip(dst_gpu_ptrs.iter()) {
            let total = self.inner.host.weight_nbytes(wid)?;
            validate_gpu_range(dst_gpu, total)?;
            if total > 0 {
                ranges.push((dst_gpu, dst_gpu + total));
            }
            sizes.push(total);
        }
        check_disjoint_ranges(&mut ranges, "GraphStager batch dst/bounce ranges")?;

        let key = (
            wids.to_vec(),
            dst_gpu_ptrs.to_vec(),
            [
                (bounce_slots[0].ptr as usize, bounce_slots[0].nbytes),
                (bounce_slots[1].ptr as usize, bounce_slots[1].nbytes),
            ],
        );
        if let Some(existing) = self.inner.state.lock().batch_tasks.get(&key) {
            return Ok(existing.clone());
        }

        let chunk_cap = bounce_slots[0].nbytes.min(bounce_slots[1].nbytes);
        let mut chunks: Vec<(Vec<CpuReadRange>, Vec<BatchH2dCopy>)> = Vec::new();
        let (mut cur_targets, mut cur_copies, mut cur_off) = (Vec::new(), Vec::new(), 0usize);

        for ((&wid, &dst_gpu), total) in wids.iter().zip(dst_gpu_ptrs.iter()).zip(sizes) {
            let mut src_off = 0usize;
            while src_off < total {
                if cur_off == chunk_cap {
                    chunks.push((
                        std::mem::take(&mut cur_targets),
                        std::mem::take(&mut cur_copies),
                    ));
                    cur_off = 0;
                }
                let take = (total - src_off).min(chunk_cap - cur_off);
                cur_targets.push(CpuReadRange {
                    id: wid,
                    src_offset: src_off,
                    dst_offset: cur_off,
                    len: take,
                });
                cur_copies.push(BatchH2dCopy {
                    bounce_offset: cur_off,
                    dst_gpu: dst_gpu + src_off,
                    nbytes: take,
                });
                src_off += take;
                cur_off += take;
            }
        }
        if !cur_targets.is_empty() {
            chunks.push((cur_targets, cur_copies));
        }

        let tasks: Vec<Arc<StageTask>> = chunks
            .into_iter()
            .enumerate()
            .map(|(chunk_idx, (targets, h2d_copies))| {
                Arc::new(StageTask {
                    stager: Arc::as_ptr(&self.inner),
                    kind: StageTaskKind::Batch {
                        bounce: bounce_slots[chunk_idx % PING_PONG_SLOTS],
                        targets,
                        h2d_copies,
                    },
                })
            })
            .collect();
        self.inner
            .state
            .lock()
            .batch_tasks
            .insert(key, tasks.clone());
        Ok(tasks)
    }

    /// Stage `num_rows` gathered rows for `table_id` from `pool` into `dst_ptrs` through two
    /// disjoint ping-pong `bounce_slots` using an overlapped
    /// `HostNode (host_stream) -> memcpy_h2d_async (stream)` DAG.
    ///
    /// Serves both CUDA/HIP Graph capture (caches tasks until [`GraphStager::close`] for zero-cost
    /// replay) and eager async execution (launches one-shot tasks that self-free on callback exit,
    /// avoiding unbounded cache growth across varying prefill shapes).
    ///
    /// # Safety
    /// - `stream` and `host_stream` must be valid stream handles on `self.device_id()`; callers
    ///   must reuse a consistent `(stream, host_stream)` pair (or synchronize the prior stream
    ///   before switching) and must never replay captured graphs concurrently on different streams.
    /// - When `ids` is [`TableIdsSource::HostPtr`], `ptr` (`num_rows` `i32`s if `is_i32` else
    ///   `i64`s) must point to live, initialized, interior-mutable/externally-written (e.g. pinned
    ///   D2H-updated) host memory, and `bounce_slots` must point to live, initialized, mutually
    ///   disjoint host buffers (pinned on CUDA/ROCm); both must stay valid until all referencing
    ///   work/captured graphs finish and [`GraphStager::close`] completes.
    /// - Each `dst_ptrs[f]` must be a valid writable GPU buffer of `num_rows * field_row_bytes[f]`
    ///   bytes (and `[dst_ptrs[0] .. +single_dma_nbytes)` if `single_dma_nbytes` is `Some`),
    ///   disjoint from `ids` (`HostPtr`) and `bounce_slots`, kept alive until GPU completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stage_table(
        &self,
        stream: StreamHandle,
        host_stream: StreamHandle,
        pool: Arc<TablePool>,
        table_id: usize,
        ids: TableIdsSource,
        num_rows: usize,
        dst_ptrs: &[usize],
        single_dma_nbytes: Option<usize>,
        bounce_slots: [HostBufferSpan; PING_PONG_SLOTS],
    ) -> Result<()> {
        let _op = self.inner.lifecycle.op_lock.lock();
        if self.is_closed() {
            return Err(LoaderError::State("GraphStager is closed".into()));
        }
        self.check_error()?;
        if num_rows == 0 {
            return Ok(());
        }

        let rt = self.inner.host.runtime();
        let _dev = DeviceGuard::enter(rt.as_ref(), self.inner.device_id)?;
        let capturing = rt.is_stream_capturing(stream)?;
        if !capturing && host_stream != stream && rt.is_stream_capturing(host_stream)? {
            return Err(LoaderError::InvalidArgument(
                "host_stream is capturing while stream is not".into(),
            ));
        }
        if capturing && matches!(ids, TableIdsSource::Owned(_)) {
            return Err(LoaderError::InvalidArgument(
                "captured GraphStager::stage_table requires TableIdsSource::HostPtr".into(),
            ));
        }

        let tasks = self.plan_table_tasks(
            pool,
            table_id,
            ids,
            num_rows,
            dst_ptrs,
            single_dma_nbytes,
            bounce_slots,
            capturing,
        )?;
        if tasks.is_empty() {
            return Ok(());
        }

        // SAFETY: `_op` and `_dev` are held; when `capturing`, `tasks` are cached in `table_tasks`
        // until `close()`, otherwise one-shot callbacks reclaim their cloned `Arc<StageTask>`.
        unsafe { self.submit_h2d_tasks(stream, host_stream, &tasks, !capturing, Some(capturing)) }
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_table_stage_ranges(
        field_row_bytes: &[usize],
        table_id: usize,
        ids: &TableIdsSource,
        num_rows: usize,
        dst_ptrs: &[usize],
        single_dma_nbytes: Option<usize>,
        bounce_slots: [HostBufferSpan; PING_PONG_SLOTS],
    ) -> Result<ValidatedTableRanges> {
        if dst_ptrs.len() != field_row_bytes.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "table {table_id} dst_ptrs length ({}) != expected fields ({})",
                dst_ptrs.len(),
                field_row_bytes.len()
            )));
        }
        let mut ranges = Vec::with_capacity(2 + PING_PONG_SLOTS + dst_ptrs.len());
        match ids {
            TableIdsSource::HostPtr { ptr, is_i32 } => {
                ranges.push(if *is_i32 {
                    validate_typed_ptr(ptr.cast::<i32>(), num_rows, "table ids")?
                } else {
                    validate_typed_ptr(ptr.cast::<i64>(), num_rows, "table ids")?
                });
            }
            TableIdsSource::Owned(owned) => {
                if owned.len() != num_rows {
                    return Err(LoaderError::InvalidArgument(format!(
                        "owned ids length ({}) != num_rows ({num_rows})",
                        owned.len()
                    )));
                }
            }
        }
        for (idx, slot) in bounce_slots.iter().enumerate() {
            slot.validate(&format!("stage_table bounce slot {idx}"))?;
            if slot.nbytes == 0 {
                return Err(LoaderError::InvalidArgument(format!(
                    "stage_table bounce slot {idx} must be non-empty"
                )));
            }
            let addr = slot.ptr as usize;
            ranges.push((addr, addr + slot.nbytes));
        }

        let mut field_total_bytes = Vec::with_capacity(field_row_bytes.len());
        for (&dst_gpu, &rb) in dst_ptrs.iter().zip(field_row_bytes.iter()) {
            let total = num_rows
                .checked_mul(rb)
                .filter(|&b| b <= isize::MAX as usize)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("table dst byte size overflowed".into())
                })?;
            validate_gpu_range(dst_gpu, total)?;
            field_total_bytes.push(total);
        }

        let validated_single_dma = if let Some(backing_nbytes) = single_dma_nbytes {
            let (packed_offs, packed_total) =
                compute_packed_field_offsets(field_row_bytes, num_rows)?;
            if packed_total > backing_nbytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "single_dma backing size {backing_nbytes} < required {packed_total}"
                )));
            }
            for (f, &off) in packed_offs.iter().enumerate() {
                if dst_ptrs[0].checked_add(off) != Some(dst_ptrs[f]) {
                    return Err(LoaderError::InvalidArgument(format!(
                        "field {f} pointer does not match packed offset {off}"
                    )));
                }
            }
            validate_gpu_range(dst_ptrs[0], packed_total)?;
            if packed_total > 0 {
                // Check the full contiguous single-DMA span (including inter-field alignment
                // padding) against `ids` (`HostPtr`) and `bounce_slots`.
                ranges.push((dst_ptrs[0], dst_ptrs[0] + packed_total));
            }
            Some((packed_offs, packed_total))
        } else {
            for (&dst_gpu, &total) in dst_ptrs.iter().zip(field_total_bytes.iter()) {
                if total > 0 {
                    ranges.push((dst_gpu, dst_gpu + total));
                }
            }
            None
        };
        check_disjoint_ranges(&mut ranges, "GraphStager table dst/bounce/ids ranges")?;
        Ok(ValidatedTableRanges {
            field_total_bytes,
            single_dma: validated_single_dma,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_table_tasks(
        &self,
        pool: Arc<TablePool>,
        table_id: usize,
        ids: TableIdsSource,
        num_rows: usize,
        dst_ptrs: &[usize],
        single_dma_nbytes: Option<usize>,
        bounce_slots: [HostBufferSpan; PING_PONG_SLOTS],
        cache_tasks: bool,
    ) -> Result<Vec<Arc<StageTask>>> {
        let field_row_bytes = pool.table_field_row_bytes(table_id)?;
        let ValidatedTableRanges {
            field_total_bytes,
            single_dma: validated_single_dma,
        } = Self::validate_table_stage_ranges(
            &field_row_bytes,
            table_id,
            &ids,
            num_rows,
            dst_ptrs,
            single_dma_nbytes,
            bounce_slots,
        )?;

        let chunk_cap = bounce_slots[0].nbytes.min(bounce_slots[1].nbytes);
        let (_, min_slot) = compute_packed_field_offsets(&field_row_bytes, 1)?;
        if chunk_cap < min_slot {
            return Err(LoaderError::InvalidArgument(format!(
                "stage_table bounce slot ({chunk_cap}B) < single-row requirement ({min_slot}B)"
            )));
        }
        let record_bytes: usize = field_row_bytes.iter().copied().sum();
        let mut max_chunk_rows = (chunk_cap / record_bytes).max(1);
        while max_chunk_rows > 1
            && !compute_packed_field_offsets(&field_row_bytes, max_chunk_rows)
                .is_ok_and(|(_, total)| total <= chunk_cap)
        {
            max_chunk_rows -= 1;
        }

        let single_dma = validated_single_dma.filter(|(_, total)| *total <= chunk_cap);

        let cache_key = if cache_tasks {
            if let TableIdsSource::HostPtr { ptr, is_i32 } = ids {
                let key: TableTaskKey = (
                    pool.id(),
                    table_id,
                    ptr as usize,
                    is_i32,
                    num_rows,
                    dst_ptrs.to_vec(),
                    single_dma_nbytes,
                    [
                        (bounce_slots[0].ptr as usize, bounce_slots[0].nbytes),
                        (bounce_slots[1].ptr as usize, bounce_slots[1].nbytes),
                    ],
                );
                if let Some(existing) = self.inner.state.lock().table_tasks.get(&key) {
                    return Ok(existing.clone());
                }
                Some(key)
            } else {
                None
            }
        } else {
            None
        };

        let mut tasks = Vec::new();
        if let Some((single_dma_offs, single_dma_total)) = single_dma {
            tasks.push(Arc::new(StageTask {
                stager: Arc::as_ptr(&self.inner),
                kind: StageTaskKind::TableGather {
                    pool,
                    table_id,
                    ids,
                    row_start: 0,
                    chunk_rows: num_rows,
                    bounce: bounce_slots[0],
                    field_offs: single_dma_offs,
                    h2d_copies: vec![BatchH2dCopy {
                        bounce_offset: 0,
                        dst_gpu: dst_ptrs[0],
                        nbytes: single_dma_total,
                    }],
                },
            }));
        } else {
            let mut row_start = 0usize;
            let mut chunk_idx = 0usize;
            while row_start < num_rows {
                let chunk_rows = (num_rows - row_start).min(max_chunk_rows);
                let (field_offs, _) = compute_packed_field_offsets(&field_row_bytes, chunk_rows)?;
                let mut h2d_copies = Vec::with_capacity(field_row_bytes.len());
                for (f, &rb) in field_row_bytes.iter().enumerate() {
                    let dst_off = row_start.checked_mul(rb).ok_or_else(|| {
                        LoaderError::InvalidArgument("table GPU offset overflowed".into())
                    })?;
                    let dst_gpu = dst_ptrs[f].checked_add(dst_off).ok_or_else(|| {
                        LoaderError::InvalidArgument("table GPU pointer overflowed".into())
                    })?;
                    let nbytes = chunk_rows * rb;
                    debug_assert!(dst_off + nbytes <= field_total_bytes[f]);
                    h2d_copies.push(BatchH2dCopy {
                        bounce_offset: field_offs[f],
                        dst_gpu,
                        nbytes,
                    });
                }
                tasks.push(Arc::new(StageTask {
                    stager: Arc::as_ptr(&self.inner),
                    kind: StageTaskKind::TableGather {
                        pool: Arc::clone(&pool),
                        table_id,
                        ids: ids.clone(),
                        row_start,
                        chunk_rows,
                        bounce: bounce_slots[chunk_idx % PING_PONG_SLOTS],
                        field_offs,
                        h2d_copies,
                    },
                }));
                row_start += chunk_rows;
                chunk_idx += 1;
            }
        }

        if let Some(key) = cache_key {
            self.inner
                .state
                .lock()
                .table_tasks
                .insert(key, tasks.clone());
        }
        Ok(tasks)
    }

    /// Synchronize the bound GPU device, disarm future callbacks, wait for all in-flight
    /// callbacks to finish, and clear cached tasks (retries GPU sync if a prior call failed).
    pub fn close(&self) -> Result<()> {
        let _op = self.inner.lifecycle.op_lock.lock();
        self.inner
            .lifecycle
            .close_locked(self.inner.host.runtime().as_ref(), self.inner.device_id)?;
        let mut st = self.inner.state.lock();
        st.indexed_tasks.clear();
        st.batch_tasks.clear();
        st.table_tasks.clear();
        st.indexed_groups.clear();
        Ok(())
    }
}

impl Drop for GraphStager {
    fn drop(&mut self) {
        if self.close().is_err() && !self.is_synced() {
            // Tier-1 leak-over-UAF: if GPU synchronization failed on Drop, queued driver
            // callbacks may still hold raw `Arc::as_ptr(&task)` / `GraphStagerInner` pointers.
            std::mem::forget(Arc::clone(&self.inner));
        }
    }
}

fn run_stage_task(task: &StageTask) {
    // SAFETY: `task.stager` points to the owning `GraphStagerInner` alive for the task's lifetime.
    let stager = unsafe { &*task.stager };
    let Some(_guard) = stager.lifecycle.try_enter() else {
        return;
    };
    match catch_unwind(AssertUnwindSafe(|| execute_task(stager, &task.kind))) {
        Ok(Ok(())) => {}
        Ok(Err(err)) => stager.lifecycle.record_error(err.to_string()),
        Err(payload) => {
            stager
                .lifecycle
                .record_error("host-node staging callback panicked".into());
            let mut slot = Some(payload);
            if catch_unwind(AssertUnwindSafe(|| {
                let _ = slot.take();
            }))
            .is_err()
            {
                std::mem::forget(slot);
            }
        }
    }
}

unsafe extern "C" fn graph_stage_callback(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_data` was produced by `Arc::as_ptr` on a `StageTask` retained in
        // `GraphStagerInner.state` until `close()` synchronizes GPU work and drains callbacks.
        let task = unsafe { &*(user_data.cast::<StageTask>()) };
        run_stage_task(task);
    }));
}

unsafe extern "C" fn graph_stage_oneshot_callback(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_data` was produced by `Arc::into_raw` on a one-shot eager `StageTask`
        // and is invoked at most once by the runtime; reclaiming here drops it deterministically.
        let task = unsafe { Arc::from_raw(user_data.cast::<StageTask>()) };
        run_stage_task(&task);
        drop(task);
    }));
}

fn execute_task(stager: &GraphStagerInner, kind: &StageTaskKind) -> Result<()> {
    match kind {
        StageTaskKind::Batch {
            bounce, targets, ..
        } => {
            // SAFETY: `bounce` is initialized and exclusively owned until `chunk_ready`.
            let dst = unsafe { std::slice::from_raw_parts_mut(bounce.ptr, bounce.nbytes) };
            stager.host.read_cpu_ranges(dst, targets)
        }
        StageTaskKind::Indexed {
            group,
            miss_start,
            miss_len,
            bounce_slot,
        } => execute_indexed_chunk(stager, group, *miss_start, *miss_len, *bounce_slot),
        StageTaskKind::TableGather {
            pool,
            table_id,
            ids,
            row_start,
            chunk_rows,
            bounce,
            field_offs,
            ..
        } => execute_table_gather(
            pool,
            *table_id,
            ids,
            *row_start,
            *chunk_rows,
            *bounce,
            field_offs,
        ),
    }
}

fn execute_table_gather(
    pool: &TablePool,
    table_id: usize,
    ids: &TableIdsSource,
    row_start: usize,
    chunk_rows: usize,
    bounce: HostBufferSpan,
    field_offs: &[usize],
) -> Result<()> {
    // SAFETY: `bounce` is initialized and exclusively owned by this chunk until `chunk_ready`.
    let dst = unsafe { std::slice::from_raw_parts_mut(bounce.ptr, bounce.nbytes) };
    match ids {
        TableIdsSource::Owned(owned) => pool.gather_packed(
            table_id,
            &owned[row_start..row_start + chunk_rows],
            dst,
            field_offs,
        ),
        TableIdsSource::HostPtr { ptr, is_i32 } => {
            let mut raw_ids = Vec::new();
            raw_ids.try_reserve_exact(chunk_rows).map_err(|_| {
                LoaderError::InvalidArgument("Host-Node table indices allocation failed".into())
            })?;
            for i in 0..chunk_rows {
                let idx = row_start + i;
                let raw_id: i64 = if *is_i32 {
                    // SAFETY: `ptr` points to live aligned `i32` host memory covering `num_rows`
                    // elements until `GraphStager::close()` drains callbacks.
                    i64::from(unsafe { std::ptr::read_volatile(ptr.cast::<i32>().add(idx)) })
                } else {
                    // SAFETY: `ptr` points to live aligned `i64` host memory covering `num_rows`
                    // elements until `GraphStager::close()` drains callbacks.
                    unsafe { std::ptr::read_volatile(ptr.cast::<i64>().add(idx)) }
                };
                raw_ids.push(raw_id);
            }
            pool.gather_packed_i64(table_id, &raw_ids, dst, field_offs)
        }
    }
}

fn execute_indexed_chunk(
    stager: &GraphStagerInner,
    group: &IndexedGroup,
    miss_start: usize,
    miss_len: usize,
    bounce_slot: usize,
) -> Result<()> {
    // SAFETY: `num_misses_ptr` points to coherent pinned host memory kept live until `close()`.
    let raw_count = unsafe { std::ptr::read_volatile(group.num_misses_ptr) };
    if raw_count < 0 {
        return Err(LoaderError::InvalidArgument(format!(
            "Host-Node num_misses = {raw_count} is negative"
        )));
    }
    let total = raw_count as usize;
    if total > group.miss_items_len {
        return Err(LoaderError::InvalidArgument(format!(
            "Host-Node num_misses = {total} exceeds miss_items_len ({})",
            group.miss_items_len
        )));
    }
    if total == 0 || miss_start >= total {
        return Ok(());
    }
    let miss_end = miss_start.saturating_add(miss_len).min(total);
    let count = miss_end - miss_start;

    let mut item_ids = Vec::with_capacity(count);
    for idx in miss_start..miss_end {
        // SAFETY: `idx < total <= group.miss_items_len` and `miss_items_ptr` is live until `close()`.
        let raw_id = unsafe { std::ptr::read_volatile(group.miss_items_ptr.add(idx)) };
        let Ok(id) = usize::try_from(raw_id) else {
            return Err(LoaderError::InvalidArgument(format!(
                "Host-Node miss_items[{idx}] = {raw_id} is negative"
            )));
        };
        if id >= group.num_items {
            return Err(LoaderError::InvalidArgument(format!(
                "Host-Node miss_items[{idx}] = {id} out of range [0, {})",
                group.num_items
            )));
        }
        item_ids.push(id);
    }

    let mut targets = Vec::with_capacity(count);
    for t in &group.tables {
        targets.clear();
        for (local_j, &item_id) in item_ids.iter().enumerate() {
            let len = t.item_nbytes[item_id];
            if len > 0 {
                targets.push(CpuReadRange {
                    id: t.wids[item_id],
                    src_offset: 0,
                    dst_offset: local_j * t.bounce_stride,
                    len,
                });
            }
        }
        if targets.is_empty() {
            continue;
        }
        let bounce = t.bounce_slots[bounce_slot];
        // SAFETY: `bounce` is initialized and exclusively owned until `chunk_ready`.
        let dst = unsafe { std::slice::from_raw_parts_mut(bounce.ptr, bounce.nbytes) };
        stager.host.read_cpu_ranges(dst, &targets)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicI32;

    use super::super::{HostStoreConfig, PackedField, PackedFieldSource, WeightBacking};
    use super::*;
    use crate::gpu_ffi::FakeGpuRuntime;
    use crate::safetensors::{FileFingerprint, SliceLayout};

    fn make_store(fake: &Arc<FakeGpuRuntime>, pinned: usize, pageable: usize) -> Arc<HostStore> {
        let (slab, bounce) = if cfg!(miri) {
            (4 * 1024, 4 * 1024)
        } else {
            (64 * 1024, 16 * 1024)
        };
        let cfg = HostStoreConfig {
            max_pinned_bytes: pinned,
            max_pageable_bytes: pageable,
            slab_bytes: slab,
            bounce_slots: 2,
            bounce_slot_bytes: bounce,
            direct_io: false,
        };
        Arc::new(HostStore::new(fake.clone(), cfg).expect("HostStore::new"))
    }

    #[test]
    fn graph_stager_indexed_memory_zero_miss_and_error_latching() {
        let fake = Arc::new(FakeGpuRuntime::new());
        let store = make_store(&fake, 0, if cfg!(miri) { 16 * 1024 } else { 256 * 1024 });

        let fixed_stride = if cfg!(miri) { 32usize } else { 128usize };
        let fixed_blobs: Vec<Vec<u8>> = (0..4)
            .map(|e| vec![(0xA0 + e) as u8; fixed_stride])
            .collect();
        let fixed_wids: Vec<WeightId> = fixed_blobs
            .iter()
            .map(|b| store.register_weight(WeightBacking::Memory(Arc::new(b.clone()))))
            .collect();
        let pay_sizes = if cfg!(miri) {
            [64usize, 96, 64, 128]
        } else {
            [4096usize, 6144, 4096, 8192]
        };
        let pay_stride = pay_sizes[3];
        let mut pay_wids = Vec::new();
        let mut expected_pay = Vec::new();
        for (i, &sz) in pay_sizes.iter().enumerate() {
            let d: Vec<u8> = (0..sz).map(|k| ((k + i * 17) & 0xFF) as u8).collect();
            let wid = store.register_weight(WeightBacking::Memory(Arc::new(d.clone())));
            pay_wids.push(wid);
            expected_pay.push(d);
        }

        let miss_items = Box::new([
            AtomicI32::new(3),
            AtomicI32::new(0),
            AtomicI32::new(2),
            AtomicI32::new(-1),
        ]);
        let num_misses = Box::new(AtomicI32::new(3));
        let (mut bf0, mut bf1) = (vec![0u8; 2 * fixed_stride], vec![0u8; 2 * fixed_stride]);
        let (mut bp0, mut bp1) = (vec![0u8; 2 * pay_stride], vec![0u8; 2 * pay_stride]);
        let (p_bf0, p_bf1, p_bp0, p_bp1) = (
            bf0.as_mut_ptr(),
            bf1.as_mut_ptr(),
            bp0.as_mut_ptr(),
            bp1.as_mut_ptr(),
        );

        let stager = GraphStager::new(Arc::clone(&store), None).expect("new");
        assert_eq!(stager.device_id(), 0);
        // SAFETY: All buffers are initialized and outlive `stager.close()`.
        let gid = unsafe {
            stager
                .register_indexed(
                    4,
                    miss_items.as_ptr().cast::<i32>(),
                    4,
                    num_misses.as_ptr().cast::<i32>(),
                    vec![
                        IndexedTableSpec {
                            wids: fixed_wids,
                            bounce_stride: fixed_stride,
                            bounce_slots: [
                                HostBufferSpan {
                                    ptr: p_bf0,
                                    nbytes: 2 * fixed_stride,
                                },
                                HostBufferSpan {
                                    ptr: p_bf1,
                                    nbytes: 2 * fixed_stride,
                                },
                            ],
                        },
                        IndexedTableSpec {
                            wids: pay_wids,
                            bounce_stride: pay_stride,
                            bounce_slots: [
                                HostBufferSpan {
                                    ptr: p_bp0,
                                    nbytes: 2 * pay_stride,
                                },
                                HostBufferSpan {
                                    ptr: p_bp1,
                                    nbytes: 2 * pay_stride,
                                },
                            ],
                        },
                    ],
                )
                .expect("register_indexed")
        };

        let (stream, host_s) = (StreamHandle(1), StreamHandle(2));
        // SAFETY: Valid fake stream handles; chunks staged sequentially.
        unsafe {
            stager
                .stage_indexed_chunk(stream, host_s, gid, 0, 0, 2)
                .expect("c0");
            stager
                .stage_indexed_chunk(stream, host_s, gid, 1, 2, 2)
                .expect("c1");
        }
        stager.check_error().expect("no error");
        // SAFETY: Synchronous fake callbacks finished; raw reads preserve provenance.
        unsafe {
            assert_eq!(
                std::slice::from_raw_parts(p_bf0, fixed_stride),
                &fixed_blobs[3][..]
            );
            assert_eq!(
                std::slice::from_raw_parts(p_bf0.add(fixed_stride), fixed_stride),
                &fixed_blobs[0][..]
            );
            assert_eq!(
                std::slice::from_raw_parts(p_bf1, fixed_stride),
                &fixed_blobs[2][..]
            );
            assert_eq!(
                std::slice::from_raw_parts(p_bp0, pay_sizes[3]),
                &expected_pay[3][..]
            );
            assert_eq!(
                std::slice::from_raw_parts(p_bp0.add(pay_stride), pay_sizes[0]),
                &expected_pay[0][..]
            );
            assert_eq!(
                std::slice::from_raw_parts(p_bp1, pay_sizes[2]),
                &expected_pay[2][..]
            );
            std::ptr::write_bytes(p_bf0, 0x55, 2 * fixed_stride);
        }

        // Zero-miss no-op and negative / OOB control validation.
        num_misses.store(0, Ordering::Release);
        miss_items[0].store(999, Ordering::Release);
        // SAFETY: Valid fake streams.
        unsafe {
            stager
                .stage_indexed_chunk(stream, host_s, gid, 0, 0, 2)
                .expect("0-miss")
        };
        // SAFETY: Synchronous fake callback completed.
        let untouched = unsafe { std::slice::from_raw_parts(p_bf0, 2 * fixed_stride) };
        assert!(untouched.iter().all(|&b| b == 0x55));

        for (cnt, id, needle) in [
            (-1, 0, "negative"),
            (99, 0, "exceeds"),
            (1, 99, "out of range"),
        ] {
            num_misses.store(cnt, Ordering::Release);
            miss_items[0].store(id, Ordering::Release);
            // SAFETY: Valid fake streams; callback latches error.
            unsafe {
                stager
                    .stage_indexed_chunk(stream, host_s, gid, 0, 0, 2)
                    .expect("latched")
            };
            assert!(stager.take_error().is_some_and(|m| m.contains(needle)));
        }
        stager.close().expect("close");
        stager.close().expect("idempotent close");
        assert!(stager.is_closed() && stager.is_synced());
    }

    #[test]
    fn graph_stager_batch_chunking_dedup_overlap_and_partial_failure() {
        let fake = Arc::new(FakeGpuRuntime::new());
        let store = make_store(&fake, 0, 0);
        let (w0_len, w1_len, bounce_len, small_len) = if cfg!(miri) {
            (4 * 1024, 12 * 1024, 2 * 1024, 1024)
        } else {
            (100 * 1024, 700 * 1024, 64 * 1024, 16 * 1024)
        };
        let w0_data: Vec<u8> = (0..w0_len).map(|i| (i % 251) as u8).collect();
        let w1_data: Vec<u8> = (0..w1_len).map(|i| ((i * 7 + 1) % 251) as u8).collect();
        let w0 = store.register_weight(WeightBacking::Memory(Arc::new(w0_data.clone())));
        let w1 = store.register_weight(WeightBacking::Memory(Arc::new(w1_data.clone())));
        let (mut dst0, mut dst1) = (vec![0u8; w0_data.len()], vec![0u8; w1_data.len()]);
        let (mut b0, mut b1) = (vec![0u8; bounce_len], vec![0u8; bounce_len]);
        let bounce = [
            HostBufferSpan {
                ptr: b0.as_mut_ptr(),
                nbytes: b0.len(),
            },
            HostBufferSpan {
                ptr: b1.as_mut_ptr(),
                nbytes: b1.len(),
            },
        ];
        let stager = GraphStager::new(Arc::clone(&store), Some(0)).expect("new");
        let (stream, host_s) = (StreamHandle(11), StreamHandle(10));
        let ptrs = [dst0.as_mut_ptr() as usize, dst1.as_mut_ptr() as usize];

        for _ in 0..3 {
            // SAFETY: Disjoint initialized buffers outlive `stager.close()`.
            unsafe {
                stager
                    .stage_batch(stream, host_s, &[w0, w1], &ptrs, bounce)
                    .expect("batch")
            };
        }
        assert_eq!((&dst0, &dst1), (&w0_data, &w1_data));
        assert_eq!(stager.inner.state.lock().batch_tasks.len(), 1);

        // Smaller bounce length at the same base pointers must NOT reuse the larger cached plan.
        let small_bounce = [
            HostBufferSpan {
                ptr: b0.as_mut_ptr(),
                nbytes: small_len,
            },
            HostBufferSpan {
                ptr: b1.as_mut_ptr(),
                nbytes: small_len,
            },
        ];
        // SAFETY: Disjoint initialized sub-slices outlive `stager.close()`.
        unsafe {
            stager
                .stage_batch(stream, host_s, &[w0, w1], &ptrs, small_bounce)
                .expect("small");
        }
        assert_eq!((&dst0, &dst1), (&w0_data, &w1_data));
        assert_eq!(stager.inner.state.lock().batch_tasks.len(), 2);

        // Overlapping dst ranges rejected; mid-loop H2D error syncs streams.
        let mut overlap_dst = vec![0u8; w0_len * 2];
        let overlap_res =
            // SAFETY: Pointers lie in `overlap_dst`; rejected by disjointness check.
            unsafe {
                stager.stage_batch(
                    stream,
                    host_s,
                    &[w0, w0],
                    &[
                        overlap_dst.as_mut_ptr() as usize,
                        overlap_dst.as_mut_ptr().add(512) as usize,
                    ],
                    bounce,
                )
            };
        assert!(overlap_res.is_err());

        fake.set_fail_h2d_on_call(2);
        let syncs_before = fake.stats().stream_syncs;
        let fail_res =
            // SAFETY: Valid disjoint buffers.
            unsafe {
                stager.stage_batch(
                    stream,
                    host_s,
                    &[w0],
                    &[overlap_dst.as_mut_ptr() as usize],
                    bounce,
                )
            };
        assert!(fail_res.is_err() && fake.stats().stream_syncs > syncs_before);

        // Negative device_id & unsupported host_func rejected.
        assert!(GraphStager::new(Arc::clone(&store), Some(-1)).is_err());
        fake.set_supports_host_func(false);
        assert!(GraphStager::new(Arc::clone(&store), None).is_err());
        stager.close().expect("close");
    }

    #[test]
    fn lifecycle_drain_and_retry_sync() {
        let fake = Arc::new(FakeGpuRuntime::new());
        let iters = if cfg!(miri) { 4 } else { 16 };
        for _ in 0..iters {
            let lc = Arc::new(StageLifecycle::new());
            let bar = Arc::new(Barrier::new(2));
            let (lc_bg, bar_bg) = (Arc::clone(&lc), Arc::clone(&bar));
            let h = std::thread::spawn(move || {
                let _g = lc_bg.try_enter().expect("enter");
                bar_bg.wait();
                std::thread::yield_now();
            });
            bar.wait();
            {
                let _op = lc.op_lock.lock();
                lc.close_locked(fake.as_ref(), 0).expect("close");
            }
            h.join().expect("join");
            assert!(lc.is_closed() && lc.is_synced() && lc.try_enter().is_none());
        }

        // Failed device_synchronize retries on subsequent close().
        let lc = StageLifecycle::new();
        fake.set_fail_device_sync(true);
        assert!(lc.close_locked(fake.as_ref(), 0).is_err() && !lc.is_synced());
        assert!(lc.close_locked(fake.as_ref(), 0).is_err());
        fake.set_fail_device_sync(false);
        lc.close_locked(fake.as_ref(), 0).expect("retry ok");
        assert!(lc.is_synced());
    }

    #[test]
    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
    fn read_cpu_ranges_and_indexed_file_pinned_pageable_packed() {
        let fake = Arc::new(FakeGpuRuntime::new());
        // Ranged read_cpu_ranges across Pinned -> Pageable -> PackedRecord (>= 512 KiB parallel memcpy)
        // plus file-backed GraphStager::register_indexed.
        let cfg = HostStoreConfig {
            max_pinned_bytes: 1024 * 1024,
            max_pageable_bytes: 1024 * 1024,
            slab_bytes: 1024 * 1024,
            bounce_slots: 2,
            bounce_slot_bytes: 256 * 1024,
            direct_io: false,
        };
        let store = Arc::new(HostStore::new(fake.clone(), cfg).expect("store"));
        let ring = Arc::new(
            crate::ticket_ring::TicketRing::new_on_device(fake.clone(), 16, Some(0)).expect("ring"),
        );
        let dir = std::env::temp_dir().join(format!("piper_ranged_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fpath: PathBuf = dir.join("big.bin");
        let len = 640 * 1024usize;
        let data_a: Vec<u8> = (0..len).map(|i| ((i * 13 + 3) & 0xFF) as u8).collect();
        let data_b: Vec<u8> = (0..len).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
        std::fs::write(&fpath, [&data_a[..], &data_b[..]].concat()).expect("write");
        let fp = Arc::new(FileFingerprint::from_path(&fpath).expect("fp"));

        let wid_a = store.register_weight(WeightBacking::File {
            fp: Arc::clone(&fp),
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: len,
        });
        let wid_b = store.register_weight(WeightBacking::File {
            fp: Arc::clone(&fp),
            layout: SliceLayout::Contiguous { offset: len as u64 },
            nbytes: len,
        });
        let wid_p = store.register_weight(WeightBacking::PackedRecord {
            record_stride: 256,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 64,
                    source: PackedFieldSource::Memory(Arc::new(vec![0x77u8; 48])),
                },
                PackedField {
                    record_offset: 128,
                    nbytes: 64,
                    source: PackedFieldSource::File {
                        fp: Arc::clone(&fp),
                        layout: SliceLayout::Contiguous { offset: 16 },
                        nbytes: 64,
                    },
                },
            ],
        });

        let mut tmp = vec![0u8; len];
        // SAFETY: `tmp` is valid writable CPU buffer for `FakeGpuRuntime`.
        unsafe {
            store
                .transfer_to_gpu(
                    wid_a,
                    tmp.as_mut_ptr() as usize,
                    StreamHandle(0),
                    &ring,
                    true,
                )
                .expect("warm a")
        };
        let mut out = vec![0xEEu8; len + 256];
        store
            .read_cpu_ranges(
                &mut out,
                &[
                    CpuReadRange {
                        id: wid_a,
                        src_offset: 0,
                        dst_offset: 0,
                        len,
                    },
                    CpuReadRange {
                        id: wid_p,
                        src_offset: 32,
                        dst_offset: len,
                        len: 160,
                    },
                ],
            )
            .expect("pinned + packed");
        assert_eq!(&out[..len], &data_a[..]);
        assert!(out[len..len + 16].iter().all(|&b| b == 0x77));
        assert!(out[len + 16..len + 96].iter().all(|&b| b == 0));
        assert_eq!(&out[len + 96..len + 160], &data_a[16..80]);

        // Demote `wid_a` to Pageable and read sub-range with 0 disk reads.
        // SAFETY: `tmp` is valid writable CPU buffer for `FakeGpuRuntime`.
        unsafe {
            store
                .transfer_to_gpu(
                    wid_b,
                    tmp.as_mut_ptr() as usize,
                    StreamHandle(0),
                    &ring,
                    true,
                )
                .expect("warm b")
        };
        let (page_before, disk_before) = (store.stats().pageable_hits, store.stats().disk_reads);
        let mut sub = vec![0u8; 4096];
        store
            .read_cpu_ranges(
                &mut sub,
                &[CpuReadRange {
                    id: wid_a,
                    src_offset: 12345,
                    dst_offset: 0,
                    len: 4096,
                }],
            )
            .expect("pageable");
        assert_eq!(store.stats().pageable_hits, page_before + 1);
        assert_eq!(store.stats().disk_reads, disk_before);
        assert_eq!(&sub[..], &data_a[12345..12345 + 4096]);

        // Cold file-backed indexed staging via GraphStager.
        let wid_cold = store.register_weight(WeightBacking::File {
            fp: Arc::clone(&fp),
            layout: SliceLayout::Contiguous { offset: 8192 },
            nbytes: 4096,
        });
        let miss_items = Box::new([AtomicI32::new(0)]);
        let num_misses = Box::new(AtomicI32::new(1));
        let (mut b0, mut b1) = (vec![0u8; 4096], vec![0u8; 4096]);
        let stager = GraphStager::new(Arc::clone(&store), Some(0)).expect("stager");
        // SAFETY: All buffers remain live until `stager.close()`.
        let gid = unsafe {
            stager
                .register_indexed(
                    1,
                    miss_items.as_ptr().cast::<i32>(),
                    1,
                    num_misses.as_ptr().cast::<i32>(),
                    vec![IndexedTableSpec {
                        wids: vec![wid_cold],
                        bounce_stride: 4096,
                        bounce_slots: [
                            HostBufferSpan {
                                ptr: b0.as_mut_ptr(),
                                nbytes: 4096,
                            },
                            HostBufferSpan {
                                ptr: b1.as_mut_ptr(),
                                nbytes: 4096,
                            },
                        ],
                    }],
                )
                .expect("register file indexed")
        };
        // SAFETY: Valid fake stream handles.
        unsafe {
            stager
                .stage_indexed_chunk(StreamHandle(1), StreamHandle(2), gid, 0, 0, 1)
                .expect("stage cold file")
        };
        stager.check_error().expect("no error");
        stager.close().expect("close");
        assert_eq!(&b0[..], &data_a[8192..8192 + 4096]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg_attr(
        miri,
        ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
    )]
    #[test]
    fn graph_stager_table_gather_single_dma_chunking_i32_and_oob_latch() {
        use crate::safetensors::SafetensorsIndex;
        use crate::table_pool::{FIELD_ALIGN, TablePoolConfig};
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let f0_rb = 80usize;
        let f1_rb = 16usize;
        let nrows = 10usize;
        let b0_ref: Vec<u8> = (0..nrows * f0_rb)
            .map(|i| ((i * 19) & 0xFF) as u8)
            .collect();
        let b1_ref: Vec<u8> = (0..nrows * f1_rb)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let p = dir.path().join("tbl_stage.safetensors");
        let hdr = serde_json::json!({
            "f0": {"dtype": "U8", "shape": [nrows, f0_rb], "data_offsets": [0, b0_ref.len()]},
            "f1": {"dtype": "U8", "shape": [nrows, f1_rb], "data_offsets": [b0_ref.len(), b0_ref.len() + b1_ref.len()]},
        });
        let hb = serde_json::to_vec(&hdr).unwrap();
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        f.write_all(&b0_ref).unwrap();
        f.write_all(&b1_ref).unwrap();
        drop(f);

        let idx = SafetensorsIndex::open(&p, false).unwrap();
        let pool = Arc::new(
            TablePool::new(
                vec![vec![
                    idx.get("f0").unwrap().clone(),
                    idx.get("f1").unwrap().clone(),
                ]],
                TablePoolConfig {
                    direct_io: false,
                    cache_bytes: 8192,
                },
            )
            .unwrap(),
        );

        let fake = Arc::new(FakeGpuRuntime::new());
        let store = make_store(&fake, 0, 64 * 1024);
        let stager = GraphStager::new(Arc::clone(&store), Some(0)).unwrap();

        // 1. Packed single-DMA gather with i64 ids (interior-mutable AtomicI64 for provenance) -> 1 host_func + 1 H2D!
        let ids64 = Box::new([
            std::sync::atomic::AtomicI64::new(9),
            std::sync::atomic::AtomicI64::new(0),
            std::sync::atomic::AtomicI64::new(4),
        ]);
        let ids64_ptr = ids64.as_ptr().cast::<u8>();
        let (offs, packed_total) = compute_packed_field_offsets(&[f0_rb, f1_rb], 3).unwrap();
        let mut dst_packed = vec![0u8; packed_total];
        let base_ptr = dst_packed.as_mut_ptr();
        let base = base_ptr as usize;
        // Bounce slots large enough for 3 rows (single-DMA), small enough to force chunking on 7 rows.
        let bounce_len = 3 * (f0_rb + f1_rb) + FIELD_ALIGN;
        let (mut bn0, mut bn1) = (vec![0u8; bounce_len], vec![0u8; bounce_len]);
        let bounce = [
            HostBufferSpan {
                ptr: bn0.as_mut_ptr(),
                nbytes: bn0.len(),
            },
            HostBufferSpan {
                ptr: bn1.as_mut_ptr(),
                nbytes: bn1.len(),
            },
        ];
        let run_stage = |src: TableIdsSource, n: usize, dsts: &[usize], sdma: Option<usize>| {
            // SAFETY: Buffers live until `stager.close()` (or validation fails before deref).
            unsafe {
                stager.stage_table(
                    StreamHandle(1),
                    StreamHandle(2),
                    Arc::clone(&pool),
                    0,
                    src,
                    n,
                    dsts,
                    sdma,
                    bounce,
                )
            }
        };
        let packed_dsts = [base + offs[0], base + offs[1]];

        // Negative check: `ids_ptr` lying inside inter-field alignment padding must be rejected.
        let pad_ids_ptr = base_ptr.wrapping_add(3 * f0_rb).cast_const();
        assert!(offs[1] > 3 * f0_rb);
        assert!(
            run_stage(
                TableIdsSource::HostPtr {
                    ptr: pad_ids_ptr,
                    is_i32: true
                },
                1,
                &packed_dsts,
                Some(packed_total),
            )
            .is_err()
        );

        // Captured mode caches task in `table_tasks`; owned ids rejected during capture.
        fake.set_capturing(true);
        assert!(
            run_stage(
                TableIdsSource::Owned(Arc::from([0u64, 1, 2])),
                3,
                &packed_dsts,
                Some(packed_total),
            )
            .is_err()
        );
        let (h2d0, hf0) = (fake.stats().h2d_calls, fake.stats().host_func_calls);
        run_stage(
            TableIdsSource::HostPtr {
                ptr: ids64_ptr,
                is_i32: false,
            },
            3,
            &packed_dsts,
            Some(packed_total),
        )
        .unwrap();
        fake.set_capturing(false);
        stager.check_error().unwrap();
        assert_eq!(
            (
                fake.stats().host_func_calls - hf0,
                fake.stats().h2d_calls - h2d0
            ),
            (1, 1)
        );
        assert_eq!(stager.inner.state.lock().table_tasks.len(), 1);
        // SAFETY: FakeGpuRuntime executed synchronously; reading via raw pointer preserves provenance.
        let packed_view = unsafe { std::slice::from_raw_parts(base_ptr, packed_total) };
        for (pos, r) in [9usize, 0, 4].into_iter().enumerate() {
            assert_eq!(
                &packed_view[offs[0] + pos * f0_rb..offs[0] + (pos + 1) * f0_rb],
                &b0_ref[r * f0_rb..(r + 1) * f0_rb]
            );
            assert_eq!(
                &packed_view[offs[1] + pos * f1_rb..offs[1] + (pos + 1) * f1_rb],
                &b1_ref[r * f1_rb..(r + 1) * f1_rb]
            );
        }

        // 2. Eager one-shot multi-chunk gather with Owned ids (7 rows > 3-row bounce capacity).
        let owned_ids: Arc<[u64]> = Arc::from([8u64, 1, 7, 2, 6, 3, 5]);
        let (mut d0, mut d1) = (vec![0u8; 7 * f0_rb], vec![0u8; 7 * f1_rb]);
        run_stage(
            TableIdsSource::Owned(Arc::clone(&owned_ids)),
            7,
            &[d0.as_mut_ptr() as usize, d1.as_mut_ptr() as usize],
            None,
        )
        .unwrap();
        stager.check_error().unwrap();
        assert_eq!(stager.inner.state.lock().table_tasks.len(), 1);
        for (pos, &r) in owned_ids.iter().enumerate() {
            let ru = r as usize;
            assert_eq!(
                &d0[pos * f0_rb..(pos + 1) * f0_rb],
                &b0_ref[ru * f0_rb..(ru + 1) * f0_rb]
            );
            assert_eq!(
                &d1[pos * f1_rb..(pos + 1) * f1_rb],
                &b1_ref[ru * f1_rb..(ru + 1) * f1_rb]
            );
        }

        // 3. Eager HostPtr OOB row index latches callback error cleanly without panicking.
        ids64[1].store(99, Ordering::Relaxed);
        run_stage(
            TableIdsSource::HostPtr {
                ptr: ids64_ptr,
                is_i32: false,
            },
            3,
            &packed_dsts,
            Some(packed_total),
        )
        .unwrap();
        assert!(stager.check_error().is_err());
        stager.close().unwrap();
        pool.close();
    }
}
