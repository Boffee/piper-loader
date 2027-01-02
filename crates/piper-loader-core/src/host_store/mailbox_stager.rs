//! Layer 3: Bidirectional `HostMailbox` background worker (`MailboxStager`).
//!
//! Replaces `{cuda,hip}LaunchHostFunc` across all four GPU consumers (`offload_slices`,
//! `offload_blocks`, `offload_tables`, and `StateCache`) using the 64-byte cacheline-aligned
//! `piper_kernels.cache.HostMailbox` binary wire protocol over [`MappedHostBuffer`]:
//!
//! - **Zero GPU API calls in the worker thread:** The worker thread never receives
//!   `&dyn GpuRuntime` and only reads registered targets plus raw `MappedHostBuffer` pointers
//!   (`close()` joins the worker while `MailboxStager` still owns `Arc<SharedState>`, so
//!   `MappedHostBuffer`s never drop on the worker thread).
//! - **Zero-copy mapped pinned fast path:** When `HostStore` pinned chunks or `HostStateMap`
//!   pinned slabs expose verified UVA mapped pointers (CUDA & ROCm/HIP), `source_pointers` and
//!   `destination_pointers` point directly into them with leases held until `done_sequence`.
//! - **Coherent bounce fallback:** Pageable RAM hits, NVMe misses, `RowStore` gathers, and
//!   non-mapped drivers (e.g. Portable-only / WDDM fallback) stage through pre-allocated `MappedHostBuffer`
//!   bounce slots (128B base / 64B stride alignment satisfying 128-bit `vec16` kernels).
//! - **Exclusive `StateCache` 1× RAM ordering:** On `done_sequence`, releases slab leases and
//!   deletes `promoted_flags[i] != 0` entries from `HostStateMap` BEFORE draining bounce evicts.
//! - **Deadlock-free abort & leak-over-UAF teardown:** `close()` sets `abort = true` (worker
//!   immediately NACKs any in-flight `request_sequence` with `status = -1` without waiting for
//!   `done_sequence`), calls `runtime.synchronize_device(device_id)` so all GPU traffic finishes,
//!   then sets `stop = true` and joins the worker before releasing `MappedHostBuffer`s. If
//!   `synchronize_device` fails, mapped buffers are intentionally leaked rather than UAF'd.

mod sim;
#[cfg(test)]
mod tests;
mod wire;
mod worker;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use self::wire::{
    BounceLayout, MAILBOX_MAX_ENTRIES, MAILBOX_MAX_SLABS, MAILBOX_MAX_SLOTS, MAILBOX_MIN_ENTRIES,
    MAILBOX_MIN_SLOTS, align_up, compute_mailbox_ring_bytes, compute_mailbox_slot_layout,
};
use self::worker::{
    ActiveResources, MappedBuffers, SharedState, TargetKind, WeightSlab, WorkerPhase,
    run_worker_loop,
};
use super::ram_cache::RamCache;
use super::{EntryId, HostStateMap, HostStore};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime, MappedHostBuffer};
use crate::row_store::RowStore;

/// Configuration for creating a [`MailboxStager`].
#[derive(Debug, Clone)]
pub struct MailboxConfig {
    pub num_slots: usize,
    pub max_entries: usize,
    pub max_slabs: usize,
    /// Per-slab maximum slot byte size for bounce buffer sizing (length `1..=max_slabs`).
    pub max_slab_bytes: Vec<usize>,
    /// Maximum entries needing bounce slots in a single doorbell (`1..=max_entries`).
    pub max_bounce_entries: usize,
    /// Whether to allocate a coherent D2H bounce buffer for evictions (`StateCache`).
    pub enable_evict: bool,
}

use super::entry::EntrySpan;

/// Per-slab item specification for [`MailboxTargetSpec::WeightSlabs`].
pub enum WeightSlabSpec {
    /// Whole registered `HostStore` entries (`offload_slices`), each copied at offset 0.
    Entries {
        slot_bytes: usize,
        entry_ids: Vec<EntryId>,
    },
    /// Explicit disjoint `(entry_id, source_offset, destination_offset, size_bytes)` span lists
    /// per item (`offload_blocks` / adapters); uncovered bytes inside `[0..slot_bytes)` are zero-filled.
    Spans {
        slot_bytes: usize,
        entry_spans: Vec<Vec<EntrySpan>>,
    },
}

/// Target descriptor registered under an integer `tag` on a [`MailboxStager`].
pub enum MailboxTargetSpec {
    /// `offload_slices`, `offload_blocks`, and adapters: 1..=16 read-only `HostStore` weight slabs.
    WeightSlabs { slabs: Vec<WeightSlabSpec> },
    /// `offload_tables`: 1..=16 fields of one or more same-layout `RowStore` tables;
    /// `fetch_entries` holds `num_rows` IDs (or `table_ids.len()` identical repeats of `num_rows`
    /// IDs for a fused multi-table batch).
    RowTable {
        row_store: Arc<RowStore>,
        table_ids: Vec<usize>,
        field_row_bytes: Vec<usize>,
    },
    /// `StateCache` exclusive VRAM <-> `HostStateMap` table (1 packed slab).
    ExclusiveState { state_map: Arc<HostStateMap> },
}

fn build_weight_slab(
    cache: &RamCache,
    slab_index: usize,
    spec: WeightSlabSpec,
    max_bounce_stride: usize,
) -> Result<WeightSlab> {
    let slot_bytes = match &spec {
        WeightSlabSpec::Entries { slot_bytes, .. } | WeightSlabSpec::Spans { slot_bytes, .. } => {
            *slot_bytes
        }
    };
    if slot_bytes == 0 || !slot_bytes.is_multiple_of(4) {
        return Err(LoaderError::InvalidArgument(format!(
            "WeightSlabs slab {slab_index} slot_bytes ({slot_bytes}) must be a positive multiple of 4"
        )));
    }
    if slot_bytes > max_bounce_stride {
        return Err(LoaderError::InvalidArgument(format!(
            "WeightSlabs slab {slab_index} slot_bytes ({slot_bytes}) exceeds bounce buffer ({max_bounce_stride})"
        )));
    }
    let mut spans = Vec::new();
    let mut entry_offsets = Vec::new();
    match spec {
        WeightSlabSpec::Entries { entry_ids, .. } => {
            spans.reserve(entry_ids.len());
            entry_offsets.reserve(entry_ids.len() + 1);
            entry_offsets.push(0);
            for entry_id in entry_ids {
                let entry_bytes = cache.get_entry_bytes(entry_id)?;
                if entry_bytes > slot_bytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "WeightSlabs slab {slab_index} EntryId {} bytes ({entry_bytes}) > slot_bytes ({slot_bytes})",
                        entry_id.0
                    )));
                }
                if entry_bytes > 0 {
                    spans.push(EntrySpan {
                        entry_id,
                        source_offset: 0,
                        destination_offset: 0,
                        size_bytes: entry_bytes,
                    });
                }
                entry_offsets.push(spans.len());
            }
        }
        WeightSlabSpec::Spans { entry_spans, .. } => {
            entry_offsets.reserve(entry_spans.len() + 1);
            entry_offsets.push(0);
            for (entry_index, mut item_spans) in entry_spans.into_iter().enumerate() {
                item_spans.sort_unstable_by_key(|span| span.destination_offset);
                let mut previous_end = 0usize;
                for span in item_spans {
                    let entry_bytes = cache.get_entry_bytes(span.entry_id)?;
                    let source_end =
                        span.source_offset
                            .checked_add(span.size_bytes)
                            .ok_or_else(|| {
                                LoaderError::InvalidArgument(format!(
                                    "WeightSlabs slab {slab_index} entry {entry_index} source span overflow"
                                ))
                            })?;
                    if source_end > entry_bytes {
                        return Err(LoaderError::InvalidArgument(format!(
                            "WeightSlabs slab {slab_index} entry {entry_index} source span [{}..{source_end}) exceeds EntryId {} bytes ({entry_bytes})",
                            span.source_offset, span.entry_id.0
                        )));
                    }
                    let destination_end = span
                        .destination_offset
                        .checked_add(span.size_bytes)
                        .ok_or_else(|| {
                            LoaderError::InvalidArgument(format!(
                                "WeightSlabs slab {slab_index} entry {entry_index} destination span overflow"
                            ))
                        })?;
                    if destination_end > slot_bytes {
                        return Err(LoaderError::InvalidArgument(format!(
                            "WeightSlabs slab {slab_index} entry {entry_index} span [{}..{destination_end}) exceeds slot_bytes ({slot_bytes})",
                            span.destination_offset
                        )));
                    }
                    if span.size_bytes == 0 {
                        continue;
                    }
                    if span.destination_offset < previous_end {
                        return Err(LoaderError::InvalidArgument(format!(
                            "WeightSlabs slab {slab_index} entry {entry_index} spans overlap at offset {} < {previous_end}",
                            span.destination_offset
                        )));
                    }
                    previous_end = destination_end;
                    spans.push(span);
                }
                entry_offsets.push(spans.len());
            }
        }
    }
    Ok(WeightSlab {
        entry_bytes: slot_bytes,
        spans,
        entry_offsets,
    })
}

/// Rust background worker over a `HostMailbox` `MappedHostBuffer` ring.
///
/// One `MailboxStager` pairs 1-to-1 with a single-stream `piper_kernels.cache.HostMailbox`.
pub struct MailboxStager {
    runtime: Arc<dyn GpuRuntime>,
    device_id: i32,
    ring_device_pointer: u64,
    closed: AtomicBool,
    simulation_sequence: AtomicI64,
    close_result: OnceLock<std::result::Result<(), String>>,
    shared: Arc<SharedState>,
}

impl MailboxStager {
    pub fn new(
        runtime: Arc<dyn GpuRuntime>,
        store: Option<Arc<HostStore>>,
        device_id: Option<i32>,
        config: MailboxConfig,
    ) -> Result<Self> {
        if let Some(ref host_store) = store
            && !std::ptr::addr_eq(Arc::as_ptr(host_store.runtime()), Arc::as_ptr(&runtime))
        {
            return Err(LoaderError::InvalidArgument(
                "MailboxStager HostStore uses a different GpuRuntime".into(),
            ));
        }
        if !(MAILBOX_MIN_SLOTS..=MAILBOX_MAX_SLOTS).contains(&config.num_slots) {
            return Err(LoaderError::InvalidArgument(format!(
                "num_slots ({}) must be in [{MAILBOX_MIN_SLOTS}, {MAILBOX_MAX_SLOTS}]",
                config.num_slots
            )));
        }
        if !(MAILBOX_MIN_ENTRIES..=MAILBOX_MAX_ENTRIES).contains(&config.max_entries)
            || !config.max_entries.is_power_of_two()
        {
            return Err(LoaderError::InvalidArgument(format!(
                "max_entries ({}) must be a power of two in [{MAILBOX_MIN_ENTRIES}, {MAILBOX_MAX_ENTRIES}]",
                config.max_entries
            )));
        }
        if !(1..=MAILBOX_MAX_SLABS).contains(&config.max_slabs) {
            return Err(LoaderError::InvalidArgument(format!(
                "max_slabs ({}) must be in [1, {MAILBOX_MAX_SLABS}]",
                config.max_slabs
            )));
        }
        if config.max_slab_bytes.is_empty() || config.max_slab_bytes.len() > config.max_slabs {
            return Err(LoaderError::InvalidArgument(format!(
                "max_slab_bytes length ({}) must be in [1, {}]",
                config.max_slab_bytes.len(),
                config.max_slabs
            )));
        }
        if config.max_bounce_entries == 0 || config.max_bounce_entries > config.max_entries {
            return Err(LoaderError::InvalidArgument(format!(
                "max_bounce_entries ({}) must be in [1, {}]",
                config.max_bounce_entries, config.max_entries
            )));
        }

        let device = match device_id {
            Some(device) if device < 0 => {
                return Err(LoaderError::InvalidArgument(format!(
                    "device_id must be >= 0, got {device}"
                )));
            }
            Some(device) => device,
            None => runtime.get_device()?,
        };
        let _device_guard = DeviceGuard::enter(runtime.as_ref(), device)?;

        let (
            offset_evict_entries,
            offset_promoted_flags,
            offset_source_pointers,
            offset_destination_pointers,
            slot_stride_bytes,
        ) = compute_mailbox_slot_layout(config.max_entries, config.max_slabs);
        let (offset_fault, ring_bytes) =
            compute_mailbox_ring_bytes(config.num_slots, slot_stride_bytes)
                .ok_or_else(|| LoaderError::InvalidArgument("ring size overflow".into()))?;
        let ring_buffer = MappedHostBuffer::allocate(Arc::clone(&runtime), ring_bytes)?;
        let ring_device_pointer = ring_buffer.get_device_pointer(device)? as u64;
        let ring_host_pointer = ring_buffer.host_pointer();

        let (bounce_fetch_buffer, bounce_fetch) = BounceLayout::allocate(
            &runtime,
            device,
            &config.max_slab_bytes,
            config.max_bounce_entries,
        )?;
        let (bounce_evict_buffer, bounce_evict) = if config.enable_evict {
            let (buffer, layout) = BounceLayout::allocate(
                &runtime,
                device,
                &config.max_slab_bytes,
                config.max_bounce_entries,
            )?;
            (Some(buffer), Some(layout))
        } else {
            (None, None)
        };
        drop(_device_guard);
        let buffers = Arc::new(MappedBuffers::new(
            ring_buffer,
            bounce_fetch_buffer,
            bounce_evict_buffer,
        ));
        let shared = Arc::new(SharedState {
            store,
            ring_host_pointer,
            num_slots: config.num_slots,
            max_entries: config.max_entries,
            max_slabs: config.max_slabs,
            offset_evict_entries,
            offset_promoted_flags,
            offset_source_pointers,
            offset_destination_pointers,
            slot_stride_bytes,
            offset_fault,
            bounce_fetch,
            bounce_evict,
            active: Mutex::new(Some(ActiveResources {
                worker: None,
                buffers,
                targets: Arc::from([]),
            })),
            phase: AtomicU8::new(WorkerPhase::Running as u8),
            lifecycle_lock: Mutex::new(()),
            lifecycle_cv: Condvar::new(),
            drain_waiters: AtomicUsize::new(0),
            completed_sequence: AtomicI64::new(0),
            latched_error: OnceLock::new(),
        });

        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("piper-mailbox".into())
            .spawn(move || run_worker_loop(worker_shared))
            .map_err(LoaderError::Io)?;
        if let Some(active) = shared.active.lock().as_mut() {
            active.worker = Some(worker);
        }

        Ok(Self {
            runtime,
            device_id: device,
            ring_device_pointer,
            closed: AtomicBool::new(false),
            simulation_sequence: AtomicI64::new(1),
            close_result: OnceLock::new(),
            shared,
        })
    }

    #[must_use]
    pub const fn ring_device_pointer(&self) -> u64 {
        self.ring_device_pointer
    }

    #[must_use]
    pub const fn device_id(&self) -> i32 {
        self.device_id
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Return the first latched worker or GPU mailbox fault error, if any (zero GPU syncs).
    pub fn validate_status(&self) -> Result<()> {
        let fault_word = self.shared.active.lock().as_ref().map_or(0, |_active| {
            // SAFETY: Holding `self.shared.active` while `Some` keeps the ring buffer live for
            // this load.
            unsafe { self.shared.get_fault_atomic() }.load(Ordering::Acquire)
        });
        self.shared.record_gpu_fault_word(fault_word);
        if let Some(message) = self.shared.latched_error.get() {
            return Err(LoaderError::State(format!(
                "MailboxStager error: {message}"
            )));
        }
        Ok(())
    }

    /// Synchronize the GPU device and wait for the background worker to finish post-`done_sequence`
    /// host cleanup (`finish_after_done` / `free_generation`) for every request issued so far.
    ///
    /// Step-boundary operation required before inspecting or mutating `HostStateMap` on the main
    /// thread (`StateCache.delete()`, `reset()`, `unload(preserve=True)`, and live `load()` resize).
    pub fn drain(&self) -> Result<()> {
        let buffers_keep = self
            .shared
            .active
            .lock()
            .as_ref()
            .map(|active| Arc::clone(&active.buffers));
        let Some(_buffers_keep) = buffers_keep else {
            return self.validate_status();
        };
        self.runtime.synchronize_device(self.device_id)?;
        let mut max_request: i64 = 0;
        for slot_index in 0..self.shared.num_slots {
            max_request = max_request.max(
                self.shared
                    .get_slot_view(slot_index)
                    .read_request_sequence(),
            );
        }
        if self.shared.completed_sequence.load(Ordering::Acquire) < max_request {
            struct DrainWaiterGuard<'a>(&'a AtomicUsize);
            impl Drop for DrainWaiterGuard<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            self.shared.drain_waiters.fetch_add(1, Ordering::SeqCst);
            let _waiter = DrainWaiterGuard(&self.shared.drain_waiters);
            let mut lock = self.shared.lifecycle_lock.lock();
            while self.shared.completed_sequence.load(Ordering::SeqCst) < max_request {
                // SAFETY: `_buffers_keep` keeps the ring buffer live for the duration of `drain()`.
                // Read raw fault word without calling `record_gpu_fault_if_set()` while holding
                // `lifecycle_lock` (`record_error` -> `set_phase` acquires `lifecycle_lock`);
                // `validate_status()` below decodes and latches the fault after unlocking.
                let has_fault =
                    unsafe { self.shared.get_fault_atomic() }.load(Ordering::Acquire) != 0;
                if has_fault
                    || self.shared.is_stopped()
                    || self.shared.latched_error.get().is_some()
                {
                    break;
                }
                self.shared
                    .lifecycle_cv
                    .wait_for(&mut lock, Duration::from_millis(1));
            }
        }
        self.validate_status()?;
        if self.shared.completed_sequence.load(Ordering::Acquire) < max_request {
            return Err(LoaderError::State(
                "MailboxStager closed before drain completed".into(),
            ));
        }
        Ok(())
    }

    /// Register a target under a fresh monotonic positive `tag` (`1, 2, ...`).
    pub fn register_target(&self, spec: MailboxTargetSpec) -> Result<i32> {
        if self.is_closed() {
            return Err(LoaderError::State("MailboxStager is closed".into()));
        }
        let kind = match spec {
            MailboxTargetSpec::WeightSlabs { slabs } => {
                let store = self.shared.store.as_deref().ok_or_else(|| {
                    LoaderError::InvalidArgument("WeightSlabs target requires a HostStore".into())
                })?;
                if slabs.is_empty()
                    || slabs.len() > self.shared.max_slabs
                    || slabs.len() > self.shared.bounce_fetch.slab_strides.len()
                {
                    return Err(LoaderError::InvalidArgument(
                        "WeightSlabs slab count must be in [1, max_slabs] and match bounce buffers"
                            .into(),
                    ));
                }
                let cache = store.cache().lock();
                let built = slabs
                    .into_iter()
                    .enumerate()
                    .map(|(slab_index, slab_spec)| {
                        build_weight_slab(
                            &cache,
                            slab_index,
                            slab_spec,
                            self.shared.bounce_fetch.slab_strides[slab_index],
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                drop(cache);
                TargetKind::WeightSlabs { slabs: built }
            }
            MailboxTargetSpec::RowTable {
                row_store,
                table_ids,
                field_row_bytes,
            } => {
                if table_ids.is_empty() || table_ids.len() > self.shared.bounce_fetch.max_entries {
                    return Err(LoaderError::InvalidArgument(format!(
                        "RowTable table_ids length ({}) must be in [1, {}]",
                        table_ids.len(),
                        self.shared.bounce_fetch.max_entries
                    )));
                }
                if field_row_bytes.is_empty() || field_row_bytes.len() > self.shared.max_slabs {
                    return Err(LoaderError::InvalidArgument(
                        "RowTable field count exceeds max_slabs".into(),
                    ));
                }
                for &table_id in &table_ids {
                    let (total_rows, actual) = row_store.get_table_layout(table_id)?;
                    if total_rows > i32::MAX as u64 {
                        return Err(LoaderError::InvalidArgument(format!(
                            "RowTable total_rows ({total_rows}) exceeds HostMailbox int32 index limit ({})",
                            i32::MAX
                        )));
                    }
                    if actual != field_row_bytes {
                        return Err(LoaderError::InvalidArgument(format!(
                            "RowTable field_row_bytes {field_row_bytes:?} != RowStore {actual:?}"
                        )));
                    }
                }
                let mut field_aligned_strides = Vec::with_capacity(field_row_bytes.len());
                for (slab_index, &row_bytes) in field_row_bytes.iter().enumerate() {
                    let aligned = align_up(row_bytes, 16).ok_or_else(|| {
                        LoaderError::InvalidArgument("RowTable row_bytes overflow".into())
                    })?;
                    if slab_index >= self.shared.bounce_fetch.slab_strides.len()
                        || aligned > self.shared.bounce_fetch.slab_strides[slab_index]
                    {
                        return Err(LoaderError::InvalidArgument(format!(
                            "RowTable field {slab_index} aligned row bytes ({aligned}) exceeds bounce buffer"
                        )));
                    }
                    field_aligned_strides.push(aligned);
                }
                TargetKind::RowTable {
                    row_store,
                    table_ids,
                    field_row_bytes,
                    field_aligned_strides,
                }
            }
            MailboxTargetSpec::ExclusiveState { state_map } => {
                if let Some(map_runtime) = state_map.runtime()
                    && !std::ptr::addr_eq(Arc::as_ptr(map_runtime), Arc::as_ptr(&self.runtime))
                {
                    return Err(LoaderError::InvalidArgument(
                        "ExclusiveState HostStateMap uses a different GpuRuntime".into(),
                    ));
                }
                if state_map.entry_bytes > self.shared.bounce_fetch.slab_strides[0] {
                    return Err(LoaderError::InvalidArgument(format!(
                        "ExclusiveState entry_bytes ({}) exceeds bounce buffer ({})",
                        state_map.entry_bytes, self.shared.bounce_fetch.slab_strides[0]
                    )));
                }
                TargetKind::ExclusiveState { state_map }
            }
        };
        let mut guard = self.shared.active.lock();
        let Some(active) = guard.as_mut().filter(|_| !self.is_closed()) else {
            return Err(LoaderError::State("MailboxStager is closed".into()));
        };
        if let Some(existing_index) = active
            .targets
            .iter()
            .position(|existing| existing.is_same_target(&kind))
        {
            return Ok((existing_index + 1) as i32);
        }
        let tag = i32::try_from(active.targets.len() + 1)
            .map_err(|_| LoaderError::State("MailboxStager tag counter overflow".into()))?;
        let mut next = Vec::with_capacity(active.targets.len() + 1);
        next.extend(active.targets.iter().cloned());
        next.push(Arc::new(kind));
        active.targets = Arc::from(next);
        Ok(tag)
    }

    /// Synchronize GPU device, stop the worker thread, and release all mapped host buffers
    /// (serialized across concurrent callers via `OnceLock`; idempotent once completed).
    ///
    /// Ordering invariant (run exactly once inside `close_result.get_or_init`):
    /// 1. `closed = true`, `abort = true` (unblocks any in-flight GPU doorbell with NACK).
    /// 2. `synchronize_device(device_id)` (ensures ZERO GPU kernels still touch buffers; panics
    ///    are caught and treated as synchronization failure so `OnceLock` never retries on a
    ///    partially torn-down stager and `Drop` never double-panics).
    /// 3. If synchronize failed, set `synchronize_failed = true` before `stop = true` so the
    ///    worker leaks any active `EntryReadLease`s and uncommitted direct-D2H slots instead of
    ///    releasing chunks under live GPU DMA.
    /// 4. `stop = true`, then take and join `worker`.
    /// 5. Latch any final GPU fault BEFORE taking `shared.active`, then drop mapped buffers and
    ///    targets (or intentionally leak them and `Arc<SharedState>` if `synchronize_device`
    ///    failed: leak-over-UAF).
    pub fn close(&self) -> Result<()> {
        match self.close_result.get_or_init(|| self.close_once()) {
            Ok(()) => Ok(()),
            Err(message) => Err(LoaderError::Gpu(message.clone())),
        }
    }

    fn close_once(&self) -> std::result::Result<(), String> {
        self.closed.store(true, Ordering::Release);
        self.shared.set_phase(WorkerPhase::Aborting);

        let synchronize_result = catch_unwind(AssertUnwindSafe(|| {
            self.runtime.synchronize_device(self.device_id)
        }))
        .unwrap_or_else(|payload| {
            let detail = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("non-string panic payload");
            Err(LoaderError::Gpu(format!(
                "synchronize_device panicked during close: {detail}"
            )))
        });
        let stop_phase = if synchronize_result.is_err() {
            WorkerPhase::StoppedLeaked
        } else {
            WorkerPhase::StoppedClean
        };
        self.shared.set_phase(stop_phase);
        let worker = self
            .shared
            .active
            .lock()
            .as_mut()
            .and_then(|active| active.worker.take());
        if let Some(handle) = worker {
            let _ = handle.join();
        }

        // Latch any final GPU fault before clearing `active` so concurrent `validate_status()`
        // has zero window between `active == None` and `latched_error` visibility.
        let taken = {
            let mut guard = self.shared.active.lock();
            if guard.is_some() {
                // SAFETY: Holding `guard` while `Some` keeps the ring buffer live for this load.
                unsafe {
                    self.shared.record_gpu_fault_if_set();
                }
            }
            guard.take()
        };

        if let Err(error) = synchronize_result {
            // Leak-over-UAF: GPU may still hold pointers to mapped host buffers, registered
            // targets, or `HostStore` mapped pinned chunks if `synchronize_device` failed.
            std::mem::forget((Arc::clone(&self.shared), taken));
            let message = match error {
                LoaderError::Gpu(message) => message,
                other => other.to_string(),
            };
            return Err(message);
        }
        Ok(())
    }
}

impl Drop for MailboxStager {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
