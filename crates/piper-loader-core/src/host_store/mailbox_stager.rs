//! Layer 3: Bidirectional `HostMailbox` background worker (`MailboxStager`) and
//! RAII-owned exclusive state map (`HostStateMap`).
//!
//! Replaces `{cuda,hip}LaunchHostFunc` across all four GPU consumers (`offload_slices`,
//! `offload_blocks`, `offload_tables`, and `StateCache`) using the 64-byte cacheline-aligned
//! `piper_kernels.cache.HostMailbox` binary wire protocol over [`MappedHostBuffer`]:
//!
//! - **Zero GPU API calls in the worker thread:** Structurally enforced — the worker thread
//!   never receives `&dyn GpuRuntime`, only `Arc<HostStore>`'s `RamCache` + `DirectFileReader`,
//!   `RowStore`, and raw `MappedHostBuffer` host/device pointers.
//! - **Zero-copy mapped pinned fast path:** When `HostStore` pinned slabs expose verified UVA
//!   mapped pointers (CUDA), `src_ptrs` and `dst_ptrs` point directly into `HostStore` pinned
//!   slabs with `EntryReadPin` / reserved-write pins held until `done_seq`.
//! - **Coherent bounce fallback:** Pageable RAM hits, NVMe misses, `RowStore` gathers, and
//!   non-mapped drivers (HIP / WDDM fallback) stage through pre-allocated `MappedHostBuffer`
//!   bounce slots (128B base / 64B stride alignment satisfying 128-bit `vec16` kernels).
//! - **Exclusive `StateCache` 1× RAM ordering:** On `done_seq`, releases `EntryReadPin`s and
//!   deletes `promoted_mask == 1` entries from `HostStore` BEFORE inserting evicted victims.
//! - **Deadlock-free abort & leak-over-UAF teardown:** `close()` sets `abort = true` (worker
//!   immediately NACKs any in-flight `req_seq` with `status = -1` without waiting for
//!   `done_seq`), calls `runtime.device_synchronize(device_id)` so all GPU traffic finishes,
//!   then sets `stop = true` and joins the worker before releasing `MappedHostBuffer`s. If
//!   `device_synchronize` fails, mapped buffers are intentionally leaked rather than UAF'd.

mod sim;
mod state_map;
#[cfg(test)]
mod tests;
mod wire;
mod worker;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::thread::{self, JoinHandle};

use parking_lot::Mutex;

pub use self::state_map::HostStateMap;
use self::wire::{BounceRegion, align_up};
pub use self::wire::{
    MAILBOX_ALIGNMENT, MAILBOX_MAX_ITEMS, MAILBOX_MAX_SLABS, MAILBOX_MAX_SLOTS, MAILBOX_MIN_ITEMS,
    MAILBOX_MIN_SLOTS, MAILBOX_OFF_ACK_SEQ, MAILBOX_OFF_DONE_SEQ, MAILBOX_OFF_FETCH_ITEMS,
    MAILBOX_OFF_FLAGS, MAILBOX_OFF_FREE_GEN, MAILBOX_OFF_NUM_EVICT, MAILBOX_OFF_NUM_FETCH,
    MAILBOX_OFF_NUM_SLABS, MAILBOX_OFF_PROMOTED_MASK, MAILBOX_OFF_REQ_SEQ, MAILBOX_OFF_STATUS,
    MAILBOX_OFF_TAG, mailbox_slot_layout,
};
use self::worker::{DONE_SLEEP, SPIN_DONE_ITERS, SharedState, TargetKind, worker_loop};
use super::{EntryId, HostStore};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime, MappedHostBuffer};
use crate::row_store::RowStore;

/// Configuration for creating a [`MailboxStager`].
#[derive(Debug, Clone)]
pub struct MailboxConfig {
    pub num_slots: usize,
    pub max_items: usize,
    pub max_slabs: usize,
    /// Per-slab maximum slot byte size for bounce buffer sizing (length `1..=max_slabs`).
    pub slab_max_bytes: Vec<usize>,
    /// Maximum items needing bounce slots in a single doorbell (`1..=max_items`).
    pub max_bounce_items: usize,
    /// Whether to allocate a coherent D2H bounce buffer for evictions (`StateCache`).
    pub enable_evict: bool,
}

/// Target descriptor registered under an integer `tag` on a [`MailboxStager`].
pub enum MailboxTargetSpec {
    /// `offload_slices`: 1..=16 slabs, per-slab `Vec<EntryId>` indexed by `item_id`.
    IndexedWeights {
        slab_entry_ids: Vec<Vec<EntryId>>,
        slab_slot_bytes: Vec<usize>,
    },
    /// `offload_blocks` / adapters: 1 slab of `chunk_bytes`, `fetch_items[i]` indexes
    /// `(entry_id, src_offset, len)` placed at byte 0 of the chunk (tail zero-filled).
    ChunkedBatch {
        chunk_bytes: usize,
        chunks: Vec<(EntryId, usize, usize)>,
    },
    /// `offload_tables`: 1..=16 fields of a `RowStore` table, `fetch_items[i]` is `dim=0` row ID.
    RowTable {
        row_store: Arc<RowStore>,
        table_id: usize,
        field_row_bytes: Vec<usize>,
    },
    /// `StateCache` exclusive VRAM <-> `HostStore` table (1 packed slab).
    ExclusiveState { state_map: Arc<HostStateMap> },
}

enum CloseState {
    Open,
    ClosedOk,
    ClosedErr(String),
}

struct StagerInner {
    close_state: CloseState,
    worker: Option<JoinHandle<()>>,
    ring_buf: Option<Arc<MappedHostBuffer>>,
    bounce_fetch_buf: Option<Arc<MappedHostBuffer>>,
    bounce_evict_buf: Option<Arc<MappedHostBuffer>>,
    next_tag: i32,
    sim_seq: i64,
}

impl StagerInner {
    fn is_open(&self) -> bool {
        matches!(self.close_state, CloseState::Open)
    }
}

/// Rust background worker over a `HostMailbox` `MappedHostBuffer` ring.
///
/// One `MailboxStager` pairs 1-to-1 with a single-stream `piper_kernels.cache.HostMailbox`.
pub struct MailboxStager {
    runtime: Arc<dyn GpuRuntime>,
    device_id: i32,
    ring_device_ptr: u64,
    closed: AtomicBool,
    shared: Arc<SharedState>,
    inner: Mutex<StagerInner>,
}

impl MailboxStager {
    pub fn new(store: Arc<HostStore>, device_id: Option<i32>, cfg: MailboxConfig) -> Result<Self> {
        if !(MAILBOX_MIN_SLOTS..=MAILBOX_MAX_SLOTS).contains(&cfg.num_slots) {
            return Err(LoaderError::InvalidArgument(format!(
                "num_slots ({}) must be in [{MAILBOX_MIN_SLOTS}, {MAILBOX_MAX_SLOTS}]",
                cfg.num_slots
            )));
        }
        if !(MAILBOX_MIN_ITEMS..=MAILBOX_MAX_ITEMS).contains(&cfg.max_items)
            || !cfg.max_items.is_power_of_two()
        {
            return Err(LoaderError::InvalidArgument(format!(
                "max_items ({}) must be a power of two in [{MAILBOX_MIN_ITEMS}, {MAILBOX_MAX_ITEMS}]",
                cfg.max_items
            )));
        }
        if !(1..=MAILBOX_MAX_SLABS).contains(&cfg.max_slabs) {
            return Err(LoaderError::InvalidArgument(format!(
                "max_slabs ({}) must be in [1, {MAILBOX_MAX_SLABS}]",
                cfg.max_slabs
            )));
        }
        if cfg.slab_max_bytes.is_empty() || cfg.slab_max_bytes.len() > cfg.max_slabs {
            return Err(LoaderError::InvalidArgument(format!(
                "slab_max_bytes length ({}) must be in [1, {}]",
                cfg.slab_max_bytes.len(),
                cfg.max_slabs
            )));
        }
        if cfg.max_bounce_items == 0 || cfg.max_bounce_items > cfg.max_items {
            return Err(LoaderError::InvalidArgument(format!(
                "max_bounce_items ({}) must be in [1, {}]",
                cfg.max_bounce_items, cfg.max_items
            )));
        }

        let runtime = Arc::clone(store.runtime());
        let dev = match device_id {
            Some(d) if d < 0 => {
                return Err(LoaderError::InvalidArgument(format!(
                    "device_id must be >= 0, got {d}"
                )));
            }
            Some(d) => d,
            None => runtime.get_device()?,
        };
        let _dev_guard = DeviceGuard::enter(runtime.as_ref(), dev)?;

        let (off_evict_items, off_src_ptrs, off_dst_ptrs, slot_stride_bytes) =
            mailbox_slot_layout(cfg.max_items, cfg.max_slabs);
        let ring_bytes = slot_stride_bytes
            .checked_mul(cfg.num_slots)
            .ok_or_else(|| LoaderError::InvalidArgument("ring size overflow".into()))?;
        let ring_buf = MappedHostBuffer::alloc(Arc::clone(&runtime), ring_bytes)?;
        let ring_device_ptr = ring_buf.device_pointer(dev)? as u64;
        let ring_host_ptr = ring_buf.host_ptr();

        let (bounce_fetch_buf, bounce_fetch) =
            BounceRegion::allocate(&runtime, dev, &cfg.slab_max_bytes, cfg.max_bounce_items)?;
        let (bounce_evict_buf, bounce_evict) = if cfg.enable_evict {
            let (b, r) =
                BounceRegion::allocate(&runtime, dev, &cfg.slab_max_bytes, cfg.max_bounce_items)?;
            (Some(b), Some(r))
        } else {
            (None, None)
        };
        let shared = Arc::new(SharedState {
            store,
            ring_host_ptr,
            num_slots: cfg.num_slots,
            max_items: cfg.max_items,
            max_slabs: cfg.max_slabs,
            off_evict_items,
            off_src_ptrs,
            off_dst_ptrs,
            slot_stride_bytes,
            bounce_fetch,
            bounce_evict,
            targets: Mutex::new(HashMap::new()),
            abort: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            sync_failed: AtomicBool::new(false),
            completed_seq: AtomicI64::new(0),
            latched_error: Mutex::new(None),
        });

        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("piper-mailbox".into())
            .spawn(move || worker_loop(worker_shared))
            .map_err(LoaderError::Io)?;
        drop(_dev_guard);

        Ok(Self {
            runtime,
            device_id: dev,
            ring_device_ptr,
            closed: AtomicBool::new(false),
            shared,
            inner: Mutex::new(StagerInner {
                close_state: CloseState::Open,
                worker: Some(worker),
                ring_buf: Some(Arc::new(ring_buf)),
                bounce_fetch_buf: Some(Arc::new(bounce_fetch_buf)),
                bounce_evict_buf: bounce_evict_buf.map(Arc::new),
                next_tag: 1,
                sim_seq: 1,
            }),
        })
    }

    #[must_use]
    pub const fn ring_device_ptr(&self) -> u64 {
        self.ring_device_ptr
    }

    #[must_use]
    pub const fn device_id(&self) -> i32 {
        self.device_id
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Return the first latched worker error, if any.
    pub fn check_error(&self) -> Result<()> {
        if let Some(msg) = self.shared.latched_error.lock().as_ref() {
            return Err(LoaderError::State(format!("MailboxStager error: {msg}")));
        }
        Ok(())
    }

    /// Synchronize the GPU device and wait for the background worker to finish post-`done_seq`
    /// host cleanup (`finish_after_done` / `free_gen`) for every request issued so far.
    ///
    /// Step-boundary operation required before inspecting or mutating `HostStateMap` on the main
    /// thread (`StateCache.delete()`, `reset()`, `unload(preserve=True)`, and live `load()` resize).
    pub fn drain(&self) -> Result<()> {
        let ring_keep = {
            let inner = self.inner.lock();
            if !inner.is_open() {
                return self.check_error();
            }
            inner.ring_buf.as_ref().map(Arc::clone)
        };
        let Some(_ring_keep) = ring_keep else {
            return self.check_error();
        };
        self.runtime.device_synchronize(self.device_id)?;
        let mut max_req: i64 = 0;
        for slot_idx in 0..self.shared.num_slots {
            max_req = max_req.max(self.shared.slot_view(slot_idx).read_req_seq());
        }
        let mut spins: u32 = 0;
        while self.shared.completed_seq.load(Ordering::Acquire) < max_req {
            if self.shared.abort.load(Ordering::Acquire) || self.shared.stop.load(Ordering::Acquire)
            {
                break;
            }
            if spins < SPIN_DONE_ITERS {
                spins += 1;
                std::hint::spin_loop();
            } else {
                thread::sleep(DONE_SLEEP);
            }
        }
        self.check_error()
    }

    /// Register a target under a fresh monotonic positive `tag` (`1, 2, ...`).
    pub fn register_target(&self, spec: MailboxTargetSpec) -> Result<i32> {
        let mut inner = self.inner.lock();
        if !inner.is_open() {
            return Err(LoaderError::State("MailboxStager is closed".into()));
        }
        let kind = match spec {
            MailboxTargetSpec::IndexedWeights {
                slab_entry_ids,
                slab_slot_bytes,
            } => {
                if slab_entry_ids.is_empty()
                    || slab_entry_ids.len() != slab_slot_bytes.len()
                    || slab_entry_ids.len() > self.shared.max_slabs
                {
                    return Err(LoaderError::InvalidArgument(
                        "IndexedWeights slabs mismatch or exceed max_slabs".into(),
                    ));
                }
                for (s, &sb) in slab_slot_bytes.iter().enumerate() {
                    if sb == 0 || !sb.is_multiple_of(4) {
                        return Err(LoaderError::InvalidArgument(format!(
                            "IndexedWeights slab {s} slot_bytes ({sb}) must be a positive multiple of 4"
                        )));
                    }
                    if s >= self.shared.bounce_fetch.slab_strides.len()
                        || sb > self.shared.bounce_fetch.slab_strides[s]
                    {
                        return Err(LoaderError::InvalidArgument(format!(
                            "IndexedWeights slab {s} slot_bytes ({sb}) exceeds bounce buffer"
                        )));
                    }
                }
                TargetKind::IndexedWeights {
                    slab_entry_ids,
                    slab_slot_bytes,
                }
            }
            MailboxTargetSpec::ChunkedBatch {
                chunk_bytes,
                chunks,
            } => {
                if chunk_bytes == 0 || !chunk_bytes.is_multiple_of(4) {
                    return Err(LoaderError::InvalidArgument(format!(
                        "ChunkedBatch chunk_bytes ({chunk_bytes}) must be a positive multiple of 4"
                    )));
                }
                if chunk_bytes > self.shared.bounce_fetch.slab_strides[0] {
                    return Err(LoaderError::InvalidArgument(format!(
                        "ChunkedBatch chunk_bytes ({chunk_bytes}) exceeds bounce buffer ({})",
                        self.shared.bounce_fetch.slab_strides[0]
                    )));
                }
                TargetKind::ChunkedBatch {
                    chunk_bytes,
                    chunks,
                }
            }
            MailboxTargetSpec::RowTable {
                row_store,
                table_id,
                field_row_bytes,
            } => {
                let (total_rows, actual) = row_store.table_layout(table_id)?;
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
                if field_row_bytes.is_empty() || field_row_bytes.len() > self.shared.max_slabs {
                    return Err(LoaderError::InvalidArgument(
                        "RowTable field count exceeds max_slabs".into(),
                    ));
                }
                let mut field_aligned_strides = Vec::with_capacity(field_row_bytes.len());
                for (s, &rb) in field_row_bytes.iter().enumerate() {
                    let aligned = align_up(rb, 16).ok_or_else(|| {
                        LoaderError::InvalidArgument("RowTable row_bytes overflow".into())
                    })?;
                    if s >= self.shared.bounce_fetch.slab_strides.len()
                        || aligned > self.shared.bounce_fetch.slab_strides[s]
                    {
                        return Err(LoaderError::InvalidArgument(format!(
                            "RowTable field {s} aligned row bytes ({aligned}) exceeds bounce buffer"
                        )));
                    }
                    field_aligned_strides.push(aligned);
                }
                TargetKind::RowTable {
                    row_store,
                    table_id,
                    field_row_bytes,
                    field_aligned_strides,
                }
            }
            MailboxTargetSpec::ExclusiveState { state_map } => {
                if !Arc::ptr_eq(&state_map.store, &self.shared.store) {
                    return Err(LoaderError::InvalidArgument(
                        "HostStateMap belongs to a different HostStore".into(),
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
        let tag = inner.next_tag;
        inner.next_tag = inner
            .next_tag
            .checked_add(1)
            .ok_or_else(|| LoaderError::State("MailboxStager tag counter overflow".into()))?;
        self.shared.targets.lock().insert(tag, Arc::new(kind));
        Ok(tag)
    }

    /// Synchronize GPU device, stop the worker thread, and release all mapped host buffers
    /// (serialized across concurrent callers; idempotent once completed).
    ///
    /// Ordering invariant (held under `self.inner`; worker thread only accesses `self.shared`):
    /// 1. `closed = true`, `abort = true` (unblocks any in-flight GPU doorbell with NACK).
    /// 2. `device_synchronize(device_id)` (ensures ZERO GPU kernels still touch buffers).
    /// 3. If sync failed, set `sync_failed = true` before `stop = true` so the worker leaks
    ///    any active `EntryReadPin` / direct-D2H reservation instead of releasing slabs under
    ///    live GPU DMA.
    /// 4. `stop = true` + `worker.join()`.
    /// 5. Drop mapped buffers (or intentionally leak mapped buffers and `Arc<SharedState>` and
    ///    latch `ClosedErr` if `device_synchronize` failed: leak-over-UAF).
    pub fn close(&self) -> Result<()> {
        let mut inner = self.inner.lock();
        match &inner.close_state {
            CloseState::ClosedOk => return Ok(()),
            CloseState::ClosedErr(msg) => return Err(LoaderError::Gpu(msg.clone())),
            CloseState::Open => {}
        }
        self.closed.store(true, Ordering::Release);
        self.shared.abort.store(true, Ordering::Release);
        let worker = inner.worker.take();
        let ring_buf = inner.ring_buf.take();
        let bounce_fetch_buf = inner.bounce_fetch_buf.take();
        let bounce_evict_buf = inner.bounce_evict_buf.take();

        let sync_res = self.runtime.device_synchronize(self.device_id);
        if sync_res.is_err() {
            self.shared.sync_failed.store(true, Ordering::Release);
        }

        self.shared.stop.store(true, Ordering::Release);
        if let Some(handle) = worker {
            let _ = handle.join();
        }

        if let Err(err) = sync_res {
            inner.close_state = CloseState::ClosedErr(err.to_string());
            // Leak-over-UAF: GPU may still hold pointers to mapped host buffers, registered
            // targets, or `HostStore` mapped pinned slabs if `device_synchronize` failed.
            std::mem::forget((
                Arc::clone(&self.shared),
                ring_buf,
                bounce_fetch_buf,
                bounce_evict_buf,
            ));
            return Err(err);
        }
        self.shared.targets.lock().clear();
        inner.close_state = CloseState::ClosedOk;
        Ok(())
    }
}

impl Drop for MailboxStager {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
