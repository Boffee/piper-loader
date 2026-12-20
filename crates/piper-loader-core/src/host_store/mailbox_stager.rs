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
    /// thread (`StateCache.reset()`, `unload(preserve=True)`, and live `load()` resize).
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

#[cfg(test)]
mod tests {
    use super::super::ram_cache::EntryReadPin;
    use super::*;
    use crate::gpu_ffi::{FakeGpuRuntime, StreamHandle};
    use crate::host_store::{EntryBacking, HostStoreConfig};

    fn make_store(pinned: usize, pageable: usize) -> (Arc<FakeGpuRuntime>, Arc<HostStore>) {
        let rt = Arc::new(FakeGpuRuntime::new());
        let cfg = HostStoreConfig {
            max_pinned_bytes: pinned,
            max_pageable_bytes: pageable,
            chunk_bytes: 64 * 1024,
            num_io_buffers: 2,
            io_buffer_bytes: 16 * 1024,
            direct_io: false,
        };
        let store = Arc::new(HostStore::new(rt.clone(), cfg).unwrap());
        (rt, store)
    }

    #[test]
    fn mailbox_indexed_weights_zero_copy_and_bounce_fallback() {
        let (rt, store) = make_store(64 * 1024, 64 * 1024);
        let p0 = vec![0xA1u8; 4096];
        let p1 = vec![0xB2u8; 4096];
        let id0 = store
            .register_entry(EntryBacking::Memory(Arc::new(p0.clone())))
            .unwrap();
        let id1 = store
            .register_entry(EntryBacking::Memory(Arc::new(p1.clone())))
            .unwrap();
        store.reserve_pinned_for(&[id0, id1]);

        let stager = MailboxStager::new(
            Arc::clone(&store),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: false,
            },
        )
        .unwrap();
        let tag = stager
            .register_target(MailboxTargetSpec::IndexedWeights {
                slab_entry_ids: vec![vec![id0, id1]],
                slab_slot_bytes: vec![4096],
            })
            .unwrap();

        let mut dst0 = vec![0u8; 4096];
        let mut dst1 = vec![0u8; 4096];
        // SAFETY: `dst0` and `dst1` are live writable 4096-byte CPU buffers on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    tag,
                    &[0, 1],
                    &[],
                    [0; 4],
                    &[4096],
                    &[vec![dst0.as_mut_ptr() as usize, dst1.as_mut_ptr() as usize]],
                    &[],
                )
                .unwrap();
        }
        assert_eq!(dst0, p0);
        assert_eq!(dst1, p1);
        assert_eq!(store.stats().num_pinned_entries, 2);

        dst0.fill(0);
        dst1.fill(0);
        // SAFETY: `dst1` and `dst0` are live writable 4096-byte CPU buffers on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    tag,
                    &[1, -1, 0],
                    &[],
                    [0; 4],
                    &[4096],
                    &[vec![
                        dst1.as_mut_ptr() as usize,
                        0,
                        dst0.as_mut_ptr() as usize,
                    ]],
                    &[],
                )
                .unwrap();
        }
        assert_eq!(dst0, p0);
        assert_eq!(dst1, p1);
        assert_eq!(store.stats().pinned_hits, 2);

        rt.set_fail_host_register_mapped(true);
        let store2 = Arc::new(
            HostStore::new(
                rt.clone(),
                HostStoreConfig {
                    max_pinned_bytes: 64 * 1024,
                    max_pageable_bytes: 64 * 1024,
                    chunk_bytes: 64 * 1024,
                    num_io_buffers: 2,
                    io_buffer_bytes: 16 * 1024,
                    direct_io: false,
                },
            )
            .unwrap(),
        );
        let id2 = store2
            .register_entry(EntryBacking::Memory(Arc::new(p0.clone())))
            .unwrap();
        store2.reserve_pinned_for(&[id2]);
        let stager2 = MailboxStager::new(
            Arc::clone(&store2),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: false,
            },
        )
        .unwrap();
        let tag2 = stager2
            .register_target(MailboxTargetSpec::IndexedWeights {
                slab_entry_ids: vec![vec![id2]],
                slab_slot_bytes: vec![4096],
            })
            .unwrap();
        dst0.fill(0);
        // SAFETY: `dst0` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
        unsafe {
            stager2
                .simulate_gpu_exchange(
                    tag2,
                    &[0],
                    &[],
                    [0; 4],
                    &[4096],
                    &[vec![dst0.as_mut_ptr() as usize]],
                    &[],
                )
                .unwrap();
        }
        assert_eq!(dst0, p0);
        stager2.close().unwrap();
        stager.close().unwrap();
    }

    #[test]
    fn mailbox_exclusive_state_promoted_mask_and_1x_swap_ordering() {
        let (rt, store) = make_store(8192, 0);
        rt.set_fail_host_register_mapped(true);

        let state_map = Arc::new(HostStateMap::new(Arc::clone(&store), 8, 4096).unwrap());
        state_map.set_pinned_reservation(2);
        let v0 = vec![0x10u8; 4096];
        let v1 = vec![0x20u8; 4096];
        let v2 = vec![0x30u8; 4096];
        state_map.put_bytes(0, &v0, false).unwrap();
        state_map.put_bytes(1, &v1, false).unwrap();
        assert_eq!(state_map.ram_bytes(), 8192);
        assert_eq!(store.stats().num_state_entries, 2);

        let stager = MailboxStager::new(
            Arc::clone(&store),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: true,
            },
        )
        .unwrap();
        let tag = stager
            .register_target(MailboxTargetSpec::ExclusiveState {
                state_map: Arc::clone(&state_map),
            })
            .unwrap();

        let mut dst = vec![0u8; 4096];
        // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    tag,
                    &[1],
                    &[],
                    [0, 0, 0, 0],
                    &[4096],
                    &[vec![dst.as_mut_ptr() as usize]],
                    &[],
                )
                .unwrap();
        }
        assert_eq!(dst, v1);
        assert_eq!(state_map.num_entries(), 2);

        dst.fill(0);
        // SAFETY: `dst` and `v2` are live 4096-byte CPU buffers on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    tag,
                    &[0],
                    &[2],
                    [1, 0, 0, 0],
                    &[4096],
                    &[vec![dst.as_mut_ptr() as usize]],
                    &[vec![v2.as_ptr() as usize]],
                )
                .unwrap();
        }
        assert_eq!(dst, v0);
        assert_eq!(state_map.num_entries(), 2);
        assert_eq!(state_map.live_item_ids(), vec![1, 2]);
        let mut check2 = vec![0u8; 4096];
        assert!(state_map.read_bytes_into(2, &mut check2).unwrap());
        assert_eq!(check2, v2);
        state_map.delete_items(&[2]);
        assert_eq!(state_map.num_entries(), 1);

        stager.close().unwrap();
        drop(state_map);
        assert_eq!(store.stats().num_state_entries, 0);
        assert_eq!(store.stats().state_used_bytes, 0);
    }

    #[test]
    fn mailbox_exclusive_state_direct_mapped_d2h_and_chunked_batch() {
        let (_rt, store) = make_store(64 * 1024, 0);
        let state_map = Arc::new(HostStateMap::new(Arc::clone(&store), 8, 4096).unwrap());
        state_map.set_pinned_reservation(4);
        let stager = MailboxStager::new(
            Arc::clone(&store),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: true,
            },
        )
        .unwrap();

        let state_tag = stager
            .register_target(MailboxTargetSpec::ExclusiveState {
                state_map: Arc::clone(&state_map),
            })
            .unwrap();
        let v3 = vec![0x77u8; 4096];
        // SAFETY: `v3` is a live readable 4096-byte CPU buffer on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    state_tag,
                    &[],
                    &[3],
                    [0; 4],
                    &[4096],
                    &[],
                    &[vec![v3.as_ptr() as usize]],
                )
                .unwrap();
        }
        assert_eq!(state_map.num_entries(), 1);
        assert_eq!(store.stats().num_pinned_entries, 1);

        let mut dst = vec![0u8; 4096];
        // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    state_tag,
                    &[3],
                    &[],
                    [1, 0, 0, 0],
                    &[4096],
                    &[vec![dst.as_mut_ptr() as usize]],
                    &[],
                )
                .unwrap();
        }
        assert_eq!(dst, v3);
        assert_eq!(state_map.num_entries(), 0);
        assert_eq!(store.stats().pinned_hits, 1);

        let big = vec![0x5Au8; 6000];
        let big_id = store
            .register_entry(EntryBacking::Memory(Arc::new(big.clone())))
            .unwrap();
        let batch_tag = stager
            .register_target(MailboxTargetSpec::ChunkedBatch {
                chunk_bytes: 4096,
                chunks: vec![(big_id, 0, 4096), (big_id, 4096, 1904)],
            })
            .unwrap();
        let mut c0 = vec![0xFFu8; 4096];
        let mut c1 = vec![0xFFu8; 4096];
        // SAFETY: `c0` and `c1` are live writable 4096-byte CPU buffers on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    batch_tag,
                    &[0, 1],
                    &[],
                    [0; 4],
                    &[4096],
                    &[vec![c0.as_mut_ptr() as usize, c1.as_mut_ptr() as usize]],
                    &[],
                )
                .unwrap();
        }
        assert_eq!(c0, big[..4096]);
        assert_eq!(&c1[..1904], &big[4096..]);
        assert!(c1[1904..].iter().all(|&b| b == 0));

        stager.close().unwrap();
    }

    #[test]
    fn mailbox_nack_error_does_not_hang_and_latches() {
        let (_rt, store) = make_store(64 * 1024, 0);
        let stager = MailboxStager::new(
            Arc::clone(&store),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: false,
            },
        )
        .unwrap();

        let mut dst = vec![0u8; 4096];
        // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
        let err = unsafe {
            stager.simulate_gpu_exchange(
                999,
                &[0],
                &[],
                [0; 4],
                &[4096],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
        };
        assert!(err.is_err());
        assert!(stager.check_error().is_err());

        // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
        let err2 = unsafe {
            stager.simulate_gpu_exchange(
                999,
                &[0],
                &[],
                [0; 4],
                &[4096],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
        };
        assert!(err2.is_err());
        stager.close().unwrap();
    }

    #[test]
    fn mailbox_drain_bounds_and_non_idle_state_delete() {
        let (_rt, store) = make_store(64 * 1024, 0);
        let state_map = Arc::new(HostStateMap::new(Arc::clone(&store), 4, 4096).unwrap());
        let stager = MailboxStager::new(
            Arc::clone(&store),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: true,
            },
        )
        .unwrap();
        let tag = stager
            .register_target(MailboxTargetSpec::ExclusiveState {
                state_map: Arc::clone(&state_map),
            })
            .unwrap();

        let mut dst = vec![0u8; 4096];
        // SAFETY: Validation rejects before any pointer dereference.
        let bad_size = unsafe {
            stager.simulate_gpu_exchange(
                tag,
                &[0],
                &[],
                [0; 4],
                &[8192],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
        };
        assert!(bad_size.is_err());
        // SAFETY: Validation rejects before any pointer dereference.
        let bad_ptrs = unsafe {
            stager.simulate_gpu_exchange(tag, &[0, 1], &[], [0; 4], &[4096], &[vec![0]], &[])
        };
        assert!(bad_ptrs.is_err());
        assert!(stager.check_error().is_ok());

        let payload = vec![0x3Cu8; 4096];
        assert!(state_map.put_bytes(0, &payload, false).unwrap());
        assert!(!state_map.put_bytes(0, &payload, false).unwrap());
        // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    tag,
                    &[0],
                    &[],
                    [1, 0, 0, 0],
                    &[4096],
                    &[vec![dst.as_mut_ptr() as usize]],
                    &[],
                )
                .unwrap();
        }
        assert_eq!(dst, payload);
        stager.drain().unwrap();
        assert_eq!(state_map.num_entries(), 0);
        stager.close().unwrap();

        let eid = store.insert_state(&payload, false).unwrap();
        {
            let _pin;
            {
                let mut guard = store.cache().lock();
                _pin = EntryReadPin::acquire(store.cache(), &mut guard, eid);
                assert!(guard.delete_state_no_gpu_api(eid));
            }
            assert_eq!(store.stats().num_state_entries, 0);
            assert_eq!(store.stats().state_used_bytes, 0);
        }
        store.clear_idle().unwrap();
        assert_eq!(store.stats().pinned_used_bytes, 0);
    }

    #[test]
    fn mailbox_multi_state_maps_linux_zero_pageable_reserve_cumulatively() {
        let (_rt, store) = make_store(64 * 1024, 0);
        let map1 = Arc::new(HostStateMap::new(Arc::clone(&store), 2, 4096).unwrap());
        let map2 = Arc::new(HostStateMap::new(Arc::clone(&store), 2, 4096).unwrap());
        map1.set_pinned_reservation(2);
        map2.set_pinned_reservation(2);
        assert_eq!(store.stats().pinned_reserved_bytes, 4 * 4096);

        // `clear_idle()` must not drop pre-reserved empty slabs while maps hold live reservations.
        store.clear_idle().unwrap();
        assert_eq!(store.stats().pinned_reserved_bytes, 4 * 4096);

        let stager = MailboxStager::new(
            Arc::clone(&store),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: true,
            },
        )
        .unwrap();
        let tag1 = stager
            .register_target(MailboxTargetSpec::ExclusiveState {
                state_map: Arc::clone(&map1),
            })
            .unwrap();
        let tag2 = stager
            .register_target(MailboxTargetSpec::ExclusiveState {
                state_map: Arc::clone(&map2),
            })
            .unwrap();

        let p1 = vec![0x11u8; 4096];
        let p2 = vec![0x22u8; 4096];
        // SAFETY: `p1` and `p2` are live 4096-byte CPU buffers on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    tag1,
                    &[],
                    &[0, 1],
                    [0; 4],
                    &[4096],
                    &[],
                    &[vec![p1.as_ptr() as usize, p2.as_ptr() as usize]],
                )
                .unwrap();
            stager
                .simulate_gpu_exchange(
                    tag2,
                    &[],
                    &[0, 1],
                    [0; 4],
                    &[4096],
                    &[],
                    &[vec![p1.as_ptr() as usize, p2.as_ptr() as usize]],
                )
                .unwrap();
        }
        assert_eq!(map1.num_entries(), 2);
        assert_eq!(map2.num_entries(), 2);
        stager.close().unwrap();

        // Dropping both maps releases both state entries and pinned reservations cleanly.
        drop(map1);
        drop(map2);
        store.clear_idle().unwrap();
        assert_eq!(store.stats().num_state_entries, 0);
        assert_eq!(store.stats().pinned_reserved_bytes, 0);
    }

    #[test]
    fn mailbox_chunked_batch_mapped_counts_single_access_and_recycled_tail_is_zero() {
        let (_rt, store) = make_store(32 * 1024, 0);
        // 1. Multi-chunk mapped pinned weight must only record ONE access (at src_off == 0),
        //    not N_chunks * entry_len decay bytes.
        let big = vec![0x42u8; 4 * 4096];
        let big_id = store
            .register_entry(EntryBacking::Memory(Arc::new(big.clone())))
            .unwrap();
        let mut scratch = vec![0u8; 4 * 4096];
        // SAFETY: `scratch` is a live writable buffer matching `big_id`.
        unsafe {
            store
                .transfer_batch_to_gpu(
                    &[big_id],
                    &[scratch.as_mut_ptr() as usize],
                    StreamHandle(1),
                    Some(0),
                )
                .unwrap();
        }
        store.sync_ticket(Some(0), 1).unwrap();
        let hits_before = store.stats().pinned_hits;

        let stager = MailboxStager::new(
            Arc::clone(&store),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: false,
            },
        )
        .unwrap();
        let tag = stager
            .register_target(MailboxTargetSpec::ChunkedBatch {
                chunk_bytes: 4096,
                chunks: (0..4).map(|c| (big_id, c * 4096, 4096)).collect(),
            })
            .unwrap();
        let mut out = vec![0u8; 4 * 4096];
        let ptrs: Vec<usize> = (0..4)
            .map(|c| out.as_mut_ptr() as usize + c * 4096)
            .collect();
        // SAFETY: `ptrs` point into disjoint 4096-byte chunks of `out`.
        unsafe {
            stager
                .simulate_gpu_exchange(tag, &[0, 1, 2, 3], &[], [0; 4], &[4096], &[ptrs], &[])
                .unwrap();
        }
        assert_eq!(out, big);
        assert_eq!(store.stats().pinned_hits, hits_before + 1);

        // 2. Recycled 4 KiB mapped span reused for a 1024-byte weight must zero-fill [1024..4096).
        let (_rt2, store2) = make_store(4096, 0);
        let dirty = store2
            .register_entry(EntryBacking::Memory(Arc::new(vec![0xFFu8; 4096])))
            .unwrap();
        let small = store2
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x5Au8; 1024])))
            .unwrap();
        let mut tmp4k = vec![0u8; 4096];
        // SAFETY: `tmp4k` is a live writable 4096-byte buffer.
        unsafe {
            let tk = store2
                .transfer_batch_to_gpu(
                    &[dirty],
                    &[tmp4k.as_mut_ptr() as usize],
                    StreamHandle(1),
                    Some(0),
                )
                .unwrap();
            store2.sync_ticket(Some(0), tk).unwrap();
        }
        store2.unregister_entry(dirty).unwrap();
        let mut tmp1k = vec![0u8; 1024];
        // SAFETY: `tmp1k` is a live writable 1024-byte buffer.
        unsafe {
            let tk = store2
                .transfer_batch_to_gpu(
                    &[small],
                    &[tmp1k.as_mut_ptr() as usize],
                    StreamHandle(1),
                    Some(0),
                )
                .unwrap();
            store2.sync_ticket(Some(0), tk).unwrap();
        }
        let stager2 = MailboxStager::new(
            Arc::clone(&store2),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: false,
            },
        )
        .unwrap();
        let idx_tag = stager2
            .register_target(MailboxTargetSpec::IndexedWeights {
                slab_entry_ids: vec![vec![small]],
                slab_slot_bytes: vec![4096],
            })
            .unwrap();
        let mut dst4k = vec![0xAAu8; 4096];
        // SAFETY: `dst4k` is a live writable 4096-byte buffer.
        unsafe {
            stager2
                .simulate_gpu_exchange(
                    idx_tag,
                    &[0],
                    &[],
                    [0; 4],
                    &[4096],
                    &[vec![dst4k.as_mut_ptr() as usize]],
                    &[],
                )
                .unwrap();
        }
        assert_eq!(&dst4k[..1024], &[0x5Au8; 1024]);
        assert!(
            dst4k[1024..].iter().all(|&b| b == 0),
            "recycled mapped span leaked stale bytes into [entry_len..slot_bytes)"
        );
        stager2.close().unwrap();
        stager.close().unwrap();
    }

    #[test]
    fn state_reservation_edge_cases_budgets_multislab_reload_writing_and_leaked_clear() {
        // 1. `clear_idle` trims excess empty weight slabs while keeping active state reservation;
        //    `set_budgets` keeps/re-reserves active state slabs on Linux (`max_pageable_bytes=0`).
        let rt = Arc::new(FakeGpuRuntime::new());
        let store = Arc::new(
            HostStore::new(
                rt,
                HostStoreConfig {
                    max_pinned_bytes: 128 * 1024,
                    max_pageable_bytes: 0,
                    chunk_bytes: 32 * 1024,
                    num_io_buffers: 2,
                    io_buffer_bytes: 4096,
                    direct_io: false,
                },
            )
            .unwrap(),
        );
        let big_w = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 32 * 1024])))
            .unwrap();
        let mut tmp_w = vec![0u8; 32 * 1024];
        // SAFETY: `tmp_w` is a live writable buffer matching `big_w`.
        unsafe {
            let tk = store
                .transfer_batch_to_gpu(
                    &[big_w],
                    &[tmp_w.as_mut_ptr() as usize],
                    StreamHandle(1),
                    Some(0),
                )
                .unwrap();
            store.sync_ticket(Some(0), tk).unwrap();
        }
        let map = Arc::new(HostStateMap::new(Arc::clone(&store), 2, 4096).unwrap());
        map.set_pinned_reservation(2); // allocates 8 KiB slab alongside 32 KiB weight slab
        assert!(store.stats().pinned_reserved_bytes >= 40 * 1024);

        // `clear_idle` drops the 32 KiB weight + trims the 32 KiB slab while keeping the 8 KiB state slab!
        store.clear_idle().unwrap();
        assert_eq!(store.stats().pinned_reserved_bytes, 8 * 1024);

        // `set_budgets` preserves / re-reserves active state slabs so worker eviction never OOMs.
        store.set_budgets(64 * 1024, 0).unwrap();
        assert!(store.stats().pinned_reserved_bytes >= 8 * 1024);

        let stager = MailboxStager::new(
            Arc::clone(&store),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![4096],
                max_bounce_items: 4,
                enable_evict: true,
            },
        )
        .unwrap();
        let tag = stager
            .register_target(MailboxTargetSpec::ExclusiveState {
                state_map: Arc::clone(&map),
            })
            .unwrap();
        let p0 = vec![0xA1u8; 4096];
        let p1 = vec![0xB2u8; 4096];
        // SAFETY: `p0` and `p1` are live 4096-byte buffers.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    tag,
                    &[],
                    &[0, 1],
                    [0; 4],
                    &[4096],
                    &[],
                    &[vec![p0.as_ptr() as usize, p1.as_ptr() as usize]],
                )
                .unwrap();
        }
        assert_eq!(map.num_entries(), 2);
        stager.close().unwrap();

        // 2. Multi-slab undersized empty-slab reclaim: max_pinned=16 KiB, two empty 4 KiB slabs
        //    (headroom=8 KiB) + StateMap needing two 8 KiB entries trims BOTH 4 KiB slabs.
        let rt2 = Arc::new(FakeGpuRuntime::new());
        let store2 = Arc::new(
            HostStore::new(
                rt2,
                HostStoreConfig {
                    max_pinned_bytes: 16 * 1024,
                    max_pageable_bytes: 0,
                    chunk_bytes: 8 * 1024,
                    num_io_buffers: 2,
                    io_buffer_bytes: 4096,
                    direct_io: false,
                },
            )
            .unwrap(),
        );
        let s1 = store2
            .register_entry(EntryBacking::Memory(Arc::new(vec![1u8; 4096])))
            .unwrap();
        let s2 = store2
            .register_entry(EntryBacking::Memory(Arc::new(vec![2u8; 4096])))
            .unwrap();
        // Reserve two separate 4 KiB slabs, then unregister so both sit empty.
        store2.reserve_pinned_for(&[s1]);
        let mut b4 = vec![0u8; 4096];
        // SAFETY: `b4` is live writable 4 KiB.
        unsafe {
            let tk = store2
                .transfer_batch_to_gpu(&[s1], &[b4.as_mut_ptr() as usize], StreamHandle(1), Some(0))
                .unwrap();
            store2.sync_ticket(Some(0), tk).unwrap();
        }
        store2.reserve_pinned_for(&[s2]);
        store2.unregister_entry(s1).unwrap();
        store2.unregister_entry(s2).unwrap();
        assert_eq!(store2.stats().pinned_reserved_bytes, 8 * 1024);

        let map2 = Arc::new(HostStateMap::new(Arc::clone(&store2), 2, 8 * 1024).unwrap());
        map2.set_pinned_reservation(2);
        assert_eq!(store2.stats().pinned_reserved_bytes, 16 * 1024);
        let stager2 = MailboxStager::new(
            Arc::clone(&store2),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_items: 16,
                max_slabs: 1,
                slab_max_bytes: vec![8 * 1024],
                max_bounce_items: 4,
                enable_evict: true,
            },
        )
        .unwrap();
        let tag2 = stager2
            .register_target(MailboxTargetSpec::ExclusiveState {
                state_map: Arc::clone(&map2),
            })
            .unwrap();
        let e0 = vec![0x33u8; 8 * 1024];
        let e1 = vec![0x44u8; 8 * 1024];
        // SAFETY: `e0` and `e1` are live 8 KiB buffers.
        unsafe {
            stager2
                .simulate_gpu_exchange(
                    tag2,
                    &[],
                    &[0, 1],
                    [0; 4],
                    &[8 * 1024],
                    &[],
                    &[vec![e0.as_ptr() as usize, e1.as_ptr() as usize]],
                )
                .unwrap();
        }
        assert_eq!(map2.num_entries(), 2);
        stager2.close().unwrap();
    }

    #[test]
    fn state_reload_writing_guard_tail_zeroing_and_leaked_clear_safety() {
        let mut b4 = vec![0u8; 4096];
        // 3. Reloaded cooled state entries with active reservation are NOT double-counted or demoted.
        let (_rt3, store3) = make_store(16 * 1024, 16 * 1024);
        let map3 = Arc::new(HostStateMap::new(Arc::clone(&store3), 4, 4096).unwrap());
        map3.put_bytes(0, &[0x7Au8; 4096], true).unwrap();
        map3.put_bytes(1, &[0x7Bu8; 4096], true).unwrap();
        map3.cool_all();
        // Reload with active reservation for all 4 entries -> must reserve 16 KiB (not 8 KiB!).
        map3.set_pinned_reservation(4);
        assert_eq!(store3.stats().pinned_reserved_bytes, 16 * 1024);
        assert_eq!(store3.stats().demotions, 0);

        // 4. `reserve_pinned_state_write` zeroes recycled tail `[nbytes..alloc_len)` and
        //    `lookup_any_cached` skips uncommitted `writing == true` entries.
        let (_rt4, store4) = make_store(4096, 0);
        let dirty = store4
            .register_entry(EntryBacking::Memory(Arc::new(vec![0xFFu8; 4096])))
            .unwrap();
        // SAFETY: `b4` is live writable 4 KiB.
        unsafe {
            let tk = store4
                .transfer_batch_to_gpu(
                    &[dirty],
                    &[b4.as_mut_ptr() as usize],
                    StreamHandle(1),
                    Some(0),
                )
                .unwrap();
            store4.sync_ticket(Some(0), tk).unwrap();
        }
        store4.unregister_entry(dirty).unwrap();
        let (writing_id, dev_ptr) = store4
            .cache()
            .lock()
            .reserve_pinned_state_write(1024, 0, &[])
            .unwrap()
            .expect("recycled mapped pinned span available");
        // Verify recycled tail [1024..4096) was zeroed.
        // SAFETY: `dev_ptr` is a valid 4 KiB mapped pinned span on `FakeGpuRuntime` kept pinned by `writing_id`.
        let tail_slice =
            unsafe { std::slice::from_raw_parts((dev_ptr as *const u8).add(1024), 3072) };
        assert!(tail_slice.iter().all(|&b| b == 0));
        // `lookup_any_cached` must skip `writing == true` entries.
        assert!(
            store4
                .cache()
                .lock()
                .lookup_any_cached(writing_id, false)
                .is_none()
        );
        store4.cache().lock().abort_pinned_state_write(writing_id);

        // 5. `HostStateMap::clear()` never spin-hangs even if an entry has a leaked active reader.
        let (_rt5, store5) = make_store(8 * 1024, 0);
        let map5 = Arc::new(HostStateMap::new(Arc::clone(&store5), 2, 4096).unwrap());
        map5.put_bytes(0, &[0x55u8; 4096], false).unwrap();
        let eid = map5.entries.lock()[0].unwrap();
        let pin = {
            let mut guard = store5.cache().lock();
            crate::host_store::EntryReadPin::acquire(store5.cache(), &mut guard, eid)
        };
        map5.clear();
        assert_eq!(map5.num_entries(), 0);
        assert_eq!(store5.stats().num_state_entries, 0);
        // Span remains pinned while reader is held (leak-over-UAF), then drops cleanly once released.
        assert_eq!(store5.stats().pinned_used_bytes, 4096);
        drop(pin);
        store5.clear_idle().unwrap();
        assert_eq!(store5.stats().pinned_used_bytes, 0);
    }

    struct GatedSyncRuntime {
        inner: Arc<FakeGpuRuntime>,
        entered: std::sync::Mutex<bool>,
        entered_cv: std::sync::Condvar,
        release: std::sync::Mutex<bool>,
        release_cv: std::sync::Condvar,
        sync_finished: AtomicBool,
    }

    impl GatedSyncRuntime {
        fn new(inner: Arc<FakeGpuRuntime>) -> Self {
            Self {
                inner,
                entered: std::sync::Mutex::new(false),
                entered_cv: std::sync::Condvar::new(),
                release: std::sync::Mutex::new(false),
                release_cv: std::sync::Condvar::new(),
                sync_finished: AtomicBool::new(false),
            }
        }
        fn wait_entered(&self) {
            let mut g = self.entered.lock().unwrap();
            while !*g {
                g = self.entered_cv.wait(g).unwrap();
            }
        }
        fn release_sync(&self) {
            let mut g = self.release.lock().unwrap();
            *g = true;
            self.release_cv.notify_all();
        }
    }

    impl GpuRuntime for GatedSyncRuntime {
        fn backend(&self) -> crate::gpu_ffi::GpuBackendKind {
            self.inner.backend()
        }
        unsafe fn host_register(&self, ptr: *mut u8, size: usize) -> Result<()> {
            // SAFETY: Delegates directly to `FakeGpuRuntime`.
            unsafe { self.inner.host_register(ptr, size) }
        }
        unsafe fn host_register_mapped(&self, ptr: *mut u8, size: usize) -> Result<bool> {
            // SAFETY: Delegates directly to `FakeGpuRuntime`.
            unsafe { self.inner.host_register_mapped(ptr, size) }
        }
        unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()> {
            // SAFETY: Delegates directly to `FakeGpuRuntime`.
            unsafe { self.inner.host_unregister(ptr) }
        }
        unsafe fn memcpy_h2d_async(
            &self,
            dst_gpu: usize,
            src_host: *const u8,
            size: usize,
            stream: StreamHandle,
        ) -> Result<()> {
            // SAFETY: Delegates directly to `FakeGpuRuntime`.
            unsafe { self.inner.memcpy_h2d_async(dst_gpu, src_host, size, stream) }
        }
        fn event_create_disable_timing(&self) -> Result<crate::gpu_ffi::EventHandle> {
            self.inner.event_create_disable_timing()
        }
        fn event_destroy(&self, event: crate::gpu_ffi::EventHandle) -> Result<()> {
            self.inner.event_destroy(event)
        }
        fn event_record(
            &self,
            event: crate::gpu_ffi::EventHandle,
            stream: StreamHandle,
        ) -> Result<()> {
            self.inner.event_record(event, stream)
        }
        fn event_query(&self, event: crate::gpu_ffi::EventHandle) -> Result<bool> {
            self.inner.event_query(event)
        }
        fn event_synchronize(&self, event: crate::gpu_ffi::EventHandle) -> Result<()> {
            self.inner.event_synchronize(event)
        }
        fn stream_wait_event(
            &self,
            stream: StreamHandle,
            event: crate::gpu_ffi::EventHandle,
        ) -> Result<()> {
            self.inner.stream_wait_event(stream, event)
        }
        fn stream_synchronize(&self, stream: StreamHandle) -> Result<()> {
            self.inner.stream_synchronize(stream)
        }
        fn stream_query(&self, stream: StreamHandle) -> Result<bool> {
            self.inner.stream_query(stream)
        }
        fn is_stream_capturing(&self, stream: StreamHandle) -> Result<bool> {
            self.inner.is_stream_capturing(stream)
        }
        fn get_device(&self) -> Result<i32> {
            self.inner.get_device()
        }
        fn set_device(&self, device_id: i32) -> Result<()> {
            self.inner.set_device(device_id)
        }
        fn device_synchronize(&self, device_id: i32) -> Result<()> {
            {
                let mut g = self.entered.lock().unwrap();
                *g = true;
                self.entered_cv.notify_all();
            }
            {
                let mut g = self.release.lock().unwrap();
                while !*g {
                    g = self.release_cv.wait(g).unwrap();
                }
            }
            let res = self.inner.device_synchronize(device_id);
            self.sync_finished.store(true, Ordering::Release);
            res
        }
        fn device_can_access_peer(&self, device_id: i32, peer_device_id: i32) -> Result<bool> {
            self.inner.device_can_access_peer(device_id, peer_device_id)
        }
        fn device_enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> Result<()> {
            self.inner
                .device_enable_peer_access(device_id, peer_device_id)
        }
        unsafe fn host_alloc_mapped(&self, size: usize) -> Result<*mut u8> {
            // SAFETY: Delegates directly to `FakeGpuRuntime`.
            unsafe { self.inner.host_alloc_mapped(size) }
        }
        unsafe fn host_free_mapped(&self, ptr: *mut u8, size: usize) -> Result<()> {
            // SAFETY: Delegates directly to `FakeGpuRuntime`.
            unsafe { self.inner.host_free_mapped(ptr, size) }
        }
        unsafe fn host_get_device_pointer(
            &self,
            host_ptr: *mut u8,
            device_id: i32,
        ) -> Result<usize> {
            // SAFETY: Delegates directly to `FakeGpuRuntime`.
            unsafe { self.inner.host_get_device_pointer(host_ptr, device_id) }
        }
    }

    #[test]
    fn mailbox_concurrent_close_waits_for_sync_and_preserves_failure() {
        for fail_sync in [false, true] {
            let fake = Arc::new(FakeGpuRuntime::new());
            fake.set_fail_device_sync(fail_sync);
            let gated = Arc::new(GatedSyncRuntime::new(Arc::clone(&fake)));
            let rt: Arc<dyn GpuRuntime> = gated.clone();
            let store = Arc::new(
                HostStore::new(
                    rt,
                    HostStoreConfig {
                        max_pinned_bytes: 16 * 1024,
                        max_pageable_bytes: 0,
                        chunk_bytes: 16 * 1024,
                        num_io_buffers: 1,
                        io_buffer_bytes: 4096,
                        direct_io: false,
                    },
                )
                .unwrap(),
            );
            let stager = Arc::new(
                MailboxStager::new(
                    Arc::clone(&store),
                    Some(0),
                    MailboxConfig {
                        num_slots: 2,
                        max_items: 16,
                        max_slabs: 1,
                        slab_max_bytes: vec![4096],
                        max_bounce_items: 4,
                        enable_evict: false,
                    },
                )
                .unwrap(),
            );

            let s1 = Arc::clone(&stager);
            let t1 = thread::spawn(move || s1.close());
            gated.wait_entered();
            assert!(stager.is_closed());

            // Thread 2 calls `close()` while Thread 1 is blocked inside `device_synchronize`.
            let s2 = Arc::clone(&stager);
            let g2 = Arc::clone(&gated);
            let (b_started_tx, b_started_rx) = std::sync::mpsc::channel();
            let (b_done_tx, b_done_rx) = std::sync::mpsc::channel();
            let t2 = thread::spawn(move || {
                b_started_tx.send(()).unwrap();
                let res = s2.close();
                let saw_sync_done = g2.sync_finished.load(Ordering::Acquire);
                b_done_tx.send((res, saw_sync_done)).unwrap();
            });
            b_started_rx.recv().unwrap();
            // Thread 2 must still be waiting while `device_synchronize` is gated.
            assert!(matches!(
                b_done_rx.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ));

            gated.release_sync();
            let r1 = t1.join().unwrap();
            let (r2, b_saw_sync_done) = b_done_rx.recv().unwrap();
            t2.join().unwrap();
            assert!(
                b_saw_sync_done,
                "concurrent close returned before device_synchronize finished"
            );

            if fail_sync {
                assert!(r1.is_err());
                assert!(r2.is_err(), "concurrent close must observe sync failure");
                assert!(
                    stager.close().is_err(),
                    "repeat close after failed sync must keep returning Err"
                );
                assert!(
                    fake.stats().live_mapped_allocs > 0,
                    "mapped buffers must remain leaked on sync failure"
                );
            } else {
                r1.unwrap();
                r2.unwrap();
                stager.close().unwrap();
                assert_eq!(fake.stats().live_mapped_allocs, 0);
            }
        }
    }
}
