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

mod state_map;
mod wire;
mod worker;

use std::any::Any;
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
use crate::gpu_ffi::{DeviceGuard, GpuBackendKind, GpuRuntime, MappedHostBuffer};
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

/// One chunk specification for [`MailboxTargetSpec::ChunkedBatch`].
#[derive(Debug, Clone)]
pub struct ChunkSpanSpec {
    pub ranges: Vec<(EntryId, usize, usize, usize)>, // (entry_id, src_off, dst_off, len)
}

/// Target descriptor registered under an integer `tag` on a [`MailboxStager`].
pub enum MailboxTargetSpec {
    /// `offload_slices`: 1..=16 slabs, per-slab `Vec<EntryId>` indexed by `item_id`.
    IndexedWeights {
        slab_entry_ids: Vec<Vec<EntryId>>,
        slab_slot_bytes: Vec<usize>,
    },
    /// `offload_blocks` / adapters: 1 slab of `chunk_bytes`, `fetch_items[i]` indexes `chunks`.
    ChunkedBatch {
        chunk_bytes: usize,
        chunks: Vec<ChunkSpanSpec>,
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

struct StagerInner {
    closed: bool,
    worker: Option<JoinHandle<()>>,
    ring_buf: Option<Arc<MappedHostBuffer>>,
    bounce_fetch_buf: Option<Arc<MappedHostBuffer>>,
    bounce_evict_buf: Option<Arc<MappedHostBuffer>>,
    keep_alive: Vec<Box<dyn Any + Send>>,
    next_tag: i32,
    sim_seq: i64,
}

/// Rust background worker over a `HostMailbox` `MappedHostBuffer` ring.
///
/// One `MailboxStager` pairs 1-to-1 with a single-stream `piper_kernels.cache.HostMailbox`.
pub struct MailboxStager {
    runtime: Arc<dyn GpuRuntime>,
    device_id: i32,
    ring_device_ptr: u64,
    ring_host_ptr: usize,
    ring_bytes: usize,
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
            ring_host_ptr,
            ring_bytes,
            shared,
            inner: Mutex::new(StagerInner {
                closed: false,
                worker: Some(worker),
                ring_buf: Some(Arc::new(ring_buf)),
                bounce_fetch_buf: Some(Arc::new(bounce_fetch_buf)),
                bounce_evict_buf: bounce_evict_buf.map(Arc::new),
                keep_alive: Vec::new(),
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
    pub const fn ring_host_ptr(&self) -> usize {
        self.ring_host_ptr
    }

    #[must_use]
    pub const fn ring_bytes(&self) -> usize {
        self.ring_bytes
    }

    #[must_use]
    pub const fn device_id(&self) -> i32 {
        self.device_id
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.inner.lock().closed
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
            if inner.closed {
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

    /// Retain an arbitrary object until [`close`] finishes synchronizing GPU work.
    pub fn retain_object(&self, obj: Box<dyn Any + Send>) -> Result<()> {
        let mut inner = self.inner.lock();
        if inner.closed {
            return Err(LoaderError::State("MailboxStager is closed".into()));
        }
        inner.keep_alive.push(obj);
        Ok(())
    }

    /// Register a target under a fresh monotonic positive `tag` (`1, 2, ...`).
    pub fn register_target(&self, spec: MailboxTargetSpec) -> Result<i32> {
        let mut inner = self.inner.lock();
        if inner.closed {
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
                let actual = row_store.table_field_row_bytes(table_id)?;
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

    fn validate_sim_exchange(
        &self,
        tag: i32,
        fetch_items: &[i32],
        evict_items: &[i32],
        slab_copy_bytes: &[usize],
        fetch_dst_ptrs: &[Vec<usize>],
        evict_src_ptrs: &[Vec<usize>],
    ) -> Result<()> {
        if self.runtime.backend() != GpuBackendKind::Fake {
            return Err(LoaderError::InvalidArgument(
                "simulate_gpu_exchange is only supported on FakeGpuRuntime".into(),
            ));
        }
        self.check_error()?;
        let num_slabs = slab_copy_bytes.len();
        if num_slabs == 0 || num_slabs > self.shared.max_slabs {
            return Err(LoaderError::InvalidArgument(format!(
                "invalid num_slabs {num_slabs}"
            )));
        }
        if fetch_items.len() > self.shared.max_items || evict_items.len() > self.shared.max_items {
            return Err(LoaderError::InvalidArgument(
                "simulate_gpu_exchange items exceed max_items".into(),
            ));
        }
        for (label, items, ptrs) in [
            ("fetch_dst_ptrs", fetch_items, fetch_dst_ptrs),
            ("evict_src_ptrs", evict_items, evict_src_ptrs),
        ] {
            if !items.is_empty() {
                if ptrs.len() != num_slabs {
                    return Err(LoaderError::InvalidArgument(format!(
                        "{label} len ({}) != num_slabs ({num_slabs})",
                        ptrs.len()
                    )));
                }
                for (s, row) in ptrs.iter().enumerate() {
                    if row.len() != items.len() {
                        return Err(LoaderError::InvalidArgument(format!(
                            "{label}[{s}] len ({}) != items len ({})",
                            row.len(),
                            items.len()
                        )));
                    }
                }
            }
        }
        for (s, &nbytes) in slab_copy_bytes.iter().enumerate() {
            let fetch_max = self
                .shared
                .bounce_fetch
                .slab_strides
                .get(s)
                .copied()
                .unwrap_or(0);
            if nbytes > fetch_max {
                return Err(LoaderError::InvalidArgument(format!(
                    "slab_copy_bytes[{s}] ({nbytes}) exceeds bounce fetch stride ({fetch_max})"
                )));
            }
            if !evict_items.is_empty()
                && let Some(be) = &self.shared.bounce_evict
            {
                let evict_max = be.slab_strides.get(s).copied().unwrap_or(0);
                if nbytes > evict_max {
                    return Err(LoaderError::InvalidArgument(format!(
                        "slab_copy_bytes[{s}] ({nbytes}) exceeds bounce evict stride ({evict_max})"
                    )));
                }
            }
        }
        if let Some(target) = self.shared.targets.lock().get(&tag).cloned() {
            for (s, &nbytes) in slab_copy_bytes.iter().enumerate() {
                let target_max = match target.as_ref() {
                    TargetKind::IndexedWeights {
                        slab_slot_bytes, ..
                    } => slab_slot_bytes.get(s).copied().unwrap_or(0),
                    TargetKind::ChunkedBatch { chunk_bytes, .. } => {
                        if s == 0 {
                            *chunk_bytes
                        } else {
                            0
                        }
                    }
                    TargetKind::RowTable {
                        field_aligned_strides,
                        ..
                    } => field_aligned_strides.get(s).copied().unwrap_or(0),
                    TargetKind::ExclusiveState { state_map } => {
                        if s == 0 {
                            state_map.entry_bytes
                        } else {
                            0
                        }
                    }
                };
                if nbytes > target_max {
                    return Err(LoaderError::InvalidArgument(format!(
                        "slab_copy_bytes[{s}] ({nbytes}) exceeds registered target slab size ({target_max})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Execute one GPU-side doorbell round-trip on CPU for deterministic `FakeGpuRuntime`
    /// testing (exercises the real ring buffer, worker thread, zero-copy/bounce paths,
    /// `promoted_mask`, and error latching without GPU hardware).
    ///
    /// # Safety
    /// Every nonzero pointer in `fetch_dst_ptrs[s][i]` must point to a writable CPU buffer of
    /// `slab_copy_bytes[s]` bytes, and every nonzero pointer in `evict_src_ptrs[s][i]` must
    /// point to a readable CPU buffer of `slab_copy_bytes[s]` bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn simulate_gpu_exchange(
        &self,
        tag: i32,
        fetch_items: &[i32],
        evict_items: &[i32],
        promoted_mask: [u64; 4],
        slab_copy_bytes: &[usize],
        fetch_dst_ptrs: &[Vec<usize>],
        evict_src_ptrs: &[Vec<usize>],
    ) -> Result<()> {
        self.validate_sim_exchange(
            tag,
            fetch_items,
            evict_items,
            slab_copy_bytes,
            fetch_dst_ptrs,
            evict_src_ptrs,
        )?;
        let num_slabs = slab_copy_bytes.len();

        let (seq, _ring_keep, _fetch_keep, _evict_keep) = {
            let mut inner = self.inner.lock();
            if inner.closed {
                return Err(LoaderError::State("MailboxStager is closed".into()));
            }
            if self.shared.abort.load(Ordering::Acquire) {
                return self
                    .check_error()
                    .and(Err(LoaderError::State("MailboxStager is aborted".into())));
            }
            let r = inner
                .ring_buf
                .as_ref()
                .map(Arc::clone)
                .ok_or_else(|| LoaderError::State("MailboxStager is closed".into()))?;
            let bf = inner
                .bounce_fetch_buf
                .as_ref()
                .map(Arc::clone)
                .ok_or_else(|| LoaderError::State("MailboxStager is closed".into()))?;
            let be = inner.bounce_evict_buf.as_ref().map(Arc::clone);
            let s = inner.sim_seq;
            inner.sim_seq += 1;
            (s, r, bf, be)
        };
        let slot_idx = ((seq - 1) % (self.shared.num_slots as i64)) as usize;
        let slot_gen = (seq - 1) / (self.shared.num_slots as i64);
        let slot = self.shared.slot_view(slot_idx);

        if slot_gen > 0 {
            let free_ptr = slot.atomic_i64(MAILBOX_OFF_FREE_GEN);
            while free_ptr.load(Ordering::Acquire) < slot_gen {
                if self.shared.stop.load(Ordering::Acquire) {
                    return Err(LoaderError::State(
                        "MailboxStager closed during exchange".into(),
                    ));
                }
                thread::yield_now();
            }
        }

        // Write Cacheline 0 payload + item arrays.
        // SAFETY: `FakeGpuRuntime` host memory is kept alive by `_ring_keep` and exclusively
        // owned by this GPU simulator until `req_seq` is published with Release.
        unsafe {
            *((slot.base + MAILBOX_OFF_NUM_FETCH) as *mut i32) = fetch_items.len() as i32;
            *((slot.base + MAILBOX_OFF_NUM_EVICT) as *mut i32) = evict_items.len() as i32;
            *((slot.base + MAILBOX_OFF_NUM_SLABS) as *mut i32) = num_slabs as i32;
            *((slot.base + MAILBOX_OFF_TAG) as *mut i32) = tag;
            *((slot.base + MAILBOX_OFF_FLAGS) as *mut i32) = 0;
            let mp = (slot.base + MAILBOX_OFF_PROMOTED_MASK) as *mut u64;
            for (k, &word) in promoted_mask.iter().enumerate() {
                *mp.add(k) = word;
            }
            if !fetch_items.is_empty() {
                std::ptr::copy_nonoverlapping(
                    fetch_items.as_ptr(),
                    (slot.base + MAILBOX_OFF_FETCH_ITEMS) as *mut i32,
                    fetch_items.len(),
                );
            }
            if !evict_items.is_empty() {
                std::ptr::copy_nonoverlapping(
                    evict_items.as_ptr(),
                    (slot.base + slot.off_evict_items) as *mut i32,
                    evict_items.len(),
                );
            }
        }

        slot.atomic_i64(MAILBOX_OFF_REQ_SEQ)
            .store(seq, Ordering::Release);

        while slot.atomic_i64(MAILBOX_OFF_ACK_SEQ).load(Ordering::Acquire) != seq {
            if self.shared.stop.load(Ordering::Acquire) {
                return Err(LoaderError::State(
                    "MailboxStager closed during exchange".into(),
                ));
            }
            thread::yield_now();
        }
        let status = slot.atomic_i32(MAILBOX_OFF_STATUS).load(Ordering::Relaxed);
        if status != 0 {
            self.check_error()?;
            return Err(LoaderError::State(format!(
                "HostMailbox request {seq} failed with status {status}"
            )));
        }

        // Simulate GPU D2H first, then H2D (exact same order as `exchange.py`!).
        for (s, &nbytes) in slab_copy_bytes.iter().enumerate() {
            if !evict_items.is_empty() {
                let srcs = &evict_src_ptrs[s];
                for (i, &raw_id) in evict_items.iter().enumerate() {
                    if raw_id < 0 {
                        continue;
                    }
                    // SAFETY: `dst_ptrs[s, i]` was written before `ack_seq` Release.
                    let dst_dev = unsafe {
                        *((slot.base + slot.off_dst_ptrs) as *const u64)
                            .add(s * self.shared.max_items + i)
                    };
                    if dst_dev != 0 && srcs[i] != 0 {
                        // SAFETY: On `FakeGpuRuntime`, `dev_ptr == host_ptr`, `_evict_keep` /
                        // worker pin keeps `dst_dev` live for `nbytes`, and caller guarantees
                        // `srcs[i]` is readable for `nbytes` bytes.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                srcs[i] as *const u8,
                                dst_dev as *mut u8,
                                nbytes,
                            );
                        }
                    }
                }
            }
            if !fetch_items.is_empty() {
                let dsts = &fetch_dst_ptrs[s];
                for (i, &raw_id) in fetch_items.iter().enumerate() {
                    if raw_id < 0 {
                        continue;
                    }
                    // SAFETY: `src_ptrs[s, i]` was written before `ack_seq` Release.
                    let src_dev = unsafe {
                        *((slot.base + slot.off_src_ptrs) as *const u64)
                            .add(s * self.shared.max_items + i)
                    };
                    if src_dev != 0 && dsts[i] != 0 {
                        // SAFETY: On `FakeGpuRuntime`, `dev_ptr == host_ptr`, `_fetch_keep` /
                        // worker pin keeps `src_dev` live for `nbytes`, and caller guarantees
                        // `dsts[i]` is writable for `nbytes` bytes.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_dev as *const u8,
                                dsts[i] as *mut u8,
                                nbytes,
                            );
                        }
                    }
                }
            }
        }

        slot.atomic_i64(MAILBOX_OFF_DONE_SEQ)
            .store(seq, Ordering::Release);
        while slot
            .atomic_i64(MAILBOX_OFF_FREE_GEN)
            .load(Ordering::Acquire)
            < slot_gen + 1
        {
            if self.shared.stop.load(Ordering::Acquire) {
                return Err(LoaderError::State(
                    "MailboxStager closed during exchange".into(),
                ));
            }
            thread::yield_now();
        }
        self.check_error()
    }

    /// Synchronize GPU device, stop the worker thread, and release all mapped host buffers
    /// and retained objects (idempotent).
    ///
    /// Ordering invariant:
    /// 1. `abort = true` (unblocks any in-flight GPU doorbell immediately with NACK).
    /// 2. `device_synchronize(device_id)` (ensures ZERO GPU kernels still touch buffers).
    /// 3. If sync failed, set `sync_failed = true` before `stop = true` so the worker leaks
    ///    any active `EntryReadPin` / direct-D2H reservation instead of releasing slabs under
    ///    live GPU DMA.
    /// 4. `stop = true` + `worker.join()`.
    /// 5. Drop mapped buffers and `keep_alive` (or intentionally leak mapped buffers,
    ///    `keep_alive`, and `Arc<SharedState>` if `device_synchronize` failed: leak-over-UAF).
    pub fn close(&self) -> Result<()> {
        let mut inner = self.inner.lock();
        if inner.closed {
            return Ok(());
        }
        inner.closed = true;
        self.shared.abort.store(true, Ordering::Release);
        let worker = inner.worker.take();
        let ring_buf = inner.ring_buf.take();
        let bounce_fetch_buf = inner.bounce_fetch_buf.take();
        let bounce_evict_buf = inner.bounce_evict_buf.take();
        let keep_alive = std::mem::take(&mut inner.keep_alive);
        drop(inner);

        let sync_res = self.runtime.device_synchronize(self.device_id);
        if sync_res.is_err() {
            self.shared.sync_failed.store(true, Ordering::Release);
        }

        self.shared.stop.store(true, Ordering::Release);
        if let Some(handle) = worker {
            let _ = handle.join();
        }
        self.shared.targets.lock().clear();

        if let Err(err) = sync_res {
            // Leak-over-UAF: GPU may still hold pointers to mapped host buffers, retained
            // objects, or `HostStore` mapped pinned slabs if `device_synchronize` failed.
            std::mem::forget((
                Arc::clone(&self.shared),
                ring_buf,
                bounce_fetch_buf,
                bounce_evict_buf,
                keep_alive,
            ));
            return Err(err);
        }

        drop(ring_buf);
        drop(bounce_fetch_buf);
        drop(bounce_evict_buf);
        drop(keep_alive);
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
    use crate::gpu_ffi::FakeGpuRuntime;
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
        store.reserve_pinned_for_state(4096, 2);

        let state_map = Arc::new(HostStateMap::new(Arc::clone(&store), 8, 4096).unwrap());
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
        assert!(state_map.take_bytes_into(2, &mut check2).unwrap());
        assert_eq!(check2, v2);
        assert_eq!(state_map.num_entries(), 1);

        stager.close().unwrap();
        drop(state_map);
        assert_eq!(store.stats().num_state_entries, 0);
        assert_eq!(store.stats().state_used_bytes, 0);
    }

    #[test]
    fn mailbox_exclusive_state_direct_mapped_d2h_and_chunked_batch() {
        let (_rt, store) = make_store(64 * 1024, 0);
        store.reserve_pinned_for_state(4096, 4);
        let state_map = Arc::new(HostStateMap::new(Arc::clone(&store), 8, 4096).unwrap());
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
        let small = vec![0xC3u8; 512];
        let big_id = store
            .register_entry(EntryBacking::Memory(Arc::new(big.clone())))
            .unwrap();
        let small_id = store
            .register_entry(EntryBacking::Memory(Arc::new(small.clone())))
            .unwrap();
        let batch_tag = stager
            .register_target(MailboxTargetSpec::ChunkedBatch {
                chunk_bytes: 4096,
                chunks: vec![
                    ChunkSpanSpec {
                        ranges: vec![(big_id, 0, 0, 4096)],
                    },
                    ChunkSpanSpec {
                        ranges: vec![(big_id, 4096, 0, 1904), (small_id, 0, 1904, 512)],
                    },
                ],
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
        assert_eq!(&c1[1904..2416], &small[..]);
        assert!(c1[2416..].iter().all(|&b| b == 0));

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
}
