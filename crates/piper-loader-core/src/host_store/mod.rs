//! Unified 3-tier Host Store (`HostStore`) for read-only weights and mutable runtime state:
//!
//! - **Layer 1 (`ram_cache::chunk_arena`, `io_ring`, `DirectFileReader`):** Page-aligned
//!   pinned/pageable slab allocator (private to `ram_cache`), sticky pre-pinned bounce ring,
//!   and direct scatter file reader.
//! - **Layer 2 (`ram_cache`):** Pure pinned/pageable RAM cache state machine (3-bit decaying
//!   frequency scoreboard on `RegisteredEntry` + O(1) LRU tiers + `EntryReadPin` refcounting
//!   + non-discardable `EntryBacking::State`) with zero H2D DMA or file I/O under its mutex.
//! - **Layer 3 (GPU DMA & staging transport below + `mailbox_stager`):** Single-owner
//!   pinned batch H2D (`submit_pinned_h2d_batch`), bounce-or-pageable staging helpers
//!   (`stage_chunk_to_gpu`, `stage_all_with_bounce`, `stream_slice_to_gpu`), and
//!   bidirectional `HostMailbox` background worker (`MailboxStager`).
//! - **Layer 4 (Public API below):** Single, batch, bulk-region, and mutable-state CPU/GPU
//!   transfers composing Layers 2–3.

mod io_ring;
mod mailbox_stager;
mod ram_cache;

pub use self::mailbox_stager::{
    HostStateMap, MAILBOX_ALIGNMENT, MAILBOX_OFF_ACK_SEQ, MAILBOX_OFF_DONE_SEQ,
    MAILBOX_OFF_FETCH_ITEMS, MAILBOX_OFF_FLAGS, MAILBOX_OFF_FREE_GEN, MAILBOX_OFF_NUM_EVICT,
    MAILBOX_OFF_NUM_FETCH, MAILBOX_OFF_NUM_SLABS, MAILBOX_OFF_PROMOTED_MASK, MAILBOX_OFF_REQ_SEQ,
    MAILBOX_OFF_STATUS, MAILBOX_OFF_TAG, MailboxConfig, MailboxStager, MailboxTargetSpec,
    mailbox_slot_layout,
};

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use self::io_ring::{IoBufferRing, StreamSyncGuard, h2d_pageable_and_sync};
#[cfg(test)]
use self::ram_cache::ReadOrBacking;
use self::ram_cache::{
    CacheStep, CachedHitPtr, EntryReadPin, RamCache, RamTier, SPAN_ALIGNMENT, UnregisterStep,
    checked_align_span,
};
use crate::direct_io::{DirectFileReader, check_disjoint_ranges};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime, StreamHandle, validate_gpu_range};
use crate::host_memory::{AlignedRegion, default_ram_budgets};
use crate::io_pool::{IoPool, SendMutPtr};
use crate::safetensors::{FileFingerprint, SliceLayout};
use crate::ticket_ring::{DEFAULT_RING_CAPACITY, TicketRing};

pub const DEFAULT_CHUNK_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_NUM_IO_BUFFERS: usize = 4;
pub const DEFAULT_IO_BUFFER_BYTES: usize = 4 * 1024 * 1024;
/// Minimum total host-to-host byte count before splitting `memcpy` work across `IoPool`.
const PARALLEL_MEMCPY_THRESHOLD: usize = 512 * 1024;
/// Per-task slice size when parallelizing large RAM copies across `IoPool` workers.
const PARALLEL_MEMCPY_CHUNK_BYTES: usize = 256 * 1024;
/// Maximum alignment/size-class padding gap bridged when coalescing adjacent GPU
/// targets inside one caller-owned contiguous GPU buffer.
const MAX_GPU_COALESCE_GAP: usize = 64 * 1024;
/// Maximum consecutive pinned hits grouped under one lock acquisition, one
/// `DeviceGuard`, and one `TicketRing::stamp` during batched H2D transfers.
const MAX_PINNED_DMA_BATCH: usize = 64;

/// Opaque ID for a weight, packed record, or mutable state entry in `HostStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntryId(pub u64);

/// One ranged read target for [`HostStore::read_cpu_ranges`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CpuReadRange {
    pub(super) id: EntryId,
    pub(super) src_offset: usize,
    pub(super) dst_offset: usize,
    pub(super) len: usize,
}

/// One source field inside a contiguous 1-DMA packed record.
#[derive(Debug, Clone)]
pub enum PackedFieldSource {
    File {
        fp: Arc<FileFingerprint>,
        layout: SliceLayout,
        nbytes: usize,
    },
    Memory(Arc<Vec<u8>>),
}

/// Field placement inside a packed record buffer.
#[derive(Debug, Clone)]
pub struct PackedField {
    pub record_offset: usize,
    pub nbytes: usize,
    pub source: PackedFieldSource,
}

/// Backing storage descriptor for a registered `HostStore` entry.
#[derive(Debug, Clone)]
pub enum EntryBacking {
    File {
        fp: Arc<FileFingerprint>,
        layout: SliceLayout,
        nbytes: usize,
    },
    Memory(Arc<Vec<u8>>),
    PackedRecord {
        record_stride: usize,
        fields: Vec<PackedField>,
    },
    /// Mutable, non-discardable runtime state stored exclusively in host RAM.
    State {
        nbytes: usize,
    },
}

impl EntryBacking {
    #[must_use]
    pub fn nbytes(&self) -> usize {
        match self {
            Self::File { nbytes, .. } | Self::State { nbytes } => *nbytes,
            Self::Memory(v) => v.len(),
            Self::PackedRecord { record_stride, .. } => *record_stride,
        }
    }

    #[must_use]
    pub const fn is_state(&self) -> bool {
        matches!(self, Self::State { .. })
    }

    #[must_use]
    pub const fn is_discardable(&self) -> bool {
        !self.is_state()
    }
}

/// Validated registry entry storing precomputed packed-record tightness and
/// decaying 3-bit access frequency (`0..=7`, agnostic to `pinned`, `pageable`, or Disk).
#[derive(Clone)]
pub(super) struct RegisteredEntry {
    pub(super) backing: EntryBacking,
    pub(super) packed_full_tight_cover: bool,
    pub(super) freq: u8,
    /// Owning `HostStateMap` reservation ID (`0` for weights and standalone state entries).
    pub(super) state_owner: u64,
}

impl RegisteredEntry {
    fn validate(backing: EntryBacking) -> Result<Self> {
        if backing.is_state() {
            return Err(LoaderError::InvalidArgument(
                "State entries must be created via HostStore::insert_state".into(),
            ));
        }
        let nbytes = backing.nbytes();
        if nbytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "entry byte size ({nbytes}) exceeds isize::MAX"
            )));
        }
        let packed_full_tight_cover = match &backing {
            EntryBacking::PackedRecord {
                record_stride,
                fields,
            } => validate_packed_fields(*record_stride, fields)?,
            EntryBacking::File { .. } | EntryBacking::Memory(_) | EntryBacking::State { .. } => {
                false
            }
        };
        Ok(Self {
            backing,
            packed_full_tight_cover,
            freq: 0,
            state_owner: 0,
        })
    }

    pub(super) fn new_state(nbytes: usize, freq: u8, state_owner: u64) -> Self {
        Self {
            backing: EntryBacking::State { nbytes },
            packed_full_tight_cover: false,
            freq,
            state_owner,
        }
    }

    #[must_use]
    pub(super) fn nbytes(&self) -> usize {
        self.backing.nbytes()
    }

    #[must_use]
    pub(super) const fn is_state(&self) -> bool {
        self.backing.is_state()
    }

    #[must_use]
    pub(super) const fn is_discardable(&self) -> bool {
        self.backing.is_discardable()
    }
}

/// Configuration for `HostStore`.
#[derive(Debug, Clone)]
pub struct HostStoreConfig {
    pub max_pinned_bytes: usize,
    pub max_pageable_bytes: usize,
    pub chunk_bytes: usize,
    pub num_io_buffers: usize,
    pub io_buffer_bytes: usize,
    pub direct_io: bool,
}

impl Default for HostStoreConfig {
    fn default() -> Self {
        let (pinned, pageable) = default_ram_budgets();
        Self {
            max_pinned_bytes: pinned,
            max_pageable_bytes: pageable,
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            num_io_buffers: DEFAULT_NUM_IO_BUFFERS,
            io_buffer_bytes: DEFAULT_IO_BUFFER_BYTES,
            direct_io: true,
        }
    }
}

/// Snapshot of `HostStore` accounting and cache hits.
#[derive(Debug, Clone, Default)]
pub struct HostStoreStats {
    pub pinned_used_bytes: usize,
    pub pinned_reserved_bytes: usize,
    pub pageable_used_bytes: usize,
    pub pageable_reserved_bytes: usize,
    pub state_used_bytes: usize,
    pub io_buffer_reserved_bytes: usize,
    pub max_pinned_bytes: usize,
    pub max_pageable_bytes: usize,
    pub num_pinned_entries: usize,
    pub num_pageable_entries: usize,
    pub num_state_entries: usize,
    pub pinned_hits: u64,
    pub pageable_hits: u64,
    pub disk_reads: u64,
    pub promotions: u64,
    pub demotions: u64,
}

/// Unified 3-tier Host Store shared across models, `StateCache`s, and 1–4 local GPUs.
///
/// - **Pinned RAM:** Portable pre-pinned slabs (mapped for zero-copy GPU reads/writes
///   on CUDA) gated by decaying 3-bit frequency + LRU.
/// - **Pageable RAM:** OS-managed pageable overflow slabs for both discardable weights
///   and non-discardable runtime state.
/// - **Bounce Ring:** Sticky pre-pinned ring for streaming uncached or pageable sweeps.
pub struct HostStore {
    runtime: Arc<dyn GpuRuntime>,
    reader: DirectFileReader,
    num_io_buffers_cfg: usize,
    io_buffer_bytes_cfg: usize,
    bounce: Mutex<Option<Arc<IoBufferRing>>>,
    cache: Mutex<RamCache>,
    ticket_rings: Mutex<HashMap<i32, Arc<TicketRing>>>,
}

impl HostStore {
    pub fn new(runtime: Arc<dyn GpuRuntime>, cfg: HostStoreConfig) -> Result<Self> {
        let aligned_chunk_bytes = checked_align_span(cfg.chunk_bytes.max(SPAN_ALIGNMENT))
            .ok_or_else(|| {
                LoaderError::InvalidArgument("chunk_bytes exceeds maximum aligned span size".into())
            })?;
        let cache = RamCache::new(&cfg, aligned_chunk_bytes);
        Ok(Self {
            runtime,
            reader: DirectFileReader::new(cfg.direct_io),
            num_io_buffers_cfg: cfg.num_io_buffers,
            io_buffer_bytes_cfg: cfg.io_buffer_bytes,
            bounce: Mutex::new(None),
            cache: Mutex::new(cache),
            ticket_rings: Mutex::new(HashMap::new()),
        })
    }

    #[must_use]
    pub fn runtime(&self) -> &Arc<dyn GpuRuntime> {
        &self.runtime
    }

    pub(in crate::host_store) fn cache(&self) -> &Mutex<RamCache> {
        &self.cache
    }

    fn resolve_device_id(&self, device_id: Option<i32>) -> Result<i32> {
        match device_id {
            Some(d) if d < 0 => Err(LoaderError::InvalidArgument(format!(
                "device_id must be >= 0, got {d}"
            ))),
            Some(d) => Ok(d),
            None => self.runtime.get_device(),
        }
    }

    /// Return (lazily creating and caching) this store's per-device `TicketRing`.
    ///
    /// When `device_id` is `None`, resolves to `runtime.get_device()`.
    /// Rings live for the lifetime of `HostStore` (never dropped by `clear_idle`)
    /// so ticket numbers stay strictly monotonic per device.
    fn ticket_ring(&self, device_id: Option<i32>) -> Result<Arc<TicketRing>> {
        let dev = self.resolve_device_id(device_id)?;
        let mut rings = self.ticket_rings.lock();
        if let Some(ring) = rings.get(&dev) {
            return Ok(Arc::clone(ring));
        }
        let ring = Arc::new(TicketRing::new(
            Arc::clone(&self.runtime),
            DEFAULT_RING_CAPACITY,
            dev,
        )?);
        rings.insert(dev, Arc::clone(&ring));
        Ok(ring)
    }

    /// Block the host thread until `ticket` on `device_id` has finished on the GPU.
    pub fn sync_ticket(&self, device_id: Option<i32>, ticket: u64) -> Result<()> {
        let dev = self.resolve_device_id(device_id)?;
        if ticket == 0 {
            return Ok(());
        }
        let ring = self.ticket_rings.lock().get(&dev).cloned();
        if let Some(ring) = ring {
            ring.sync_host(ticket)?;
        }
        Ok(())
    }

    /// Lock-free completed ticket watermark for `device_id` (pure atomic read with zero GPU
    /// API calls when `device_id` is `Some(_)`; `None` queries `runtime.get_device()`).
    #[must_use]
    pub fn completed_watermark(&self, device_id: Option<i32>) -> u64 {
        let Ok(dev) = self.resolve_device_id(device_id) else {
            return 0;
        };
        let ring = self.ticket_rings.lock().get(&dev).cloned();
        ring.map_or(0, |r| r.completed_watermark())
    }

    /// Non-blocking check whether `ticket` on `device_id` has finished on the GPU.
    #[cfg(test)]
    fn is_ticket_complete(&self, device_id: Option<i32>, ticket: u64) -> Result<bool> {
        let dev = self.resolve_device_id(device_id)?;
        if ticket == 0 {
            return Ok(true);
        }
        let ring = self.ticket_rings.lock().get(&dev).cloned();
        match ring {
            Some(ring) => ring.is_complete(ticket),
            None => Ok(true),
        }
    }

    /// Validate and register a read-only weight or packed record and return its opaque `EntryId`.
    pub fn register_entry(&self, backing: EntryBacking) -> Result<EntryId> {
        let reg = RegisteredEntry::validate(backing)?;
        Ok(self.cache.lock().register(reg))
    }

    /// Unregister an entry and release its cached span once all in-flight DMA
    /// leases and readers complete.
    pub fn unregister_entry(&self, id: EntryId) -> Result<()> {
        self.cache.lock().begin_unregister(id);
        loop {
            match self.cache.lock().poll_unregister(id)? {
                UnregisterStep::Removed => return Ok(()),
                UnregisterStep::Wait {
                    leases,
                    has_readers,
                } => {
                    for lease in leases {
                        lease.sync_host()?;
                    }
                    if has_readers {
                        std::thread::yield_now();
                    }
                }
            }
        }
    }

    /// Insert a new mutable, non-discardable `State` entry into `HostStore` RAM.
    ///
    /// Uses 2-pass mandatory allocation (evicting coldest discardable weights if needed)
    /// and returns `LoaderError::Capacity` only when total RAM is exhausted by live state.
    pub fn insert_state(&self, data: &[u8], cooled: bool) -> Result<EntryId> {
        self.insert_state_owned(data, cooled, 0)
    }

    pub(super) fn insert_state_owned(
        &self,
        data: &[u8],
        cooled: bool,
        state_owner: u64,
    ) -> Result<EntryId> {
        self.with_cache_pinned_alloc(|guard, allow_new_pinned| {
            guard.insert_state(data, cooled, state_owner, allow_new_pinned, true, &[])
        })
    }

    pub(super) fn alloc_state_res_id(&self) -> u64 {
        self.cache.lock().alloc_state_res_id()
    }

    pub(super) fn set_state_reservation(&self, res_id: u64, entry_bytes: usize, count: usize) {
        self.cache
            .lock()
            .set_state_reservation(res_id, entry_bytes, count);
        if entry_bytes > 0 && count > 0 {
            self.reserve_pinned_slabs(&[]);
        }
    }

    pub(super) fn clear_state_reservation(&self, res_id: u64) {
        self.cache.lock().set_state_reservation(res_id, 0, 0);
    }

    /// Overwrite an existing idle `State` entry in place.
    pub fn overwrite_state(&self, id: EntryId, data: &[u8], cooled: bool) -> Result<()> {
        self.cache.lock().overwrite_state(id, data, cooled, true)
    }

    /// Copy the current bytes of a live `State` entry into `dst`.
    pub fn read_state_into(&self, id: EntryId, dst: &mut [u8]) -> Result<()> {
        self.cache.lock().read_state_into(id, dst)
    }

    /// Delete a `State` entry once any in-flight readers or DMA leases complete.
    pub fn delete_state(&self, id: EntryId) -> Result<()> {
        self.unregister_entry(id)
    }

    /// Non-blocking batch delete for `HostStateMap`-owned `State` entries: immediately frees
    /// idle spans, and for any entry with a leaked active reader (e.g. after failed
    /// `device_synchronize`) unregisters it without spin-hanging or freeing memory under DMA.
    pub(super) fn delete_states_nonblocking(&self, ids: &[EntryId]) {
        if ids.is_empty() {
            return;
        }
        let mut guard = self.cache.lock();
        for &id in ids {
            guard.delete_state_no_gpu_api(id);
        }
    }

    pub fn entry_nbytes(&self, id: EntryId) -> Result<usize> {
        self.cache.lock().entry_nbytes(id)
    }

    /// Read a registered entry's exact bytes into a CPU `Vec<u8>`.
    #[cfg(test)]
    fn read_cpu_bytes(&self, id: EntryId) -> Result<Vec<u8>> {
        let reg = match self.cache.lock().read_or_get_backing(id)? {
            ReadOrBacking::Cached(bytes) => return Ok(bytes),
            ReadOrBacking::Backing(reg) => reg,
        };
        let mut out = vec![0u8; reg.nbytes()];
        self.read_backing_range_into(&reg, 0, &mut out)?;
        Ok(out)
    }

    /// Cool `ids` in the frequency scoreboard (`freq = 0`) without evicting cached bytes.
    pub fn cool_entries(&self, ids: &[EntryId]) {
        if ids.is_empty() {
            return;
        }
        self.cache.lock().cool_entries(ids);
    }

    fn reserve_pinned_slabs(&self, ids: &[EntryId]) {
        let (caps, retired, mut epoch, mut reserved) = {
            let mut guard = self.cache.lock();
            guard.reset_pinned_growth_ceiling();
            let caps = guard.plan_reserve_pinned_caps(ids);
            let retired = guard.take_retired_chunks();
            let (_, epoch, reserved) = guard.pinned_growth_state();
            (caps, retired, epoch, reserved)
        };
        drop(retired);
        for cap in caps {
            match AlignedRegion::allocate_pinned(cap, Arc::clone(&self.runtime)) {
                Ok(region) => {
                    let (excess, next_epoch, next_reserved) = {
                        let mut guard = self.cache.lock();
                        let excess = guard.install_pinned_chunk(region);
                        let (_, e, r) = guard.pinned_growth_state();
                        (excess, e, r)
                    };
                    let stopped = excess.is_some();
                    drop(excess);
                    if stopped {
                        break;
                    }
                    epoch = next_epoch;
                    reserved = next_reserved;
                }
                Err(_) => {
                    self.cache
                        .lock()
                        .note_pinned_alloc_failed(epoch, reserved, cap);
                    break;
                }
            }
        }
    }

    /// Best-effort pre-reservation of pinned RAM slabs sized to pack unique registered `ids`
    /// plus active `HostStateMap` reservations (clamped to `max_pinned_bytes` and growing on
    /// top of active entries held by other models) so `MailboxStager` workers can cache misses
    /// without invoking `host_register`.
    pub fn reserve_pinned_for(&self, ids: &[EntryId]) {
        if !ids.is_empty() {
            self.reserve_pinned_slabs(ids);
        }
    }

    /// Read multiple `(entry_id, dst_offset)` targets into `dst` in parallel
    /// via `DirectFileReader::read_scatter_ranges` without admitting copies into RAM.
    pub fn read_cpu_region(&self, dst: &mut [u8], targets: &[(EntryId, usize)]) -> Result<()> {
        self.read_cpu_region_inner(dst, targets, CpuReadMode::ReadOnly)
    }

    /// Read ranged entry slices into `dst` from Pinned RAM, Pageable RAM, or Direct
    /// NVMe without touching [`GpuRuntime`], updating frequency/LRU and admitting
    /// qualifying misses (including chunked head reads) into existing pinned slabs or
    /// pageable RAM.
    ///
    /// Safe to invoke inside `MailboxStager` background threads: delegates to a free
    /// function that takes only `(&Mutex<RamCache>, &DirectFileReader)`, enforcing at
    /// compile time that zero CUDA/HIP APIs can ever be called.
    pub(super) fn read_cpu_ranges(&self, dst: &mut [u8], targets: &[CpuReadRange]) -> Result<()> {
        read_ranges_gpu_api_free(
            &self.cache,
            &self.reader,
            dst,
            targets,
            CpuReadMode::WorkerCache,
        )
    }

    /// Adjust pinned and pageable RAM ceilings, evicting idle discardable entries and
    /// demoting state entries `pinned -> pageable` down to the new budgets (never dropping
    /// live state entries).
    pub fn set_budgets(&self, max_pinned_bytes: usize, max_pageable_bytes: usize) -> Result<()> {
        let (res, retired) = {
            let mut guard = self.cache.lock();
            let res = guard.set_budgets(max_pinned_bytes, max_pageable_bytes);
            let retired = guard.take_retired_chunks();
            (res, retired)
        };
        // Drop emptied slabs (`host_unregister`) strictly outside `self.cache.lock()`.
        drop(retired);
        res?;
        if max_pinned_bytes == 0 {
            self.try_release_idle_bounce()?;
        } else if self.cache.lock().has_state_reservations() {
            self.reserve_pinned_slabs(&[]);
        }
        Ok(())
    }

    /// Clear all idle discardable cached entries, trim empty slabs, and release
    /// the bounce ring if idle (live `State` entries remain intact).
    pub fn clear_idle(&self) -> Result<()> {
        let (res, retired) = {
            let mut guard = self.cache.lock();
            let res = guard.clear_idle();
            let retired = guard.take_retired_chunks();
            (res, retired)
        };
        // Drop emptied slabs (`host_unregister`) strictly outside `self.cache.lock()`.
        drop(retired);
        res?;
        self.try_release_idle_bounce()?;
        self.reader.clear_handles();
        Ok(())
    }

    /// Return current memory accounting and hit/miss counters.
    #[must_use]
    pub fn stats(&self) -> HostStoreStats {
        let io_buffer_reserved_bytes = self.bounce.lock().as_ref().map_or(0, |b| b.bytes());
        self.cache.lock().stats(io_buffer_reserved_bytes)
    }

    /// Transfer `entry_id` asynchronously into GPU address `dst_gpu` on `stream`.
    ///
    /// # Safety
    /// `dst_gpu` must be a valid writable GPU buffer of at least `entry_nbytes(id)` bytes
    /// on `device_id` (or the active device when `device_id` is `None`) until the returned
    /// ticket completes, and `stream` must belong to that device.
    #[cfg(test)]
    unsafe fn transfer_to_gpu(
        &self,
        id: EntryId,
        dst_gpu: usize,
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        let ticket_ring = self.ticket_ring(device_id)?;
        // SAFETY: `[dst_gpu .. dst_gpu + entry_nbytes(id))` and `stream` belong to `device_id`
        // until the returned ticket completes per caller contract.
        unsafe { self.transfer_to_gpu_with_ring(id, dst_gpu, stream, &ticket_ring) }
    }

    /// Enqueue GPU transfers for every `(entry_id, dst_gpu)` pair in one call,
    /// batching consecutive pinned hits under shared `TicketRing` stamps.
    ///
    /// If any item fails after earlier items were enqueued on `stream`, synchronizes
    /// `stream` before returning `Err` so callers may safely free destination buffers.
    ///
    /// # Safety
    /// Each `dst_gpu_ptrs[i]` must be a valid writable GPU buffer for `entry_nbytes(id)` bytes
    /// on `device_id` (or the active device when `device_id` is `None`) until the returned
    /// ticket completes, and `stream` must belong to that device.
    pub unsafe fn transfer_batch_to_gpu(
        &self,
        entry_ids: &[EntryId],
        dst_gpu_ptrs: &[usize],
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        if entry_ids.len() != dst_gpu_ptrs.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "transfer_batch_to_gpu length mismatch: {} entries vs {} dst_gpu_ptrs",
                entry_ids.len(),
                dst_gpu_ptrs.len()
            )));
        }
        let dev = self.resolve_device_id(device_id)?;
        if entry_ids.is_empty() {
            return Ok(0);
        }
        let ticket_ring = self.ticket_ring(Some(dev))?;
        let mut sync_guard = StreamSyncGuard::new(&ticket_ring, stream);
        let mut last_ticket = 0u64;
        let mut i = 0usize;
        while i < entry_ids.len() {
            let mut copies: Vec<PinnedCopy> = Vec::new();
            let mut pins: Vec<EntryReadPin<'_>> = Vec::new();
            {
                let mut guard = self.cache.lock();
                let limit = (i + MAX_PINNED_DMA_BATCH).min(entry_ids.len());
                for (&eid, &dst_gpu) in entry_ids[i..limit].iter().zip(&dst_gpu_ptrs[i..limit]) {
                    let Ok(nbytes) = guard.entry_nbytes(eid) else {
                        break;
                    };
                    if nbytes == 0 || validate_gpu_range(dst_gpu, nbytes).is_err() {
                        break;
                    }
                    let Some(src_host) = guard.lookup_pinned_hit(eid, nbytes) else {
                        break;
                    };
                    // Reserve before constructing `EntryReadPin` so an allocation failure
                    // cannot drop a live pin while `guard` is held.
                    pins.reserve(1);
                    copies.reserve(1);
                    pins.push(EntryReadPin::acquire(&self.cache, &mut guard, eid));
                    copies.push(PinnedCopy {
                        id: eid,
                        dst_gpu,
                        src_host,
                        nbytes,
                    });
                }
            }
            if !copies.is_empty() {
                let count = copies.len();
                // SAFETY: Every `PinnedCopy` passed `validate_gpu_range`, targets caller's
                // valid GPU buffer, and is protected by a matching `EntryReadPin` in `pins`.
                let t =
                    unsafe { self.submit_pinned_h2d_batch(&copies, pins, stream, &ticket_ring)? };
                if t != 0 {
                    sync_guard.arm();
                    last_ticket = last_ticket.max(t);
                }
                i += count;
                continue;
            }

            // SAFETY: Caller guarantees `dst_gpu_ptrs[i]` is valid for `entry_ids[i]`'s size.
            let t = unsafe {
                self.transfer_to_gpu_with_ring(entry_ids[i], dst_gpu_ptrs[i], stream, &ticket_ring)?
            };
            if t != 0 {
                sync_guard.arm();
                last_ticket = last_ticket.max(t);
            }
            i += 1;
        }
        sync_guard.disarm();
        Ok(last_ticket)
    }

    /// Transfer `(entry_id, byte_offset)` targets into a caller-owned contiguous GPU
    /// allocation `[dst_gpu .. dst_gpu + dst_nbytes)`.
    ///
    /// # Safety
    /// `[dst_gpu .. dst_gpu + dst_nbytes)` must be a valid, exclusively writable
    /// GPU allocation on `device_id` (or the active device when `device_id` is `None`)
    /// until the returned ticket completes, and `stream` must belong to that device.
    pub unsafe fn transfer_region_to_gpu(
        &self,
        dst_gpu: usize,
        dst_nbytes: usize,
        targets: &[(EntryId, usize)],
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        let dev = self.resolve_device_id(device_id)?;
        if targets.is_empty() {
            return Ok(0);
        }
        let resolved = self.resolve_sorted_gpu_targets(dst_nbytes, targets)?;
        if resolved.is_empty() {
            return Ok(0);
        }
        validate_gpu_range(dst_gpu, dst_nbytes)?;
        let ticket_ring = self.ticket_ring(Some(dev))?;

        let mut sync_guard = StreamSyncGuard::new(&ticket_ring, stream);
        let mut last_ticket = 0u64;

        let needs_staging = resolved.iter().any(|it| !it.is_pinned);
        let bounce = if needs_staging {
            self.get_or_init_bounce()?
        } else {
            None
        };
        let chunk_cap = bounce.as_ref().map_or_else(
            || self.io_buffer_bytes_cfg.max(SPAN_ALIGNMENT),
            |b| b.buffer_bytes(),
        );
        let mut pageable_buf: Vec<u8> = Vec::new();
        let mut rel_targets: Vec<(EntryId, usize)> = Vec::new();

        let mut i = 0usize;
        while i < resolved.len() {
            let first = resolved[i];
            if first.is_pinned {
                let mut j = i + 1;
                while j < resolved.len() && j - i < MAX_PINNED_DMA_BATCH && resolved[j].is_pinned {
                    j += 1;
                }
                // SAFETY: Every item in `resolved[i..j]` lies within caller's verified
                // GPU region and is non-overlapping with every other target.
                let t = unsafe {
                    self.transfer_pinned_region_run(
                        &resolved[i..j],
                        dst_gpu,
                        stream,
                        &ticket_ring,
                        &mut sync_guard,
                    )?
                };
                last_ticket = last_ticket.max(t);
                i = j;
                continue;
            }
            if first.nbytes > chunk_cap {
                // SAFETY: `[dst_gpu + first.offset .. +first.nbytes)` lies within
                // caller's verified GPU region and is non-overlapping.
                let t = unsafe {
                    self.transfer_to_gpu_with_ring(
                        first.id,
                        dst_gpu + first.offset,
                        stream,
                        &ticket_ring,
                    )?
                };
                if t != 0 {
                    sync_guard.arm();
                    last_ticket = last_ticket.max(t);
                }
                i += 1;
                continue;
            }

            let batch_base = first.offset;
            let mut batch_end = first.offset + first.nbytes;
            let mut j = i + 1;
            while j < resolved.len() {
                let nxt = resolved[j];
                if nxt.is_pinned || nxt.nbytes > chunk_cap {
                    break;
                }
                let gap = nxt.offset - batch_end;
                let cand_end = nxt.offset + nxt.nbytes;
                if gap > MAX_GPU_COALESCE_GAP || cand_end - batch_base > chunk_cap {
                    break;
                }
                batch_end = cand_end;
                j += 1;
            }

            let batch_slice = &resolved[i..j];
            let batch_len = batch_end - batch_base;
            rel_targets.clear();
            for it in batch_slice {
                rel_targets.push((it.id, it.offset - batch_base));
            }

            // SAFETY: `[dst_gpu + batch_base .. +batch_len)` lies inside caller's
            // verified GPU region.
            let ticket = unsafe {
                self.stage_chunk_to_gpu(
                    bounce.as_deref(),
                    &mut pageable_buf,
                    batch_len,
                    dst_gpu + batch_base,
                    stream,
                    &ticket_ring,
                    |buf| {
                        let mut prev_end = 0usize;
                        for it in batch_slice {
                            let rel_start = it.offset - batch_base;
                            if rel_start > prev_end {
                                buf[prev_end..rel_start].fill(0);
                            }
                            prev_end = rel_start + it.nbytes;
                        }
                        self.read_cpu_region_inner(buf, &rel_targets, CpuReadMode::CountStatsOnly)?;
                        let items: Vec<(EntryId, &[u8])> = batch_slice
                            .iter()
                            .map(|it| {
                                let s = it.offset - batch_base;
                                (it.id, &buf[s..s + it.nbytes])
                            })
                            .collect();
                        let mut cursor = 0usize;
                        self.with_cache_pinned_alloc(|guard, allow_new_pinned| {
                            guard.admit_or_promote_batch(&items, &mut cursor, allow_new_pinned)
                        })?;
                        Ok(())
                    },
                )?
            };
            if ticket != 0 {
                sync_guard.arm();
                last_ticket = last_ticket.max(ticket);
            }
            i = j;
        }

        sync_guard.disarm();
        Ok(last_ticket)
    }

    // --- Layer 3: GPU DMA & staging transport (lock-free during DMA/I/O) ----

    unsafe fn transfer_to_gpu_with_ring(
        &self,
        id: EntryId,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        let reg = {
            let mut guard = self.cache.lock();
            let reg = guard.get_backing(id)?;
            let nbytes = reg.nbytes();
            if nbytes == 0 {
                return Ok(0);
            }
            validate_gpu_range(dst_gpu, nbytes)?;
            guard.record_access(id, nbytes);
            reg
        };
        let nbytes = reg.nbytes();
        // SAFETY: Caller guarantees `[dst_gpu .. dst_gpu + nbytes)` is a valid GPU allocation.
        let cached_ticket =
            unsafe { self.try_transfer_cached(id, nbytes, dst_gpu, stream, ticket_ring)? };
        if let Some(ticket) = cached_ticket {
            return Ok(ticket);
        }

        if reg.is_state() {
            return Err(LoaderError::State(format!(
                "state EntryId {} is missing from RAM cache",
                id.0
            )));
        }

        // Cache miss: check whether Door 1/2 would admit before allocating a full-entry staging Vec.
        if !self
            .cache
            .lock()
            .should_admit_miss(id, nbytes, true, true)?
        {
            // SAFETY: `[dst_gpu .. dst_gpu + nbytes)` is valid per caller contract.
            return unsafe { self.stream_uncached_to_gpu(&reg, dst_gpu, stream, ticket_ring) };
        }

        // Read payload outside the cache lock (multi-threaded NVMe I/O).
        let mut staging = vec![0u8; nbytes];
        self.read_backing_range_into(&reg, 0, &mut staging)?;

        let pinned_dma: Option<(PinnedCopy, EntryReadPin<'_>)> =
            self.with_cache_pinned_alloc(|guard, allow_new_pinned| {
                match guard.insert_after_disk_read(id, &staging, allow_new_pinned)? {
                    CacheStep::NeedPinnedChunk(cap) => Ok(CacheStep::NeedPinnedChunk(cap)),
                    CacheStep::Done(hit) => Ok(CacheStep::Done(hit.map(|src_host| {
                        (
                            PinnedCopy {
                                id,
                                dst_gpu,
                                src_host,
                                nbytes,
                            },
                            EntryReadPin::acquire(&self.cache, guard, id),
                        )
                    }))),
                }
            })?;

        if let Some((copy, pin)) = pinned_dma {
            // SAFETY: `copy.dst_gpu` is valid per caller contract and `pin` protects
            // the pinned span until `submit_pinned_h2d_batch` attaches its lease.
            return unsafe {
                self.submit_pinned_h2d_batch(&[copy], vec![pin], stream, ticket_ring)
            };
        }
        // SAFETY: `[dst_gpu .. dst_gpu + nbytes)` is valid per caller contract.
        unsafe { self.stream_slice_to_gpu(&staging, dst_gpu, stream, ticket_ring) }
    }

    fn get_or_init_bounce(&self) -> Result<Option<Arc<IoBufferRing>>> {
        let mut bguard = self.bounce.lock();
        if let Some(ref existing) = *bguard {
            return Ok(Some(Arc::clone(existing)));
        }
        let (can_bounce, epoch, reserved) = self.cache.lock().pinned_growth_state();
        if !can_bounce {
            return Ok(None);
        }
        let created = IoBufferRing::new(
            self.num_io_buffers_cfg,
            self.io_buffer_bytes_cfg,
            self.runtime.clone(),
        )?
        .map(Arc::new);
        let pin_failed =
            created.is_none() && self.num_io_buffers_cfg > 0 && self.io_buffer_bytes_cfg > 0;
        *bguard = created.clone();
        drop(bguard);
        if pin_failed {
            let failed_cap =
                self.io_buffer_bytes_cfg.saturating_add(SPAN_ALIGNMENT - 1) & !(SPAN_ALIGNMENT - 1);
            let total_cap = failed_cap.saturating_mul(self.num_io_buffers_cfg);
            self.cache
                .lock()
                .note_pinned_alloc_failed(epoch, reserved, total_cap);
        }
        Ok(created)
    }

    fn try_release_idle_bounce(&self) -> Result<()> {
        let mut bguard = self.bounce.lock();
        if let Some(ref b) = *bguard
            && Arc::strong_count(b) == 1
            && b.is_idle()?
        {
            *bguard = None;
        }
        Ok(())
    }

    /// Stage one `chunk_len`-byte transfer into `dst_gpu` using `bounce` when pinned
    /// bounce slots are available, or `pageable_buf` + sync H2D otherwise.
    ///
    /// # Safety
    /// `[dst_gpu .. dst_gpu + chunk_len)` must be a valid writable GPU allocation on
    /// `ticket_ring`'s bound device until the returned ticket completes.
    #[allow(clippy::too_many_arguments)]
    unsafe fn stage_chunk_to_gpu<F>(
        &self,
        bounce: Option<&IoBufferRing>,
        pageable_buf: &mut Vec<u8>,
        chunk_len: usize,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        fill_chunk: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut [u8]) -> Result<()>,
    {
        if let Some(b) = bounce {
            // SAFETY: `[dst_gpu .. dst_gpu + chunk_len)` is valid per caller contract.
            unsafe { b.stream_chunk(chunk_len, dst_gpu, stream, ticket_ring, fill_chunk) }
        } else {
            if pageable_buf.len() < chunk_len {
                pageable_buf.resize(chunk_len, 0);
            }
            fill_chunk(&mut pageable_buf[..chunk_len])?;
            // SAFETY: `[dst_gpu .. dst_gpu + chunk_len)` is valid per caller contract,
            // and `h2d_pageable_and_sync` drains GPU completion before returning.
            unsafe {
                h2d_pageable_and_sync(dst_gpu, &pageable_buf[..chunk_len], stream, ticket_ring)
            }
        }
    }

    /// Stream `total_len` bytes to `dst_gpu` in chunks using `bounce` when available,
    /// or a chunked pageable staging buffer + sync H2D otherwise.
    ///
    /// # Safety
    /// `[dst_gpu .. dst_gpu + total_len)` must be a valid writable GPU allocation on
    /// `ticket_ring`'s bound device until the returned ticket completes.
    unsafe fn stage_all_with_bounce<F>(
        &self,
        bounce: Option<&IoBufferRing>,
        total_len: usize,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        mut fill_chunk: F,
    ) -> Result<u64>
    where
        F: FnMut(usize, &mut [u8]) -> Result<()>,
    {
        let chunk_cap = bounce.map_or_else(
            || self.io_buffer_bytes_cfg.max(SPAN_ALIGNMENT).min(total_len),
            IoBufferRing::buffer_bytes,
        );
        let mut pageable_buf = Vec::new();
        let mut sync_guard = StreamSyncGuard::new(ticket_ring, stream);
        let mut pos = 0usize;
        let mut last_ticket = 0u64;
        while pos < total_len {
            let chunk_len = (total_len - pos).min(chunk_cap);
            // SAFETY: `[dst_gpu + pos .. +chunk_len)` lies inside caller's GPU buffer.
            last_ticket = unsafe {
                self.stage_chunk_to_gpu(
                    bounce,
                    &mut pageable_buf,
                    chunk_len,
                    dst_gpu + pos,
                    stream,
                    ticket_ring,
                    |buf| fill_chunk(pos, buf),
                )?
            };
            sync_guard.arm();
            pos += chunk_len;
        }
        sync_guard.disarm();
        Ok(last_ticket)
    }

    /// Stream an existing host byte slice into `dst_gpu` via `IoBufferRing`, or directly
    /// via `h2d_pageable_and_sync` (zero extra copy) when pinned memory is disabled.
    ///
    /// # Safety
    /// `[dst_gpu .. dst_gpu + src.len())` must be a valid writable GPU allocation on
    /// `ticket_ring`'s bound device until the returned ticket completes.
    unsafe fn stream_slice_to_gpu(
        &self,
        src: &[u8],
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        if src.is_empty() {
            return Ok(0);
        }
        if let Some(bounce) = self.get_or_init_bounce()? {
            // SAFETY: `[dst_gpu .. dst_gpu + src.len())` is valid per caller contract.
            unsafe {
                self.stage_all_with_bounce(
                    Some(&bounce),
                    src.len(),
                    dst_gpu,
                    stream,
                    ticket_ring,
                    |pos, buf| {
                        buf.copy_from_slice(&src[pos..pos + buf.len()]);
                        Ok(())
                    },
                )
            }
        } else {
            // SAFETY: `[dst_gpu .. dst_gpu + src.len())` is valid per caller contract,
            // and `h2d_pageable_and_sync` drains GPU completion before returning.
            unsafe { h2d_pageable_and_sync(dst_gpu, src, stream, ticket_ring) }
        }
    }

    /// Submit a batch of zero-copy pinned H2D copies under one `DeviceGuard` and one
    /// `TicketRing::stamp`, then attach the completion lease and release all `pins`.
    ///
    /// `HostStore.cache` is never held across H2D DMA or `TicketRing::stamp`. Local
    /// declaration order (`pins` -> `pin_sync` -> `guard`) guarantees LIFO unwind drops
    /// `guard` (unlocks `cache`), then `pin_sync` (synchronizes `stream`), then `pins`
    /// (releases `active_readers`), preventing both premature unpinning and self-deadlock.
    ///
    /// # Safety
    /// Every `PinnedCopy` must target a valid writable GPU buffer on `ticket_ring`'s bound
    /// device (disjoint from `HostStore` host slabs) and have a corresponding live
    /// `EntryReadPin` in `pins`.
    unsafe fn submit_pinned_h2d_batch(
        &self,
        copies: &[PinnedCopy],
        pins: Vec<EntryReadPin<'_>>,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        if copies.is_empty() {
            return Ok(0);
        }
        let mut pins = pins;
        let mut pin_sync = StreamSyncGuard::new(ticket_ring, stream);
        let ticket = {
            let _dev = DeviceGuard::enter(self.runtime.as_ref(), ticket_ring.device_id())?;
            for copy in copies {
                // SAFETY: Caller guarantees `copy.dst_gpu` is a valid writable GPU buffer
                // disjoint from `HostStore` slabs, `copy.src_host` is protected by `pins`
                // (`active_readers > 0`), and `pin_sync` synchronizes `stream` before
                // `pins` drop on error or unwind.
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        copy.dst_gpu,
                        copy.src_host,
                        copy.nbytes,
                        stream,
                    )?;
                }
                pin_sync.arm();
            }
            ticket_ring.stamp(stream)?
        };
        let mut guard = self.cache.lock();
        for copy in copies {
            guard.record_lease(copy.id, ticket_ring, stream, ticket);
        }
        for pin in pins.drain(..) {
            pin.release_locked(&mut guard);
        }
        drop(guard);
        pin_sync.disarm();
        Ok(ticket)
    }

    /// Execute a `RamCache` mutation loop that performs all `cudaHostRegister` /
    /// `cudaHostUnregister` (`AlignedRegion::allocate_pinned` / `drop`) calls strictly
    /// OUTSIDE `self.cache.lock()`, eliminating AB-BA lock inversion with worker threads.
    fn with_cache_pinned_alloc<R, F>(&self, mut op: F) -> Result<R>
    where
        F: FnMut(&mut RamCache, bool) -> Result<CacheStep<R>>,
    {
        let mut allow_new_pinned = true;
        loop {
            let (step, retired, epoch, reserved) = {
                let mut guard = self.cache.lock();
                let step = op(&mut guard, allow_new_pinned);
                let retired = guard.take_retired_chunks();
                let (_, epoch, reserved) = guard.pinned_growth_state();
                (step, retired, epoch, reserved)
            };
            drop(retired);
            match step? {
                CacheStep::Done(val) => return Ok(val),
                CacheStep::NeedPinnedChunk(cap) => {
                    match AlignedRegion::allocate_pinned(cap, Arc::clone(&self.runtime)) {
                        Ok(region) => {
                            let excess = self.cache.lock().install_pinned_chunk(region);
                            if excess.is_some() {
                                allow_new_pinned = false;
                            }
                            drop(excess);
                        }
                        Err(_) => {
                            self.cache
                                .lock()
                                .note_pinned_alloc_failed(epoch, reserved, cap);
                            allow_new_pinned = false;
                        }
                    }
                }
            }
        }
    }

    // --- Layer 4 internal helpers -------------------------------------------

    unsafe fn try_transfer_cached(
        &self,
        id: EntryId,
        nbytes: usize,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<Option<u64>> {
        let cached_hit: Option<CachedHit<'_>> =
            self.with_cache_pinned_alloc(|guard, allow_new_pinned| {
                match guard.lookup_or_promote_cached(id, nbytes, allow_new_pinned)? {
                    CacheStep::NeedPinnedChunk(cap) => Ok(CacheStep::NeedPinnedChunk(cap)),
                    CacheStep::Done(hit) => Ok(CacheStep::Done(hit.map(|hit_ptr| {
                        let pin = EntryReadPin::acquire(&self.cache, guard, id);
                        match hit_ptr {
                            CachedHitPtr::Pinned(src_host) => CachedHit::Pinned(
                                PinnedCopy {
                                    id,
                                    dst_gpu,
                                    src_host,
                                    nbytes,
                                },
                                pin,
                            ),
                            CachedHitPtr::Pageable(src_host) => CachedHit::Pageable(src_host, pin),
                        }
                    }))),
                }
            })?;

        let Some(hit) = cached_hit else {
            return Ok(None);
        };
        let ticket = match hit {
            CachedHit::Pinned(copy, pin) => {
                // SAFETY: `copy.dst_gpu` is valid per caller contract and `pin` holds
                // `active_readers > 0` protecting `copy.src_host` until lease attachment.
                unsafe { self.submit_pinned_h2d_batch(&[copy], vec![pin], stream, ticket_ring)? }
            }
            CachedHit::Pageable(src_ptr, _pin) => {
                // SAFETY: `_pin` holds `active_readers > 0`, protecting `src_ptr`
                // until `stream_slice_to_gpu` finishes reading it.
                let src_slice = unsafe { std::slice::from_raw_parts(src_ptr, nbytes) };
                // SAFETY: `[dst_gpu .. dst_gpu + nbytes)` is valid per caller contract.
                unsafe { self.stream_slice_to_gpu(src_slice, dst_gpu, stream, ticket_ring)? }
            }
        };
        Ok(Some(ticket))
    }

    unsafe fn stream_uncached_to_gpu(
        &self,
        reg: &RegisteredEntry,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        self.cache.lock().record_stats(0, 0, 1);
        if let EntryBacking::Memory(bytes) = &reg.backing {
            // SAFETY: `[dst_gpu .. dst_gpu + bytes.len())` is valid per caller contract.
            return unsafe { self.stream_slice_to_gpu(bytes, dst_gpu, stream, ticket_ring) };
        }
        let bounce = self.get_or_init_bounce()?;
        // SAFETY: `[dst_gpu .. dst_gpu + reg.nbytes())` is valid per caller contract.
        unsafe {
            self.stage_all_with_bounce(
                bounce.as_deref(),
                reg.nbytes(),
                dst_gpu,
                stream,
                ticket_ring,
                |pos, buf| self.read_backing_range_into(reg, pos, buf),
            )
        }
    }

    fn read_cpu_region_inner(
        &self,
        dst: &mut [u8],
        targets: &[(EntryId, usize)],
        mode: CpuReadMode,
    ) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        let ranged = {
            let guard = self.cache.lock();
            let mut out = Vec::with_capacity(targets.len());
            for &(id, dst_offset) in targets {
                let len = guard.entry_nbytes(id)?;
                out.push(CpuReadRange {
                    id,
                    src_offset: 0,
                    dst_offset,
                    len,
                });
            }
            out
        };
        read_ranges_gpu_api_free(&self.cache, &self.reader, dst, &ranged, mode)
    }

    fn resolve_sorted_gpu_targets(
        &self,
        dst_nbytes: usize,
        targets: &[(EntryId, usize)],
    ) -> Result<Vec<ResolvedGpuItem>> {
        let mut resolved: Vec<ResolvedGpuItem> = Vec::with_capacity(targets.len());
        {
            let guard = self.cache.lock();
            for &(id, offset) in targets {
                let nbytes = guard.entry_nbytes(id)?;
                let end = offset.checked_add(nbytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("GPU target offset + entry size overflowed".into())
                })?;
                if end > dst_nbytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "GPU target range [{offset}..{end}) exceeds region length {dst_nbytes}"
                    )));
                }
                if nbytes == 0 {
                    continue;
                }
                resolved.push(ResolvedGpuItem {
                    id,
                    offset,
                    nbytes,
                    is_pinned: guard.is_pinned_cached(id),
                });
            }
        }
        if resolved.len() > 1 {
            resolved.sort_unstable_by_key(|it| it.offset);
            for pair in resolved.windows(2) {
                if pair[0].offset + pair[0].nbytes > pair[1].offset {
                    return Err(LoaderError::InvalidArgument(format!(
                        "overlapping GPU region targets: [{}..{}) and [{}..{})",
                        pair[0].offset,
                        pair[0].offset + pair[0].nbytes,
                        pair[1].offset,
                        pair[1].offset + pair[1].nbytes,
                    )));
                }
            }
        }
        Ok(resolved)
    }

    unsafe fn transfer_pinned_region_run(
        &self,
        items: &[ResolvedGpuItem],
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        outer_sync: &mut StreamSyncGuard<'_>,
    ) -> Result<u64> {
        let mut last_ticket = 0u64;
        let mut copies: Vec<PinnedCopy> = Vec::with_capacity(items.len());
        let mut pins: Vec<EntryReadPin<'_>> = Vec::with_capacity(items.len());
        let mut fallbacks: Vec<ResolvedGpuItem> = Vec::new();
        {
            let mut guard = self.cache.lock();
            for &it in items {
                if let Some(src_host) = guard.lookup_pinned_hit(it.id, it.nbytes) {
                    pins.push(EntryReadPin::acquire(&self.cache, &mut guard, it.id));
                    copies.push(PinnedCopy {
                        id: it.id,
                        dst_gpu: dst_gpu + it.offset,
                        src_host,
                        nbytes: it.nbytes,
                    });
                } else {
                    fallbacks.push(it);
                }
            }
        }
        if !copies.is_empty() {
            // SAFETY: Every `PinnedCopy` lies in caller's verified disjoint GPU region and is
            // guarded by a matching `EntryReadPin` in `pins`.
            let t = unsafe { self.submit_pinned_h2d_batch(&copies, pins, stream, ticket_ring)? };
            if t != 0 {
                outer_sync.arm();
                last_ticket = last_ticket.max(t);
            }
        }
        for it in fallbacks {
            // SAFETY: `[dst_gpu + it.offset .. +it.nbytes)` lies inside caller's GPU region.
            let t = unsafe {
                self.transfer_to_gpu_with_ring(it.id, dst_gpu + it.offset, stream, ticket_ring)?
            };
            if t != 0 {
                outer_sync.arm();
                last_ticket = last_ticket.max(t);
            }
        }
        Ok(last_ticket)
    }

    pub(super) fn read_backing_range_into(
        &self,
        reg: &RegisteredEntry,
        src_off: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        read_backing_range_with(&self.reader, reg, src_off, dst)
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr(*const u8);

// SAFETY: `SendConstPtr` is only used inside `parallel_memcpy_into`, where every source
// pointer is kept live and immutable for the entire duration of `IoPool::parallel_for`
// by live `EntryReadPin`s or cloned `Arc<Vec<u8>>` backings on the caller stack.
unsafe impl Send for SendConstPtr {}
// SAFETY: Same lifetime and immutability invariant as `Send` above.
unsafe impl Sync for SendConstPtr {}

#[derive(Clone, Copy)]
struct MemCopySpan {
    src: SendConstPtr,
    dst_off: usize,
    len: usize,
}

/// Copy strictly disjoint source spans into `dst`, parallelizing across `IoPool` when total
/// copy bytes exceed `PARALLEL_MEMCPY_THRESHOLD`.
///
/// # Safety
/// - Every `MemCopySpan` must have `src` readable for `len` bytes and live/immutable for the
///   full duration of this call.
/// - Every `[dst_off .. dst_off + len)` must lie within `dst` and be pairwise disjoint.
unsafe fn parallel_memcpy_into(dst: &mut [u8], spans: &[MemCopySpan]) -> Result<()> {
    if spans.is_empty() {
        return Ok(());
    }
    let total_bytes: usize = spans.iter().map(|s| s.len).sum();
    if total_bytes < PARALLEL_MEMCPY_THRESHOLD || IoPool::global().num_workers() <= 1 {
        for sp in spans {
            // SAFETY: Caller guarantees valid readable `sp.src`, in-bounds non-overlapping `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(sp.src.0, dst.as_mut_ptr().add(sp.dst_off), sp.len);
            }
        }
        return Ok(());
    }

    let mut chunks: Vec<MemCopySpan> =
        Vec::with_capacity(spans.len() + total_bytes.div_ceil(PARALLEL_MEMCPY_CHUNK_BYTES));
    for sp in spans {
        let mut off = 0usize;
        while off < sp.len {
            let take = (sp.len - off).min(PARALLEL_MEMCPY_CHUNK_BYTES);
            chunks.push(MemCopySpan {
                // SAFETY: `off + take <= sp.len`, staying within the valid source span.
                src: SendConstPtr(unsafe { sp.src.0.add(off) }),
                dst_off: sp.dst_off + off,
                len: take,
            });
            off += take;
        }
    }
    let dst_base = SendMutPtr(dst.as_mut_ptr());
    IoPool::global().parallel_for(chunks.len(), 1, |idx, _scratch| {
        let base = dst_base;
        let ch = chunks[idx];
        // SAFETY: `ch.src` is valid and immutable until `parallel_for` joins all workers;
        // every chunk's `[ch.dst_off .. ch.dst_off + ch.len)` is strictly disjoint and in bounds.
        unsafe {
            std::ptr::copy_nonoverlapping(ch.src.0, base.0.add(ch.dst_off), ch.len);
        }
        Ok(())
    })
}

/// Cache interaction mode for [`read_ranges_gpu_api_free`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum CpuReadMode {
    /// Pure CPU read (`HostStore::read_cpu_region`): reads cached hits without modifying
    /// stats, frequency, LRU, or admitting misses.
    ReadOnly,
    /// Coalesced GPU region staging (`transfer_region_to_gpu`): counts stats on hits/misses;
    /// caller runs `admit_or_promote_batch` right after with pinned slab allocation allowed.
    CountStatsOnly,
    /// `MailboxStager` worker thread (`read_cpu_ranges`): counts stats, updates frequency
    /// and LRU on hits/misses, and admits qualifying misses (full or chunked head reads)
    /// using existing pinned slabs or pageable RAM with zero GPU API calls.
    WorkerCache,
}

fn read_backing_range_with(
    reader: &DirectFileReader,
    reg: &RegisteredEntry,
    src_off: usize,
    dst: &mut [u8],
) -> Result<()> {
    let (mut mem_copies, mut file_reads) = (Vec::new(), Vec::new());
    lower_backing_range(
        reg,
        src_off,
        dst,
        0,
        dst.len(),
        &mut mem_copies,
        &mut file_reads,
    )?;
    // SAFETY: `reg` outlives `parallel_memcpy_into`; spans were validated disjoint at registration.
    unsafe { parallel_memcpy_into(dst, &mem_copies)? };
    if !file_reads.is_empty() {
        reader.read_scatter_ranges(dst, &file_reads)?;
    }
    Ok(())
}

struct PartialAdmit {
    id: EntryId,
    reg: RegisteredEntry,
    slices: Vec<(usize, usize, usize)>,
}

enum PartialAdmitPayload {
    Memory(Arc<Vec<u8>>),
    Owned(Vec<u8>),
}

impl PartialAdmitPayload {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Memory(b) => b,
            Self::Owned(b) => b,
        }
    }
}

/// Compile-time GPU-API-free ranged reader over `RamCache` (Pinned/Pageable) + `DirectFileReader`.
///
/// Never takes `&dyn GpuRuntime`, structurally guaranteeing zero CUDA/HIP runtime calls when
/// invoked inside `MailboxStager` worker threads.
fn read_ranges_gpu_api_free(
    cache: &Mutex<RamCache>,
    reader: &DirectFileReader,
    dst: &mut [u8],
    targets: &[CpuReadRange],
    mode: CpuReadMode,
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }

    let count_stats = mode != CpuReadMode::ReadOnly;
    let update_cache = mode == CpuReadMode::WorkerCache;

    let mut pins: Vec<EntryReadPin<'_>> = Vec::new();
    let mut mem_copies: Vec<MemCopySpan> = Vec::new();
    let mut misses: Vec<(EntryId, RegisteredEntry, usize, usize, usize, bool)> = Vec::new();
    let mut partial_admits: Vec<PartialAdmit> = Vec::new();
    let mut dst_ranges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    let (mut add_pinned_hits, mut add_pageable_hits) = (0u64, 0u64);

    {
        let mut guard = cache.lock();
        for &t in targets {
            let entry_len = guard.entry_nbytes(t.id)?;
            let src_end = t.src_offset.checked_add(t.len).ok_or_else(|| {
                LoaderError::InvalidArgument("source offset + length overflowed".into())
            })?;
            if src_end > entry_len {
                return Err(LoaderError::InvalidArgument(format!(
                    "source slice [{}..{src_end}) exceeds entry length {entry_len}B",
                    t.src_offset
                )));
            }
            let dst_end = t.dst_offset.checked_add(t.len).ok_or_else(|| {
                LoaderError::InvalidArgument("destination offset + length overflowed".into())
            })?;
            if dst_end > dst.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "destination slice [{}..{dst_end}) exceeds buffer length {} (read {}B)",
                    t.dst_offset,
                    dst.len(),
                    t.len,
                )));
            }
            if t.len == 0 {
                continue;
            }
            dst_ranges.push((t.dst_offset, dst_end));
            // Count frequency and cache hits once per logical entry (`src_offset == 0`),
            // matching `RamCache::lookup_mailbox_read` on CUDA zero-copy paths.
            let count_logical = count_stats && t.src_offset == 0;
            if count_logical {
                guard.record_access(t.id, entry_len);
            }
            if let Some((tier, ptr)) = guard.lookup_any_cached(t.id, update_cache) {
                if count_logical {
                    match tier {
                        RamTier::Pinned => add_pinned_hits += 1,
                        RamTier::Pageable => add_pageable_hits += 1,
                    }
                }
                pins.reserve(1);
                mem_copies.reserve(1);
                pins.push(EntryReadPin::acquire(cache, &mut guard, t.id));
                // SAFETY: `t.src_offset + t.len <= entry_len` was checked above and `ptr`
                // points to a live cached span of `entry_len` bytes pinned by `EntryReadPin`.
                let src = SendConstPtr(unsafe { ptr.add(t.src_offset) });
                mem_copies.push(MemCopySpan {
                    src,
                    dst_off: t.dst_offset,
                    len: t.len,
                });
            } else if let Some(pa) = partial_admits.iter_mut().find(|p| p.id == t.id) {
                pa.slices.push((t.src_offset, t.dst_offset, t.len));
            } else {
                let is_full = t.src_offset == 0 && t.len == entry_len;
                let reg = guard.get_backing(t.id)?;
                if update_cache
                    && !is_full
                    && t.src_offset == 0
                    && guard.should_admit_miss(t.id, entry_len, false, false)?
                {
                    partial_admits.push(PartialAdmit {
                        id: t.id,
                        reg,
                        slices: vec![(0, t.dst_offset, t.len)],
                    });
                } else {
                    misses.push((t.id, reg, t.src_offset, t.dst_offset, t.len, is_full));
                }
            }
        }
    }

    check_disjoint_ranges(&mut dst_ranges, "read_cpu_ranges")?;

    let mut file_reads: Vec<FileReadRange<'_>> = Vec::new();
    for (_, reg, src_off, dst_off, len, _) in &misses {
        lower_backing_range(
            reg,
            *src_off,
            dst,
            *dst_off,
            *len,
            &mut mem_copies,
            &mut file_reads,
        )?;
    }

    if !mem_copies.is_empty() {
        // SAFETY: Every `MemCopySpan` is backed either by a live `EntryReadPin` in `pins` or an
        // owned `Arc<Vec<u8>>` in `misses`, and `check_disjoint_ranges` + `validate_packed_fields`
        // guarantee all destination ranges are in-bounds and pairwise disjoint.
        unsafe { parallel_memcpy_into(dst, &mem_copies)? };
    }
    let no_misses = misses.is_empty() && partial_admits.is_empty();
    if !pins.is_empty() {
        let mut guard = cache.lock();
        for pin in pins {
            pin.release_locked(&mut guard);
        }
        if no_misses && (add_pinned_hits > 0 || add_pageable_hits > 0) {
            guard.record_stats(add_pinned_hits, add_pageable_hits, 0);
        }
    }

    if no_misses {
        return Ok(());
    }
    let miss_count = (misses.len() + partial_admits.len()) as u64;
    if !file_reads.is_empty() {
        reader.read_scatter_ranges(dst, &file_reads)?;
    }
    let mut admitted_partials: Vec<(EntryId, PartialAdmitPayload)> =
        Vec::with_capacity(partial_admits.len());
    for pa in partial_admits {
        if let EntryBacking::Memory(bytes) = &pa.reg.backing {
            for &(src_off, dst_off, len) in &pa.slices {
                dst[dst_off..dst_off + len].copy_from_slice(&bytes[src_off..src_off + len]);
            }
            admitted_partials.push((pa.id, PartialAdmitPayload::Memory(Arc::clone(bytes))));
            continue;
        }
        #[allow(clippy::slow_vector_initialization)]
        let mut full = Vec::new();
        if full.try_reserve_exact(pa.reg.nbytes()).is_ok() {
            full.resize(pa.reg.nbytes(), 0);
            read_backing_range_with(reader, &pa.reg, 0, &mut full)?;
            for &(src_off, dst_off, len) in &pa.slices {
                dst[dst_off..dst_off + len].copy_from_slice(&full[src_off..src_off + len]);
            }
            admitted_partials.push((pa.id, PartialAdmitPayload::Owned(full)));
        } else {
            for &(src_off, dst_off, len) in &pa.slices {
                read_backing_range_with(
                    reader,
                    &pa.reg,
                    src_off,
                    &mut dst[dst_off..dst_off + len],
                )?;
            }
        }
    }
    let retired = {
        let mut guard = cache.lock();
        if count_stats {
            guard.record_stats(add_pinned_hits, add_pageable_hits, miss_count);
        }
        if update_cache {
            let mut admit_items: Vec<(EntryId, &[u8])> = misses
                .iter()
                .filter(|(_, _, _, _, _, is_full)| *is_full)
                .map(|&(id, _, _, dst_off, len, _)| (id, &dst[dst_off..dst_off + len]))
                .collect();
            for (id, payload) in &admitted_partials {
                admit_items.push((*id, payload.as_slice()));
            }
            guard.admit_from_worker(&admit_items);
            guard.take_retired_pageable()
        } else {
            Vec::new()
        }
    };
    drop(retired);
    Ok(())
}

/// One pinned host -> GPU copy descriptor guarded by a live `EntryReadPin`.
#[derive(Clone, Copy)]
struct PinnedCopy {
    id: EntryId,
    dst_gpu: usize,
    src_host: *const u8,
    nbytes: usize,
}

/// Cache lookup outcome with RAII read pin keeping the backing host span live.
enum CachedHit<'a> {
    Pinned(PinnedCopy, EntryReadPin<'a>),
    Pageable(*const u8, EntryReadPin<'a>),
}

#[derive(Clone, Copy)]
struct ResolvedGpuItem {
    id: EntryId,
    offset: usize,
    nbytes: usize,
    is_pinned: bool,
}

fn packed_field_actual_len(field: &PackedField) -> usize {
    match &field.source {
        PackedFieldSource::File { nbytes, .. } => *nbytes,
        PackedFieldSource::Memory(src) => src.len(),
    }
}

/// Validate all `PackedField` ranges against `record_stride` and reject overlaps.
/// Returns `true` iff sorted disjoint fields tightly cover `[0..record_stride)` with no gaps.
fn validate_packed_fields(record_stride: usize, fields: &[PackedField]) -> Result<bool> {
    let (mut prev_end, mut sorted_disjoint, mut full_tight_cover) = (0usize, true, true);
    for f in fields {
        let end = f.record_offset.checked_add(f.nbytes).ok_or_else(|| {
            LoaderError::InvalidArgument("packed field offset + nbytes overflowed".into())
        })?;
        if end > record_stride {
            return Err(LoaderError::InvalidArgument(format!(
                "packed field range [{}..{end}) exceeds record_stride {record_stride}",
                f.record_offset
            )));
        }
        let actual = packed_field_actual_len(f);
        if actual > f.nbytes {
            return Err(LoaderError::InvalidArgument(format!(
                "packed field {actual}B exceeds slot field {}B",
                f.nbytes
            )));
        }
        if f.record_offset < prev_end {
            sorted_disjoint = false;
        }
        full_tight_cover &= f.record_offset == prev_end && actual == f.nbytes;
        prev_end = prev_end.max(end);
    }
    full_tight_cover &= sorted_disjoint && prev_end == record_stride;
    if !sorted_disjoint {
        let mut ranges: Vec<(usize, usize)> = fields
            .iter()
            .filter_map(|f| {
                let actual = packed_field_actual_len(f);
                (actual > 0).then_some((f.record_offset, f.record_offset + actual))
            })
            .collect();
        check_disjoint_ranges(&mut ranges, "packed record fields")?;
    }
    Ok(full_tight_cover)
}

type FileReadRange<'a> = (
    &'a FileFingerprint,
    &'a SliceLayout,
    usize,
    usize,
    usize,
    bool,
);

/// Lower logical byte range `[src_off..src_off + len)` of `reg` into `mem_copies` and
/// `file_reads` targeting `dst[dst_off..dst_off + len]`, zeroing uncovered `PackedRecord` padding.
fn lower_backing_range<'a>(
    reg: &'a RegisteredEntry,
    src_off: usize,
    dst: &mut [u8],
    dst_off: usize,
    len: usize,
    mem_copies: &mut Vec<MemCopySpan>,
    file_reads: &mut Vec<FileReadRange<'a>>,
) -> Result<()> {
    let src_end = src_off
        .checked_add(len)
        .ok_or_else(|| LoaderError::InvalidArgument("backing source offset overflowed".into()))?;
    if src_end > reg.nbytes() {
        return Err(LoaderError::InvalidArgument(format!(
            "source slice [{src_off}..{src_end}) exceeds backing length {}",
            reg.nbytes()
        )));
    }
    let dst_end = dst_off.checked_add(len).ok_or_else(|| {
        LoaderError::InvalidArgument("backing destination offset overflowed".into())
    })?;
    if dst_end > dst.len() {
        return Err(LoaderError::InvalidArgument(format!(
            "destination slice [{dst_off}..{dst_end}) exceeds buffer length {}",
            dst.len()
        )));
    }
    if len == 0 {
        return Ok(());
    }
    match &reg.backing {
        EntryBacking::File { fp, layout, nbytes } => {
            file_reads.push((
                fp.as_ref(),
                layout,
                src_off,
                dst_off,
                len,
                src_off == 0 && len == *nbytes,
            ));
        }
        EntryBacking::Memory(src) => {
            // SAFETY: `src_off + len <= src.len()` checked by caller; `reg` outlives copy.
            let ptr = SendConstPtr(unsafe { src.as_ptr().add(src_off) });
            mem_copies.push(MemCopySpan {
                src: ptr,
                dst_off,
                len,
            });
        }
        EntryBacking::PackedRecord { fields, .. } => {
            if !reg.packed_full_tight_cover {
                dst[dst_off..dst_off + len].fill(0);
            }
            for f in fields {
                let actual = packed_field_actual_len(f);
                if actual == 0 {
                    continue;
                }
                let (f_start, f_end) = (f.record_offset, f.record_offset + actual);
                if f_end > src_off && f_start < src_end {
                    let lo = src_off.max(f_start);
                    let hi = src_end.min(f_end);
                    let (take, in_field, in_dst) =
                        (hi - lo, lo - f_start, dst_off + (lo - src_off));
                    match &f.source {
                        PackedFieldSource::Memory(src) => {
                            // SAFETY: `in_field + take <= actual == src.len()`; `reg` outlives copy.
                            let ptr = SendConstPtr(unsafe { src.as_ptr().add(in_field) });
                            mem_copies.push(MemCopySpan {
                                src: ptr,
                                dst_off: in_dst,
                                len: take,
                            });
                        }
                        PackedFieldSource::File { fp, layout, .. } => {
                            file_reads.push((fp.as_ref(), layout, in_field, in_dst, take, false));
                        }
                    }
                }
            }
        }
        EntryBacking::State { .. } => {
            return Err(LoaderError::State(
                "state entry missing from HostStore RAM cache".into(),
            ));
        }
    }
    Ok(())
}
