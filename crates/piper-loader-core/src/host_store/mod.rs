//! Unified 3-tier Host Store (`HostStore`) for read-only weights and mutable runtime state:
//!
//! - **Layer 1 (`entry`, `ram_cache::chunk_arena`, `io_ring`, `DirectFileReader`):** Entry
//!   descriptors & validators, page-aligned pinned/pageable chunk allocator (private to
//!   `ram_cache`), sticky pre-pinned bounce ring, and direct scatter file reader.
//! - **Layer 2 (`ram_cache`):** Pure pinned/pageable RAM cache state machine (3-bit decaying
//!   frequency scoreboard on `RegisteredEntry` + O(1) LRU tiers + `EntryReadLease` refcounting
//!   + non-discardable `EntryBacking::State`) with zero H2D DMA or file I/O under its mutex.
//! - **Layer 3 (`cpu_read`, `gpu_transfer`, `mailbox_stager`, `state_map`):** Compile-time
//!   GPU-API-free CPU ranged reader (`read_ranges_gpu_api_free`), single-owner pinned batch
//!   H2D and bounce-or-pageable staging (`gpu_transfer`), bidirectional `HostMailbox`
//!   background worker (`MailboxStager`), and mutable state-entry map (`HostStateMap`).
//! - **Layer 4 (Public API below):** Entry/state lifecycle, budget/chunk control, ticket rings,
//!   and CPU/GPU transfer orchestration composing Layers 1–3.

mod cpu_read;
mod entry;
mod gpu_transfer;
mod io_ring;
mod mailbox_stager;
mod ram_cache;
mod state_map;

pub use self::entry::{
    DEFAULT_CHUNK_BYTES, DEFAULT_IO_BUFFER_BYTES, DEFAULT_NUM_IO_BUFFERS, EntryBacking, EntryId,
    HostStoreConfig, HostStoreStats, PackedField, PackedFieldSource,
};
pub use self::mailbox_stager::{
    MAILBOX_ALIGNMENT, MAILBOX_OFF_ACK_SEQ, MAILBOX_OFF_DONE_SEQ, MAILBOX_OFF_FETCH_ITEMS,
    MAILBOX_OFF_FLAGS, MAILBOX_OFF_FREE_GEN, MAILBOX_OFF_NUM_EVICT, MAILBOX_OFF_NUM_FETCH,
    MAILBOX_OFF_NUM_SLABS, MAILBOX_OFF_PROMOTED_MASK, MAILBOX_OFF_REQ_SEQ, MAILBOX_OFF_STATUS,
    MAILBOX_OFF_TAG, MailboxConfig, MailboxStager, MailboxTargetSpec, mailbox_slot_layout,
};
pub use self::state_map::HostStateMap;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use self::cpu_read::{CpuReadMode, read_backing_range_with, read_ranges_gpu_api_free};
use self::entry::{CpuReadRange, RegisteredEntry};
#[cfg(test)]
use self::gpu_transfer::{MAX_GPU_COALESCE_GAP, MAX_PINNED_DMA_BATCH};
use self::io_ring::IoBufferRing;
use self::ram_cache::{CacheStep, RamCache, UnregisterStep};
#[cfg(test)]
use self::ram_cache::{EntryReadLease, ReadOrBacking};
use crate::direct_io::DirectFileReader;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuRuntime;
use crate::host_memory::{AlignedRegion, SPAN_ALIGNMENT, checked_align_span};
use crate::ticket_ring::{DEFAULT_RING_CAPACITY, TicketRing};

/// Unified 3-tier Host Store shared across models, `StateCache`s, and 1–4 local GPUs.
///
/// - **Pinned RAM:** Portable pre-pinned chunks (mapped for zero-copy GPU reads/writes
///   on CUDA) gated by decaying 3-bit frequency + LRU.
/// - **Pageable RAM:** OS-managed pageable overflow chunks for both discardable weights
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
    pub fn sync_ticket(&self, ticket: u64, device_id: Option<i32>) -> Result<()> {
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
    fn is_ticket_complete(&self, ticket: u64, device_id: Option<i32>) -> Result<bool> {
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

    /// Insert an unowned mutable `State` entry (internal test helper; production callers use
    /// [`HostStateMap`]).
    #[cfg(test)]
    pub(in crate::host_store) fn insert_state(&self, data: &[u8], cooled: bool) -> Result<EntryId> {
        self.insert_state_owned(data, cooled, 0)
    }

    pub(in crate::host_store) fn insert_state_owned(
        &self,
        data: &[u8],
        cooled: bool,
        state_owner: u64,
    ) -> Result<EntryId> {
        self.with_cache_pinned_alloc(|guard, allow_new_pinned| {
            guard.insert_state(data, cooled, state_owner, allow_new_pinned, true, &[])
        })
    }

    pub(in crate::host_store) fn alloc_state_res_id(&self) -> u64 {
        self.cache.lock().alloc_state_res_id()
    }

    pub(in crate::host_store) fn set_state_reservation(
        &self,
        res_id: u64,
        entry_bytes: usize,
        count: usize,
    ) {
        self.cache
            .lock()
            .set_state_reservation(res_id, entry_bytes, count);
        if entry_bytes > 0 && count > 0 {
            self.reserve_pinned_chunks(&[]);
        }
    }

    pub(in crate::host_store) fn clear_state_reservation(&self, res_id: u64) {
        self.cache.lock().set_state_reservation(res_id, 0, 0);
    }

    /// Overwrite an existing idle `State` entry in place (used by [`HostStateMap`]).
    pub(in crate::host_store) fn overwrite_state(
        &self,
        id: EntryId,
        data: &[u8],
        cooled: bool,
    ) -> Result<()> {
        self.cache.lock().overwrite_state(id, data, cooled, true)
    }

    /// Copy the current bytes of a live `State` entry into `dst` (used by [`HostStateMap`]).
    pub(in crate::host_store) fn read_state_into(&self, id: EntryId, dst: &mut [u8]) -> Result<()> {
        self.cache.lock().read_state_into(id, dst)
    }

    /// Delete a `State` entry once any in-flight readers or DMA leases complete (internal test helper).
    #[cfg(test)]
    pub(in crate::host_store) fn delete_state(&self, id: EntryId) -> Result<()> {
        self.unregister_entry(id)
    }

    /// Non-blocking batch delete for `HostStateMap`-owned `State` entries: immediately frees
    /// idle spans, and for any entry with a leaked active reader (e.g. after failed
    /// `device_synchronize`) unregisters it without spin-hanging or freeing memory under DMA.
    pub(in crate::host_store) fn delete_states_nonblocking(&self, ids: &[EntryId]) {
        if ids.is_empty() {
            return;
        }
        let mut guard = self.cache.lock();
        for &id in ids {
            guard.delete_state_no_gpu_api(id);
        }
    }

    pub fn entry_bytes(&self, id: EntryId) -> Result<usize> {
        self.cache.lock().entry_bytes(id)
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

    fn reserve_pinned_chunks(&self, ids: &[EntryId]) {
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

    /// Best-effort pre-reservation of pinned RAM chunks sized to pack unique registered `ids`
    /// plus active `HostStateMap` reservations (clamped to `max_pinned_bytes` and growing on
    /// top of active entries held by other models) so `MailboxStager` workers can cache misses
    /// without invoking `host_register`.
    pub fn reserve_pinned_for(&self, ids: &[EntryId]) {
        if !ids.is_empty() {
            self.reserve_pinned_chunks(ids);
        }
    }

    /// Read multiple `(entry_id, dst_offset)` targets into `dst` in parallel
    /// via `DirectFileReader::read_scatter_ranges` without admitting copies into RAM.
    pub fn read_cpu_region(&self, dst: &mut [u8], targets: &[(EntryId, usize)]) -> Result<()> {
        self.read_cpu_region_inner(dst, targets, CpuReadMode::ReadOnly)
    }

    /// Read ranged entry slices into `dst` from Pinned RAM, Pageable RAM, or Direct
    /// NVMe without touching [`GpuRuntime`], updating frequency/LRU and admitting
    /// qualifying misses (including segmented head reads) into existing pinned chunks or
    /// pageable RAM.
    ///
    /// Safe to invoke inside `MailboxStager` background threads: delegates to a free
    /// function that takes only `(&Mutex<RamCache>, &DirectFileReader)`, enforcing at
    /// compile time that zero CUDA/HIP APIs can ever be called.
    pub(in crate::host_store) fn read_cpu_ranges(
        &self,
        dst: &mut [u8],
        targets: &[CpuReadRange],
    ) -> Result<()> {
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
        // Drop emptied chunks (`host_unregister`) strictly outside `self.cache.lock()`.
        drop(retired);
        res?;
        if max_pinned_bytes == 0 {
            self.try_release_idle_bounce()?;
        } else if self.cache.lock().has_state_reservations() {
            self.reserve_pinned_chunks(&[]);
        }
        Ok(())
    }

    /// Clear all idle discardable cached entries, trim empty chunks, and release
    /// the bounce ring if idle (live `State` entries remain intact).
    pub fn clear_idle(&self) -> Result<()> {
        let (res, retired) = {
            let mut guard = self.cache.lock();
            let res = guard.clear_idle();
            let retired = guard.take_retired_chunks();
            (res, retired)
        };
        // Drop emptied chunks (`host_unregister`) strictly outside `self.cache.lock()`.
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
                let len = guard.entry_bytes(id)?;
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

    fn read_backing_range_into(
        &self,
        reg: &RegisteredEntry,
        src_off: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        read_backing_range_with(&self.reader, reg, src_off, dst)
    }
}
