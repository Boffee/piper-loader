//! Unified 3-tier Host Store (`HostStore`) for read-only weights, plus standalone
//! `MailboxStager` and `HostStateMap`:
//!
//! - **Layer 1 (`entry`, `ram_cache::chunk_arena`, `transfer_guard`, `DirectFileReader`):** Entry
//!   descriptors & normalized field backings, GPU-pinned chunk allocator (private to `ram_cache`),
//!   H2D lease/sync guards, and direct scatter file reader.
//! - **Layer 2 (`ram_cache`):** Pure discardable read-only pinned/pageable RAM cache state machine
//!   (unified `entries` table, 3-bit decaying frequency scoreboard, O(1) LRU + separate rolling
//!   prefetch accounting, `EntryReadLease`, `UnpublishedSpanGuard`) with zero H2D DMA or file I/O
//!   under its mutex.
//! - **Layer 3 (`cpu_read`, `gpu_transfer`, `prefetcher`, `mailbox_stager`, `state_map`):**
//!   Compile-time GPU-API-free CPU ranged reader, direct unpublished-span GPU batch transfer,
//!   single-mutex background prefetcher, bidirectional `HostMailbox` worker, and standalone
//!   slab-pooled state store.
//! - **Layer 4 (Public API below):** Entry lifecycle, budget/chunk control, ticket rings,
//!   and CPU/GPU transfer orchestration composing Layers 1–3.

mod cpu_read;
mod entry;
mod gpu_transfer;
mod mailbox_stager;
mod prefetcher;
mod ram_cache;
mod state_map;
mod transfer_guard;

pub use self::entry::{
    DEFAULT_CHUNK_BYTES, EntryBacking, EntryId, EntrySpan, HostStoreConfig, HostStoreStats,
    PackedField, PackedFieldSource,
};
pub use self::mailbox_stager::{MailboxConfig, MailboxStager, MailboxTargetSpec, WeightSlabSpec};
pub use self::state_map::HostStateMap;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

use self::cpu_read::{
    read_backing_range_with, read_ranges_gpu_api_free, read_region_raw_gpu_api_free,
};
use self::entry::RegisteredEntry;
#[cfg(test)]
use self::gpu_transfer::MAX_PINNED_DMA_BATCH;
use self::prefetcher::Prefetcher;
use self::ram_cache::{CacheStep, RamCache};
#[cfg(test)]
use self::ram_cache::{EntryReadLease, ReadOrBacking};
use crate::direct_io::DirectFileReader;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuRuntime;
use crate::host_memory::{SPAN_ALIGNMENT, checked_align_span};
use crate::safetensors::FileTensor;
use crate::ticket_ring::{DEFAULT_RING_CAPACITY, TicketRing};

/// Unified 3-tier Host Store for read-only weights shared across models and 1–4 local GPUs.
///
/// - **Pinned RAM:** Portable pre-pinned chunks (mapped for zero-copy GPU reads
///   on CUDA & ROCm/HIP) gated by decaying 3-bit frequency + LRU.
/// - **Pageable RAM:** Byte-budgeted per-entry OS page-aligned buffers for discardable weights.
pub struct HostStore {
    runtime: Arc<dyn GpuRuntime>,
    // Declared before `cache`/`reader` so `Prefetcher::drop` stops and joins the background
    // worker before `RamCache::drop` tears down chunk arenas.
    prefetcher: Prefetcher,
    reader: Arc<DirectFileReader>,
    cache: Arc<Mutex<RamCache>>,
    unregister_condvar: Arc<Condvar>,
    ticket_rings: Mutex<HashMap<i32, Arc<TicketRing>>>,
}

impl HostStore {
    pub fn new(runtime: Arc<dyn GpuRuntime>, config: HostStoreConfig) -> Result<Self> {
        let aligned_chunk_bytes = checked_align_span(config.chunk_bytes.max(SPAN_ALIGNMENT))
            .ok_or_else(|| {
                LoaderError::InvalidArgument("chunk_bytes exceeds maximum aligned span size".into())
            })?;
        let reader = Arc::new(DirectFileReader::new(config.direct_io));
        let unregister_condvar = Arc::new(Condvar::new());
        let cache = Arc::new(Mutex::new(RamCache::new(
            &config,
            aligned_chunk_bytes,
            Arc::clone(&unregister_condvar),
        )));
        let prefetcher = Prefetcher::new(Arc::clone(&cache), Arc::clone(&reader));
        Ok(Self {
            runtime,
            prefetcher,
            reader,
            cache,
            unregister_condvar,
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

    pub fn resolve_device_id(&self, device_id: Option<i32>) -> Result<i32> {
        match device_id {
            Some(device) if device < 0 => Err(LoaderError::InvalidArgument(format!(
                "device_id must be >= 0, got {device}"
            ))),
            Some(device) => Ok(device),
            None => self.runtime.get_device(),
        }
    }

    /// Return (lazily creating and caching) this store's per-device `TicketRing`.
    ///
    /// Rings live for the lifetime of `HostStore` (never dropped by `clear_idle`)
    /// so ticket numbers stay strictly monotonic per device.
    fn get_ticket_ring(&self, device_id: Option<i32>) -> Result<Arc<TicketRing>> {
        let device = self.resolve_device_id(device_id)?;
        let mut rings = self.ticket_rings.lock();
        if let Some(ring) = rings.get(&device) {
            return Ok(Arc::clone(ring));
        }
        let ring = Arc::new(TicketRing::new(
            Arc::clone(&self.runtime),
            DEFAULT_RING_CAPACITY,
            device,
        )?);
        rings.insert(device, Arc::clone(&ring));
        Ok(ring)
    }

    /// Block the host thread until `ticket` on `device_id` has finished on the GPU.
    pub fn synchronize_ticket(&self, ticket: u64, device_id: Option<i32>) -> Result<()> {
        let device = self.resolve_device_id(device_id)?;
        if ticket == 0 {
            return Ok(());
        }
        let ring = self.ticket_rings.lock().get(&device).cloned();
        if let Some(ring) = ring {
            ring.synchronize_host(ticket)?;
        }
        Ok(())
    }

    /// Lock-free ticket completion check for `(device_id, ticket)` (pure atomic read with zero
    /// GPU API calls when `device_id` is `Some(_)`; `None` queries `runtime.get_device()`).
    #[must_use]
    pub fn is_ticket_known_complete(&self, device_id: Option<i32>, ticket: u64) -> bool {
        if ticket == 0 {
            return true;
        }
        let Ok(device) = self.resolve_device_id(device_id) else {
            return false;
        };
        let ring = self.ticket_rings.lock().get(&device).cloned();
        ring.is_some_and(|ring| ring.is_known_complete(ticket))
    }

    /// Non-blocking check whether `ticket` on `device_id` has finished on the GPU.
    #[cfg(test)]
    fn is_ticket_complete(&self, ticket: u64, device_id: Option<i32>) -> Result<bool> {
        let device = self.resolve_device_id(device_id)?;
        if ticket == 0 {
            return Ok(true);
        }
        let ring = self.ticket_rings.lock().get(&device).cloned();
        match ring {
            Some(ring) => ring.is_complete(ticket),
            None => Ok(true),
        }
    }

    /// Validate and register a read-only weight or packed record and return its opaque `EntryId`.
    pub fn register_entry(&self, backing: EntryBacking) -> Result<EntryId> {
        let registered = RegisteredEntry::from_backing(backing)?;
        Ok(self.cache.lock().register(registered))
    }

    /// Validate and register a single- or multi-segment [`FileTensor`] directly.
    ///
    /// When `deduplicate` is `true`, identical OS-identity `(fingerprint, layout, nbytes)`
    /// registrations atomically return the existing live `EntryId` under `cache.lock()`.
    pub fn register_file_tensor(&self, tensor: &FileTensor, deduplicate: bool) -> Result<EntryId> {
        let registered = RegisteredEntry::from_file_tensor(tensor)?;
        let dedup_key = deduplicate.then(|| tensor.identity());
        Ok(self
            .cache
            .lock()
            .register_file_tensor(registered, dedup_key))
    }

    /// Unregister an entry and release its cached span once all active readers and in-flight DMA
    /// leases complete (blocking cleanly on `unregister_condvar` with zero busy-spin).
    pub fn unregister_entry(&self, id: EntryId) -> Result<()> {
        self.cache.lock().start_unregister(id);
        self.prefetcher.clear_and_wait_entry(id);
        loop {
            let leases = {
                let mut guard = self.cache.lock();
                loop {
                    match guard.finish_unregister_locked(id)? {
                        None => return Ok(()),
                        Some((true, _)) => self.unregister_condvar.wait(&mut guard),
                        Some((false, leases)) => break leases,
                    }
                }
            };
            for lease in leases {
                lease.synchronize_host()?;
            }
        }
    }

    pub fn get_entry_bytes(&self, id: EntryId) -> Result<usize> {
        self.cache.lock().get_entry_bytes(id)
    }

    /// Read a registered entry's exact bytes into a CPU `Vec<u8>`.
    #[cfg(test)]
    fn read_cpu_bytes(&self, id: EntryId) -> Result<Vec<u8>> {
        let registered = match self.cache.lock().read_or_get_backing(id)? {
            ReadOrBacking::Cached(bytes) => return Ok(bytes),
            ReadOrBacking::Backing(registered) => registered,
        };
        let mut out = vec![0u8; registered.nbytes()];
        self.read_backing_range_into(&registered, 0, &mut out)?;
        Ok(out)
    }

    pub fn allocate_tier_group_id(&self) -> u64 {
        self.cache.lock().allocate_tier_group_id()
    }

    /// Register an ordered sequence of atomic entry groups (e.g. offloaded blocks or MoE
    /// slices in forward order) for Step-1 strided `Pinned / Pageable / Disk` placement across
    /// active loaders.
    pub fn set_tier_groups(
        &self,
        owner_id: u64,
        groups: Vec<Vec<EntryId>>,
        num_prefetch_groups: usize,
    ) {
        self.cache
            .lock()
            .set_tier_groups(owner_id, groups, num_prefetch_groups);
    }

    /// Remove an owner's active Step-1 tier-group plan, cancel its pending background prefetch,
    /// and recompute remaining owners' placement.
    pub fn clear_tier_groups(&self, owner_id: u64) {
        self.prefetcher.clear_owner(owner_id);
        self.cache.lock().clear_tier_groups(owner_id);
    }

    /// Scan ordered upcoming `entry_ids`, pack missing cached entries plus Disk-tier prefetch
    /// entries up to `RamCache`'s available prefetch capacity, synchronize any in-flight H2D
    /// leases on consumed prefetch spans for `device_id`, and submit the window to `Prefetcher`.
    pub fn prefetch_entries(&self, owner_id: u64, entry_ids: &[EntryId], device_id: Option<i32>) {
        if entry_ids.is_empty() {
            self.prefetcher.clear_owner(owner_id);
            return;
        }
        let planned = {
            let mut guard = self.cache.lock();
            guard.plan_prefetch_window(entry_ids, device_id)
        };
        let Some((window_ids, consumed_leases)) = planned else {
            self.prefetcher.clear_owner(owner_id);
            return;
        };
        for lease in consumed_leases {
            let _ = lease.synchronize_host();
        }
        self.prefetcher.prefetch_entries(owner_id, window_ids);
    }

    /// Cancel any queued or in-progress background prefetch belonging strictly to `owner_id`.
    pub fn clear_prefetch(&self, owner_id: u64) {
        self.prefetcher.clear_owner(owner_id);
    }

    /// Return `true` when every non-empty `id` in `ids` is currently cached in `RamTier::Pinned`.
    #[must_use]
    pub fn is_all_pinned(&self, ids: &[EntryId]) -> bool {
        ids.is_empty() || self.cache.lock().is_all_pinned(ids)
    }

    /// Return `true` when every non-empty `id` in `ids` is currently in host RAM (cached or
    /// prefetched).
    #[cfg(test)]
    #[must_use]
    pub(super) fn is_all_in_ram(&self, ids: &[EntryId]) -> bool {
        self.cache.lock().is_all_in_ram(ids)
    }

    /// Return `true` when every non-empty `id` in `ids` is cached (not disposable prefetch).
    #[cfg(test)]
    #[must_use]
    pub(super) fn is_all_cached(&self, ids: &[EntryId]) -> bool {
        self.cache.lock().is_all_cached(ids)
    }

    #[cfg(test)]
    pub(super) fn wait_prefetch_idle(&self) {
        self.prefetcher.wait_idle();
    }

    /// Cool `ids` in the frequency scoreboard (`frequency = 0`) without evicting cached bytes.
    pub fn cool_entries(&self, ids: &[EntryId]) {
        if ids.is_empty() {
            return;
        }
        self.cache.lock().cool_entries(ids);
    }

    /// Best-effort pre-reservation of pinned RAM chunks sized to pack unique registered `ids`
    /// (clamped to `max_pinned_bytes` and growing on top of active entries held by other models)
    /// so `MailboxStager` workers can cache misses without invoking GPU pinning APIs.
    pub fn reserve_pinned_for(&self, ids: &[EntryId]) {
        if ids.is_empty() {
            return;
        }
        let (capacities, retired, mut epoch, mut reserved) = {
            let mut guard = self.cache.lock();
            guard.reset_pinned_growth_ceiling();
            guard.recompute_initial_tiers();
            if guard.pinned_effective_max_bytes() == 0 {
                return;
            }
            let capacities = guard.plan_reserve_pinned_capacities(ids);
            let retired = guard.take_retired_chunks();
            let (epoch, reserved) = guard.pinned_growth_state();
            (capacities, retired, epoch, reserved)
        };
        drop(retired);
        for capacity in capacities {
            match Arc::clone(&self.runtime).allocate_pinned_host(capacity) {
                Ok(region) => {
                    let (excess, next_epoch, next_reserved) = {
                        let mut guard = self.cache.lock();
                        let excess = guard.install_pinned_chunk(region);
                        let (epoch, reserved) = guard.pinned_growth_state();
                        (excess, epoch, reserved)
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
                        .record_pinned_allocation_failed(epoch, reserved, capacity);
                    break;
                }
            }
        }
    }

    /// Read multiple `(entry_id, destination_offset)` targets into `destination` in parallel
    /// via `DirectFileReader::read_scatter_buffers` without admitting copies into RAM.
    pub fn read_cpu_region(
        &self,
        destination: &mut [u8],
        targets: &[(EntryId, usize)],
    ) -> Result<()> {
        // SAFETY: `destination` is an exclusively borrowed valid writable byte slice of length
        // `<= isize::MAX`.
        unsafe { self.read_cpu_region_raw(destination.as_mut_ptr(), destination.len(), targets) }
    }

    /// Read multiple `(entry_id, destination_offset)` targets into sub-ranges of a raw writable
    /// CPU buffer `[destination .. destination + destination_bytes)` without reading, zeroing, or
    /// forming references to bytes outside each written `[destination_offset .. +entry_bytes)`
    /// sub-range (safe even when `destination` points to uninitialized memory such as
    /// `torch.empty` or a live partially populated slab).
    ///
    /// # Safety
    /// If `destination_bytes > 0`, `destination` must be non-null and exclusively writable for
    /// `destination_bytes <= isize::MAX` bytes for the duration of this call.
    pub unsafe fn read_cpu_region_raw(
        &self,
        destination: *mut u8,
        destination_bytes: usize,
        targets: &[(EntryId, usize)],
    ) -> Result<()> {
        // SAFETY: Preconditions forwarded directly from caller.
        unsafe {
            read_region_raw_gpu_api_free(
                &self.cache,
                &self.reader,
                destination,
                destination_bytes,
                targets,
            )
        }
    }

    /// Read ranged entry slices into `destination` from Pinned RAM, Pageable RAM, or Direct
    /// NVMe without touching [`GpuRuntime`], updating frequency/LRU and admitting
    /// qualifying misses (including segmented head reads) into existing pinned chunks or
    /// pageable RAM.
    pub(in crate::host_store) fn read_cpu_ranges(
        &self,
        destination: &mut [u8],
        targets: &[EntrySpan],
    ) -> Result<()> {
        read_ranges_gpu_api_free(&self.cache, &self.reader, destination, targets)?;
        Ok(())
    }

    /// Adjust pinned and pageable RAM ceilings, evicting idle entries down to the new budgets.
    pub fn set_budgets(&self, max_pinned_bytes: usize, max_pageable_bytes: usize) -> Result<()> {
        let _suspend_guard = self.prefetcher.suspend();
        let (result, retired) = {
            let mut guard = self.cache.lock();
            let result = guard.set_budgets(max_pinned_bytes, max_pageable_bytes);
            let retired = guard.take_retired_chunks();
            (result, retired)
        };
        // Drop emptied chunks (pinned teardown) strictly outside `self.cache.lock()`.
        drop(retired);
        result
    }

    /// Clear all idle cached entries and trim empty chunks.
    pub fn clear_idle(&self) -> Result<()> {
        let _suspend_guard = self.prefetcher.suspend();
        let (result, retired) = {
            let mut guard = self.cache.lock();
            let result = guard.clear_idle();
            let retired = guard.take_retired_chunks();
            (result, retired)
        };
        // Drop emptied chunks (pinned teardown) strictly outside `self.cache.lock()`.
        drop(retired);
        result?;
        self.reader.clear_handles();
        Ok(())
    }

    /// Return current memory accounting and hit/miss counters.
    #[must_use]
    pub fn stats(&self) -> HostStoreStats {
        self.cache.lock().stats()
    }

    /// Execute a `RamCache` mutation loop that performs all pinned host allocations and drops
    /// (`GpuRuntime::allocate_pinned_host` / `PinnedHostRegion::drop`) strictly OUTSIDE
    /// `self.cache.lock()`, eliminating AB-BA lock inversion with worker threads.
    fn with_cache_pinned_allocation<R, F>(&self, mut operation: F) -> Result<R>
    where
        F: FnMut(&mut RamCache, bool) -> Result<CacheStep<R>>,
    {
        let mut allow_new_pinned = true;
        loop {
            let (step, retired, epoch, reserved) = {
                let mut guard = self.cache.lock();
                let step = operation(&mut guard, allow_new_pinned);
                let retired = guard.take_retired_chunks();
                let (epoch, reserved) = guard.pinned_growth_state();
                (step, retired, epoch, reserved)
            };
            drop(retired);
            match step? {
                CacheStep::Done(value) => return Ok(value),
                CacheStep::NeedPinnedChunk(capacity) => {
                    match Arc::clone(&self.runtime).allocate_pinned_host(capacity) {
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
                                .record_pinned_allocation_failed(epoch, reserved, capacity);
                            allow_new_pinned = false;
                        }
                    }
                }
            }
        }
    }

    fn read_backing_range_into(
        &self,
        registered: &RegisteredEntry,
        source_offset: usize,
        destination: &mut [u8],
    ) -> Result<()> {
        read_backing_range_with(&self.reader, registered, source_offset, destination)
    }
}
