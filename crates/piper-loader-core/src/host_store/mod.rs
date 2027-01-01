//! Unified 3-tier Host Store (`HostStore`) for read-only weights, plus standalone
//! `MailboxStager` and `HostStateMap`:
//!
//! - **Layer 1 (`entry`, `ram_cache::chunk_arena`, `transfer_guard`, `DirectFileReader`):** Entry
//!   descriptors & validators, page-aligned pinned/pageable chunk allocator (private to
//!   `ram_cache`), H2D lease/sync guards, and direct scatter file reader.
//! - **Layer 2 (`ram_cache`):** Pure discardable read-only pinned/pageable RAM cache state machine
//!   (3-bit decaying frequency scoreboard on `RegisteredEntry` + O(1) LRU tiers + `EntryReadLease`
//!   refcounting) with zero H2D DMA or file I/O under its mutex.
//! - **Layer 3 (`cpu_read`, `gpu_transfer`, `mailbox_stager`, `state_map`):** Compile-time
//!   GPU-API-free CPU ranged reader (`read_ranges_gpu_api_free`), main-thread pinned batch
//!   H2D and cold staging (`gpu_transfer`), bidirectional `HostMailbox` background worker
//!   (`MailboxStager`), and standalone slab-pooled state store (`HostStateMap`).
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
    DEFAULT_CHUNK_BYTES, EntryBacking, EntryId, HostStoreConfig, HostStoreStats, PackedField,
    PackedFieldSource,
};
pub use self::mailbox_stager::{
    MailboxConfig, MailboxStager, MailboxTargetSpec, WeightSlabSpec, WeightSpan,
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
use self::gpu_transfer::MAX_PINNED_DMA_BATCH;
use self::prefetcher::Prefetcher;
use self::ram_cache::{CacheStep, RamCache, UnregisterStep};
#[cfg(test)]
use self::ram_cache::{EntryReadLease, ReadOrBacking};
use crate::direct_io::DirectFileReader;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuRuntime;
use crate::host_memory::{SPAN_ALIGNMENT, checked_align_span};
use crate::ticket_ring::{DEFAULT_RING_CAPACITY, TicketRing};

/// Unified 3-tier Host Store for read-only weights shared across models and 1–4 local GPUs.
///
/// - **Pinned RAM:** Portable pre-pinned chunks (mapped for zero-copy GPU reads
///   on CUDA & ROCm/HIP) gated by decaying 3-bit frequency + LRU.
/// - **Pageable RAM:** OS-managed pageable overflow chunks for discardable weights.
pub struct HostStore {
    runtime: Arc<dyn GpuRuntime>,
    // Declared before `cache`/`reader` so `Prefetcher::drop` stops and joins the background
    // worker before `RamCache::drop` tears down chunk arenas.
    prefetcher: Prefetcher,
    reader: Arc<DirectFileReader>,
    cache: Arc<Mutex<RamCache>>,
    ticket_rings: Mutex<HashMap<i32, Arc<TicketRing>>>,
}

impl HostStore {
    pub fn new(runtime: Arc<dyn GpuRuntime>, config: HostStoreConfig) -> Result<Self> {
        let aligned_chunk_bytes = checked_align_span(config.chunk_bytes.max(SPAN_ALIGNMENT))
            .ok_or_else(|| {
                LoaderError::InvalidArgument("chunk_bytes exceeds maximum aligned span size".into())
            })?;
        let reader = Arc::new(DirectFileReader::new(config.direct_io));
        let cache = Arc::new(Mutex::new(RamCache::new(&config, aligned_chunk_bytes)));
        let prefetcher = Prefetcher::new(Arc::clone(&cache), Arc::clone(&reader));
        Ok(Self {
            runtime,
            prefetcher,
            reader,
            cache,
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
            Some(device) if device < 0 => Err(LoaderError::InvalidArgument(format!(
                "device_id must be >= 0, got {device}"
            ))),
            Some(device) => Ok(device),
            None => self.runtime.get_device(),
        }
    }

    /// Return (lazily creating and caching) this store's per-device `TicketRing`.
    ///
    /// When `device_id` is `None`, resolves to `runtime.get_device()`.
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

    /// Lock-free completed ticket watermark for `device_id` (pure atomic read with zero GPU
    /// API calls when `device_id` is `Some(_)`; `None` queries `runtime.get_device()`).
    #[must_use]
    pub fn get_completed_watermark(&self, device_id: Option<i32>) -> u64 {
        let Ok(device) = self.resolve_device_id(device_id) else {
            return 0;
        };
        let ring = self.ticket_rings.lock().get(&device).cloned();
        ring.map_or(0, |ring| ring.completed_watermark())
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
        let registered = RegisteredEntry::validate(backing)?;
        Ok(self.cache.lock().register(registered))
    }

    /// Unregister an entry and release its cached span once all in-flight DMA
    /// leases and readers complete.
    pub fn unregister_entry(&self, id: EntryId) -> Result<()> {
        self.cache.lock().start_unregister(id);
        self.prefetcher.clear_and_wait_entry(id);
        loop {
            match self.cache.lock().poll_unregister(id)? {
                UnregisterStep::Removed => return Ok(()),
                UnregisterStep::Wait {
                    leases,
                    has_readers,
                } => {
                    for lease in leases {
                        lease.synchronize_host()?;
                    }
                    if has_readers {
                        std::thread::yield_now();
                    }
                }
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
    /// active loaders. When `prefetch_bytes > 0`, the first `num_prefetch_groups` groups receive
    /// rolling Disk-prefetch headroom (pinned first) without restricting adaptive promotion for
    /// trailing non-prefetch groups (such as MoE slices).
    pub fn set_tier_groups(
        &self,
        owner_id: u64,
        groups: Vec<Vec<EntryId>>,
        prefetch_bytes: usize,
        num_prefetch_groups: usize,
    ) {
        let retired = {
            let mut guard = self.cache.lock();
            guard.set_tier_groups(owner_id, groups, prefetch_bytes, num_prefetch_groups);
            guard.take_retired_pageable()
        };
        drop(retired);
    }

    /// Remove an owner's active Step-1 tier-group plan, cancel its pending background prefetch,
    /// and recompute remaining owners' placement.
    pub fn clear_tier_groups(&self, owner_id: u64) {
        self.prefetcher.clear_owner(owner_id);
        self.cache.lock().clear_tier_groups(owner_id);
    }

    /// Submit a non-blocking background disk-to-RAM prefetch hint scoped to `owner_id`.
    pub fn prefetch_entries(&self, owner_id: u64, entry_ids: Vec<EntryId>) {
        self.prefetcher.prefetch_entries(owner_id, entry_ids);
    }

    /// Scan ordered upcoming entry groups, skipping persistently cached groups (`!ephemeral`),
    /// synchronize any in-flight H2D leases on already-consumed ephemeral headroom entries for
    /// `device_id` so the GPU-API-free worker can recycle their chunks immediately, and submit a
    /// background prefetch for the upcoming non-persistent group(s) up to `max_bytes`.
    pub fn prefetch_entry_groups(
        &self,
        owner_id: u64,
        groups: &[Vec<EntryId>],
        max_bytes: usize,
        device_id: Option<i32>,
    ) {
        if groups.is_empty() {
            self.prefetcher.clear_owner(owner_id);
            return;
        }
        let (target_ids, ephemeral_leases) = {
            let mut guard = self.cache.lock();
            if guard.pinned_effective_max_bytes() == 0 && guard.pageable_max_bytes() == 0 {
                (None, Vec::new())
            } else {
                let mut window_ids: Vec<EntryId> = Vec::new();
                let mut window_bytes: usize = 0;
                for group in groups {
                    if group.is_empty() || guard.is_all_persistently_cached(group) {
                        continue;
                    }
                    let group_bytes: usize = group
                        .iter()
                        .filter_map(|&id| guard.get_entry_bytes(id).ok())
                        .filter(|&nbytes| nbytes > 0)
                        .filter_map(checked_align_span)
                        .fold(0usize, usize::saturating_add);
                    if group_bytes == 0 {
                        continue;
                    }
                    if !window_ids.is_empty()
                        && window_bytes.saturating_add(group_bytes) > max_bytes
                    {
                        break;
                    }
                    window_ids.extend_from_slice(group);
                    window_bytes = window_bytes.saturating_add(group_bytes);
                    if window_bytes >= max_bytes {
                        break;
                    }
                }
                if window_ids.is_empty() || guard.is_all_cached(&window_ids) {
                    (None, Vec::new())
                } else {
                    let mut sorted_window = window_ids.clone();
                    sorted_window.sort_unstable();
                    sorted_window.dedup();
                    let leases = guard.collect_ephemeral_leases_outside(&sorted_window, device_id);
                    (Some(window_ids), leases)
                }
            }
        };
        let Some(ids) = target_ids else {
            self.prefetcher.clear_owner(owner_id);
            return;
        };
        for lease in ephemeral_leases {
            let _ = lease.synchronize_host();
        }
        self.prefetcher.prefetch_entries(owner_id, ids);
    }

    /// Cancel any queued or in-progress background prefetch belonging strictly to `owner_id`.
    pub fn clear_prefetch(&self, owner_id: u64) {
        self.prefetcher.clear_owner(owner_id);
    }

    /// Return `true` when every non-empty `id` in `ids` is currently cached in host RAM.
    #[cfg(test)]
    #[must_use]
    pub(super) fn is_all_cached(&self, ids: &[EntryId]) -> bool {
        self.cache.lock().is_all_cached(ids)
    }

    /// Return `true` when every non-empty `id` in `ids` is persistently cached (not ephemeral).
    #[cfg(test)]
    #[must_use]
    pub(super) fn is_all_persistently_cached(&self, ids: &[EntryId]) -> bool {
        self.cache.lock().is_all_persistently_cached(ids)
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
    /// via `DirectFileReader::read_scatter_ranges` without admitting copies into RAM.
    pub fn read_cpu_region(
        &self,
        destination: &mut [u8],
        targets: &[(EntryId, usize)],
    ) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        let ranged = {
            let guard = self.cache.lock();
            let mut out = Vec::with_capacity(targets.len());
            for &(id, destination_offset) in targets {
                let size_bytes = guard.get_entry_bytes(id)?;
                out.push(CpuReadRange {
                    id,
                    source_offset: 0,
                    destination_offset,
                    size_bytes,
                });
            }
            out
        };
        read_ranges_gpu_api_free(
            &self.cache,
            &self.reader,
            destination,
            &ranged,
            CpuReadMode::ReadOnly,
        )?;
        Ok(())
    }

    /// Read ranged entry slices into `destination` from Pinned RAM, Pageable RAM, or Direct
    /// NVMe without touching [`GpuRuntime`], updating frequency/LRU and admitting
    /// qualifying misses (including segmented head reads) into existing pinned chunks or
    /// pageable RAM.
    ///
    /// Safe to invoke inside `MailboxStager` background threads: delegates to a free
    /// function that takes only `(&Mutex<RamCache>, &DirectFileReader)`, enforcing at
    /// compile time that zero CUDA/HIP APIs can ever be called.
    pub(in crate::host_store) fn read_cpu_ranges(
        &self,
        destination: &mut [u8],
        targets: &[CpuReadRange],
    ) -> Result<()> {
        read_ranges_gpu_api_free(
            &self.cache,
            &self.reader,
            destination,
            targets,
            CpuReadMode::WorkerCache,
        )?;
        Ok(())
    }

    /// Adjust pinned and pageable RAM ceilings, evicting idle entries down to the new budgets.
    pub fn set_budgets(&self, max_pinned_bytes: usize, max_pageable_bytes: usize) -> Result<()> {
        let _drain_guard = self.prefetcher.start_drain();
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
        let _drain_guard = self.prefetcher.start_drain();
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
