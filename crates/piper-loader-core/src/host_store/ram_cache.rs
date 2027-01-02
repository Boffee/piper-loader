//! Layer 2: Pure host RAM cache state machine (`RamCache`), RAII read lease
//! (`EntryReadLease`), and RAII unpublished-span write guard (`UnpublishedSpanGuard`).

mod access;
mod chunk_arena;
mod eviction;
mod planner;
mod state;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

#[cfg(test)]
pub(super) use self::state::ReadOrBacking;
pub(super) use self::state::{CacheStep, MAX_FREQUENCY, RamTier, UnpublishedSpan};
use self::state::{
    CachedSpan, EntryState, LiveEntry, PRIORITY_TABLE_LEN, PageableTier, PinnedTier,
    TierAccounting, TierStorage,
};
use super::entry::PlacementHint;
use super::transfer_guard::TicketLease;
use super::{EntryId, HostStoreConfig, HostStoreStats, RegisteredEntry};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{PinnedHostRegion, StreamHandle};
use crate::safetensors::FileTensorIdentity;
use crate::ticket_ring::TicketRing;

/// RAII read lease keeping a cached span alive across reads / H2D submission outside lock.
pub(super) struct EntryReadLease<'a> {
    cache: &'a Mutex<RamCache>,
    id: EntryId,
    released: bool,
}

impl<'a> EntryReadLease<'a> {
    pub(super) fn acquire(cache: &'a Mutex<RamCache>, guard: &mut RamCache, id: EntryId) -> Self {
        guard.acquire_reader(id);
        Self {
            cache,
            id,
            released: false,
        }
    }

    pub(super) fn release_locked(mut self, guard: &mut RamCache) {
        guard.release_reader(self.id, false);
        self.released = true;
    }

    /// Permanently anchor every leased span in [`RamCache`] (leak-over-UAF on GPU sync failure)
    /// while releasing `active_readers` so `unregister_entry` wakes and errors instead of hanging.
    pub(super) fn leak_all(cache: &Mutex<RamCache>, leases: &mut Vec<Self>) {
        if leases.is_empty() {
            return;
        }
        let mut guard = cache.lock();
        for mut lease in leases.drain(..) {
            guard.release_reader(lease.id, true);
            lease.released = true;
        }
    }
}

impl Drop for EntryReadLease<'_> {
    fn drop(&mut self) {
        if !self.released {
            self.cache.lock().release_reader(self.id, false);
        }
    }
}

/// RAII guard returning an uncommitted [`UnpublishedSpan`] to [`RamCache`] on cancel/err/unwind.
pub(in crate::host_store) struct UnpublishedSpanGuard<'a> {
    cache: &'a Mutex<RamCache>,
    reservation: Option<UnpublishedSpan>,
}

impl<'a> UnpublishedSpanGuard<'a> {
    pub(in crate::host_store) fn new(
        cache: &'a Mutex<RamCache>,
        reservation: UnpublishedSpan,
    ) -> Self {
        Self {
            cache,
            reservation: Some(reservation),
        }
    }

    #[inline]
    pub(in crate::host_store) fn span(&self) -> &UnpublishedSpan {
        self.reservation.as_ref().expect("reservation active")
    }

    /// Borrow exclusively owned `[0..nbytes)` destination bytes.
    ///
    /// # Safety
    /// Caller must ensure no overlapping mutable borrows of this span exist.
    #[inline]
    pub(in crate::host_store) unsafe fn get_mut_slice(&mut self) -> &mut [u8] {
        let span = self.span();
        // SAFETY: Exclusively owned `[0..allocated_bytes)` with `nbytes <= allocated_bytes`.
        unsafe { std::slice::from_raw_parts_mut(span.destination, span.nbytes) }
    }

    pub(in crate::host_store) fn take(mut self) -> UnpublishedSpan {
        self.reservation.take().expect("reservation active")
    }

    pub(in crate::host_store) fn commit(mut self, count_disk_read: bool) {
        if let Some(reservation) = self.reservation.take() {
            self.cache
                .lock()
                .commit_unpublished_span(reservation, count_disk_read);
        }
    }
}

impl Drop for UnpublishedSpanGuard<'_> {
    fn drop(&mut self) {
        if let Some(reservation) = self.reservation.take() {
            self.cache.lock().abort_unpublished_span(reservation);
        }
    }
}

/// Outcome of committing an [`UnpublishedSpan`] immediately for a GPU transfer under one lock.
pub(super) enum CommittedTransfer<'a> {
    Pinned {
        source_host: *const u8,
        lease: EntryReadLease<'a>,
    },
    Pageable {
        source_host: *const u8,
        lease: EntryReadLease<'a>,
    },
    Unpublished(UnpublishedSpanGuard<'a>),
}

/// Pure discardable host RAM cache state machine.
pub(super) struct RamCache {
    next_id: u64,
    next_tier_group_id: u64,
    lru_sequence: u64,
    bytes_since_decay: u64,
    active_unpublished_writes: usize,
    entries: HashMap<EntryId, EntryState>,
    dedup_file_tensors: HashMap<FileTensorIdentity, EntryId>,
    rolling_prefetch_ids: Vec<EntryId>,
    pinned: PinnedTier,
    pageable: PageableTier,
    tier_groups: BTreeMap<u64, planner::TierGroupPlan>,
    planned_pinned_bytes: usize,
    planned_pageable_bytes: usize,
    planned_prefetch_bytes: usize,
    unregister_condvar: Arc<Condvar>,
    pinned_hits: u64,
    pageable_hits: u64,
    disk_reads: u64,
    promotions: u64,
    demotions: u64,
    #[cfg(test)]
    pub(super) prefetch_eviction_lru_scans: usize,
}

impl RamCache {
    pub(super) fn new(
        config: &HostStoreConfig,
        aligned_chunk_bytes: usize,
        unregister_condvar: Arc<Condvar>,
    ) -> Self {
        Self {
            next_id: 1,
            next_tier_group_id: 1,
            lru_sequence: 1,
            bytes_since_decay: 0,
            active_unpublished_writes: 0,
            entries: HashMap::new(),
            dedup_file_tensors: HashMap::new(),
            rolling_prefetch_ids: Vec::new(),
            pinned: PinnedTier::new(config.max_pinned_bytes, aligned_chunk_bytes),
            pageable: PageableTier::new(config.max_pageable_bytes),
            tier_groups: BTreeMap::new(),
            planned_pinned_bytes: 0,
            planned_pageable_bytes: 0,
            planned_prefetch_bytes: 0,
            unregister_condvar,
            pinned_hits: 0,
            pageable_hits: 0,
            disk_reads: 0,
            promotions: 0,
            demotions: 0,
            #[cfg(test)]
            prefetch_eviction_lru_scans: 0,
        }
    }

    pub(super) fn pinned_effective_max_bytes(&self) -> usize {
        self.pinned.arena.effective_max_bytes()
    }

    pub(super) fn pinned_growth_state(&self) -> (u64, usize) {
        (
            self.pinned.arena.growth_epoch(),
            self.pinned.arena.reserved_bytes(),
        )
    }

    pub(super) fn record_pinned_allocation_failed(
        &mut self,
        epoch: u64,
        reserved_at_attempt: usize,
        failed_capacity: usize,
    ) {
        self.pinned
            .arena
            .record_allocation_failed(epoch, reserved_at_attempt, failed_capacity);
        self.recompute_initial_tiers();
    }

    pub(super) fn reset_pinned_growth_ceiling(&mut self) {
        self.pinned.arena.reset_growth_ceiling();
    }

    pub(super) fn install_pinned_chunk(
        &mut self,
        region: PinnedHostRegion,
    ) -> Option<PinnedHostRegion> {
        self.pinned.arena.install_chunk(region)
    }

    pub(super) fn take_retired_chunks(&mut self) -> Vec<PinnedHostRegion> {
        std::mem::take(&mut self.pinned.retired)
    }

    pub(super) fn register(&mut self, backing: RegisteredEntry) -> EntryId {
        self.register_file_tensor(backing, None)
    }

    pub(super) fn register_file_tensor(
        &mut self,
        backing: RegisteredEntry,
        dedup_key: Option<FileTensorIdentity>,
    ) -> EntryId {
        if let Some(ref key) = dedup_key
            && let Some(&existing) = self.dedup_file_tensors.get(key)
        {
            debug_assert!(self.get_live(existing).is_some());
            return existing;
        }
        let id = EntryId(self.next_id);
        self.next_id += 1;
        if let Some(ref key) = dedup_key {
            self.dedup_file_tensors.insert(key.clone(), id);
        }
        self.entries.insert(
            id,
            EntryState::Live(LiveEntry {
                backing,
                placement: PlacementHint::Pinned,
                frequency: 0,
                residency: None,
                dedup_key,
            }),
        );
        id
    }

    pub(super) fn start_unregister(&mut self, id: EntryId) {
        let Some(state) = self.entries.remove(&id) else {
            return;
        };
        match state {
            EntryState::Live(entry) => {
                if let Some(key) = entry.dedup_key
                    && self.dedup_file_tensors.get(&key) == Some(&id)
                {
                    self.dedup_file_tensors.remove(&key);
                }
                if let Some(span) = entry.residency {
                    if !span.is_rolling_prefetch && entry.frequency != 0 {
                        let bytes = span.allocated_bytes();
                        self.get_accounting_mut(span.tier()).move_priority_bytes(
                            bytes,
                            1 + entry.frequency,
                            1,
                        );
                    }
                    self.entries.insert(id, EntryState::Unregistering(span));
                }
            }
            EntryState::Unregistering(span) => {
                self.entries.insert(id, EntryState::Unregistering(span));
            }
        }
    }

    pub(super) fn finish_unregister_locked(
        &mut self,
        id: EntryId,
    ) -> Result<Option<(bool, Vec<TicketLease>)>> {
        let Some(EntryState::Unregistering(span)) = self.entries.get_mut(&id) else {
            return Ok(None);
        };
        if span.active_readers > 0 {
            return Ok(Some((true, Vec::new())));
        }
        if span.leaked {
            return Err(LoaderError::State(format!(
                "EntryId {} has a leaked GPU DMA lease after synchronization failure and cannot be unregistered",
                id.0
            )));
        }
        if !span.is_idle()? {
            return Ok(Some((false, span.in_flight.clone())));
        }
        self.evict_cached(id);
        Ok(None)
    }

    pub(super) fn get_backing(&self, id: EntryId) -> Result<RegisteredEntry> {
        self.get_live(id)
            .map(|e| e.backing.clone())
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))
    }

    pub(super) fn get_entry_bytes(&self, id: EntryId) -> Result<usize> {
        self.get_live(id)
            .map(|e| e.backing.nbytes())
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))
    }

    pub(super) fn is_pinned_cached(&self, id: EntryId) -> bool {
        self.get_live(id)
            .and_then(|e| e.residency.as_ref())
            .is_some_and(|s| s.tier() == RamTier::Pinned)
    }

    pub(super) fn record_lease(
        &mut self,
        id: EntryId,
        ring: &Arc<TicketRing>,
        stream: StreamHandle,
        ticket: u64,
    ) {
        if let Some(span) = self
            .entries
            .get_mut(&id)
            .and_then(EntryState::residency_mut)
        {
            span.record_lease(ring, stream, ticket);
        }
    }

    pub(super) fn record_stats(&mut self, pinned_hits: u64, pageable_hits: u64, disk_reads: u64) {
        self.pinned_hits += pinned_hits;
        self.pageable_hits += pageable_hits;
        self.disk_reads += disk_reads;
    }

    fn finish_tier_maintenance(&mut self) {
        self.pinned.trim_empty();
        self.compact_lru_if_needed(RamTier::Pinned);
        self.compact_lru_if_needed(RamTier::Pageable);
        self.recompute_initial_tiers();
    }

    pub(super) fn set_budgets(
        &mut self,
        max_pinned_bytes: usize,
        max_pageable_bytes: usize,
    ) -> Result<()> {
        self.pinned.arena.set_max_bytes(max_pinned_bytes);
        self.pageable.max_bytes = max_pageable_bytes;

        if self.pageable.used_bytes > max_pageable_bytes {
            for victim in self.collect_idle_victims_sorted(RamTier::Pageable, true, &[])? {
                if self.pageable.used_bytes <= max_pageable_bytes {
                    break;
                }
                self.evict_cached(victim);
            }
        }
        if self.pinned.arena.used_bytes() > max_pinned_bytes {
            for victim in self.collect_idle_victims_sorted(RamTier::Pinned, true, &[])? {
                if self.pinned.arena.used_bytes() <= max_pinned_bytes {
                    break;
                }
                self.evict_pinned_to_pageable(victim, true, &[], 0)?;
            }
        }
        self.finish_tier_maintenance();
        Ok(())
    }

    pub(super) fn clear_idle(&mut self) -> Result<()> {
        let ids: Vec<EntryId> = self
            .entries
            .iter()
            .filter_map(|(&id, s)| s.residency().is_some().then_some(id))
            .collect();
        for id in ids {
            let idle = self
                .entries
                .get_mut(&id)
                .and_then(EntryState::residency_mut)
                .map_or(Ok(false), CachedSpan::is_idle)?;
            if idle {
                self.evict_cached(id);
                if let Some(entry) = self.get_live_mut(id) {
                    entry.frequency = 0;
                }
            }
        }
        if self.pinned.accounting.num_live == 0 && self.pageable.accounting.num_live == 0 {
            self.bytes_since_decay = 0;
            for entry in self.entries.values_mut().filter_map(EntryState::live_mut) {
                entry.frequency = 0;
            }
        }
        self.pinned.arena.reset_growth_ceiling();
        self.finish_tier_maintenance();
        Ok(())
    }

    pub(super) fn stats(&self) -> HostStoreStats {
        HostStoreStats {
            pinned_used_bytes: self.pinned.arena.used_bytes(),
            pinned_reserved_bytes: self.pinned.arena.reserved_bytes(),
            pageable_used_bytes: self.pageable.used_bytes,
            pageable_reserved_bytes: self.pageable.used_bytes,
            max_pinned_bytes: self.pinned.arena.max_bytes(),
            max_pageable_bytes: self.pageable.max_bytes,
            num_pinned_entries: self.pinned.accounting.num_live,
            num_pageable_entries: self.pageable.accounting.num_live,
            pinned_hits: self.pinned_hits,
            pageable_hits: self.pageable_hits,
            disk_reads: self.disk_reads,
            promotions: self.promotions,
            demotions: self.demotions,
        }
    }

    // --- Shared child-module helpers ----------------------------------------

    #[inline]
    fn get_live(&self, id: EntryId) -> Option<&LiveEntry> {
        self.entries.get(&id).and_then(EntryState::live)
    }

    #[inline]
    fn get_live_mut(&mut self, id: EntryId) -> Option<&mut LiveEntry> {
        self.entries.get_mut(&id).and_then(EntryState::live_mut)
    }

    #[inline]
    pub(super) fn get_frequency(&self, id: EntryId) -> u8 {
        self.get_live(id).map_or(0, |e| e.frequency)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn get_placement(&self, id: EntryId) -> PlacementHint {
        self.get_live(id)
            .map_or(PlacementHint::Pinned, |e| e.placement)
    }

    #[cfg(test)]
    pub(in crate::host_store) fn set_pageable_max_bytes_for_test(&mut self, max_bytes: usize) {
        self.pageable.max_bytes = max_bytes;
    }

    #[inline]
    fn get_admission_hint(&self, id: EntryId, incoming_frequency: u8) -> PlacementHint {
        self.get_live(id).map_or(PlacementHint::Pinned, |e| {
            e.placement.admission_for(incoming_frequency)
        })
    }

    fn rebuild_priority_bytes(&mut self) {
        self.pinned.accounting.priority_bytes = [0; PRIORITY_TABLE_LEN];
        self.pageable.accounting.priority_bytes = [0; PRIORITY_TABLE_LEN];
        for state in self.entries.values() {
            let Some(span) = state.residency() else {
                continue;
            };
            let priority = state.eviction_priority() as usize;
            let bytes = span.allocated_bytes();
            match span.tier() {
                RamTier::Pinned => self.pinned.accounting.priority_bytes[priority] += bytes,
                RamTier::Pageable => self.pageable.accounting.priority_bytes[priority] += bytes,
            }
        }
    }

    fn acquire_reader(&mut self, id: EntryId) {
        let span = self
            .entries
            .get_mut(&id)
            .and_then(EntryState::residency_mut)
            .expect("EntryReadLease::acquire called for uncached EntryId");
        span.active_readers = span
            .active_readers
            .checked_add(1)
            .expect("EntryReadLease active_readers overflow");
    }

    fn release_reader(&mut self, id: EntryId, leaked: bool) {
        if let Some(state) = self.entries.get_mut(&id)
            && let Some(span) = state.residency_mut()
        {
            span.leaked |= leaked;
            span.active_readers = span.active_readers.saturating_sub(1);
            if span.active_readers == 0 && matches!(state, EntryState::Unregistering(_)) {
                self.unregister_condvar.notify_all();
            }
        }
    }

    #[inline]
    fn get_accounting(&self, tier: RamTier) -> &TierAccounting {
        match tier {
            RamTier::Pinned => &self.pinned.accounting,
            RamTier::Pageable => &self.pageable.accounting,
        }
    }

    #[inline]
    fn get_accounting_mut(&mut self, tier: RamTier) -> &mut TierAccounting {
        match tier {
            RamTier::Pinned => &mut self.pinned.accounting,
            RamTier::Pageable => &mut self.pageable.accounting,
        }
    }

    #[inline]
    fn storage_pointer(&self, storage: &TierStorage) -> *const u8 {
        match storage {
            TierStorage::Pinned(span) => self.pinned.arena.get_pointer(*span),
            TierStorage::Pageable(region) => region.as_pointer(),
        }
    }

    #[inline]
    fn storage_mut_pointer(&mut self, storage: &mut TierStorage) -> *mut u8 {
        match storage {
            TierStorage::Pinned(span) => self.pinned.arena.get_mut_pointer(*span),
            TierStorage::Pageable(region) => region.as_mut_pointer(),
        }
    }

    fn free_storage(&mut self, storage: TierStorage) {
        match storage {
            TierStorage::Pinned(span) => self.pinned.arena.free(span),
            TierStorage::Pageable(region) => self.pageable.release(region),
        }
    }

    fn touch_lru(&mut self, id: EntryId) {
        self.lru_sequence += 1;
        let lru_gen = self.lru_sequence;
        let Some(tier) = self
            .entries
            .get_mut(&id)
            .and_then(EntryState::residency_mut)
            .map(|span| {
                span.lru_generation = lru_gen;
                span.tier()
            })
        else {
            return;
        };
        self.get_accounting_mut(tier).lru.push_back((id, lru_gen));
        self.compact_lru_if_needed(tier);
    }

    fn compact_lru_if_needed(&mut self, tier: RamTier) {
        let accounting = match tier {
            RamTier::Pinned => &mut self.pinned.accounting,
            RamTier::Pageable => &mut self.pageable.accounting,
        };
        if !accounting.needs_compact() {
            return;
        }
        let entries = &self.entries;
        accounting.lru.retain(|&(id, lru_gen)| {
            entries
                .get(&id)
                .and_then(EntryState::residency)
                .is_some_and(|span| span.tier() == tier && span.lru_generation == lru_gen)
        });
    }

    fn take_cached_span(&mut self, id: EntryId) -> Option<CachedSpan> {
        let priority = self.entries.get(&id)?.eviction_priority();
        let span = match self.entries.get_mut(&id)? {
            EntryState::Live(entry) => entry.residency.take()?,
            EntryState::Unregistering(_) => match self.entries.remove(&id) {
                Some(EntryState::Unregistering(span)) => span,
                _ => unreachable!(),
            },
        };
        if span.is_rolling_prefetch
            && let Some(pos) = self.rolling_prefetch_ids.iter().position(|&x| x == id)
        {
            self.rolling_prefetch_ids.swap_remove(pos);
        }
        self.get_accounting_mut(span.tier())
            .remove_live(span.allocated_bytes(), priority);
        Some(span)
    }

    fn evict_cached(&mut self, id: EntryId) {
        if let Some(span) = self.take_cached_span(id) {
            self.free_storage(span.storage);
        }
    }

    fn register_cached_span(
        &mut self,
        id: EntryId,
        storage: TierStorage,
        nbytes: usize,
        is_rolling_prefetch: bool,
    ) {
        self.lru_sequence += 1;
        let lru_gen = self.lru_sequence;
        let (tier, allocated_bytes) = (storage.tier(), storage.allocated_bytes());
        let entry = self
            .get_live_mut(id)
            .expect("register_cached_span called for non-Live EntryId");
        debug_assert!(entry.residency.is_none());
        entry.residency = Some(CachedSpan::new(
            storage,
            nbytes,
            lru_gen,
            is_rolling_prefetch,
        ));
        let priority = if is_rolling_prefetch {
            self.rolling_prefetch_ids.push(id);
            0
        } else {
            1 + entry.frequency
        };
        self.get_accounting_mut(tier)
            .push_live(id, lru_gen, allocated_bytes, priority);
        self.compact_lru_if_needed(tier);
    }

    /// Copy `nbytes` from `source_pointer` into `storage`, zero alignment tail, and publish.
    ///
    /// # Safety
    /// `source_pointer` must be readable for `nbytes` bytes and disjoint from `storage`.
    unsafe fn write_storage_bytes(
        &mut self,
        id: EntryId,
        mut storage: TierStorage,
        source_pointer: *const u8,
        nbytes: usize,
    ) -> *const u8 {
        let allocated = storage.allocated_bytes();
        let dst = self.storage_mut_pointer(&mut storage);
        // SAFETY: Caller guarantees readable disjoint `source_pointer`; `allocated >= nbytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(source_pointer, dst, nbytes);
            if allocated > nbytes {
                std::ptr::write_bytes(dst.add(nbytes), 0, allocated - nbytes);
            }
        }
        self.register_cached_span(id, storage, nbytes, false);
        dst as *const u8
    }
}

impl Drop for RamCache {
    fn drop(&mut self) {
        let mut all_quiescent = self.active_unpublished_writes == 0;
        for state in self.entries.values_mut() {
            if let Some(span) = state.residency_mut() {
                all_quiescent &= span.active_readers == 0 && !span.leaked;
                for lease in span.in_flight.drain(..) {
                    all_quiescent &= lease.synchronize_host().is_ok();
                }
            }
        }
        if !all_quiescent {
            // Tier-1 leak-over-UAF: keep pinned chunks and pageable `AlignedRegion`s alive.
            let chunk_bytes = self.pinned.arena.chunk_bytes();
            std::mem::forget(std::mem::replace(
                &mut self.pinned,
                PinnedTier::new(0, chunk_bytes),
            ));
            std::mem::forget(std::mem::take(&mut self.entries));
        }
    }
}
