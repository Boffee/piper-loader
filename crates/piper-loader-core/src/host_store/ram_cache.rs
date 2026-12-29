//! Layer 2: Pure host RAM cache state machine (`RamCache`) and RAII read lease
//! (`EntryReadLease`).
//!
//! Enforces strict layer purity via Rust visibility: `chunk_arena` is a private
//! submodule owned exclusively here, and `RamCache` never performs file I/O,
//! H2D DMA submission, `TicketRing::stamp`, or `allocate_pinned_host` / pinned teardown.
//!
//! Policy:
//! - Exact 3-bit decaying frequency counter (`frequency: 0..=7`) stored directly on
//!   each `RegisteredEntry` (agnostic to `pinned`, `pageable`, or Disk), halved
//!   (`>>= 1`) every `~8x` total RAM budget bytes accessed.
//! - Two O(1)-amortized LRU tiers (`pinned` and `pageable`), each guarded by
//!   strict frequency gating (`incoming >= victim + 2` for active victims, or
//!   `incoming > 0` against cooled `frequency == 0` victims) so cyclic dense loops
//!   never thrash `pinned <-> pageable` or `RAM <-> Disk`.
//! - Supports both discardable read-only weights (`File`, `Memory`, `PackedRecord`)
//!   and mutable, non-discardable runtime state (`EntryBacking::State`). Live
//!   state entries may demote `pinned -> pageable` under pressure (displacing
//!   discardable weights from `pageable` first), but are NEVER silently dropped
//!   by eviction, `set_budgets()`, `reserve_pinned_for()`, or `clear_idle()`.
//! - `cool_entries()` zeroes `frequency` without evicting bytes, allowing VRAM-resident
//!   copies or preserved state to stay warm when RAM has headroom while demoting
//!   or evicting immediately on Step 1 under pressure.

mod access;
mod chunk_arena;
mod eviction;
mod planner;
mod state;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use parking_lot::Mutex;

use self::chunk_arena::{ChunkArena, ChunkSpan};
use super::io_ring::TicketLease;
use super::{EntryId, HostStoreConfig, HostStoreStats, RegisteredEntry};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{PinnedHostRegion, StreamHandle};
use crate::host_memory::{AlignedRegion, SPAN_ALIGNMENT, checked_align_span};
use crate::ticket_ring::TicketRing;

/// Backing allocation for one arena chunk: OS pageable memory or GPU-pinned host memory.
pub(super) enum ChunkRegion {
    Pageable(AlignedRegion),
    Pinned(PinnedHostRegion),
}

impl ChunkRegion {
    fn get_pointer(&self) -> *const u8 {
        match self {
            Self::Pageable(region) => region.as_pointer(),
            Self::Pinned(region) => region.get_pointer(),
        }
    }

    fn get_mut_pointer(&mut self) -> *mut u8 {
        match self {
            Self::Pageable(region) => region.as_mut_pointer(),
            Self::Pinned(region) => region.get_mut_pointer(),
        }
    }

    fn size_bytes(&self) -> usize {
        match self {
            Self::Pageable(region) => region.size_bytes(),
            Self::Pinned(region) => region.size_bytes(),
        }
    }

    fn mapped_device_pointer(&self) -> Option<u64> {
        match self {
            Self::Pageable(_) => None,
            Self::Pinned(region) => region.mapped_device_pointer(),
        }
    }
}

/// Step outcome for `RamCache` mutations that may require pinning a new chunk outside `cache.lock()`.
pub(super) enum CacheStep<T> {
    Done(T),
    NeedPinnedChunk(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RamTier {
    Pinned,
    Pageable,
}

/// Raw host pointer returned by a `RamCache` lookup before pairing with an
/// `EntryReadLease` inside the same lock acquisition.
#[derive(Clone, Copy)]
pub(super) enum CachedHitPointer {
    Pinned(*const u8),
    Pageable(*const u8),
}

/// Lookup result for GPU-API-free `MailboxStager` worker reads.
#[derive(Clone, Copy)]
pub(super) enum MailboxReadHit {
    /// Mapped pinned span with verified UVA GPU device pointer (4096B-aligned).
    MappedPinned { device_pointer: u64 },
    /// Non-mapped pinned or pageable span (worker copies into a mapped bounce slot),
    /// carrying the pre-lookup tier for accurate `pinned_hits` vs `pageable_hits` accounting.
    HostCopy {
        host_pointer: *const u8,
        tier: RamTier,
    },
}

#[cfg(test)]
pub(super) enum ReadOrBacking {
    Cached(Vec<u8>),
    Backing(RegisteredEntry),
}

pub(super) enum UnregisterStep {
    Removed,
    Wait {
        leases: Vec<TicketLease>,
        has_readers: bool,
    },
}

struct CachedEntry {
    tier: RamTier,
    span: ChunkSpan,
    nbytes: usize,
    is_state: bool,
    in_flight: Vec<TicketLease>,
    active_readers: u32,
    lru_generation: u64,
}

impl CachedEntry {
    fn new(
        tier: RamTier,
        span: ChunkSpan,
        nbytes: usize,
        is_state: bool,
        lru_generation: u64,
    ) -> Self {
        Self {
            tier,
            span,
            nbytes,
            is_state,
            in_flight: Vec::new(),
            active_readers: 0,
            lru_generation,
        }
    }

    fn record_lease(&mut self, ring: &Arc<TicketRing>, stream: StreamHandle, ticket: u64) {
        if ticket == 0 {
            return;
        }
        if let Some(existing) = self
            .in_flight
            .iter_mut()
            .find(|lease| lease.matches(ring, stream))
        {
            existing.extend_ticket(ticket);
        } else {
            self.in_flight.push(TicketLease::new(ring, stream, ticket));
        }
        self.in_flight
            .retain(|lease| lease.matches(ring, stream) || !lease.is_complete().unwrap_or(false));
    }

    fn is_idle(&mut self) -> Result<bool> {
        if self.active_readers > 0 {
            return Ok(false);
        }
        let mut index = 0;
        while index < self.in_flight.len() {
            if self.in_flight[index].is_complete()? {
                self.in_flight.swap_remove(index);
            } else {
                index += 1;
            }
        }
        Ok(self.in_flight.is_empty())
    }

    /// Pure CPU/atomic idle check with zero GPU API calls (safe in mailbox worker threads).
    fn is_idle_no_gpu_api(&mut self) -> bool {
        if self.active_readers > 0 {
            return false;
        }
        self.in_flight.retain(|lease| !lease.is_known_complete());
        self.in_flight.is_empty()
    }

    fn is_idle_mode(&mut self, gpu_api_allowed: bool) -> Result<bool> {
        if gpu_api_allowed {
            self.is_idle()
        } else {
            Ok(self.is_idle_no_gpu_api())
        }
    }
}

/// One RAM tier (`pinned` or `pageable`): raw chunk arena, lazy LRU queue, and
/// tier-owned retired empty chunks (keeping pinned/pageable retirement structurally disjoint).
struct TierCache {
    arena: ChunkArena,
    lru: VecDeque<(EntryId, u64)>,
    num_live: usize,
    retired: Vec<ChunkRegion>,
}

impl TierCache {
    fn new(pinned: bool, max_bytes: usize, aligned_chunk_bytes: usize) -> Self {
        Self {
            arena: ChunkArena::new(pinned, max_bytes, aligned_chunk_bytes),
            lru: VecDeque::new(),
            num_live: 0,
            retired: Vec::new(),
        }
    }

    fn push_live(&mut self, id: EntryId, lru_generation: u64) {
        self.lru.push_back((id, lru_generation));
        self.num_live += 1;
    }

    fn touch(&mut self, id: EntryId, new_generation: u64) {
        self.lru.push_back((id, new_generation));
    }

    fn remove_live(&mut self) {
        self.num_live = self.num_live.saturating_sub(1);
    }

    fn needs_compact(&self) -> bool {
        self.lru.len() > self.num_live.saturating_mul(2).max(64)
    }

    fn trim_empty(&mut self) {
        self.arena.trim_empty_chunks(&mut self.retired);
    }
}

/// RAII read lease keeping a cached pinned or pageable span alive while reading or
/// submitting an H2D DMA outside `HostStore.cache`.
///
/// `EntryReadLease::acquire` is the sole `active_readers += 1` site for reads;
/// `release_locked` and `Drop` are the corresponding decrements.
pub(super) struct EntryReadLease<'a> {
    cache: &'a Mutex<RamCache>,
    id: EntryId,
    released: bool,
}

impl<'a> EntryReadLease<'a> {
    /// Increment `active_readers` on `id` while holding `cache` and return its RAII read lease.
    pub(super) fn acquire(cache: &'a Mutex<RamCache>, guard: &mut RamCache, id: EntryId) -> Self {
        guard.acquire_reader(id);
        Self {
            cache,
            id,
            released: false,
        }
    }

    pub(super) fn release_locked(mut self, guard: &mut RamCache) {
        guard.release_reader(self.id);
        self.released = true;
    }
}

impl Drop for EntryReadLease<'_> {
    fn drop(&mut self) {
        if !self.released {
            let mut guard = self.cache.lock();
            guard.release_reader(self.id);
        }
    }
}

#[derive(Clone, Copy)]
struct StateReservation {
    min_unit_bytes: usize,
    unit_bytes: usize,
    total_bytes: usize,
}

/// Pure host RAM cache state machine: `pinned` + `pageable` `TierCache`s,
/// unified entry registry (read-only weights + mutable non-discardable state)
/// with exact 3-bit decaying frequency counters, and frequency-gated LRU
/// admission/demotion.
pub(super) struct RamCache {
    next_id: u64,
    next_state_reservation_id: u64,
    lru_sequence: u64,
    bytes_since_decay: u64,
    registry: HashMap<EntryId, RegisteredEntry>,
    cached: HashMap<EntryId, CachedEntry>,
    pinned: TierCache,
    pageable: TierCache,
    state_reservations: HashMap<u64, StateReservation>,
    state_used_bytes: usize,
    num_state_entries: usize,
    pinned_hits: u64,
    pageable_hits: u64,
    disk_reads: u64,
    promotions: u64,
    demotions: u64,
}

impl RamCache {
    pub(super) fn new(config: &HostStoreConfig, aligned_chunk_bytes: usize) -> Self {
        Self {
            next_id: 1,
            next_state_reservation_id: 1,
            lru_sequence: 1,
            bytes_since_decay: 0,
            registry: HashMap::new(),
            cached: HashMap::new(),
            pinned: TierCache::new(true, config.max_pinned_bytes, aligned_chunk_bytes),
            pageable: TierCache::new(false, config.max_pageable_bytes, aligned_chunk_bytes),
            state_reservations: HashMap::new(),
            state_used_bytes: 0,
            num_state_entries: 0,
            pinned_hits: 0,
            pageable_hits: 0,
            disk_reads: 0,
            promotions: 0,
            demotions: 0,
        }
    }

    pub(super) const fn chunk_bytes(&self) -> usize {
        self.pinned.arena.chunk_bytes()
    }

    pub(super) fn allocate_state_reservation_id(&mut self) -> u64 {
        let id = self.next_state_reservation_id;
        self.next_state_reservation_id += 1;
        id
    }

    pub(super) fn set_state_reservation(
        &mut self,
        reservation_id: u64,
        min_unit_bytes: usize,
        unit_bytes: usize,
        total_bytes: usize,
    ) {
        if min_unit_bytes == 0 || unit_bytes == 0 || total_bytes == 0 {
            self.state_reservations.remove(&reservation_id);
            return;
        }
        let Some(aligned_min) = checked_align_span(min_unit_bytes) else {
            return;
        };
        let Some(aligned_unit) = checked_align_span(unit_bytes) else {
            return;
        };
        let max_aligned = (isize::MAX as usize) & !(SPAN_ALIGNMENT - 1);
        let aligned_total = checked_align_span(total_bytes).unwrap_or(max_aligned);
        self.state_reservations.insert(
            reservation_id,
            StateReservation {
                min_unit_bytes: aligned_min,
                unit_bytes: aligned_unit.max(aligned_min),
                total_bytes: aligned_total,
            },
        );
    }

    pub(in crate::host_store) fn record_state_stats(
        &mut self,
        inserted: usize,
        deleted: usize,
        entry_bytes: usize,
    ) {
        if inserted >= deleted {
            let delta = inserted - deleted;
            self.num_state_entries = self.num_state_entries.saturating_add(delta);
            self.state_used_bytes = self
                .state_used_bytes
                .saturating_add(delta.saturating_mul(entry_bytes));
        } else {
            let delta = deleted - inserted;
            self.num_state_entries = self.num_state_entries.saturating_sub(delta);
            self.state_used_bytes = self
                .state_used_bytes
                .saturating_sub(delta.saturating_mul(entry_bytes));
        }
    }

    pub(super) fn pinned_growth_state(&self) -> (bool, u64, usize) {
        (
            self.pinned.arena.can_allocate_bounce(),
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
    }

    pub(super) fn reset_pinned_growth_ceiling(&mut self) {
        self.pinned.arena.reset_growth_ceiling();
    }

    /// Install an externally pinned chunk, returning `Some(region)` if budget shrank concurrently.
    pub(super) fn install_pinned_chunk(&mut self, region: PinnedHostRegion) -> Option<ChunkRegion> {
        self.pinned.arena.install_chunk(ChunkRegion::Pinned(region))
    }

    /// Take all detached empty chunks (pinned + pageable) to drop strictly outside `cache.lock()`.
    pub(super) fn take_retired_chunks(&mut self) -> Vec<ChunkRegion> {
        let mut out = std::mem::take(&mut self.pinned.retired);
        out.append(&mut self.pageable.retired);
        out
    }

    /// Take only detached pageable empty chunks (structurally guaranteed never to hold pinned
    /// chunks, so mailbox workers can never invoke GPU teardown APIs).
    pub(super) fn take_retired_pageable(&mut self) -> Vec<ChunkRegion> {
        std::mem::take(&mut self.pageable.retired)
    }

    pub(super) fn register(&mut self, registered: RegisteredEntry) -> EntryId {
        let id = EntryId(self.next_id);
        self.next_id += 1;
        self.registry.insert(id, registered);
        id
    }

    pub(super) fn start_unregister(&mut self, id: EntryId) {
        self.registry.remove(&id);
    }

    pub(super) fn poll_unregister(&mut self, id: EntryId) -> Result<UnregisterStep> {
        let Some(entry) = self.cached.get_mut(&id) else {
            return Ok(UnregisterStep::Removed);
        };
        if !entry.is_idle()? {
            return Ok(UnregisterStep::Wait {
                leases: entry.in_flight.clone(),
                has_readers: entry.active_readers > 0,
            });
        }
        self.evict_cached(id);
        Ok(UnregisterStep::Removed)
    }

    pub(super) fn get_backing(&self, id: EntryId) -> Result<RegisteredEntry> {
        self.registry
            .get(&id)
            .cloned()
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))
    }

    pub(super) fn get_entry_bytes(&self, id: EntryId) -> Result<usize> {
        self.registry
            .get(&id)
            .map(RegisteredEntry::nbytes)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))
    }

    pub(super) fn is_pinned_cached(&self, id: EntryId) -> bool {
        self.cached
            .get(&id)
            .is_some_and(|entry| entry.tier == RamTier::Pinned)
    }

    pub(super) fn record_lease(
        &mut self,
        id: EntryId,
        ring: &Arc<TicketRing>,
        stream: StreamHandle,
        ticket: u64,
    ) {
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.record_lease(ring, stream, ticket);
        }
    }

    pub(super) fn record_stats(&mut self, pinned_hits: u64, pageable_hits: u64, disk_reads: u64) {
        self.pinned_hits += pinned_hits;
        self.pageable_hits += pageable_hits;
        self.disk_reads += disk_reads;
    }

    pub(super) fn set_budgets(
        &mut self,
        max_pinned_bytes: usize,
        max_pageable_bytes: usize,
    ) -> Result<()> {
        self.pinned.arena.set_max_bytes(max_pinned_bytes);
        self.pageable.arena.set_max_bytes(max_pageable_bytes);

        // First drop idle discardable weights from pageable if over new pageable budget,
        // freeing room for any state entries about to demote from pinned.
        if self.pageable.arena.used_bytes() > max_pageable_bytes {
            for victim in self.collect_shrink_victims(RamTier::Pageable)? {
                if self.pageable.arena.used_bytes() <= max_pageable_bytes {
                    break;
                }
                if self.is_discardable(victim) {
                    self.evict_cached(victim);
                }
            }
        }
        if self.pinned.arena.used_bytes() > max_pinned_bytes {
            for victim in self.collect_shrink_victims(RamTier::Pinned)? {
                if self.pinned.arena.used_bytes() <= max_pinned_bytes {
                    break;
                }
                let _ = self.evict_pinned_to_pageable(victim, true, &[], None)?;
            }
        }
        if self.pageable.arena.used_bytes() > max_pageable_bytes {
            for victim in self.collect_shrink_victims(RamTier::Pageable)? {
                if self.pageable.arena.used_bytes() <= max_pageable_bytes {
                    break;
                }
                if self.is_discardable(victim) {
                    self.evict_cached(victim);
                }
            }
        }
        self.trim_excess_empty_pinned();
        self.pageable.trim_empty();
        self.compact_lru_if_needed(RamTier::Pinned);
        self.compact_lru_if_needed(RamTier::Pageable);
        Ok(())
    }

    /// Drop all idle discardable cached weights while leaving live `State` entries intact.
    pub(super) fn clear_idle(&mut self) -> Result<()> {
        let ids: Vec<EntryId> = self.cached.keys().copied().collect();
        for id in ids {
            if !self.is_discardable(id) {
                continue;
            }
            let idle = self
                .cached
                .get_mut(&id)
                .map_or(Ok(false), CachedEntry::is_idle)?;
            if idle {
                self.evict_cached(id);
                if let Some(registered) = self.registry.get_mut(&id) {
                    registered.frequency = 0;
                }
            }
        }
        if self.cached.is_empty() {
            self.bytes_since_decay = 0;
            for registered in self.registry.values_mut() {
                registered.frequency = 0;
            }
        }
        self.pinned.arena.reset_growth_ceiling();
        self.trim_excess_empty_pinned();
        self.pageable.trim_empty();
        self.compact_lru_if_needed(RamTier::Pinned);
        self.compact_lru_if_needed(RamTier::Pageable);
        Ok(())
    }

    pub(super) fn stats(&self, io_buffer_reserved_bytes: usize) -> HostStoreStats {
        HostStoreStats {
            pinned_used_bytes: self.pinned.arena.used_bytes(),
            pinned_reserved_bytes: self.pinned.arena.reserved_bytes(),
            pageable_used_bytes: self.pageable.arena.used_bytes(),
            pageable_reserved_bytes: self.pageable.arena.reserved_bytes(),
            state_used_bytes: self.state_used_bytes,
            io_buffer_reserved_bytes,
            max_pinned_bytes: self.pinned.arena.max_bytes(),
            max_pageable_bytes: self.pageable.arena.max_bytes(),
            num_pinned_entries: self.pinned.num_live,
            num_pageable_entries: self.pageable.num_live,
            num_state_entries: self.num_state_entries,
            pinned_hits: self.pinned_hits,
            pageable_hits: self.pageable_hits,
            disk_reads: self.disk_reads,
            promotions: self.promotions,
            demotions: self.demotions,
        }
    }

    // --- Shared private cache mechanics (visible to child submodules) -------

    #[inline]
    fn get_frequency(&self, id: EntryId) -> u8 {
        self.registry
            .get(&id)
            .map_or(0, |registered| registered.frequency)
    }

    /// True for read-only weights (reconstructable from disk/memory) and unregistered entries;
    /// false for live `EntryBacking::State` entries that must never be silently dropped.
    #[inline]
    fn is_discardable(&self, id: EntryId) -> bool {
        self.registry
            .get(&id)
            .is_none_or(RegisteredEntry::is_discardable)
    }

    fn acquire_reader(&mut self, id: EntryId) {
        let entry = self
            .cached
            .get_mut(&id)
            .expect("EntryReadLease::acquire called for uncached EntryId");
        entry.active_readers = entry
            .active_readers
            .checked_add(1)
            .expect("EntryReadLease active_readers overflow");
    }

    fn release_reader(&mut self, id: EntryId) {
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.active_readers = entry.active_readers.saturating_sub(1);
        }
    }

    fn get_tier(&self, tier: RamTier) -> &TierCache {
        match tier {
            RamTier::Pinned => &self.pinned,
            RamTier::Pageable => &self.pageable,
        }
    }

    fn get_tier_mut(&mut self, tier: RamTier) -> &mut TierCache {
        match tier {
            RamTier::Pinned => &mut self.pinned,
            RamTier::Pageable => &mut self.pageable,
        }
    }

    fn allocate_lru_generation(&mut self) -> u64 {
        self.lru_sequence += 1;
        self.lru_sequence
    }

    fn touch_lru(&mut self, id: EntryId) {
        let new_generation = self.allocate_lru_generation();
        let Some(tier) = self.cached.get_mut(&id).map(|entry| {
            entry.lru_generation = new_generation;
            entry.tier
        }) else {
            return;
        };
        self.get_tier_mut(tier).touch(id, new_generation);
        self.compact_lru_if_needed(tier);
    }

    fn compact_lru_if_needed(&mut self, tier: RamTier) {
        if !self.get_tier(tier).needs_compact() {
            return;
        }
        let cached = &self.cached;
        let lru = match tier {
            RamTier::Pinned => &mut self.pinned.lru,
            RamTier::Pageable => &mut self.pageable.lru,
        };
        lru.retain(|&(id, lru_generation)| {
            cached
                .get(&id)
                .is_some_and(|entry| entry.tier == tier && entry.lru_generation == lru_generation)
        });
    }

    fn remove_cached_entry(&mut self, id: EntryId) -> Option<CachedEntry> {
        let entry = self.cached.remove(&id)?;
        self.get_tier_mut(entry.tier).remove_live();
        Some(entry)
    }

    fn evict_cached(&mut self, id: EntryId) {
        if let Some(entry) = self.remove_cached_entry(id) {
            self.get_tier_mut(entry.tier).arena.free(entry.span);
        }
    }

    fn register_cached_span(
        &mut self,
        id: EntryId,
        tier: RamTier,
        span: ChunkSpan,
        nbytes: usize,
        is_state: bool,
    ) {
        let lru_generation = self.allocate_lru_generation();
        self.cached.insert(
            id,
            CachedEntry::new(tier, span, nbytes, is_state, lru_generation),
        );
        self.get_tier_mut(tier).push_live(id, lru_generation);
        self.compact_lru_if_needed(tier);
    }

    /// Copy `source` into freshly allocated `(tier, span)`, zero-fill any sub-page alignment tail
    /// (preventing stale recycled span bytes from leaking on direct mapped reads), and register `id`.
    fn write_cached_slice(
        &mut self,
        id: EntryId,
        tier: RamTier,
        span: ChunkSpan,
        source: &[u8],
    ) -> *const u8 {
        let is_state = !self.is_discardable(id);
        let destination_pointer = self.get_tier_mut(tier).arena.get_mut_pointer(span);
        // SAFETY: `&mut self` and `source: &[u8]` are provably disjoint by Rust's borrow checker,
        // and `span` was freshly allocated for `span.allocated_bytes() >= source.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(source.as_ptr(), destination_pointer, source.len());
            let tail = span.allocated_bytes().saturating_sub(source.len());
            if tail > 0 {
                std::ptr::write_bytes(destination_pointer.add(source.len()), 0, tail);
            }
        }
        self.register_cached_span(id, tier, span, source.len(), is_state);
        destination_pointer as *const u8
    }

    /// Copy `nbytes` across disjoint tiers (`source_tier != destination_tier`), zero-fill any
    /// sub-page tail, and register `id` in `destination_tier`.
    #[allow(clippy::too_many_arguments)]
    fn copy_cached_between_tiers(
        &mut self,
        id: EntryId,
        source_tier: RamTier,
        source_span: ChunkSpan,
        destination_tier: RamTier,
        destination_span: ChunkSpan,
        nbytes: usize,
        is_state: bool,
    ) -> *const u8 {
        assert_ne!(
            source_tier, destination_tier,
            "cross-tier copy requires distinct tiers"
        );
        let source_pointer = self.get_tier(source_tier).arena.get_pointer(source_span);
        let destination_pointer = self
            .get_tier_mut(destination_tier)
            .arena
            .get_mut_pointer(destination_span);
        // SAFETY: `source_tier != destination_tier` guarantees `source_span` and
        // `destination_span` live in disjoint arenas, valid for `nbytes` and
        // `destination_span.allocated_bytes() >= nbytes` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(source_pointer, destination_pointer, nbytes);
            let tail = destination_span.allocated_bytes().saturating_sub(nbytes);
            if tail > 0 {
                std::ptr::write_bytes(destination_pointer.add(nbytes), 0, tail);
            }
        }
        self.register_cached_span(id, destination_tier, destination_span, nbytes, is_state);
        destination_pointer as *const u8
    }
}

impl Drop for RamCache {
    fn drop(&mut self) {
        let mut all_quiescent = true;
        for entry in self.cached.values_mut() {
            all_quiescent &= entry.active_readers == 0;
            for lease in entry.in_flight.drain(..) {
                all_quiescent &= lease.synchronize_host().is_ok();
            }
        }
        if !all_quiescent {
            // Tier-1 leak-over-UAF: keep chunk arenas alive if GPU DMA quiescence failed.
            let chunk_bytes = self.pinned.arena.chunk_bytes();
            let empty = |pinned| TierCache::new(pinned, 0, chunk_bytes);
            std::mem::forget(std::mem::replace(&mut self.pinned, empty(true)));
            std::mem::forget(std::mem::replace(&mut self.pageable, empty(false)));
        }
    }
}
