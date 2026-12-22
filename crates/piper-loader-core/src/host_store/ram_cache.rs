//! Layer 2: Pure host RAM cache state machine (`RamCache`) and RAII read lease
//! (`EntryReadLease`).
//!
//! Enforces strict layer purity via Rust visibility: `chunk_arena` is a private
//! submodule owned exclusively here, and `RamCache` never performs file I/O,
//! H2D DMA submission, `TicketRing::stamp`, or `host_register`/`host_unregister`.
//!
//! Policy:
//! - Exact 3-bit decaying frequency counter (`freq: 0..=7`) stored directly on
//!   each `RegisteredEntry` (agnostic to `pinned`, `pageable`, or Disk), halved
//!   (`>>= 1`) every `~8x` total RAM budget bytes accessed.
//! - Two O(1)-amortized LRU tiers (`pinned` and `pageable`), each guarded by
//!   strict frequency gating (`incoming >= victim + 2` for active victims, or
//!   `incoming > 0` against cooled `freq == 0` victims) so cyclic dense loops
//!   never thrash `pinned <-> pageable` or `RAM <-> Disk`.
//! - Supports both discardable read-only weights (`File`, `Memory`, `PackedRecord`)
//!   and mutable, non-discardable runtime state (`EntryBacking::State`). Live
//!   state entries may demote `pinned -> pageable` under pressure (displacing
//!   discardable weights from `pageable` first), but are NEVER silently dropped
//!   by eviction, `set_budgets()`, `reserve_pinned_for()`, or `clear_idle()`.
//! - `cool_entries()` zeroes `freq` without evicting bytes, allowing VRAM-resident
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
use crate::gpu_ffi::StreamHandle;
use crate::host_memory::{AlignedRegion, checked_align_span};
use crate::ticket_ring::TicketRing;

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
pub(super) enum CachedHitPtr {
    Pinned(*const u8),
    Pageable(*const u8),
}

/// Lookup result for GPU-API-free `MailboxStager` worker reads.
#[derive(Clone, Copy)]
pub(super) enum MailboxReadHit {
    /// Mapped pinned span with verified UVA GPU device pointer (4096B-aligned).
    MappedPinned { dev_ptr: u64 },
    /// Non-mapped pinned or pageable span (worker copies into a mapped bounce slot).
    HostCopy { host_ptr: *const u8 },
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
    inflight: Vec<TicketLease>,
    active_readers: u32,
    writing: bool,
    lru_gen: u64,
}

impl CachedEntry {
    fn new(tier: RamTier, span: ChunkSpan, nbytes: usize, is_state: bool, lru_gen: u64) -> Self {
        Self {
            tier,
            span,
            nbytes,
            is_state,
            inflight: Vec::new(),
            active_readers: 0,
            writing: false,
            lru_gen,
        }
    }

    fn record_lease(&mut self, ring: &Arc<TicketRing>, stream: StreamHandle, ticket: u64) {
        if ticket == 0 {
            return;
        }
        if let Some(existing) = self.inflight.iter_mut().find(|l| l.matches(ring, stream)) {
            existing.extend_ticket(ticket);
        } else {
            self.inflight.push(TicketLease::new(ring, stream, ticket));
        }
        self.inflight
            .retain(|l| l.matches(ring, stream) || !l.is_complete().unwrap_or(false));
    }

    fn is_idle(&mut self) -> Result<bool> {
        if self.active_readers > 0 {
            return Ok(false);
        }
        let mut i = 0;
        while i < self.inflight.len() {
            if self.inflight[i].is_complete()? {
                self.inflight.swap_remove(i);
            } else {
                i += 1;
            }
        }
        Ok(self.inflight.is_empty())
    }

    /// Pure CPU/atomic idle check with zero GPU API calls (safe in mailbox worker threads).
    fn is_idle_no_gpu_api(&mut self) -> bool {
        if self.active_readers > 0 {
            return false;
        }
        self.inflight.retain(|l| !l.is_known_complete());
        self.inflight.is_empty()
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
    live_count: usize,
    retired: Vec<AlignedRegion>,
}

impl TierCache {
    fn new(pinned: bool, max_bytes: usize, aligned_chunk_bytes: usize) -> Self {
        Self {
            arena: ChunkArena::new(pinned, max_bytes, aligned_chunk_bytes),
            lru: VecDeque::new(),
            live_count: 0,
            retired: Vec::new(),
        }
    }

    fn push_new(&mut self, id: EntryId, lru_gen: u64) {
        self.lru.push_back((id, lru_gen));
        self.live_count += 1;
    }

    fn touch(&mut self, id: EntryId, new_gen: u64) {
        self.lru.push_back((id, new_gen));
    }

    fn remove_live(&mut self) {
        self.live_count = self.live_count.saturating_sub(1);
    }

    fn needs_compact(&self) -> bool {
        self.lru.len() > self.live_count.saturating_mul(2).max(64)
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

/// Pure host RAM cache state machine: `pinned` + `pageable` `TierCache`s,
/// unified entry registry (read-only weights + mutable non-discardable state)
/// with exact 3-bit decaying frequency counters, and frequency-gated LRU
/// admission/demotion.
pub(super) struct RamCache {
    next_id: u64,
    next_state_res_id: u64,
    lru_seq: u64,
    bytes_since_decay: u64,
    registry: HashMap<EntryId, RegisteredEntry>,
    cached: HashMap<EntryId, CachedEntry>,
    pinned: TierCache,
    pageable: TierCache,
    state_reservations: HashMap<u64, (usize, usize)>,
    state_used_bytes: usize,
    num_state_entries: usize,
    pinned_hits: u64,
    pageable_hits: u64,
    disk_reads: u64,
    promotions: u64,
    demotions: u64,
}

impl RamCache {
    pub(super) fn new(cfg: &HostStoreConfig, aligned_chunk_bytes: usize) -> Self {
        Self {
            next_id: 1,
            next_state_res_id: 1,
            lru_seq: 1,
            bytes_since_decay: 0,
            registry: HashMap::new(),
            cached: HashMap::new(),
            pinned: TierCache::new(true, cfg.max_pinned_bytes, aligned_chunk_bytes),
            pageable: TierCache::new(false, cfg.max_pageable_bytes, aligned_chunk_bytes),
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

    pub(super) fn alloc_state_res_id(&mut self) -> u64 {
        let id = self.next_state_res_id;
        self.next_state_res_id += 1;
        id
    }

    pub(super) fn set_state_reservation(&mut self, res_id: u64, entry_bytes: usize, count: usize) {
        if entry_bytes == 0 || count == 0 {
            self.state_reservations.remove(&res_id);
            return;
        }
        if let Some(aligned) = checked_align_span(entry_bytes) {
            self.state_reservations.insert(res_id, (aligned, count));
        }
    }

    pub(super) fn pinned_growth_state(&self) -> (bool, u64, usize) {
        (
            self.pinned.arena.can_allocate_bounce(),
            self.pinned.arena.growth_epoch(),
            self.pinned.arena.reserved_bytes(),
        )
    }

    pub(super) fn note_pinned_alloc_failed(
        &mut self,
        epoch: u64,
        reserved_at_attempt: usize,
        failed_cap: usize,
    ) {
        self.pinned
            .arena
            .note_alloc_failed(epoch, reserved_at_attempt, failed_cap);
    }

    pub(super) fn reset_pinned_growth_ceiling(&mut self) {
        self.pinned.arena.reset_growth_ceiling();
    }

    /// Install an externally pinned chunk, returning `Some(region)` if budget shrank concurrently.
    pub(super) fn install_pinned_chunk(&mut self, region: AlignedRegion) -> Option<AlignedRegion> {
        self.pinned.arena.install_chunk(region)
    }

    /// Take all detached empty chunks (pinned + pageable) to drop strictly outside `cache.lock()`.
    pub(super) fn take_retired_chunks(&mut self) -> Vec<AlignedRegion> {
        let mut out = std::mem::take(&mut self.pinned.retired);
        out.append(&mut self.pageable.retired);
        out
    }

    /// Take only detached pageable empty chunks (structurally guaranteed never to hold pinned
    /// chunks, so mailbox workers can never trigger `host_unregister`).
    pub(super) fn take_retired_pageable(&mut self) -> Vec<AlignedRegion> {
        std::mem::take(&mut self.pageable.retired)
    }

    pub(super) fn register(&mut self, reg: RegisteredEntry) -> EntryId {
        let id = EntryId(self.next_id);
        self.next_id += 1;
        self.registry.insert(id, reg);
        id
    }

    pub(super) fn begin_unregister(&mut self, id: EntryId) {
        self.registry.remove(&id);
    }

    pub(super) fn poll_unregister(&mut self, id: EntryId) -> Result<UnregisterStep> {
        let Some(entry) = self.cached.get_mut(&id) else {
            return Ok(UnregisterStep::Removed);
        };
        if !entry.is_idle()? {
            return Ok(UnregisterStep::Wait {
                leases: entry.inflight.clone(),
                has_readers: entry.active_readers > 0,
            });
        }
        self.drop_cached(id);
        Ok(UnregisterStep::Removed)
    }

    pub(super) fn get_backing(&self, id: EntryId) -> Result<RegisteredEntry> {
        self.registry
            .get(&id)
            .cloned()
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))
    }

    pub(super) fn entry_bytes(&self, id: EntryId) -> Result<usize> {
        self.registry
            .get(&id)
            .map(RegisteredEntry::nbytes)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))
    }

    pub(super) fn is_pinned_cached(&self, id: EntryId) -> bool {
        self.cached
            .get(&id)
            .is_some_and(|e| e.tier == RamTier::Pinned)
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
                    self.drop_cached(victim);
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
                    self.drop_cached(victim);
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
                self.drop_cached(id);
                if let Some(reg) = self.registry.get_mut(&id) {
                    reg.freq = 0;
                }
            }
        }
        if self.cached.is_empty() {
            self.bytes_since_decay = 0;
            for reg in self.registry.values_mut() {
                reg.freq = 0;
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
            num_pinned_entries: self.pinned.live_count,
            num_pageable_entries: self.pageable.live_count,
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
    fn freq_of(&self, id: EntryId) -> u8 {
        self.registry.get(&id).map_or(0, |r| r.freq)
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

    fn tier_ref(&self, tier: RamTier) -> &TierCache {
        match tier {
            RamTier::Pinned => &self.pinned,
            RamTier::Pageable => &self.pageable,
        }
    }

    fn tier_mut(&mut self, tier: RamTier) -> &mut TierCache {
        match tier {
            RamTier::Pinned => &mut self.pinned,
            RamTier::Pageable => &mut self.pageable,
        }
    }

    fn next_lru_gen(&mut self) -> u64 {
        self.lru_seq += 1;
        self.lru_seq
    }

    fn touch_lru(&mut self, id: EntryId) {
        let new_gen = self.next_lru_gen();
        let Some(tier) = self.cached.get_mut(&id).map(|e| {
            e.lru_gen = new_gen;
            e.tier
        }) else {
            return;
        };
        self.tier_mut(tier).touch(id, new_gen);
        self.compact_lru_if_needed(tier);
    }

    fn compact_lru_if_needed(&mut self, tier: RamTier) {
        if !self.tier_ref(tier).needs_compact() {
            return;
        }
        let cached = &self.cached;
        let lru = match tier {
            RamTier::Pinned => &mut self.pinned.lru,
            RamTier::Pageable => &mut self.pageable.lru,
        };
        lru.retain(|&(id, lru_gen)| {
            cached
                .get(&id)
                .is_some_and(|e| e.tier == tier && e.lru_gen == lru_gen)
        });
    }

    #[inline]
    fn untrack_state_accounting(&mut self, alloc_len: usize) {
        self.num_state_entries = self.num_state_entries.saturating_sub(1);
        self.state_used_bytes = self.state_used_bytes.saturating_sub(alloc_len);
    }

    fn remove_cached_entry(&mut self, id: EntryId) -> Option<CachedEntry> {
        let entry = self.cached.remove(&id)?;
        if entry.is_state {
            self.untrack_state_accounting(entry.span.alloc_len());
        }
        self.tier_mut(entry.tier).remove_live();
        Some(entry)
    }

    fn drop_cached(&mut self, id: EntryId) {
        if let Some(entry) = self.remove_cached_entry(id) {
            self.tier_mut(entry.tier).arena.free(entry.span);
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
        let lru_gen = self.next_lru_gen();
        let prev = self
            .cached
            .insert(id, CachedEntry::new(tier, span, nbytes, is_state, lru_gen));
        if let Some(old) = prev
            && old.is_state
        {
            self.untrack_state_accounting(old.span.alloc_len());
        }
        if is_state {
            self.num_state_entries += 1;
            self.state_used_bytes = self.state_used_bytes.saturating_add(span.alloc_len());
        }
        self.tier_mut(tier).push_new(id, lru_gen);
        self.compact_lru_if_needed(tier);
    }

    /// Copy `src` into freshly allocated `(tier, span)`, zero-fill any sub-page alignment tail
    /// (preventing stale recycled span bytes from leaking on direct mapped reads), and register `id`.
    fn write_cached_slice(
        &mut self,
        id: EntryId,
        tier: RamTier,
        span: ChunkSpan,
        src: &[u8],
    ) -> *const u8 {
        let is_state = !self.is_discardable(id);
        let dst_ptr = self.tier_mut(tier).arena.mut_ptr(span);
        // SAFETY: `&mut self` and `src: &[u8]` are provably disjoint by Rust's borrow checker,
        // and `span` was freshly allocated for `span.alloc_len() >= src.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len());
            let tail = span.alloc_len().saturating_sub(src.len());
            if tail > 0 {
                std::ptr::write_bytes(dst_ptr.add(src.len()), 0, tail);
            }
        }
        self.register_cached_span(id, tier, span, src.len(), is_state);
        dst_ptr as *const u8
    }

    /// Copy `nbytes` across disjoint tiers (`src_tier != dst_tier`), zero-fill any sub-page tail,
    /// and register `id` in `dst_tier`.
    #[allow(clippy::too_many_arguments)]
    fn copy_cached_between_tiers(
        &mut self,
        id: EntryId,
        src_tier: RamTier,
        src_span: ChunkSpan,
        dst_tier: RamTier,
        dst_span: ChunkSpan,
        nbytes: usize,
        is_state: bool,
    ) -> *const u8 {
        assert_ne!(
            src_tier, dst_tier,
            "cross-tier copy requires distinct tiers"
        );
        let src_ptr = self.tier_ref(src_tier).arena.ptr(src_span);
        let dst_ptr = self.tier_mut(dst_tier).arena.mut_ptr(dst_span);
        // SAFETY: `src_tier != dst_tier` guarantees `src_span` and `dst_span` live in
        // disjoint arenas, valid for `nbytes` and `dst_span.alloc_len() >= nbytes` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, nbytes);
            let tail = dst_span.alloc_len().saturating_sub(nbytes);
            if tail > 0 {
                std::ptr::write_bytes(dst_ptr.add(nbytes), 0, tail);
            }
        }
        self.register_cached_span(id, dst_tier, dst_span, nbytes, is_state);
        dst_ptr as *const u8
    }
}

impl Drop for RamCache {
    fn drop(&mut self) {
        for entry in self.cached.values_mut() {
            for lease in entry.inflight.drain(..) {
                let _ = lease.sync_host();
            }
        }
    }
}
