//! Layer 2: Pure host RAM cache state machine (`RamCache`) and RAII reader pin
//! (`EntryReadPin`).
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

mod chunk_arena;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use parking_lot::Mutex;

use self::chunk_arena::{ChunkArena, ChunkSpan};
pub(super) use self::chunk_arena::{SPAN_ALIGNMENT, checked_align_span};
use super::io_ring::TicketLease;
use super::{EntryId, HostStoreConfig, HostStoreStats, RegisteredEntry};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::StreamHandle;
use crate::host_memory::AlignedRegion;
use crate::ticket_ring::TicketRing;

/// Maximum per-entry decaying frequency counter (`0..=7`).
const MAX_FREQ: u8 = 7;

/// Frequency-gated admission predicate shared by Door 1 (`pinned`) and Door 2 (`pageable`).
///
/// - Against cooled/unloaded entries (`victim == 0`): any active access (`incoming > 0`) wins
///   immediately; `allow_zero_tie` also permits `0` vs `0` on `pinned -> pageable` demotion
///   to preserve LRU order across unloaded models.
/// - Against active entries (`victim >= 1`): requires `incoming >= victim + 2` (margin of 1
///   absorbs mid-loop global halving phase offsets so cyclic dense loops never thrash).
#[inline]
const fn beats_victim(incoming: u8, victim: u8, allow_zero_tie: bool) -> bool {
    if victim == 0 {
        incoming > 0 || allow_zero_tie
    } else {
        incoming >= victim.saturating_add(2)
    }
}

/// Step outcome for `RamCache` mutations that may require pinning a new slab outside `cache.lock()`.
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
/// `EntryReadPin` inside the same lock acquisition.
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

#[derive(Clone, Copy)]
struct EvictPolicy<'a> {
    incoming_freq: u8,
    allow_zero_tie: bool,
    allow_new_chunk: bool,
    gpu_api_allowed: bool,
    ignore_freq: bool,
    discardable_only: bool,
    exclude: &'a [EntryId],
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

/// One RAM tier (`pinned` or `pageable`): raw slab arena, lazy LRU queue, and
/// tier-owned retired empty slabs (keeping pinned/pageable retirement structurally disjoint).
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

/// RAII pin keeping a cached pinned or pageable span alive while reading or
/// submitting an H2D DMA outside `HostStore.cache`.
///
/// `EntryReadPin::acquire` is the sole `active_readers += 1` site for reads;
/// `release_locked` and `Drop` are the corresponding decrements.
pub(super) struct EntryReadPin<'a> {
    cache: &'a Mutex<RamCache>,
    id: EntryId,
    released: bool,
}

impl<'a> EntryReadPin<'a> {
    /// Increment `active_readers` on `id` while holding `cache` and return its RAII pin.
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

impl Drop for EntryReadPin<'_> {
    fn drop(&mut self) {
        if !self.released {
            let mut guard = self.cache.lock();
            guard.release_reader(self.id);
        }
    }
}

struct ReclaimablePinned {
    entries: HashMap<usize, Vec<(EntryId, ChunkSpan, u64, bool)>>,
    spans: HashMap<usize, Vec<ChunkSpan>>,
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

    /// Build sorted descending `(aligned_size, count)` pinned demand covering unique uncached
    /// `ids` plus all active unpopulated `HostStateMap` reservations.
    fn collect_pinned_demand(&self, ids: &[EntryId]) -> (Vec<(usize, usize)>, HashSet<EntryId>) {
        let mut seen = HashSet::with_capacity(ids.len());
        let mut demand_map: HashMap<usize, usize> = HashMap::new();
        for &id in ids {
            if !seen.insert(id) {
                continue;
            }
            let Some(nbytes) = self.registry.get(&id).map(RegisteredEntry::nbytes) else {
                continue;
            };
            if nbytes == 0 {
                continue;
            }
            let Some(aligned) = checked_align_span(nbytes) else {
                continue;
            };
            if self
                .cached
                .get(&id)
                .is_some_and(|e| e.tier == RamTier::Pinned)
            {
                continue;
            }
            *demand_map.entry(aligned).or_default() += 1;
        }
        if !self.state_reservations.is_empty() {
            let mut live_by_owner: HashMap<u64, usize> = HashMap::new();
            for (&id, entry) in &self.cached {
                if entry.tier == RamTier::Pinned
                    && entry.is_state
                    && let Some(reg) = self.registry.get(&id)
                    && reg.state_owner != 0
                {
                    *live_by_owner.entry(reg.state_owner).or_default() += 1;
                }
            }
            for (&res_id, &(aligned, max_count)) in &self.state_reservations {
                let live = live_by_owner.get(&res_id).copied().unwrap_or(0);
                let unpopulated = max_count.saturating_sub(live);
                if unpopulated > 0 {
                    let entry = demand_map.entry(aligned).or_default();
                    *entry = entry.saturating_add(unpopulated);
                }
            }
        }
        let mut demand: Vec<(usize, usize)> = demand_map.into_iter().collect();
        demand.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        (demand, seen)
    }

    pub(super) fn has_state_reservations(&self) -> bool {
        !self.state_reservations.is_empty()
    }

    pub(super) fn trim_excess_empty_pinned(&mut self) {
        if self.state_reservations.is_empty() {
            self.pinned.trim_empty();
            return;
        }
        let (demand, _) = self.collect_pinned_demand(&[]);
        self.pinned
            .arena
            .trim_excess_empty_chunks(&demand, &mut self.pinned.retired);
    }

    fn collect_reclaimable_pinned(
        &mut self,
        exclude_set: &HashSet<EntryId>,
        pageable_state_cap: usize,
    ) -> ReclaimablePinned {
        let mut entries: HashMap<usize, Vec<(EntryId, ChunkSpan, u64, bool)>> = HashMap::new();
        let mut cooled_state_candidates: Vec<(u64, usize, ChunkSpan)> = Vec::new();
        let mut spans: HashMap<usize, Vec<ChunkSpan>> = HashMap::new();
        for (&id, entry) in &mut self.cached {
            if entry.tier != RamTier::Pinned || exclude_set.contains(&id) {
                continue;
            }
            let reg = self.registry.get(&id);
            // Active `HostStateMap` reservations already count their own pinned entries
            // as live in `collect_pinned_demand`; never treat them as reclaimable or
            // demotable here (unloaded `preserve=True` state has no active reservation).
            if entry.is_state
                && reg.is_some_and(|r| {
                    r.state_owner != 0 && self.state_reservations.contains_key(&r.state_owner)
                })
            {
                continue;
            }
            if reg.map_or(0, |r| r.freq) != 0
                || entry.active_readers != 0
                || !entry.is_idle().unwrap_or(false)
            {
                continue;
            }
            let is_live_state = entry.is_state && reg.is_some();
            let cidx = entry.span.chunk_idx();
            entries
                .entry(cidx)
                .or_default()
                .push((id, entry.span, entry.lru_gen, is_live_state));
            if is_live_state {
                cooled_state_candidates.push((entry.lru_gen, cidx, entry.span));
            } else {
                spans.entry(cidx).or_default().push(entry.span);
            }
        }
        // Only count as many oldest cooled state spans as `pageable` can actually absorb.
        cooled_state_candidates.sort_unstable_by_key(|&(lru_gen, cidx, _)| (lru_gen, cidx));
        let mut state_cap_rem = pageable_state_cap;
        for (_, cidx, span) in cooled_state_candidates {
            if span.alloc_len() <= state_cap_rem {
                state_cap_rem -= span.alloc_len();
                spans.entry(cidx).or_default().push(span);
            }
        }
        ReclaimablePinned { entries, spans }
    }

    /// Single-pass pinned slab planner for `ids` plus all active `HostStateMap` reservations.
    ///
    /// Reclaims cooled idle undersized slabs at most once — strictly bounded by aggregate
    /// `pageable_capacity_for_state_demotes` — and trims undersized empty slabs only when doing
    /// so strictly increases how much of `overflow` can be packed, returning a finite list of
    /// slab capacities to allocate outside `cache.lock()`.
    pub(super) fn plan_reserve_pinned_caps(&mut self, ids: &[EntryId]) -> Vec<usize> {
        let (demand, exclude_set) = self.collect_pinned_demand(ids);
        if demand.is_empty() {
            return Vec::new();
        }
        let pageable_state_cap = self
            .pageable_capacity_for_state_demotes(true, ids)
            .unwrap_or(0);
        let ReclaimablePinned {
            entries: mut reclaimable_entries,
            spans: mut reclaimable_spans,
        } = self.collect_reclaimable_pinned(&exclude_set, pageable_state_cap);

        let mut overflow = self
            .pinned
            .arena
            .reserve_overflow(&demand, &reclaimable_spans);
        if overflow.is_empty() {
            return Vec::new();
        }

        let current_headroom = self.pinned.arena.current_headroom();
        let (current_caps, rem_overflow) = self
            .pinned
            .arena
            .pack_slab_caps_into_budget(&overflow, current_headroom);
        if rem_overflow.is_empty() {
            return current_caps;
        }
        let current_packed_bytes: usize = current_caps.iter().sum();
        let eff_max = self.pinned.arena.effective_max_bytes();
        let desired_headroom: usize = self
            .pinned
            .arena
            .pack_slab_caps_into_budget(&overflow, eff_max)
            .0
            .iter()
            .sum();

        // Current headroom cannot cover all overflowing demand; check once whether reclaiming
        // undersized empty slabs and oldest fully-cooled idle slabs (within `pageable_state_cap`)
        // strictly increases how much of `overflow` we can pack.
        let mut cooled_chunks: Vec<(u64, usize, usize, usize)> = reclaimable_entries
            .iter()
            .filter_map(|(&cidx, items)| {
                let mut freed = 0usize;
                let mut state_bytes = 0usize;
                let mut min_gen = u64::MAX;
                for &(_, sp, g, is_state) in items {
                    freed = freed.saturating_add(sp.alloc_len());
                    if is_state {
                        state_bytes = state_bytes.saturating_add(sp.alloc_len());
                    }
                    min_gen = min_gen.min(g);
                }
                if state_bytes > pageable_state_cap {
                    return None;
                }
                let reclaimed = self.pinned.arena.chunk_reclaim_if_emptied(cidx, freed);
                (reclaimed > 0).then_some((min_gen, cidx, reclaimed, state_bytes))
            })
            .collect();
        cooled_chunks.sort_unstable_by_key(|&(min_gen, cidx, _, _)| (min_gen, cidx));

        let useful_headroom_for = |arena: &ChunkArena,
                                   overflow: &[(usize, usize)],
                                   sz: usize,
                                   rem_cnt: usize,
                                   budget: usize|
         -> Option<usize> {
            let (caps, next_rem) = arena.pack_slab_caps_into_budget(overflow, budget);
            let next_cnt = next_rem
                .iter()
                .find(|&&(s, _)| s == sz)
                .map_or(0, |&(_, c)| c);
            let packed: usize = caps.iter().sum();
            (next_cnt < rem_cnt && packed > current_packed_bytes).then_some(packed)
        };

        let chosen_plan = rem_overflow.iter().find_map(|&(sz, rem_cnt)| {
            let min_slab = ChunkArena::min_slab_bytes(sz)?;
            let empty_lt = self.pinned.arena.empty_chunks_bytes_smaller_than(min_slab);
            let mut total_lt = empty_lt;
            let mut rem_state = pageable_state_cap;
            let mut chosen: Vec<(usize, usize)> = Vec::new();
            if current_headroom.saturating_add(total_lt) < desired_headroom {
                for &(_, cidx, reclaimed, st_bytes) in &cooled_chunks {
                    if reclaimed >= min_slab || st_bytes > rem_state {
                        continue;
                    }
                    rem_state -= st_bytes;
                    total_lt = total_lt.saturating_add(reclaimed);
                    chosen.push((cidx, reclaimed));
                    if current_headroom.saturating_add(total_lt) >= desired_headroom {
                        break;
                    }
                }
            }
            if total_lt == 0 {
                return None;
            }
            let achievable_headroom = current_headroom.saturating_add(total_lt).min(eff_max);
            let useful_headroom = useful_headroom_for(
                &self.pinned.arena,
                &overflow,
                sz,
                rem_cnt,
                achievable_headroom,
            )?;
            // Drop any trailing cooled chunks not needed to reach `useful_headroom`.
            let mut trimmed_total_lt = total_lt;
            while let Some(&(_, rec)) = chosen.last() {
                if current_headroom.saturating_add(trimmed_total_lt - rec) >= useful_headroom {
                    trimmed_total_lt -= rec;
                    chosen.pop();
                } else {
                    break;
                }
            }
            let chosen_cidxs: Vec<usize> = chosen.into_iter().map(|(cidx, _)| cidx).collect();
            Some((sz, rem_cnt, min_slab, chosen_cidxs))
        });

        if let Some((sz, rem_cnt, min_slab, chosen_chunks)) = chosen_plan {
            let mut did_reclaim = !chosen_chunks.is_empty();
            for cidx in chosen_chunks {
                reclaimable_spans.remove(&cidx);
                if let Some(items) = reclaimable_entries.remove(&cidx) {
                    for (vid, _, _, _) in items {
                        let discardable = self.is_discardable(vid);
                        match self.evict_pinned_to_pageable(vid, true, ids, None) {
                            Ok(true) => {}
                            Ok(false) | Err(_) => {
                                // NEVER drop non-discardable state entries.
                                if discardable {
                                    self.drop_cached(vid);
                                }
                            }
                        }
                    }
                }
            }
            self.compact_lru_if_needed(RamTier::Pinned);
            let empty_lt = self.pinned.arena.empty_chunks_bytes_smaller_than(min_slab);
            let max_headroom = self
                .pinned
                .arena
                .current_headroom()
                .saturating_add(empty_lt)
                .min(eff_max);
            if let Some(useful_headroom) =
                useful_headroom_for(&self.pinned.arena, &overflow, sz, rem_cnt, max_headroom)
            {
                self.pinned.arena.trim_empty_chunks_below_to_headroom(
                    min_slab,
                    useful_headroom,
                    &mut self.pinned.retired,
                );
                did_reclaim = true;
            }
            if did_reclaim {
                overflow = self
                    .pinned
                    .arena
                    .reserve_overflow(&demand, &reclaimable_spans);
            }
        }

        self.pinned.arena.pack_all_slab_caps(&overflow)
    }

    /// Install an externally pinned slab, returning `Some(region)` if budget shrank concurrently.
    pub(super) fn install_pinned_chunk(&mut self, region: AlignedRegion) -> Option<AlignedRegion> {
        self.pinned.arena.install_chunk(region)
    }

    /// Take all detached empty slabs (pinned + pageable) to drop strictly outside `cache.lock()`.
    pub(super) fn take_retired_chunks(&mut self) -> Vec<AlignedRegion> {
        let mut out = std::mem::take(&mut self.pinned.retired);
        out.append(&mut self.pageable.retired);
        out
    }

    /// Take only detached pageable empty slabs (structurally guaranteed never to hold pinned
    /// slabs, so mailbox workers can never trigger `host_unregister`).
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

    pub(super) fn entry_nbytes(&self, id: EntryId) -> Result<usize> {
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

    /// Insert a new mutable, non-discardable `EntryBacking::State` entry into `pinned`
    /// or `pageable` RAM using the 2-pass mandatory state allocator (Pass 1 frequency-gated;
    /// Pass 2 evicts coldest idle discardable weights before returning `LoaderError::Capacity`).
    pub(super) fn insert_state(
        &mut self,
        data: &[u8],
        cooled: bool,
        state_owner: u64,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<EntryId>> {
        let nbytes = data.len();
        if nbytes == 0 {
            return Err(LoaderError::InvalidArgument(
                "state entry must be non-empty".into(),
            ));
        }
        if nbytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "state entry byte size ({nbytes}) exceeds isize::MAX"
            )));
        }
        let initial_freq = u8::from(!cooled);
        let (tier, span) = match self.alloc_for_state(
            nbytes,
            initial_freq,
            allow_new_pinned,
            gpu_api_allowed,
            exclude,
        )? {
            CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
            CacheStep::Done((tier, span)) => (tier, span),
        };
        let id = self.register(RegisteredEntry::new_state(
            nbytes,
            initial_freq,
            state_owner,
        ));
        self.write_cached_slice(id, tier, span, data);
        Ok(CacheStep::Done(id))
    }

    /// Overwrite an existing idle `State` entry in place without reallocating its span.
    pub(super) fn overwrite_state(
        &mut self,
        id: EntryId,
        data: &[u8],
        cooled: bool,
        gpu_api_allowed: bool,
    ) -> Result<()> {
        let expected = match self.registry.get(&id) {
            Some(reg) if reg.is_state() => reg.nbytes(),
            Some(_) => {
                return Err(LoaderError::InvalidArgument(format!(
                    "EntryId {} is not a mutable state entry",
                    id.0
                )));
            }
            None => {
                return Err(LoaderError::InvalidArgument(format!(
                    "unknown EntryId {}",
                    id.0
                )));
            }
        };
        if data.len() != expected {
            return Err(LoaderError::InvalidArgument(format!(
                "state overwrite length ({}B) != registered length ({expected}B)",
                data.len()
            )));
        }
        let (tier, span) = {
            let entry = self.cached.get_mut(&id).ok_or_else(|| {
                LoaderError::State(format!("state EntryId {} is missing from RamCache", id.0))
            })?;
            if entry.writing || !entry.is_idle_mode(gpu_api_allowed)? {
                return Err(LoaderError::State(format!(
                    "state EntryId {} is busy and cannot be overwritten",
                    id.0
                )));
            }
            (entry.tier, entry.span)
        };
        let dst_ptr = self.tier_mut(tier).arena.mut_ptr(span);
        // SAFETY: `&mut self` guarantees exclusive access to `span`, `entry` is idle,
        // and `span` holds at least `data.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, data.len()) };
        if let Some(reg) = self.registry.get_mut(&id) {
            reg.freq = if cooled { 0 } else { reg.freq.max(1) };
        }
        self.touch_lru(id);
        Ok(())
    }

    /// Copy the current bytes of a live `State` entry into `dst` (CPU read path).
    pub(super) fn read_state_into(&mut self, id: EntryId, dst: &mut [u8]) -> Result<()> {
        let expected = match self.registry.get(&id) {
            Some(reg) if reg.is_state() => reg.nbytes(),
            Some(_) => {
                return Err(LoaderError::InvalidArgument(format!(
                    "EntryId {} is not a mutable state entry",
                    id.0
                )));
            }
            None => {
                return Err(LoaderError::InvalidArgument(format!(
                    "unknown EntryId {}",
                    id.0
                )));
            }
        };
        if dst.len() != expected {
            return Err(LoaderError::InvalidArgument(format!(
                "state read buffer length ({}B) != registered length ({expected}B)",
                dst.len()
            )));
        }
        let (tier, span) = {
            let entry = self.cached.get(&id).ok_or_else(|| {
                LoaderError::State(format!("state EntryId {} is missing from RamCache", id.0))
            })?;
            if entry.writing {
                return Err(LoaderError::State(format!(
                    "state EntryId {} has an uncommitted GPU write in flight",
                    id.0
                )));
            }
            (entry.tier, entry.span)
        };
        let src_ptr = self.tier_ref(tier).arena.ptr(span);
        // SAFETY: `&mut self` keeps `span` live and immutable for `expected` bytes,
        // and `dst` is disjoint from `self`.
        unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), expected) };
        self.touch_lru(id);
        Ok(())
    }

    /// Reserve an existing mapped pinned span for direct zero-copy GPU D2H writes
    /// inside `MailboxStager` (zero GPU API calls, `allow_new_pinned = false`).
    ///
    /// The returned `EntryId` is held pinned with `active_readers = 1` until the caller
    /// calls either [`commit_pinned_state_write`] (after `done_seq`) or
    /// [`abort_pinned_state_write`] (if D2H was never issued or after `device_synchronize`).
    pub(super) fn reserve_pinned_state_write(
        &mut self,
        nbytes: usize,
        state_owner: u64,
        exclude: &[EntryId],
    ) -> Result<Option<(EntryId, u64)>> {
        if nbytes == 0 || !self.pinned.arena.has_mapped_chunk() {
            return Ok(None);
        }
        let mut span = self.pinned.arena.try_alloc_existing_mapped(nbytes);
        if span.is_none() {
            let pass1 = EvictPolicy {
                incoming_freq: 1,
                allow_zero_tie: false,
                allow_new_chunk: false,
                gpu_api_allowed: false,
                ignore_freq: false,
                discardable_only: false,
                exclude,
            };
            let pass2 = EvictPolicy {
                ignore_freq: true,
                discardable_only: true,
                ..pass1
            };
            for policy in [pass1, pass2] {
                if let CacheStep::Done(Some(sp)) =
                    self.alloc_in_tier(RamTier::Pinned, nbytes, policy, None)?
                {
                    if self.pinned.arena.mapped_device_ptr(sp).is_some() {
                        span = Some(sp);
                        break;
                    }
                    self.pinned.arena.free(sp);
                }
            }
        }
        let Some(span) = span else {
            return Ok(None);
        };
        let Some(dev_ptr) = self.pinned.arena.mapped_device_ptr(span) else {
            self.pinned.arena.free(span);
            return Ok(None);
        };
        let tail = span.alloc_len().saturating_sub(nbytes);
        if tail > 0 {
            let dst_ptr = self.pinned.arena.mut_ptr(span);
            // SAFETY: `span` was freshly allocated from `self.pinned.arena` (exclusively
            // owned under `&mut self`) and `nbytes + tail == span.alloc_len()`.
            unsafe { std::ptr::write_bytes(dst_ptr.add(nbytes), 0, tail) };
        }
        let id = self.register(RegisteredEntry::new_state(nbytes, 1, state_owner));
        self.register_cached_span(id, RamTier::Pinned, span, nbytes, true);
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.writing = true;
        }
        self.acquire_reader(id);
        Ok(Some((id, dev_ptr)))
    }

    /// Finalize a direct zero-copy D2H state write after GPU `done_seq` completes.
    pub(super) fn commit_pinned_state_write(&mut self, id: EntryId) {
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.writing = false;
        }
        self.release_reader(id);
        self.touch_lru(id);
    }

    fn demote_deleted_state(&mut self, id: EntryId) {
        let mut untrack_len = 0usize;
        let mut drop_now = false;
        if let Some(entry) = self.cached.get_mut(&id) {
            if entry.is_state {
                entry.is_state = false;
                untrack_len = entry.span.alloc_len();
            }
            drop_now = entry.is_idle_no_gpu_api();
        }
        if untrack_len > 0 {
            self.untrack_state_accounting(untrack_len);
        }
        if drop_now {
            self.drop_cached(id);
        }
    }

    /// Abort and free a reserved zero-copy D2H state write (only safe before GPU
    /// receives the pointer or after `device_synchronize()`).
    pub(super) fn abort_pinned_state_write(&mut self, id: EntryId) {
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.writing = false;
        }
        self.release_reader(id);
        self.registry.remove(&id);
        self.demote_deleted_state(id);
    }

    /// Delete a `State` entry with zero GPU API calls (used by `MailboxStager` on
    /// `promoted_mask == 1` after releasing its `EntryReadPin`).
    ///
    /// Always removes `id` from `self.registry` once verified as `State` so any transiently
    /// non-idle entry immediately becomes unregistered/discardable (never leaking as a
    /// permanent non-discardable orphan) and is reclaimed once its lease completes.
    pub(super) fn delete_state_no_gpu_api(&mut self, id: EntryId) -> bool {
        let is_state = self
            .registry
            .get(&id)
            .is_some_and(RegisteredEntry::is_state);
        if !is_state {
            return false;
        }
        self.registry.remove(&id);
        self.demote_deleted_state(id);
        true
    }

    /// Cool `ids` in the frequency scoreboard (`freq = 0`) without evicting or moving
    /// cached bytes, and opportunistically reap any leases already known complete
    /// (zero GPU API calls).
    pub(super) fn cool_entries(&mut self, ids: &[EntryId]) {
        for &id in ids {
            if let Some(reg) = self.registry.get_mut(&id) {
                reg.freq = 0;
            }
            if let Some(entry) = self.cached.get_mut(&id) {
                let _ = entry.is_idle_no_gpu_api();
            }
        }
    }

    /// Record one logical access of `id` (`nbytes`), halving active (`> 1`) frequency counters
    /// every `~8x` total RAM budget bytes read, and return the updated `freq` (`0..=MAX_FREQ`).
    ///
    /// Naturally aged active entries floor at `1` so `0` strictly denotes explicitly cooled or
    /// untouched entries, preserving scan resistance on cyclic sweeps larger than `8x` RAM.
    pub(super) fn record_access(&mut self, id: EntryId, nbytes: usize) -> u8 {
        let total_budget = self
            .pinned
            .arena
            .max_bytes()
            .saturating_add(self.pageable.arena.max_bytes()) as u64;
        if total_budget == 0 || !self.registry.contains_key(&id) {
            return 0;
        }
        let threshold = total_budget.saturating_mul(8).max(SPAN_ALIGNMENT as u64);
        let step = nbytes.max(SPAN_ALIGNMENT) as u64;
        self.bytes_since_decay = self.bytes_since_decay.saturating_add(step);
        if self.bytes_since_decay >= threshold {
            self.bytes_since_decay %= threshold;
            for reg in self.registry.values_mut() {
                if reg.freq > 1 {
                    reg.freq >>= 1;
                }
            }
        }
        let reg = self.registry.get_mut(&id).expect("checked registered");
        reg.freq = reg.freq.saturating_add(1).min(MAX_FREQ);
        reg.freq
    }

    /// Single-lock lookup for `read_cpu_bytes`: rejects unregistered IDs, returns
    /// a copy of cached bytes on hit, or returns the backing descriptor on miss.
    #[cfg(test)]
    pub(super) fn read_or_get_backing(&self, id: EntryId) -> Result<ReadOrBacking> {
        let reg = self
            .registry
            .get(&id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))?;
        if let Some(entry) = self.cached.get(&id).filter(|e| !e.writing) {
            let ptr = self.tier_ref(entry.tier).arena.ptr(entry.span);
            // SAFETY: `&self` guarantees exclusive mutex access, keeping `entry`'s
            // slab live and immutable for `entry.nbytes` bytes.
            return Ok(ReadOrBacking::Cached(
                unsafe { std::slice::from_raw_parts(ptr, entry.nbytes) }.to_vec(),
            ));
        }
        Ok(ReadOrBacking::Backing(reg.clone()))
    }

    /// Return `(tier, host_ptr)` for any cached entry; caller must acquire an
    /// `EntryReadPin` before dropping the cache lock.
    pub(super) fn lookup_any_cached(
        &mut self,
        id: EntryId,
        touch_lru: bool,
    ) -> Option<(RamTier, *const u8)> {
        let (tier, span) = self
            .cached
            .get(&id)
            .filter(|e| !e.writing)
            .map(|e| (e.tier, e.span))?;
        let ptr = self.tier_ref(tier).arena.ptr(span);
        if touch_lru {
            self.touch_lru(id);
        }
        Some((tier, ptr))
    }

    /// GPU-API-free cached lookup for `MailboxStager` worker reads, with optional
    /// pageable -> existing-pinned promotion on hot reads.
    ///
    /// Records the access in the frequency scoreboard and increments hit stats when
    /// `record_stats` is `true` (pass `src_off == 0` for multi-chunk reads so one weight
    /// counts as one logical access rather than `N_chunks` accesses).
    /// Caller must acquire an `EntryReadPin` on `Some(_)` before unlocking.
    pub(super) fn lookup_mailbox_read(
        &mut self,
        id: EntryId,
        expected_nbytes: usize,
        exclude: &[EntryId],
        only_mapped: bool,
        record_stats: bool,
    ) -> Result<Option<MailboxReadHit>> {
        if !self.registry.contains_key(&id) {
            return Ok(None);
        }
        let Some((tier, span)) = self
            .cached
            .get(&id)
            .filter(|e| !e.writing && e.nbytes == expected_nbytes)
            .map(|e| (e.tier, e.span))
        else {
            return Ok(None);
        };
        let hit = if tier == RamTier::Pinned {
            let mapped_dev = self.pinned.arena.mapped_device_ptr(span);
            if only_mapped && mapped_dev.is_none() {
                return Ok(None);
            }
            self.touch_lru(id);
            match mapped_dev {
                Some(dev_ptr) => MailboxReadHit::MappedPinned { dev_ptr },
                None => MailboxReadHit::HostCopy {
                    host_ptr: self.pinned.arena.ptr(span),
                },
            }
        } else {
            if only_mapped && !self.pinned.arena.has_mapped_chunk() {
                return Ok(None);
            }
            let next_freq = self
                .freq_of(id)
                .saturating_add(u8::from(record_stats))
                .min(MAX_FREQ);
            let mut prom_exclude = Vec::with_capacity(exclude.len() + 1);
            prom_exclude.extend_from_slice(exclude);
            if !prom_exclude.contains(&id) {
                prom_exclude.push(id);
            }
            match self.promote_pageable_to_pinned(
                id,
                None,
                next_freq,
                false,
                false,
                &prom_exclude,
            )? {
                CacheStep::Done(Some(host_ptr)) => {
                    let new_span = self.cached.get(&id).expect("just promoted").span;
                    let mapped_dev = self.pinned.arena.mapped_device_ptr(new_span);
                    if only_mapped && mapped_dev.is_none() {
                        return Ok(None);
                    }
                    match mapped_dev {
                        Some(dev_ptr) => MailboxReadHit::MappedPinned { dev_ptr },
                        None => MailboxReadHit::HostCopy { host_ptr },
                    }
                }
                CacheStep::Done(None) | CacheStep::NeedPinnedChunk(_) => {
                    if only_mapped {
                        return Ok(None);
                    }
                    self.touch_lru(id);
                    MailboxReadHit::HostCopy {
                        host_ptr: self.pageable.arena.ptr(span),
                    }
                }
            }
        };
        if record_stats {
            self.record_access(id, expected_nbytes);
            match tier {
                RamTier::Pinned => self.pinned_hits += 1,
                RamTier::Pageable => self.pageable_hits += 1,
            }
        }
        Ok(Some(hit))
    }

    /// Look up an existing pinned-tier hit for zero-copy H2D DMA outside the lock.
    ///
    /// Records the access in the frequency scoreboard, touches LRU, and increments
    /// `pinned_hits`. Caller must immediately acquire an `EntryReadPin` before unlocking.
    pub(super) fn lookup_pinned_hit(
        &mut self,
        id: EntryId,
        expected_nbytes: usize,
    ) -> Option<*const u8> {
        if !self.registry.contains_key(&id) {
            return None;
        }
        let span = self
            .cached
            .get(&id)
            .filter(|e| !e.writing && e.tier == RamTier::Pinned && e.nbytes == expected_nbytes)
            .map(|e| e.span)?;
        let src_host = self.pinned.arena.ptr(span);
        self.record_access(id, expected_nbytes);
        self.touch_lru(id);
        self.pinned_hits += 1;
        Some(src_host)
    }

    /// Look up a cached hit in `pinned` or `pageable`, promoting idle `pageable`
    /// hits to `pinned` when Door 1 (`pinned` free space or strictly hotter) allows it.
    ///
    /// Caller must have called `record_access(id, expected_nbytes)` once before invoking
    /// and must acquire an `EntryReadPin` on `Done(Some(_))` before unlocking.
    pub(super) fn lookup_or_promote_cached(
        &mut self,
        id: EntryId,
        expected_nbytes: usize,
        allow_new_pinned: bool,
    ) -> Result<CacheStep<Option<CachedHitPtr>>> {
        if !self.registry.contains_key(&id) {
            return Ok(CacheStep::Done(None));
        }
        let Some((tier, src_span)) = self
            .cached
            .get(&id)
            .filter(|e| !e.writing && e.nbytes == expected_nbytes)
            .map(|e| (e.tier, e.span))
        else {
            return Ok(CacheStep::Done(None));
        };
        if tier == RamTier::Pinned {
            self.touch_lru(id);
            self.pinned_hits += 1;
            return Ok(CacheStep::Done(Some(CachedHitPtr::Pinned(
                self.pinned.arena.ptr(src_span),
            ))));
        }
        let incoming_freq = self.freq_of(id);
        match self.promote_pageable_to_pinned(
            id,
            None,
            incoming_freq,
            allow_new_pinned,
            true,
            &[id],
        )? {
            CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
            CacheStep::Done(Some(src_host)) => {
                self.pageable_hits += 1;
                return Ok(CacheStep::Done(Some(CachedHitPtr::Pinned(src_host))));
            }
            CacheStep::Done(None) => self.touch_lru(id),
        }
        self.pageable_hits += 1;
        Ok(CacheStep::Done(Some(CachedHitPtr::Pageable(
            self.pageable.arena.ptr(src_span),
        ))))
    }

    /// Check whether a recorded miss `id` can currently pass Door 1 (`pinned`) or Door 2
    /// (`pageable`) without mutating cache state.
    pub(super) fn should_admit_miss(
        &mut self,
        id: EntryId,
        nbytes: usize,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
    ) -> Result<bool> {
        let Some(aligned) = checked_align_span(nbytes) else {
            return Ok(false);
        };
        let incoming_freq = self.freq_of(id);
        for tier in [RamTier::Pinned, RamTier::Pageable] {
            let allow_new_chunk = match tier {
                RamTier::Pinned => allow_new_pinned && gpu_api_allowed,
                RamTier::Pageable => true,
            };
            let arena = &self.tier_ref(tier).arena;
            if aligned > arena.max_bytes() {
                continue;
            }
            if arena.can_alloc_existing(aligned) {
                return Ok(true);
            }
            if allow_new_chunk && arena.can_grow_after_reclaim(aligned, arena.empty_chunks_bytes())
            {
                return Ok(true);
            }
            let policy = EvictPolicy {
                incoming_freq,
                allow_zero_tie: false,
                allow_new_chunk,
                gpu_api_allowed,
                ignore_freq: false,
                discardable_only: false,
                exclude: &[],
            };
            if self.plan_evictions(tier, aligned, policy)?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Record a disk read and admit `src` into `pinned` (falling back to `pageable`) unless
    /// `id` was concurrently unregistered or cached.
    ///
    /// Returns `CacheStep::Done(Some(pinned_ptr))` if `id` is now resident in `pinned`;
    /// caller must immediately acquire an `EntryReadPin` before unlocking.
    pub(super) fn insert_after_disk_read(
        &mut self,
        id: EntryId,
        src: &[u8],
        allow_new_pinned: bool,
    ) -> Result<CacheStep<Option<*const u8>>> {
        if !self.registry.contains_key(&id) {
            self.disk_reads += 1;
            return Ok(CacheStep::Done(None));
        }
        if let Some(existing) = self.cached.get(&id) {
            self.disk_reads += 1;
            return Ok(CacheStep::Done(
                (existing.tier == RamTier::Pinned).then(|| self.pinned.arena.ptr(existing.span)),
            ));
        }
        let incoming_freq = self.freq_of(id);
        match self.insert_cached(id, src, incoming_freq, allow_new_pinned, true, &[])? {
            CacheStep::NeedPinnedChunk(cap) => Ok(CacheStep::NeedPinnedChunk(cap)),
            CacheStep::Done(res) => {
                self.disk_reads += 1;
                Ok(CacheStep::Done(
                    res.filter(|(tier, _)| *tier == RamTier::Pinned)
                        .map(|(_, ptr)| ptr),
                ))
            }
        }
    }

    /// Admit freshly staged region misses or promote idle `pageable` hits to `pinned`
    /// while protecting batch siblings from self-eviction.
    ///
    /// Caller must already have called `record_access` once per item.
    pub(super) fn admit_or_promote_batch(
        &mut self,
        items: &[(EntryId, &[u8])],
        cursor: &mut usize,
        allow_new_pinned: bool,
    ) -> Result<CacheStep<()>> {
        let batch_ids: Vec<EntryId> = items.iter().map(|&(id, _)| id).collect();
        while *cursor < items.len() {
            let (id, src) = items[*cursor];
            match self.admit_or_promote_one(id, src, allow_new_pinned, &batch_ids)? {
                CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
                CacheStep::Done(()) => *cursor += 1,
            }
        }
        Ok(CacheStep::Done(()))
    }

    /// GPU-API-free admission for `MailboxStager` worker threads (`read_cpu_ranges`).
    ///
    /// Reuses existing pinned slabs (`allow_new_pinned = false`, never calls `host_register`,
    /// `host_unregister`, or `event_query`) and falls back to `pageable` RAM. `record_access`
    /// must already have been called for every miss before reading from disk.
    pub(super) fn admit_from_worker(&mut self, items: &[(EntryId, &[u8])]) {
        if items.is_empty()
            || (self.pinned.arena.max_bytes() == 0 && self.pageable.arena.max_bytes() == 0)
        {
            return;
        }
        let batch_ids: Vec<EntryId> = items.iter().map(|&(id, _)| id).collect();
        for &(id, src) in items {
            if src.is_empty() || !self.registry.contains_key(&id) || self.cached.contains_key(&id) {
                continue;
            }
            let incoming_freq = self.freq_of(id);
            // Best-effort inside mailbox worker: OS OOM on pageable fallback skips caching
            // rather than aborting the step. `allow_new_pinned = false` guarantees
            // `NeedPinnedChunk` is never returned and zero GPU APIs are ever invoked.
            let _ = self.insert_cached(id, src, incoming_freq, false, false, &batch_ids);
        }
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

    // --- Private cache mechanics -------------------------------------------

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
            .expect("EntryReadPin::acquire called for uncached EntryId");
        entry.active_readers = entry
            .active_readers
            .checked_add(1)
            .expect("EntryReadPin active_readers overflow");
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

    /// Two-pass mandatory allocator for non-discardable `State` entries:
    /// - Pass 1 (frequency-gated): `pinned` -> `pageable`.
    /// - Pass 2 (mandatory fallback): evict coldest idle discardable weights
    ///   (`pageable` first, then `pinned`, ignoring `beats_victim`).
    fn alloc_for_state(
        &mut self,
        nbytes: usize,
        incoming_freq: u8,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<(RamTier, ChunkSpan)>> {
        let Some(aligned) = checked_align_span(nbytes) else {
            return Err(LoaderError::InvalidArgument(format!(
                "state entry byte size ({nbytes}) exceeds maximum aligned span"
            )));
        };
        let pin_max = self.pinned.arena.max_bytes();
        let page_max = self.pageable.arena.max_bytes();
        if aligned > pin_max && aligned > page_max {
            return Err(LoaderError::Capacity(format!(
                "state entry ({nbytes}B, aligned {aligned}B) exceeds HostStore tier budgets \
                 (max_pinned_bytes={pin_max}, max_pageable_bytes={page_max})"
            )));
        }

        // Pass 1: frequency-gated `pinned` -> `pageable`.
        // Pass 2: mandatory fallback — coldest idle discardable weights (`pageable` -> `pinned`).
        let pin_p1 = EvictPolicy {
            incoming_freq,
            allow_zero_tie: false,
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            ignore_freq: false,
            discardable_only: false,
            exclude,
        };
        let page_p1 = EvictPolicy {
            incoming_freq,
            allow_zero_tie: incoming_freq == 0,
            allow_new_chunk: true,
            gpu_api_allowed,
            ignore_freq: false,
            discardable_only: true,
            exclude,
        };
        let attempts = [
            (RamTier::Pinned, pin_p1),
            (RamTier::Pageable, page_p1),
            (
                RamTier::Pageable,
                EvictPolicy {
                    ignore_freq: true,
                    discardable_only: true,
                    ..page_p1
                },
            ),
            (
                RamTier::Pinned,
                EvictPolicy {
                    ignore_freq: true,
                    discardable_only: true,
                    ..pin_p1
                },
            ),
        ];
        for (tier, policy) in attempts {
            match self.alloc_in_tier(tier, nbytes, policy, None)? {
                CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
                CacheStep::Done(Some(span)) => return Ok(CacheStep::Done((tier, span))),
                CacheStep::Done(None) => {}
            }
        }

        Err(LoaderError::Capacity(format!(
            "HostStore capacity exhausted for {nbytes}B state entry \
             (pinned={}/{pin_max}, pageable={}/{page_max}, state={})",
            self.pinned.arena.used_bytes(),
            self.pageable.arena.used_bytes(),
            self.state_used_bytes,
        )))
    }

    /// Promote an idle `pageable` entry into `pinned` when Door 1 allows it.
    ///
    /// Copies from `src_override` when bytes are already staged in a hot buffer, or from
    /// the existing pageable span otherwise. Caller must include `id` in `exclude`.
    fn promote_pageable_to_pinned(
        &mut self,
        id: EntryId,
        src_override: Option<&[u8]>,
        incoming_freq: u8,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<Option<*const u8>>> {
        assert!(
            exclude.contains(&id),
            "promote_pageable_to_pinned requires target EntryId in exclude"
        );
        let Some((src_span, nbytes, is_state)) = self
            .cached
            .get_mut(&id)
            .filter(|e| e.tier == RamTier::Pageable)
            .and_then(|e| {
                e.is_idle_mode(gpu_api_allowed)
                    .ok()
                    .filter(|&idle| idle)
                    .map(|_| (e.span, e.nbytes, e.is_state))
            })
        else {
            return Ok(CacheStep::Done(None));
        };
        if let Some(buf) = src_override {
            assert_eq!(
                buf.len(),
                nbytes,
                "promote_pageable_to_pinned src_override length mismatch"
            );
        }
        let policy = EvictPolicy {
            incoming_freq,
            allow_zero_tie: false,
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            ignore_freq: false,
            discardable_only: false,
            exclude,
        };
        let mut deferred_demotes: Vec<(EntryId, Vec<u8>)> = Vec::new();
        let alloc_res =
            self.alloc_in_tier(RamTier::Pinned, nbytes, policy, Some(&mut deferred_demotes));
        let dst_span = match alloc_res {
            Ok(CacheStep::NeedPinnedChunk(cap)) => {
                let _ = self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude);
                return Ok(CacheStep::NeedPinnedChunk(cap));
            }
            Ok(CacheStep::Done(Some(span))) => span,
            Ok(CacheStep::Done(None)) => {
                self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude)?;
                return Ok(CacheStep::Done(None));
            }
            Err(err) => {
                let _ = self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude);
                return Err(err);
            }
        };
        let dst_ptr = match src_override {
            Some(buf) => self.write_cached_slice(id, RamTier::Pinned, dst_span, buf),
            None => self.copy_cached_between_tiers(
                id,
                RamTier::Pageable,
                src_span,
                RamTier::Pinned,
                dst_span,
                nbytes,
                is_state,
            ),
        };
        self.pageable.arena.free(src_span);
        self.pageable.remove_live();
        // Flush deferred pinned -> pageable demotions AFTER freeing `src_span` so victims
        // take `id`'s vacated pageable space instead of evicting innocent pageable siblings
        // or dropping to disk.
        self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude)?;
        self.compact_lru_if_needed(RamTier::Pageable);
        self.promotions += 1;
        Ok(CacheStep::Done(Some(dst_ptr)))
    }

    fn flush_deferred_demotes(
        &mut self,
        deferred: Vec<(EntryId, Vec<u8>)>,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<()> {
        for (vid, buf) in deferred {
            if buf.is_empty() || !self.registry.contains_key(&vid) || self.cached.contains_key(&vid)
            {
                continue;
            }
            let vfreq = self.freq_of(vid);
            let policy = EvictPolicy {
                incoming_freq: vfreq,
                allow_zero_tie: vfreq == 0,
                allow_new_chunk: true,
                gpu_api_allowed,
                ignore_freq: false,
                discardable_only: true,
                exclude,
            };
            if let CacheStep::Done(Some(pageable_span)) =
                self.alloc_in_tier(RamTier::Pageable, buf.len(), policy, None)?
            {
                self.write_cached_slice(vid, RamTier::Pageable, pageable_span, &buf);
                self.demotions += 1;
            }
        }
        Ok(())
    }

    /// Insert freshly read bytes into `pinned` (Door 1), falling back to `pageable` (Door 2).
    /// Caller must ensure `id` is not already in `self.cached`.
    fn insert_cached(
        &mut self,
        id: EntryId,
        src: &[u8],
        incoming_freq: u8,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<Option<(RamTier, *const u8)>>> {
        assert!(
            !self.cached.contains_key(&id),
            "insert_cached called for already-cached EntryId"
        );
        let nbytes = src.len();
        let pin_policy = EvictPolicy {
            incoming_freq,
            allow_zero_tie: false,
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            ignore_freq: false,
            discardable_only: false,
            exclude,
        };
        let allocated = match self.alloc_in_tier(RamTier::Pinned, nbytes, pin_policy, None)? {
            CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
            CacheStep::Done(Some(span)) => Some((RamTier::Pinned, span)),
            CacheStep::Done(None) => {
                let page_policy = EvictPolicy {
                    allow_new_chunk: true,
                    discardable_only: true,
                    ..pin_policy
                };
                match self.alloc_in_tier(RamTier::Pageable, nbytes, page_policy, None)? {
                    CacheStep::Done(Some(span)) => Some((RamTier::Pageable, span)),
                    CacheStep::Done(None) | CacheStep::NeedPinnedChunk(_) => None,
                }
            }
        };
        let Some((tier, span)) = allocated else {
            return Ok(CacheStep::Done(None));
        };
        let dst_ptr = self.write_cached_slice(id, tier, span, src);
        Ok(CacheStep::Done(Some((tier, dst_ptr))))
    }

    fn admit_or_promote_one(
        &mut self,
        id: EntryId,
        src: &[u8],
        allow_new_pinned: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<()>> {
        let nbytes = src.len();
        if nbytes == 0 || !self.registry.contains_key(&id) {
            return Ok(CacheStep::Done(()));
        }
        let incoming_freq = self.freq_of(id);
        if let Some(tier) = self.cached.get(&id).map(|e| e.tier) {
            if tier == RamTier::Pageable {
                match self.promote_pageable_to_pinned(
                    id,
                    Some(src),
                    incoming_freq,
                    allow_new_pinned,
                    true,
                    exclude,
                )? {
                    CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
                    CacheStep::Done(Some(_)) => return Ok(CacheStep::Done(())),
                    CacheStep::Done(None) => {}
                }
            }
            self.touch_lru(id);
            return Ok(CacheStep::Done(()));
        }
        if self.pinned.arena.max_bytes() == 0 && self.pageable.arena.max_bytes() == 0 {
            return Ok(CacheStep::Done(()));
        }
        match self.insert_cached(id, src, incoming_freq, allow_new_pinned, true, exclude)? {
            CacheStep::NeedPinnedChunk(cap) => Ok(CacheStep::NeedPinnedChunk(cap)),
            CacheStep::Done(_) => Ok(CacheStep::Done(())),
        }
    }

    /// Collect all idle entries in `tier` ordered coldest-first (`(freq, lru_gen)`) in one
    /// pass for explicit `set_budgets()` shrinking.
    fn collect_shrink_victims(&mut self, tier: RamTier) -> Result<Vec<EntryId>> {
        let mut candidates: Vec<(u8, u64, EntryId)> = Vec::new();
        for (&id, entry) in &mut self.cached {
            if entry.tier != tier || !entry.is_idle()? {
                continue;
            }
            let is_live_state = entry.is_state && self.registry.contains_key(&id);
            if tier == RamTier::Pageable && is_live_state {
                continue;
            }
            let freq = self.registry.get(&id).map_or(0, |r| r.freq);
            candidates.push((freq, entry.lru_gen, id));
        }
        candidates.sort_unstable_by_key(|&(freq, lru_gen, _)| (freq, lru_gen));
        Ok(candidates.into_iter().map(|(_, _, id)| id).collect())
    }

    /// Compute total bytes currently available in `pageable` (free budget + idle discardable
    /// weights) to absorb `pinned -> pageable` state demotions.
    fn pageable_capacity_for_state_demotes(
        &mut self,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<usize> {
        let max_pageable = self.pageable.arena.max_bytes();
        if max_pageable == 0 {
            return Ok(0);
        }
        let mut pinned_down = 0usize;
        for (&id, entry) in &mut self.cached {
            if entry.tier != RamTier::Pageable {
                continue;
            }
            let is_live_state = entry.is_state && self.registry.contains_key(&id);
            if is_live_state || exclude.contains(&id) || !entry.is_idle_mode(gpu_api_allowed)? {
                pinned_down = pinned_down.saturating_add(entry.span.alloc_len());
            }
        }
        Ok(max_pageable.saturating_sub(pinned_down))
    }

    /// Plan an ordered list of qualifying idle LRU victims in `tier` proven to yield either a
    /// contiguous free span `>= aligned_need` or enough emptied slab capacity to grow a fresh
    /// chunk, returning `None` (with zero mutations!) if no qualifying plan can succeed.
    fn plan_evictions(
        &mut self,
        tier: RamTier,
        aligned_need: usize,
        policy: EvictPolicy<'_>,
    ) -> Result<Option<Vec<EntryId>>> {
        let can_grow = policy.allow_new_chunk;
        let max_bytes = self.tier_ref(tier).arena.max_bytes();
        if aligned_need > max_bytes {
            return Ok(None);
        }
        let used_bytes = self.tier_ref(tier).arena.used_bytes();
        let lru_len = self.tier_ref(tier).lru.len();

        let pageable_max = self.pageable.arena.max_bytes();
        let pageable_state_cap = if tier == RamTier::Pinned && !policy.discardable_only {
            self.pageable_capacity_for_state_demotes(policy.gpu_api_allowed, policy.exclude)?
        } else {
            0
        };
        let mut planned_state_demotes = 0usize;

        let mut victims = Vec::new();
        let mut freed_total = 0usize;
        let mut contiguous_ready = self.tier_ref(tier).arena.has_free_run(aligned_need);
        let mut reclaimed_reserved = if can_grow {
            self.tier_ref(tier).arena.empty_chunks_bytes()
        } else {
            0
        };
        // Per chunk: (candidate spans, freed bytes, victim IDs, emptied flag).
        let mut per_chunk: HashMap<usize, (Vec<ChunkSpan>, usize, Vec<EntryId>, bool)> =
            HashMap::new();

        for idx in 0..lru_len {
            let (id, lru_gen) = self.tier_ref(tier).lru[idx];
            if policy.exclude.contains(&id) {
                continue;
            }
            let (span, is_idle, entry_is_state) = {
                let Some(entry) = self.cached.get_mut(&id) else {
                    continue;
                };
                if entry.tier != tier || entry.lru_gen != lru_gen {
                    continue;
                }
                (
                    entry.span,
                    entry.is_idle_mode(policy.gpu_api_allowed)?,
                    entry.is_state,
                )
            };
            if !is_idle {
                continue;
            }
            let is_live_state = entry_is_state && self.registry.contains_key(&id);
            if is_live_state {
                // Live state can NEVER be dropped from pageable, and can only demote from
                // pinned when `pageable` can absorb it and policy permits state demotion.
                if tier == RamTier::Pageable
                    || policy.discardable_only
                    || span.alloc_len() > pageable_max
                    || planned_state_demotes.saturating_add(span.alloc_len()) > pageable_state_cap
                {
                    continue;
                }
            }
            if !policy.ignore_freq
                && !beats_victim(
                    policy.incoming_freq,
                    self.freq_of(id),
                    policy.allow_zero_tie,
                )
            {
                continue;
            }
            if is_live_state {
                planned_state_demotes = planned_state_demotes.saturating_add(span.alloc_len());
            }
            freed_total = freed_total.saturating_add(span.alloc_len());
            victims.push(id);

            let cidx = span.chunk_idx();
            let (c_spans, c_freed, c_victims, c_emptied) = per_chunk
                .entry(cidx)
                .or_insert_with(|| (Vec::new(), 0, Vec::new(), false));
            c_spans.push(span);
            *c_freed = c_freed.saturating_add(span.alloc_len());
            c_victims.push(id);

            let arena = &self.tier_ref(tier).arena;
            if let Some((run_start, run_end)) =
                arena.chunk_fit_run_after_freeing(cidx, aligned_need, c_spans)
            {
                let mut run_victims = Vec::new();
                let mut run_freed = 0usize;
                for (&sp, &vid) in c_spans.iter().zip(c_victims.iter()) {
                    if sp.within(run_start, run_end) {
                        run_victims.push(vid);
                        run_freed = run_freed.saturating_add(sp.alloc_len());
                    }
                }
                if !run_victims.is_empty()
                    && used_bytes
                        .saturating_sub(run_freed)
                        .saturating_add(aligned_need)
                        <= max_bytes
                {
                    return Ok(Some(run_victims));
                }
                if used_bytes
                    .saturating_sub(*c_freed)
                    .saturating_add(aligned_need)
                    <= max_bytes
                {
                    return Ok(Some(std::mem::take(c_victims)));
                }
                contiguous_ready = true;
            }
            let global_fits = used_bytes
                .saturating_sub(freed_total)
                .saturating_add(aligned_need)
                <= max_bytes;
            if contiguous_ready && global_fits {
                return Ok(Some(victims));
            }
            if can_grow {
                if !*c_emptied {
                    let reclaimed = arena.chunk_reclaim_if_emptied(cidx, *c_freed);
                    if reclaimed > 0 {
                        *c_emptied = true;
                        reclaimed_reserved = reclaimed_reserved.saturating_add(reclaimed);
                    }
                }
                if global_fits && arena.can_grow_after_reclaim(aligned_need, reclaimed_reserved) {
                    return Ok(Some(victims));
                }
            }
        }
        Ok(None)
    }

    /// Evict `victim_id` from `pinned` into `pageable` (or drop to disk if discardable).
    ///
    /// For live non-discardable `State` entries: uses mandatory `pageable` allocation
    /// (evicting discardable weights from `pageable` first); if `pageable` still cannot
    /// absorb it, leaves `victim_id` intact in `pinned` and returns `Ok(false)`.
    fn evict_pinned_to_pageable(
        &mut self,
        victim_id: EntryId,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
        deferred_demotes: Option<&mut Vec<(EntryId, Vec<u8>)>>,
    ) -> Result<bool> {
        let Some((entry_span, entry_nbytes, entry_is_state)) = self
            .cached
            .get(&victim_id)
            .filter(|e| e.tier == RamTier::Pinned)
            .map(|e| (e.span, e.nbytes, e.is_state))
        else {
            return Ok(true);
        };
        let is_live_state = entry_is_state && self.registry.contains_key(&victim_id);
        let victim_freq = self.freq_of(victim_id);
        let pageable_fits = self.pageable.arena.max_bytes() >= entry_span.alloc_len();

        if is_live_state {
            if !pageable_fits {
                return Ok(false);
            }
            // Non-discardable state ALWAYS stays intact in `pinned` unless a `pageable`
            // destination span is allocated first; discardable weights in `pageable` yield
            // space unconditionally so live state is never lost.
            let policy = EvictPolicy {
                incoming_freq: victim_freq,
                allow_zero_tie: true,
                allow_new_chunk: true,
                gpu_api_allowed,
                ignore_freq: true,
                discardable_only: true,
                exclude,
            };
            let pageable_span =
                match self.alloc_in_tier(RamTier::Pageable, entry_nbytes, policy, None)? {
                    CacheStep::Done(Some(sp)) => sp,
                    CacheStep::Done(None) | CacheStep::NeedPinnedChunk(_) => return Ok(false),
                };
            let Some(entry) = self.remove_cached_entry(victim_id) else {
                self.pageable.arena.free(pageable_span);
                return Ok(true);
            };
            self.copy_cached_between_tiers(
                victim_id,
                RamTier::Pinned,
                entry.span,
                RamTier::Pageable,
                pageable_span,
                entry.nbytes,
                true,
            );
            self.pinned.arena.free(entry.span);
            self.demotions += 1;
            return Ok(true);
        }

        // Discardable weight: when promoting a `pageable` entry into `pinned`, try free
        // `pageable` space first (zero extra copy); if `pageable` is full, stash the victim
        // in `deferred_demotes` so it lands in the promoted entry's vacated `pageable` slot
        // instead of evicting innocent siblings or dropping to disk.
        let demote_span = if let Some(deferred) = deferred_demotes {
            if !pageable_fits {
                None
            } else if let Some(span) = self.pageable.arena.try_alloc_pageable(entry_nbytes)? {
                Some(span)
            } else {
                let mut staged = Vec::new();
                if staged.try_reserve_exact(entry_nbytes).is_ok() {
                    let src_ptr = self.pinned.arena.ptr(entry_span);
                    // SAFETY: `entry_span` is live in `pinned` for `entry_nbytes` bytes
                    // under exclusive `&mut self` lock.
                    let src_slice = unsafe { std::slice::from_raw_parts(src_ptr, entry_nbytes) };
                    staged.extend_from_slice(src_slice);
                    self.drop_cached(victim_id);
                    deferred.push((victim_id, staged));
                    return Ok(true);
                }
                None
            }
        } else if pageable_fits {
            // Allocate pageable destination BEFORE removing `victim_id` so an error
            // never leaks `entry_span` in pinned RAM (`victim_id` is pinned, so
            // pageable eviction cannot select it).
            let policy = EvictPolicy {
                incoming_freq: victim_freq,
                allow_zero_tie: victim_freq == 0,
                allow_new_chunk: true,
                gpu_api_allowed,
                ignore_freq: false,
                discardable_only: true,
                exclude,
            };
            match self.alloc_in_tier(RamTier::Pageable, entry_nbytes, policy, None)? {
                CacheStep::Done(span) => span,
                CacheStep::NeedPinnedChunk(_) => None,
            }
        } else {
            None
        };
        let Some(entry) = self.remove_cached_entry(victim_id) else {
            if let Some(span) = demote_span {
                self.pageable.arena.free(span);
            }
            return Ok(true);
        };
        if let Some(pageable_span) = demote_span {
            self.copy_cached_between_tiers(
                victim_id,
                RamTier::Pinned,
                entry.span,
                RamTier::Pageable,
                pageable_span,
                entry.nbytes,
                false,
            );
            self.pinned.arena.free(entry.span);
            self.demotions += 1;
        } else {
            self.pinned.arena.free(entry.span);
        }
        Ok(true)
    }

    /// Attempt to allocate `nbytes` in `tier` without evicting live entries (trimming empty
    /// slabs only when growing a new chunk is permitted and needed).
    fn try_alloc_tier(
        &mut self,
        tier: RamTier,
        nbytes: usize,
        allow_new_chunk: bool,
        gpu_api_allowed: bool,
    ) -> Result<CacheStep<Option<ChunkSpan>>> {
        match tier {
            RamTier::Pageable => {
                if let Some(span) = self.pageable.arena.try_alloc_pageable(nbytes)? {
                    return Ok(CacheStep::Done(Some(span)));
                }
                self.pageable.trim_empty();
                Ok(CacheStep::Done(
                    self.pageable.arena.try_alloc_pageable(nbytes)?,
                ))
            }
            RamTier::Pinned => {
                if let Some(span) = self.pinned.arena.try_alloc_existing(nbytes) {
                    return Ok(CacheStep::Done(Some(span)));
                }
                if allow_new_chunk {
                    if let Some(cap) = self.pinned.arena.planned_new_chunk_cap(nbytes) {
                        return Ok(CacheStep::NeedPinnedChunk(cap));
                    }
                    if gpu_api_allowed
                        && self.pinned.arena.can_grow_after_reclaim(
                            checked_align_span(nbytes).unwrap_or(usize::MAX),
                            self.pinned.arena.empty_chunks_bytes(),
                        )
                    {
                        self.pinned.trim_empty();
                        if let Some(cap) = self.pinned.arena.planned_new_chunk_cap(nbytes) {
                            return Ok(CacheStep::NeedPinnedChunk(cap));
                        }
                    }
                }
                Ok(CacheStep::Done(None))
            }
        }
    }

    /// Allocate `nbytes` in `tier`, evicting frequency-qualified idle LRU victims proven to fit.
    fn alloc_in_tier(
        &mut self,
        tier: RamTier,
        nbytes: usize,
        policy: EvictPolicy<'_>,
        mut deferred_demotes: Option<&mut Vec<(EntryId, Vec<u8>)>>,
    ) -> Result<CacheStep<Option<ChunkSpan>>> {
        let Some(aligned) = checked_align_span(nbytes) else {
            return Ok(CacheStep::Done(None));
        };
        if aligned > self.tier_ref(tier).arena.max_bytes() {
            return Ok(CacheStep::Done(None));
        }
        match self.try_alloc_tier(tier, nbytes, policy.allow_new_chunk, policy.gpu_api_allowed)? {
            CacheStep::Done(None) => {}
            other => return Ok(other),
        }
        let Some(victims) = self.plan_evictions(tier, aligned, policy)? else {
            return Ok(CacheStep::Done(None));
        };
        for victim in victims {
            match tier {
                RamTier::Pinned => {
                    let _ = self.evict_pinned_to_pageable(
                        victim,
                        policy.gpu_api_allowed,
                        policy.exclude,
                        deferred_demotes.as_deref_mut(),
                    )?;
                }
                RamTier::Pageable => {
                    if self.is_discardable(victim) {
                        self.drop_cached(victim);
                    }
                }
            }
        }
        self.compact_lru_if_needed(tier);
        self.try_alloc_tier(tier, nbytes, policy.allow_new_chunk, policy.gpu_api_allowed)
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
