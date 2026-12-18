//! Layer 2: Pure host RAM cache state machine (`RamCache`) and RAII reader pin
//! (`EntryReadPin`).
//!
//! Enforces strict layer purity via Rust visibility: this module owns the pinned
//! and pageable `ChunkArena`s, 2-hit scan-resistance probation table, heat/recency
//! eviction, demotion/promotion, and `active_readers` refcounting, and never
//! performs file I/O, H2D DMA submission, or `TicketRing::stamp`.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use super::chunk_arena::{ChunkArena, ChunkSpan, checked_align_span};
use super::io_ring::TicketLease;
use super::{RegisteredWeight, WeightId, WeightStoreConfig, WeightStoreStats};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::StreamHandle;
use crate::host_memory::AlignedRegion;
use crate::ticket_ring::TicketRing;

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

#[cfg(test)]
pub(super) enum ReadOrBacking {
    Cached(Vec<u8>),
    Backing(RegisteredWeight),
}

pub(super) enum UnregisterStep {
    Removed,
    Wait {
        leases: Vec<TicketLease>,
        has_readers: bool,
    },
}

struct CachedWeight {
    tier: RamTier,
    span: ChunkSpan,
    nbytes: usize,
    inflight: Vec<TicketLease>,
    active_readers: u32,
    transfer_hits: u32,
    last_seq: u64,
}

impl CachedWeight {
    fn new(tier: RamTier, span: ChunkSpan, nbytes: usize, seq: u64) -> Self {
        Self {
            tier,
            span,
            nbytes,
            inflight: Vec::new(),
            active_readers: 0,
            transfer_hits: 1,
            last_seq: seq,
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
}

/// RAII pin keeping a cached pinned or pageable span alive while reading or
/// submitting an H2D DMA outside `WeightStore.cache`.
///
/// `EntryReadPin::acquire` is the sole `active_readers += 1` site in the crate;
/// `release_locked` and `Drop` are the only decrements.
pub(super) struct EntryReadPin<'a> {
    cache: &'a Mutex<RamCache>,
    id: WeightId,
    released: bool,
}

impl<'a> EntryReadPin<'a> {
    /// Increment `active_readers` on `id` while holding `cache` and return its RAII pin.
    pub(super) fn acquire(cache: &'a Mutex<RamCache>, guard: &mut RamCache, id: WeightId) -> Self {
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

/// Pure host RAM cache state machine: pinned + pageable `ChunkArena`s, weight
/// registry, 2-hit scan-resistance filter, and heat-ranked LRU eviction.
pub(super) struct RamCache {
    next_id: u64,
    seq: u64,
    registry: HashMap<WeightId, RegisteredWeight>,
    cached: HashMap<WeightId, CachedWeight>,
    seen_once: HashMap<WeightId, u64>, // 2-hit scan-resistance probation table
    pinned: ChunkArena,
    pageable: ChunkArena,
    retired_chunks: Vec<AlignedRegion>,
    pinned_hits: u64,
    pageable_hits: u64,
    disk_reads: u64,
    promotions: u64,
    demotions: u64,
}

impl RamCache {
    pub(super) fn new(cfg: &WeightStoreConfig, aligned_chunk_bytes: usize) -> Self {
        Self {
            next_id: 1,
            seq: 1,
            registry: HashMap::new(),
            cached: HashMap::new(),
            seen_once: HashMap::new(),
            pinned: ChunkArena::new(true, cfg.max_pinned_bytes, aligned_chunk_bytes),
            pageable: ChunkArena::new(false, cfg.max_pageable_bytes, aligned_chunk_bytes),
            retired_chunks: Vec::new(),
            pinned_hits: 0,
            pageable_hits: 0,
            disk_reads: 0,
            promotions: 0,
            demotions: 0,
        }
    }

    pub(super) const fn pinned_budget(&self) -> usize {
        self.pinned.max_bytes()
    }

    /// Install an externally pinned slab, returning `Some(region)` if budget shrank concurrently.
    pub(super) fn install_pinned_chunk(&mut self, region: AlignedRegion) -> Option<AlignedRegion> {
        self.pinned.install_chunk(region)
    }

    /// Take detached empty slabs so the caller drops them (`host_unregister`) outside `cache.lock()`.
    pub(super) fn take_retired_chunks(&mut self) -> Vec<AlignedRegion> {
        std::mem::take(&mut self.retired_chunks)
    }

    pub(super) fn register(&mut self, reg: RegisteredWeight) -> WeightId {
        let id = WeightId(self.next_id);
        self.next_id += 1;
        self.registry.insert(id, reg);
        id
    }

    pub(super) fn begin_unregister(&mut self, id: WeightId) {
        self.registry.remove(&id);
        self.seen_once.remove(&id);
    }

    pub(super) fn poll_unregister(&mut self, id: WeightId) -> Result<UnregisterStep> {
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

    pub(super) fn get_backing(&self, id: WeightId) -> Result<RegisteredWeight> {
        self.registry
            .get(&id)
            .cloned()
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown WeightId {}", id.0)))
    }

    pub(super) fn weight_nbytes(&self, id: WeightId) -> Result<usize> {
        self.registry
            .get(&id)
            .map(RegisteredWeight::nbytes)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown WeightId {}", id.0)))
    }

    pub(super) fn is_pinned_cached(&self, id: WeightId) -> bool {
        self.cached
            .get(&id)
            .is_some_and(|e| e.tier == RamTier::Pinned)
    }

    /// Single-lock lookup for `read_cpu_bytes`: rejects unregistered IDs, returns
    /// a copy of cached bytes on hit, or returns the backing descriptor on miss.
    #[cfg(test)]
    pub(super) fn read_or_get_backing(&self, id: WeightId) -> Result<ReadOrBacking> {
        let reg = self
            .registry
            .get(&id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown WeightId {}", id.0)))?;
        if let Some(entry) = self.cached.get(&id) {
            let ptr = self.arena(entry.tier).ptr(entry.span);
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
    pub(super) fn lookup_any_cached(&self, id: WeightId) -> Option<(RamTier, *const u8)> {
        let entry = self.cached.get(&id)?;
        Some((entry.tier, self.arena(entry.tier).ptr(entry.span)))
    }

    /// Look up an existing pinned-tier hit for zero-copy H2D DMA outside the lock.
    ///
    /// Increments `pinned_hits` and updates recency/heat when `update_heat` is true.
    /// Caller must immediately acquire an `EntryReadPin` before unlocking.
    pub(super) fn lookup_pinned_hit(
        &mut self,
        id: WeightId,
        expected_nbytes: usize,
        update_heat: bool,
    ) -> Option<*const u8> {
        if !self.registry.contains_key(&id) {
            return None;
        }
        let span = self
            .cached
            .get(&id)
            .filter(|e| e.tier == RamTier::Pinned && e.nbytes == expected_nbytes)
            .map(|e| e.span)?;
        let src_host = self.pinned.ptr(span);
        self.pinned_hits += 1;
        if update_heat {
            self.touch_cached(id);
        }
        Some(src_host)
    }

    /// Look up a cached hit in pinned or pageable RAM, promoting idle pageable
    /// hits to pinned RAM when `cache_in_ram` is true.
    ///
    /// Caller must immediately acquire an `EntryReadPin` for `CacheStep::Done(Some(_))`
    /// before unlocking.
    pub(super) fn lookup_or_promote_cached(
        &mut self,
        id: WeightId,
        expected_nbytes: usize,
        cache_in_ram: bool,
        allow_new_pinned: bool,
    ) -> Result<CacheStep<Option<CachedHitPtr>>> {
        if !self.registry.contains_key(&id) {
            return Ok(CacheStep::Done(None));
        }
        if let Some(src_host) = self.lookup_pinned_hit(id, expected_nbytes, cache_in_ram) {
            return Ok(CacheStep::Done(Some(CachedHitPtr::Pinned(src_host))));
        }
        let Some(src_span) = self
            .cached
            .get(&id)
            .filter(|e| e.tier == RamTier::Pageable && e.nbytes == expected_nbytes)
            .map(|e| e.span)
        else {
            return Ok(CacheStep::Done(None));
        };
        if cache_in_ram {
            match self.promote_pageable_to_pinned(id, None, allow_new_pinned, &[id])? {
                CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
                CacheStep::Done(Some(src_host)) => {
                    self.pageable_hits += 1;
                    self.touch_cached(id);
                    return Ok(CacheStep::Done(Some(CachedHitPtr::Pinned(src_host))));
                }
                CacheStep::Done(None) => {
                    self.touch_cached(id);
                }
            }
        }
        self.pageable_hits += 1;
        Ok(CacheStep::Done(Some(CachedHitPtr::Pageable(
            self.pageable.ptr(src_span),
        ))))
    }

    /// 2-hit scan-resistance admission filter used when both RAM tiers are full.
    pub(super) fn should_admit(&mut self, id: WeightId, nbytes: usize) -> bool {
        let Some(aligned) = checked_align_span(nbytes) else {
            return false;
        };
        let has_room = self.pinned.used_bytes().saturating_add(aligned) <= self.pinned.max_bytes()
            || self.pageable.used_bytes().saturating_add(aligned) <= self.pageable.max_bytes();
        let was_seen = self.seen_once.remove(&id).is_some();
        if has_room || was_seen {
            return true;
        }
        if self.seen_once.len() > 65_536 {
            self.seen_once.clear();
        }
        let seq = self.next_seq();
        self.seen_once.insert(id, seq);
        false
    }

    /// Record a disk read and admit `src` into pinned (or pageable) RAM unless
    /// `id` was concurrently unregistered or cached.
    ///
    /// Returns `CacheStep::Done(Some(pinned_ptr))` if `id` is now resident in pinned RAM;
    /// caller must immediately acquire an `EntryReadPin` before unlocking.
    pub(super) fn insert_after_disk_read(
        &mut self,
        id: WeightId,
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
                (existing.tier == RamTier::Pinned).then(|| self.pinned.ptr(existing.span)),
            ));
        }
        match self.insert_cached(id, src, allow_new_pinned, &[])? {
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

    /// Admit freshly staged region items (subject to 2-hit scan resistance) or
    /// promote idle pageable hits to pinned RAM while protecting batch siblings.
    pub(super) fn admit_or_promote_batch(
        &mut self,
        items: &[(WeightId, &[u8])],
        cursor: &mut usize,
        admitted_cur: &mut bool,
        allow_new_pinned: bool,
    ) -> Result<CacheStep<()>> {
        let batch_ids: Vec<WeightId> = items.iter().map(|&(id, _)| id).collect();
        while *cursor < items.len() {
            let (id, src) = items[*cursor];
            match self.admit_or_promote(id, src, admitted_cur, allow_new_pinned, &batch_ids)? {
                CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
                CacheStep::Done(()) => {
                    *cursor += 1;
                    *admitted_cur = false;
                }
            }
        }
        Ok(CacheStep::Done(()))
    }

    pub(super) fn record_lease(
        &mut self,
        id: WeightId,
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
        self.pinned.set_max_bytes(max_pinned_bytes);
        self.pageable.set_max_bytes(max_pageable_bytes);

        while self.pinned.used_bytes() > max_pinned_bytes {
            let Some(victim) = self.pick_victim(RamTier::Pinned, &[])? else {
                break;
            };
            self.evict_one(RamTier::Pinned, victim, &[])?;
        }
        while self.pageable.used_bytes() > max_pageable_bytes {
            let Some(victim) = self.pick_victim(RamTier::Pageable, &[])? else {
                break;
            };
            self.drop_cached(victim);
        }
        self.pinned.trim_empty_chunks(&mut self.retired_chunks);
        self.pageable.trim_empty_chunks(&mut self.retired_chunks);
        Ok(())
    }

    pub(super) fn clear_idle(&mut self) -> Result<()> {
        let ids: Vec<WeightId> = self.cached.keys().copied().collect();
        for id in ids {
            let idle = self
                .cached
                .get_mut(&id)
                .map_or(Ok(false), CachedWeight::is_idle)?;
            if idle {
                self.drop_cached(id);
            }
        }
        self.seen_once.clear();
        self.pinned.trim_empty_chunks(&mut self.retired_chunks);
        self.pageable.trim_empty_chunks(&mut self.retired_chunks);
        Ok(())
    }

    pub(super) fn stats(&self, io_buffer_reserved_bytes: usize) -> WeightStoreStats {
        let num_pinned_entries = self
            .cached
            .values()
            .filter(|c| c.tier == RamTier::Pinned)
            .count();
        let num_pageable_entries = self.cached.len() - num_pinned_entries;
        WeightStoreStats {
            pinned_used_bytes: self.pinned.used_bytes(),
            pinned_reserved_bytes: self.pinned.reserved_bytes(),
            pageable_used_bytes: self.pageable.used_bytes(),
            pageable_reserved_bytes: self.pageable.reserved_bytes(),
            io_buffer_reserved_bytes,
            max_pinned_bytes: self.pinned.max_bytes(),
            max_pageable_bytes: self.pageable.max_bytes(),
            num_pinned_entries,
            num_pageable_entries,
            pinned_hits: self.pinned_hits,
            pageable_hits: self.pageable_hits,
            disk_reads: self.disk_reads,
            promotions: self.promotions,
            demotions: self.demotions,
        }
    }

    // --- Private cache mechanics -------------------------------------------

    fn acquire_reader(&mut self, id: WeightId) {
        let entry = self
            .cached
            .get_mut(&id)
            .expect("EntryReadPin::acquire called for uncached WeightId");
        entry.active_readers = entry
            .active_readers
            .checked_add(1)
            .expect("EntryReadPin active_readers overflow");
    }

    fn release_reader(&mut self, id: WeightId) {
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.active_readers = entry.active_readers.saturating_sub(1);
        }
    }

    fn arena(&self, tier: RamTier) -> &ChunkArena {
        match tier {
            RamTier::Pinned => &self.pinned,
            RamTier::Pageable => &self.pageable,
        }
    }

    fn arena_mut(&mut self, tier: RamTier) -> &mut ChunkArena {
        match tier {
            RamTier::Pinned => &mut self.pinned,
            RamTier::Pageable => &mut self.pageable,
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    fn touch_cached(&mut self, id: WeightId) {
        let seq = self.next_seq();
        if let Some(e) = self.cached.get_mut(&id) {
            e.transfer_hits = e.transfer_hits.saturating_add(1);
            e.last_seq = seq;
        }
    }

    /// Promote an idle pageable entry into pinned RAM.
    ///
    /// Copies from `src_override` when bytes are already staged in a hot buffer, or from
    /// the existing pageable span otherwise. Caller must include `id` in `exclude`.
    fn promote_pageable_to_pinned(
        &mut self,
        id: WeightId,
        src_override: Option<&[u8]>,
        allow_new_pinned: bool,
        exclude: &[WeightId],
    ) -> Result<CacheStep<Option<*const u8>>> {
        assert!(
            exclude.contains(&id),
            "promote_pageable_to_pinned requires target WeightId in exclude"
        );
        let Some((src_span, nbytes)) = self
            .cached
            .get(&id)
            .filter(|e| {
                e.tier == RamTier::Pageable && e.active_readers == 0 && e.inflight.is_empty()
            })
            .map(|e| (e.span, e.nbytes))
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
        let dst_span = match self.alloc_pinned_with_eviction(nbytes, allow_new_pinned, exclude)? {
            CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
            CacheStep::Done(Some(span)) => span,
            CacheStep::Done(None) => return Ok(CacheStep::Done(None)),
        };
        let src_ptr = match src_override {
            Some(buf) => buf.as_ptr(),
            None => self.pageable.ptr(src_span),
        };
        let dst_ptr = self.pinned.mut_ptr(dst_span);
        // SAFETY: `src_ptr` points to `nbytes` live bytes (either caller's length-checked
        // staging slice or `src_span` in `pageable`, protected by `exclude.contains(&id)`
        // and `active_readers == 0`) disjoint from freshly allocated `dst_span` in `pinned`.
        unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, nbytes) };
        self.pageable.free(src_span);
        let e = self.cached.get_mut(&id).expect("excluded from eviction");
        e.tier = RamTier::Pinned;
        e.span = dst_span;
        self.promotions += 1;
        Ok(CacheStep::Done(Some(dst_ptr as *const u8)))
    }

    /// Insert freshly read bytes into pinned RAM (falling back to pageable RAM)
    /// with eviction. Caller must ensure `id` is not already in `self.cached`.
    fn insert_cached(
        &mut self,
        id: WeightId,
        src: &[u8],
        allow_new_pinned: bool,
        exclude: &[WeightId],
    ) -> Result<CacheStep<Option<(RamTier, *const u8)>>> {
        assert!(
            !self.cached.contains_key(&id),
            "insert_cached called for already-cached WeightId"
        );
        let nbytes = src.len();
        let seq = self.next_seq();
        let allocated = match self.alloc_pinned_with_eviction(nbytes, allow_new_pinned, exclude)? {
            CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
            CacheStep::Done(Some(span)) => Some((RamTier::Pinned, span)),
            CacheStep::Done(None) => self
                .alloc_pageable_with_eviction(nbytes, exclude)?
                .map(|span| (RamTier::Pageable, span)),
        };
        let Some((tier, span)) = allocated else {
            return Ok(CacheStep::Done(None));
        };
        let dst_ptr = self.arena_mut(tier).mut_ptr(span);
        // SAFETY: `src` is a live `nbytes`-byte slice disjoint from freshly allocated
        // `span` inside `self.arena_mut(tier)`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, nbytes) };
        self.cached
            .insert(id, CachedWeight::new(tier, span, nbytes, seq));
        Ok(CacheStep::Done(Some((tier, dst_ptr as *const u8))))
    }

    fn admit_or_promote(
        &mut self,
        id: WeightId,
        src: &[u8],
        admitted_cur: &mut bool,
        allow_new_pinned: bool,
        exclude: &[WeightId],
    ) -> Result<CacheStep<()>> {
        let nbytes = src.len();
        if nbytes == 0 || !self.registry.contains_key(&id) {
            return Ok(CacheStep::Done(()));
        }
        if self.cached.contains_key(&id) {
            match self.promote_pageable_to_pinned(id, Some(src), allow_new_pinned, exclude)? {
                CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
                CacheStep::Done(_) => {
                    self.touch_cached(id);
                    return Ok(CacheStep::Done(()));
                }
            }
        }
        if self.pinned.max_bytes() == 0 && self.pageable.max_bytes() == 0 {
            return Ok(CacheStep::Done(()));
        }
        if !*admitted_cur {
            if !self.should_admit(id, nbytes) {
                return Ok(CacheStep::Done(()));
            }
            *admitted_cur = true;
        }
        match self.insert_cached(id, src, allow_new_pinned, exclude)? {
            CacheStep::NeedPinnedChunk(cap) => Ok(CacheStep::NeedPinnedChunk(cap)),
            CacheStep::Done(_) => Ok(CacheStep::Done(())),
        }
    }

    fn drop_cached(&mut self, id: WeightId) {
        if let Some(entry) = self.cached.remove(&id) {
            self.arena_mut(entry.tier).free(entry.span);
        }
    }

    /// Bounded O(1) 32-entry sample over randomized HashMap order (Redis-style).
    fn pick_victim(&mut self, tier: RamTier, exclude: &[WeightId]) -> Result<Option<WeightId>> {
        let mut best: Option<(WeightId, u32, u64)> = None;
        let mut checked = 0usize;
        for (&id, entry) in &mut self.cached {
            if entry.tier != tier || exclude.contains(&id) || !entry.is_idle()? {
                continue;
            }
            let cand = (entry.transfer_hits, entry.last_seq);
            if best.is_none_or(|(_, bh, bs)| cand < (bh, bs)) {
                best = Some((id, entry.transfer_hits, entry.last_seq));
            }
            checked += 1;
            if checked >= 32 {
                break;
            }
        }
        Ok(best.map(|(id, _, _)| id))
    }

    fn evict_one(
        &mut self,
        tier: RamTier,
        victim_id: WeightId,
        exclude: &[WeightId],
    ) -> Result<()> {
        if tier == RamTier::Pageable {
            self.drop_cached(victim_id);
            return Ok(());
        }
        let Some((entry_span, entry_nbytes)) = self
            .cached
            .get(&victim_id)
            .filter(|e| e.tier == RamTier::Pinned)
            .map(|e| (e.span, e.nbytes))
        else {
            return Ok(());
        };
        // Allocate pageable destination BEFORE removing `victim_id` so an error
        // never leaks `entry_span` in pinned RAM (`victim_id` is pinned, so
        // pageable eviction cannot select it).
        let demote_span = if self.pageable.max_bytes() >= entry_span.alloc_len() {
            self.alloc_pageable_with_eviction(entry_nbytes, exclude)?
        } else {
            None
        };
        let Some(entry) = self.cached.remove(&victim_id) else {
            if let Some(span) = demote_span {
                self.pageable.free(span);
            }
            return Ok(());
        };
        if let Some(pageable_span) = demote_span {
            let src_ptr = self.pinned.ptr(entry.span);
            let dst_ptr = self.pageable.mut_ptr(pageable_span);
            // SAFETY: `entry.span` (in `pinned`) and `pageable_span` (in `pageable`)
            // are disjoint live allocations of at least `entry.nbytes` bytes.
            unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, entry.nbytes) };
            self.pinned.free(entry.span);
            self.cached.insert(
                victim_id,
                CachedWeight {
                    tier: RamTier::Pageable,
                    span: pageable_span,
                    nbytes: entry.nbytes,
                    inflight: Vec::new(),
                    active_readers: 0,
                    transfer_hits: entry.transfer_hits,
                    last_seq: entry.last_seq,
                },
            );
            self.demotions += 1;
        } else {
            self.pinned.free(entry.span);
        }
        Ok(())
    }

    fn alloc_pageable_with_eviction(
        &mut self,
        nbytes: usize,
        exclude: &[WeightId],
    ) -> Result<Option<ChunkSpan>> {
        let Some(aligned) = checked_align_span(nbytes) else {
            return Ok(None);
        };
        if aligned > self.pageable.max_bytes() {
            return Ok(None);
        }
        if let Some(span) = self.pageable.try_alloc_pageable(nbytes)? {
            return Ok(Some(span));
        }
        if self.pageable.reserved_bytes().saturating_add(aligned) > self.pageable.max_bytes() {
            self.pageable.trim_empty_chunks(&mut self.retired_chunks);
            if let Some(span) = self.pageable.try_alloc_pageable(nbytes)? {
                return Ok(Some(span));
            }
        }
        while let Some(victim) = self.pick_victim(RamTier::Pageable, exclude)? {
            self.evict_one(RamTier::Pageable, victim, exclude)?;
            if self.pageable.reserved_bytes().saturating_add(aligned) > self.pageable.max_bytes() {
                self.pageable.trim_empty_chunks(&mut self.retired_chunks);
            }
            if let Some(span) = self.pageable.try_alloc_pageable(nbytes)? {
                return Ok(Some(span));
            }
        }
        Ok(None)
    }

    fn alloc_pinned_with_eviction(
        &mut self,
        nbytes: usize,
        allow_new_pinned: bool,
        exclude: &[WeightId],
    ) -> Result<CacheStep<Option<ChunkSpan>>> {
        let Some(aligned) = checked_align_span(nbytes) else {
            return Ok(CacheStep::Done(None));
        };
        if aligned > self.pinned.max_bytes() {
            return Ok(CacheStep::Done(None));
        }
        if let Some(span) = self.pinned.try_alloc_existing(nbytes) {
            return Ok(CacheStep::Done(Some(span)));
        }
        if allow_new_pinned && let Some(cap) = self.pinned.planned_new_chunk_cap(nbytes) {
            return Ok(CacheStep::NeedPinnedChunk(cap));
        }
        if self.pinned.reserved_bytes().saturating_add(aligned) > self.pinned.max_bytes() {
            self.pinned.trim_empty_chunks(&mut self.retired_chunks);
            if allow_new_pinned && let Some(cap) = self.pinned.planned_new_chunk_cap(nbytes) {
                return Ok(CacheStep::NeedPinnedChunk(cap));
            }
        }
        while let Some(victim) = self.pick_victim(RamTier::Pinned, exclude)? {
            self.evict_one(RamTier::Pinned, victim, exclude)?;
            if let Some(span) = self.pinned.try_alloc_existing(nbytes) {
                return Ok(CacheStep::Done(Some(span)));
            }
            if self.pinned.reserved_bytes().saturating_add(aligned) > self.pinned.max_bytes() {
                self.pinned.trim_empty_chunks(&mut self.retired_chunks);
            }
            if allow_new_pinned && let Some(cap) = self.pinned.planned_new_chunk_cap(nbytes) {
                return Ok(CacheStep::NeedPinnedChunk(cap));
            }
        }
        Ok(CacheStep::Done(None))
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
