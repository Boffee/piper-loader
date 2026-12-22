//! Frequency scoreboard, cache lookups, frequency-gated admission, and
//! `pageable -> pinned` tier promotion for [`RamCache`].

#[cfg(test)]
use super::ReadOrBacking;
use super::eviction::EvictPolicy;
use super::{CacheStep, CachedHitPtr, MailboxReadHit, RamCache, RamTier};
#[cfg(test)]
use crate::error::LoaderError;
use crate::error::Result;
use crate::host_memory::{SPAN_ALIGNMENT, checked_align_span};
use crate::host_store::EntryId;

/// Maximum per-entry decaying frequency counter (`0..=7`).
const MAX_FREQ: u8 = 7;

impl RamCache {
    /// Cool `ids` in the frequency scoreboard (`freq = 0`) without evicting or moving
    /// cached bytes, and opportunistically reap any leases already known complete
    /// (zero GPU API calls).
    pub(in crate::host_store) fn cool_entries(&mut self, ids: &[EntryId]) {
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
    pub(in crate::host_store) fn record_access(&mut self, id: EntryId, nbytes: usize) -> u8 {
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
    pub(in crate::host_store) fn read_or_get_backing(&self, id: EntryId) -> Result<ReadOrBacking> {
        let reg = self
            .registry
            .get(&id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))?;
        if let Some(entry) = self.cached.get(&id).filter(|e| !e.writing) {
            let ptr = self.tier_ref(entry.tier).arena.ptr(entry.span);
            // SAFETY: `&self` guarantees exclusive mutex access, keeping `entry`'s
            // chunk live and immutable for `entry.nbytes` bytes.
            return Ok(ReadOrBacking::Cached(
                unsafe { std::slice::from_raw_parts(ptr, entry.nbytes) }.to_vec(),
            ));
        }
        Ok(ReadOrBacking::Backing(reg.clone()))
    }

    /// Return `(tier, host_ptr)` for any cached entry; caller must acquire an
    /// `EntryReadLease` before dropping the cache lock.
    pub(in crate::host_store) fn lookup_any_cached(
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
    /// `record_stats` is `true` (pass `src_off == 0` for multi-segment reads so one entry
    /// counts as one logical access rather than `N_segments` accesses).
    /// Caller must acquire an `EntryReadLease` on `Some(_)` before unlocking.
    pub(in crate::host_store) fn lookup_mailbox_read(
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
    /// `pinned_hits`. Caller must immediately acquire an `EntryReadLease` before unlocking.
    pub(in crate::host_store) fn lookup_pinned_hit(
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
    /// and must acquire an `EntryReadLease` on `Done(Some(_))` before unlocking.
    pub(in crate::host_store) fn lookup_or_promote_cached(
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
    pub(in crate::host_store) fn should_admit_miss(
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
    /// caller must immediately acquire an `EntryReadLease` before unlocking.
    pub(in crate::host_store) fn insert_after_disk_read(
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
    pub(in crate::host_store) fn admit_or_promote_batch(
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
    /// Reuses existing pinned chunks (`allow_new_pinned = false`, never calls `host_register`,
    /// `host_unregister`, or `event_query`) and falls back to `pageable` RAM. `record_access`
    /// must already have been called for every miss before reading from disk.
    pub(in crate::host_store) fn admit_from_worker(&mut self, items: &[(EntryId, &[u8])]) {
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
}
