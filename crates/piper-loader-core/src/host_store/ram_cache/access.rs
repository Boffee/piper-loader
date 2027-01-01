//! Frequency scoreboard, cache lookups, frequency-gated admission, and
//! `pageable -> pinned` tier promotion for [`RamCache`].

#[cfg(test)]
use super::ReadOrBacking;
use super::eviction::{EvictionPolicy, contains_sorted};
use super::{CacheStep, MAX_FREQUENCY, PrefetchSpan, RamCache, RamTier};
#[cfg(test)]
use crate::error::LoaderError;
use crate::error::Result;
use crate::host_memory::{SPAN_ALIGNMENT, checked_align_span};
use crate::host_store::EntryId;
use crate::host_store::entry::InitialTier;

impl RamCache {
    #[cfg(test)]
    pub(in crate::host_store) fn is_all_in_ram(&self, ids: &[EntryId]) -> bool {
        ids.iter().all(|id| {
            self.cached.contains_key(id) || self.registry.get(id).is_some_and(|r| r.nbytes() == 0)
        })
    }

    #[cfg(test)]
    pub(in crate::host_store) fn is_all_cached(&self, ids: &[EntryId]) -> bool {
        ids.iter().all(|id| {
            self.cached.get(id).is_some_and(|entry| !entry.is_prefetch)
                || self.registry.get(id).is_some_and(|r| r.nbytes() == 0)
        })
    }

    pub(in crate::host_store) fn is_all_pinned(&self, ids: &[EntryId]) -> bool {
        ids.iter().all(|id| {
            self.is_pinned_cached(*id) || self.registry.get(id).is_some_and(|r| r.nbytes() == 0)
        })
    }

    pub(super) fn collect_prefetch_leases_outside(
        &mut self,
        window_ids: &[EntryId],
        device_id: Option<i32>,
    ) -> Vec<super::super::transfer_guard::TicketLease> {
        debug_assert!(
            window_ids.is_sorted(),
            "collect_prefetch_leases_outside requires sorted window_ids"
        );
        let mut leases = Vec::new();
        for (&id, entry) in &mut self.cached {
            if !entry.is_prefetch || contains_sorted(window_ids, id) {
                continue;
            }
            entry.in_flight.retain(|lease| !lease.is_known_complete());
            for lease in &entry.in_flight {
                if device_id.is_none_or(|dev| lease.device_id() == dev) {
                    leases.push(lease.clone());
                }
            }
        }
        leases
    }

    /// Cool `ids` in the frequency scoreboard (`frequency = 0`) without evicting or moving
    /// cached bytes, and opportunistically reap any leases already known complete
    /// (zero GPU API calls).
    pub(in crate::host_store) fn cool_entries(&mut self, ids: &[EntryId]) {
        for &id in ids {
            if let Some(registered) = self.registry.get_mut(&id) {
                registered.frequency = 0;
            }
            if let Some(entry) = self.cached.get_mut(&id) {
                let _ = entry.is_idle_no_gpu_api();
                let old_freq = entry.cached_frequency;
                if old_freq != 0 {
                    let (tier, allocated_bytes) = (entry.tier, entry.span.allocated_bytes());
                    entry.cached_frequency = 0;
                    self.get_tier_mut(tier)
                        .move_frequency_bytes(allocated_bytes, old_freq, 0);
                }
            }
        }
    }

    /// Record one logical access of `id` (`nbytes`), halving active (`> 1`) frequency counters
    /// every `~8x` total RAM budget bytes read, and return the updated `frequency`
    /// (`0..=MAX_FREQUENCY`).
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
        let decayed = self.bytes_since_decay >= threshold;
        if decayed {
            self.bytes_since_decay %= threshold;
            for registered in self.registry.values_mut() {
                if registered.frequency > 1 {
                    registered.frequency >>= 1;
                }
            }
        }
        let new_freq = {
            let registered = self.registry.get_mut(&id).expect("checked registered");
            registered.frequency = registered.frequency.saturating_add(1).min(MAX_FREQUENCY);
            registered.frequency
        };
        if decayed {
            self.rebuild_frequency_bytes();
        } else {
            self.set_cached_frequency(id, new_freq);
        }
        new_freq
    }

    /// Single-lock lookup for `read_cpu_bytes`: rejects unregistered IDs, returns
    /// a copy of cached bytes on hit, or returns the backing descriptor on miss.
    #[cfg(test)]
    pub(in crate::host_store) fn read_or_get_backing(&self, id: EntryId) -> Result<ReadOrBacking> {
        let registered = self
            .registry
            .get(&id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))?;
        if let Some(entry) = self.cached.get(&id) {
            let pointer = self.get_tier(entry.tier).arena.get_pointer(entry.span);
            // SAFETY: `&self` guarantees exclusive mutex access, keeping `entry`'s
            // chunk live and immutable for `entry.nbytes` bytes.
            return Ok(ReadOrBacking::Cached(
                unsafe { std::slice::from_raw_parts(pointer, entry.nbytes) }.to_vec(),
            ));
        }
        Ok(ReadOrBacking::Backing(registered.clone()))
    }

    /// Return `(tier, host_pointer)` for any cached entry; caller must acquire an
    /// `EntryReadLease` before dropping the cache lock.
    pub(in crate::host_store) fn lookup_any_cached(
        &mut self,
        id: EntryId,
        touch_lru: bool,
    ) -> Option<(RamTier, *const u8)> {
        let (tier, span) = self.cached.get(&id).map(|entry| (entry.tier, entry.span))?;
        let pointer = self.get_tier(tier).arena.get_pointer(span);
        if touch_lru {
            self.touch_lru(id);
        }
        Some((tier, pointer))
    }

    /// GPU-API-free mapped pinned lookup for `MailboxStager` worker reads, with optional
    /// pageable -> existing-pinned promotion on hot reads.
    ///
    /// Returns the verified UVA GPU `device_pointer` when the entry resides in (or promotes
    /// into) a mapped pinned chunk. Records the access in the frequency scoreboard and
    /// increments hit stats when `record_stats` is `true` (pass `source_offset == 0` for
    /// multi-segment reads so one entry counts as one logical access rather than `N_segments`).
    /// Caller must acquire an `EntryReadLease` on `Some(_)` before unlocking; `exclude` must be
    /// sorted ascending.
    pub(in crate::host_store) fn lookup_mapped_mailbox_read(
        &mut self,
        id: EntryId,
        expected_nbytes: usize,
        exclude: &[EntryId],
        record_stats: bool,
    ) -> Result<Option<u64>> {
        if !self.registry.contains_key(&id) {
            return Ok(None);
        }
        let Some((tier, span)) = self
            .cached
            .get(&id)
            .filter(|entry| entry.nbytes == expected_nbytes)
            .map(|entry| (entry.tier, entry.span))
        else {
            return Ok(None);
        };
        let device_pointer = if tier == RamTier::Pinned {
            let Some(device_pointer) = self.pinned.arena.get_mapped_device_pointer(span) else {
                return Ok(None);
            };
            self.touch_lru(id);
            device_pointer
        } else {
            if !self.pinned.arena.has_mapped_chunk() {
                return Ok(None);
            }
            let next_frequency = self
                .get_frequency(id)
                .saturating_add(u8::from(record_stats))
                .min(MAX_FREQUENCY);
            match self.promote_pageable_to_pinned(
                id,
                None,
                next_frequency,
                false,
                false,
                exclude,
            )? {
                CacheStep::Done(Some(_)) => {
                    let new_span = self.cached.get(&id).expect("just promoted").span;
                    let Some(device_pointer) =
                        self.pinned.arena.get_mapped_device_pointer(new_span)
                    else {
                        return Ok(None);
                    };
                    device_pointer
                }
                CacheStep::Done(None) | CacheStep::NeedPinnedChunk(_) => return Ok(None),
            }
        };
        if record_stats {
            self.record_access(id, expected_nbytes);
            match tier {
                RamTier::Pinned => self.pinned_hits += 1,
                RamTier::Pageable => self.pageable_hits += 1,
            }
        }
        Ok(Some(device_pointer))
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
            .filter(|entry| entry.tier == RamTier::Pinned && entry.nbytes == expected_nbytes)
            .map(|entry| entry.span)?;
        let source_host = self.pinned.arena.get_pointer(span);
        self.record_access(id, expected_nbytes);
        self.touch_lru(id);
        self.pinned_hits += 1;
        Some(source_host)
    }

    #[inline]
    fn get_admission_tier(&self, id: EntryId, incoming_frequency: u8) -> InitialTier {
        if self.registry.get(&id).is_some_and(|r| r.is_prefetch_disk) {
            return InitialTier::Disk;
        }
        if incoming_frequency <= 1 {
            self.get_initial_tier(id)
        } else {
            InitialTier::Pinned
        }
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
        let incoming_frequency = self.get_frequency(id);
        let step1_tier = self.get_admission_tier(id, incoming_frequency);
        if step1_tier == InitialTier::Disk {
            return Ok(false);
        }
        for tier in [RamTier::Pinned, RamTier::Pageable] {
            if tier == RamTier::Pinned && step1_tier == InitialTier::Pageable {
                continue;
            }
            let allow_new_chunk = match tier {
                RamTier::Pinned => allow_new_pinned && gpu_api_allowed,
                RamTier::Pageable => true,
            };
            let arena = &self.get_tier(tier).arena;
            if aligned > arena.max_bytes() {
                continue;
            }
            if arena.can_allocate_existing(aligned) {
                return Ok(true);
            }
            if allow_new_chunk && arena.can_grow_after_reclaim(aligned, arena.empty_chunks_bytes())
            {
                return Ok(true);
            }
            let policy = EvictionPolicy {
                incoming_frequency,
                allow_zero_tie: false,
                prefetch_only: false,
                allow_new_chunk,
                gpu_api_allowed,
                exclude: &[],
            };
            if self.plan_evictions(tier, aligned, policy)?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Admit freshly staged misses (`Some(bytes)`) or promote idle `pageable` hits (`Some` or
    /// `None` in-place) to `pinned` while protecting batch siblings from self-eviction.
    ///
    /// Caller must already have called `record_access` once per entry.
    pub(in crate::host_store) fn admit_or_promote_batch(
        &mut self,
        entries: &[(EntryId, Option<&[u8]>)],
        cursor: &mut usize,
        allow_new_pinned: bool,
    ) -> Result<CacheStep<()>> {
        let mut batch_ids: Vec<EntryId> = entries.iter().map(|&(id, _)| id).collect();
        batch_ids.sort_unstable();
        batch_ids.dedup();
        while *cursor < entries.len() {
            let (id, source) = entries[*cursor];
            match self.admit_or_promote_one(id, source, allow_new_pinned, &batch_ids)? {
                CacheStep::NeedPinnedChunk(capacity) => {
                    return Ok(CacheStep::NeedPinnedChunk(capacity));
                }
                CacheStep::Done(()) => *cursor += 1,
            }
        }
        Ok(CacheStep::Done(()))
    }

    /// GPU-API-free admission for `MailboxStager` worker threads (`read_cpu_ranges`).
    ///
    /// Reuses existing pinned chunks (`allow_new_pinned = false`, never calls `register_host`,
    /// `unregister_host`, or `is_event_complete`) and falls back to `pageable` RAM.
    /// `record_access` must already have been called for every miss before reading from disk.
    pub(in crate::host_store) fn admit_from_worker(&mut self, entries: &[(EntryId, &[u8])]) {
        if entries.is_empty()
            || (self.pinned.arena.max_bytes() == 0 && self.pageable.arena.max_bytes() == 0)
        {
            return;
        }
        let mut batch_ids: Vec<EntryId> = entries.iter().map(|&(id, _)| id).collect();
        batch_ids.sort_unstable();
        batch_ids.dedup();
        for &(id, source) in entries {
            if source.is_empty()
                || !self.registry.contains_key(&id)
                || self.cached.contains_key(&id)
            {
                continue;
            }
            let incoming_frequency = self.get_frequency(id);
            // Best-effort inside mailbox worker: OS OOM on pageable fallback skips caching
            // rather than aborting the step. `allow_new_pinned = false` guarantees
            // `NeedPinnedChunk` is never returned and zero GPU APIs are ever invoked.
            let _ = self.insert_cached(id, source, incoming_frequency, false, false, &batch_ids);
        }
    }

    /// Atomic GPU-API-free cached lookup + optional `pageable -> pinned` promotion for
    /// `MailboxStager` worker threads (`read_cpu_ranges`).
    ///
    /// Always returns `(pre_lookup_tier, live_current_pointer)` resolved AFTER any promotion
    /// mutation so callers never hold a raw pointer across a span move/free. `exclude` must be
    /// sorted ascending and include `id` when `try_promote` is true.
    pub(in crate::host_store) fn lookup_worker_cached(
        &mut self,
        id: EntryId,
        exclude: &[EntryId],
        try_promote: bool,
    ) -> Option<(RamTier, *const u8)> {
        if !self.registry.contains_key(&id) {
            return None;
        }
        let (initial_tier, initial_span) =
            self.cached.get(&id).map(|entry| (entry.tier, entry.span))?;
        if initial_tier == RamTier::Pinned {
            self.touch_lru(id);
            return Some((RamTier::Pinned, self.pinned.arena.get_pointer(initial_span)));
        }
        if try_promote {
            let incoming_frequency = self.get_frequency(id);
            let _ = self.promote_pageable_to_pinned(
                id,
                None,
                incoming_frequency,
                false,
                false,
                exclude,
            );
        }
        // Re-resolve the live span after any promotion attempt so the returned pointer always
        // matches the span protected by the caller's subsequent `EntryReadLease`.
        let (live_tier, live_span) = self.cached.get(&id).map(|entry| (entry.tier, entry.span))?;
        self.touch_lru(id);
        let live_pointer = match live_tier {
            RamTier::Pinned => self.pinned.arena.get_pointer(live_span),
            RamTier::Pageable => self.pageable.arena.get_pointer(live_span),
        };
        Some((initial_tier, live_pointer))
    }

    /// Promote an idle `pageable` entry into `pinned` when Door 1 allows it.
    ///
    /// Copies from `source_override` when bytes are already staged in a hot buffer, or from
    /// the existing pageable span otherwise. Caller must pass sorted `exclude` containing `id`.
    fn promote_pageable_to_pinned(
        &mut self,
        id: EntryId,
        source_override: Option<&[u8]>,
        incoming_frequency: u8,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<Option<*const u8>>> {
        debug_assert!(
            exclude.is_sorted(),
            "promote_pageable_to_pinned requires sorted exclude"
        );
        assert!(
            contains_sorted(exclude, id),
            "promote_pageable_to_pinned requires target EntryId in exclude"
        );
        if self.get_admission_tier(id, incoming_frequency) != InitialTier::Pinned {
            return Ok(CacheStep::Done(None));
        }
        let Some(nbytes) = self
            .cached
            .get_mut(&id)
            .filter(|entry| entry.tier == RamTier::Pageable)
            .and_then(|entry| {
                entry
                    .is_idle_mode(gpu_api_allowed)
                    .ok()
                    .filter(|&idle| idle)
                    .map(|_| entry.nbytes)
            })
        else {
            return Ok(CacheStep::Done(None));
        };
        if let Some(buffer) = source_override {
            assert_eq!(
                buffer.len(),
                nbytes,
                "promote_pageable_to_pinned source_override length mismatch"
            );
        }
        let policy = EvictionPolicy {
            incoming_frequency,
            allow_zero_tie: false,
            prefetch_only: false,
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            exclude,
        };
        let mut deferred_demotes: Vec<(EntryId, Vec<u8>)> = Vec::new();
        let destination_span = match self.allocate_in_tier(
            RamTier::Pinned,
            nbytes,
            policy,
            Some(&mut deferred_demotes),
        ) {
            Ok(CacheStep::Done(Some(span))) => span,
            other => {
                self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude);
                return other.map(|step| match step {
                    CacheStep::NeedPinnedChunk(capacity) => CacheStep::NeedPinnedChunk(capacity),
                    CacheStep::Done(_) => CacheStep::Done(None),
                });
            }
        };
        let Some(source_entry) = self.remove_cached_entry(id) else {
            self.pinned.arena.free(destination_span);
            self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude);
            return Ok(CacheStep::Done(None));
        };
        let destination_pointer = match source_override {
            Some(buffer) => self.write_cached_slice(id, RamTier::Pinned, destination_span, buffer),
            None => self.copy_cached_between_tiers(
                id,
                RamTier::Pageable,
                source_entry.span,
                RamTier::Pinned,
                destination_span,
                source_entry.nbytes,
            ),
        };
        self.pageable.arena.free(source_entry.span);
        // Flush deferred discardable pinned -> pageable demotions AFTER freeing `source_entry.span`
        // so victims take `id`'s vacated pageable space instead of evicting innocent pageable
        // siblings or dropping to disk. Best-effort/infallible: `id`'s promotion is committed.
        self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude);
        self.compact_lru_if_needed(RamTier::Pageable);
        self.promotions += 1;
        Ok(CacheStep::Done(Some(destination_pointer)))
    }

    fn flush_deferred_demotes(
        &mut self,
        deferred: Vec<(EntryId, Vec<u8>)>,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) {
        for (victim_id, buffer) in deferred {
            if buffer.is_empty()
                || !self.registry.contains_key(&victim_id)
                || self.cached.contains_key(&victim_id)
            {
                continue;
            }
            let victim_frequency = self.get_frequency(victim_id);
            let policy = EvictionPolicy {
                incoming_frequency: victim_frequency,
                allow_zero_tie: victim_frequency == 0,
                prefetch_only: false,
                allow_new_chunk: true,
                gpu_api_allowed,
                exclude,
            };
            // Best-effort: an OS pageable allocation OOM safely skips re-caching the victim.
            if let Ok(CacheStep::Done(Some(pageable_span))) =
                self.allocate_in_tier(RamTier::Pageable, buffer.len(), policy, None)
            {
                self.write_cached_slice(victim_id, RamTier::Pageable, pageable_span, &buffer);
                self.demotions += 1;
            }
        }
    }

    /// Insert freshly read bytes into `pinned` (Door 1), falling back to `pageable` (Door 2).
    /// Caller must ensure `id` is not already in `self.cached`.
    fn insert_cached(
        &mut self,
        id: EntryId,
        source: &[u8],
        incoming_frequency: u8,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<Option<(RamTier, *const u8)>>> {
        assert!(
            !self.cached.contains_key(&id),
            "insert_cached called for already-cached EntryId"
        );
        let step1_tier = self.get_admission_tier(id, incoming_frequency);
        if step1_tier == InitialTier::Disk {
            return Ok(CacheStep::Done(None));
        }
        let nbytes = source.len();
        let pin_policy = EvictionPolicy {
            incoming_frequency,
            allow_zero_tie: false,
            prefetch_only: false,
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            exclude,
        };
        let pinned_step = if step1_tier == InitialTier::Pageable {
            CacheStep::Done(None)
        } else {
            self.allocate_in_tier(RamTier::Pinned, nbytes, pin_policy, None)?
        };
        let allocated = match pinned_step {
            CacheStep::NeedPinnedChunk(capacity) => {
                return Ok(CacheStep::NeedPinnedChunk(capacity));
            }
            CacheStep::Done(Some(span)) => Some((RamTier::Pinned, span)),
            CacheStep::Done(None) => {
                let page_policy = EvictionPolicy {
                    allow_new_chunk: true,
                    ..pin_policy
                };
                match self.allocate_in_tier(RamTier::Pageable, nbytes, page_policy, None)? {
                    CacheStep::Done(Some(span)) => Some((RamTier::Pageable, span)),
                    CacheStep::Done(None) | CacheStep::NeedPinnedChunk(_) => None,
                }
            }
        };
        let Some((tier, span)) = allocated else {
            return Ok(CacheStep::Done(None));
        };
        let destination_pointer = self.write_cached_slice(id, tier, span, source);
        Ok(CacheStep::Done(Some((tier, destination_pointer))))
    }

    fn admit_or_promote_one(
        &mut self,
        id: EntryId,
        source: Option<&[u8]>,
        allow_new_pinned: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<()>> {
        if !self.registry.contains_key(&id) {
            return Ok(CacheStep::Done(()));
        }
        let incoming_frequency = self.get_frequency(id);
        if let Some(tier) = self.cached.get(&id).map(|entry| entry.tier) {
            if tier == RamTier::Pageable {
                match self.promote_pageable_to_pinned(
                    id,
                    source,
                    incoming_frequency,
                    allow_new_pinned,
                    true,
                    exclude,
                )? {
                    CacheStep::NeedPinnedChunk(capacity) => {
                        return Ok(CacheStep::NeedPinnedChunk(capacity));
                    }
                    CacheStep::Done(Some(_)) => return Ok(CacheStep::Done(())),
                    CacheStep::Done(None) => {}
                }
            }
            self.touch_lru(id);
            return Ok(CacheStep::Done(()));
        }
        let Some(bytes) = source.filter(|slice| !slice.is_empty()) else {
            return Ok(CacheStep::Done(()));
        };
        if self.pinned.arena.max_bytes() == 0 && self.pageable.arena.max_bytes() == 0 {
            return Ok(CacheStep::Done(()));
        }
        match self.insert_cached(
            id,
            bytes,
            incoming_frequency,
            allow_new_pinned,
            true,
            exclude,
        )? {
            CacheStep::NeedPinnedChunk(capacity) => Ok(CacheStep::NeedPinnedChunk(capacity)),
            CacheStep::Done(_) => Ok(CacheStep::Done(())),
        }
    }

    fn allocate_worker_span(
        &mut self,
        nbytes: usize,
        try_pinned: bool,
        base_policy: EvictionPolicy<'_>,
    ) -> Result<Option<(RamTier, super::chunk_arena::ChunkSpan)>> {
        if try_pinned
            && let CacheStep::Done(Some(span)) =
                self.allocate_in_tier(RamTier::Pinned, nbytes, base_policy, None)?
        {
            return Ok(Some((RamTier::Pinned, span)));
        }
        let pageable_policy = EvictionPolicy {
            allow_new_chunk: true,
            ..base_policy
        };
        if let CacheStep::Done(Some(span)) =
            self.allocate_in_tier(RamTier::Pageable, nbytes, pageable_policy, None)?
        {
            return Ok(Some((RamTier::Pageable, span)));
        }
        Ok(None)
    }

    /// Reserve an unpublished, 4 KiB-aligned span in existing pinned chunks or pageable RAM
    /// for a GPU-API-free background prefetch worker (`Prefetcher`).
    ///
    /// First attempts normal cache admission (honoring `InitialTier` and active frequency gating);
    /// when `id` is `Disk`-tier or cache tiers are full, falls back to a disposable prefetch
    /// (`is_prefetch = true`, `cached_frequency == 0`) span that can only recycle idle prefetch
    /// entries outside `exclude`, never evicting cached RAM entries.
    pub(in crate::host_store) fn reserve_prefetch_span(
        &mut self,
        id: EntryId,
        exclude: &[EntryId],
    ) -> Result<Option<PrefetchSpan>> {
        debug_assert!(
            exclude.is_sorted(),
            "reserve_prefetch_span requires sorted exclude"
        );
        if self.cached.contains_key(&id)
            || (self.pinned.arena.max_bytes() == 0 && self.pageable.arena.max_bytes() == 0)
        {
            return Ok(None);
        }
        let Some(registered) = self.registry.get(&id).cloned() else {
            return Ok(None);
        };
        let nbytes = registered.nbytes();
        if nbytes == 0 {
            return Ok(None);
        }

        let incoming_frequency = self.get_frequency(id).max(1);
        let step1_tier = self.get_admission_tier(id, incoming_frequency);
        let cached_alloc = if step1_tier == InitialTier::Disk {
            None
        } else {
            let policy = EvictionPolicy {
                incoming_frequency,
                allow_zero_tie: false,
                prefetch_only: false,
                allow_new_chunk: false,
                gpu_api_allowed: false,
                exclude,
            };
            self.allocate_worker_span(nbytes, step1_tier != InitialTier::Pageable, policy)?
                .map(|(tier, span)| (tier, span, false))
        };
        let allocated = match cached_alloc {
            Some(found) => Some(found),
            None => {
                let policy = EvictionPolicy {
                    incoming_frequency: 0,
                    allow_zero_tie: true,
                    prefetch_only: true,
                    allow_new_chunk: false,
                    gpu_api_allowed: false,
                    exclude,
                };
                self.allocate_worker_span(nbytes, true, policy)?
                    .map(|(tier, span)| (tier, span, true))
            }
        };

        let Some((tier, span, is_prefetch)) = allocated else {
            return Ok(None);
        };
        let destination = self.get_tier_mut(tier).arena.get_mut_pointer(span);
        self.active_prefetch_writes += 1;
        Ok(Some(PrefetchSpan {
            id,
            tier,
            span,
            nbytes,
            is_prefetch,
            destination,
            registered,
        }))
    }

    /// Commit a completed [`PrefetchSpan`] into `self.cached` (or free it if unregistered or
    /// already cached concurrently). Caller must drop `take_retired_pageable()` outside lock.
    pub(in crate::host_store) fn commit_prefetch_span(
        &mut self,
        reservation: PrefetchSpan,
        count_disk_read: bool,
    ) {
        self.active_prefetch_writes = self.active_prefetch_writes.saturating_sub(1);
        let within_budget = {
            let arena = &self.get_tier(reservation.tier).arena;
            arena.used_bytes() <= arena.max_bytes()
        };
        if !within_budget
            || !self.registry.contains_key(&reservation.id)
            || self.cached.contains_key(&reservation.id)
        {
            self.get_tier_mut(reservation.tier)
                .arena
                .free(reservation.span);
            if reservation.tier == RamTier::Pageable {
                self.pageable.trim_empty();
            }
            return;
        }
        self.register_cached_span(
            reservation.id,
            reservation.tier,
            reservation.span,
            reservation.nbytes,
            reservation.is_prefetch,
        );
        if count_disk_read {
            self.disk_reads += 1;
        }
    }

    /// Release an aborted or failed [`PrefetchSpan`] without publishing it. Caller must drop
    /// `take_retired_pageable()` outside lock.
    pub(in crate::host_store) fn abort_prefetch_span(&mut self, reservation: PrefetchSpan) {
        self.active_prefetch_writes = self.active_prefetch_writes.saturating_sub(1);
        self.get_tier_mut(reservation.tier)
            .arena
            .free(reservation.span);
        if reservation.tier == RamTier::Pageable {
            self.pageable.trim_empty();
        }
    }
}
