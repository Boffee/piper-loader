//! Frequency scoreboard, cache lookups, frequency-gated admission, and
//! `pageable -> pinned` tier promotion for [`RamCache`].

#[cfg(test)]
use super::ReadOrBacking;
use super::eviction::EvictionPolicy;
use super::{CacheStep, CachedHitPointer, MailboxReadHit, RamCache, RamTier};
#[cfg(test)]
use crate::error::LoaderError;
use crate::error::Result;
use crate::host_memory::{SPAN_ALIGNMENT, checked_align_span};
use crate::host_store::EntryId;
use crate::host_store::entry::InitialTier;

/// Maximum per-entry decaying frequency counter (`0..=7`).
const MAX_FREQUENCY: u8 = 7;

impl RamCache {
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
        if self.bytes_since_decay >= threshold {
            self.bytes_since_decay %= threshold;
            for registered in self.registry.values_mut() {
                if registered.frequency > 1 {
                    registered.frequency >>= 1;
                }
            }
        }
        let registered = self.registry.get_mut(&id).expect("checked registered");
        registered.frequency = registered.frequency.saturating_add(1).min(MAX_FREQUENCY);
        registered.frequency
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

    /// GPU-API-free cached lookup for `MailboxStager` worker reads, with optional
    /// pageable -> existing-pinned promotion on hot reads.
    ///
    /// Records the access in the frequency scoreboard and increments hit stats when
    /// `record_stats` is `true` (pass `source_offset == 0` for multi-segment reads so one entry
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
            .filter(|entry| entry.nbytes == expected_nbytes)
            .map(|entry| (entry.tier, entry.span))
        else {
            return Ok(None);
        };
        let hit = if tier == RamTier::Pinned {
            let mapped_device = self.pinned.arena.get_mapped_device_pointer(span);
            if only_mapped && mapped_device.is_none() {
                return Ok(None);
            }
            self.touch_lru(id);
            match mapped_device {
                Some(device_pointer) => MailboxReadHit::MappedPinned { device_pointer },
                None => MailboxReadHit::HostCopy {
                    host_pointer: self.pinned.arena.get_pointer(span),
                    tier: RamTier::Pinned,
                },
            }
        } else {
            if only_mapped && !self.pinned.arena.has_mapped_chunk() {
                return Ok(None);
            }
            let next_frequency = self
                .get_frequency(id)
                .saturating_add(u8::from(record_stats))
                .min(MAX_FREQUENCY);
            let mut promote_exclude = Vec::with_capacity(exclude.len() + 1);
            promote_exclude.extend_from_slice(exclude);
            if !promote_exclude.contains(&id) {
                promote_exclude.push(id);
            }
            match self.promote_pageable_to_pinned(
                id,
                None,
                next_frequency,
                false,
                false,
                &promote_exclude,
            )? {
                CacheStep::Done(Some(host_pointer)) => {
                    let new_span = self.cached.get(&id).expect("just promoted").span;
                    let mapped_device = self.pinned.arena.get_mapped_device_pointer(new_span);
                    if only_mapped && mapped_device.is_none() {
                        return Ok(None);
                    }
                    match mapped_device {
                        Some(device_pointer) => MailboxReadHit::MappedPinned { device_pointer },
                        None => MailboxReadHit::HostCopy { host_pointer, tier },
                    }
                }
                CacheStep::Done(None) | CacheStep::NeedPinnedChunk(_) => {
                    if only_mapped {
                        return Ok(None);
                    }
                    self.touch_lru(id);
                    MailboxReadHit::HostCopy {
                        host_pointer: self.pageable.arena.get_pointer(span),
                        tier,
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
            .filter(|entry| entry.tier == RamTier::Pinned && entry.nbytes == expected_nbytes)
            .map(|entry| entry.span)?;
        let source_host = self.pinned.arena.get_pointer(span);
        self.record_access(id, expected_nbytes);
        self.touch_lru(id);
        self.pinned_hits += 1;
        Some(source_host)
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
    ) -> Result<CacheStep<Option<CachedHitPointer>>> {
        if !self.registry.contains_key(&id) {
            return Ok(CacheStep::Done(None));
        }
        let Some((tier, source_span)) = self
            .cached
            .get(&id)
            .filter(|entry| entry.nbytes == expected_nbytes)
            .map(|entry| (entry.tier, entry.span))
        else {
            return Ok(CacheStep::Done(None));
        };
        if tier == RamTier::Pinned {
            self.touch_lru(id);
            self.pinned_hits += 1;
            return Ok(CacheStep::Done(Some(CachedHitPointer::Pinned(
                self.pinned.arena.get_pointer(source_span),
            ))));
        }
        let incoming_frequency = self.get_frequency(id);
        match self.promote_pageable_to_pinned(
            id,
            None,
            incoming_frequency,
            allow_new_pinned,
            true,
            &[id],
        )? {
            CacheStep::NeedPinnedChunk(capacity) => {
                return Ok(CacheStep::NeedPinnedChunk(capacity));
            }
            CacheStep::Done(Some(source_host)) => {
                self.pageable_hits += 1;
                return Ok(CacheStep::Done(Some(CachedHitPointer::Pinned(source_host))));
            }
            CacheStep::Done(None) => self.touch_lru(id),
        }
        self.pageable_hits += 1;
        Ok(CacheStep::Done(Some(CachedHitPointer::Pageable(
            self.pageable.arena.get_pointer(source_span),
        ))))
    }

    #[inline]
    fn get_admission_tier(&self, id: EntryId, incoming_frequency: u8) -> InitialTier {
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
                allow_new_chunk,
                gpu_api_allowed,
                ignore_frequency: false,
                discardable_only: false,
                exclude: &[],
            };
            if self.plan_evictions(tier, aligned, policy)?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Record a disk read and admit `source` into `pinned` (falling back to `pageable`) unless
    /// `id` was concurrently unregistered or cached.
    ///
    /// Returns `CacheStep::Done(Some(pinned_pointer))` if `id` is now resident in `pinned`;
    /// caller must immediately acquire an `EntryReadLease` before unlocking.
    pub(in crate::host_store) fn insert_after_disk_read(
        &mut self,
        id: EntryId,
        source: &[u8],
        allow_new_pinned: bool,
    ) -> Result<CacheStep<Option<*const u8>>> {
        if !self.registry.contains_key(&id) {
            self.disk_reads += 1;
            return Ok(CacheStep::Done(None));
        }
        if let Some(existing) = self.cached.get(&id) {
            self.disk_reads += 1;
            return Ok(CacheStep::Done(
                (existing.tier == RamTier::Pinned)
                    .then(|| self.pinned.arena.get_pointer(existing.span)),
            ));
        }
        let incoming_frequency = self.get_frequency(id);
        match self.insert_cached(id, source, incoming_frequency, allow_new_pinned, true, &[])? {
            CacheStep::NeedPinnedChunk(capacity) => Ok(CacheStep::NeedPinnedChunk(capacity)),
            CacheStep::Done(result) => {
                self.disk_reads += 1;
                Ok(CacheStep::Done(
                    result
                        .filter(|(tier, _)| *tier == RamTier::Pinned)
                        .map(|(_, pointer)| pointer),
                ))
            }
        }
    }

    /// Admit freshly staged region misses or promote idle `pageable` hits to `pinned`
    /// while protecting batch siblings from self-eviction.
    ///
    /// Caller must already have called `record_access` once per entry.
    pub(in crate::host_store) fn admit_or_promote_batch(
        &mut self,
        entries: &[(EntryId, &[u8])],
        cursor: &mut usize,
        allow_new_pinned: bool,
    ) -> Result<CacheStep<()>> {
        let batch_ids: Vec<EntryId> = entries.iter().map(|&(id, _)| id).collect();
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
        let batch_ids: Vec<EntryId> = entries.iter().map(|&(id, _)| id).collect();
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

    /// Promote an idle `pageable` entry into `pinned` when Door 1 allows it.
    ///
    /// Copies from `source_override` when bytes are already staged in a hot buffer, or from
    /// the existing pageable span otherwise. Caller must include `id` in `exclude`.
    fn promote_pageable_to_pinned(
        &mut self,
        id: EntryId,
        source_override: Option<&[u8]>,
        incoming_frequency: u8,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<Option<*const u8>>> {
        assert!(
            exclude.contains(&id),
            "promote_pageable_to_pinned requires target EntryId in exclude"
        );
        if self.get_admission_tier(id, incoming_frequency) != InitialTier::Pinned {
            return Ok(CacheStep::Done(None));
        }
        let Some((source_span, nbytes, is_state)) = self
            .cached
            .get_mut(&id)
            .filter(|entry| entry.tier == RamTier::Pageable)
            .and_then(|entry| {
                entry
                    .is_idle_mode(gpu_api_allowed)
                    .ok()
                    .filter(|&idle| idle)
                    .map(|_| (entry.span, entry.nbytes, entry.is_state))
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
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            ignore_frequency: false,
            discardable_only: false,
            exclude,
        };
        let mut deferred_demotes: Vec<(EntryId, Vec<u8>)> = Vec::new();
        let allocation_result =
            self.allocate_in_tier(RamTier::Pinned, nbytes, policy, Some(&mut deferred_demotes));
        let destination_span = match allocation_result {
            Ok(CacheStep::NeedPinnedChunk(capacity)) => {
                let _ = self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude);
                return Ok(CacheStep::NeedPinnedChunk(capacity));
            }
            Ok(CacheStep::Done(Some(span))) => span,
            Ok(CacheStep::Done(None)) => {
                self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude)?;
                return Ok(CacheStep::Done(None));
            }
            Err(error) => {
                let _ = self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude);
                return Err(error);
            }
        };
        let destination_pointer = match source_override {
            Some(buffer) => self.write_cached_slice(id, RamTier::Pinned, destination_span, buffer),
            None => self.copy_cached_between_tiers(
                id,
                RamTier::Pageable,
                source_span,
                RamTier::Pinned,
                destination_span,
                nbytes,
                is_state,
            ),
        };
        self.pageable.arena.free(source_span);
        self.pageable.remove_live();
        // Flush deferred pinned -> pageable demotions AFTER freeing `source_span` so victims
        // take `id`'s vacated pageable space instead of evicting innocent pageable siblings
        // or dropping to disk.
        self.flush_deferred_demotes(deferred_demotes, gpu_api_allowed, exclude)?;
        self.compact_lru_if_needed(RamTier::Pageable);
        self.promotions += 1;
        Ok(CacheStep::Done(Some(destination_pointer)))
    }

    fn flush_deferred_demotes(
        &mut self,
        deferred: Vec<(EntryId, Vec<u8>)>,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<()> {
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
                allow_new_chunk: true,
                gpu_api_allowed,
                ignore_frequency: false,
                discardable_only: true,
                exclude,
            };
            if let CacheStep::Done(Some(pageable_span)) =
                self.allocate_in_tier(RamTier::Pageable, buffer.len(), policy, None)?
            {
                self.write_cached_slice(victim_id, RamTier::Pageable, pageable_span, &buffer);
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
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            ignore_frequency: false,
            discardable_only: false,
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
                    discardable_only: true,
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
        source: &[u8],
        allow_new_pinned: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<()>> {
        let nbytes = source.len();
        if nbytes == 0 || !self.registry.contains_key(&id) {
            return Ok(CacheStep::Done(()));
        }
        let incoming_frequency = self.get_frequency(id);
        if let Some(tier) = self.cached.get(&id).map(|entry| entry.tier) {
            if tier == RamTier::Pageable {
                match self.promote_pageable_to_pinned(
                    id,
                    Some(source),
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
        if self.pinned.arena.max_bytes() == 0 && self.pageable.arena.max_bytes() == 0 {
            return Ok(CacheStep::Done(()));
        }
        match self.insert_cached(
            id,
            source,
            incoming_frequency,
            allow_new_pinned,
            true,
            exclude,
        )? {
            CacheStep::NeedPinnedChunk(capacity) => Ok(CacheStep::NeedPinnedChunk(capacity)),
            CacheStep::Done(_) => Ok(CacheStep::Done(())),
        }
    }
}
