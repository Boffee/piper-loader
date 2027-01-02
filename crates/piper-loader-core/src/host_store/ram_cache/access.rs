//! Frequency scoreboard, cache lookups, frequency-gated direct span reservation,
//! and single-copy `pageable -> pinned` tier promotion for [`RamCache`].

use parking_lot::Mutex;

#[cfg(test)]
use super::ReadOrBacking;
use super::chunk_arena::ChunkSpan;
use super::eviction::{EvictionPolicy, contains_sorted, max_beatable_priority};
use super::{
    CacheStep, CommittedTransfer, EntryReadLease, EntryState, MAX_FREQUENCY, RamCache, RamTier,
    TierStorage, UnpublishedSpan, UnpublishedSpanGuard,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::SPAN_ALIGNMENT;
use crate::host_store::entry::{EntryId, PlacementHint, RegisteredEntry};

impl RamCache {
    #[cfg(test)]
    pub(in crate::host_store) fn is_all_in_ram(&self, ids: &[EntryId]) -> bool {
        ids.iter().all(|&id| {
            self.get_live(id)
                .is_some_and(|e| e.residency.is_some() || e.backing.nbytes() == 0)
        })
    }

    #[cfg(test)]
    pub(in crate::host_store) fn is_all_cached(&self, ids: &[EntryId]) -> bool {
        ids.iter().all(|&id| {
            self.get_live(id).is_some_and(|e| {
                e.residency.as_ref().is_some_and(|s| !s.is_rolling_prefetch)
                    || e.backing.nbytes() == 0
            })
        })
    }

    pub(in crate::host_store) fn is_all_pinned(&self, ids: &[EntryId]) -> bool {
        ids.iter().all(|&id| {
            self.get_live(id).is_some_and(|e| {
                e.residency
                    .as_ref()
                    .is_some_and(|s| s.tier() == RamTier::Pinned)
                    || e.backing.nbytes() == 0
            })
        })
    }

    pub(super) fn collect_prefetch_leases_outside(
        &mut self,
        window_ids: &[EntryId],
        device_id: Option<i32>,
    ) -> Vec<super::super::transfer_guard::TicketLease> {
        debug_assert!(window_ids.is_sorted());
        let mut leases = Vec::new();
        for &id in &self.rolling_prefetch_ids {
            if contains_sorted(window_ids, id) {
                continue;
            }
            let Some(span) = self
                .entries
                .get_mut(&id)
                .and_then(EntryState::residency_mut)
            else {
                continue;
            };
            span.in_flight.retain(|l| !l.is_known_complete());
            leases.extend(
                span.in_flight
                    .iter()
                    .filter(|l| device_id.is_none_or(|dev| l.device_id() == dev))
                    .cloned(),
            );
        }
        leases
    }

    /// Cool `ids` (`frequency = 0`) without evicting bytes, reaping known-complete leases.
    pub(in crate::host_store) fn cool_entries(&mut self, ids: &[EntryId]) {
        for &id in ids {
            let change = self.get_live_mut(id).and_then(|entry| {
                let old_freq = std::mem::replace(&mut entry.frequency, 0);
                let span = entry.residency.as_mut()?;
                let _ = span.is_idle_no_gpu_api();
                (!span.is_rolling_prefetch && old_freq != 0)
                    .then(|| (span.tier(), span.allocated_bytes(), old_freq))
            });
            if let Some((tier, bytes, old_freq)) = change {
                self.get_accounting_mut(tier)
                    .move_priority_bytes(bytes, 1 + old_freq, 1);
            }
        }
    }

    /// Record one logical access of `id` (`nbytes`), halving active (`> 1`) frequencies every
    /// `~8x` total RAM budget bytes read, returning the updated frequency (`0..=7`).
    pub(in crate::host_store) fn record_access(&mut self, id: EntryId, nbytes: usize) -> u8 {
        let total_budget = self
            .pinned
            .arena
            .max_bytes()
            .saturating_add(self.pageable.max_bytes) as u64;
        if total_budget == 0 || self.get_live(id).is_none() {
            return 0;
        }
        let threshold = total_budget.saturating_mul(8).max(SPAN_ALIGNMENT as u64);
        self.bytes_since_decay = self
            .bytes_since_decay
            .saturating_add(nbytes.max(SPAN_ALIGNMENT) as u64);
        let decayed = self.bytes_since_decay >= threshold;
        if decayed {
            self.bytes_since_decay %= threshold;
            for entry in self.entries.values_mut().filter_map(EntryState::live_mut) {
                if entry.frequency > 1 {
                    entry.frequency >>= 1;
                }
            }
        }
        let entry = self.get_live_mut(id).expect("checked Live");
        let old_freq = entry.frequency;
        entry.frequency = old_freq.saturating_add(1).min(MAX_FREQUENCY);
        let new_freq = entry.frequency;
        let cached_info = entry
            .residency
            .as_ref()
            .filter(|s| !s.is_rolling_prefetch)
            .map(|s| (s.tier(), s.allocated_bytes()));
        if decayed {
            self.rebuild_priority_bytes();
        } else if let Some((tier, bytes)) = cached_info {
            self.get_accounting_mut(tier)
                .move_priority_bytes(bytes, 1 + old_freq, 1 + new_freq);
        }
        new_freq
    }

    #[cfg(test)]
    pub(in crate::host_store) fn read_or_get_backing(&self, id: EntryId) -> Result<ReadOrBacking> {
        let entry = self
            .get_live(id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown EntryId {}", id.0)))?;
        if let Some(span) = &entry.residency {
            let ptr = self.storage_pointer(&span.storage);
            // SAFETY: `&self` holds exclusive mutex access, keeping `span` live for `span.nbytes`.
            return Ok(ReadOrBacking::Cached(
                unsafe { std::slice::from_raw_parts(ptr, span.nbytes) }.to_vec(),
            ));
        }
        Ok(ReadOrBacking::Backing(entry.backing.clone()))
    }

    pub(in crate::host_store) fn lookup_any_cached(
        &mut self,
        id: EntryId,
        touch_lru: bool,
    ) -> Option<(RamTier, *const u8)> {
        let span = self.get_live(id)?.residency.as_ref()?;
        let out = (span.tier(), self.storage_pointer(&span.storage));
        if touch_lru {
            self.touch_lru(id);
        }
        Some(out)
    }

    #[inline]
    fn get_pinned_span(&self, id: EntryId) -> Option<ChunkSpan> {
        match &self.get_live(id)?.residency.as_ref()?.storage {
            TierStorage::Pinned(span) => Some(*span),
            TierStorage::Pageable(_) => None,
        }
    }

    /// GPU-API-free mapped pinned lookup for `MailboxStager` workers, promoting hot pageable hits.
    pub(in crate::host_store) fn lookup_mapped_mailbox_read(
        &mut self,
        id: EntryId,
        expected_nbytes: usize,
        exclude: &[EntryId],
        record_stats: bool,
    ) -> Result<Option<u64>> {
        let initial_tier = match self
            .get_live(id)
            .and_then(|e| e.residency.as_ref())
            .filter(|s| s.nbytes == expected_nbytes)
        {
            Some(span) => span.tier(),
            None => return Ok(None),
        };
        let device_pointer = if initial_tier == RamTier::Pinned {
            let span = self.get_pinned_span(id).expect("checked Pinned");
            let Some(ptr) = self.pinned.arena.get_mapped_device_pointer(span) else {
                return Ok(None);
            };
            self.touch_lru(id);
            ptr
        } else {
            if !self.pinned.arena.has_mapped_chunk() {
                return Ok(None);
            }
            let freq = self
                .get_frequency(id)
                .saturating_add(u8::from(record_stats))
                .min(MAX_FREQUENCY);
            match self.promote_pageable_to_pinned(id, freq, false, false, exclude)? {
                CacheStep::Done(Some(_)) => {
                    let Some(ptr) = self
                        .get_pinned_span(id)
                        .and_then(|s| self.pinned.arena.get_mapped_device_pointer(s))
                    else {
                        return Ok(None);
                    };
                    ptr
                }
                CacheStep::Done(None) | CacheStep::NeedPinnedChunk(_) => return Ok(None),
            }
        };
        if record_stats {
            self.record_access(id, expected_nbytes);
            match initial_tier {
                RamTier::Pinned => self.pinned_hits += 1,
                RamTier::Pageable => self.pageable_hits += 1,
            }
        }
        Ok(Some(device_pointer))
    }

    /// Look up a pinned-tier hit, recording access, touching LRU, and incrementing `pinned_hits`.
    pub(in crate::host_store) fn lookup_pinned_hit(
        &mut self,
        id: EntryId,
        expected_nbytes: usize,
    ) -> Option<*const u8> {
        let span = self
            .get_live(id)?
            .residency
            .as_ref()
            .filter(|s| s.nbytes == expected_nbytes)?;
        let TierStorage::Pinned(chunk_span) = span.storage else {
            return None;
        };
        let ptr = self.pinned.arena.get_pointer(chunk_span);
        self.record_access(id, expected_nbytes);
        self.touch_lru(id);
        self.pinned_hits += 1;
        Some(ptr)
    }

    pub(in crate::host_store) fn lookup_worker_cached(
        &mut self,
        id: EntryId,
        exclude: &[EntryId],
        try_promote: bool,
    ) -> Option<(RamTier, *const u8)> {
        let initial_tier = self.get_live(id)?.residency.as_ref()?.tier();
        if initial_tier == RamTier::Pageable && try_promote {
            let freq = self.get_frequency(id);
            let _ = self.promote_pageable_to_pinned(id, freq, false, false, exclude);
        }
        let (_, live_ptr) = self.lookup_any_cached(id, true)?;
        Some((initial_tier, live_ptr))
    }

    /// Single-copy `Pageable -> Pinned` promotion crediting `id`'s vacated pageable bytes to
    /// demoting pinned victims (zero `deferred_demotes`).
    pub(in crate::host_store) fn promote_pageable_to_pinned(
        &mut self,
        id: EntryId,
        incoming_frequency: u8,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<Option<*const u8>>> {
        debug_assert!(exclude.is_sorted());
        assert!(contains_sorted(exclude, id));
        if self.get_admission_hint(id, incoming_frequency) != PlacementHint::Pinned {
            return Ok(CacheStep::Done(None));
        }
        let Some((nbytes, source_allocated)) = self
            .get_live_mut(id)
            .and_then(|e| e.residency.as_mut())
            .filter(|s| s.tier() == RamTier::Pageable)
            .map(|s| {
                Result::Ok((
                    s.is_idle_mode(gpu_api_allowed)?,
                    s.nbytes,
                    s.allocated_bytes(),
                ))
            })
            .transpose()?
            .and_then(|(idle, n, alloc)| idle.then_some((n, alloc)))
        else {
            return Ok(CacheStep::Done(None));
        };

        let policy = EvictionPolicy {
            max_victim_priority: max_beatable_priority(incoming_frequency, false),
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            exclude,
        };
        let dst_span = match self.allocate_pinned(nbytes, policy, source_allocated) {
            Ok(CacheStep::Done(Some(span))) => span,
            other => {
                self.trim_pageable_to_budget(exclude);
                return other.map(|step| match step {
                    CacheStep::NeedPinnedChunk(cap) => CacheStep::NeedPinnedChunk(cap),
                    CacheStep::Done(_) => CacheStep::Done(None),
                });
            }
        };
        let Some(source_span) = self.take_cached_span(id) else {
            self.pinned.arena.free(dst_span);
            self.trim_pageable_to_budget(exclude);
            return Ok(CacheStep::Done(None));
        };
        let TierStorage::Pageable(source_region) = source_span.storage else {
            unreachable!("checked Pageable");
        };
        // SAFETY: `source_region` is owned and disjoint from `dst_span` in `Pinned`.
        let ptr = unsafe {
            self.write_storage_bytes(
                id,
                TierStorage::Pinned(dst_span),
                source_region.as_pointer(),
                source_span.nbytes,
            )
        };
        self.pageable.release(source_region);
        if self.pageable.used_bytes > self.pageable.max_bytes {
            self.trim_pageable_to_budget(exclude);
        } else {
            self.compact_lru_if_needed(RamTier::Pageable);
        }
        self.promotions += 1;
        Ok(CacheStep::Done(Some(ptr)))
    }

    fn allocate_tier_storage(
        &mut self,
        nbytes: usize,
        try_pinned: bool,
        policy: EvictionPolicy<'_>,
    ) -> Result<CacheStep<Option<TierStorage>>> {
        if try_pinned {
            match self.allocate_pinned(nbytes, policy, 0)? {
                CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
                CacheStep::Done(Some(span)) => {
                    return Ok(CacheStep::Done(Some(TierStorage::Pinned(span))));
                }
                CacheStep::Done(None) => {}
            }
        }
        let page_policy = EvictionPolicy {
            allow_new_chunk: true,
            ..policy
        };
        let pageable = match self.allocate_pageable(nbytes, page_policy, 0) {
            Ok(region) => region.map(TierStorage::Pageable),
            Err(LoaderError::Capacity(_)) => None,
            Err(error) => return Err(error),
        };
        Ok(CacheStep::Done(pageable))
    }

    fn get_uncached_backing(&self, id: EntryId) -> Option<RegisteredEntry> {
        if self.pinned.arena.max_bytes() == 0 && self.pageable.max_bytes == 0 {
            return None;
        }
        self.get_live(id)
            .filter(|e| e.residency.is_none() && e.backing.nbytes() > 0)
            .map(|e| e.backing.clone())
    }

    fn build_unpublished_span(
        &mut self,
        id: EntryId,
        mut storage: TierStorage,
        is_rolling_prefetch: bool,
        registered: RegisteredEntry,
    ) -> UnpublishedSpan {
        let nbytes = registered.nbytes();
        let destination = self.storage_mut_pointer(&mut storage);
        self.active_unpublished_writes += 1;
        UnpublishedSpan {
            id,
            storage,
            nbytes,
            is_rolling_prefetch,
            destination,
            registered,
        }
    }

    /// Reserve an unpublished target span in `Pinned` or `Pageable` RAM across GPU transfers,
    /// mailbox worker misses, and background rolling prefetch.
    pub(in crate::host_store) fn reserve_unpublished_span(
        &mut self,
        id: EntryId,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        allow_rolling_prefetch: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<Option<UnpublishedSpan>>> {
        debug_assert!(exclude.is_sorted());
        let Some(registered) = self.get_uncached_backing(id) else {
            return Ok(CacheStep::Done(None));
        };
        let nbytes = registered.nbytes();
        let freq = if allow_rolling_prefetch {
            self.get_frequency(id).max(1)
        } else {
            self.get_frequency(id)
        };
        let hint = self.get_admission_hint(id, freq);
        if !hint.is_disk() {
            let policy = EvictionPolicy {
                max_victim_priority: max_beatable_priority(freq, false),
                allow_new_chunk: allow_new_pinned && gpu_api_allowed,
                gpu_api_allowed,
                exclude,
            };
            match self.allocate_tier_storage(nbytes, hint != PlacementHint::Pageable, policy)? {
                CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
                CacheStep::Done(Some(storage)) => {
                    return Ok(CacheStep::Done(Some(
                        self.build_unpublished_span(id, storage, false, registered),
                    )));
                }
                CacheStep::Done(None) => {}
            }
        }
        if allow_rolling_prefetch {
            let policy = EvictionPolicy {
                max_victim_priority: Some(0),
                allow_new_chunk: false,
                gpu_api_allowed: false,
                exclude,
            };
            if let CacheStep::Done(Some(storage)) =
                self.allocate_tier_storage(nbytes, true, policy)?
            {
                return Ok(CacheStep::Done(Some(
                    self.build_unpublished_span(id, storage, true, registered),
                )));
            }
        }
        Ok(CacheStep::Done(None))
    }

    #[inline]
    fn is_storage_within_budget(&self, storage: &TierStorage) -> bool {
        match storage {
            TierStorage::Pinned(_) => {
                self.pinned.arena.used_bytes() <= self.pinned.arena.max_bytes()
            }
            TierStorage::Pageable(_) => self.pageable.used_bytes <= self.pageable.max_bytes,
        }
    }

    pub(in crate::host_store) fn commit_unpublished_span(
        &mut self,
        res: UnpublishedSpan,
        count_disk_read: bool,
    ) {
        self.active_unpublished_writes = self.active_unpublished_writes.saturating_sub(1);
        if !self.is_storage_within_budget(&res.storage)
            || self.get_live(res.id).is_none_or(|e| e.residency.is_some())
        {
            self.free_storage(res.storage);
            return;
        }
        self.register_cached_span(res.id, res.storage, res.nbytes, res.is_rolling_prefetch);
        if count_disk_read {
            self.disk_reads += 1;
        }
    }

    pub(in crate::host_store) fn commit_unpublished_for_transfer<'a>(
        &mut self,
        cache: &'a Mutex<RamCache>,
        res: UnpublishedSpan,
    ) -> CommittedTransfer<'a> {
        self.active_unpublished_writes = self.active_unpublished_writes.saturating_sub(1);
        self.disk_reads += 1;

        let (tier, source_host) = match self.get_live(res.id) {
            Some(entry) if entry.residency.is_some() => {
                self.free_storage(res.storage);
                self.lookup_any_cached(res.id, true)
                    .expect("checked cached")
            }
            Some(_) if self.is_storage_within_budget(&res.storage) => {
                let out = (res.storage.tier(), self.storage_pointer(&res.storage));
                self.register_cached_span(res.id, res.storage, res.nbytes, res.is_rolling_prefetch);
                out
            }
            _ => {
                self.active_unpublished_writes += 1;
                return CommittedTransfer::Unpublished(UnpublishedSpanGuard::new(cache, res));
            }
        };
        let lease = EntryReadLease::acquire(cache, self, res.id);
        match tier {
            RamTier::Pinned => CommittedTransfer::Pinned { source_host, lease },
            RamTier::Pageable => CommittedTransfer::Pageable { source_host, lease },
        }
    }

    pub(in crate::host_store) fn abort_unpublished_span(&mut self, res: UnpublishedSpan) {
        self.active_unpublished_writes = self.active_unpublished_writes.saturating_sub(1);
        self.free_storage(res.storage);
    }
}
