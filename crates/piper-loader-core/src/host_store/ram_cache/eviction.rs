//! Frequency-gated eviction planning, single-copy tier demotion (`pinned -> pageable`),
//! and tier storage allocation for [`RamCache`].

use std::collections::{BTreeMap, HashMap};

use super::chunk_arena::{ChunkArena, ChunkSpan};
use super::{CacheStep, EntryState, RamCache, RamTier, ResidencyKind, TierStorage};
use crate::error::Result;
use crate::host_memory::{AlignedRegion, checked_align_span};
use crate::host_store::EntryId;

#[inline]
const fn max_beatable_frequency(incoming: u8, allow_zero_tie: bool) -> Option<u8> {
    match incoming {
        0 if allow_zero_tie => Some(0),
        0 => None,
        1 | 2 => Some(0),
        freq => Some(freq - 2),
    }
}

#[inline]
pub(super) fn contains_sorted(ids: &[EntryId], target: EntryId) -> bool {
    if ids.len() <= 8 {
        ids.contains(&target)
    } else {
        ids.binary_search(&target).is_ok()
    }
}

#[derive(Clone, Copy)]
pub(super) struct EvictionPolicy<'a> {
    pub(super) incoming_frequency: u8,
    pub(super) allow_zero_tie: bool,
    pub(super) prefetch_only: bool,
    pub(super) allow_new_chunk: bool,
    pub(super) gpu_api_allowed: bool,
    pub(super) exclude: &'a [EntryId],
}

/// Incremental `O(log F)` per-chunk free-interval coalescer for pinned `plan_pinned_evictions`.
#[derive(Default)]
struct ChunkEvictionState {
    candidates: Vec<(ChunkSpan, EntryId)>,
    freed_bytes: usize,
    emptied: bool,
    runs: BTreeMap<usize, usize>,
}

impl ChunkEvictionState {
    fn insert_coalesced_run(
        &mut self,
        arena: &ChunkArena,
        chunk_index: usize,
        span: ChunkSpan,
    ) -> (usize, usize) {
        let (mut start, mut end) = (span.offset(), span.end());
        let (left_hole, right_hole) = arena.find_adjacent_free_holes(chunk_index, start, end);
        if let Some((&prev_start, &prev_end)) = self.runs.range(..=start).next_back()
            && prev_end == start
        {
            self.runs.remove(&prev_start);
            start = prev_start;
        } else if let Some(hole_start) = left_hole {
            start = hole_start;
        }
        if let Some(next_end) = self.runs.remove(&end) {
            end = next_end;
        } else if let Some(hole_end) = right_hole {
            end = hole_end;
        }
        self.runs.insert(start, end);
        (start, end)
    }

    fn select_winning_victims(
        &self,
        run_start: usize,
        run_end: usize,
        aligned_need: usize,
        min_free_bytes: usize,
    ) -> Option<Vec<EntryId>> {
        let mut run_candidates: Vec<(ChunkSpan, EntryId)> = self
            .candidates
            .iter()
            .copied()
            .filter(|&(span, _)| span.is_within(run_start, run_end))
            .collect();
        run_candidates.sort_unstable_by_key(|&(span, _)| span.offset());
        let mut victims = Vec::with_capacity(run_candidates.len());
        let mut run_freed = 0usize;
        for (pos, &(span, victim_id)) in run_candidates.iter().enumerate() {
            victims.push(victim_id);
            run_freed = run_freed.saturating_add(span.allocated_bytes());
            let covered_end = run_candidates
                .get(pos + 1)
                .map_or(run_end, |&(next, _)| next.offset());
            if covered_end - run_start >= aligned_need && run_freed >= min_free_bytes {
                return Some(victims);
            }
        }
        (self.freed_bytes >= min_free_bytes)
            .then(|| self.candidates.iter().map(|&(_, id)| id).collect())
    }
}

impl RamCache {
    pub(super) fn collect_shrink_victims(&mut self, tier: RamTier) -> Result<Vec<EntryId>> {
        let mut candidates = Vec::new();
        for (&id, state) in &mut self.entries {
            let freq = state.eviction_frequency();
            if let Some(span) = state.residency_mut()
                && span.tier() == tier
                && span.is_idle()?
            {
                candidates.push((freq, span.lru_generation, id));
            }
        }
        candidates.sort_unstable_by_key(|&(freq, lru_gen, _)| (freq, lru_gen));
        Ok(candidates.into_iter().map(|(_, _, id)| id).collect())
    }

    #[inline]
    fn qualifies_victim(
        &self,
        id: EntryId,
        tier: RamTier,
        lru_gen: u64,
        max_freq: u8,
        prefetch_only: bool,
    ) -> Option<(usize, Option<ChunkSpan>)> {
        let state = self.entries.get(&id)?;
        let span = state.residency()?;
        if span.tier() != tier || span.lru_generation != lru_gen {
            return None;
        }
        if prefetch_only {
            if span.kind != ResidencyKind::RollingPrefetch {
                return None;
            }
        } else if span.kind == ResidencyKind::Cached && state.eviction_frequency() > max_freq {
            return None;
        }
        let chunk_span = match span.storage {
            TierStorage::Pinned(cs) => Some(cs),
            TierStorage::Pageable(_) => None,
        };
        Some((span.allocated_bytes(), chunk_span))
    }

    /// Plan idle LRU victims in `RamTier::Pageable` (O(1) exit when `prefetch_only && prefetch_bytes == 0`).
    pub(super) fn plan_pageable_evictions(
        &mut self,
        aligned_need: usize,
        policy: EvictionPolicy<'_>,
        extra_headroom: usize,
    ) -> Result<Option<Vec<EntryId>>> {
        debug_assert!(policy.exclude.is_sorted());
        let Some(max_freq) =
            max_beatable_frequency(policy.incoming_frequency, policy.allow_zero_tie)
        else {
            return Ok(None);
        };
        if aligned_need > self.pageable.max_bytes {
            return Ok(None);
        }
        let min_free = self
            .pageable
            .used_bytes
            .saturating_add(aligned_need)
            .saturating_sub(self.pageable.max_bytes.saturating_add(extra_headroom));
        if min_free == 0 {
            return Ok(Some(Vec::new()));
        }
        let mut remaining = self
            .pageable
            .accounting
            .eligible_bytes(max_freq as usize, policy.prefetch_only);
        if remaining < min_free {
            return Ok(None);
        }

        let (mut victims, mut freed) = (Vec::new(), 0usize);
        for i in 0..self.pageable.accounting.lru.len() {
            #[cfg(test)]
            if policy.prefetch_only {
                self.prefetch_eviction_lru_scans += 1;
            }
            let (id, lru_gen) = self.pageable.accounting.lru[i];
            let Some((bytes, _)) = self.qualifies_victim(
                id,
                RamTier::Pageable,
                lru_gen,
                max_freq,
                policy.prefetch_only,
            ) else {
                continue;
            };
            remaining = remaining.saturating_sub(bytes);
            let idle = !contains_sorted(policy.exclude, id)
                && self
                    .entries
                    .get_mut(&id)
                    .and_then(EntryState::residency_mut)
                    .expect("checked cached")
                    .is_idle_mode(policy.gpu_api_allowed)?;
            if idle {
                freed = freed.saturating_add(bytes);
                victims.push(id);
                if freed >= min_free {
                    return Ok(Some(victims));
                }
            }
            if remaining == 0 || freed.saturating_add(remaining) < min_free {
                break;
            }
        }
        Ok(None)
    }

    /// Plan idle LRU victims in `RamTier::Pinned` proven to yield a contiguous run `>= aligned_need`
    /// or fresh chunk capacity (O(1) exit when `prefetch_only && prefetch_bytes == 0`).
    pub(super) fn plan_pinned_evictions(
        &mut self,
        aligned_need: usize,
        policy: EvictionPolicy<'_>,
    ) -> Result<Option<Vec<EntryId>>> {
        debug_assert!(policy.exclude.is_sorted());
        let Some(max_freq) =
            max_beatable_frequency(policy.incoming_frequency, policy.allow_zero_tie)
        else {
            return Ok(None);
        };
        let max_bytes = self.pinned.arena.max_bytes();
        if aligned_need > max_bytes {
            return Ok(None);
        }
        let min_free = self
            .pinned
            .arena
            .used_bytes()
            .saturating_add(aligned_need)
            .saturating_sub(max_bytes);
        let mut remaining = self
            .pinned
            .accounting
            .eligible_bytes(max_freq as usize, policy.prefetch_only);
        if remaining == 0 || remaining < min_free {
            return Ok(None);
        }

        let can_grow = policy.allow_new_chunk;
        let (mut victims, mut freed) = (Vec::new(), 0usize);
        let mut contiguous_ready = self.pinned.arena.has_free_run(aligned_need);
        let mut reclaimed_reserved = if can_grow {
            self.pinned.arena.empty_chunks_bytes()
        } else {
            0
        };
        let mut per_chunk: HashMap<usize, ChunkEvictionState> = HashMap::new();

        for i in 0..self.pinned.accounting.lru.len() {
            #[cfg(test)]
            if policy.prefetch_only {
                self.prefetch_eviction_lru_scans += 1;
            }
            let (id, lru_gen) = self.pinned.accounting.lru[i];
            let Some((bytes, Some(span))) =
                self.qualifies_victim(id, RamTier::Pinned, lru_gen, max_freq, policy.prefetch_only)
            else {
                continue;
            };
            remaining = remaining.saturating_sub(bytes);
            let idle = !contains_sorted(policy.exclude, id)
                && self
                    .entries
                    .get_mut(&id)
                    .and_then(EntryState::residency_mut)
                    .expect("checked cached")
                    .is_idle_mode(policy.gpu_api_allowed)?;
            if !idle {
                if remaining == 0 || freed.saturating_add(remaining) < min_free {
                    break;
                }
                continue;
            }

            freed = freed.saturating_add(bytes);
            victims.push(id);
            let arena = &self.pinned.arena;
            let chunk_index = span.chunk_index();
            if !contiguous_ready || can_grow {
                let state = per_chunk.entry(chunk_index).or_default();
                state.freed_bytes = state.freed_bytes.saturating_add(bytes);
                if !contiguous_ready && arena.get_chunk_capacity(chunk_index) >= aligned_need {
                    state.candidates.push((span, id));
                    let (run_start, run_end) = state.insert_coalesced_run(arena, chunk_index, span);
                    if run_end - run_start >= aligned_need {
                        if let Some(winning) =
                            state.select_winning_victims(run_start, run_end, aligned_need, min_free)
                        {
                            return Ok(Some(winning));
                        }
                        contiguous_ready = true;
                    }
                }
                if can_grow && !state.emptied {
                    let reclaimed =
                        arena.compute_reclaim_bytes_if_emptied(chunk_index, state.freed_bytes);
                    if reclaimed > 0 {
                        state.emptied = true;
                        reclaimed_reserved = reclaimed_reserved.saturating_add(reclaimed);
                    }
                }
            }
            if freed >= min_free
                && (contiguous_ready
                    || (can_grow && arena.can_grow_after_reclaim(aligned_need, reclaimed_reserved)))
            {
                return Ok(Some(victims));
            }
            if remaining == 0 {
                break;
            }
        }
        Ok(None)
    }

    /// Single-copy `pinned -> pageable` demotion using per-entry `AlignedRegion` (zero `deferred_demotes`).
    pub(super) fn evict_pinned_to_pageable(
        &mut self,
        victim_id: EntryId,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
        extra_pageable_headroom: usize,
    ) -> Result<()> {
        let Some((nbytes, freq, kind, is_live)) = self.entries.get(&victim_id).and_then(|s| {
            let span = s.residency()?;
            (span.tier() == RamTier::Pinned).then(|| {
                (
                    span.nbytes,
                    s.eviction_frequency(),
                    span.kind,
                    s.live().is_some(),
                )
            })
        }) else {
            return Ok(());
        };
        if kind == ResidencyKind::RollingPrefetch || !is_live {
            self.evict_cached(victim_id);
            return Ok(());
        }
        let region = if self.pageable.aligned_bytes_for(nbytes).is_some() {
            let policy = EvictionPolicy {
                incoming_frequency: freq,
                allow_zero_tie: freq == 0,
                prefetch_only: false,
                allow_new_chunk: true,
                gpu_api_allowed,
                exclude,
            };
            self.allocate_pageable(nbytes, policy, extra_pageable_headroom)?
        } else {
            None
        };
        let Some(cached) = self.take_cached_span(victim_id) else {
            if let Some(r) = region {
                self.pageable.release(r);
            }
            return Ok(());
        };
        let TierStorage::Pinned(pinned_span) = cached.storage else {
            unreachable!("checked Pinned");
        };
        if let Some(region) = region {
            let src = self.pinned.arena.get_pointer(pinned_span);
            // SAFETY: `pinned_span` is live in `Pinned` and disjoint from fresh `AlignedRegion`.
            unsafe {
                self.write_storage_bytes(
                    victim_id,
                    TierStorage::Pageable(region),
                    src,
                    cached.nbytes,
                );
            }
            self.demotions += 1;
        }
        self.pinned.arena.free(pinned_span);
        Ok(())
    }

    pub(in crate::host_store) fn trim_pageable_to_budget(&mut self, exclude: &[EntryId]) {
        debug_assert!(exclude.is_sorted());
        if self.pageable.used_bytes <= self.pageable.max_bytes {
            return;
        }
        // Bucket non-excluded idle pageable entries by frequency (`0..=MAX_FREQUENCY`) while
        // scanning `pageable.accounting.lru` in FIFO/LRU order, so we evict lowest-frequency,
        // oldest-LRU victims first across all frequencies regardless of `excess` magnitude.
        let mut buckets: [Vec<EntryId>; super::FREQUENCY_TABLE_LEN] =
            std::array::from_fn(|_| Vec::new());
        for index in 0..self.pageable.accounting.lru.len() {
            let (id, lru_gen) = self.pageable.accounting.lru[index];
            if contains_sorted(exclude, id) {
                continue;
            }
            let Some(state) = self.entries.get_mut(&id) else {
                continue;
            };
            let freq = state.eviction_frequency() as usize;
            let Some(span) = state.residency_mut() else {
                continue;
            };
            if span.tier() == RamTier::Pageable
                && span.lru_generation == lru_gen
                && span.is_idle_no_gpu_api()
            {
                buckets[freq].push(id);
            }
        }
        for bucket in buckets {
            for victim in bucket {
                if self.pageable.used_bytes <= self.pageable.max_bytes {
                    break;
                }
                self.evict_cached(victim);
            }
            if self.pageable.used_bytes <= self.pageable.max_bytes {
                break;
            }
        }
        self.compact_lru_if_needed(RamTier::Pageable);
    }

    pub(super) fn allocate_pageable(
        &mut self,
        nbytes: usize,
        policy: EvictionPolicy<'_>,
        extra_headroom: usize,
    ) -> Result<Option<AlignedRegion>> {
        let Some(aligned) = self.pageable.aligned_bytes_for(nbytes) else {
            return Ok(None);
        };
        if let Some(region) = self.pageable.try_allocate_within(nbytes, extra_headroom)? {
            return Ok(Some(region));
        }
        let Some(victims) = self.plan_pageable_evictions(aligned, policy, extra_headroom)? else {
            return Ok(None);
        };
        for victim in victims {
            self.evict_cached(victim);
        }
        self.compact_lru_if_needed(RamTier::Pageable);
        self.pageable.try_allocate_within(nbytes, extra_headroom)
    }

    fn try_allocate_pinned(
        &mut self,
        nbytes: usize,
        allow_new_chunk: bool,
        gpu_api_allowed: bool,
    ) -> CacheStep<Option<ChunkSpan>> {
        if let Some(span) = self.pinned.arena.try_allocate_existing(nbytes) {
            return CacheStep::Done(Some(span));
        }
        if allow_new_chunk {
            if let Some(cap) = self.pinned.arena.plan_new_chunk_capacity(nbytes) {
                return CacheStep::NeedPinnedChunk(cap);
            }
            if gpu_api_allowed
                && self.pinned.arena.can_grow_after_reclaim(
                    checked_align_span(nbytes).unwrap_or(usize::MAX),
                    self.pinned.arena.empty_chunks_bytes(),
                )
            {
                self.pinned.trim_empty();
                if let Some(cap) = self.pinned.arena.plan_new_chunk_capacity(nbytes) {
                    return CacheStep::NeedPinnedChunk(cap);
                }
            }
        }
        CacheStep::Done(None)
    }

    pub(super) fn allocate_pinned(
        &mut self,
        nbytes: usize,
        policy: EvictionPolicy<'_>,
        extra_pageable_headroom: usize,
    ) -> Result<CacheStep<Option<ChunkSpan>>> {
        let Some(aligned) = checked_align_span(nbytes) else {
            return Ok(CacheStep::Done(None));
        };
        if aligned > self.pinned.arena.max_bytes() {
            return Ok(CacheStep::Done(None));
        }
        match self.try_allocate_pinned(nbytes, policy.allow_new_chunk, policy.gpu_api_allowed) {
            CacheStep::Done(None) => {}
            other => return Ok(other),
        }
        let Some(victims) = self.plan_pinned_evictions(aligned, policy)? else {
            return Ok(CacheStep::Done(None));
        };
        for victim in victims {
            self.evict_pinned_to_pageable(
                victim,
                policy.gpu_api_allowed,
                policy.exclude,
                extra_pageable_headroom,
            )?;
        }
        self.compact_lru_if_needed(RamTier::Pinned);
        Ok(self.try_allocate_pinned(nbytes, policy.allow_new_chunk, policy.gpu_api_allowed))
    }
}
