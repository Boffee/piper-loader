//! Frequency-gated eviction planning, tier demotion (`pinned -> pageable`),
//! and tier span allocation for [`RamCache`].

use std::collections::HashMap;

use super::chunk_arena::ChunkSpan;
use super::{CacheStep, RamCache, RamTier};
use crate::error::Result;
use crate::host_memory::checked_align_span;
use crate::host_store::EntryId;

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

#[derive(Clone, Copy)]
pub(super) struct EvictionPolicy<'a> {
    pub(super) incoming_frequency: u8,
    pub(super) allow_zero_tie: bool,
    pub(super) allow_new_chunk: bool,
    pub(super) gpu_api_allowed: bool,
    pub(super) ignore_frequency: bool,
    pub(super) discardable_only: bool,
    pub(super) exclude: &'a [EntryId],
}

impl RamCache {
    /// Collect all idle entries in `tier` ordered coldest-first (`(frequency, lru_generation)`)
    /// in one pass for explicit `set_budgets()` shrinking.
    pub(super) fn collect_shrink_victims(&mut self, tier: RamTier) -> Result<Vec<EntryId>> {
        let mut candidates: Vec<(u8, u64, EntryId)> = Vec::new();
        for (&id, entry) in &mut self.cached {
            if entry.tier != tier || !entry.is_idle()? {
                continue;
            }
            let is_live_state = entry.is_state && self.registry.contains_key(&id);
            if tier == RamTier::Pageable && is_live_state {
                continue;
            }
            let frequency = self
                .registry
                .get(&id)
                .map_or(0, |registered| registered.frequency);
            candidates.push((frequency, entry.lru_generation, id));
        }
        candidates
            .sort_unstable_by_key(|&(frequency, lru_generation, _)| (frequency, lru_generation));
        Ok(candidates.into_iter().map(|(_, _, id)| id).collect())
    }

    /// Compute total bytes currently available in `pageable` (free budget + idle discardable
    /// weights) to absorb `pinned -> pageable` state demotions.
    pub(super) fn compute_pageable_capacity_for_state_demotes(
        &mut self,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<usize> {
        let max_pageable = self.pageable.arena.max_bytes();
        if max_pageable == 0 {
            return Ok(0);
        }
        let mut locked_bytes = 0usize;
        for (&id, entry) in &mut self.cached {
            if entry.tier != RamTier::Pageable {
                continue;
            }
            let is_live_state = entry.is_state && self.registry.contains_key(&id);
            if is_live_state || exclude.contains(&id) || !entry.is_idle_mode(gpu_api_allowed)? {
                locked_bytes = locked_bytes.saturating_add(entry.span.allocated_bytes());
            }
        }
        Ok(max_pageable.saturating_sub(locked_bytes))
    }

    /// Plan an ordered list of qualifying idle LRU victims in `tier` proven to yield either a
    /// contiguous free span `>= aligned_need` or enough emptied chunk capacity to grow a fresh
    /// chunk, returning `None` (with zero mutations!) if no qualifying plan can succeed.
    pub(super) fn plan_evictions(
        &mut self,
        tier: RamTier,
        aligned_need: usize,
        policy: EvictionPolicy<'_>,
    ) -> Result<Option<Vec<EntryId>>> {
        let can_grow = policy.allow_new_chunk;
        let max_bytes = self.get_tier(tier).arena.max_bytes();
        if aligned_need > max_bytes {
            return Ok(None);
        }
        let used_bytes = self.get_tier(tier).arena.used_bytes();
        let lru_length = self.get_tier(tier).lru.len();

        let pageable_max = self.pageable.arena.max_bytes();
        let pageable_state_capacity = if tier == RamTier::Pinned && !policy.discardable_only {
            self.compute_pageable_capacity_for_state_demotes(
                policy.gpu_api_allowed,
                policy.exclude,
            )?
        } else {
            0
        };
        let mut planned_state_demotes = 0usize;

        let mut victims = Vec::new();
        let mut freed_total = 0usize;
        let mut contiguous_ready = self.get_tier(tier).arena.has_free_run(aligned_need);
        let mut reclaimed_reserved = if can_grow {
            self.get_tier(tier).arena.empty_chunks_bytes()
        } else {
            0
        };
        // Per chunk: (candidate spans, freed bytes, victim IDs, emptied flag).
        let mut per_chunk: HashMap<usize, (Vec<ChunkSpan>, usize, Vec<EntryId>, bool)> =
            HashMap::new();

        for index in 0..lru_length {
            let (id, lru_generation) = self.get_tier(tier).lru[index];
            if policy.exclude.contains(&id) {
                continue;
            }
            let (span, is_idle, entry_is_state) = {
                let Some(entry) = self.cached.get_mut(&id) else {
                    continue;
                };
                if entry.tier != tier || entry.lru_generation != lru_generation {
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
                    || span.allocated_bytes() > pageable_max
                    || planned_state_demotes.saturating_add(span.allocated_bytes())
                        > pageable_state_capacity
                {
                    continue;
                }
            }
            if !policy.ignore_frequency
                && !beats_victim(
                    policy.incoming_frequency,
                    self.get_frequency(id),
                    policy.allow_zero_tie,
                )
            {
                continue;
            }
            if is_live_state {
                planned_state_demotes =
                    planned_state_demotes.saturating_add(span.allocated_bytes());
            }
            freed_total = freed_total.saturating_add(span.allocated_bytes());
            victims.push(id);

            let chunk_index = span.chunk_index();
            let (chunk_spans, chunk_freed, chunk_victims, chunk_emptied) = per_chunk
                .entry(chunk_index)
                .or_insert_with(|| (Vec::new(), 0, Vec::new(), false));
            chunk_spans.push(span);
            *chunk_freed = chunk_freed.saturating_add(span.allocated_bytes());
            chunk_victims.push(id);

            let arena = &self.get_tier(tier).arena;
            if let Some((run_start, run_end)) =
                arena.probe_chunk_fit_run_after_freeing(chunk_index, aligned_need, chunk_spans)
            {
                let mut run_victims = Vec::new();
                let mut run_freed = 0usize;
                for (&candidate_span, &victim_id) in chunk_spans.iter().zip(chunk_victims.iter()) {
                    if candidate_span.is_within(run_start, run_end) {
                        run_victims.push(victim_id);
                        run_freed = run_freed.saturating_add(candidate_span.allocated_bytes());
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
                    .saturating_sub(*chunk_freed)
                    .saturating_add(aligned_need)
                    <= max_bytes
                {
                    return Ok(Some(std::mem::take(chunk_victims)));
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
                if !*chunk_emptied {
                    let reclaimed =
                        arena.compute_reclaim_bytes_if_emptied(chunk_index, *chunk_freed);
                    if reclaimed > 0 {
                        *chunk_emptied = true;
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
    pub(super) fn evict_pinned_to_pageable(
        &mut self,
        victim_id: EntryId,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
        deferred_demotes: Option<&mut Vec<(EntryId, Vec<u8>)>>,
    ) -> Result<bool> {
        let Some((entry_span, entry_bytes, entry_is_state)) = self
            .cached
            .get(&victim_id)
            .filter(|entry| entry.tier == RamTier::Pinned)
            .map(|entry| (entry.span, entry.nbytes, entry.is_state))
        else {
            return Ok(true);
        };
        let is_live_state = entry_is_state && self.registry.contains_key(&victim_id);
        let victim_frequency = self.get_frequency(victim_id);
        let pageable_fits = self.pageable.arena.max_bytes() >= entry_span.allocated_bytes();

        if is_live_state {
            if !pageable_fits {
                return Ok(false);
            }
            // Non-discardable state ALWAYS stays intact in `pinned` unless a `pageable`
            // destination span is allocated first; discardable weights in `pageable` yield
            // space unconditionally so live state is never lost.
            let policy = EvictionPolicy {
                incoming_frequency: victim_frequency,
                allow_zero_tie: true,
                allow_new_chunk: true,
                gpu_api_allowed,
                ignore_frequency: true,
                discardable_only: true,
                exclude,
            };
            let pageable_span =
                match self.allocate_in_tier(RamTier::Pageable, entry_bytes, policy, None)? {
                    CacheStep::Done(Some(span)) => span,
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
            } else if let Some(span) = self.pageable.arena.try_allocate_pageable(entry_bytes)? {
                Some(span)
            } else {
                let mut staged = Vec::new();
                if staged.try_reserve_exact(entry_bytes).is_ok() {
                    let source_pointer = self.pinned.arena.get_pointer(entry_span);
                    // SAFETY: `entry_span` is live in `pinned` for `entry_bytes` bytes
                    // under exclusive `&mut self` lock.
                    let source_slice =
                        unsafe { std::slice::from_raw_parts(source_pointer, entry_bytes) };
                    staged.extend_from_slice(source_slice);
                    self.evict_cached(victim_id);
                    deferred.push((victim_id, staged));
                    return Ok(true);
                }
                None
            }
        } else if pageable_fits {
            // Allocate pageable destination BEFORE removing `victim_id` so an error
            // never leaks `entry_span` in pinned RAM (`victim_id` is pinned, so
            // pageable eviction cannot select it).
            let policy = EvictionPolicy {
                incoming_frequency: victim_frequency,
                allow_zero_tie: victim_frequency == 0,
                allow_new_chunk: true,
                gpu_api_allowed,
                ignore_frequency: false,
                discardable_only: true,
                exclude,
            };
            match self.allocate_in_tier(RamTier::Pageable, entry_bytes, policy, None)? {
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
    /// chunks only when growing a new chunk is permitted and needed).
    fn try_allocate_tier(
        &mut self,
        tier: RamTier,
        nbytes: usize,
        allow_new_chunk: bool,
        gpu_api_allowed: bool,
    ) -> Result<CacheStep<Option<ChunkSpan>>> {
        match tier {
            RamTier::Pageable => {
                if let Some(span) = self.pageable.arena.try_allocate_pageable(nbytes)? {
                    return Ok(CacheStep::Done(Some(span)));
                }
                self.pageable.trim_empty();
                Ok(CacheStep::Done(
                    self.pageable.arena.try_allocate_pageable(nbytes)?,
                ))
            }
            RamTier::Pinned => {
                if let Some(span) = self.pinned.arena.try_allocate_existing(nbytes) {
                    return Ok(CacheStep::Done(Some(span)));
                }
                if allow_new_chunk {
                    if let Some(capacity) = self.pinned.arena.plan_new_chunk_capacity(nbytes) {
                        return Ok(CacheStep::NeedPinnedChunk(capacity));
                    }
                    if gpu_api_allowed
                        && self.pinned.arena.can_grow_after_reclaim(
                            checked_align_span(nbytes).unwrap_or(usize::MAX),
                            self.pinned.arena.empty_chunks_bytes(),
                        )
                    {
                        self.pinned.trim_empty();
                        if let Some(capacity) = self.pinned.arena.plan_new_chunk_capacity(nbytes) {
                            return Ok(CacheStep::NeedPinnedChunk(capacity));
                        }
                    }
                }
                Ok(CacheStep::Done(None))
            }
        }
    }

    /// Allocate `nbytes` in `tier`, evicting frequency-qualified idle LRU victims proven to fit.
    pub(super) fn allocate_in_tier(
        &mut self,
        tier: RamTier,
        nbytes: usize,
        policy: EvictionPolicy<'_>,
        mut deferred_demotes: Option<&mut Vec<(EntryId, Vec<u8>)>>,
    ) -> Result<CacheStep<Option<ChunkSpan>>> {
        let Some(aligned) = checked_align_span(nbytes) else {
            return Ok(CacheStep::Done(None));
        };
        if aligned > self.get_tier(tier).arena.max_bytes() {
            return Ok(CacheStep::Done(None));
        }
        match self.try_allocate_tier(
            tier,
            nbytes,
            policy.allow_new_chunk,
            policy.gpu_api_allowed,
        )? {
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
                        self.evict_cached(victim);
                    }
                }
            }
        }
        self.compact_lru_if_needed(tier);
        self.try_allocate_tier(tier, nbytes, policy.allow_new_chunk, policy.gpu_api_allowed)
    }
}
