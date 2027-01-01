//! Frequency-gated eviction planning, tier demotion (`pinned -> pageable`),
//! and tier span allocation for [`RamCache`].

use std::collections::{BTreeMap, HashMap};

use super::chunk_arena::{ChunkArena, ChunkSpan};
use super::{CacheStep, RamCache, RamTier};
use crate::error::Result;
use crate::host_memory::checked_align_span;
use crate::host_store::EntryId;

/// Highest victim frequency (`0..=7`) that `incoming` can beat under frequency gating, or
/// `None` if `incoming` cannot evict any entry.
///
/// - Against cooled/unloaded entries (`victim == 0`): any active access (`incoming > 0`) wins
///   immediately; `allow_zero_tie` also permits `0` vs `0` on `pinned -> pageable` demotion
///   to preserve LRU order across unloaded models.
/// - Against active entries (`victim >= 1`): requires `incoming >= victim + 2` (margin of 1
///   absorbs mid-loop global halving phase offsets so cyclic dense loops never thrash).
#[inline]
const fn max_beatable_frequency(incoming: u8, allow_zero_tie: bool) -> Option<u8> {
    match incoming {
        0 if allow_zero_tie => Some(0),
        0 => None,
        1 | 2 => Some(0),
        freq => Some(freq - 2),
    }
}

/// Fast membership check against a sorted ascending `EntryId` slice (`O(log N)` for large batches,
/// linear scan for tiny slices, zero allocation). Callers must check `ids.is_sorted()` once before
/// looping rather than per lookup.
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
    pub(super) ephemeral_only: bool,
    pub(super) allow_new_chunk: bool,
    pub(super) gpu_api_allowed: bool,
    /// Sorted ascending batch-excluded `EntryId`s.
    pub(super) exclude: &'a [EntryId],
}

/// Incremental `O(log F)` per-chunk free-interval coalescer for [`RamCache::plan_evictions`].
///
/// Tracks only victim-touched disjoint merged runs (`start -> end`) in one `BTreeMap` and
/// queries existing `Chunk::free_list` holes on demand via binary search (zero copying or
/// re-sorting of `free_list`).
#[derive(Default)]
struct ChunkEvictionState {
    candidates: Vec<(ChunkSpan, EntryId)>,
    freed_bytes: usize,
    emptied: bool,
    runs: BTreeMap<usize, usize>,
}

impl ChunkEvictionState {
    /// Insert one disjoint victim `span` and return the maximal coalesced `[run_start, run_end)`
    /// free interval containing it.
    fn insert_coalesced_run(
        &mut self,
        arena: &ChunkArena,
        chunk_index: usize,
        span: ChunkSpan,
    ) -> (usize, usize) {
        let mut run_start = span.offset();
        let mut run_end = span.end();
        let (left_hole, right_hole) =
            arena.find_adjacent_free_holes(chunk_index, run_start, run_end);

        if let Some((&prev_start, &prev_end)) = self.runs.range(..=run_start).next_back()
            && prev_end == run_start
        {
            self.runs.remove(&prev_start);
            run_start = prev_start;
        } else if let Some(hole_start) = left_hole {
            run_start = hole_start;
            debug_assert!(
                !self
                    .runs
                    .range(..=run_start)
                    .next_back()
                    .is_some_and(|(_, &prev_end)| prev_end == run_start)
            );
        }

        if let Some(next_end) = self.runs.remove(&run_end) {
            run_end = next_end;
        } else if let Some(hole_end) = right_hole {
            run_end = hole_end;
            debug_assert!(!self.runs.contains_key(&run_end));
        }

        self.runs.insert(run_start, run_end);
        (run_start, run_end)
    }

    /// Select the minimal prefix of victim spans inside `[run_start, run_end)` that yields a
    /// contiguous free span `>= aligned_need` and frees at least `min_free_bytes`, or fall back
    /// to all candidates in this chunk if they satisfy `min_free_bytes`.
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

        let mut run_victims = Vec::with_capacity(run_candidates.len());
        let mut run_freed = 0usize;
        for (pos, &(span, victim_id)) in run_candidates.iter().enumerate() {
            run_victims.push(victim_id);
            run_freed = run_freed.saturating_add(span.allocated_bytes());
            let covered_end = run_candidates
                .get(pos + 1)
                .map_or(run_end, |&(next_span, _)| next_span.offset());
            if covered_end - run_start >= aligned_need && run_freed >= min_free_bytes {
                return Some(run_victims);
            }
        }
        (self.freed_bytes >= min_free_bytes)
            .then(|| self.candidates.iter().map(|&(_, id)| id).collect())
    }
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
            debug_assert_eq!(
                entry.cached_frequency,
                if entry.ephemeral {
                    0
                } else {
                    self.registry.get(&id).map_or(0, |r| r.frequency)
                }
            );
            candidates.push((entry.cached_frequency, entry.lru_generation, id));
        }
        candidates
            .sort_unstable_by_key(|&(frequency, lru_generation, _)| (frequency, lru_generation));
        Ok(candidates.into_iter().map(|(_, _, id)| id).collect())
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
        debug_assert!(
            policy.exclude.is_sorted(),
            "EvictionPolicy::exclude must be sorted ascending"
        );
        let Some(max_freq) =
            max_beatable_frequency(policy.incoming_frequency, policy.allow_zero_tie)
        else {
            return Ok(None);
        };
        let tier_cache = self.get_tier(tier);
        let max_bytes = tier_cache.arena.max_bytes();
        if aligned_need > max_bytes {
            return Ok(None);
        }
        let min_free_bytes = tier_cache
            .arena
            .used_bytes()
            .saturating_add(aligned_need)
            .saturating_sub(max_bytes);
        let eligible_bytes = tier_cache.sum_frequency_bytes_up_to(max_freq as usize);
        if eligible_bytes == 0 || eligible_bytes < min_free_bytes {
            return Ok(None);
        }

        let can_grow = policy.allow_new_chunk;
        let lru_length = tier_cache.lru.len();
        let mut remaining_eligible = eligible_bytes;
        let mut victims = Vec::new();
        let mut freed_total = 0usize;
        let mut contiguous_ready = tier_cache.arena.has_free_run(aligned_need);
        let mut reclaimed_reserved = if can_grow {
            tier_cache.arena.empty_chunks_bytes()
        } else {
            0
        };
        let mut per_chunk: HashMap<usize, ChunkEvictionState> = HashMap::new();

        for index in 0..lru_length {
            let (id, lru_generation) = self.get_tier(tier).lru[index];
            let Some((span, cached_freq, is_ephemeral)) = self
                .cached
                .get(&id)
                .filter(|entry| entry.tier == tier && entry.lru_generation == lru_generation)
                .map(|entry| (entry.span, entry.cached_frequency, entry.ephemeral))
            else {
                continue;
            };
            debug_assert_eq!(
                cached_freq,
                if is_ephemeral {
                    0
                } else {
                    self.get_frequency(id)
                }
            );
            if cached_freq > max_freq {
                continue;
            }
            remaining_eligible = remaining_eligible.saturating_sub(span.allocated_bytes());

            let eligible_skip = (policy.ephemeral_only && !is_ephemeral)
                || contains_sorted(policy.exclude, id)
                || !self
                    .cached
                    .get_mut(&id)
                    .expect("checked cached")
                    .is_idle_mode(policy.gpu_api_allowed)?;
            if eligible_skip {
                if remaining_eligible == 0
                    || freed_total.saturating_add(remaining_eligible) < min_free_bytes
                {
                    break;
                }
                continue;
            }

            freed_total = freed_total.saturating_add(span.allocated_bytes());
            victims.push(id);

            let arena = &self.get_tier(tier).arena;
            let chunk_index = span.chunk_index();
            if !contiguous_ready || can_grow {
                let state = per_chunk.entry(chunk_index).or_default();
                state.freed_bytes = state.freed_bytes.saturating_add(span.allocated_bytes());

                if !contiguous_ready && arena.get_chunk_capacity(chunk_index) >= aligned_need {
                    state.candidates.push((span, id));
                    let (run_start, run_end) = state.insert_coalesced_run(arena, chunk_index, span);
                    if run_end - run_start >= aligned_need {
                        if let Some(winning) = state.select_winning_victims(
                            run_start,
                            run_end,
                            aligned_need,
                            min_free_bytes,
                        ) {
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

            let budget_fits = freed_total >= min_free_bytes;
            if contiguous_ready && budget_fits {
                return Ok(Some(victims));
            }
            if can_grow
                && budget_fits
                && arena.can_grow_after_reclaim(aligned_need, reclaimed_reserved)
            {
                return Ok(Some(victims));
            }
            if remaining_eligible == 0 {
                break;
            }
        }
        Ok(None)
    }

    /// Evict `victim_id` from `pinned` into `pageable` (or drop to disk if `pageable` rejects it).
    pub(super) fn evict_pinned_to_pageable(
        &mut self,
        victim_id: EntryId,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
        deferred_demotes: Option<&mut Vec<(EntryId, Vec<u8>)>>,
    ) -> Result<()> {
        let Some((entry_span, entry_bytes, victim_frequency, is_ephemeral)) = self
            .cached
            .get(&victim_id)
            .filter(|entry| entry.tier == RamTier::Pinned)
            .map(|entry| {
                (
                    entry.span,
                    entry.nbytes,
                    entry.cached_frequency,
                    entry.ephemeral,
                )
            })
        else {
            return Ok(());
        };
        if is_ephemeral {
            self.evict_cached(victim_id);
            return Ok(());
        }
        let pageable_fits = self.pageable.arena.max_bytes() >= entry_span.allocated_bytes();

        // When promoting a `pageable` entry into `pinned`, try free `pageable` space first
        // (zero extra copy); if `pageable` is full, stash the victim in `deferred_demotes` so
        // it lands in the promoted entry's vacated `pageable` slot instead of evicting innocent
        // siblings or dropping to disk.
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
                    return Ok(());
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
                ephemeral_only: false,
                allow_new_chunk: true,
                gpu_api_allowed,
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
            return Ok(());
        };
        if let Some(pageable_span) = demote_span {
            self.copy_cached_between_tiers(
                victim_id,
                RamTier::Pinned,
                entry.span,
                RamTier::Pageable,
                pageable_span,
                entry.nbytes,
            );
            self.demotions += 1;
        }
        self.pinned.arena.free(entry.span);
        Ok(())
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
                    self.evict_pinned_to_pageable(
                        victim,
                        policy.gpu_api_allowed,
                        policy.exclude,
                        deferred_demotes.as_deref_mut(),
                    )?;
                }
                RamTier::Pageable => {
                    self.evict_cached(victim);
                }
            }
        }
        self.compact_lru_if_needed(tier);
        self.try_allocate_tier(tier, nbytes, policy.allow_new_chunk, policy.gpu_api_allowed)
    }
}
