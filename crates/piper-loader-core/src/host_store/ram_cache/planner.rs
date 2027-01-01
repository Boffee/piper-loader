//! Single-pass pinned chunk pre-reservation and undersized chunk reclamation
//! planner for [`RamCache`].

use std::collections::{HashMap, HashSet};

use super::chunk_arena::{ChunkArena, ChunkSpan};
use super::eviction::contains_sorted;
use super::{RamCache, RamTier};
use crate::host_memory::{SPAN_ALIGNMENT, checked_align_span};
use crate::host_store::EntryId;
use crate::host_store::entry::InitialTier;

pub(super) struct TierGroupPlan {
    pub(super) groups: Vec<Vec<EntryId>>,
    pub(super) prefetch_bytes: usize,
    pub(super) num_prefetch_groups: usize,
}

/// Exact integer midpoint predicate (`2 * seen * target > (2 * assigned + weight) * total`)
/// operating on `SPAN_ALIGNMENT` (4 KiB) page counts so `seen * target` never overflows `u128`.
#[inline]
fn is_midpoint_selected(
    seen: u128,
    assigned: u128,
    weight: u128,
    target: u128,
    total: u128,
) -> bool {
    target > 0
        && (seen * target)
            .checked_sub(assigned * total)
            .is_some_and(|diff| diff * 2 > weight * total)
}

type ReclaimableChunkEntries = HashMap<usize, Vec<(EntryId, ChunkSpan, u64)>>;

struct TierReclaimPlan {
    oversubscribes_pinned: bool,
    oversubscribes_pageable: bool,
    claimed: HashSet<EntryId>,
}

impl RamCache {
    /// Build sorted descending `(aligned_size, num_entries)` pinned demand covering unique
    /// uncached `ids`, plus one rolling Disk-tier prefetch group when prefetch headroom is
    /// configured, along with sorted deduplicated `ids` for eviction exclusion.
    fn collect_pinned_demand(&self, ids: &[EntryId]) -> (Vec<(usize, usize)>, Vec<EntryId>) {
        let mut unique_ids: Vec<EntryId> = ids.to_vec();
        unique_ids.sort_unstable();
        unique_ids.dedup();
        let mut demand_map: HashMap<usize, usize> = HashMap::new();
        for &id in &unique_ids {
            let Some(registered) = self.registry.get(&id) else {
                continue;
            };
            if registered.initial_tier != InitialTier::Pinned {
                continue;
            }
            let nbytes = registered.nbytes();
            if nbytes == 0 {
                continue;
            }
            let Some(aligned) = checked_align_span(nbytes) else {
                continue;
            };
            if self
                .cached
                .get(&id)
                .is_some_and(|entry| entry.tier == RamTier::Pinned)
            {
                continue;
            }
            *demand_map.entry(aligned).or_default() += 1;
        }
        // Pre-allocate pinned chunk capacity for the single largest Disk-tier prefetch group
        // on the main thread during `load()` so background prefetch writes zero GPU APIs.
        if let Some(best_disk_sizes) = self.collect_largest_disk_prefetch_group(&unique_ids) {
            for aligned in best_disk_sizes {
                *demand_map.entry(aligned).or_default() += 1;
            }
        }
        let mut demand: Vec<(usize, usize)> = demand_map.into_iter().collect();
        demand.sort_unstable_by_key(|pair| std::cmp::Reverse(pair.0));
        (demand, unique_ids)
    }

    fn collect_largest_disk_prefetch_group(&self, target_ids: &[EntryId]) -> Option<Vec<usize>> {
        let effective_max = self.pinned.arena.effective_max_bytes();
        if effective_max == 0 {
            return None;
        }
        let mut best: Option<(usize, Vec<usize>)> = None;
        for plan in self.tier_groups.values() {
            if plan.prefetch_bytes == 0 || plan.num_prefetch_groups == 0 {
                continue;
            }
            for group in plan.groups.iter().take(plan.num_prefetch_groups) {
                let mut total = 0usize;
                let mut sizes = Vec::new();
                let mut seen = HashSet::with_capacity(group.len());
                for &id in group {
                    if !seen.insert(id) || !contains_sorted(target_ids, id) {
                        continue;
                    }
                    let Some(registered) = self.registry.get(&id) else {
                        continue;
                    };
                    if registered.initial_tier != InitialTier::Disk || registered.nbytes() == 0 {
                        continue;
                    }
                    if self
                        .cached
                        .get(&id)
                        .is_some_and(|entry| entry.tier == RamTier::Pinned)
                    {
                        continue;
                    }
                    let Some(aligned) = checked_align_span(registered.nbytes()) else {
                        continue;
                    };
                    if ChunkArena::compute_min_chunk_bytes(aligned)
                        .is_none_or(|min_chunk| min_chunk > effective_max)
                    {
                        continue;
                    }
                    total = total.saturating_add(aligned);
                    sizes.push(aligned);
                }
                if total > 0
                    && best
                        .as_ref()
                        .is_none_or(|(best_total, _)| total > *best_total)
                {
                    best = Some((total, sizes));
                }
            }
        }
        best.map(|(_, sizes)| sizes)
    }

    fn collect_reclaimable_pinned(&mut self, exclude_ids: &[EntryId]) -> ReclaimableChunkEntries {
        debug_assert!(
            exclude_ids.is_sorted(),
            "collect_reclaimable_pinned requires sorted exclude_ids"
        );
        let mut entries: ReclaimableChunkEntries = HashMap::new();
        for (&id, entry) in &mut self.cached {
            if entry.tier != RamTier::Pinned || contains_sorted(exclude_ids, id) {
                continue;
            }
            if entry.cached_frequency != 0
                || entry.active_readers != 0
                || !entry.is_idle().unwrap_or(false)
            {
                continue;
            }
            entries.entry(entry.span.chunk_index()).or_default().push((
                id,
                entry.span,
                entry.lru_generation,
            ));
        }
        entries
    }

    fn collect_cooled_reclaimable_chunks(
        &self,
        reclaimable_entries: &HashMap<usize, Vec<(EntryId, ChunkSpan, u64)>>,
    ) -> Vec<(u64, usize, usize)> {
        let mut cooled_chunks: Vec<(u64, usize, usize)> = reclaimable_entries
            .iter()
            .filter_map(|(&chunk_index, entries)| {
                let mut freed = 0usize;
                let mut min_generation = u64::MAX;
                for &(_, span, generation) in entries {
                    freed = freed.saturating_add(span.allocated_bytes());
                    min_generation = min_generation.min(generation);
                }
                let reclaimed = self
                    .pinned
                    .arena
                    .compute_reclaim_bytes_if_emptied(chunk_index, freed);
                (reclaimed > 0).then_some((min_generation, chunk_index, reclaimed))
            })
            .collect();
        cooled_chunks.sort_unstable_by_key(|&(min_generation, chunk_index, _)| {
            (min_generation, chunk_index)
        });
        cooled_chunks
    }

    /// Single-pass pinned chunk planner for `ids`.
    ///
    /// Reclaims cooled idle undersized chunks at most once and trims undersized empty chunks
    /// only when doing so strictly increases how much of `overflow` can be packed, returning a
    /// finite list of chunk capacities to allocate outside `cache.lock()`.
    pub(in crate::host_store) fn plan_reserve_pinned_capacities(
        &mut self,
        ids: &[EntryId],
    ) -> Vec<usize> {
        let (demand, exclude_ids) = self.collect_pinned_demand(ids);
        if demand.is_empty() {
            return Vec::new();
        }
        let mut reclaimable_entries = self.collect_reclaimable_pinned(&exclude_ids);
        let plan_overflow = |arena: &ChunkArena, entries: &ReclaimableChunkEntries| {
            arena.plan_reserve_overflow(&demand, |chunk_index, runs| {
                if let Some(chunk_entries) = entries.get(&chunk_index) {
                    runs.extend(
                        chunk_entries
                            .iter()
                            .map(|&(_, span, _)| (span.offset(), span.allocated_bytes())),
                    );
                }
            })
        };

        let mut overflow = plan_overflow(&self.pinned.arena, &reclaimable_entries);
        if overflow.is_empty() {
            return Vec::new();
        }

        let current_headroom = self.pinned.arena.current_headroom();
        let (current_capacities, remaining_overflow) = self
            .pinned
            .arena
            .pack_chunk_capacities_into_budget(&overflow, current_headroom);
        if remaining_overflow.is_empty() {
            return current_capacities;
        }
        let current_packed_bytes: usize = current_capacities.iter().sum();
        let effective_max = self.pinned.arena.effective_max_bytes();
        let desired_headroom: usize = self
            .pinned
            .arena
            .pack_chunk_capacities_into_budget(&overflow, effective_max)
            .0
            .iter()
            .sum();

        // Current headroom cannot cover all overflowing demand; check once whether reclaiming
        // undersized empty chunks and oldest fully-cooled idle chunks strictly increases how
        // much of `overflow` we can pack.
        let cooled_chunks = self.collect_cooled_reclaimable_chunks(&reclaimable_entries);

        let compute_useful_headroom = |arena: &ChunkArena,
                                       overflow: &[(usize, usize)],
                                       size: usize,
                                       remaining_entries: usize,
                                       budget: usize|
         -> Option<usize> {
            let (capacities, next_remaining) =
                arena.pack_chunk_capacities_into_budget(overflow, budget);
            let next_entries = next_remaining
                .iter()
                .find(|&&(candidate_size, _)| candidate_size == size)
                .map_or(0, |&(_, count)| count);
            let packed: usize = capacities.iter().sum();
            (next_entries < remaining_entries && packed > current_packed_bytes).then_some(packed)
        };

        let chosen_plan = remaining_overflow
            .iter()
            .find_map(|&(size, remaining_entries)| {
                let min_chunk = ChunkArena::compute_min_chunk_bytes(size)?;
                let mut total_below = self
                    .pinned
                    .arena
                    .compute_empty_chunks_bytes_below(min_chunk);
                let mut chosen: Vec<(usize, usize)> = Vec::new();
                if current_headroom.saturating_add(total_below) < desired_headroom {
                    for &(_, chunk_index, reclaimed) in &cooled_chunks {
                        if reclaimed >= min_chunk {
                            continue;
                        }
                        total_below = total_below.saturating_add(reclaimed);
                        chosen.push((chunk_index, reclaimed));
                        if current_headroom.saturating_add(total_below) >= desired_headroom {
                            break;
                        }
                    }
                }
                if total_below == 0 {
                    return None;
                }
                let achievable_headroom = current_headroom
                    .saturating_add(total_below)
                    .min(effective_max);
                let useful_headroom = compute_useful_headroom(
                    &self.pinned.arena,
                    &overflow,
                    size,
                    remaining_entries,
                    achievable_headroom,
                )?;
                // Drop any trailing cooled chunks not needed to reach `useful_headroom`.
                while let Some(&(_, reclaimed)) = chosen.last() {
                    if current_headroom.saturating_add(total_below - reclaimed) >= useful_headroom {
                        total_below -= reclaimed;
                        chosen.pop();
                    } else {
                        break;
                    }
                }
                Some((
                    min_chunk,
                    useful_headroom,
                    chosen
                        .into_iter()
                        .map(|(index, _)| index)
                        .collect::<Vec<_>>(),
                ))
            });

        if let Some((min_chunk, useful_headroom, chosen_chunks)) = chosen_plan {
            for chunk_index in chosen_chunks {
                if let Some(entries) = reclaimable_entries.remove(&chunk_index) {
                    for (victim_id, _, _) in entries {
                        if self
                            .evict_pinned_to_pageable(victim_id, true, &exclude_ids, None)
                            .is_err()
                        {
                            self.evict_cached(victim_id);
                        }
                    }
                }
            }
            self.compact_lru_if_needed(RamTier::Pinned);
            self.pinned.arena.trim_empty_chunks_below_to_headroom(
                min_chunk,
                useful_headroom,
                &mut self.pinned.retired,
            );
            overflow = plan_overflow(&self.pinned.arena, &reclaimable_entries);
        }

        self.pinned
            .arena
            .pack_chunk_capacities_into_budget(&overflow, self.pinned.arena.current_headroom())
            .0
    }

    pub(in crate::host_store) fn allocate_tier_group_id(&mut self) -> u64 {
        let id = self.next_tier_group_id;
        self.next_tier_group_id += 1;
        id
    }

    pub(in crate::host_store) fn set_tier_groups(
        &mut self,
        owner_id: u64,
        groups: Vec<Vec<EntryId>>,
        prefetch_bytes: usize,
        num_prefetch_groups: usize,
    ) {
        if groups.is_empty() {
            self.clear_tier_groups(owner_id);
            return;
        }
        let num_prefetch_groups = num_prefetch_groups.min(groups.len());
        self.tier_groups.insert(
            owner_id,
            TierGroupPlan {
                groups,
                prefetch_bytes,
                num_prefetch_groups,
            },
        );
        let Some(plan) = self.recompute_initial_tiers_inner(!self.cached.is_empty()) else {
            return;
        };
        if !plan.oversubscribes_pinned && !plan.oversubscribes_pageable {
            return;
        }
        // Reclaim idle cooled (`frequency == 0`) entries outside the active tier targets from
        // oversubscribed tier(s) so cooled VRAM-resident weights loaded during `ModelLoader.load()`
        // never crowd out or fragment chunks or trigger Step-1 `Pinned -> Pageable` demotions,
        // while preserving any cooled offloaded entries already cached in their assigned tier.
        let cooled_idle: Vec<EntryId> = self
            .cached
            .iter_mut()
            .filter_map(|(&id, entry)| {
                if entry.cached_frequency != 0 {
                    return None;
                }
                let target_tier = plan
                    .claimed
                    .contains(&id)
                    .then(|| self.registry.get(&id).map(|r| r.initial_tier))
                    .flatten();
                let reclaim_tier = match entry.tier {
                    RamTier::Pinned => {
                        plan.oversubscribes_pinned && target_tier != Some(InitialTier::Pinned)
                    }
                    RamTier::Pageable => {
                        plan.oversubscribes_pageable && target_tier != Some(InitialTier::Pageable)
                    }
                };
                (reclaim_tier && entry.is_idle().unwrap_or(false)).then_some(id)
            })
            .collect();
        for id in cooled_idle {
            self.evict_cached(id);
        }
        if plan.oversubscribes_pageable {
            self.pageable.trim_empty();
            self.compact_lru_if_needed(RamTier::Pageable);
        }
        if plan.oversubscribes_pinned {
            self.compact_lru_if_needed(RamTier::Pinned);
        }
    }

    pub(in crate::host_store) fn clear_tier_groups(&mut self, owner_id: u64) {
        if self.tier_groups.remove(&owner_id).is_some() {
            self.recompute_initial_tiers();
        }
    }

    /// Recompute Step-1 (`frequency <= 1`) strided `Pinned / Pageable / Disk` placement across
    /// all active offload group plans.
    pub(in crate::host_store) fn recompute_initial_tiers(&mut self) {
        let _ = self.recompute_initial_tiers_inner(false);
    }

    fn recompute_initial_tiers_inner(
        &mut self,
        build_reclaim_plan: bool,
    ) -> Option<TierReclaimPlan> {
        for registered in self.registry.values_mut() {
            registered.initial_tier = InitialTier::Pinned;
            registered.ephemeral_disk = false;
        }
        if self.tier_groups.is_empty() {
            return None;
        }

        let pinned_effective_max = self.pinned.arena.effective_max_bytes();
        let pageable_max = self.pageable.arena.max_bytes();
        let pinned_pages = (pinned_effective_max / SPAN_ALIGNMENT) as u128;
        let pageable_pages = (pageable_max / SPAN_ALIGNMENT) as u128;

        let mut claimed: HashSet<EntryId> = HashSet::new();
        let mut weighted_groups: Vec<(Vec<EntryId>, u128, bool)> = Vec::new();
        let mut total_pages: u128 = 0;
        let mut max_prefetch_bytes: usize = 0;
        for plan in self.tier_groups.values() {
            max_prefetch_bytes = max_prefetch_bytes.max(plan.prefetch_bytes);
            for (group_index, group) in plan.groups.iter().enumerate() {
                let is_prefetch_group =
                    plan.prefetch_bytes > 0 && group_index < plan.num_prefetch_groups;
                let mut weight = 0u128;
                let mut live_ids = Vec::with_capacity(group.len());
                for &id in group {
                    let Some(registered) = self.registry.get(&id) else {
                        continue;
                    };
                    if !claimed.insert(id) {
                        continue;
                    }
                    live_ids.push(id);
                    if let Some(aligned) = checked_align_span(registered.nbytes()) {
                        weight += (aligned / SPAN_ALIGNMENT) as u128;
                    }
                }
                if weight > 0 {
                    total_pages += weight;
                    weighted_groups.push((live_ids, weight, is_prefetch_group));
                }
            }
        }
        if total_pages == 0 {
            return None;
        }

        // When offloaded weights exceed total RAM and a loader requests rolling prefetch
        // headroom, carve up to `max_prefetch_bytes` from persistent seats (pinned first so
        // Disk-tier prefetches still transfer via async pinned DMA).
        let total_ram_pages = pinned_pages + pageable_pages;
        let headroom_pages = if max_prefetch_bytes > 0 && total_pages > total_ram_pages {
            checked_align_span(max_prefetch_bytes)
                .map_or(0, |aligned| (aligned / SPAN_ALIGNMENT) as u128)
                .min(total_ram_pages)
        } else {
            0
        };
        let pinned_headroom_pages = headroom_pages.min(pinned_pages);
        let pageable_headroom_pages = headroom_pages.saturating_sub(pinned_headroom_pages);
        let persistent_pinned_pages = pinned_pages.saturating_sub(pinned_headroom_pages);
        let persistent_pageable_pages = pageable_pages.saturating_sub(pageable_headroom_pages);

        let spills_pinned = total_pages > persistent_pinned_pages;
        let ram_target = total_pages.min(persistent_pinned_pages + persistent_pageable_pages);
        let spills_ram = ram_target < total_pages;

        if spills_pinned {
            let (mut pinned_rem, mut pageable_rem) =
                (persistent_pinned_pages, persistent_pageable_pages);
            let (mut seen_pages, mut assigned_ram_pages) = (0u128, 0u128);
            let (mut seen_ram_pages, mut assigned_pinned_pages) = (0u128, 0u128);

            for (ids, weight, has_prefetch_headroom) in weighted_groups {
                seen_pages += weight;
                let (fits_pinned, fits_pageable) = (pinned_rem >= weight, pageable_rem >= weight);
                let assigned = if (fits_pinned || fits_pageable)
                    && is_midpoint_selected(
                        seen_pages,
                        assigned_ram_pages,
                        weight,
                        ram_target,
                        total_pages,
                    ) {
                    seen_ram_pages += weight;
                    assigned_ram_pages += weight;
                    let prefer_pinned = is_midpoint_selected(
                        seen_ram_pages,
                        assigned_pinned_pages,
                        weight,
                        persistent_pinned_pages,
                        ram_target,
                    );
                    if (prefer_pinned && fits_pinned) || !fits_pageable {
                        pinned_rem -= weight;
                        assigned_pinned_pages += weight;
                        InitialTier::Pinned
                    } else {
                        pageable_rem -= weight;
                        InitialTier::Pageable
                    }
                } else {
                    InitialTier::Disk
                };
                let mark_ephemeral_disk =
                    has_prefetch_headroom && headroom_pages > 0 && assigned == InitialTier::Disk;
                for id in ids {
                    if let Some(registered) = self.registry.get_mut(&id) {
                        registered.initial_tier = assigned;
                        registered.ephemeral_disk = mark_ephemeral_disk;
                    }
                }
            }
        }

        if !build_reclaim_plan {
            return None;
        }
        let (mut oversubscribes_pinned, mut oversubscribes_pageable) = (spills_pinned, spills_ram);
        if !oversubscribes_pinned || !oversubscribes_pageable {
            let (mut uncached_pinned_bytes, mut uncached_pageable_bytes) = (0usize, 0usize);
            for &id in &claimed {
                let Some(registered) = self.registry.get(&id) else {
                    continue;
                };
                let aligned = checked_align_span(registered.nbytes()).unwrap_or(0);
                let cached_tier = self.cached.get(&id).map(|entry| entry.tier);
                match registered.initial_tier {
                    InitialTier::Pinned if cached_tier != Some(RamTier::Pinned) => {
                        uncached_pinned_bytes = uncached_pinned_bytes.saturating_add(aligned);
                    }
                    InitialTier::Pageable if cached_tier != Some(RamTier::Pageable) => {
                        uncached_pageable_bytes = uncached_pageable_bytes.saturating_add(aligned);
                    }
                    _ => {}
                }
            }
            oversubscribes_pinned |= uncached_pinned_bytes > 0
                && self
                    .pinned
                    .arena
                    .used_bytes()
                    .saturating_add(uncached_pinned_bytes)
                    > pinned_effective_max;
            oversubscribes_pageable |= uncached_pageable_bytes > 0
                && self
                    .pageable
                    .arena
                    .used_bytes()
                    .saturating_add(uncached_pageable_bytes)
                    > pageable_max;
        }
        Some(TierReclaimPlan {
            oversubscribes_pinned,
            oversubscribes_pageable,
            claimed,
        })
    }
}
