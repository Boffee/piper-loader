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
    pub(super) num_prefetch_groups: usize,
}

/// Exact integer midpoint predicate (`2 * seen * target > (2 * selected + weight) * total`)
/// operating on `SPAN_ALIGNMENT` (4 KiB) page counts so `seen * target` never overflows `u128`.
#[inline]
fn is_midpoint_selected(
    seen: u128,
    selected: u128,
    weight: u128,
    target: u128,
    total: u128,
) -> bool {
    target > 0
        && (seen * target)
            .checked_sub(selected * total)
            .is_some_and(|diff| diff * 2 > weight * total)
}

type ReclaimableChunkEntries = HashMap<usize, Vec<(EntryId, ChunkSpan, u64)>>;

struct TierReclaimPlan {
    oversubscribes_pinned: bool,
    oversubscribes_pageable: bool,
    claimed: HashSet<EntryId>,
}

struct WeightedTierGroup {
    ids: Vec<EntryId>,
    weight: u128,
    is_prefetch_group: bool,
}

struct WeightedTierGroups {
    groups: Vec<WeightedTierGroup>,
    claimed: HashSet<EntryId>,
    total_pages: u128,
    planned_prefetch_pages: u128,
}

impl RamCache {
    /// Build sorted descending `(aligned_size, num_entries)` pinned demand covering unique
    /// uncached `ids`, plus one rolling Disk-tier prefetch group when prefetch capacity is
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
        if effective_max == 0 || self.planned_prefetch_bytes == 0 {
            return None;
        }
        let mut best: Option<(usize, Vec<usize>)> = None;
        for plan in self.tier_groups.values() {
            if plan.num_prefetch_groups == 0 {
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

    fn collect_tier_group_weights(
        &self,
        max_tier_bytes: usize,
        total_ram_pages: u128,
    ) -> WeightedTierGroups {
        let mut claimed = HashSet::new();
        let mut groups = Vec::new();
        let mut total_pages = 0u128;
        let (mut max_fitting_prefetch, mut max_any_prefetch) = (0u128, 0u128);

        for plan in self.tier_groups.values() {
            for (group_index, group) in plan.groups.iter().enumerate() {
                let is_prefetch_group = group_index < plan.num_prefetch_groups;
                let mut weight = 0u128;
                let mut ids = Vec::with_capacity(group.len());
                let mut all_fit_ram = true;
                for &id in group {
                    let Some(registered) = self.registry.get(&id) else {
                        continue;
                    };
                    if !claimed.insert(id) {
                        continue;
                    }
                    ids.push(id);
                    let nbytes = registered.nbytes();
                    if nbytes == 0 {
                        continue;
                    }
                    if let Some(aligned) = checked_align_span(nbytes) {
                        weight += (aligned / SPAN_ALIGNMENT) as u128;
                        if ChunkArena::compute_min_chunk_bytes(aligned)
                            .is_none_or(|min_chunk| min_chunk > max_tier_bytes)
                        {
                            all_fit_ram = false;
                        }
                    } else {
                        all_fit_ram = false;
                    }
                }
                if weight > 0 {
                    total_pages += weight;
                    if is_prefetch_group {
                        max_any_prefetch = max_any_prefetch.max(weight);
                        if all_fit_ram && weight <= total_ram_pages {
                            max_fitting_prefetch = max_fitting_prefetch.max(weight);
                        }
                    }
                    groups.push(WeightedTierGroup {
                        ids,
                        weight,
                        is_prefetch_group,
                    });
                }
            }
        }
        let planned_prefetch_pages = if max_any_prefetch > 0 && total_pages > total_ram_pages {
            if max_fitting_prefetch > 0 {
                max_fitting_prefetch
            } else {
                max_any_prefetch.min(total_ram_pages)
            }
        } else {
            0
        };
        WeightedTierGroups {
            groups,
            claimed,
            total_pages,
            planned_prefetch_pages,
        }
    }

    fn recompute_initial_tiers_inner(
        &mut self,
        build_reclaim_plan: bool,
    ) -> Option<TierReclaimPlan> {
        self.planned_pinned_bytes = 0;
        self.planned_pageable_bytes = 0;
        self.planned_prefetch_bytes = 0;
        for registered in self.registry.values_mut() {
            registered.initial_tier = InitialTier::Pinned;
            registered.is_prefetch_disk = false;
        }
        if self.tier_groups.is_empty() {
            return None;
        }

        let pinned_effective_max = self.pinned.arena.effective_max_bytes();
        let pageable_max = self.pageable.arena.max_bytes();
        let pinned_pages = (pinned_effective_max / SPAN_ALIGNMENT) as u128;
        let pageable_pages = (pageable_max / SPAN_ALIGNMENT) as u128;
        let weighted = self.collect_tier_group_weights(
            pinned_effective_max.max(pageable_max),
            pinned_pages + pageable_pages,
        );
        let (total_pages, planned_prefetch_pages) =
            (weighted.total_pages, weighted.planned_prefetch_pages);
        if total_pages == 0 {
            return None;
        }

        // Carve rolling prefetch space from pinned RAM first so Disk-tier prefetches use async DMA.
        let pinned_prefetch_pages = planned_prefetch_pages.min(pinned_pages);
        let cached_pinned_pages = pinned_pages.saturating_sub(pinned_prefetch_pages);
        let cached_pageable_pages =
            pageable_pages.saturating_sub(planned_prefetch_pages - pinned_prefetch_pages);
        let spills_pinned = total_pages > cached_pinned_pages;
        let ram_target = total_pages.min(cached_pinned_pages + cached_pageable_pages);
        let spills_ram = ram_target < total_pages;

        let (mut planned_ram_pages, mut planned_pinned_pages) = if spills_pinned {
            (0u128, 0u128)
        } else {
            (total_pages, total_pages)
        };
        if spills_pinned {
            let (mut pinned_rem, mut pageable_rem) = (cached_pinned_pages, cached_pageable_pages);
            let (mut seen_pages, mut seen_ram_pages) = (0u128, 0u128);

            for WeightedTierGroup {
                ids,
                weight,
                is_prefetch_group,
            } in weighted.groups
            {
                seen_pages += weight;
                let (fits_pinned, fits_pageable) = (pinned_rem >= weight, pageable_rem >= weight);
                let tier = if (fits_pinned || fits_pageable)
                    && is_midpoint_selected(
                        seen_pages,
                        planned_ram_pages,
                        weight,
                        ram_target,
                        total_pages,
                    ) {
                    seen_ram_pages += weight;
                    planned_ram_pages += weight;
                    let prefer_pinned = is_midpoint_selected(
                        seen_ram_pages,
                        planned_pinned_pages,
                        weight,
                        cached_pinned_pages,
                        ram_target,
                    );
                    if (prefer_pinned && fits_pinned) || !fits_pageable {
                        pinned_rem -= weight;
                        planned_pinned_pages += weight;
                        InitialTier::Pinned
                    } else {
                        pageable_rem -= weight;
                        InitialTier::Pageable
                    }
                } else {
                    InitialTier::Disk
                };
                let is_prefetch_disk =
                    is_prefetch_group && planned_prefetch_pages > 0 && tier == InitialTier::Disk;
                for id in ids {
                    if let Some(registered) = self.registry.get_mut(&id) {
                        registered.initial_tier = tier;
                        registered.is_prefetch_disk = is_prefetch_disk;
                    }
                }
            }
        }
        self.planned_pinned_bytes = (planned_pinned_pages as usize).saturating_mul(SPAN_ALIGNMENT);
        self.planned_pageable_bytes =
            ((planned_ram_pages - planned_pinned_pages) as usize).saturating_mul(SPAN_ALIGNMENT);
        self.planned_prefetch_bytes =
            (planned_prefetch_pages as usize).saturating_mul(SPAN_ALIGNMENT);

        if !build_reclaim_plan {
            return None;
        }
        Some(self.build_tier_reclaim_plan(
            weighted.claimed,
            spills_pinned,
            spills_ram,
            pinned_effective_max,
            pageable_max,
        ))
    }

    fn build_tier_reclaim_plan(
        &self,
        claimed: HashSet<EntryId>,
        spills_pinned: bool,
        spills_ram: bool,
        pinned_effective_max: usize,
        pageable_max: usize,
    ) -> TierReclaimPlan {
        let (mut oversubscribes_pinned, mut oversubscribes_pageable) = (spills_pinned, spills_ram);
        if !oversubscribes_pinned || !oversubscribes_pageable {
            let (mut uncached_pinned_bytes, mut uncached_pageable_bytes) = (0usize, 0usize);
            for &id in &claimed {
                let Some(registered) = self.registry.get(&id) else {
                    continue;
                };
                let nbytes = registered.nbytes();
                if nbytes == 0 {
                    continue;
                }
                let aligned = checked_align_span(nbytes).unwrap_or(0);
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
        TierReclaimPlan {
            oversubscribes_pinned,
            oversubscribes_pageable,
            claimed,
        }
    }

    pub(super) fn prefetch_capacity_bytes(&self) -> usize {
        if self.planned_prefetch_bytes == 0 {
            return 0;
        }
        let pinned_available = self
            .pinned
            .arena
            .reserved_bytes()
            .saturating_sub(self.planned_pinned_bytes);
        let pageable_max = self.pageable.arena.max_bytes();
        let pageable_available = pageable_max.saturating_sub(self.planned_pageable_bytes);
        if self.pinned.arena.effective_max_bytes() >= self.planned_prefetch_bytes {
            if pinned_available > 0 || pageable_max == 0 {
                return pinned_available;
            }
            return self.planned_prefetch_bytes.min(pageable_available);
        }
        pinned_available.saturating_add(pageable_available)
    }

    /// Build the ordered background prefetch window from upcoming `entry_ids`:
    /// - Normal cached entries (`!is_prefetch_disk`) bypass the prefetch budget (skipping entries
    ///   already cached in their tier).
    /// - Disk-tier prefetch entries (`is_prefetch_disk`) pack tensor-by-tensor up to
    ///   `prefetch_capacity_bytes()` (retaining already-prefetched prefix entries in the window so
    ///   eviction exclusion protects them while filling remaining capacity with subsequent cold
    ///   entries).
    ///
    /// Returns `None` when every qualifying entry in the window is already in RAM; otherwise
    /// returns `(window_ids, consumed_prefetch_leases)` so the caller can synchronize consumed
    /// H2D leases outside `cache.lock()` before launching the GPU-API-free worker.
    pub(in crate::host_store) fn plan_prefetch_window(
        &mut self,
        entry_ids: &[EntryId],
        device_id: Option<i32>,
    ) -> Option<(Vec<EntryId>, Vec<super::super::transfer_guard::TicketLease>)> {
        let max_tier_bytes = self
            .pinned
            .arena
            .effective_max_bytes()
            .max(self.pageable.arena.max_bytes());
        if entry_ids.is_empty() || max_tier_bytes == 0 {
            return None;
        }
        let prefetch_capacity = self.prefetch_capacity_bytes();
        let mut window_ids = Vec::new();
        let mut seen = HashSet::with_capacity(entry_ids.len());
        let mut prefetch_bytes = 0usize;
        let mut has_missing = false;

        for &id in entry_ids {
            if !seen.insert(id) {
                continue;
            }
            let Some(registered) = self.registry.get(&id) else {
                continue;
            };
            let nbytes = registered.nbytes();
            if nbytes == 0 {
                continue;
            }
            let Some(aligned) = checked_align_span(nbytes) else {
                continue;
            };
            if ChunkArena::compute_min_chunk_bytes(aligned)
                .is_none_or(|min_chunk| min_chunk > max_tier_bytes)
            {
                continue;
            }
            let in_ram = self.cached.contains_key(&id);
            if !registered.is_prefetch_disk {
                if self.cached.get(&id).is_some_and(|entry| !entry.is_prefetch) {
                    continue;
                }
                has_missing |= !in_ram;
                window_ids.push(id);
                continue;
            }
            if aligned > prefetch_capacity {
                continue;
            }
            if prefetch_bytes.saturating_add(aligned) > prefetch_capacity {
                break;
            }
            prefetch_bytes = prefetch_bytes.saturating_add(aligned);
            has_missing |= !in_ram;
            window_ids.push(id);
            if prefetch_bytes >= prefetch_capacity {
                break;
            }
        }
        if !has_missing {
            return None;
        }
        let mut sorted_window = window_ids.clone();
        sorted_window.sort_unstable();
        let leases = self.collect_prefetch_leases_outside(&sorted_window, device_id);
        Some((window_ids, leases))
    }
}
