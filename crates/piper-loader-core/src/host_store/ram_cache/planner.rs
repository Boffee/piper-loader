//! Single-pass pinned chunk pre-reservation and undersized chunk reclamation
//! planner for [`RamCache`].

use std::collections::{HashMap, HashSet};

use super::chunk_arena::{ChunkArena, ChunkSpan};
use super::{RamCache, RamTier, StateReservation};
use crate::host_memory::{SPAN_ALIGNMENT, align_down, checked_align_span, get_os_page_bytes};
use crate::host_store::EntryId;
use crate::host_store::entry::InitialTier;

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

struct ReclaimablePinned {
    entries: HashMap<usize, Vec<(EntryId, ChunkSpan, u64, bool)>>,
    spans: HashMap<usize, Vec<ChunkSpan>>,
}

impl RamCache {
    /// Build sorted descending `(aligned_size, num_entries)` pinned demand covering unique
    /// uncached `ids` plus all active unpopulated `HostStateMap` reservations.
    fn collect_pinned_demand(&self, ids: &[EntryId]) -> (Vec<(usize, usize)>, HashSet<EntryId>) {
        let mut seen = HashSet::with_capacity(ids.len());
        let mut demand_map: HashMap<usize, usize> = HashMap::new();
        for &id in ids {
            if !seen.insert(id) {
                continue;
            }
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
        if !self.state_reservations.is_empty() {
            let mut live_bytes_by_owner: HashMap<u64, usize> = HashMap::new();
            for (&id, entry) in &self.cached {
                if entry.tier == RamTier::Pinned
                    && entry.is_state
                    && let Some(registered) = self.registry.get(&id)
                    && registered.state_owner != 0
                {
                    let used = live_bytes_by_owner
                        .entry(registered.state_owner)
                        .or_default();
                    *used = used.saturating_add(entry.span.allocated_bytes());
                }
            }
            let page = get_os_page_bytes().max(SPAN_ALIGNMENT);
            let max_unit = align_down(self.pinned.arena.effective_max_bytes(), page);
            for (&reservation_id, &reservation) in &self.state_reservations {
                if max_unit < reservation.min_unit_bytes {
                    continue;
                }
                let unit_bytes = reservation
                    .unit_bytes
                    .min(max_unit)
                    .max(reservation.min_unit_bytes);
                let live = live_bytes_by_owner
                    .get(&reservation_id)
                    .copied()
                    .unwrap_or(0);
                let remaining = reservation.total_bytes.saturating_sub(live);
                if remaining == 0 {
                    continue;
                }
                let full_units = remaining / unit_bytes;
                if full_units > 0 {
                    let entry = demand_map.entry(unit_bytes).or_default();
                    *entry = entry.saturating_add(full_units);
                }
                let tail = remaining % unit_bytes;
                if tail > 0
                    && let Some(aligned_tail) = checked_align_span(tail)
                {
                    let entry = demand_map.entry(aligned_tail).or_default();
                    *entry = entry.saturating_add(1);
                }
            }
        }
        let mut demand: Vec<(usize, usize)> = demand_map.into_iter().collect();
        demand.sort_unstable_by_key(|pair| std::cmp::Reverse(pair.0));
        (demand, seen)
    }

    pub(in crate::host_store) fn has_state_reservations(&self) -> bool {
        !self.state_reservations.is_empty()
    }

    pub(super) fn trim_excess_empty_pinned(&mut self) {
        if self.state_reservations.is_empty() {
            self.pinned.trim_empty();
            return;
        }
        let (demand, _) = self.collect_pinned_demand(&[]);
        self.pinned
            .arena
            .trim_excess_empty_chunks(&demand, &mut self.pinned.retired);
    }

    fn collect_reclaimable_pinned(
        &mut self,
        exclude_set: &HashSet<EntryId>,
        pageable_state_capacity: usize,
    ) -> ReclaimablePinned {
        let mut entries: HashMap<usize, Vec<(EntryId, ChunkSpan, u64, bool)>> = HashMap::new();
        let mut cooled_state_candidates: Vec<(u64, usize, ChunkSpan)> = Vec::new();
        let mut spans: HashMap<usize, Vec<ChunkSpan>> = HashMap::new();
        for (&id, entry) in &mut self.cached {
            if entry.tier != RamTier::Pinned || exclude_set.contains(&id) {
                continue;
            }
            let registered = self.registry.get(&id);
            // Active `HostStateMap` reservations already count their own pinned entries
            // as live in `collect_pinned_demand`; never treat them as reclaimable or
            // demotable here (unloaded `preserve=True` state has no active reservation).
            if entry.is_state
                && registered.is_some_and(|item| {
                    item.state_owner != 0 && self.state_reservations.contains_key(&item.state_owner)
                })
            {
                continue;
            }
            if registered.map_or(0, |item| item.frequency) != 0
                || entry.active_readers != 0
                || !entry.is_idle().unwrap_or(false)
            {
                continue;
            }
            let is_live_state = entry.is_state && registered.is_some();
            let chunk_index = entry.span.chunk_index();
            entries.entry(chunk_index).or_default().push((
                id,
                entry.span,
                entry.lru_generation,
                is_live_state,
            ));
            if is_live_state {
                cooled_state_candidates.push((entry.lru_generation, chunk_index, entry.span));
            } else {
                spans.entry(chunk_index).or_default().push(entry.span);
            }
        }
        // Only count as many oldest cooled state spans as `pageable` can actually absorb.
        cooled_state_candidates.sort_unstable_by_key(|&(lru_generation, chunk_index, _)| {
            (lru_generation, chunk_index)
        });
        let mut state_capacity_remaining = pageable_state_capacity;
        for (_, chunk_index, span) in cooled_state_candidates {
            if span.allocated_bytes() <= state_capacity_remaining {
                state_capacity_remaining -= span.allocated_bytes();
                spans.entry(chunk_index).or_default().push(span);
            }
        }
        ReclaimablePinned { entries, spans }
    }

    fn collect_cooled_reclaimable_chunks(
        &self,
        reclaimable_entries: &HashMap<usize, Vec<(EntryId, ChunkSpan, u64, bool)>>,
        pageable_state_capacity: usize,
    ) -> Vec<(u64, usize, usize, usize)> {
        let mut cooled_chunks: Vec<(u64, usize, usize, usize)> = reclaimable_entries
            .iter()
            .filter_map(|(&chunk_index, entries)| {
                let mut freed = 0usize;
                let mut state_bytes = 0usize;
                let mut min_generation = u64::MAX;
                for &(_, span, generation, is_state) in entries {
                    freed = freed.saturating_add(span.allocated_bytes());
                    if is_state {
                        state_bytes = state_bytes.saturating_add(span.allocated_bytes());
                    }
                    min_generation = min_generation.min(generation);
                }
                if state_bytes > pageable_state_capacity {
                    return None;
                }
                let reclaimed = self
                    .pinned
                    .arena
                    .compute_reclaim_bytes_if_emptied(chunk_index, freed);
                (reclaimed > 0).then_some((min_generation, chunk_index, reclaimed, state_bytes))
            })
            .collect();
        cooled_chunks.sort_unstable_by_key(|&(min_generation, chunk_index, _, _)| {
            (min_generation, chunk_index)
        });
        cooled_chunks
    }

    /// Single-pass pinned chunk planner for `ids` plus all active `HostStateMap` reservations.
    ///
    /// Reclaims cooled idle undersized chunks at most once — strictly bounded by aggregate
    /// `compute_pageable_capacity_for_state_demotes` — and trims undersized empty chunks only when
    /// doing so strictly increases how much of `overflow` can be packed, returning a finite list of
    /// chunk capacities to allocate outside `cache.lock()`.
    pub(in crate::host_store) fn plan_reserve_pinned_capacities(
        &mut self,
        ids: &[EntryId],
    ) -> Vec<usize> {
        let (demand, exclude_set) = self.collect_pinned_demand(ids);
        if demand.is_empty() {
            return Vec::new();
        }
        let pageable_state_capacity = self
            .compute_pageable_capacity_for_state_demotes(true, ids)
            .unwrap_or(0);
        let ReclaimablePinned {
            entries: mut reclaimable_entries,
            spans: mut reclaimable_spans,
        } = self.collect_reclaimable_pinned(&exclude_set, pageable_state_capacity);

        let mut overflow = self
            .pinned
            .arena
            .plan_reserve_overflow(&demand, &reclaimable_spans);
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
        // undersized empty chunks and oldest fully-cooled idle chunks (within
        // `pageable_state_capacity`) strictly increases how much of `overflow` we can pack.
        let cooled_chunks =
            self.collect_cooled_reclaimable_chunks(&reclaimable_entries, pageable_state_capacity);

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
                let empty_below = self
                    .pinned
                    .arena
                    .compute_empty_chunks_bytes_below(min_chunk);
                let mut total_below = empty_below;
                let mut remaining_state = pageable_state_capacity;
                let mut chosen: Vec<(usize, usize)> = Vec::new();
                if current_headroom.saturating_add(total_below) < desired_headroom {
                    for &(_, chunk_index, reclaimed, state_bytes) in &cooled_chunks {
                        if reclaimed >= min_chunk || state_bytes > remaining_state {
                            continue;
                        }
                        remaining_state -= state_bytes;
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
                let mut trimmed_total_below = total_below;
                while let Some(&(_, reclaimed)) = chosen.last() {
                    if current_headroom.saturating_add(trimmed_total_below - reclaimed)
                        >= useful_headroom
                    {
                        trimmed_total_below -= reclaimed;
                        chosen.pop();
                    } else {
                        break;
                    }
                }
                let chosen_chunk_indices: Vec<usize> = chosen
                    .into_iter()
                    .map(|(chunk_index, _)| chunk_index)
                    .collect();
                Some((size, remaining_entries, min_chunk, chosen_chunk_indices))
            });

        if let Some((size, remaining_entries, min_chunk, chosen_chunks)) = chosen_plan {
            let mut did_reclaim = !chosen_chunks.is_empty();
            for chunk_index in chosen_chunks {
                reclaimable_spans.remove(&chunk_index);
                if let Some(entries) = reclaimable_entries.remove(&chunk_index) {
                    for (victim_id, _, _, _) in entries {
                        let discardable = self.is_discardable(victim_id);
                        match self.evict_pinned_to_pageable(victim_id, true, ids, None) {
                            Ok(true) => {}
                            Ok(false) | Err(_) => {
                                // NEVER drop non-discardable state entries.
                                if discardable {
                                    self.evict_cached(victim_id);
                                }
                            }
                        }
                    }
                }
            }
            self.compact_lru_if_needed(RamTier::Pinned);
            let empty_below = self
                .pinned
                .arena
                .compute_empty_chunks_bytes_below(min_chunk);
            let max_headroom = self
                .pinned
                .arena
                .current_headroom()
                .saturating_add(empty_below)
                .min(effective_max);
            if let Some(useful_headroom) = compute_useful_headroom(
                &self.pinned.arena,
                &overflow,
                size,
                remaining_entries,
                max_headroom,
            ) {
                self.pinned.arena.trim_empty_chunks_below_to_headroom(
                    min_chunk,
                    useful_headroom,
                    &mut self.pinned.retired,
                );
                did_reclaim = true;
            }
            if did_reclaim {
                overflow = self
                    .pinned
                    .arena
                    .plan_reserve_overflow(&demand, &reclaimable_spans);
            }
        }

        self.pinned.arena.pack_all_chunk_capacities(&overflow)
    }

    pub(in crate::host_store) fn allocate_state_reservation_id(&mut self) -> u64 {
        let id = self.next_state_reservation_id;
        self.next_state_reservation_id += 1;
        id
    }

    pub(in crate::host_store) fn set_state_reservation(
        &mut self,
        reservation_id: u64,
        min_unit_bytes: usize,
        unit_bytes: usize,
        total_bytes: usize,
    ) {
        if min_unit_bytes == 0 || unit_bytes == 0 || total_bytes == 0 {
            self.state_reservations.remove(&reservation_id);
            self.recompute_initial_tiers();
            return;
        }
        let Some(aligned_min) = checked_align_span(min_unit_bytes) else {
            return;
        };
        let Some(aligned_unit) = checked_align_span(unit_bytes) else {
            return;
        };
        let max_aligned = (isize::MAX as usize) & !(SPAN_ALIGNMENT - 1);
        let aligned_total = checked_align_span(total_bytes).unwrap_or(max_aligned);
        self.state_reservations.insert(
            reservation_id,
            StateReservation {
                min_unit_bytes: aligned_min,
                unit_bytes: aligned_unit.max(aligned_min),
                total_bytes: aligned_total,
            },
        );
        self.recompute_initial_tiers();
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
    ) {
        if groups.is_empty() {
            self.clear_tier_groups(owner_id);
            return;
        }
        self.tier_groups.insert(owner_id, groups);
        let (spills_pinned, spills_ram) = self.recompute_initial_tiers();
        if !spills_pinned {
            return;
        }
        // Reclaim idle cooled (`frequency == 0`) discardable entries from oversubscribed tier(s)
        // so tiny resident weights loaded during `ModelLoader.load()` never fragment chunks or
        // trigger redundant Step-1 `Pinned -> Pageable` demotions.
        let cooled_idle: Vec<EntryId> = self
            .cached
            .iter_mut()
            .filter_map(|(&id, entry)| {
                let discardable_cooled = self
                    .registry
                    .get(&id)
                    .is_none_or(|r| r.is_discardable() && r.frequency == 0);
                (discardable_cooled
                    && (entry.tier == RamTier::Pinned || spills_ram)
                    && entry.is_idle().unwrap_or(false))
                .then_some(id)
            })
            .collect();
        for id in cooled_idle {
            self.evict_cached(id);
        }
        if spills_ram {
            self.pageable.trim_empty();
            self.compact_lru_if_needed(RamTier::Pageable);
        }
        self.compact_lru_if_needed(RamTier::Pinned);
    }

    pub(in crate::host_store) fn clear_tier_groups(&mut self, owner_id: u64) {
        if self.tier_groups.remove(&owner_id).is_some() {
            let _ = self.recompute_initial_tiers();
        }
    }

    /// Recompute Step-1 (`frequency <= 1`) strided `Pinned / Pageable / Disk` placement across
    /// all active offload group plans using remaining non-state host RAM budgets.
    ///
    /// Returns `(spills_pinned, spills_ram)`.
    pub(in crate::host_store) fn recompute_initial_tiers(&mut self) -> (bool, bool) {
        for registered in self.registry.values_mut() {
            registered.initial_tier = InitialTier::Pinned;
        }
        if self.tier_groups.is_empty() {
            return (false, false);
        }

        let pinned_max = self.pinned.arena.effective_max_bytes();
        let state_claim = self
            .state_reservations
            .values()
            .fold(0usize, |acc, r| acc.saturating_add(r.total_bytes))
            .max(self.state_used_bytes);
        let pinned_pages = (pinned_max.saturating_sub(state_claim) / SPAN_ALIGNMENT) as u128;
        let pageable_pages = (self
            .pageable
            .arena
            .max_bytes()
            .saturating_sub(state_claim.saturating_sub(pinned_max))
            / SPAN_ALIGNMENT) as u128;

        let mut claimed: HashSet<EntryId> = HashSet::new();
        let mut weighted_groups: Vec<(Vec<EntryId>, u128)> = Vec::new();
        let mut total_pages: u128 = 0;
        for groups in self.tier_groups.values() {
            for group in groups {
                let mut weight = 0u128;
                let mut live_ids = Vec::with_capacity(group.len());
                for &id in group {
                    let Some(registered) = self.registry.get(&id) else {
                        continue;
                    };
                    if !registered.is_discardable() || !claimed.insert(id) {
                        continue;
                    }
                    live_ids.push(id);
                    if let Some(aligned) = checked_align_span(registered.nbytes()) {
                        weight += (aligned / SPAN_ALIGNMENT) as u128;
                    }
                }
                if weight > 0 {
                    total_pages += weight;
                    weighted_groups.push((live_ids, weight));
                }
            }
        }
        if total_pages == 0 || total_pages <= pinned_pages {
            return (false, false);
        }

        let ram_target = total_pages.min(pinned_pages + pageable_pages);
        let (mut pinned_rem, mut pageable_rem) = (pinned_pages, pageable_pages);
        let (mut seen_pages, mut assigned_ram_pages) = (0u128, 0u128);
        let (mut seen_ram_pages, mut assigned_pinned_pages) = (0u128, 0u128);

        for (ids, weight) in weighted_groups {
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
                    pinned_pages,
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
            for id in ids {
                if let Some(registered) = self.registry.get_mut(&id) {
                    registered.initial_tier = assigned;
                }
            }
        }
        (true, ram_target < total_pages)
    }
}
