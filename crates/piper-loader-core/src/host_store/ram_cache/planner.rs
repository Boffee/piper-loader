//! Single-pass pinned chunk pre-reservation, tier-group placement, and rolling
//! prefetch window planning for [`RamCache`].

use std::collections::{HashMap, HashSet};

use super::chunk_arena::{ChunkArena, ChunkSpan};
use super::eviction::contains_sorted;
use super::{EntryState, RamCache, RamTier, ResidencyKind, TierStorage};
use crate::host_memory::{SPAN_ALIGNMENT, checked_align_span};
use crate::host_store::EntryId;
use crate::host_store::entry::PlacementHint;

pub(super) struct TierGroupPlan {
    pub(super) groups: Vec<Vec<EntryId>>,
    pub(super) num_prefetch_groups: usize,
}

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

impl RamCache {
    fn collect_pinned_demand(&self, ids: &[EntryId]) -> (Vec<(usize, usize)>, Vec<EntryId>) {
        let mut unique_ids = ids.to_vec();
        unique_ids.sort_unstable();
        unique_ids.dedup();
        let mut demand_map: HashMap<usize, usize> = HashMap::new();
        for &id in &unique_ids {
            let Some(entry) = self.get_live(id) else {
                continue;
            };
            if entry.placement != PlacementHint::Pinned
                || entry.backing.nbytes() == 0
                || entry
                    .residency
                    .as_ref()
                    .is_some_and(|s| s.tier() == RamTier::Pinned)
            {
                continue;
            }
            if let Some(aligned) = checked_align_span(entry.backing.nbytes()) {
                *demand_map.entry(aligned).or_default() += 1;
            }
        }
        if let Some(best_disk) = self.collect_largest_disk_prefetch_group(&unique_ids) {
            for aligned in best_disk {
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
            for group in plan.groups.iter().take(plan.num_prefetch_groups) {
                let (mut total, mut sizes, mut seen) = (0usize, Vec::new(), HashSet::new());
                for &id in group {
                    if !seen.insert(id) || !contains_sorted(target_ids, id) {
                        continue;
                    }
                    let Some(entry) = self.get_live(id) else {
                        continue;
                    };
                    if !entry.placement.is_disk()
                        || entry.backing.nbytes() == 0
                        || entry
                            .residency
                            .as_ref()
                            .is_some_and(|s| s.tier() == RamTier::Pinned)
                    {
                        continue;
                    }
                    let Some(aligned) = checked_align_span(entry.backing.nbytes()) else {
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
                if total > 0 && best.as_ref().is_none_or(|(b, _)| total > *b) {
                    best = Some((total, sizes));
                }
            }
        }
        best.map(|(_, sizes)| sizes)
    }

    fn collect_reclaimable_pinned(&mut self, exclude_ids: &[EntryId]) -> ReclaimableChunkEntries {
        debug_assert!(exclude_ids.is_sorted());
        let mut entries: ReclaimableChunkEntries = HashMap::new();
        for (&id, state) in &mut self.entries {
            if contains_sorted(exclude_ids, id) || state.eviction_frequency() != 0 {
                continue;
            }
            let Some(span) = state.residency_mut() else {
                continue;
            };
            let TierStorage::Pinned(chunk_span) = span.storage else {
                continue;
            };
            if span.active_readers == 0 && span.is_idle().unwrap_or(false) {
                entries.entry(chunk_span.chunk_index()).or_default().push((
                    id,
                    chunk_span,
                    span.lru_generation,
                ));
            }
        }
        entries
    }

    /// Clean 1-pass headroom planner for `ids`.
    pub(in crate::host_store) fn plan_reserve_pinned_capacities(
        &mut self,
        ids: &[EntryId],
    ) -> Vec<usize> {
        let (demand, exclude_ids) = self.collect_pinned_demand(ids);
        if demand.is_empty() {
            return Vec::new();
        }
        let mut reclaimable = self.collect_reclaimable_pinned(&exclude_ids);
        let plan_overflow = |arena: &ChunkArena, entries: &ReclaimableChunkEntries| {
            arena.plan_reserve_overflow(&demand, |idx, runs| {
                if let Some(chunk_entries) = entries.get(&idx) {
                    runs.extend(
                        chunk_entries
                            .iter()
                            .map(|&(_, s, _)| (s.offset(), s.allocated_bytes())),
                    );
                }
            })
        };

        let overflow = plan_overflow(&self.pinned.arena, &reclaimable);
        if overflow.is_empty() {
            return Vec::new();
        }
        let headroom = self.pinned.arena.current_headroom();
        let (base_caps, remaining) = self
            .pinned
            .arena
            .pack_chunk_capacities_into_budget(&overflow, headroom);
        if remaining.is_empty() {
            return base_caps;
        }

        let base_packed: usize = base_caps.iter().sum();
        let effective_max = self.pinned.arena.effective_max_bytes();
        let empty_chunks = self.pinned.arena.collect_empty_chunks();
        let mut cooled_chunks: Vec<(u64, usize, usize)> = reclaimable
            .iter()
            .filter_map(|(&idx, entries)| {
                let (mut freed, mut min_gen) = (0usize, u64::MAX);
                for &(_, span, lru_gen) in entries {
                    freed = freed.saturating_add(span.allocated_bytes());
                    min_gen = min_gen.min(lru_gen);
                }
                let reclaimed = self
                    .pinned
                    .arena
                    .compute_reclaim_bytes_if_emptied(idx, freed);
                (reclaimed > 0).then_some((min_gen, idx, reclaimed))
            })
            .collect();
        cooled_chunks.sort_unstable_by_key(|&(lru_gen, idx, _)| (lru_gen, idx));

        let chosen = remaining.iter().find_map(|&(size, rem_count)| {
            let min_chunk = ChunkArena::compute_min_chunk_bytes(size)?;
            let empty_below: usize = empty_chunks
                .iter()
                .filter(|&&(sz, _)| sz < min_chunk)
                .map(|&(sz, _)| sz)
                .sum();
            let cooled_below: usize = cooled_chunks
                .iter()
                .filter(|&&(_, _, sz)| sz < min_chunk)
                .map(|&(_, _, sz)| sz)
                .sum();
            let total_below = empty_below.saturating_add(cooled_below);
            if total_below == 0 || headroom.saturating_add(total_below) < min_chunk {
                return None;
            }
            let max_headroom = headroom.saturating_add(total_below).min(effective_max);
            let (best_caps, next_rem) = self
                .pinned
                .arena
                .pack_chunk_capacities_into_budget(&overflow, max_headroom);
            let next_count = next_rem
                .iter()
                .find(|&&(s, _)| s == size)
                .map_or(0, |&(_, c)| c);
            let target_headroom: usize = best_caps.iter().sum();
            (next_count < rem_count && target_headroom > base_packed)
                .then_some((min_chunk, target_headroom))
        });

        let Some((min_chunk, target_headroom)) = chosen else {
            return base_caps;
        };
        for &(sz, idx) in &empty_chunks {
            if self.pinned.arena.current_headroom() >= target_headroom {
                break;
            }
            if sz < min_chunk {
                self.pinned
                    .arena
                    .remove_empty_chunk(idx, &mut self.pinned.retired);
            }
        }
        for &(_, idx, sz) in &cooled_chunks {
            if self.pinned.arena.current_headroom() >= target_headroom {
                break;
            }
            if sz < min_chunk
                && let Some(entries) = reclaimable.remove(&idx)
            {
                for (victim_id, _, _) in entries {
                    if self
                        .evict_pinned_to_pageable(victim_id, true, &exclude_ids, 0)
                        .is_err()
                    {
                        self.evict_cached(victim_id);
                    }
                }
                self.pinned
                    .arena
                    .remove_empty_chunk(idx, &mut self.pinned.retired);
            }
        }
        self.compact_lru_if_needed(RamTier::Pinned);
        let updated = plan_overflow(&self.pinned.arena, &reclaimable);
        self.pinned
            .arena
            .pack_chunk_capacities_into_budget(&updated, self.pinned.arena.current_headroom())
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
        let has_cached =
            self.pinned.accounting.num_live > 0 || self.pageable.accounting.num_live > 0;
        let Some(plan) = self.recompute_initial_tiers_inner(has_cached) else {
            return;
        };
        if !plan.oversubscribes_pinned && !plan.oversubscribes_pageable {
            return;
        }
        let cooled_idle: Vec<EntryId> = self
            .entries
            .iter_mut()
            .filter_map(|(&id, state)| {
                if state.eviction_frequency() != 0 {
                    return None;
                }
                let target = state
                    .live()
                    .filter(|_| plan.claimed.contains(&id))
                    .map(|e| e.placement);
                let span = state.residency_mut()?;
                let reclaim = match span.tier() {
                    RamTier::Pinned => {
                        plan.oversubscribes_pinned && target != Some(PlacementHint::Pinned)
                    }
                    RamTier::Pageable => {
                        plan.oversubscribes_pageable && target != Some(PlacementHint::Pageable)
                    }
                };
                (reclaim && span.is_idle().unwrap_or(false)).then_some(id)
            })
            .collect();
        for id in cooled_idle {
            self.evict_cached(id);
        }
        if plan.oversubscribes_pageable {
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

    pub(in crate::host_store) fn recompute_initial_tiers(&mut self) {
        let _ = self.recompute_initial_tiers_inner(false);
    }

    fn collect_tier_group_weights(
        &self,
        max_tier_bytes: usize,
        total_ram_pages: u128,
    ) -> (Vec<WeightedTierGroup>, HashSet<EntryId>, u128, u128) {
        let (mut claimed, mut groups) = (HashSet::new(), Vec::new());
        let (mut total_pages, mut max_fit, mut max_any) = (0u128, 0u128, 0u128);
        for plan in self.tier_groups.values() {
            for (group_index, group) in plan.groups.iter().enumerate() {
                let is_prefetch_group = group_index < plan.num_prefetch_groups;
                let (mut weight, mut ids, mut all_fit) =
                    (0u128, Vec::with_capacity(group.len()), true);
                for &id in group {
                    let Some(entry) = self.get_live(id) else {
                        continue;
                    };
                    if !claimed.insert(id) {
                        continue;
                    }
                    ids.push(id);
                    let nbytes = entry.backing.nbytes();
                    if nbytes == 0 {
                        continue;
                    }
                    if let Some(aligned) = checked_align_span(nbytes) {
                        weight += (aligned / SPAN_ALIGNMENT) as u128;
                        if ChunkArena::compute_min_chunk_bytes(aligned)
                            .is_none_or(|m| m > max_tier_bytes)
                        {
                            all_fit = false;
                        }
                    } else {
                        all_fit = false;
                    }
                }
                if weight > 0 {
                    total_pages += weight;
                    if is_prefetch_group {
                        max_any = max_any.max(weight);
                        if all_fit && weight <= total_ram_pages {
                            max_fit = max_fit.max(weight);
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
        let prefetch_pages = if max_any > 0 && total_pages > total_ram_pages {
            if max_fit > 0 {
                max_fit
            } else {
                max_any.min(total_ram_pages)
            }
        } else {
            0
        };
        (groups, claimed, total_pages, prefetch_pages)
    }

    fn recompute_initial_tiers_inner(
        &mut self,
        build_reclaim_plan: bool,
    ) -> Option<TierReclaimPlan> {
        self.planned_pinned_bytes = 0;
        self.planned_pageable_bytes = 0;
        self.planned_prefetch_bytes = 0;
        for entry in self.entries.values_mut().filter_map(EntryState::live_mut) {
            entry.placement = PlacementHint::Pinned;
        }
        if self.tier_groups.is_empty() {
            return None;
        }

        let pinned_max = self.pinned.arena.effective_max_bytes();
        let pageable_max = self.pageable.max_bytes;
        let pinned_pages = (pinned_max / SPAN_ALIGNMENT) as u128;
        let pageable_pages = (pageable_max / SPAN_ALIGNMENT) as u128;
        let (groups, claimed, total_pages, prefetch_pages) = self.collect_tier_group_weights(
            pinned_max.max(pageable_max),
            pinned_pages + pageable_pages,
        );
        if total_pages == 0 {
            return None;
        }

        let pinned_prefetch = prefetch_pages.min(pinned_pages);
        let cached_pinned = pinned_pages.saturating_sub(pinned_prefetch);
        let cached_pageable = pageable_pages.saturating_sub(prefetch_pages - pinned_prefetch);
        let spills_pinned = total_pages > cached_pinned;
        let ram_target = total_pages.min(cached_pinned + cached_pageable);
        let spills_ram = ram_target < total_pages;

        let (mut planned_ram, mut planned_pinned) = if spills_pinned {
            (0, 0)
        } else {
            (total_pages, total_pages)
        };
        if spills_pinned {
            let (mut pin_rem, mut page_rem) = (cached_pinned, cached_pageable);
            let (mut seen, mut seen_ram) = (0u128, 0u128);
            for WeightedTierGroup {
                ids,
                weight,
                is_prefetch_group,
            } in groups
            {
                seen += weight;
                let (fits_pin, fits_page) = (pin_rem >= weight, page_rem >= weight);
                let hint = if (fits_pin || fits_page)
                    && is_midpoint_selected(seen, planned_ram, weight, ram_target, total_pages)
                {
                    seen_ram += weight;
                    planned_ram += weight;
                    let prefer_pin = is_midpoint_selected(
                        seen_ram,
                        planned_pinned,
                        weight,
                        cached_pinned,
                        ram_target,
                    );
                    if (prefer_pin && fits_pin) || !fits_page {
                        pin_rem -= weight;
                        planned_pinned += weight;
                        PlacementHint::Pinned
                    } else {
                        page_rem -= weight;
                        PlacementHint::Pageable
                    }
                } else if is_prefetch_group && prefetch_pages > 0 {
                    PlacementHint::DiskRolling
                } else {
                    PlacementHint::DiskAdaptive
                };
                for id in ids {
                    if let Some(entry) = self.get_live_mut(id) {
                        entry.placement = hint;
                    }
                }
            }
        }
        self.planned_pinned_bytes = (planned_pinned as usize).saturating_mul(SPAN_ALIGNMENT);
        self.planned_pageable_bytes =
            ((planned_ram - planned_pinned) as usize).saturating_mul(SPAN_ALIGNMENT);
        self.planned_prefetch_bytes = (prefetch_pages as usize).saturating_mul(SPAN_ALIGNMENT);

        if !build_reclaim_plan {
            return None;
        }
        let (mut oversubscribes_pinned, mut oversubscribes_pageable) = (spills_pinned, spills_ram);
        if !oversubscribes_pinned || !oversubscribes_pageable {
            let (mut uncached_pin, mut uncached_page) = (0usize, 0usize);
            for &id in &claimed {
                let Some(entry) = self.get_live(id).filter(|e| e.backing.nbytes() > 0) else {
                    continue;
                };
                let aligned = checked_align_span(entry.backing.nbytes()).unwrap_or(0);
                let tier = entry.residency.as_ref().map(super::CachedSpan::tier);
                match entry.placement {
                    PlacementHint::Pinned if tier != Some(RamTier::Pinned) => {
                        uncached_pin = uncached_pin.saturating_add(aligned);
                    }
                    PlacementHint::Pageable if tier != Some(RamTier::Pageable) => {
                        uncached_page = uncached_page.saturating_add(aligned);
                    }
                    _ => {}
                }
            }
            oversubscribes_pinned |= uncached_pin > 0
                && self.pinned.arena.used_bytes().saturating_add(uncached_pin) > pinned_max;
            oversubscribes_pageable |= uncached_page > 0
                && self.pageable.used_bytes.saturating_add(uncached_page) > pageable_max;
        }
        Some(TierReclaimPlan {
            oversubscribes_pinned,
            oversubscribes_pageable,
            claimed,
        })
    }

    fn prefetch_capacity_bytes(&self) -> usize {
        if self.planned_prefetch_bytes == 0 {
            return 0;
        }
        let pin_avail = self
            .pinned
            .arena
            .reserved_bytes()
            .saturating_sub(self.planned_pinned_bytes);
        let page_max = self.pageable.max_bytes;
        let page_avail = page_max.saturating_sub(self.planned_pageable_bytes);
        if self.pinned.arena.effective_max_bytes() >= self.planned_prefetch_bytes {
            if pin_avail > 0 || page_max == 0 {
                return pin_avail;
            }
            return self.planned_prefetch_bytes.min(page_avail);
        }
        pin_avail.saturating_add(page_avail)
    }

    pub(in crate::host_store) fn plan_prefetch_window(
        &mut self,
        entry_ids: &[EntryId],
        device_id: Option<i32>,
    ) -> Option<(Vec<EntryId>, Vec<super::super::transfer_guard::TicketLease>)> {
        let max_tier = self
            .pinned
            .arena
            .effective_max_bytes()
            .max(self.pageable.max_bytes);
        if entry_ids.is_empty() || max_tier == 0 {
            return None;
        }
        let cap = self.prefetch_capacity_bytes();
        let (mut window, mut seen) = (Vec::new(), HashSet::with_capacity(entry_ids.len()));
        let (mut prefetch_bytes, mut has_missing) = (0usize, false);

        for &id in entry_ids {
            if !seen.insert(id) {
                continue;
            }
            let Some(entry) = self.get_live(id).filter(|e| e.backing.nbytes() > 0) else {
                continue;
            };
            let Some(aligned) = checked_align_span(entry.backing.nbytes()) else {
                continue;
            };
            if ChunkArena::compute_min_chunk_bytes(aligned).is_none_or(|m| m > max_tier) {
                continue;
            }
            let in_ram = entry.residency.is_some();
            if entry.placement != PlacementHint::DiskRolling {
                if entry
                    .residency
                    .as_ref()
                    .is_some_and(|s| s.kind == ResidencyKind::Cached)
                {
                    continue;
                }
                has_missing |= !in_ram;
                window.push(id);
                continue;
            }
            if aligned > cap {
                continue;
            }
            if prefetch_bytes.saturating_add(aligned) > cap {
                break;
            }
            prefetch_bytes = prefetch_bytes.saturating_add(aligned);
            has_missing |= !in_ram;
            window.push(id);
            if prefetch_bytes >= cap {
                break;
            }
        }
        if !has_missing {
            return None;
        }
        let mut sorted = window.clone();
        sorted.sort_unstable();
        let leases = self.collect_prefetch_leases_outside(&sorted, device_id);
        Some((window, leases))
    }
}
