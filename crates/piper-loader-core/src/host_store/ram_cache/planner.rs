//! Single-pass pinned chunk pre-reservation and undersized chunk reclamation
//! planner for [`RamCache`].

use std::collections::{HashMap, HashSet};

use super::chunk_arena::{ChunkArena, ChunkSpan};
use super::{RamCache, RamTier};
use crate::host_memory::checked_align_span;
use crate::host_store::{EntryId, RegisteredEntry};

struct ReclaimablePinned {
    entries: HashMap<usize, Vec<(EntryId, ChunkSpan, u64, bool)>>,
    spans: HashMap<usize, Vec<ChunkSpan>>,
}

impl RamCache {
    /// Build sorted descending `(aligned_size, count)` pinned demand covering unique uncached
    /// `ids` plus all active unpopulated `HostStateMap` reservations.
    fn collect_pinned_demand(&self, ids: &[EntryId]) -> (Vec<(usize, usize)>, HashSet<EntryId>) {
        let mut seen = HashSet::with_capacity(ids.len());
        let mut demand_map: HashMap<usize, usize> = HashMap::new();
        for &id in ids {
            if !seen.insert(id) {
                continue;
            }
            let Some(nbytes) = self.registry.get(&id).map(RegisteredEntry::nbytes) else {
                continue;
            };
            if nbytes == 0 {
                continue;
            }
            let Some(aligned) = checked_align_span(nbytes) else {
                continue;
            };
            if self
                .cached
                .get(&id)
                .is_some_and(|e| e.tier == RamTier::Pinned)
            {
                continue;
            }
            *demand_map.entry(aligned).or_default() += 1;
        }
        if !self.state_reservations.is_empty() {
            let mut live_by_owner: HashMap<u64, usize> = HashMap::new();
            for (&id, entry) in &self.cached {
                if entry.tier == RamTier::Pinned
                    && entry.is_state
                    && let Some(reg) = self.registry.get(&id)
                    && reg.state_owner != 0
                {
                    *live_by_owner.entry(reg.state_owner).or_default() += 1;
                }
            }
            for (&res_id, &(aligned, max_count)) in &self.state_reservations {
                let live = live_by_owner.get(&res_id).copied().unwrap_or(0);
                let unpopulated = max_count.saturating_sub(live);
                if unpopulated > 0 {
                    let entry = demand_map.entry(aligned).or_default();
                    *entry = entry.saturating_add(unpopulated);
                }
            }
        }
        let mut demand: Vec<(usize, usize)> = demand_map.into_iter().collect();
        demand.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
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
        pageable_state_cap: usize,
    ) -> ReclaimablePinned {
        let mut entries: HashMap<usize, Vec<(EntryId, ChunkSpan, u64, bool)>> = HashMap::new();
        let mut cooled_state_candidates: Vec<(u64, usize, ChunkSpan)> = Vec::new();
        let mut spans: HashMap<usize, Vec<ChunkSpan>> = HashMap::new();
        for (&id, entry) in &mut self.cached {
            if entry.tier != RamTier::Pinned || exclude_set.contains(&id) {
                continue;
            }
            let reg = self.registry.get(&id);
            // Active `HostStateMap` reservations already count their own pinned entries
            // as live in `collect_pinned_demand`; never treat them as reclaimable or
            // demotable here (unloaded `preserve=True` state has no active reservation).
            if entry.is_state
                && reg.is_some_and(|r| {
                    r.state_owner != 0 && self.state_reservations.contains_key(&r.state_owner)
                })
            {
                continue;
            }
            if reg.map_or(0, |r| r.freq) != 0
                || entry.active_readers != 0
                || !entry.is_idle().unwrap_or(false)
            {
                continue;
            }
            let is_live_state = entry.is_state && reg.is_some();
            let cidx = entry.span.chunk_idx();
            entries
                .entry(cidx)
                .or_default()
                .push((id, entry.span, entry.lru_gen, is_live_state));
            if is_live_state {
                cooled_state_candidates.push((entry.lru_gen, cidx, entry.span));
            } else {
                spans.entry(cidx).or_default().push(entry.span);
            }
        }
        // Only count as many oldest cooled state spans as `pageable` can actually absorb.
        cooled_state_candidates.sort_unstable_by_key(|&(lru_gen, cidx, _)| (lru_gen, cidx));
        let mut state_cap_rem = pageable_state_cap;
        for (_, cidx, span) in cooled_state_candidates {
            if span.alloc_len() <= state_cap_rem {
                state_cap_rem -= span.alloc_len();
                spans.entry(cidx).or_default().push(span);
            }
        }
        ReclaimablePinned { entries, spans }
    }

    /// Single-pass pinned chunk planner for `ids` plus all active `HostStateMap` reservations.
    ///
    /// Reclaims cooled idle undersized chunks at most once — strictly bounded by aggregate
    /// `pageable_capacity_for_state_demotes` — and trims undersized empty chunks only when doing
    /// so strictly increases how much of `overflow` can be packed, returning a finite list of
    /// chunk capacities to allocate outside `cache.lock()`.
    pub(in crate::host_store) fn plan_reserve_pinned_caps(
        &mut self,
        ids: &[EntryId],
    ) -> Vec<usize> {
        let (demand, exclude_set) = self.collect_pinned_demand(ids);
        if demand.is_empty() {
            return Vec::new();
        }
        let pageable_state_cap = self
            .pageable_capacity_for_state_demotes(true, ids)
            .unwrap_or(0);
        let ReclaimablePinned {
            entries: mut reclaimable_entries,
            spans: mut reclaimable_spans,
        } = self.collect_reclaimable_pinned(&exclude_set, pageable_state_cap);

        let mut overflow = self
            .pinned
            .arena
            .reserve_overflow(&demand, &reclaimable_spans);
        if overflow.is_empty() {
            return Vec::new();
        }

        let current_headroom = self.pinned.arena.current_headroom();
        let (current_caps, rem_overflow) = self
            .pinned
            .arena
            .pack_chunk_caps_into_budget(&overflow, current_headroom);
        if rem_overflow.is_empty() {
            return current_caps;
        }
        let current_packed_bytes: usize = current_caps.iter().sum();
        let eff_max = self.pinned.arena.effective_max_bytes();
        let desired_headroom: usize = self
            .pinned
            .arena
            .pack_chunk_caps_into_budget(&overflow, eff_max)
            .0
            .iter()
            .sum();

        // Current headroom cannot cover all overflowing demand; check once whether reclaiming
        // undersized empty chunks and oldest fully-cooled idle chunks (within `pageable_state_cap`)
        // strictly increases how much of `overflow` we can pack.
        let mut cooled_chunks: Vec<(u64, usize, usize, usize)> = reclaimable_entries
            .iter()
            .filter_map(|(&cidx, items)| {
                let mut freed = 0usize;
                let mut state_bytes = 0usize;
                let mut min_gen = u64::MAX;
                for &(_, sp, g, is_state) in items {
                    freed = freed.saturating_add(sp.alloc_len());
                    if is_state {
                        state_bytes = state_bytes.saturating_add(sp.alloc_len());
                    }
                    min_gen = min_gen.min(g);
                }
                if state_bytes > pageable_state_cap {
                    return None;
                }
                let reclaimed = self.pinned.arena.chunk_reclaim_if_emptied(cidx, freed);
                (reclaimed > 0).then_some((min_gen, cidx, reclaimed, state_bytes))
            })
            .collect();
        cooled_chunks.sort_unstable_by_key(|&(min_gen, cidx, _, _)| (min_gen, cidx));

        let useful_headroom_for = |arena: &ChunkArena,
                                   overflow: &[(usize, usize)],
                                   sz: usize,
                                   rem_cnt: usize,
                                   budget: usize|
         -> Option<usize> {
            let (caps, next_rem) = arena.pack_chunk_caps_into_budget(overflow, budget);
            let next_cnt = next_rem
                .iter()
                .find(|&&(s, _)| s == sz)
                .map_or(0, |&(_, c)| c);
            let packed: usize = caps.iter().sum();
            (next_cnt < rem_cnt && packed > current_packed_bytes).then_some(packed)
        };

        let chosen_plan = rem_overflow.iter().find_map(|&(sz, rem_cnt)| {
            let min_chunk = ChunkArena::min_chunk_bytes(sz)?;
            let empty_lt = self.pinned.arena.empty_chunks_bytes_smaller_than(min_chunk);
            let mut total_lt = empty_lt;
            let mut rem_state = pageable_state_cap;
            let mut chosen: Vec<(usize, usize)> = Vec::new();
            if current_headroom.saturating_add(total_lt) < desired_headroom {
                for &(_, cidx, reclaimed, st_bytes) in &cooled_chunks {
                    if reclaimed >= min_chunk || st_bytes > rem_state {
                        continue;
                    }
                    rem_state -= st_bytes;
                    total_lt = total_lt.saturating_add(reclaimed);
                    chosen.push((cidx, reclaimed));
                    if current_headroom.saturating_add(total_lt) >= desired_headroom {
                        break;
                    }
                }
            }
            if total_lt == 0 {
                return None;
            }
            let achievable_headroom = current_headroom.saturating_add(total_lt).min(eff_max);
            let useful_headroom = useful_headroom_for(
                &self.pinned.arena,
                &overflow,
                sz,
                rem_cnt,
                achievable_headroom,
            )?;
            // Drop any trailing cooled chunks not needed to reach `useful_headroom`.
            let mut trimmed_total_lt = total_lt;
            while let Some(&(_, rec)) = chosen.last() {
                if current_headroom.saturating_add(trimmed_total_lt - rec) >= useful_headroom {
                    trimmed_total_lt -= rec;
                    chosen.pop();
                } else {
                    break;
                }
            }
            let chosen_cidxs: Vec<usize> = chosen.into_iter().map(|(cidx, _)| cidx).collect();
            Some((sz, rem_cnt, min_chunk, chosen_cidxs))
        });

        if let Some((sz, rem_cnt, min_chunk, chosen_chunks)) = chosen_plan {
            let mut did_reclaim = !chosen_chunks.is_empty();
            for cidx in chosen_chunks {
                reclaimable_spans.remove(&cidx);
                if let Some(items) = reclaimable_entries.remove(&cidx) {
                    for (vid, _, _, _) in items {
                        let discardable = self.is_discardable(vid);
                        match self.evict_pinned_to_pageable(vid, true, ids, None) {
                            Ok(true) => {}
                            Ok(false) | Err(_) => {
                                // NEVER drop non-discardable state entries.
                                if discardable {
                                    self.drop_cached(vid);
                                }
                            }
                        }
                    }
                }
            }
            self.compact_lru_if_needed(RamTier::Pinned);
            let empty_lt = self.pinned.arena.empty_chunks_bytes_smaller_than(min_chunk);
            let max_headroom = self
                .pinned
                .arena
                .current_headroom()
                .saturating_add(empty_lt)
                .min(eff_max);
            if let Some(useful_headroom) =
                useful_headroom_for(&self.pinned.arena, &overflow, sz, rem_cnt, max_headroom)
            {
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
                    .reserve_overflow(&demand, &reclaimable_spans);
            }
        }

        self.pinned.arena.pack_all_chunk_caps(&overflow)
    }
}
