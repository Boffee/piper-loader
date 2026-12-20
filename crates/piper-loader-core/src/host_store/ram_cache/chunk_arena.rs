//! Layer 1: Page-aligned chunked allocator backing `HostStore`'s pinned
//! and pageable host RAM arenas.

use std::collections::HashMap;

use crate::error::Result;
use crate::host_memory::{AlignedRegion, align_down, align_up, os_page_size};

pub(in crate::host_store) const SPAN_ALIGNMENT: usize = 4096;

/// Effective OS allocation granularity (`>= SPAN_ALIGNMENT`) and max page-aligned allocation size.
#[inline]
fn page_bounds() -> (usize, usize) {
    let page = os_page_size().max(SPAN_ALIGNMENT);
    (page, (isize::MAX as usize) - (page - 1))
}

/// Round `nbytes.max(1)` up to `SPAN_ALIGNMENT`, returning `None` if it would
/// overflow or exceed `isize::MAX`.
pub(in crate::host_store) fn checked_align_span(nbytes: usize) -> Option<usize> {
    let max_span = (isize::MAX as usize) - (SPAN_ALIGNMENT - 1);
    let clamped = nbytes.max(1);
    (clamped <= max_span).then(|| align_up(clamped, SPAN_ALIGNMENT))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ChunkSpan {
    chunk_idx: usize,
    offset: usize,
    alloc_len: usize,
}

impl ChunkSpan {
    pub(super) const fn alloc_len(self) -> usize {
        self.alloc_len
    }

    pub(super) const fn chunk_idx(self) -> usize {
        self.chunk_idx
    }

    pub(super) const fn within(self, start: usize, end: usize) -> bool {
        self.offset >= start && self.offset + self.alloc_len <= end
    }
}

struct Chunk {
    region: AlignedRegion,
    free_list: Vec<(usize, usize)>, // sorted (offset, len)
    used_bytes: usize,
}

impl Chunk {
    fn new(region: AlignedRegion) -> Self {
        let cap = region.len();
        Self {
            region,
            free_list: vec![(0, cap)],
            used_bytes: 0,
        }
    }

    fn alloc(&mut self, aligned_len: usize) -> Option<usize> {
        for i in 0..self.free_list.len() {
            let (off, avail) = self.free_list[i];
            if avail >= aligned_len {
                if avail == aligned_len {
                    self.free_list.remove(i);
                } else {
                    self.free_list[i] = (off + aligned_len, avail - aligned_len);
                }
                self.used_bytes += aligned_len;
                return Some(off);
            }
        }
        None
    }

    fn free(&mut self, offset: usize, aligned_len: usize) {
        self.used_bytes = self.used_bytes.saturating_sub(aligned_len);
        let pos = self.free_list.partition_point(|&(off, _)| off < offset);
        self.free_list.insert(pos, (offset, aligned_len));
        if pos + 1 < self.free_list.len() {
            let (o1, l1) = self.free_list[pos];
            let (o2, l2) = self.free_list[pos + 1];
            if o1 + l1 == o2 {
                self.free_list[pos] = (o1, l1 + l2);
                self.free_list.remove(pos + 1);
            }
        }
        if pos > 0 {
            let (o0, l0) = self.free_list[pos - 1];
            let (o1, l1) = self.free_list[pos];
            if o0 + l0 == o1 {
                self.free_list[pos - 1] = (o0, l0 + l1);
                self.free_list.remove(pos);
            }
        }
    }

    fn has_free_run(&self, aligned_len: usize) -> bool {
        self.free_list
            .iter()
            .any(|&(_, avail)| avail >= aligned_len)
    }

    /// Return coalesced contiguous free runs `[start, end)` after hypothetically releasing
    /// `extra_spans` (all disjoint live spans in this chunk).
    ///
    /// When `stop_at_len` is `Some(need)`, stops merging as soon as a run reaches `>= need`
    /// so eviction only claims the minimal complete spans forming the winning run.
    fn coalesced_runs_after_freeing(
        &self,
        extra_spans: &[ChunkSpan],
        stop_at_len: Option<usize>,
    ) -> Vec<(usize, usize)> {
        if extra_spans.is_empty() {
            return self
                .free_list
                .iter()
                .map(|&(off, len)| (off, off + len))
                .collect();
        }
        let mut runs: Vec<(usize, usize)> =
            Vec::with_capacity(self.free_list.len() + extra_spans.len());
        runs.extend_from_slice(&self.free_list);
        runs.extend(extra_spans.iter().map(|s| (s.offset, s.alloc_len)));
        runs.sort_unstable_by_key(|&(off, _)| off);
        let mut merged = Vec::with_capacity(runs.len());
        let (mut cur_start, mut cur_end) = (runs[0].0, runs[0].0 + runs[0].1);
        if stop_at_len.is_some_and(|need| cur_end - cur_start >= need) {
            merged.push((cur_start, cur_end));
            return merged;
        }
        for &(off, len) in &runs[1..] {
            if off <= cur_end {
                cur_end = cur_end.max(off + len);
            } else {
                merged.push((cur_start, cur_end));
                cur_start = off;
                cur_end = off + len;
            }
            if stop_at_len.is_some_and(|need| cur_end - cur_start >= need) {
                merged.push((cur_start, cur_end));
                return merged;
            }
        }
        merged.push((cur_start, cur_end));
        merged
    }

    /// Exact check whether freeing `extra_spans` (all disjoint live spans in this chunk)
    /// produces a contiguous coalesced free run `>= aligned_len`, returning the winning
    /// `[start, end)` byte range so callers only evict spans contributing to that run.
    fn fit_run_after_freeing(
        &self,
        aligned_len: usize,
        extra_spans: &[ChunkSpan],
    ) -> Option<(usize, usize)> {
        if self.region.len() < aligned_len {
            return None;
        }
        if let Some(&(off, len)) = self.free_list.iter().find(|&&(_, len)| len >= aligned_len) {
            return Some((off, off + len));
        }
        if extra_spans.is_empty() {
            return None;
        }
        self.coalesced_runs_after_freeing(extra_spans, Some(aligned_len))
            .into_iter()
            .find(|&(start, end)| end - start >= aligned_len)
    }

    fn ptr_at(&self, offset: usize) -> *const u8 {
        debug_assert!(offset <= self.region.len());
        // SAFETY: All `ChunkSpan` offsets are allocated within `[0, self.region.len())`.
        unsafe { self.region.as_ptr().add(offset) }
    }

    fn mut_ptr_at(&mut self, offset: usize) -> *mut u8 {
        debug_assert!(offset <= self.region.len());
        // SAFETY: All `ChunkSpan` offsets are allocated within `[0, self.region.len())`.
        unsafe { self.region.as_mut_ptr().add(offset) }
    }

    fn mapped_device_ptr_at(&self, offset: usize) -> Option<u64> {
        debug_assert!(offset <= self.region.len());
        self.region
            .mapped_device_ptr()
            .and_then(|base| base.checked_add(offset as u64))
    }
}

pub(super) struct ChunkArena {
    pinned: bool,
    max_bytes: usize,
    /// Latched driver pinned-memory ceiling after a `host_register` failure (e.g., Linux
    /// AMD ROCm 50% TTM/GTT limit), cleared on `set_max_bytes` / `reset_growth_ceiling`.
    growth_ceiling: Option<usize>,
    /// Monotonic epoch bumped on budget/reset/trim/install mutations so a stale
    /// `note_alloc_failed` from a racing thread cannot clobber a newer reset or smaller cap.
    growth_epoch: u64,
    chunk_bytes: usize,
    chunks: Vec<Option<Chunk>>,
    reserved_bytes: usize,
    used_bytes: usize,
}

impl ChunkArena {
    pub(super) fn new(pinned: bool, max_bytes: usize, aligned_chunk_bytes: usize) -> Self {
        debug_assert!(
            aligned_chunk_bytes >= SPAN_ALIGNMENT
                && aligned_chunk_bytes.is_multiple_of(SPAN_ALIGNMENT)
        );
        Self {
            pinned,
            max_bytes,
            growth_ceiling: None,
            growth_epoch: 0,
            chunk_bytes: aligned_chunk_bytes,
            chunks: Vec::new(),
            reserved_bytes: 0,
            used_bytes: 0,
        }
    }

    pub(super) const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub(super) fn effective_max_bytes(&self) -> usize {
        self.growth_ceiling
            .map_or(self.max_bytes, |cap| self.max_bytes.min(cap))
    }

    pub(super) const fn growth_epoch(&self) -> u64 {
        self.growth_epoch
    }

    pub(super) fn can_allocate_bounce(&self) -> bool {
        self.max_bytes > 0
            && self
                .growth_ceiling
                .is_none_or(|cap| self.reserved_bytes < cap)
    }

    /// Record a failed pinned slab allocation of `failed_cap` bytes started at `(epoch, reserved_at_attempt)`.
    ///
    /// Ignores stale failures whose `epoch` no longer matches (e.g., a concurrent `clear_idle()`
    /// or `set_budgets()` ran while `host_register` was failing). For normal `<= chunk_bytes`
    /// slabs, latches at `reserved_at_attempt` to stop doomed retries immediately; for oversized
    /// `> chunk_bytes` slabs, latches strictly below `reserved_at_attempt + failed_cap` so
    /// smaller slabs continue to work.
    pub(super) fn note_alloc_failed(
        &mut self,
        epoch: u64,
        reserved_at_attempt: usize,
        failed_cap: usize,
    ) {
        if epoch != self.growth_epoch {
            return;
        }
        let (page, _) = page_bounds();
        let new_ceiling = if failed_cap > self.chunk_bytes {
            align_down(
                reserved_at_attempt
                    .saturating_add(failed_cap)
                    .saturating_sub(1),
                page,
            )
        } else {
            reserved_at_attempt
        };
        self.growth_ceiling = Some(
            self.growth_ceiling
                .map_or(new_ceiling, |prev| prev.min(new_ceiling)),
        );
    }

    pub(super) fn reset_growth_ceiling(&mut self) {
        self.growth_ceiling = None;
        self.growth_epoch = self.growth_epoch.wrapping_add(1);
    }

    pub(super) const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub(super) const fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub(super) fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
        self.reset_growth_ceiling();
    }

    /// Allocate from already-reserved chunks without invoking any OS or GPU APIs.
    pub(super) fn try_alloc_existing(&mut self, nbytes: usize) -> Option<ChunkSpan> {
        self.try_alloc_existing_filtered(nbytes, false)
    }

    /// Allocate from already-reserved chunks that expose a verified mapped GPU device pointer.
    pub(super) fn try_alloc_existing_mapped(&mut self, nbytes: usize) -> Option<ChunkSpan> {
        self.try_alloc_existing_filtered(nbytes, true)
    }

    /// Whether at least one live chunk exposes a verified mapped GPU device pointer.
    pub(super) fn has_mapped_chunk(&self) -> bool {
        self.chunks
            .iter()
            .flatten()
            .any(|c| c.region.mapped_device_ptr().is_some())
    }

    fn try_alloc_existing_filtered(
        &mut self,
        nbytes: usize,
        require_mapped: bool,
    ) -> Option<ChunkSpan> {
        let aligned_len = checked_align_span(nbytes)?;
        if self.used_bytes.saturating_add(aligned_len) > self.max_bytes {
            return None;
        }
        for (idx, maybe_chunk) in self.chunks.iter_mut().enumerate() {
            if let Some(chunk) = maybe_chunk
                && (!require_mapped || chunk.region.mapped_device_ptr().is_some())
                && let Some(off) = chunk.alloc(aligned_len)
            {
                self.used_bytes += aligned_len;
                return Some(ChunkSpan {
                    chunk_idx: idx,
                    offset: off,
                    alloc_len: aligned_len,
                });
            }
        }
        None
    }

    /// Whether any existing chunk already has a contiguous free run of at least `aligned_len`.
    pub(super) fn has_free_run(&self, aligned_len: usize) -> bool {
        self.chunks
            .iter()
            .flatten()
            .any(|c| c.has_free_run(aligned_len))
    }

    /// Whether `try_alloc_existing` can currently succeed for `aligned_len` without eviction.
    pub(super) fn can_alloc_existing(&self, aligned_len: usize) -> bool {
        self.used_bytes.saturating_add(aligned_len) <= self.max_bytes
            && self.has_free_run(aligned_len)
    }

    /// Exact check whether freeing `extra_spans` inside `chunk_idx` yields a contiguous run
    /// of at least `aligned_len` bytes, returning the winning `[start, end)` range.
    pub(super) fn chunk_fit_run_after_freeing(
        &self,
        chunk_idx: usize,
        aligned_len: usize,
        extra_spans: &[ChunkSpan],
    ) -> Option<(usize, usize)> {
        self.chunks
            .get(chunk_idx)
            .and_then(Option::as_ref)
            .and_then(|c| c.fit_run_after_freeing(aligned_len, extra_spans))
    }

    /// Page-aligned minimum slab size for `aligned_len`, or `None` if it exceeds `isize::MAX`.
    pub(super) fn min_slab_bytes(aligned_len: usize) -> Option<usize> {
        let (page, max_len) = page_bounds();
        (aligned_len <= max_len).then(|| align_up(aligned_len, page))
    }

    /// Total reserved bytes currently held by already-empty (trimmable) chunks.
    pub(super) fn empty_chunks_bytes(&self) -> usize {
        self.chunks
            .iter()
            .flatten()
            .filter(|c| c.used_bytes == 0)
            .map(|c| c.region.len())
            .sum()
    }

    /// Total reserved bytes held by already-empty chunks strictly smaller than `max_cap`.
    pub(super) fn empty_chunks_bytes_smaller_than(&self, max_cap: usize) -> usize {
        self.chunks
            .iter()
            .flatten()
            .filter(|c| c.used_bytes == 0 && c.region.len() < max_cap)
            .map(|c| c.region.len())
            .sum()
    }

    /// Bytes reclaimed if freeing `freed_in_chunk` bytes empties `chunk_idx` (otherwise 0).
    pub(super) fn chunk_reclaim_if_emptied(
        &self,
        chunk_idx: usize,
        freed_in_chunk: usize,
    ) -> usize {
        self.chunks
            .get(chunk_idx)
            .and_then(Option::as_ref)
            .filter(|c| c.used_bytes > 0 && freed_in_chunk >= c.used_bytes)
            .map_or(0, |c| c.region.len())
    }

    /// Whether reclaiming `reclaimed_reserved` bytes leaves enough effective budget to allocate
    /// a fresh chunk large enough for `aligned_len`.
    pub(super) fn can_grow_after_reclaim(
        &self,
        aligned_len: usize,
        reclaimed_reserved: usize,
    ) -> bool {
        let eff_max = self.effective_max_bytes();
        let (page, max_len) = page_bounds();
        if aligned_len > max_len {
            return false;
        }
        let min_chunk = align_up(aligned_len, page);
        if min_chunk > eff_max {
            return false;
        }
        let new_reserved = self.reserved_bytes.saturating_sub(reclaimed_reserved);
        eff_max.saturating_sub(new_reserved) >= min_chunk
    }

    /// Simulate largest-first packing of `(aligned_size, count)` demand runs into existing
    /// chunks' reclaimable contiguous free runs, returning overflowing `(aligned_size, count)`
    /// runs (sorted descending by size) that can fit within `effective_max_bytes()` once slab
    /// headroom is available.
    pub(super) fn reserve_overflow(
        &self,
        demand: &[(usize, usize)],
        reclaimable_per_chunk: &HashMap<usize, Vec<ChunkSpan>>,
    ) -> Vec<(usize, usize)> {
        let eff_max = self.effective_max_bytes();
        let (page, max_len) = page_bounds();
        let mut bins: Vec<usize> = self
            .chunks
            .iter()
            .enumerate()
            .filter_map(|(idx, opt)| Some((idx, opt.as_ref()?)))
            .flat_map(|(idx, c)| {
                let extra = reclaimable_per_chunk
                    .get(&idx)
                    .map_or(&[][..], Vec::as_slice);
                c.coalesced_runs_after_freeing(extra, None)
                    .into_iter()
                    .map(|(start, end)| end - start)
            })
            .collect();

        let mut overflow: Vec<(usize, usize)> = Vec::new();
        for &(aligned, mut count) in demand {
            if aligned == 0 || count == 0 {
                continue;
            }
            for avail in &mut bins {
                if *avail >= aligned {
                    let take = (*avail / aligned).min(count);
                    *avail -= take * aligned;
                    count -= take;
                    if count == 0 {
                        break;
                    }
                }
            }
            if count > 0 && aligned <= max_len && align_up(aligned, page) <= eff_max {
                overflow.push((aligned, count));
            }
        }
        overflow
    }

    /// Current unreserved headroom below `effective_max_bytes()`.
    pub(super) fn current_headroom(&self) -> usize {
        self.effective_max_bytes()
            .saturating_sub(self.reserved_bytes)
    }

    /// Greedily pack descending `(aligned_size, count)` overflow runs into a finite list of
    /// fresh slab capacities bounded by `budget_bytes`, returning `(slab_caps, remaining_overflow)`.
    pub(super) fn pack_slab_caps_into_budget(
        &self,
        overflow: &[(usize, usize)],
        budget_bytes: usize,
    ) -> (Vec<usize>, Vec<(usize, usize)>) {
        let (page, max_len) = page_bounds();
        let mut avail_aligned = align_down(budget_bytes, page);
        let mut rem: Vec<(usize, usize)> = overflow.to_vec();
        let mut caps = Vec::new();

        while avail_aligned > 0 {
            let Some(first_idx) = rem
                .iter()
                .position(|&(sz, cnt)| cnt > 0 && align_up(sz, page) <= avail_aligned)
            else {
                break;
            };
            let first = rem[first_idx].0;
            rem[first_idx].1 -= 1;
            let first_aligned = align_up(first, page);
            let slab_limit = self.chunk_bytes.max(first_aligned).min(avail_aligned);
            let mut used = first;
            for (sz, cnt) in &mut rem {
                if *cnt == 0 {
                    continue;
                }
                let space = slab_limit.saturating_sub(used);
                if space >= *sz {
                    let take = (space / *sz).min(*cnt);
                    used += take * *sz;
                    *cnt -= take;
                }
            }
            let cap = align_up(used.min(max_len), page).min(avail_aligned);
            if cap < first_aligned {
                break;
            }
            caps.push(cap);
            avail_aligned = avail_aligned.saturating_sub(cap);
        }
        rem.retain(|&(_, cnt)| cnt > 0);
        (caps, rem)
    }

    /// Greedily pack descending `(aligned_size, count)` overflow runs into a finite list of
    /// fresh slab capacities bounded by current unreserved headroom.
    pub(super) fn pack_all_slab_caps(&self, overflow: &[(usize, usize)]) -> Vec<usize> {
        self.pack_slab_caps_into_budget(overflow, self.current_headroom())
            .0
    }

    /// Compute the capacity of a fresh chunk if `effective_max_bytes - reserved_bytes` fits `nbytes`.
    pub(super) fn planned_new_chunk_cap(&self, nbytes: usize) -> Option<usize> {
        let aligned_len = checked_align_span(nbytes)?;
        let eff_max = self.effective_max_bytes();
        let (page, max_len) = page_bounds();
        if aligned_len > max_len {
            return None;
        }
        let min_chunk = align_up(aligned_len, page);
        if min_chunk > eff_max {
            return None;
        }
        let remaining = eff_max.saturating_sub(self.reserved_bytes);
        if remaining < min_chunk {
            return None;
        }
        Some(align_down(
            self.chunk_bytes.max(min_chunk).min(remaining),
            page,
        ))
    }

    /// Install an externally allocated (and possibly pinned) chunk into this arena.
    ///
    /// Returns `Some(region)` if `max_bytes` shrank concurrently so the caller drops
    /// `region` (`host_unregister`) strictly outside `HostStore.cache`.
    pub(super) fn install_chunk(&mut self, region: AlignedRegion) -> Option<AlignedRegion> {
        let actual_cap = region.len();
        if self
            .reserved_bytes
            .checked_add(actual_cap)
            .is_none_or(|n| n > self.max_bytes)
        {
            return Some(region);
        }
        let chunk = Chunk::new(region);
        if let Some(empty_idx) = self.chunks.iter().position(Option::is_none) {
            self.chunks[empty_idx] = Some(chunk);
        } else {
            self.chunks.push(Some(chunk));
        }
        self.reserved_bytes += actual_cap;
        self.growth_epoch = self.growth_epoch.wrapping_add(1);
        None
    }

    /// Allocate a span in a pageable arena, creating a fresh OS-allocated chunk if needed.
    /// Never calls any GPU runtime API (`!self.pinned`).
    pub(super) fn try_alloc_pageable(&mut self, nbytes: usize) -> Result<Option<ChunkSpan>> {
        debug_assert!(!self.pinned);
        if let Some(span) = self.try_alloc_existing(nbytes) {
            return Ok(Some(span));
        }
        let Some(new_cap) = self.planned_new_chunk_cap(nbytes) else {
            return Ok(None);
        };
        let region = AlignedRegion::allocate(new_cap)?;
        let _ = self.install_chunk(region);
        Ok(self.try_alloc_existing(nbytes))
    }

    pub(super) fn free(&mut self, span: ChunkSpan) {
        if let Some(Some(chunk)) = self.chunks.get_mut(span.chunk_idx) {
            chunk.free(span.offset, span.alloc_len);
            self.used_bytes = self.used_bytes.saturating_sub(span.alloc_len);
        }
    }

    /// Detach empty chunks strictly smaller than `min_slab` (smallest-first) into `retired`
    /// until `current_headroom() >= target_headroom` or none remain.
    ///
    /// Restricting to chunks `< min_slab` guarantees we never discard a larger empty slab
    /// already reserved for a bigger weight in the same request.
    pub(super) fn trim_empty_chunks_below_to_headroom(
        &mut self,
        min_slab: usize,
        target_headroom: usize,
        retired: &mut Vec<AlignedRegion>,
    ) {
        let mut empties: Vec<(usize, usize)> = self
            .chunks
            .iter()
            .enumerate()
            .filter_map(|(idx, opt)| {
                let c = opt.as_ref()?;
                (c.used_bytes == 0 && c.region.len() < min_slab).then_some((c.region.len(), idx))
            })
            .collect();
        empties.sort_unstable();
        let mut trimmed_any = false;
        for (_, idx) in empties {
            if self.current_headroom() >= target_headroom {
                break;
            }
            if let Some(removed) = self.chunks[idx].take() {
                self.reserved_bytes = self.reserved_bytes.saturating_sub(removed.region.len());
                retired.push(removed.region);
                trimmed_any = true;
            }
        }
        if trimmed_any {
            self.growth_epoch = self.growth_epoch.wrapping_add(1);
        }
    }

    /// Detach empty chunks not needed to cover `demand` (or exceeding `effective_max_bytes()`)
    /// into `retired`, keeping the smallest sufficient subset of empty slabs.
    pub(super) fn trim_excess_empty_chunks(
        &mut self,
        demand: &[(usize, usize)],
        retired: &mut Vec<AlignedRegion>,
    ) {
        let eff_max = self.effective_max_bytes();
        if demand.is_empty() || eff_max == 0 {
            self.trim_empty_chunks(retired);
            return;
        }
        // First subtract whatever `demand` already fits inside non-empty chunks' free runs.
        let mut non_empty_runs: Vec<usize> = Vec::new();
        let mut kept_reserved = 0usize;
        let mut empties: Vec<(usize, usize)> = Vec::new();
        for (idx, opt) in self.chunks.iter().enumerate() {
            let Some(chunk) = opt else { continue };
            if chunk.used_bytes == 0 {
                empties.push((chunk.region.len(), idx));
            } else {
                kept_reserved = kept_reserved.saturating_add(chunk.region.len());
                non_empty_runs.extend(chunk.free_list.iter().map(|&(_, len)| len));
            }
        }
        let mut rem_demand: Vec<(usize, usize)> = demand.to_vec();
        for (aligned, count) in &mut rem_demand {
            if *aligned == 0 || *count == 0 {
                continue;
            }
            for avail in &mut non_empty_runs {
                if *avail >= *aligned && *count > 0 {
                    let take = (*avail / *aligned).min(*count);
                    *avail -= take * *aligned;
                    *count -= take;
                    if *count == 0 {
                        break;
                    }
                }
            }
        }
        // Keep smallest empty slabs that fit remaining demand without exceeding `eff_max`.
        empties.sort_unstable();
        let mut trimmed_any = false;
        for (len, idx) in empties {
            let fits_budget = kept_reserved.checked_add(len).is_some_and(|n| n <= eff_max);
            let mut took_any = false;
            if fits_budget {
                let mut avail = len;
                for (sz, cnt) in &mut rem_demand {
                    if *sz > 0 && *cnt > 0 && avail >= *sz {
                        let take = (avail / *sz).min(*cnt);
                        avail -= take * *sz;
                        *cnt -= take;
                        took_any = true;
                    }
                }
            }
            if took_any {
                kept_reserved += len;
            } else if let Some(removed) = self.chunks[idx].take() {
                self.reserved_bytes = self.reserved_bytes.saturating_sub(removed.region.len());
                retired.push(removed.region);
                trimmed_any = true;
            }
        }
        if trimmed_any {
            self.growth_epoch = self.growth_epoch.wrapping_add(1);
        }
    }

    /// Detach all empty chunks into `retired` so callers drop them (`host_unregister`)
    /// strictly outside `HostStore.cache`.
    pub(super) fn trim_empty_chunks(&mut self, retired: &mut Vec<AlignedRegion>) {
        let mut trimmed_any = false;
        for entry in &mut self.chunks {
            if let Some(chunk) = entry
                && chunk.used_bytes == 0
            {
                self.reserved_bytes = self.reserved_bytes.saturating_sub(chunk.region.len());
                if let Some(removed) = entry.take() {
                    retired.push(removed.region);
                    trimmed_any = true;
                }
            }
        }
        if trimmed_any {
            self.growth_epoch = self.growth_epoch.wrapping_add(1);
        }
    }

    pub(super) fn ptr(&self, span: ChunkSpan) -> *const u8 {
        self.chunks[span.chunk_idx]
            .as_ref()
            .expect("live chunk")
            .ptr_at(span.offset)
    }

    pub(super) fn mut_ptr(&mut self, span: ChunkSpan) -> *mut u8 {
        self.chunks[span.chunk_idx]
            .as_mut()
            .expect("live chunk")
            .mut_ptr_at(span.offset)
    }

    pub(super) fn mapped_device_ptr(&self, span: ChunkSpan) -> Option<u64> {
        self.chunks[span.chunk_idx]
            .as_ref()
            .expect("live chunk")
            .mapped_device_ptr_at(span.offset)
    }
}
