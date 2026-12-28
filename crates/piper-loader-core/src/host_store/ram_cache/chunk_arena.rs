//! Layer 1: Page-aligned chunked allocator backing `HostStore`'s pinned
//! and pageable host RAM arenas.

use std::collections::HashMap;

use super::ChunkRegion;
use crate::error::Result;
use crate::host_memory::{
    AlignedRegion, SPAN_ALIGNMENT, align_down, align_up, checked_align_span, get_os_page_bytes,
};

/// Effective OS allocation granularity (`>= SPAN_ALIGNMENT`) and max page-aligned allocation size.
#[inline]
fn get_page_limits() -> (usize, usize) {
    let page = get_os_page_bytes().max(SPAN_ALIGNMENT);
    (page, (isize::MAX as usize) - (page - 1))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ChunkSpan {
    chunk_index: usize,
    offset: usize,
    allocated_bytes: usize,
}

impl ChunkSpan {
    pub(super) const fn allocated_bytes(self) -> usize {
        self.allocated_bytes
    }

    pub(super) const fn chunk_index(self) -> usize {
        self.chunk_index
    }

    pub(super) const fn is_within(self, start: usize, end: usize) -> bool {
        self.offset >= start && self.offset + self.allocated_bytes <= end
    }
}

struct Chunk {
    region: ChunkRegion,
    free_list: Vec<(usize, usize)>, // sorted (offset, size_bytes)
    used_bytes: usize,
}

impl Chunk {
    fn new(region: ChunkRegion) -> Self {
        let capacity = region.size_bytes();
        Self {
            region,
            free_list: vec![(0, capacity)],
            used_bytes: 0,
        }
    }

    fn allocate(&mut self, aligned_bytes: usize) -> Option<usize> {
        for index in 0..self.free_list.len() {
            let (offset, available) = self.free_list[index];
            if available >= aligned_bytes {
                if available == aligned_bytes {
                    self.free_list.remove(index);
                } else {
                    self.free_list[index] = (offset + aligned_bytes, available - aligned_bytes);
                }
                self.used_bytes += aligned_bytes;
                return Some(offset);
            }
        }
        None
    }

    fn free(&mut self, offset: usize, aligned_bytes: usize) {
        self.used_bytes = self.used_bytes.saturating_sub(aligned_bytes);
        let position = self
            .free_list
            .partition_point(|&(free_offset, _)| free_offset < offset);
        self.free_list.insert(position, (offset, aligned_bytes));
        if position + 1 < self.free_list.len() {
            let (offset1, size1) = self.free_list[position];
            let (offset2, size2) = self.free_list[position + 1];
            if offset1 + size1 == offset2 {
                self.free_list[position] = (offset1, size1 + size2);
                self.free_list.remove(position + 1);
            }
        }
        if position > 0 {
            let (offset0, size0) = self.free_list[position - 1];
            let (offset1, size1) = self.free_list[position];
            if offset0 + size0 == offset1 {
                self.free_list[position - 1] = (offset0, size0 + size1);
                self.free_list.remove(position);
            }
        }
    }

    fn has_free_run(&self, aligned_bytes: usize) -> bool {
        self.free_list
            .iter()
            .any(|&(_, available)| available >= aligned_bytes)
    }

    /// Return coalesced contiguous free runs `[start, end)` after hypothetically releasing
    /// `extra_spans` (all disjoint live spans in this chunk).
    ///
    /// When `stop_at_bytes` is `Some(need)`, stops merging as soon as a run reaches `>= need`
    /// so eviction only claims the minimal complete spans forming the winning run.
    fn collect_coalesced_runs_after_freeing(
        &self,
        extra_spans: &[ChunkSpan],
        stop_at_bytes: Option<usize>,
    ) -> Vec<(usize, usize)> {
        if extra_spans.is_empty() {
            return self
                .free_list
                .iter()
                .map(|&(offset, size_bytes)| (offset, offset + size_bytes))
                .collect();
        }
        let mut runs: Vec<(usize, usize)> =
            Vec::with_capacity(self.free_list.len() + extra_spans.len());
        runs.extend_from_slice(&self.free_list);
        runs.extend(
            extra_spans
                .iter()
                .map(|span| (span.offset, span.allocated_bytes)),
        );
        runs.sort_unstable_by_key(|&(offset, _)| offset);
        let mut merged = Vec::with_capacity(runs.len());
        let (mut current_start, mut current_end) = (runs[0].0, runs[0].0 + runs[0].1);
        if stop_at_bytes.is_some_and(|need| current_end - current_start >= need) {
            merged.push((current_start, current_end));
            return merged;
        }
        for &(offset, size_bytes) in &runs[1..] {
            if offset <= current_end {
                current_end = current_end.max(offset + size_bytes);
            } else {
                merged.push((current_start, current_end));
                current_start = offset;
                current_end = offset + size_bytes;
            }
            if stop_at_bytes.is_some_and(|need| current_end - current_start >= need) {
                merged.push((current_start, current_end));
                return merged;
            }
        }
        merged.push((current_start, current_end));
        merged
    }

    /// Exact check whether freeing `extra_spans` (all disjoint live spans in this chunk)
    /// produces a contiguous coalesced free run `>= aligned_bytes`, returning the winning
    /// `[start, end)` byte range so callers only evict spans contributing to that run.
    fn fit_run_after_freeing(
        &self,
        aligned_bytes: usize,
        extra_spans: &[ChunkSpan],
    ) -> Option<(usize, usize)> {
        if self.region.size_bytes() < aligned_bytes {
            return None;
        }
        if let Some(&(offset, size_bytes)) = self
            .free_list
            .iter()
            .find(|&&(_, size_bytes)| size_bytes >= aligned_bytes)
        {
            return Some((offset, offset + size_bytes));
        }
        if extra_spans.is_empty() {
            return None;
        }
        self.collect_coalesced_runs_after_freeing(extra_spans, Some(aligned_bytes))
            .into_iter()
            .find(|&(start, end)| end - start >= aligned_bytes)
    }

    fn get_pointer_at(&self, offset: usize) -> *const u8 {
        debug_assert!(offset <= self.region.size_bytes());
        // SAFETY: All `ChunkSpan` offsets are allocated within `[0, self.region.size_bytes())`.
        unsafe { self.region.get_pointer().add(offset) }
    }

    fn get_mut_pointer_at(&mut self, offset: usize) -> *mut u8 {
        debug_assert!(offset <= self.region.size_bytes());
        // SAFETY: All `ChunkSpan` offsets are allocated within `[0, self.region.size_bytes())`.
        unsafe { self.region.get_mut_pointer().add(offset) }
    }

    fn get_mapped_device_pointer_at(&self, offset: usize) -> Option<u64> {
        debug_assert!(offset <= self.region.size_bytes());
        self.region
            .mapped_device_pointer()
            .and_then(|base| base.checked_add(offset as u64))
    }
}

pub(super) struct ChunkArena {
    pinned: bool,
    max_bytes: usize,
    /// Latched driver pinned-memory ceiling after an `allocate_pinned_host` failure (e.g., Linux
    /// AMD ROCm 50% TTM/GTT limit), cleared on `set_max_bytes` / `reset_growth_ceiling`.
    growth_ceiling: Option<usize>,
    /// Monotonic epoch bumped on budget/reset/trim/install mutations so a stale
    /// `record_allocation_failed` from a racing thread cannot clobber a newer reset or smaller
    /// ceiling.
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

    pub(super) const fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    pub(super) fn effective_max_bytes(&self) -> usize {
        self.growth_ceiling
            .map_or(self.max_bytes, |ceiling| self.max_bytes.min(ceiling))
    }

    pub(super) const fn growth_epoch(&self) -> u64 {
        self.growth_epoch
    }

    pub(super) fn can_allocate_bounce(&self) -> bool {
        self.max_bytes > 0
            && self
                .growth_ceiling
                .is_none_or(|ceiling| self.reserved_bytes < ceiling)
    }

    /// Record a failed pinned chunk allocation of `failed_capacity` bytes started at
    /// `(epoch, reserved_at_attempt)`.
    ///
    /// Ignores stale failures whose `epoch` no longer matches (e.g., a concurrent `clear_idle()`
    /// or `set_budgets()` ran while `allocate_pinned_host` was failing). For normal `<= chunk_bytes`
    /// chunks, latches at `reserved_at_attempt` to stop doomed retries immediately; for oversized
    /// `> chunk_bytes` chunks, latches strictly below `reserved_at_attempt + failed_capacity` so
    /// smaller chunks continue to work.
    pub(super) fn record_allocation_failed(
        &mut self,
        epoch: u64,
        reserved_at_attempt: usize,
        failed_capacity: usize,
    ) {
        if epoch != self.growth_epoch {
            return;
        }
        let (page, _) = get_page_limits();
        let new_ceiling = if failed_capacity > self.chunk_bytes {
            align_down(
                reserved_at_attempt
                    .saturating_add(failed_capacity)
                    .saturating_sub(1),
                page,
            )
        } else {
            reserved_at_attempt
        };
        self.growth_ceiling = Some(
            self.growth_ceiling
                .map_or(new_ceiling, |previous| previous.min(new_ceiling)),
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
    pub(super) fn try_allocate_existing(&mut self, nbytes: usize) -> Option<ChunkSpan> {
        self.try_allocate_existing_filtered(nbytes, false)
    }

    /// Allocate from already-reserved chunks that expose a verified mapped GPU device pointer.
    pub(super) fn try_allocate_existing_mapped(&mut self, nbytes: usize) -> Option<ChunkSpan> {
        self.try_allocate_existing_filtered(nbytes, true)
    }

    /// Whether at least one live chunk exposes a verified mapped GPU device pointer.
    pub(super) fn has_mapped_chunk(&self) -> bool {
        self.chunks
            .iter()
            .flatten()
            .any(|chunk| chunk.region.mapped_device_pointer().is_some())
    }

    fn try_allocate_existing_filtered(
        &mut self,
        nbytes: usize,
        require_mapped: bool,
    ) -> Option<ChunkSpan> {
        let aligned_bytes = checked_align_span(nbytes)?;
        if self.used_bytes.saturating_add(aligned_bytes) > self.max_bytes {
            return None;
        }
        for (index, maybe_chunk) in self.chunks.iter_mut().enumerate() {
            if let Some(chunk) = maybe_chunk
                && (!require_mapped || chunk.region.mapped_device_pointer().is_some())
                && let Some(offset) = chunk.allocate(aligned_bytes)
            {
                self.used_bytes += aligned_bytes;
                return Some(ChunkSpan {
                    chunk_index: index,
                    offset,
                    allocated_bytes: aligned_bytes,
                });
            }
        }
        None
    }

    /// Whether any existing chunk already has a contiguous free run of at least `aligned_bytes`.
    pub(super) fn has_free_run(&self, aligned_bytes: usize) -> bool {
        self.chunks
            .iter()
            .flatten()
            .any(|chunk| chunk.has_free_run(aligned_bytes))
    }

    /// Whether `try_allocate_existing` can currently succeed for `aligned_bytes` without eviction.
    pub(super) fn can_allocate_existing(&self, aligned_bytes: usize) -> bool {
        self.used_bytes.saturating_add(aligned_bytes) <= self.max_bytes
            && self.has_free_run(aligned_bytes)
    }

    /// Exact check whether freeing `extra_spans` inside `chunk_index` yields a contiguous run
    /// of at least `aligned_bytes` bytes, returning the winning `[start, end)` range.
    pub(super) fn probe_chunk_fit_run_after_freeing(
        &self,
        chunk_index: usize,
        aligned_bytes: usize,
        extra_spans: &[ChunkSpan],
    ) -> Option<(usize, usize)> {
        self.chunks
            .get(chunk_index)
            .and_then(Option::as_ref)
            .and_then(|chunk| chunk.fit_run_after_freeing(aligned_bytes, extra_spans))
    }

    /// Page-aligned minimum chunk size for `aligned_bytes`, or `None` if it exceeds `isize::MAX`.
    pub(super) fn compute_min_chunk_bytes(aligned_bytes: usize) -> Option<usize> {
        let (page, max_bytes) = get_page_limits();
        (aligned_bytes <= max_bytes).then(|| align_up(aligned_bytes, page))
    }

    /// Total reserved bytes currently held by already-empty (trimmable) chunks.
    pub(super) fn empty_chunks_bytes(&self) -> usize {
        self.chunks
            .iter()
            .flatten()
            .filter(|chunk| chunk.used_bytes == 0)
            .map(|chunk| chunk.region.size_bytes())
            .sum()
    }

    /// Total reserved bytes held by already-empty chunks strictly smaller than `max_capacity`.
    pub(super) fn compute_empty_chunks_bytes_below(&self, max_capacity: usize) -> usize {
        self.chunks
            .iter()
            .flatten()
            .filter(|chunk| chunk.used_bytes == 0 && chunk.region.size_bytes() < max_capacity)
            .map(|chunk| chunk.region.size_bytes())
            .sum()
    }

    /// Bytes reclaimed if freeing `freed_in_chunk` bytes empties `chunk_index` (otherwise 0).
    pub(super) fn compute_reclaim_bytes_if_emptied(
        &self,
        chunk_index: usize,
        freed_in_chunk: usize,
    ) -> usize {
        self.chunks
            .get(chunk_index)
            .and_then(Option::as_ref)
            .filter(|chunk| chunk.used_bytes > 0 && freed_in_chunk >= chunk.used_bytes)
            .map_or(0, |chunk| chunk.region.size_bytes())
    }

    /// Whether reclaiming `reclaimed_reserved` bytes leaves enough effective budget to allocate
    /// a fresh chunk large enough for `aligned_bytes`.
    pub(super) fn can_grow_after_reclaim(
        &self,
        aligned_bytes: usize,
        reclaimed_reserved: usize,
    ) -> bool {
        let effective_max = self.effective_max_bytes();
        let (page, max_bytes) = get_page_limits();
        if aligned_bytes > max_bytes {
            return false;
        }
        let min_chunk = align_up(aligned_bytes, page);
        if min_chunk > effective_max {
            return false;
        }
        let new_reserved = self.reserved_bytes.saturating_sub(reclaimed_reserved);
        effective_max.saturating_sub(new_reserved) >= min_chunk
    }

    /// Simulate largest-first packing of `(aligned_size, num_entries)` demand runs into existing
    /// chunks' reclaimable contiguous free runs, returning overflowing `(aligned_size, num_entries)`
    /// runs (sorted descending by size) that can fit within `effective_max_bytes()` once chunk
    /// headroom is available.
    pub(super) fn plan_reserve_overflow(
        &self,
        demand: &[(usize, usize)],
        reclaimable_per_chunk: &HashMap<usize, Vec<ChunkSpan>>,
    ) -> Vec<(usize, usize)> {
        let effective_max = self.effective_max_bytes();
        let (page, max_bytes) = get_page_limits();
        let mut bins: Vec<usize> = self
            .chunks
            .iter()
            .enumerate()
            .filter_map(|(index, maybe_chunk)| Some((index, maybe_chunk.as_ref()?)))
            .flat_map(|(index, chunk)| {
                let extra = reclaimable_per_chunk
                    .get(&index)
                    .map_or(&[][..], Vec::as_slice);
                chunk
                    .collect_coalesced_runs_after_freeing(extra, None)
                    .into_iter()
                    .map(|(start, end)| end - start)
            })
            .collect();

        let mut overflow: Vec<(usize, usize)> = Vec::new();
        for &(aligned, mut remaining_entries) in demand {
            if aligned == 0 || remaining_entries == 0 {
                continue;
            }
            for available in &mut bins {
                if *available >= aligned {
                    let take = (*available / aligned).min(remaining_entries);
                    *available -= take * aligned;
                    remaining_entries -= take;
                    if remaining_entries == 0 {
                        break;
                    }
                }
            }
            if remaining_entries > 0
                && aligned <= max_bytes
                && align_up(aligned, page) <= effective_max
            {
                overflow.push((aligned, remaining_entries));
            }
        }
        overflow
    }

    /// Current unreserved headroom below `effective_max_bytes()`.
    pub(super) fn current_headroom(&self) -> usize {
        self.effective_max_bytes()
            .saturating_sub(self.reserved_bytes)
    }

    /// Greedily pack descending `(aligned_size, num_entries)` overflow runs into a finite list of
    /// fresh chunk capacities bounded by `budget_bytes`, returning
    /// `(chunk_capacities, remaining_overflow)`.
    pub(super) fn pack_chunk_capacities_into_budget(
        &self,
        overflow: &[(usize, usize)],
        budget_bytes: usize,
    ) -> (Vec<usize>, Vec<(usize, usize)>) {
        let (page, max_bytes) = get_page_limits();
        let mut available_aligned = align_down(budget_bytes, page);
        let mut remaining: Vec<(usize, usize)> = overflow.to_vec();
        let mut capacities = Vec::new();

        while available_aligned > 0 {
            let Some(first_index) = remaining.iter().position(|&(size, num_entries)| {
                num_entries > 0 && align_up(size, page) <= available_aligned
            }) else {
                break;
            };
            let first = remaining[first_index].0;
            remaining[first_index].1 -= 1;
            let first_aligned = align_up(first, page);
            let slab_limit = self.chunk_bytes.max(first_aligned).min(available_aligned);
            let mut used = first;
            for (size, num_entries) in &mut remaining {
                if *num_entries == 0 {
                    continue;
                }
                let space = slab_limit.saturating_sub(used);
                if space >= *size {
                    let take = (space / *size).min(*num_entries);
                    used += take * *size;
                    *num_entries -= take;
                }
            }
            let capacity = align_up(used.min(max_bytes), page).min(available_aligned);
            if capacity < first_aligned {
                break;
            }
            capacities.push(capacity);
            available_aligned = available_aligned.saturating_sub(capacity);
        }
        remaining.retain(|&(_, num_entries)| num_entries > 0);
        (capacities, remaining)
    }

    /// Greedily pack descending `(aligned_size, num_entries)` overflow runs into a finite list of
    /// fresh chunk capacities bounded by current unreserved headroom.
    pub(super) fn pack_all_chunk_capacities(&self, overflow: &[(usize, usize)]) -> Vec<usize> {
        self.pack_chunk_capacities_into_budget(overflow, self.current_headroom())
            .0
    }

    /// Compute the capacity of a fresh chunk if `effective_max_bytes - reserved_bytes` fits `nbytes`.
    pub(super) fn plan_new_chunk_capacity(&self, nbytes: usize) -> Option<usize> {
        let aligned_bytes = checked_align_span(nbytes)?;
        let effective_max = self.effective_max_bytes();
        let (page, max_bytes) = get_page_limits();
        if aligned_bytes > max_bytes {
            return None;
        }
        let min_chunk = align_up(aligned_bytes, page);
        if min_chunk > effective_max {
            return None;
        }
        let remaining = effective_max.saturating_sub(self.reserved_bytes);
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
    /// `region` strictly outside `HostStore.cache`.
    pub(super) fn install_chunk(&mut self, region: ChunkRegion) -> Option<ChunkRegion> {
        debug_assert_eq!(self.pinned, matches!(region, ChunkRegion::Pinned(_)));
        let actual_capacity = region.size_bytes();
        if self
            .reserved_bytes
            .checked_add(actual_capacity)
            .is_none_or(|total| total > self.max_bytes)
        {
            return Some(region);
        }
        let chunk = Chunk::new(region);
        if let Some(empty_index) = self.chunks.iter().position(Option::is_none) {
            self.chunks[empty_index] = Some(chunk);
        } else {
            self.chunks.push(Some(chunk));
        }
        self.reserved_bytes += actual_capacity;
        self.growth_epoch = self.growth_epoch.wrapping_add(1);
        None
    }

    /// Allocate a span in a pageable arena, creating a fresh OS-allocated chunk if needed.
    /// Never calls any GPU runtime API (`!self.pinned`).
    pub(super) fn try_allocate_pageable(&mut self, nbytes: usize) -> Result<Option<ChunkSpan>> {
        debug_assert!(!self.pinned);
        if let Some(span) = self.try_allocate_existing(nbytes) {
            return Ok(Some(span));
        }
        let Some(new_capacity) = self.plan_new_chunk_capacity(nbytes) else {
            return Ok(None);
        };
        let region = AlignedRegion::allocate(new_capacity)?;
        let _ = self.install_chunk(ChunkRegion::Pageable(region));
        Ok(self.try_allocate_existing(nbytes))
    }

    pub(super) fn free(&mut self, span: ChunkSpan) {
        if let Some(Some(chunk)) = self.chunks.get_mut(span.chunk_index) {
            chunk.free(span.offset, span.allocated_bytes);
            self.used_bytes = self.used_bytes.saturating_sub(span.allocated_bytes);
        }
    }

    /// Detach empty chunks strictly smaller than `min_chunk` (smallest-first) into `retired`
    /// until `current_headroom() >= target_headroom` or none remain.
    ///
    /// Restricting to chunks `< min_chunk` guarantees we never discard a larger empty chunk
    /// already reserved for a bigger weight in the same request.
    pub(super) fn trim_empty_chunks_below_to_headroom(
        &mut self,
        min_chunk: usize,
        target_headroom: usize,
        retired: &mut Vec<ChunkRegion>,
    ) {
        let mut empties: Vec<(usize, usize)> = self
            .chunks
            .iter()
            .enumerate()
            .filter_map(|(index, maybe_chunk)| {
                let chunk = maybe_chunk.as_ref()?;
                (chunk.used_bytes == 0 && chunk.region.size_bytes() < min_chunk)
                    .then_some((chunk.region.size_bytes(), index))
            })
            .collect();
        empties.sort_unstable();
        let mut trimmed_any = false;
        for (_, index) in empties {
            if self.current_headroom() >= target_headroom {
                break;
            }
            if let Some(removed) = self.chunks[index].take() {
                self.reserved_bytes = self
                    .reserved_bytes
                    .saturating_sub(removed.region.size_bytes());
                retired.push(removed.region);
                trimmed_any = true;
            }
        }
        if trimmed_any {
            self.growth_epoch = self.growth_epoch.wrapping_add(1);
        }
    }

    /// Detach empty chunks not needed to cover `demand` (or exceeding `effective_max_bytes()`)
    /// into `retired`, keeping the smallest sufficient subset of empty chunks.
    pub(super) fn trim_excess_empty_chunks(
        &mut self,
        demand: &[(usize, usize)],
        retired: &mut Vec<ChunkRegion>,
    ) {
        let effective_max = self.effective_max_bytes();
        if demand.is_empty() || effective_max == 0 {
            self.trim_empty_chunks(retired);
            return;
        }
        // First subtract whatever `demand` already fits inside non-empty chunks' free runs.
        let mut non_empty_runs: Vec<usize> = Vec::new();
        let mut kept_reserved = 0usize;
        let mut empties: Vec<(usize, usize)> = Vec::new();
        for (index, maybe_chunk) in self.chunks.iter().enumerate() {
            let Some(chunk) = maybe_chunk else { continue };
            if chunk.used_bytes == 0 {
                empties.push((chunk.region.size_bytes(), index));
            } else {
                kept_reserved = kept_reserved.saturating_add(chunk.region.size_bytes());
                non_empty_runs.extend(chunk.free_list.iter().map(|&(_, size_bytes)| size_bytes));
            }
        }
        let mut remaining_demand: Vec<(usize, usize)> = demand.to_vec();
        for (aligned, num_entries) in &mut remaining_demand {
            if *aligned == 0 || *num_entries == 0 {
                continue;
            }
            for available in &mut non_empty_runs {
                if *available >= *aligned && *num_entries > 0 {
                    let take = (*available / *aligned).min(*num_entries);
                    *available -= take * *aligned;
                    *num_entries -= take;
                    if *num_entries == 0 {
                        break;
                    }
                }
            }
        }
        // Keep smallest empty chunks that fit remaining demand without exceeding `effective_max`.
        empties.sort_unstable();
        let mut trimmed_any = false;
        for (size_bytes, index) in empties {
            let fits_budget = kept_reserved
                .checked_add(size_bytes)
                .is_some_and(|total| total <= effective_max);
            let mut took_any = false;
            if fits_budget {
                let mut available = size_bytes;
                for (size, num_entries) in &mut remaining_demand {
                    if *size > 0 && *num_entries > 0 && available >= *size {
                        let take = (available / *size).min(*num_entries);
                        available -= take * *size;
                        *num_entries -= take;
                        took_any = true;
                    }
                }
            }
            if took_any {
                kept_reserved += size_bytes;
            } else if let Some(removed) = self.chunks[index].take() {
                self.reserved_bytes = self
                    .reserved_bytes
                    .saturating_sub(removed.region.size_bytes());
                retired.push(removed.region);
                trimmed_any = true;
            }
        }
        if trimmed_any {
            self.growth_epoch = self.growth_epoch.wrapping_add(1);
        }
    }

    /// Detach all empty chunks into `retired` so callers drop them strictly outside
    /// `HostStore.cache`.
    pub(super) fn trim_empty_chunks(&mut self, retired: &mut Vec<ChunkRegion>) {
        let mut trimmed_any = false;
        for entry in &mut self.chunks {
            if let Some(chunk) = entry
                && chunk.used_bytes == 0
            {
                self.reserved_bytes = self
                    .reserved_bytes
                    .saturating_sub(chunk.region.size_bytes());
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

    pub(super) fn get_pointer(&self, span: ChunkSpan) -> *const u8 {
        self.chunks[span.chunk_index]
            .as_ref()
            .expect("live chunk")
            .get_pointer_at(span.offset)
    }

    pub(super) fn get_mut_pointer(&mut self, span: ChunkSpan) -> *mut u8 {
        self.chunks[span.chunk_index]
            .as_mut()
            .expect("live chunk")
            .get_mut_pointer_at(span.offset)
    }

    pub(super) fn get_mapped_device_pointer(&self, span: ChunkSpan) -> Option<u64> {
        self.chunks[span.chunk_index]
            .as_ref()
            .expect("live chunk")
            .get_mapped_device_pointer_at(span.offset)
    }
}
