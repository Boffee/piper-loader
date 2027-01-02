//! Low-level GPU-pinned chunk storage (`StateChunk`), location table (`StateMapInner`),
//! exact-sized pageable map, and O(`capacity`) pinned chunk compaction owned privately by
//! [`super::HostStateMap`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::PinnedHostRegion;
use crate::host_memory::{SPAN_ALIGNMENT, align_down, get_os_page_bytes};

const EMPTY_CHUNK: u32 = u32::MAX;
const PAGEABLE_CHUNK: u32 = u32::MAX - 1;
const EMPTY_OWNER: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct SlotLocation {
    pub(super) chunk_index: u32,
    pub(super) slot_index: u32,
}

impl SlotLocation {
    pub(super) const EMPTY: Self = Self {
        chunk_index: EMPTY_CHUNK,
        slot_index: 0,
    };
    pub(super) const PAGEABLE: Self = Self {
        chunk_index: PAGEABLE_CHUNK,
        slot_index: 0,
    };

    #[inline]
    pub(super) const fn is_empty(self) -> bool {
        self.chunk_index == EMPTY_CHUNK
    }

    #[inline]
    pub(super) const fn is_pageable(self) -> bool {
        self.chunk_index == PAGEABLE_CHUNK
    }
}

/// Allocate an exact-sized `Arc<[u8]>` initialized from `src[..entry_bytes]`.
///
/// # Safety
/// `src` must point to `entry_bytes` valid readable bytes.
pub(super) unsafe fn allocate_pageable_copy(
    src: *const u8,
    entry_bytes: usize,
) -> Result<Arc<[u8]>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(entry_bytes).map_err(|_| {
        LoaderError::Capacity(format!(
            "StateCache pageable host allocation failed ({entry_bytes}B)"
        ))
    })?;
    // SAFETY: `try_reserve_exact` reserved `entry_bytes`; caller guarantees readable `src`.
    unsafe {
        std::ptr::copy_nonoverlapping(src, buffer.as_mut_ptr(), entry_bytes);
        buffer.set_len(entry_bytes);
    }
    Ok(Arc::from(buffer))
}

/// Fixed-capacity GPU-pinned chunk using bump allocation (`next_fresh`), LIFO recycle list
/// (`freed`), reverse `slot_owners` table for O(`capacity`) compaction, and explicit
/// `in_flight_writes` / `active_leases` conservation tracking.
pub(super) struct StateChunk {
    pub(super) id: u64,
    memory: Option<PinnedHostRegion>,
    pub(super) capacity: u32,
    next_fresh: u32,
    freed: Vec<u32>,
    pending_frees: Vec<u32>,
    /// Reverse map `slot_index -> entry_id` (`EMPTY_OWNER` when free, pending-free, or in-flight).
    pub(super) slot_owners: Box<[u32]>,
    pub(super) live_count: u32,
    pub(super) in_flight_writes: u32,
    pub(super) active_leases: u32,
}

impl StateChunk {
    pub(super) fn new(memory: PinnedHostRegion, entry_bytes: usize, max_entries: usize) -> Self {
        let capacity = (memory.size_bytes() / entry_bytes).min(max_entries);
        debug_assert!(capacity > 0 && capacity <= u32::MAX as usize);
        let chunk = Self {
            id: 0,
            memory: Some(memory),
            capacity: capacity as u32,
            next_fresh: 0,
            freed: Vec::new(),
            pending_frees: Vec::new(),
            slot_owners: vec![EMPTY_OWNER; capacity].into_boxed_slice(),
            live_count: 0,
            in_flight_writes: 0,
            active_leases: 0,
        };
        chunk.validate_conservation();
        chunk
    }

    #[inline]
    pub(super) fn validate_conservation(&self) {
        debug_assert_eq!(
            self.live_count as usize
                + self.free_count()
                + self.pending_frees.len()
                + self.in_flight_writes as usize,
            self.capacity as usize,
            "StateChunk slot conservation violated: live={}, free={}, pending={}, in_flight={}, capacity={}",
            self.live_count,
            self.free_count(),
            self.pending_frees.len(),
            self.in_flight_writes,
            self.capacity,
        );
    }

    #[inline]
    pub(super) fn get_pointer(&self) -> *const u8 {
        self.memory.as_ref().expect("live StateChunk").as_pointer()
    }

    #[inline]
    fn get_mut_pointer(&mut self) -> *mut u8 {
        self.memory
            .as_mut()
            .expect("live StateChunk")
            .as_mut_pointer()
    }

    #[inline]
    pub(super) fn mapped_device_pointer(&self) -> Option<u64> {
        self.memory
            .as_ref()
            .expect("live StateChunk")
            .mapped_device_pointer()
    }

    #[inline]
    pub(super) fn allocated_bytes(&self) -> usize {
        self.memory.as_ref().expect("live StateChunk").size_bytes()
    }

    #[inline]
    pub(super) fn free_count(&self) -> usize {
        (self.capacity - self.next_fresh) as usize + self.freed.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_writes(&self) -> usize {
        self.in_flight_writes as usize
    }

    #[inline]
    pub(super) fn is_idle(&self) -> bool {
        self.active_leases == 0 && self.in_flight_writes == 0 && self.pending_frees.is_empty()
    }

    #[inline]
    fn is_empty_and_idle(&self) -> bool {
        self.live_count == 0 && self.is_idle()
    }

    #[inline]
    pub(super) fn acquire_lease(&mut self) {
        self.active_leases = self
            .active_leases
            .checked_add(1)
            .expect("StateChunk active_leases overflow");
    }

    #[inline]
    pub(super) fn release_lease(&mut self) {
        self.active_leases = self.active_leases.saturating_sub(1);
        if self.active_leases == 0 && !self.pending_frees.is_empty() {
            for slot_index in std::mem::take(&mut self.pending_frees) {
                self.push_free(slot_index);
            }
        }
        self.validate_conservation();
    }

    #[inline]
    pub(super) fn pop_free_for_write(&mut self) -> Option<u32> {
        let slot = self.freed.pop().or_else(|| {
            (self.next_fresh < self.capacity).then(|| {
                let slot = self.next_fresh;
                self.next_fresh += 1;
                slot
            })
        })?;
        debug_assert_eq!(self.slot_owners[slot as usize], EMPTY_OWNER);
        self.in_flight_writes += 1;
        self.validate_conservation();
        Some(slot)
    }

    #[inline]
    pub(super) fn commit_in_flight_write(&mut self, slot_index: u32, entry_id: u32) {
        debug_assert!(self.in_flight_writes > 0);
        debug_assert_eq!(self.slot_owners[slot_index as usize], EMPTY_OWNER);
        self.in_flight_writes -= 1;
        self.live_count += 1;
        self.slot_owners[slot_index as usize] = entry_id;
        self.validate_conservation();
    }

    #[inline]
    pub(super) fn abort_in_flight_write(&mut self, slot_index: u32) {
        debug_assert!(self.in_flight_writes > 0);
        debug_assert_eq!(self.slot_owners[slot_index as usize], EMPTY_OWNER);
        self.in_flight_writes -= 1;
        self.push_free(slot_index);
        self.validate_conservation();
    }

    #[inline]
    fn push_free(&mut self, slot_index: u32) {
        if slot_index + 1 == self.next_fresh {
            self.next_fresh -= 1;
        } else {
            self.freed.push(slot_index);
        }
    }

    /// Release a previously live slot, deferring recycle while `active_leases > 0`.
    #[inline]
    fn remove_live_slot(&mut self, slot_index: u32, expected_owner: u32) {
        debug_assert_eq!(self.slot_owners[slot_index as usize], expected_owner);
        self.slot_owners[slot_index as usize] = EMPTY_OWNER;
        self.live_count = self.live_count.saturating_sub(1);
        if self.active_leases == 0 {
            self.push_free(slot_index);
        } else {
            self.pending_frees.push(slot_index);
        }
        self.validate_conservation();
    }

    pub(super) fn reset_slots(&mut self) {
        debug_assert!(self.is_idle());
        self.next_fresh = 0;
        self.freed.clear();
        self.pending_frees.clear();
        self.slot_owners.fill(EMPTY_OWNER);
        self.live_count = 0;
        self.in_flight_writes = 0;
        self.validate_conservation();
    }
}

impl Drop for StateChunk {
    fn drop(&mut self) {
        if (self.active_leases > 0 || self.in_flight_writes > 0)
            && let Some(memory) = self.memory.take()
        {
            // Tier-1 leak-over-UAF: a GPU exchange holding pointers into this chunk never
            // confirmed quiescence; leak the backing pinned allocation forever.
            std::mem::forget(memory);
        }
    }
}

pub(super) struct StateMapInner {
    pub(super) locations: Vec<SlotLocation>,
    pub(super) chunks: Vec<Option<StateChunk>>,
    pub(super) pageable: HashMap<usize, Arc<[u8]>>,
    next_chunk_id: u64,
    pub(super) clear_epoch: u64,
    pub(super) live_entries: usize,
    pub(super) reserved_entries: usize,
    pub(super) pinned_allocated_bytes: usize,
}

impl StateMapInner {
    pub(super) fn new(max_entries: usize) -> Self {
        Self {
            locations: vec![SlotLocation::EMPTY; max_entries],
            chunks: Vec::new(),
            pageable: HashMap::new(),
            next_chunk_id: 1,
            clear_epoch: 0,
            live_entries: 0,
            reserved_entries: 0,
            pinned_allocated_bytes: 0,
        }
    }

    pub(super) fn insert_chunk(&mut self, mut chunk: StateChunk) -> u32 {
        chunk.id = self.next_chunk_id;
        self.next_chunk_id += 1;
        self.pinned_allocated_bytes += chunk.allocated_bytes();
        if let Some(pos) = self.chunks.iter().position(Option::is_none) {
            self.chunks[pos] = Some(chunk);
            pos as u32
        } else {
            let index = self.chunks.len() as u32;
            debug_assert!(index < PAGEABLE_CHUNK);
            self.chunks.push(Some(chunk));
            index
        }
    }

    #[inline]
    pub(super) fn get_chunk_mut_matching(
        &mut self,
        chunk_index: u32,
        chunk_id: u64,
    ) -> Option<&mut StateChunk> {
        self.chunks
            .get_mut(chunk_index as usize)
            .and_then(Option::as_mut)
            .filter(|chunk| chunk.id == chunk_id)
    }

    pub(super) fn take_chunk(&mut self, chunk_index: usize) -> Option<StateChunk> {
        let chunk = self.chunks.get_mut(chunk_index)?.take()?;
        self.pinned_allocated_bytes = self
            .pinned_allocated_bytes
            .saturating_sub(chunk.allocated_bytes());
        Some(chunk)
    }

    pub(super) fn trim_trailing_none(&mut self) {
        while self.chunks.last().is_some_and(Option::is_none) {
            self.chunks.pop();
        }
    }

    /// Remove `entry_index` if live, releasing its pinned slot or pageable buffer.
    pub(super) fn remove_entry(&mut self, entry_index: usize) -> bool {
        let Some(slot_ref) = self.locations.get_mut(entry_index) else {
            return false;
        };
        if slot_ref.is_empty() {
            return false;
        }
        let loc = *slot_ref;
        *slot_ref = SlotLocation::EMPTY;
        self.live_entries = self.live_entries.saturating_sub(1);
        if loc.is_pageable() {
            self.pageable.remove(&entry_index);
        } else if let Some(chunk) = self.chunks[loc.chunk_index as usize].as_mut() {
            chunk.remove_live_slot(loc.slot_index, entry_index as u32);
        }
        true
    }

    /// Remove `entry_index` only if it still resides at `(location, chunk_id)` (or `PAGEABLE`
    /// within the same `clear_epoch`), ABA-safe against concurrent `clear()` + reuse.
    pub(super) fn remove_entry_if_matching(
        &mut self,
        entry_index: usize,
        location: SlotLocation,
        chunk_id: u64,
        staged_epoch: u64,
    ) -> bool {
        if self.locations.get(entry_index).copied() != Some(location) {
            return false;
        }
        if location.is_pageable() {
            if self.clear_epoch != staged_epoch {
                return false;
            }
        } else if self
            .get_chunk_mut_matching(location.chunk_index, chunk_id)
            .is_none()
        {
            return false;
        }
        self.remove_entry(entry_index)
    }

    /// Commit an in-flight pinned write slot for `entry_index` iff its chunk still matches
    /// `chunk_id` (ABA-safe against concurrent `clear()` + chunk slot reuse).
    pub(super) fn commit_slot_if_live(
        &mut self,
        entry_index: usize,
        location: SlotLocation,
        chunk_id: u64,
    ) -> bool {
        if self
            .get_chunk_mut_matching(location.chunk_index, chunk_id)
            .is_none()
        {
            return false;
        }
        self.remove_entry(entry_index);
        let chunk = self.chunks[location.chunk_index as usize]
            .as_mut()
            .expect("verified live matching chunk");
        chunk.commit_in_flight_write(location.slot_index, entry_index as u32);
        self.locations[entry_index] = location;
        self.live_entries += 1;
        true
    }

    /// Copy `entry_bytes` from `src` into a popped slot of idle pinned `dst_idx` and commit.
    ///
    /// # Safety
    /// `src` must point to `entry_bytes` readable bytes disjoint from `chunks[dst_idx]`.
    pub(super) unsafe fn write_new_pinned_slot(
        &mut self,
        dst_idx: u32,
        entry_index: usize,
        src: *const u8,
        entry_bytes: usize,
    ) {
        let chunk = self.chunks[dst_idx as usize].as_mut().expect("live chunk");
        debug_assert!(chunk.is_idle());
        let chunk_id = chunk.id;
        let slot_index = chunk.pop_free_for_write().expect("checked free slot");
        let dst = chunk.get_mut_pointer();
        // SAFETY: Caller guarantees `src` is valid and disjoint from `chunk`; `slot_index < capacity`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src,
                dst.add((slot_index as usize) * entry_bytes),
                entry_bytes,
            );
        }
        let committed = self.commit_slot_if_live(
            entry_index,
            SlotLocation {
                chunk_index: dst_idx,
                slot_index,
            },
            chunk_id,
        );
        debug_assert!(committed);
    }

    /// Overwrite an existing live pinned slot in-place.
    ///
    /// # Safety
    /// `src` must point to `entry_bytes` readable bytes disjoint from `chunks[loc.chunk_index]`.
    pub(super) unsafe fn overwrite_pinned_slot(
        &mut self,
        loc: SlotLocation,
        src: *const u8,
        entry_bytes: usize,
    ) {
        let chunk = self.chunks[loc.chunk_index as usize]
            .as_mut()
            .expect("live chunk");
        debug_assert!(chunk.is_idle());
        let dst = chunk.get_mut_pointer();
        // SAFETY: Caller guarantees `src` is valid and disjoint from `chunk`; `loc.slot_index < capacity`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src,
                dst.add((loc.slot_index as usize) * entry_bytes),
                entry_bytes,
            );
        }
    }

    /// Write or overwrite a pageable entry (copy-on-write if a worker still holds an `Arc` clone).
    ///
    /// # Safety
    /// `src` must point to `entry_bytes` readable bytes disjoint from `self.pageable[entry_index]`.
    pub(super) unsafe fn write_pageable_entry(
        &mut self,
        entry_index: usize,
        src: *const u8,
        entry_bytes: usize,
    ) -> Result<()> {
        if self.locations[entry_index].is_pageable()
            && let Some(existing) = self.pageable.get_mut(&entry_index)
            && let Some(slice) = Arc::get_mut(existing)
        {
            // SAFETY: Unshared `Arc<[u8]>` of length `entry_bytes`, disjoint from `src`.
            unsafe { std::ptr::copy_nonoverlapping(src, slice.as_mut_ptr(), entry_bytes) };
            return Ok(());
        }
        // SAFETY: Caller guarantees `src` is readable for `entry_bytes`.
        let buffer = unsafe { allocate_pageable_copy(src, entry_bytes)? };
        if self.locations[entry_index].is_empty() {
            self.live_entries += 1;
        } else if !self.locations[entry_index].is_pageable() {
            self.remove_entry(entry_index);
            self.live_entries += 1;
        }
        self.locations[entry_index] = SlotLocation::PAGEABLE;
        self.pageable.insert(entry_index, buffer);
        Ok(())
    }

    /// Count unique empty IDs and verify every existing pinned entry's chunk is idle.
    pub(super) fn count_new_and_check_idle(
        &self,
        ids: impl IntoIterator<Item = usize>,
    ) -> Result<usize> {
        let mut seen_new = HashSet::new();
        let mut unique_new = 0usize;
        for entry_id in ids {
            let loc = self.locations[entry_id];
            if loc.is_empty() {
                unique_new += usize::from(seen_new.insert(entry_id));
            } else if !loc.is_pageable()
                && !self.chunks[loc.chunk_index as usize]
                    .as_ref()
                    .is_some_and(StateChunk::is_idle)
            {
                return Err(LoaderError::State(format!(
                    "state entry {entry_id} chunk is busy and cannot be overwritten"
                )));
            }
        }
        Ok(unique_new)
    }

    /// Insert or overwrite `entry_id` from `src`, returning `true` when newly inserted.
    ///
    /// # Safety
    /// `src` must point to `entry_bytes` readable bytes disjoint from `StateMapInner` storage.
    pub(super) unsafe fn upsert_entry(
        &mut self,
        entry_id: usize,
        src: *const u8,
        entry_bytes: usize,
        prefer_pageable: bool,
        rem_pageable_free: &mut usize,
    ) -> Result<bool> {
        let existing = self.locations[entry_id];
        if existing.is_pageable() {
            // SAFETY: Caller guarantees valid disjoint `src`.
            unsafe { self.write_pageable_entry(entry_id, src, entry_bytes)? };
            return Ok(false);
        }
        if !existing.is_empty() {
            // SAFETY: Caller guarantees valid disjoint `src`.
            unsafe { self.overwrite_pinned_slot(existing, src, entry_bytes) };
            return Ok(false);
        }
        if prefer_pageable && *rem_pageable_free > 0 {
            // SAFETY: Caller guarantees valid disjoint `src`.
            unsafe { self.write_pageable_entry(entry_id, src, entry_bytes)? };
            *rem_pageable_free -= 1;
        } else if let Some(dst) = self.find_idle_free_pinned(None, false) {
            // SAFETY: Caller guarantees valid disjoint `src`.
            unsafe { self.write_new_pinned_slot(dst, entry_id, src, entry_bytes) };
        } else {
            // SAFETY: Caller guarantees valid disjoint `src`.
            unsafe { self.write_pageable_entry(entry_id, src, entry_bytes)? };
            *rem_pageable_free = rem_pageable_free.saturating_sub(1);
        }
        Ok(true)
    }

    /// Remove empty idle pinned chunks beyond `reserved_entries` to drop strictly outside lock.
    pub(super) fn take_empty_chunks(&mut self) -> Vec<StateChunk> {
        let mut retired = Vec::new();
        let mut kept_pinned_slots: usize = if self.reserved_entries > 0 {
            self.chunks
                .iter()
                .flatten()
                .filter(|chunk| !chunk.is_empty_and_idle())
                .map(|chunk| chunk.capacity as usize)
                .sum()
        } else {
            0
        };
        for idx in 0..self.chunks.len() {
            let Some(chunk) = self.chunks[idx].as_ref() else {
                continue;
            };
            if !chunk.is_empty_and_idle() {
                continue;
            }
            if kept_pinned_slots < self.reserved_entries {
                kept_pinned_slots += chunk.capacity as usize;
                continue;
            }
            if let Some(removed) = self.take_chunk(idx) {
                retired.push(removed);
            }
        }
        self.trim_trailing_none();
        retired
    }

    pub(super) fn count_idle_pinned_free(&self) -> usize {
        self.chunks
            .iter()
            .flatten()
            .filter(|chunk| chunk.is_idle())
            .map(StateChunk::free_count)
            .sum()
    }

    pub(super) fn find_idle_free_pinned(
        &self,
        exclude: Option<u32>,
        live_only: bool,
    ) -> Option<u32> {
        self.chunks
            .iter()
            .enumerate()
            .find_map(|(idx, maybe_chunk)| {
                (exclude != Some(idx as u32)
                    && maybe_chunk.as_ref().is_some_and(|chunk| {
                        chunk.is_idle()
                            && chunk.free_count() > 0
                            && (!live_only || chunk.live_count > 0)
                    }))
                .then_some(idx as u32)
            })
    }
}

/// Exact maximum number of `entry_bytes` slots whose OS-page-rounded pinned chunk fits in `budget_bytes`.
#[inline]
pub(super) fn max_slots_in_budget(budget_bytes: usize, entry_bytes: usize) -> usize {
    let page = get_os_page_bytes().max(SPAN_ALIGNMENT);
    let aligned_budget = align_down(budget_bytes, page);
    let max_region = (isize::MAX as usize) - (page - 1);
    aligned_budget.min(max_region) / entry_bytes
}

pub(super) fn allocate_halving(
    mut slots: usize,
    entry_bytes: usize,
    mut try_allocate: impl FnMut(usize) -> Result<PinnedHostRegion>,
) -> Result<PinnedHostRegion> {
    loop {
        match try_allocate(slots * entry_bytes) {
            Ok(value) => return Ok(value),
            Err(_) if slots > 1 => slots = (slots / 2).max(1),
            Err(error) => return Err(error),
        }
    }
}

/// Compact sparse idle pinned chunks whenever other live idle pinned chunks can absorb the
/// sparsest chunk completely in O(`chunk.capacity`) time via `slot_owners`.
pub(super) fn compact_pinned_locked(inner: &mut StateMapInner, entry_bytes: usize) {
    loop {
        let (mut live_chunks, mut total_free, mut sparsest) = (0usize, 0usize, None);
        for (idx, maybe_chunk) in inner.chunks.iter().enumerate() {
            let Some(chunk) = maybe_chunk
                .as_ref()
                .filter(|chunk| chunk.live_count > 0 && chunk.is_idle())
            else {
                continue;
            };
            live_chunks += 1;
            total_free += chunk.free_count();
            if sparsest.is_none_or(|(_, best)| (chunk.live_count as usize) < best) {
                sparsest = Some((idx, chunk.live_count as usize));
            }
        }
        let Some((victim_idx, victim_live)) = sparsest.filter(|_| live_chunks >= 2) else {
            break;
        };
        let (src_ptr, capacity, victim_free) = {
            let victim = inner.chunks[victim_idx].as_ref().expect("victim chunk");
            (
                victim.get_pointer(),
                victim.capacity as usize,
                victim.free_count(),
            )
        };
        if total_free.saturating_sub(victim_free) < victim_live {
            break;
        }
        let mut dst_hint: Option<u32> = None;
        let mut moved_all = true;
        for slot_index in 0..capacity {
            let owner = inner.chunks[victim_idx]
                .as_ref()
                .expect("victim chunk")
                .slot_owners[slot_index];
            if owner == EMPTY_OWNER {
                continue;
            }
            let dst_idx = match dst_hint {
                Some(idx)
                    if inner.chunks[idx as usize]
                        .as_ref()
                        .is_some_and(|chunk| chunk.free_count() > 0) =>
                {
                    idx
                }
                _ => match inner.find_idle_free_pinned(Some(victim_idx as u32), true) {
                    Some(found) => {
                        dst_hint = Some(found);
                        found
                    }
                    None => {
                        moved_all = false;
                        break;
                    }
                },
            };
            // SAFETY: `dst_idx != victim_idx` guarantees disjoint idle chunks under `&mut inner`.
            unsafe {
                inner.write_new_pinned_slot(
                    dst_idx,
                    owner as usize,
                    src_ptr.add(slot_index * entry_bytes),
                    entry_bytes,
                );
            }
        }
        if !moved_all {
            break;
        }
    }
}
