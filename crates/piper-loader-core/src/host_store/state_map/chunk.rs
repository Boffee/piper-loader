//! Low-level chunk storage (`StateChunk`), location table (`StateMapInner`), and intra/cross-tier
//! O(`capacity`) chunk compaction primitives owned privately by [`super::HostStateMap`].

use crate::error::Result;
use crate::gpu_ffi::PinnedHostRegion;
use crate::host_memory::{AlignedRegion, SPAN_ALIGNMENT, align_down, get_os_page_bytes};

const EMPTY_CHUNK: u32 = u32::MAX;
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

    #[inline]
    pub(super) const fn is_empty(self) -> bool {
        self.chunk_index == EMPTY_CHUNK
    }
}

pub(super) enum ChunkMemory {
    Pinned(PinnedHostRegion),
    Pageable(AlignedRegion),
}

impl ChunkMemory {
    #[inline]
    fn size_bytes(&self) -> usize {
        match self {
            Self::Pinned(region) => region.size_bytes(),
            Self::Pageable(region) => region.size_bytes(),
        }
    }
}

/// Fixed-capacity chunk using bump allocation (`next_fresh`), LIFO recycle list (`freed`),
/// reverse `slot_owners` table for O(`capacity`) migration, and explicit `in_flight_writes`
/// conservation tracking.
pub(super) struct StateChunk {
    pub(super) id: u64,
    memory: Option<ChunkMemory>,
    pub(super) capacity: u32,
    next_fresh: u32,
    freed: Vec<u32>,
    pending_frees: Vec<u32>,
    /// Reverse map `slot_index -> entry_id` (`EMPTY_OWNER` when free, pending-free, or in-flight).
    slot_owners: Box<[u32]>,
    pub(super) live_count: u32,
    pub(super) in_flight_writes: u32,
    pub(super) active_leases: u32,
}

impl StateChunk {
    pub(super) fn new(memory: ChunkMemory, entry_bytes: usize, max_entries: usize) -> Self {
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
        match self.memory.as_ref().expect("live StateChunk") {
            ChunkMemory::Pinned(region) => region.as_pointer(),
            ChunkMemory::Pageable(region) => region.as_pointer(),
        }
    }

    #[inline]
    fn get_mut_pointer(&mut self) -> *mut u8 {
        match self.memory.as_mut().expect("live StateChunk") {
            ChunkMemory::Pinned(region) => region.as_mut_pointer(),
            ChunkMemory::Pageable(region) => region.as_mut_pointer(),
        }
    }

    #[inline]
    pub(super) fn mapped_device_pointer(&self) -> Option<u64> {
        match self.memory.as_ref().expect("live StateChunk") {
            ChunkMemory::Pinned(region) => region.mapped_device_pointer(),
            ChunkMemory::Pageable(_) => None,
        }
    }

    #[inline]
    pub(super) fn allocated_bytes(&self) -> usize {
        self.memory.as_ref().expect("live StateChunk").size_bytes()
    }

    #[inline]
    pub(super) fn is_pinned(&self) -> bool {
        matches!(self.memory, Some(ChunkMemory::Pinned(_)))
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
            // confirmed quiescence; leak the backing host/pinned allocation forever.
            std::mem::forget(memory);
        }
    }
}

pub(super) struct StateMapInner {
    pub(super) locations: Vec<SlotLocation>,
    pub(super) chunks: Vec<Option<StateChunk>>,
    next_chunk_id: u64,
    pub(super) clear_epoch: u64,
    pub(super) live_entries: usize,
    pub(super) reserved_entries: usize,
    pub(super) pinned_allocated_bytes: usize,
    pub(super) pageable_allocated_bytes: usize,
}

impl StateMapInner {
    pub(super) fn new(max_entries: usize) -> Self {
        Self {
            locations: vec![SlotLocation::EMPTY; max_entries],
            chunks: Vec::new(),
            next_chunk_id: 1,
            clear_epoch: 0,
            live_entries: 0,
            reserved_entries: 0,
            pinned_allocated_bytes: 0,
            pageable_allocated_bytes: 0,
        }
    }

    pub(super) fn insert_chunk(&mut self, mut chunk: StateChunk) -> u32 {
        chunk.id = self.next_chunk_id;
        self.next_chunk_id += 1;
        let bytes = chunk.allocated_bytes();
        if chunk.is_pinned() {
            self.pinned_allocated_bytes += bytes;
        } else {
            self.pageable_allocated_bytes += bytes;
        }
        if let Some(pos) = self.chunks.iter().position(Option::is_none) {
            self.chunks[pos] = Some(chunk);
            pos as u32
        } else {
            let index = self.chunks.len() as u32;
            debug_assert!(index < EMPTY_CHUNK);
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
        let bytes = chunk.allocated_bytes();
        if chunk.is_pinned() {
            self.pinned_allocated_bytes = self.pinned_allocated_bytes.saturating_sub(bytes);
        } else {
            self.pageable_allocated_bytes = self.pageable_allocated_bytes.saturating_sub(bytes);
        }
        Some(chunk)
    }

    pub(super) fn trim_trailing_none(&mut self) {
        while self.chunks.last().is_some_and(Option::is_none) {
            self.chunks.pop();
        }
    }

    /// Remove `entry_index` if live, returning its slot to its chunk and updating `live_entries`.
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
        if let Some(chunk) = self.chunks[loc.chunk_index as usize].as_mut() {
            chunk.remove_live_slot(loc.slot_index, entry_index as u32);
        }
        true
    }

    /// Remove `entry_index` only if it still resides at `(location, chunk_id)` (ABA-safe against
    /// concurrent `clear()` + chunk slot reuse).
    pub(super) fn remove_entry_if_matching(
        &mut self,
        entry_index: usize,
        location: SlotLocation,
        chunk_id: u64,
    ) -> bool {
        if self.locations.get(entry_index).copied() != Some(location)
            || self
                .get_chunk_mut_matching(location.chunk_index, chunk_id)
                .is_none()
        {
            return false;
        }
        self.remove_entry(entry_index)
    }

    /// Commit an in-flight write slot for `entry_index` iff its chunk still matches `chunk_id`
    /// (ABA-safe against concurrent `clear()` + chunk slot reuse), freeing any prior slot.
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

    /// Copy `entry_bytes` from `src` into a popped slot of idle `dst_idx` and commit `entry_index`.
    ///
    /// # Safety
    /// `src` must point to `entry_bytes` readable bytes disjoint from `chunks[dst_idx]`.
    pub(super) unsafe fn write_new_slot(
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

    /// Overwrite an existing live slot in-place.
    ///
    /// # Safety
    /// `src` must point to `entry_bytes` readable bytes disjoint from `chunks[loc.chunk_index]`.
    pub(super) unsafe fn overwrite_slot(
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

    /// Remove empty idle chunks to drop strictly outside `inner.lock()`.
    ///
    /// Always frees empty pageable chunks; frees excess empty pinned chunks beyond
    /// `reserved_entries` ONLY when `allow_pinned` is `true` (never in mailbox workers).
    pub(super) fn take_empty_chunks(&mut self, allow_pinned: bool) -> Vec<StateChunk> {
        let mut retired = Vec::new();
        let mut kept_pinned_slots: usize = if allow_pinned && self.reserved_entries > 0 {
            self.chunks
                .iter()
                .flatten()
                .filter(|chunk| chunk.is_pinned() && !chunk.is_empty_and_idle())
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
            if chunk.is_pinned() {
                if !allow_pinned {
                    continue;
                }
                if kept_pinned_slots < self.reserved_entries {
                    kept_pinned_slots += chunk.capacity as usize;
                    continue;
                }
            }
            if let Some(removed) = self.take_chunk(idx) {
                retired.push(removed);
            }
        }
        self.trim_trailing_none();
        retired
    }

    pub(super) fn count_idle_free(&self, pinned: bool) -> usize {
        self.chunks
            .iter()
            .flatten()
            .filter(|chunk| chunk.is_pinned() == pinned && chunk.is_idle())
            .map(StateChunk::free_count)
            .sum()
    }

    pub(super) fn find_idle_free_in_tier(
        &self,
        pinned: bool,
        exclude: Option<u32>,
        live_only: bool,
    ) -> Option<u32> {
        self.chunks
            .iter()
            .enumerate()
            .find_map(|(idx, maybe_chunk)| {
                (exclude != Some(idx as u32)
                    && maybe_chunk.as_ref().is_some_and(|chunk| {
                        chunk.is_pinned() == pinned
                            && chunk.is_idle()
                            && chunk.free_count() > 0
                            && (!live_only || chunk.live_count > 0)
                    }))
                .then_some(idx as u32)
            })
    }

    pub(super) fn find_idle_free_chunk(&self, prefer_pinned: bool) -> Option<u32> {
        self.find_idle_free_in_tier(prefer_pinned, None, false)
            .or_else(|| self.find_idle_free_in_tier(!prefer_pinned, None, false))
    }
}

/// Exact maximum number of `entry_bytes` slots whose OS-page-rounded chunk fits in `budget_bytes`.
#[inline]
pub(super) fn max_slots_in_budget(budget_bytes: usize, entry_bytes: usize) -> usize {
    let page = get_os_page_bytes().max(SPAN_ALIGNMENT);
    let aligned_budget = align_down(budget_bytes, page);
    let max_region = (isize::MAX as usize) - (page - 1);
    aligned_budget.min(max_region) / entry_bytes
}

pub(super) fn allocate_halving<T>(
    mut slots: usize,
    entry_bytes: usize,
    mut try_allocate: impl FnMut(usize) -> Result<T>,
) -> Result<(usize, T)> {
    loop {
        match try_allocate(slots * entry_bytes) {
            Ok(value) => return Ok((slots, value)),
            Err(_) if slots > 1 => slots = (slots / 2).max(1),
            Err(error) => return Err(error),
        }
    }
}

/// Move live entries out of idle `source_idx` into idle chunks of tier `dst_pinned` in
/// O(`chunk.capacity`) time by scanning `slot_owners` with a cached `dst_hint`.
pub(super) fn move_chunk_entries_to_tier(
    inner: &mut StateMapInner,
    source_idx: usize,
    dst_pinned: bool,
    live_only: bool,
    entry_bytes: usize,
) -> bool {
    let (src_ptr, capacity) = {
        let src = inner.chunks[source_idx].as_ref().expect("source chunk");
        (src.get_pointer(), src.capacity as usize)
    };
    let mut dst_hint: Option<u32> = None;
    for slot_index in 0..capacity {
        let owner = inner.chunks[source_idx]
            .as_ref()
            .expect("source chunk")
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
            _ => {
                let Some(found) =
                    inner.find_idle_free_in_tier(dst_pinned, Some(source_idx as u32), live_only)
                else {
                    return false;
                };
                dst_hint = Some(found);
                found
            }
        };
        let entry_index = owner as usize;
        debug_assert_eq!(
            inner.locations[entry_index],
            SlotLocation {
                chunk_index: source_idx as u32,
                slot_index: slot_index as u32,
            }
        );
        // SAFETY: `dst_idx != source_idx` guarantees disjoint idle chunks under `&mut inner`.
        unsafe {
            inner.write_new_slot(
                dst_idx,
                entry_index,
                src_ptr.add(slot_index * entry_bytes),
                entry_bytes,
            );
        }
    }
    true
}

/// Compact sparse idle chunks within tier `pinned` whenever other live idle chunks in the same
/// tier can absorb the sparsest chunk completely.
pub(super) fn compact_tier_locked(inner: &mut StateMapInner, pinned: bool, entry_bytes: usize) {
    loop {
        let (mut live_chunks, mut total_free, mut sparsest) = (0usize, 0usize, None);
        for (idx, maybe_chunk) in inner.chunks.iter().enumerate() {
            let Some(chunk) = maybe_chunk.as_ref().filter(|chunk| {
                chunk.is_pinned() == pinned && chunk.live_count > 0 && chunk.is_idle()
            }) else {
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
        let victim_free = inner.chunks[victim_idx]
            .as_ref()
            .expect("victim chunk")
            .free_count();
        if total_free.saturating_sub(victim_free) < victim_live
            || !move_chunk_entries_to_tier(inner, victim_idx, pinned, true, entry_bytes)
        {
            break;
        }
    }
}
