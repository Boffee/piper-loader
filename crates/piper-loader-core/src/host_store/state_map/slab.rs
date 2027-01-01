//! Low-level slab storage (`StateSlab`), location table (`StateMapInner`), and intra/cross-tier
//! slab compaction primitives owned privately by [`super::HostStateMap`].

use crate::error::Result;
use crate::gpu_ffi::PinnedHostRegion;
use crate::host_memory::{AlignedRegion, SPAN_ALIGNMENT, align_down, get_os_page_bytes};

const EMPTY_SLAB: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::host_store) struct SlotLocation {
    pub(in crate::host_store) slab_index: u32,
    pub(in crate::host_store) slot_index: u32,
}

impl SlotLocation {
    pub(in crate::host_store) const EMPTY: Self = Self {
        slab_index: EMPTY_SLAB,
        slot_index: 0,
    };

    #[inline]
    pub(in crate::host_store) const fn is_empty(self) -> bool {
        self.slab_index == EMPTY_SLAB
    }
}

pub(super) enum SlabMemory {
    Pinned(PinnedHostRegion),
    Pageable(AlignedRegion),
}

impl SlabMemory {
    #[inline]
    fn size_bytes(&self) -> usize {
        match self {
            Self::Pinned(r) => r.size_bytes(),
            Self::Pageable(r) => r.size_bytes(),
        }
    }
}

/// Fixed-capacity slab using bump allocation (`next_fresh`) + LIFO recycle list (`freed`) so
/// fresh slabs perform zero heap allocations and `in_flight` writes are derived.
pub(in crate::host_store) struct StateSlab {
    pub(in crate::host_store) id: u64,
    memory: Option<SlabMemory>,
    pub(super) capacity: u32,
    next_fresh: u32,
    freed: Vec<u32>,
    pending_frees: Vec<u32>,
    pub(super) live_count: u32,
    pub(super) active_leases: u32,
}

impl StateSlab {
    pub(super) fn new(memory: SlabMemory, entry_bytes: usize, max_entries: usize) -> Self {
        let capacity = (memory.size_bytes() / entry_bytes).min(max_entries);
        debug_assert!(capacity > 0 && capacity <= u32::MAX as usize);
        Self {
            id: 0,
            memory: Some(memory),
            capacity: capacity as u32,
            next_fresh: 0,
            freed: Vec::new(),
            pending_frees: Vec::new(),
            live_count: 0,
            active_leases: 0,
        }
    }

    #[inline]
    pub(in crate::host_store) fn get_pointer(&self) -> *const u8 {
        match self.memory.as_ref().expect("live StateSlab") {
            SlabMemory::Pinned(r) => r.get_pointer(),
            SlabMemory::Pageable(r) => r.as_pointer(),
        }
    }

    #[inline]
    fn get_mut_pointer(&mut self) -> *mut u8 {
        match self.memory.as_mut().expect("live StateSlab") {
            SlabMemory::Pinned(r) => r.get_mut_pointer(),
            SlabMemory::Pageable(r) => r.as_mut_pointer(),
        }
    }

    #[inline]
    pub(in crate::host_store) fn mapped_device_pointer(&self) -> Option<u64> {
        match self.memory.as_ref().expect("live StateSlab") {
            SlabMemory::Pinned(r) => r.mapped_device_pointer(),
            SlabMemory::Pageable(_) => None,
        }
    }

    #[inline]
    pub(super) fn allocated_bytes(&self) -> usize {
        self.memory.as_ref().expect("live StateSlab").size_bytes()
    }

    #[inline]
    pub(super) fn is_pinned(&self) -> bool {
        matches!(self.memory, Some(SlabMemory::Pinned(_)))
    }

    #[inline]
    pub(in crate::host_store) fn free_count(&self) -> usize {
        (self.capacity - self.next_fresh) as usize + self.freed.len()
    }

    #[inline]
    pub(in crate::host_store) fn in_flight_writes(&self) -> usize {
        (self.capacity as usize)
            .saturating_sub(self.live_count as usize + self.free_count() + self.pending_frees.len())
    }

    #[inline]
    pub(super) fn is_idle(&self) -> bool {
        self.active_leases == 0 && self.in_flight_writes() == 0 && self.pending_frees.is_empty()
    }

    #[inline]
    fn is_empty_and_idle(&self) -> bool {
        self.live_count == 0 && self.is_idle()
    }

    #[inline]
    pub(in crate::host_store) fn acquire_lease(&mut self) {
        self.active_leases = self
            .active_leases
            .checked_add(1)
            .expect("StateSlab active_leases overflow");
    }

    #[inline]
    pub(in crate::host_store) fn release_lease(&mut self) {
        self.active_leases = self.active_leases.saturating_sub(1);
        if self.active_leases == 0 && !self.pending_frees.is_empty() {
            for slot_index in std::mem::take(&mut self.pending_frees) {
                self.push_free(slot_index);
            }
        }
    }

    #[inline]
    pub(in crate::host_store) fn pop_free(&mut self) -> Option<u32> {
        self.freed.pop().or_else(|| {
            (self.next_fresh < self.capacity).then(|| {
                let slot = self.next_fresh;
                self.next_fresh += 1;
                slot
            })
        })
    }

    #[inline]
    pub(in crate::host_store) fn push_free(&mut self, slot_index: u32) {
        if slot_index + 1 == self.next_fresh {
            self.next_fresh -= 1;
        } else {
            self.freed.push(slot_index);
        }
    }

    /// Return a previously live slot to `freed` once no active read lease may still reference it.
    #[inline]
    fn free_slot(&mut self, slot_index: u32) {
        if self.active_leases == 0 {
            self.push_free(slot_index);
        } else {
            self.pending_frees.push(slot_index);
        }
    }

    pub(super) fn reset_slots(&mut self) {
        debug_assert!(self.is_idle());
        self.next_fresh = 0;
        self.freed.clear();
        self.pending_frees.clear();
        self.live_count = 0;
    }
}

impl Drop for StateSlab {
    fn drop(&mut self) {
        if (self.active_leases > 0 || self.in_flight_writes() > 0)
            && let Some(memory) = self.memory.take()
        {
            // Tier-1 leak-over-UAF: a GPU exchange holding pointers into this slab never
            // confirmed quiescence; leak the backing host/pinned allocation forever.
            std::mem::forget(memory);
        }
    }
}

pub(in crate::host_store) struct StateMapInner {
    pub(in crate::host_store) locations: Vec<SlotLocation>,
    pub(in crate::host_store) slabs: Vec<Option<StateSlab>>,
    next_slab_id: u64,
    pub(super) live_entries: usize,
    pub(super) reserved_entries: usize,
    pub(super) pinned_allocated_bytes: usize,
    pub(super) pageable_allocated_bytes: usize,
}

impl StateMapInner {
    pub(super) fn new(max_entries: usize) -> Self {
        Self {
            locations: vec![SlotLocation::EMPTY; max_entries],
            slabs: Vec::new(),
            next_slab_id: 1,
            live_entries: 0,
            reserved_entries: 0,
            pinned_allocated_bytes: 0,
            pageable_allocated_bytes: 0,
        }
    }

    pub(super) fn insert_slab(&mut self, mut slab: StateSlab) -> u32 {
        slab.id = self.next_slab_id;
        self.next_slab_id += 1;
        let bytes = slab.allocated_bytes();
        if slab.is_pinned() {
            self.pinned_allocated_bytes += bytes;
        } else {
            self.pageable_allocated_bytes += bytes;
        }
        if let Some(pos) = self.slabs.iter().position(Option::is_none) {
            self.slabs[pos] = Some(slab);
            pos as u32
        } else {
            let index = self.slabs.len() as u32;
            debug_assert!(index < EMPTY_SLAB);
            self.slabs.push(Some(slab));
            index
        }
    }

    #[inline]
    pub(in crate::host_store) fn get_slab_mut_matching(
        &mut self,
        slab_index: u32,
        slab_id: u64,
    ) -> Option<&mut StateSlab> {
        self.slabs
            .get_mut(slab_index as usize)
            .and_then(Option::as_mut)
            .filter(|slab| slab.id == slab_id)
    }

    pub(super) fn take_slab(&mut self, slab_index: usize) -> Option<StateSlab> {
        let slab = self.slabs.get_mut(slab_index)?.take()?;
        let bytes = slab.allocated_bytes();
        if slab.is_pinned() {
            self.pinned_allocated_bytes = self.pinned_allocated_bytes.saturating_sub(bytes);
        } else {
            self.pageable_allocated_bytes = self.pageable_allocated_bytes.saturating_sub(bytes);
        }
        Some(slab)
    }

    pub(super) fn trim_trailing_none(&mut self) {
        while self.slabs.last().is_some_and(Option::is_none) {
            self.slabs.pop();
        }
    }

    /// Remove `entry_index` if live, returning its slot to its slab and updating `live_entries`.
    pub(in crate::host_store) fn remove_entry(&mut self, entry_index: usize) -> bool {
        let Some(slot_ref) = self.locations.get_mut(entry_index) else {
            return false;
        };
        if slot_ref.is_empty() {
            return false;
        }
        let loc = *slot_ref;
        *slot_ref = SlotLocation::EMPTY;
        self.live_entries = self.live_entries.saturating_sub(1);
        if let Some(slab) = self.slabs[loc.slab_index as usize].as_mut() {
            slab.free_slot(loc.slot_index);
            slab.live_count = slab.live_count.saturating_sub(1);
        }
        true
    }

    /// Remove `entry_index` only if it still resides at `(location, slab_id)` (ABA-safe against
    /// concurrent `clear()` + slab slot reuse).
    pub(in crate::host_store) fn remove_entry_if_matching(
        &mut self,
        entry_index: usize,
        location: SlotLocation,
        slab_id: u64,
    ) -> bool {
        if self.locations.get(entry_index).copied() != Some(location)
            || self
                .get_slab_mut_matching(location.slab_index, slab_id)
                .is_none()
        {
            return false;
        }
        self.remove_entry(entry_index)
    }

    /// Commit an already-popped slot for `entry_index` iff its slab still matches `slab_id`
    /// (ABA-safe against concurrent `clear()` + slab slot reuse), freeing any prior slot.
    pub(in crate::host_store) fn commit_slot_if_live(
        &mut self,
        entry_index: usize,
        location: SlotLocation,
        slab_id: u64,
    ) -> bool {
        if self
            .get_slab_mut_matching(location.slab_index, slab_id)
            .is_none()
        {
            return false;
        }
        self.remove_entry(entry_index);
        let slab = self.slabs[location.slab_index as usize]
            .as_mut()
            .expect("verified live matching slab");
        slab.live_count += 1;
        self.locations[entry_index] = location;
        self.live_entries += 1;
        true
    }

    /// Copy `entry_bytes` from `src` into a popped slot of idle `dst_idx` and commit `entry_index`.
    ///
    /// # Safety
    /// `src` must point to `entry_bytes` readable bytes disjoint from `slabs[dst_idx]`.
    pub(super) unsafe fn write_new_slot(
        &mut self,
        dst_idx: u32,
        entry_index: usize,
        src: *const u8,
        entry_bytes: usize,
    ) {
        let slab = self.slabs[dst_idx as usize].as_mut().expect("live slab");
        debug_assert!(slab.is_idle());
        let slab_id = slab.id;
        let slot_index = slab.pop_free().expect("checked free slot");
        let dst = slab.get_mut_pointer();
        // SAFETY: Caller guarantees `src` is valid and disjoint from `slab`; `slot_index < capacity`.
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
                slab_index: dst_idx,
                slot_index,
            },
            slab_id,
        );
        debug_assert!(committed);
    }

    /// Overwrite an existing live slot in-place.
    ///
    /// # Safety
    /// `src` must point to `entry_bytes` readable bytes disjoint from `slabs[loc.slab_index]`.
    pub(super) unsafe fn overwrite_slot(
        &mut self,
        loc: SlotLocation,
        src: *const u8,
        entry_bytes: usize,
    ) {
        let slab = self.slabs[loc.slab_index as usize]
            .as_mut()
            .expect("live slab");
        debug_assert!(slab.is_idle());
        let dst = slab.get_mut_pointer();
        // SAFETY: Caller guarantees `src` is valid and disjoint from `slab`; `loc.slot_index < capacity`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src,
                dst.add((loc.slot_index as usize) * entry_bytes),
                entry_bytes,
            );
        }
    }

    /// Detach empty idle slabs to drop strictly outside `inner.lock()`.
    ///
    /// Always frees empty pageable slabs; frees excess empty pinned slabs beyond
    /// `reserved_entries` ONLY when `allow_pinned` is `true` (never in mailbox workers).
    pub(in crate::host_store) fn take_empty_slabs(&mut self, allow_pinned: bool) -> Vec<StateSlab> {
        let mut retired = Vec::new();
        let mut kept_pinned_slots: usize = if allow_pinned && self.reserved_entries > 0 {
            self.slabs
                .iter()
                .flatten()
                .filter(|s| s.is_pinned() && !s.is_empty_and_idle())
                .map(|s| s.capacity as usize)
                .sum()
        } else {
            0
        };
        for idx in 0..self.slabs.len() {
            let Some(slab) = self.slabs[idx].as_ref() else {
                continue;
            };
            if !slab.is_empty_and_idle() {
                continue;
            }
            if slab.is_pinned() {
                if !allow_pinned {
                    continue;
                }
                if kept_pinned_slots < self.reserved_entries {
                    kept_pinned_slots += slab.capacity as usize;
                    continue;
                }
            }
            if let Some(removed) = self.take_slab(idx) {
                retired.push(removed);
            }
        }
        self.trim_trailing_none();
        retired
    }

    pub(super) fn count_idle_free(&self, pinned: bool) -> usize {
        self.slabs
            .iter()
            .flatten()
            .filter(|s| s.is_pinned() == pinned && s.is_idle())
            .map(StateSlab::free_count)
            .sum()
    }

    pub(super) fn find_idle_free_in_tier(
        &self,
        pinned: bool,
        exclude: Option<u32>,
        live_only: bool,
    ) -> Option<u32> {
        self.slabs.iter().enumerate().find_map(|(idx, maybe_slab)| {
            (exclude != Some(idx as u32)
                && maybe_slab.as_ref().is_some_and(|s| {
                    s.is_pinned() == pinned
                        && s.is_idle()
                        && s.free_count() > 0
                        && (!live_only || s.live_count > 0)
                }))
            .then_some(idx as u32)
        })
    }

    pub(super) fn find_idle_free_slab(&self, prefer_pinned: bool) -> Option<u32> {
        self.find_idle_free_in_tier(prefer_pinned, None, false)
            .or_else(|| self.find_idle_free_in_tier(!prefer_pinned, None, false))
    }
}

/// Exact maximum number of `entry_bytes` slots whose OS-page-rounded slab fits in `budget_bytes`.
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

/// Move live entries out of idle `source_idx` into idle slabs of tier `dst_pinned`.
/// When `live_only` is `true` (same-tier compaction), only moves into slabs that already
/// hold at least one live entry so compaction strictly reduces live slab count and never
/// ping-pongs entries into an empty slab.
/// Returns `true` if every live entry in `source_idx` was moved (`false` if target tier filled).
pub(super) fn move_slab_entries_to_tier(
    inner: &mut StateMapInner,
    source_idx: usize,
    dst_pinned: bool,
    live_only: bool,
    entry_bytes: usize,
) -> bool {
    let src_ptr = inner.slabs[source_idx]
        .as_ref()
        .expect("source slab")
        .get_pointer();
    for entry_index in 0..inner.locations.len() {
        let loc = inner.locations[entry_index];
        if loc.slab_index != source_idx as u32 {
            continue;
        }
        let Some(dst_idx) =
            inner.find_idle_free_in_tier(dst_pinned, Some(source_idx as u32), live_only)
        else {
            return false;
        };
        // SAFETY: `dst_idx != source_idx` guarantees disjoint slabs, both idle under `&mut inner`.
        unsafe {
            inner.write_new_slot(
                dst_idx,
                entry_index,
                src_ptr.add((loc.slot_index as usize) * entry_bytes),
                entry_bytes,
            );
        }
    }
    true
}

/// Compact sparse idle slabs within tier `pinned` whenever other live idle slabs in the same tier
/// can absorb the sparsest slab completely.
pub(super) fn compact_tier_locked(inner: &mut StateMapInner, pinned: bool, entry_bytes: usize) {
    loop {
        let (mut live_slabs, mut total_free, mut sparsest) = (0usize, 0usize, None);
        for (idx, maybe_slab) in inner.slabs.iter().enumerate() {
            let Some(slab) = maybe_slab
                .as_ref()
                .filter(|s| s.is_pinned() == pinned && s.live_count > 0 && s.is_idle())
            else {
                continue;
            };
            live_slabs += 1;
            total_free += slab.free_count();
            if sparsest.is_none_or(|(_, best)| (slab.live_count as usize) < best) {
                sparsest = Some((idx, slab.live_count as usize));
            }
        }
        let Some((victim_idx, victim_live)) = sparsest.filter(|_| live_slabs >= 2) else {
            break;
        };
        let victim_free = inner.slabs[victim_idx]
            .as_ref()
            .expect("victim slab")
            .free_count();
        if total_free.saturating_sub(victim_free) < victim_live
            || !move_slab_entries_to_tier(inner, victim_idx, pinned, true, entry_bytes)
        {
            break;
        }
    }
}
