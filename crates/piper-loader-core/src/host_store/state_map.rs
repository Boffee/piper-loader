//! RAII-owned slab-pooled exclusive state directory (`HostStateMap`) for `StateCache`.
//!
//! Packs fixed-size `entry_bytes` logical entries into coarse `EntryBacking::State` slabs
//! (up to ~1 MiB each, bounded by `HostStore` `chunk_bytes`) inside `HostStore::RamCache`.
//! Lock ordering: always `HostStateMap::inner` -> `HostStore::cache`, with all GPU pinning
//! (`allocate_state_slab_blocking`) strictly outside both locks.

use std::collections::HashSet;
use std::sync::Arc;

use parking_lot::{Mutex, MutexGuard};

use super::ram_cache::{CacheStep, RamCache};
use super::{EntryId, HostStore};
use crate::error::{LoaderError, Result};
use crate::host_memory::checked_align_span;

const TARGET_STATE_SLAB_BYTES: usize = 1024 * 1024;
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

/// Fixed-capacity slab using bump allocation (`next_fresh`) + LIFO recycle list (`freed`) so
/// fresh slabs perform zero heap allocations and `in_flight = capacity - live - free` is derived.
pub(in crate::host_store) struct StateSlab {
    pub(in crate::host_store) entry_id: EntryId,
    pub(in crate::host_store) slab_bytes: usize,
    capacity: u32,
    next_fresh: u32,
    freed: Vec<u32>,
    live_count: u32,
}

impl StateSlab {
    pub(in crate::host_store) fn new(
        entry_id: EntryId,
        capacity: usize,
        slab_bytes: usize,
    ) -> Self {
        debug_assert!(capacity > 0 && capacity <= u32::MAX as usize);
        Self {
            entry_id,
            slab_bytes,
            capacity: capacity as u32,
            next_fresh: 0,
            freed: Vec::new(),
            live_count: 0,
        }
    }

    #[inline]
    pub(in crate::host_store) fn free_count(&self) -> usize {
        (self.capacity - self.next_fresh) as usize + self.freed.len()
    }

    #[inline]
    pub(in crate::host_store) fn in_flight_writes(&self) -> usize {
        (self.capacity as usize).saturating_sub(self.live_count as usize + self.free_count())
    }

    #[inline]
    fn is_idle(&self) -> bool {
        self.in_flight_writes() == 0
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
}

pub(in crate::host_store) struct StateMapInner {
    pub(in crate::host_store) locations: Vec<SlotLocation>,
    pub(in crate::host_store) slabs: Vec<Option<StateSlab>>,
    live_entries: usize,
    reserved_entries: usize,
}

impl StateMapInner {
    pub(in crate::host_store) fn insert_slab(&mut self, slab: StateSlab) -> u32 {
        if let Some(pos) = self.slabs.iter().position(Option::is_none) {
            self.slabs[pos] = Some(slab);
            pos as u32
        } else {
            let index = self.slabs.len() as u32;
            self.slabs.push(Some(slab));
            index
        }
    }

    /// Remove `entry_index` if live, returning its slot and updating `live_entries`.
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
            slab.push_free(loc.slot_index);
            slab.live_count = slab.live_count.saturating_sub(1);
        }
        true
    }

    /// Commit an already-popped slot for `entry_index`, freeing any prior slot.
    pub(in crate::host_store) fn commit_slot(
        &mut self,
        entry_index: usize,
        location: SlotLocation,
    ) -> bool {
        let replaced = self.remove_entry(entry_index);
        let slab = self.slabs[location.slab_index as usize]
            .as_mut()
            .expect("live slab");
        slab.live_count += 1;
        self.locations[entry_index] = location;
        self.live_entries += 1;
        replaced
    }

    pub(in crate::host_store) fn release_empty_slabs(&mut self, guard: &mut RamCache) {
        for slot in &mut self.slabs {
            if let Some(slab) = slot
                && slab.live_count == 0
                && slab.free_count() == slab.capacity as usize
            {
                guard.delete_state_no_gpu_api(slab.entry_id);
                *slot = None;
            }
        }
        while self.slabs.last().is_some_and(Option::is_none) {
            self.slabs.pop();
        }
    }
}

/// Unified slab-backed slot writer (1 `RamCache` lookup + 1 LRU touch per slab; automatically
/// clears its cached pointer before invoking any slab allocation).
pub(in crate::host_store) struct SlabWriter {
    entry_bytes: usize,
    cooled: Option<bool>,
    gpu_api_allowed: bool,
    cached: Option<(u32, *mut u8, usize)>,
    free_cursor: usize,
}

impl SlabWriter {
    pub(in crate::host_store) const fn new(
        entry_bytes: usize,
        cooled: Option<bool>,
        gpu_api_allowed: bool,
    ) -> Self {
        Self {
            entry_bytes,
            cooled,
            gpu_api_allowed,
            cached: None,
            free_cursor: 0,
        }
    }

    fn resolve_slab(
        &mut self,
        inner: &StateMapInner,
        guard: &mut RamCache,
        slab_index: u32,
    ) -> Result<(*mut u8, usize)> {
        if let Some((idx, base, bytes)) = self.cached
            && idx == slab_index
        {
            return Ok((base, bytes));
        }
        let slab_id = inner.slabs[slab_index as usize]
            .as_ref()
            .expect("live slab")
            .entry_id;
        let resolved =
            guard.resolve_writable_state_slab(slab_id, self.cooled, self.gpu_api_allowed)?;
        self.cached = Some((slab_index, resolved.0, resolved.1));
        Ok(resolved)
    }

    unsafe fn copy_slot(&self, base: *mut u8, slab_bytes: usize, slot_index: u32, src: *const u8) {
        let offset = (slot_index as usize) * self.entry_bytes;
        debug_assert!(offset + self.entry_bytes <= slab_bytes);
        // SAFETY: Caller guarantees `src` is valid and disjoint from `RamCache`, and `guard`
        // keeps `base` live for `slab_bytes >= offset + entry_bytes` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, base.add(offset), self.entry_bytes) };
    }

    unsafe fn write_free_slot(
        &mut self,
        inner: &mut StateMapInner,
        guard: &mut RamCache,
        src: *const u8,
        exclude: Option<u32>,
    ) -> Result<Option<SlotLocation>> {
        let has_free = |idx: u32| {
            exclude != Some(idx)
                && inner.slabs[idx as usize]
                    .as_ref()
                    .is_some_and(|s| s.is_idle() && s.free_count() > 0)
        };
        let slab_index = if let Some((idx, _, _)) = self.cached
            && has_free(idx)
        {
            Some(idx)
        } else {
            let mut found = None;
            while self.free_cursor < inner.slabs.len() {
                let idx = self.free_cursor as u32;
                if has_free(idx) {
                    found = Some(idx);
                    break;
                }
                self.free_cursor += 1;
            }
            found
        };
        let Some(slab_index) = slab_index else {
            return Ok(None);
        };
        // Resolve BEFORE popping so a resolution error leaves slab slot state untouched.
        let (base, slab_bytes) = self.resolve_slab(inner, guard, slab_index)?;
        let slot_index = inner.slabs[slab_index as usize]
            .as_mut()
            .expect("live slab")
            .pop_free()
            .expect("checked free");
        // SAFETY: Preconditions forwarded by caller.
        unsafe { self.copy_slot(base, slab_bytes, slot_index, src) };
        Ok(Some(SlotLocation {
            slab_index,
            slot_index,
        }))
    }

    /// Overwrite `entry_index` in-place or insert into an idle free slot (calling `alloc_slab`
    /// after clearing the cached pointer if full). Returns `Ok(true)` if newly inserted.
    pub(in crate::host_store) unsafe fn write_entry(
        &mut self,
        inner: &mut StateMapInner,
        guard: &mut RamCache,
        entry_index: usize,
        src: *const u8,
        alloc_slab: impl FnOnce(&mut StateMapInner, &mut RamCache) -> Result<u32>,
    ) -> Result<bool> {
        let existing = inner.locations[entry_index];
        if !existing.is_empty() {
            let (base, slab_bytes) = self.resolve_slab(inner, guard, existing.slab_index)?;
            // SAFETY: Preconditions forwarded by caller.
            unsafe { self.copy_slot(base, slab_bytes, existing.slot_index, src) };
            return Ok(false);
        }
        // SAFETY: Preconditions forwarded by caller.
        let loc = match unsafe { self.write_free_slot(inner, guard, src, None)? } {
            Some(loc) => loc,
            None => {
                self.cached = None;
                let slab_index = alloc_slab(inner, guard)?;
                self.free_cursor = self.free_cursor.min(slab_index as usize);
                // SAFETY: Fresh slab is idle with free slots; cached pointer cleared above.
                unsafe { self.write_free_slot(inner, guard, src, None)? }
                    .expect("freshly allocated slab has free slots")
            }
        };
        inner.commit_slot(entry_index, loc);
        Ok(true)
    }
}

/// Shared halving slab allocator across blocking (`put_batch`), non-blocking bounce evicts, and
/// non-blocking mapped direct evicts: halves `slots` down to `1` on `LoaderError::Capacity`.
pub(in crate::host_store) fn allocate_halving_slots<T>(
    mut slots: usize,
    entry_bytes: usize,
    mut try_allocate: impl FnMut(usize) -> Result<T>,
) -> Result<(usize, usize, T)> {
    loop {
        let slab_bytes = slots * entry_bytes;
        match try_allocate(slab_bytes) {
            Ok(value) => return Ok((slots, slab_bytes, value)),
            Err(LoaderError::Capacity(_)) if slots > 1 => slots = (slots / 2).max(1),
            Err(error) => return Err(error),
        }
    }
}

/// RAII-owned slab-pooled exclusive mapping `entry_id -> (slab, slot)` for one `StateCache`.
pub struct HostStateMap {
    pub(in crate::host_store) store: Arc<HostStore>,
    pub(in crate::host_store) reservation_id: u64,
    pub(in crate::host_store) max_entries: usize,
    pub(in crate::host_store) entry_bytes: usize,
    target_slab_slots: usize,
    inner: Mutex<StateMapInner>,
}

impl HostStateMap {
    pub fn new(store: Arc<HostStore>, max_entries: usize, entry_bytes: usize) -> Result<Self> {
        if max_entries == 0 || max_entries > i32::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "HostStateMap max_entries ({max_entries}) must be in 1..={}",
                i32::MAX
            )));
        }
        if entry_bytes == 0
            || !entry_bytes.is_multiple_of(4)
            || checked_align_span(entry_bytes).is_none()
        {
            return Err(LoaderError::InvalidArgument(format!(
                "HostStateMap entry_bytes ({entry_bytes}) must be a positive multiple of 4 within aligned span bounds"
            )));
        }
        let target_bytes = TARGET_STATE_SLAB_BYTES.min(store.chunk_bytes());
        Ok(Self {
            reservation_id: store.allocate_state_reservation_id(),
            store,
            max_entries,
            entry_bytes,
            target_slab_slots: (target_bytes / entry_bytes).clamp(1, max_entries),
            inner: Mutex::new(StateMapInner {
                locations: vec![SlotLocation::EMPTY; max_entries],
                slabs: Vec::new(),
                live_entries: 0,
                reserved_entries: 0,
            }),
        })
    }

    pub(in crate::host_store) fn lock_inner(&self) -> MutexGuard<'_, StateMapInner> {
        self.inner.lock()
    }

    #[must_use]
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[must_use]
    pub const fn entry_bytes(&self) -> usize {
        self.entry_bytes
    }

    /// Declare how many entries this map may spill into `HostStore` while loaded (`0` releases).
    pub fn set_pinned_reservation(&self, num_entries: usize) {
        let clamped = num_entries.min(self.max_entries);
        self.inner.lock().reserved_entries = clamped;
        if clamped == 0 {
            self.store.clear_state_reservation(self.reservation_id);
            return;
        }
        let slab_slots = self.target_slab_slots.min(clamped);
        let align = |n: usize| checked_align_span(n).unwrap_or(0);
        let aligned_slab = align(slab_slots.saturating_mul(self.entry_bytes));
        let tail = clamped % slab_slots;
        let tail_bytes = if tail > 0 {
            align(tail.saturating_mul(self.entry_bytes))
        } else {
            0
        };
        self.store.set_state_reservation(
            self.reservation_id,
            align(self.entry_bytes),
            aligned_slab,
            (clamped / slab_slots)
                .saturating_mul(aligned_slab)
                .saturating_add(tail_bytes),
        );
    }

    #[must_use]
    pub fn num_entries(&self) -> usize {
        self.inner.lock().live_entries
    }

    #[must_use]
    pub fn ram_bytes(&self) -> usize {
        self.num_entries().saturating_mul(self.entry_bytes)
    }

    #[must_use]
    pub fn live_ids(&self) -> Vec<usize> {
        self.inner
            .lock()
            .locations
            .iter()
            .enumerate()
            .filter_map(|(i, loc)| (!loc.is_empty()).then_some(i))
            .collect()
    }

    #[cfg(test)]
    pub(in crate::host_store) fn first_slab_entry_id(&self) -> Option<EntryId> {
        self.inner
            .lock()
            .slabs
            .iter()
            .flatten()
            .next()
            .map(|s| s.entry_id)
    }

    #[cfg(test)]
    pub(in crate::host_store) fn num_live_slabs(&self) -> usize {
        self.inner.lock().slabs.iter().flatten().count()
    }

    #[cfg(test)]
    pub(in crate::host_store) fn total_in_flight_writes(&self) -> usize {
        self.inner
            .lock()
            .slabs
            .iter()
            .flatten()
            .map(StateSlab::in_flight_writes)
            .sum()
    }

    pub(in crate::host_store) fn desired_slab_slots(
        &self,
        inner: &StateMapInner,
        min_needed: usize,
    ) -> usize {
        let cap: usize = inner
            .slabs
            .iter()
            .flatten()
            .map(|s| s.capacity as usize)
            .sum();
        let desired = if inner.reserved_entries > 0 {
            inner.reserved_entries.saturating_sub(cap).max(min_needed)
        } else {
            min_needed
        };
        desired.clamp(1, self.target_slab_slots)
    }

    /// Allocate a non-blocking state slab inside `RamCache` (for `MailboxStager` bounce evicts).
    pub(in crate::host_store) fn allocate_slab_nonblocking(
        &self,
        inner: &mut StateMapInner,
        guard: &mut RamCache,
        min_needed: usize,
    ) -> Result<u32> {
        let desired = self.desired_slab_slots(inner, min_needed);
        let (slots, slab_bytes, id) =
            allocate_halving_slots(desired, self.entry_bytes, |slab_bytes| {
                match guard.allocate_state_slab(
                    slab_bytes,
                    false,
                    self.reservation_id,
                    false,
                    false,
                    &[],
                )? {
                    CacheStep::Done(id) => Ok(id),
                    CacheStep::NeedPinnedChunk(_) => Err(LoaderError::State(
                        "unexpected NeedPinnedChunk in mailbox worker".into(),
                    )),
                }
            })?;
        Ok(inner.insert_slab(StateSlab::new(id, slots, slab_bytes)))
    }

    fn validate_batch(&self, ids: &[usize], byte_len: usize, label: &str) -> Result<()> {
        let expected = ids.len().checked_mul(self.entry_bytes).ok_or_else(|| {
            LoaderError::InvalidArgument("state batch byte length overflow".into())
        })?;
        if byte_len != expected {
            return Err(LoaderError::InvalidArgument(format!(
                "{label} ({byte_len}B) != len(ids) * entry_bytes ({expected}B)"
            )));
        }
        for &id in ids {
            if id >= self.max_entries {
                return Err(LoaderError::InvalidArgument(format!(
                    "state entry_id {id} out of range [0, {})",
                    self.max_entries
                )));
            }
        }
        Ok(())
    }

    /// Insert or overwrite a batch of entries in `HostStore` (step-boundary operation).
    /// Returns logical entry IDs newly inserted (excluding in-place overwrites).
    pub fn put_batch(&self, ids: &[usize], data: &[u8], cooled: bool) -> Result<Vec<usize>> {
        self.validate_batch(ids, data.len(), "state payload length")?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        // Pre-allocate needed slabs strictly outside `self.inner` and `self.store.cache()` locks.
        let mut pending = {
            let inner = self.inner.lock();
            let unique_new = if ids.len() == 1 {
                usize::from(inner.locations[ids[0]].is_empty())
            } else {
                let mut seen = HashSet::with_capacity(ids.len());
                ids.iter()
                    .filter(|&&id| inner.locations[id].is_empty() && seen.insert(id))
                    .count()
            };
            let free: usize = inner
                .slabs
                .iter()
                .flatten()
                .filter(|s| s.is_idle())
                .map(StateSlab::free_count)
                .sum();
            unique_new.saturating_sub(free)
        };

        let mut allocated = Vec::new();
        while pending > 0 {
            let want = pending.clamp(1, self.target_slab_slots);
            match allocate_halving_slots(want, self.entry_bytes, |bytes| {
                self.store
                    .allocate_state_slab_blocking(bytes, cooled, self.reservation_id)
            }) {
                Ok((slots, slab_bytes, id)) => {
                    allocated.push(StateSlab::new(id, slots, slab_bytes));
                    pending = pending.saturating_sub(slots);
                }
                Err(error) => {
                    if !allocated.is_empty() {
                        let mut guard = self.store.cache().lock();
                        for slab in allocated {
                            guard.delete_state_no_gpu_api(slab.entry_id);
                        }
                    }
                    return Err(error);
                }
            }
        }

        let mut inner = self.inner.lock();
        for slab in allocated {
            inner.insert_slab(slab);
        }

        let mut guard = self.store.cache().lock();
        let mut writer = SlabWriter::new(self.entry_bytes, Some(cooled), true);
        let mut newly_inserted = Vec::new();
        for (index, &entry_id) in ids.iter().enumerate() {
            let src = data[index * self.entry_bytes..].as_ptr();
            // SAFETY: `src` points to `entry_bytes` of `data` (disjoint from `RamCache`), and
            // `guard` stays locked with zero allocations/evictions.
            match unsafe {
                writer.write_entry(&mut inner, &mut guard, entry_id, src, |_, _| {
                    Err(LoaderError::Capacity(
                        "HostStateMap slab slots exhausted during put_batch".into(),
                    ))
                })
            } {
                Ok(true) => newly_inserted.push(entry_id),
                Ok(false) => {}
                Err(error) => {
                    for id in newly_inserted {
                        inner.remove_entry(id);
                    }
                    inner.release_empty_slabs(&mut guard);
                    return Err(error);
                }
            }
        }
        if !newly_inserted.is_empty() {
            guard.record_state_stats(newly_inserted.len(), 0, self.entry_bytes);
        }
        inner.release_empty_slabs(&mut guard);
        Ok(newly_inserted)
    }

    pub fn put_bytes(&self, entry_id: usize, data: &[u8], cooled: bool) -> Result<bool> {
        Ok(!self.put_batch(&[entry_id], data, cooled)?.is_empty())
    }

    /// Non-destructively read a batch of logical IDs into `destination` (step-boundary operation).
    pub fn read_batch_into(&self, ids: &[usize], destination: &mut [u8]) -> Result<Vec<bool>> {
        self.validate_batch(ids, destination.len(), "state destination length")?;
        let mut present = Vec::with_capacity(ids.len());
        if ids.is_empty() {
            return Ok(present);
        }
        let inner = self.inner.lock();
        let mut guard = self.store.cache().lock();
        let mut cached: Option<(u32, *const u8, usize)> = None;

        for (index, &entry_id) in ids.iter().enumerate() {
            let loc = inner.locations[entry_id];
            if loc.is_empty() {
                present.push(false);
                continue;
            }
            let (base, slab_bytes) = if let Some((idx, base, bytes)) = cached
                && idx == loc.slab_index
            {
                (base, bytes)
            } else {
                let slab_id = inner.slabs[loc.slab_index as usize]
                    .as_ref()
                    .expect("live slab")
                    .entry_id;
                let resolved = guard.resolve_readable_state_slab(slab_id)?;
                cached = Some((loc.slab_index, resolved.0, resolved.1));
                resolved
            };
            let offset = (loc.slot_index as usize) * self.entry_bytes;
            debug_assert!(offset + self.entry_bytes <= slab_bytes);
            let dst = &mut destination[index * self.entry_bytes..(index + 1) * self.entry_bytes];
            // SAFETY: `guard` keeps slabs live and immutable; `dst` is disjoint from `RamCache`.
            unsafe {
                std::ptr::copy_nonoverlapping(base.add(offset), dst.as_mut_ptr(), self.entry_bytes);
            }
            present.push(true);
        }
        Ok(present)
    }

    pub fn read_bytes_into(&self, entry_id: usize, destination: &mut [u8]) -> Result<bool> {
        Ok(self.read_batch_into(&[entry_id], destination)?[0])
    }

    /// Pack the sparsest idle slab into other idle slabs whenever they can absorb it completely.
    fn compact_sparse_slabs_locked(&self, inner: &mut StateMapInner, guard: &mut RamCache) {
        loop {
            let (mut live_slabs, mut total_free, mut sparsest) = (0usize, 0usize, None);
            for (i, slab) in inner.slabs.iter().enumerate() {
                let Some(s) = slab.as_ref().filter(|s| s.live_count > 0 && s.is_idle()) else {
                    continue;
                };
                live_slabs += 1;
                total_free += s.free_count();
                if sparsest.is_none_or(|(_, best)| (s.live_count as usize) < best) {
                    sparsest = Some((i, s.live_count as usize));
                }
            }
            let Some((victim_idx, victim_live)) = sparsest.filter(|_| live_slabs >= 2) else {
                break;
            };
            let victim = inner.slabs[victim_idx].as_ref().expect("victim slab");
            if total_free.saturating_sub(victim.free_count()) < victim_live {
                break;
            }
            let Ok((victim_base, victim_bytes)) =
                guard.resolve_readable_state_slab(victim.entry_id)
            else {
                break;
            };

            let mut writer = SlabWriter::new(self.entry_bytes, None, true);
            let mut moved_all = true;
            for entry_index in 0..inner.locations.len() {
                let loc = inner.locations[entry_index];
                if loc.slab_index != victim_idx as u32 {
                    continue;
                }
                let src_offset = (loc.slot_index as usize) * self.entry_bytes;
                debug_assert!(src_offset + self.entry_bytes <= victim_bytes);
                // SAFETY: `exclude = Some(victim_idx)` guarantees a disjoint destination slab;
                // `guard` stays locked with zero allocations or evictions across the loop.
                let Ok(Some(dst)) = (unsafe {
                    writer.write_free_slot(
                        inner,
                        guard,
                        victim_base.add(src_offset),
                        Some(victim_idx as u32),
                    )
                }) else {
                    moved_all = false;
                    break;
                };
                inner.commit_slot(entry_index, dst);
            }
            inner.release_empty_slabs(guard);
            if !moved_all {
                break;
            }
        }
    }

    pub fn delete(&self, ids: &[usize]) {
        if ids.is_empty() {
            return;
        }
        let mut inner = self.inner.lock();
        let deleted = ids.iter().filter(|&&id| inner.remove_entry(id)).count();
        if deleted == 0 {
            return;
        }
        let mut guard = self.store.cache().lock();
        guard.record_state_stats(0, deleted, self.entry_bytes);
        inner.release_empty_slabs(&mut guard);
        self.compact_sparse_slabs_locked(&mut inner, &mut guard);
    }

    pub fn cool_all(&self) {
        let ids: Vec<EntryId> = self
            .inner
            .lock()
            .slabs
            .iter()
            .flatten()
            .map(|s| s.entry_id)
            .collect();
        if !ids.is_empty() {
            self.store.cool_entries(&ids);
        }
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        let old_live = inner.live_entries;
        if old_live > 0 {
            inner.locations.fill(SlotLocation::EMPTY);
            inner.live_entries = 0;
        }
        let slab_ids: Vec<EntryId> = inner
            .slabs
            .drain(..)
            .flatten()
            .map(|s| s.entry_id)
            .collect();
        if old_live == 0 && slab_ids.is_empty() {
            return;
        }
        let mut guard = self.store.cache().lock();
        if old_live > 0 {
            guard.record_state_stats(0, old_live, self.entry_bytes);
        }
        for slab_id in slab_ids {
            guard.delete_state_no_gpu_api(slab_id);
        }
    }
}

impl Drop for HostStateMap {
    fn drop(&mut self) {
        self.store.clear_state_reservation(self.reservation_id);
        self.clear();
    }
}
