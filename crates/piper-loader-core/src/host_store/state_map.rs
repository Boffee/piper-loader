//! Standalone RAII-owned slab-pooled exclusive state store (`HostStateMap`) for `StateCache`.
//!
//! Owns direct GPU-pinned (`PinnedHostRegion`, UVA zero-copy when supported) and OS pageable
//! (`AlignedRegion`) fixed-size slabs with independent host budgets—completely decoupled from
//! `HostStore::RamCache` (zero mutex contention with weight streaming).
//!
//! Concurrency & Tier-1 lifetime invariants:
//! - Single lock (`HostStateMap::inner`); all GPU pinning (`allocate_pinned_host`) and slab
//!   deallocation happen strictly outside `inner.lock()`.
//! - `MailboxStager` worker threads never call GPU APIs: they only read/write pre-allocated
//!   pinned slabs (protected by per-slab `active_leases`), allocate OS pageable overflow slabs,
//!   and drop empty pageable slabs.
//! - Leak-over-UAF: `StateSlab::drop` leaks backing memory if `active_leases > 0`, so even a
//!   failed GPU `synchronize_device()` followed by `clear()` or `Drop` never unmaps live DMA.

mod slab;

use std::collections::HashSet;
use std::sync::Arc;

use parking_lot::{Mutex, MutexGuard};

use self::slab::{
    SlabMemory, allocate_halving, compact_tier_locked, max_slots_in_budget,
    move_slab_entries_to_tier,
};
pub(in crate::host_store) use self::slab::{SlotLocation, StateMapInner, StateSlab};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuRuntime;
use crate::host_memory::{AlignedRegion, checked_align_span, resolve_default_ram_budgets};

/// 2 MiB target slab matches Linux THP alignment while keeping compaction overhead small.
const TARGET_STATE_SLAB_BYTES: usize = 2 * 1024 * 1024;

/// Standalone RAII-owned slab-pooled exclusive mapping `entry_id -> (slab, slot)` for `StateCache`.
pub struct HostStateMap {
    runtime: Option<Arc<dyn GpuRuntime>>,
    pub(in crate::host_store) max_entries: usize,
    pub(in crate::host_store) entry_bytes: usize,
    max_pinned_bytes: usize,
    max_pageable_bytes: usize,
    target_slab_slots: usize,
    inner: Mutex<StateMapInner>,
}

impl HostStateMap {
    pub fn new(
        runtime: Option<Arc<dyn GpuRuntime>>,
        max_entries: usize,
        entry_bytes: usize,
        max_pinned_bytes: Option<usize>,
        max_pageable_bytes: Option<usize>,
    ) -> Result<Self> {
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
        let resolved_max_pinned = match max_pinned_bytes {
            Some(limit) => limit,
            None if runtime.is_some() => {
                let default_pinned = resolve_default_ram_budgets().0;
                if default_pinned > 0 {
                    default_pinned
                } else {
                    usize::MAX
                }
            }
            None => 0,
        };
        Ok(Self {
            runtime,
            max_entries,
            entry_bytes,
            max_pinned_bytes: resolved_max_pinned,
            max_pageable_bytes: max_pageable_bytes.unwrap_or(usize::MAX),
            target_slab_slots: (TARGET_STATE_SLAB_BYTES / entry_bytes).clamp(1, max_entries),
            inner: Mutex::new(StateMapInner::new(max_entries)),
        })
    }

    pub(in crate::host_store) fn lock_inner(&self) -> MutexGuard<'_, StateMapInner> {
        self.inner.lock()
    }

    pub(in crate::host_store) fn runtime(&self) -> Option<&Arc<dyn GpuRuntime>> {
        self.runtime.as_ref()
    }

    #[must_use]
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[must_use]
    pub const fn entry_bytes(&self) -> usize {
        self.entry_bytes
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
    pub fn pinned_ram_bytes(&self) -> usize {
        self.inner.lock().pinned_allocated_bytes
    }

    #[must_use]
    pub fn pageable_ram_bytes(&self) -> usize {
        self.inner.lock().pageable_allocated_bytes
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

    #[cfg(test)]
    pub(in crate::host_store) fn acquire_first_slab_lease_for_test(&self) -> Option<u32> {
        let mut inner = self.inner.lock();
        inner.slabs.iter_mut().enumerate().find_map(|(idx, slot)| {
            slot.as_mut().map(|slab| {
                slab.acquire_lease();
                idx as u32
            })
        })
    }

    /// Allocate up to `want_slots` of pinned or pageable slabs strictly outside `inner.lock()`.
    fn allocate_slabs_outside_lock(
        &self,
        pinned: bool,
        mut want_slots: usize,
        mut remaining_budget: usize,
    ) -> (Vec<StateSlab>, usize) {
        if want_slots == 0 || (pinned && self.runtime.is_none()) {
            return (Vec::new(), 0);
        }
        let mut allocated = Vec::new();
        let mut total_slots = 0usize;
        while want_slots > 0 {
            let max_fit = max_slots_in_budget(remaining_budget, self.entry_bytes);
            if max_fit == 0 {
                break;
            }
            let target = want_slots.min(self.target_slab_slots).min(max_fit);
            let step = if pinned {
                let runtime = self.runtime.as_ref().expect("checked runtime");
                allocate_halving(target, self.entry_bytes, |bytes| {
                    Arc::clone(runtime)
                        .allocate_pinned_host(bytes)
                        .map(SlabMemory::Pinned)
                })
            } else {
                allocate_halving(target, self.entry_bytes, |bytes| {
                    AlignedRegion::allocate(bytes).map(SlabMemory::Pageable)
                })
            };
            match step {
                Ok((_, memory)) => {
                    let slab = StateSlab::new(memory, self.entry_bytes, self.max_entries);
                    let actual_slots = slab.capacity as usize;
                    remaining_budget = remaining_budget.saturating_sub(slab.allocated_bytes());
                    allocated.push(slab);
                    total_slots += actual_slots;
                    want_slots = want_slots.saturating_sub(actual_slots);
                }
                Err(_) => break,
            }
        }
        (allocated, total_slots)
    }

    fn install_slabs_locked(
        &self,
        inner: &mut StateMapInner,
        slabs: Vec<StateSlab>,
    ) -> Vec<StateSlab> {
        let mut rejected = Vec::new();
        for slab in slabs {
            let bytes = slab.allocated_bytes();
            let (used, limit) = if slab.is_pinned() {
                (inner.pinned_allocated_bytes, self.max_pinned_bytes)
            } else {
                (inner.pageable_allocated_bytes, self.max_pageable_bytes)
            };
            if used.checked_add(bytes).is_some_and(|total| total <= limit) {
                inner.insert_slab(slab);
            } else {
                rejected.push(slab);
            }
        }
        rejected
    }

    /// Pre-reserve mapped pinned slabs for up to `num_entries` (clamped by `max_entries` and
    /// `max_pinned_bytes`) and promote any existing pageable entries into pinned slabs.
    /// Pass `0` to clear the reservation and trim empty pinned slabs.
    pub fn reserve_pinned(&self, num_entries: usize) {
        let clamped = num_entries.min(self.max_entries);
        if clamped == 0 {
            let retired = {
                let mut inner = self.inner.lock();
                inner.reserved_entries = 0;
                inner.take_empty_slabs(true)
            };
            drop(retired);
            return;
        }
        let (want_slots, remaining_budget) = {
            let mut inner = self.inner.lock();
            inner.reserved_entries = clamped;
            let existing_pinned_slots: usize = inner
                .slabs
                .iter()
                .flatten()
                .filter(|s| s.is_pinned())
                .map(|s| s.capacity as usize)
                .sum();
            (
                clamped.saturating_sub(existing_pinned_slots),
                self.max_pinned_bytes
                    .saturating_sub(inner.pinned_allocated_bytes),
            )
        };

        let (fresh, _) = self.allocate_slabs_outside_lock(true, want_slots, remaining_budget);
        let retired = {
            let mut inner = self.inner.lock();
            let mut retired = if inner.reserved_entries > 0 {
                let rejected = self.install_slabs_locked(&mut inner, fresh);
                for src_idx in 0..inner.slabs.len() {
                    if inner.slabs[src_idx]
                        .as_ref()
                        .is_some_and(|s| !s.is_pinned() && s.live_count > 0 && s.is_idle())
                        && !move_slab_entries_to_tier(
                            &mut inner,
                            src_idx,
                            true,
                            false,
                            self.entry_bytes,
                        )
                    {
                        break;
                    }
                }
                compact_tier_locked(&mut inner, false, self.entry_bytes);
                rejected
            } else {
                fresh
            };
            compact_tier_locked(&mut inner, true, self.entry_bytes);
            retired.extend(inner.take_empty_slabs(true));
            retired
        };
        drop(retired);
    }

    /// Clear pinned reservation, move live pinned slabs into pageable RAM (best-effort within
    /// `max_pageable_bytes`, never dropping live state), and unpin all emptied pinned slabs.
    pub fn release_pinned(&self) {
        let (retired_empty, need_pageable, remaining_pageable) = {
            let mut inner = self.inner.lock();
            inner.reserved_entries = 0;
            let retired_empty = inner.take_empty_slabs(true);
            let pinned_live: usize = inner
                .slabs
                .iter()
                .flatten()
                .filter(|s| s.is_pinned() && s.is_idle())
                .map(|s| s.live_count as usize)
                .sum();
            (
                retired_empty,
                pinned_live.saturating_sub(inner.count_idle_free(false)),
                self.max_pageable_bytes
                    .saturating_sub(inner.pageable_allocated_bytes),
            )
        };
        drop(retired_empty);

        let (fresh_pageable, _) =
            self.allocate_slabs_outside_lock(false, need_pageable, remaining_pageable);
        let retired = {
            let mut inner = self.inner.lock();
            let mut retired = self.install_slabs_locked(&mut inner, fresh_pageable);
            // Pack sparse idle pinned slabs first so any slab emptied by compaction releases
            // pinned RAM without spending pageable budget.
            compact_tier_locked(&mut inner, true, self.entry_bytes);
            let mut pinned_slabs: Vec<(usize, usize)> = inner
                .slabs
                .iter()
                .enumerate()
                .filter_map(|(idx, maybe_slab)| {
                    let slab = maybe_slab.as_ref()?;
                    (slab.is_pinned() && slab.live_count > 0 && slab.is_idle())
                        .then_some((slab.live_count as usize, idx))
                })
                .collect();
            pinned_slabs.sort_unstable();
            let mut pageable_free = inner.count_idle_free(false);
            for (live, slab_idx) in pinned_slabs {
                if pageable_free < live {
                    break;
                }
                if move_slab_entries_to_tier(&mut inner, slab_idx, false, false, self.entry_bytes) {
                    pageable_free -= live;
                }
            }
            compact_tier_locked(&mut inner, false, self.entry_bytes);
            retired.extend(inner.take_empty_slabs(true));
            retired
        };
        drop(retired);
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

    /// Insert or overwrite a batch of entries (step-boundary operation).
    /// When `pageable` is `true`, prefers pageable slabs first (falling back to pinned only if
    /// `max_pageable_bytes` cannot fit the batch). Returns logical IDs newly inserted.
    pub fn put_batch(&self, ids: &[usize], data: &[u8], pageable: bool) -> Result<Vec<usize>> {
        self.validate_batch(ids, data.len(), "state payload length")?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let primary_pinned = !pageable;

        let (unique_new, primary_free, secondary_free, primary_budget, secondary_budget) = {
            let inner = self.inner.lock();
            let unique_new = if ids.len() == 1 {
                usize::from(inner.locations[ids[0]].is_empty())
            } else {
                let mut seen = HashSet::with_capacity(ids.len());
                ids.iter()
                    .filter(|&&id| inner.locations[id].is_empty() && seen.insert(id))
                    .count()
            };
            let pin_b = self
                .max_pinned_bytes
                .saturating_sub(inner.pinned_allocated_bytes);
            let page_b = self
                .max_pageable_bytes
                .saturating_sub(inner.pageable_allocated_bytes);
            if primary_pinned {
                (
                    unique_new,
                    inner.count_idle_free(true),
                    inner.count_idle_free(false),
                    pin_b,
                    page_b,
                )
            } else {
                (
                    unique_new,
                    inner.count_idle_free(false),
                    inner.count_idle_free(true),
                    page_b,
                    pin_b,
                )
            }
        };

        let mut allocated = Vec::new();
        let mut need = unique_new.saturating_sub(primary_free);
        if need > 0 {
            let (slabs, got) =
                self.allocate_slabs_outside_lock(primary_pinned, need, primary_budget);
            allocated.extend(slabs);
            need = need.saturating_sub(got);
        }
        if need > 0 {
            need = need.saturating_sub(secondary_free);
            if need > 0 {
                let (slabs, got) =
                    self.allocate_slabs_outside_lock(!primary_pinned, need, secondary_budget);
                allocated.extend(slabs);
                need = need.saturating_sub(got);
            }
        }
        if need > 0 {
            drop(allocated);
            return Err(LoaderError::Capacity(format!(
                "StateCache host RAM capacity exhausted for {} new entries of {}B \
                 (max_pinned_bytes={}, max_pageable_bytes={})",
                unique_new, self.entry_bytes, self.max_pinned_bytes, self.max_pageable_bytes
            )));
        }

        let (result, retired) = {
            let mut inner = self.inner.lock();
            let mut retired = self.install_slabs_locked(&mut inner, allocated);
            let mut seen_new = HashSet::new();
            let mut actual_new = 0usize;
            let mut busy_error = None;
            for &entry_id in ids {
                let loc = inner.locations[entry_id];
                if loc.is_empty() {
                    if seen_new.insert(entry_id) {
                        actual_new += 1;
                    }
                } else if !inner.slabs[loc.slab_index as usize]
                    .as_ref()
                    .is_some_and(StateSlab::is_idle)
                {
                    busy_error = Some(LoaderError::State(format!(
                        "state entry {entry_id} slab is busy and cannot be overwritten"
                    )));
                    break;
                }
            }
            let total_idle_free = inner.count_idle_free(true) + inner.count_idle_free(false);
            let res = if let Some(err) = busy_error {
                Err(err)
            } else if total_idle_free < actual_new {
                Err(LoaderError::Capacity(format!(
                    "StateCache host RAM capacity exhausted for {actual_new} new entries of {}B",
                    self.entry_bytes
                )))
            } else {
                let mut newly_inserted = Vec::with_capacity(actual_new);
                for (index, &entry_id) in ids.iter().enumerate() {
                    let src = data[index * self.entry_bytes..].as_ptr();
                    let existing = inner.locations[entry_id];
                    if !existing.is_empty() {
                        // SAFETY: `src` points to `entry_bytes` of `data`, disjoint from slabs.
                        unsafe { inner.overwrite_slot(existing, src, self.entry_bytes) };
                    } else {
                        let dst_idx = inner
                            .find_idle_free_slab(primary_pinned)
                            .expect("verified idle free capacity");
                        // SAFETY: `src` points to `entry_bytes` of `data`, disjoint from slabs.
                        unsafe { inner.write_new_slot(dst_idx, entry_id, src, self.entry_bytes) };
                        newly_inserted.push(entry_id);
                    }
                }
                Ok(newly_inserted)
            };
            retired.extend(inner.take_empty_slabs(true));
            (res, retired)
        };
        drop(retired);
        result
    }

    pub fn put_bytes(&self, entry_id: usize, data: &[u8], pageable: bool) -> Result<bool> {
        Ok(!self.put_batch(&[entry_id], data, pageable)?.is_empty())
    }

    /// Non-destructively read a batch of logical IDs into `destination` (step-boundary operation).
    pub fn read_batch_into(&self, ids: &[usize], destination: &mut [u8]) -> Result<Vec<bool>> {
        self.validate_batch(ids, destination.len(), "state destination length")?;
        let mut present = Vec::with_capacity(ids.len());
        if ids.is_empty() {
            return Ok(present);
        }
        let inner = self.inner.lock();
        for (index, &entry_id) in ids.iter().enumerate() {
            let loc = inner.locations[entry_id];
            if loc.is_empty() {
                present.push(false);
                continue;
            }
            let base = inner.slabs[loc.slab_index as usize]
                .as_ref()
                .expect("live slab")
                .get_pointer();
            let offset = (loc.slot_index as usize) * self.entry_bytes;
            let dst = &mut destination[index * self.entry_bytes..(index + 1) * self.entry_bytes];
            // SAFETY: `inner` lock keeps `base` live for `entry_bytes` at `offset`; `dst` is disjoint.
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

    /// Zero-GPU-API bounce-evict entry writer for `MailboxStager` worker threads.
    ///
    /// # Safety
    /// `src` must point to `self.entry_bytes` readable bytes disjoint from `self`'s slabs.
    pub(in crate::host_store) unsafe fn write_entry_from_worker(
        &self,
        inner: &mut StateMapInner,
        entry_index: usize,
        src: *const u8,
        remaining_evicts: usize,
    ) -> Result<()> {
        let existing = inner.locations[entry_index];
        if !existing.is_empty() {
            if !inner.slabs[existing.slab_index as usize]
                .as_ref()
                .is_some_and(StateSlab::is_idle)
            {
                return Err(LoaderError::State(format!(
                    "state entry {entry_index} slab is busy during bounce evict"
                )));
            }
            // SAFETY: Caller guarantees `src` is readable and disjoint from slabs.
            unsafe { inner.overwrite_slot(existing, src, self.entry_bytes) };
            return Ok(());
        }
        let dst_idx = match inner.find_idle_free_slab(true) {
            Some(idx) => idx,
            None => {
                let remaining_budget = self
                    .max_pageable_bytes
                    .saturating_sub(inner.pageable_allocated_bytes);
                let max_fit = max_slots_in_budget(remaining_budget, self.entry_bytes);
                if max_fit == 0 {
                    return Err(LoaderError::Capacity(format!(
                        "StateCache host RAM capacity exhausted during eviction \
                         (pinned={}B/{}B, pageable={}B/{}B)",
                        inner.pinned_allocated_bytes,
                        self.max_pinned_bytes,
                        inner.pageable_allocated_bytes,
                        self.max_pageable_bytes
                    )));
                }
                let desired = remaining_evicts
                    .clamp(1, self.target_slab_slots)
                    .min(max_fit);
                let (_, region) = allocate_halving(desired, self.entry_bytes, |bytes| {
                    AlignedRegion::allocate(bytes)
                })?;
                inner.insert_slab(StateSlab::new(
                    SlabMemory::Pageable(region),
                    self.entry_bytes,
                    self.max_entries,
                ))
            }
        };
        // SAFETY: Caller guarantees `src` is readable and disjoint from slabs.
        unsafe { inner.write_new_slot(dst_idx, entry_index, src, self.entry_bytes) };
        Ok(())
    }

    pub fn delete(&self, ids: &[usize]) {
        if ids.is_empty() {
            return;
        }
        let retired = {
            let mut inner = self.inner.lock();
            let deleted = ids.iter().filter(|&&id| inner.remove_entry(id)).count();
            if deleted == 0 {
                return;
            }
            compact_tier_locked(&mut inner, true, self.entry_bytes);
            compact_tier_locked(&mut inner, false, self.entry_bytes);
            inner.take_empty_slabs(true)
        };
        drop(retired);
    }

    pub fn clear(&self) {
        let retired = {
            let mut inner = self.inner.lock();
            if inner.live_entries > 0 {
                inner.locations.fill(SlotLocation::EMPTY);
                inner.live_entries = 0;
            }
            let mut retired = Vec::new();
            let reserved_entries = inner.reserved_entries;
            let mut kept_pinned_slots = 0usize;
            for idx in 0..inner.slabs.len() {
                let Some(slab) = inner.slabs[idx].as_mut() else {
                    continue;
                };
                if slab.active_leases > 0 || slab.in_flight_writes() > 0 {
                    // Detach leased slab; `StateSlab::drop` leaks backing memory (leak-over-UAF)
                    // so `clear()` never spin-hangs and never reuses a leased slab's slots.
                    if let Some(leaked) = inner.take_slab(idx) {
                        retired.push(leaked);
                    }
                    continue;
                }
                if slab.is_pinned() && kept_pinned_slots < reserved_entries {
                    slab.reset_slots();
                    kept_pinned_slots += slab.capacity as usize;
                } else if let Some(removed) = inner.take_slab(idx) {
                    retired.push(removed);
                }
            }
            inner.trim_trailing_none();
            retired
        };
        drop(retired);
    }
}

impl Drop for HostStateMap {
    fn drop(&mut self) {
        let retired = {
            let mut inner = self.inner.lock();
            inner.reserved_entries = 0;
            inner.live_entries = 0;
            inner.pinned_allocated_bytes = 0;
            inner.pageable_allocated_bytes = 0;
            std::mem::take(&mut inner.slabs)
        };
        drop(retired);
    }
}
