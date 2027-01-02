//! Standalone RAII-owned chunk-pooled exclusive state store (`HostStateMap`) for `StateCache`.
//!
//! Owns direct GPU-pinned (`PinnedHostRegion`, UVA zero-copy when supported) and OS pageable
//! (`AlignedRegion`) fixed-size chunks with independent host budgets—completely decoupled from
//! `HostStore::RamCache` (zero mutex contention with weight streaming).
//!
//! Concurrency & Tier-1 lifetime invariants:
//! - Single private lock (`HostStateMap::inner`); all GPU pinning (`allocate_pinned_host`) and
//!   chunk deallocation happen strictly outside `inner.lock()`.
//! - `StateMapInner`, `StateChunk`, and `SlotLocation` are private to `state_map`; worker
//!   exchanges go through `stage_exchange` / `commit_exchange` / `abort_exchange`.
//! - Leak-over-UAF: `StateChunk::drop` leaks backing memory if `active_leases > 0` or
//!   `in_flight_writes > 0`.

mod chunk;
mod exchange;

use std::collections::HashSet;
use std::sync::Arc;

use parking_lot::Mutex;

use self::chunk::{
    ChunkMemory, SlotLocation, StateChunk, StateMapInner, allocate_halving, compact_tier_locked,
    max_slots_in_budget, move_chunk_entries_to_tier,
};
pub(in crate::host_store) use self::exchange::{
    PendingStateExchange, StateBounceBuffer, StateExchangeScratch,
};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuRuntime;
use crate::host_memory::{AlignedRegion, checked_align_span, resolve_default_ram_budgets};

/// Outcome of one locked write attempt inside [`HostStateMap::run_with_chunk_allocation`].
pub(super) enum WriteStep<T> {
    Done(T),
    NeedSlots {
        primary_need: usize,
        primary_budget: usize,
        secondary_free: usize,
        secondary_budget: usize,
    },
}

/// 2 MiB target chunk matches Linux THP alignment while keeping compaction overhead small.
const TARGET_STATE_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Standalone RAII-owned chunk-pooled exclusive mapping `entry_id -> (chunk, slot)` for `StateCache`.
pub struct HostStateMap {
    runtime: Option<Arc<dyn GpuRuntime>>,
    pub(in crate::host_store) max_entries: usize,
    pub(in crate::host_store) entry_bytes: usize,
    max_pinned_bytes: usize,
    max_pageable_bytes: usize,
    target_chunk_slots: usize,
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
            target_chunk_slots: (TARGET_STATE_CHUNK_BYTES / entry_bytes).clamp(1, max_entries),
            inner: Mutex::new(StateMapInner::new(max_entries)),
        })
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
    pub(in crate::host_store) fn num_live_chunks(&self) -> usize {
        self.inner.lock().chunks.iter().flatten().count()
    }

    #[cfg(test)]
    pub(in crate::host_store) fn total_in_flight_writes(&self) -> usize {
        self.inner
            .lock()
            .chunks
            .iter()
            .flatten()
            .map(StateChunk::in_flight_writes)
            .sum()
    }

    #[cfg(test)]
    pub(in crate::host_store) fn acquire_first_chunk_lease_for_test(&self) -> Option<u32> {
        let mut inner = self.inner.lock();
        inner.chunks.iter_mut().enumerate().find_map(|(idx, slot)| {
            slot.as_mut().map(|chunk| {
                chunk.acquire_lease();
                idx as u32
            })
        })
    }

    #[cfg(test)]
    pub(in crate::host_store) fn release_chunk_lease_for_test(&self, chunk_index: usize) {
        let mut inner = self.inner.lock();
        if let Some(chunk) = inner.chunks.get_mut(chunk_index).and_then(Option::as_mut) {
            chunk.release_lease();
        }
    }

    #[cfg(test)]
    pub(in crate::host_store) fn get_chunk_free_count_for_test(
        &self,
        chunk_index: usize,
    ) -> Option<usize> {
        let inner = self.inner.lock();
        inner
            .chunks
            .get(chunk_index)
            .and_then(Option::as_ref)
            .map(StateChunk::free_count)
    }

    /// Allocate up to `want_slots` of pinned or pageable chunks.
    pub(self) fn allocate_chunks_outside_lock(
        &self,
        pinned: bool,
        mut want_slots: usize,
        mut remaining_budget: usize,
    ) -> (Vec<StateChunk>, usize) {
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
            let target = want_slots.min(self.target_chunk_slots).min(max_fit);
            let step = if pinned {
                let runtime = self.runtime.as_ref().expect("checked runtime");
                allocate_halving(target, self.entry_bytes, |bytes| {
                    Arc::clone(runtime)
                        .allocate_pinned_host(bytes)
                        .map(ChunkMemory::Pinned)
                })
            } else {
                allocate_halving(target, self.entry_bytes, |bytes| {
                    AlignedRegion::allocate(bytes).map(ChunkMemory::Pageable)
                })
            };
            match step {
                Ok((_, memory)) => {
                    let chunk = StateChunk::new(memory, self.entry_bytes, self.max_entries);
                    let actual_slots = chunk.capacity as usize;
                    remaining_budget = remaining_budget.saturating_sub(chunk.allocated_bytes());
                    allocated.push(chunk);
                    total_slots += actual_slots;
                    want_slots = want_slots.saturating_sub(actual_slots);
                }
                Err(_) => break,
            }
        }
        (allocated, total_slots)
    }

    pub(self) fn install_chunks_locked(
        &self,
        inner: &mut StateMapInner,
        chunks: Vec<StateChunk>,
    ) -> Vec<StateChunk> {
        let mut rejected = Vec::new();
        for chunk in chunks {
            let bytes = chunk.allocated_bytes();
            let (used, limit) = if chunk.is_pinned() {
                (inner.pinned_allocated_bytes, self.max_pinned_bytes)
            } else {
                (inner.pageable_allocated_bytes, self.max_pageable_bytes)
            };
            if used.checked_add(bytes).is_some_and(|total| total <= limit) {
                inner.insert_chunk(chunk);
            } else {
                rejected.push(chunk);
            }
        }
        rejected
    }

    /// Pre-reserve mapped pinned chunks for up to `num_entries` (clamped by `max_entries` and
    /// `max_pinned_bytes`) and promote any existing pageable entries into pinned chunks.
    /// Pass `0` to clear the reservation and trim empty pinned chunks.
    pub fn reserve_pinned(&self, num_entries: usize) {
        let clamped = num_entries.min(self.max_entries);
        if clamped == 0 {
            let retired = {
                let mut inner = self.inner.lock();
                inner.reserved_entries = 0;
                inner.take_empty_chunks(true)
            };
            drop(retired);
            return;
        }
        let (want_slots, remaining_budget) = {
            let mut inner = self.inner.lock();
            inner.reserved_entries = clamped;
            let existing_pinned_slots: usize = inner
                .chunks
                .iter()
                .flatten()
                .filter(|chunk| chunk.is_pinned())
                .map(|chunk| chunk.capacity as usize)
                .sum();
            (
                clamped.saturating_sub(existing_pinned_slots),
                self.max_pinned_bytes
                    .saturating_sub(inner.pinned_allocated_bytes),
            )
        };

        let (fresh, _) = self.allocate_chunks_outside_lock(true, want_slots, remaining_budget);
        let retired = {
            let mut inner = self.inner.lock();
            let mut retired = if inner.reserved_entries > 0 {
                let rejected = self.install_chunks_locked(&mut inner, fresh);
                for src_idx in 0..inner.chunks.len() {
                    if inner.chunks[src_idx].as_ref().is_some_and(|chunk| {
                        !chunk.is_pinned() && chunk.live_count > 0 && chunk.is_idle()
                    }) && !move_chunk_entries_to_tier(
                        &mut inner,
                        src_idx,
                        true,
                        false,
                        self.entry_bytes,
                    ) {
                        break;
                    }
                }
                compact_tier_locked(&mut inner, false, self.entry_bytes);
                rejected
            } else {
                fresh
            };
            compact_tier_locked(&mut inner, true, self.entry_bytes);
            retired.extend(inner.take_empty_chunks(true));
            retired
        };
        drop(retired);
    }

    /// Clear pinned reservation, move live pinned chunks into pageable RAM (best-effort within
    /// `max_pageable_bytes`, never dropping live state), and unpin all emptied pinned chunks.
    pub fn release_pinned(&self) {
        let (retired_empty, need_pageable, remaining_pageable) = {
            let mut inner = self.inner.lock();
            inner.reserved_entries = 0;
            let retired_empty = inner.take_empty_chunks(true);
            let pinned_live: usize = inner
                .chunks
                .iter()
                .flatten()
                .filter(|chunk| chunk.is_pinned() && chunk.is_idle())
                .map(|chunk| chunk.live_count as usize)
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
            self.allocate_chunks_outside_lock(false, need_pageable, remaining_pageable);
        let retired = {
            let mut inner = self.inner.lock();
            let mut retired = self.install_chunks_locked(&mut inner, fresh_pageable);
            compact_tier_locked(&mut inner, true, self.entry_bytes);
            let mut pinned_chunks: Vec<(usize, usize)> = inner
                .chunks
                .iter()
                .enumerate()
                .filter_map(|(idx, maybe_chunk)| {
                    let chunk = maybe_chunk.as_ref()?;
                    (chunk.is_pinned() && chunk.live_count > 0 && chunk.is_idle())
                        .then_some((chunk.live_count as usize, idx))
                })
                .collect();
            pinned_chunks.sort_unstable();
            let mut pageable_free = inner.count_idle_free(false);
            for (live, chunk_idx) in pinned_chunks {
                if pageable_free < live {
                    break;
                }
                if move_chunk_entries_to_tier(&mut inner, chunk_idx, false, false, self.entry_bytes)
                {
                    pageable_free -= live;
                }
            }
            compact_tier_locked(&mut inner, false, self.entry_bytes);
            retired.extend(inner.take_empty_chunks(true));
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

    /// Retry loop unifying locked writes with unlocked chunk allocation across `put_batch` and
    /// `commit_exchange` (immune to concurrent delete/put TOCTOU while never allocating under lock).
    pub(self) fn run_with_chunk_allocation<T>(
        &self,
        primary_pinned: bool,
        allow_secondary: bool,
        trim_pinned: bool,
        mut attempt: impl FnMut(&mut StateMapInner, bool) -> Result<WriteStep<T>>,
    ) -> Result<T> {
        let mut fresh = Vec::new();
        let mut allow_spill = !allow_secondary;
        loop {
            let (step, retired) = {
                let mut inner = self.inner.lock();
                let mut retired =
                    self.install_chunks_locked(&mut inner, std::mem::take(&mut fresh));
                let step = attempt(&mut inner, allow_spill);
                if !matches!(step, Ok(WriteStep::NeedSlots { .. })) {
                    retired.extend(inner.take_empty_chunks(trim_pinned));
                }
                (step, retired)
            };
            drop(retired);
            match step? {
                WriteStep::Done(value) => return Ok(value),
                WriteStep::NeedSlots {
                    primary_need,
                    primary_budget,
                    secondary_free,
                    secondary_budget,
                } => {
                    let mut remaining = primary_need;
                    let (chunks, got_primary) = self.allocate_chunks_outside_lock(
                        primary_pinned,
                        remaining,
                        primary_budget,
                    );
                    fresh.extend(chunks);
                    remaining = remaining.saturating_sub(got_primary);
                    if allow_secondary && remaining > secondary_free {
                        let (chunks, got_secondary) = self.allocate_chunks_outside_lock(
                            !primary_pinned,
                            remaining - secondary_free,
                            secondary_budget,
                        );
                        fresh.extend(chunks);
                        remaining = remaining.saturating_sub(secondary_free + got_secondary);
                    } else if allow_secondary {
                        remaining = 0;
                    }
                    if remaining > 0 {
                        drop(fresh);
                        let (retired_empty, error) = {
                            let mut inner = self.inner.lock();
                            let retired_empty = inner.take_empty_chunks(trim_pinned);
                            let error = LoaderError::Capacity(format!(
                                "StateCache host RAM capacity exhausted (shortfall={remaining} entries of {}B, \
                                 pinned={}B/{}B, pageable={}B/{}B)",
                                self.entry_bytes,
                                inner.pinned_allocated_bytes,
                                self.max_pinned_bytes,
                                inner.pageable_allocated_bytes,
                                self.max_pageable_bytes,
                            ));
                            (retired_empty, error)
                        };
                        drop(retired_empty);
                        return Err(error);
                    }
                    allow_spill = true;
                }
            }
        }
    }

    /// Insert or overwrite a batch of entries (step-boundary operation).
    /// When `pageable` is `true`, prefers pageable chunks first (falling back to pinned only if
    /// `max_pageable_bytes` cannot fit the batch). Returns logical IDs newly inserted.
    pub fn put_batch(&self, ids: &[usize], data: &[u8], pageable: bool) -> Result<Vec<usize>> {
        self.validate_batch(ids, data.len(), "state payload length")?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let primary_pinned = !pageable;
        self.run_with_chunk_allocation(primary_pinned, true, true, |inner, allow_spill| {
            let mut seen_new = HashSet::new();
            let mut actual_new = 0usize;
            for &entry_id in ids {
                let loc = inner.locations[entry_id];
                if loc.is_empty() {
                    if seen_new.insert(entry_id) {
                        actual_new += 1;
                    }
                } else if !inner.chunks[loc.chunk_index as usize]
                    .as_ref()
                    .is_some_and(StateChunk::is_idle)
                {
                    return Err(LoaderError::State(format!(
                        "state entry {entry_id} chunk is busy and cannot be overwritten"
                    )));
                }
            }
            let primary_free = inner.count_idle_free(primary_pinned);
            let secondary_free = inner.count_idle_free(!primary_pinned);
            let pin_budget = self
                .max_pinned_bytes
                .saturating_sub(inner.pinned_allocated_bytes);
            let page_budget = self
                .max_pageable_bytes
                .saturating_sub(inner.pageable_allocated_bytes);
            let (primary_budget, secondary_budget) = if primary_pinned {
                (pin_budget, page_budget)
            } else {
                (page_budget, pin_budget)
            };
            let primary_need = actual_new.saturating_sub(primary_free);
            let can_grow_primary =
                !allow_spill && max_slots_in_budget(primary_budget, self.entry_bytes) > 0;
            if primary_need > secondary_free || (primary_need > 0 && can_grow_primary) {
                return Ok(WriteStep::NeedSlots {
                    primary_need,
                    primary_budget,
                    secondary_free,
                    secondary_budget,
                });
            }

            let mut newly_inserted = Vec::with_capacity(actual_new);
            for (index, &entry_id) in ids.iter().enumerate() {
                let src = data[index * self.entry_bytes..].as_ptr();
                let existing = inner.locations[entry_id];
                if !existing.is_empty() {
                    // SAFETY: `src` points to `entry_bytes` of `data`, disjoint from chunks.
                    unsafe { inner.overwrite_slot(existing, src, self.entry_bytes) };
                } else {
                    let dst_idx = inner
                        .find_idle_free_chunk(primary_pinned)
                        .expect("verified idle free capacity");
                    // SAFETY: `src` points to `entry_bytes` of `data`, disjoint from chunks.
                    unsafe { inner.write_new_slot(dst_idx, entry_id, src, self.entry_bytes) };
                    newly_inserted.push(entry_id);
                }
            }
            Ok(WriteStep::Done(newly_inserted))
        })
    }

    #[cfg(test)]
    pub(in crate::host_store) fn put_bytes(
        &self,
        entry_id: usize,
        data: &[u8],
        pageable: bool,
    ) -> Result<bool> {
        Ok(!self.put_batch(&[entry_id], data, pageable)?.is_empty())
    }

    /// Non-destructively read a batch of logical IDs into `destination` (step-boundary operation).
    pub fn read_batch_into(&self, ids: &[usize], destination: &mut [u8]) -> Result<Vec<bool>> {
        // SAFETY: `destination` is an exclusively borrowed valid writable byte slice.
        unsafe { self.read_batch_into_raw(ids, destination.as_mut_ptr(), destination.len()) }
    }

    /// Non-destructively read a batch of logical IDs into a raw writable CPU pointer without
    /// materializing `&mut [u8]` over caller memory (safe even when `destination` is uninitialized
    /// such as `torch.empty`; absent entries leave destination bytes untouched).
    ///
    /// # Safety
    /// If `destination_bytes > 0`, `destination` must be non-null and exclusively writable for
    /// `destination_bytes <= isize::MAX` bytes and disjoint from `HostStateMap` chunks.
    pub unsafe fn read_batch_into_raw(
        &self,
        ids: &[usize],
        destination: *mut u8,
        destination_bytes: usize,
    ) -> Result<Vec<bool>> {
        if destination_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "destination_bytes exceeds isize::MAX".into(),
            ));
        }
        if destination_bytes > 0
            && (destination.is_null()
                || (destination as usize)
                    .checked_add(destination_bytes)
                    .is_none())
        {
            return Err(LoaderError::InvalidArgument(
                "destination pointer must be non-null and non-wrapping".into(),
            ));
        }
        self.validate_batch(ids, destination_bytes, "state destination length")?;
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
            let base = inner.chunks[loc.chunk_index as usize]
                .as_ref()
                .expect("live chunk")
                .get_pointer();
            let offset = (loc.slot_index as usize) * self.entry_bytes;
            // SAFETY: `validate_batch` verified `ids.len() * entry_bytes == destination_bytes`,
            // `inner` lock keeps `base` live for `entry_bytes` at `offset`, and caller guarantees
            // `destination` is exclusively writable and disjoint from `HostStateMap` chunks.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    base.add(offset),
                    destination.add(index * self.entry_bytes),
                    self.entry_bytes,
                );
            }
            present.push(true);
        }
        Ok(present)
    }

    #[cfg(test)]
    pub(in crate::host_store) fn read_bytes_into(
        &self,
        entry_id: usize,
        destination: &mut [u8],
    ) -> Result<bool> {
        Ok(self.read_batch_into(&[entry_id], destination)?[0])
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
            inner.take_empty_chunks(true)
        };
        drop(retired);
    }

    pub fn clear(&self) {
        let retired = {
            let mut inner = self.inner.lock();
            inner.clear_epoch = inner.clear_epoch.wrapping_add(1);
            if inner.live_entries > 0 {
                inner.locations.fill(SlotLocation::EMPTY);
                inner.live_entries = 0;
            }
            let mut retired = Vec::new();
            let reserved_entries = inner.reserved_entries;
            let mut kept_pinned_slots = 0usize;
            for idx in 0..inner.chunks.len() {
                let Some(chunk) = inner.chunks[idx].as_mut() else {
                    continue;
                };
                if chunk.active_leases > 0 || chunk.in_flight_writes > 0 {
                    // Remove leased chunk; `StateChunk::drop` leaks backing memory (leak-over-UAF)
                    // so `clear()` never spin-hangs and never reuses a leased chunk's slots.
                    if let Some(leaked) = inner.take_chunk(idx) {
                        retired.push(leaked);
                    }
                    continue;
                }
                if chunk.is_pinned() && kept_pinned_slots < reserved_entries {
                    chunk.reset_slots();
                    kept_pinned_slots += chunk.capacity as usize;
                } else if let Some(removed) = inner.take_chunk(idx) {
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
            std::mem::take(&mut inner.chunks)
        };
        drop(retired);
    }
}
