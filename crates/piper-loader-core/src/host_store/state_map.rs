//! Standalone RAII-owned exclusive state store (`HostStateMap`) for `StateCache`.
//!
//! Owns direct GPU-pinned fixed-size chunks (`PinnedHostRegion`, UVA zero-copy when supported)
//! plus exact-sized pageable overflow (`HashMap<usize, Arc<[u8]>>`) with independent host
//! budgets—completely decoupled from `HostStore::RamCache` (zero mutex contention with weights).
//!
//! Concurrency & Tier-1 lifetime invariants:
//! - Single private lock (`HostStateMap::inner`); all GPU pinning (`allocate_pinned_host`) and
//!   pinned chunk deallocation happen strictly outside `inner.lock()`.
//! - `StateMapInner`, `StateChunk`, and `SlotLocation` are private to `state_map`; worker
//!   exchanges go through `stage_exchange` / `commit_exchange` / `abort_exchange`.
//! - Leak-over-UAF: `StateChunk::drop` leaks backing memory if `active_leases > 0` or
//!   `in_flight_writes > 0`.

mod chunk;
mod exchange;

use std::sync::Arc;

use parking_lot::Mutex;

use self::chunk::{
    SlotLocation, StateChunk, StateMapInner, allocate_halving, compact_pinned_locked,
    max_slots_in_budget,
};
pub(in crate::host_store) use self::exchange::{
    PendingStateExchange, StateBounceBuffer, StateExchangeScratch,
};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuRuntime;
use crate::host_memory::{checked_align_span, resolve_default_ram_budgets, validate_host_range};

/// 2 MiB target chunk matches Linux THP alignment while keeping compaction overhead small.
const TARGET_STATE_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Standalone RAII-owned exclusive mapping `entry_id -> pinned chunk slot | pageable buffer`.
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
        self.inner
            .lock()
            .pageable
            .len()
            .saturating_mul(self.entry_bytes)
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

    #[inline]
    pub(self) fn pageable_free_slots(&self, inner: &StateMapInner) -> usize {
        (self.max_pageable_bytes / self.entry_bytes).saturating_sub(inner.pageable.len())
    }

    pub(self) fn capacity_error(&self, inner: &StateMapInner, shortfall: usize) -> LoaderError {
        LoaderError::Capacity(format!(
            "StateCache host RAM capacity exhausted (shortfall={shortfall} entries of {}B, \
             pinned={}B/{}B, pageable={}B/{}B)",
            self.entry_bytes,
            inner.pinned_allocated_bytes,
            self.max_pinned_bytes,
            inner.pageable.len().saturating_mul(self.entry_bytes),
            self.max_pageable_bytes,
        ))
    }

    /// Allocate up to `want_slots` of GPU-pinned chunks strictly outside `inner.lock()`.
    fn allocate_pinned_chunks_outside_lock(
        &self,
        mut want_slots: usize,
        mut remaining_budget: usize,
    ) -> Vec<StateChunk> {
        let Some(runtime) = self.runtime.as_ref() else {
            return Vec::new();
        };
        let mut allocated = Vec::new();
        while want_slots > 0 {
            let max_fit = max_slots_in_budget(remaining_budget, self.entry_bytes);
            if max_fit == 0 {
                break;
            }
            let target = want_slots.min(self.target_chunk_slots).min(max_fit);
            match allocate_halving(target, self.entry_bytes, |bytes| {
                Arc::clone(runtime).allocate_pinned_host(bytes)
            }) {
                Ok(memory) => {
                    let chunk = StateChunk::new(memory, self.entry_bytes, self.max_entries);
                    let actual_slots = chunk.capacity as usize;
                    remaining_budget = remaining_budget.saturating_sub(chunk.allocated_bytes());
                    allocated.push(chunk);
                    want_slots = want_slots.saturating_sub(actual_slots);
                }
                Err(_) => break,
            }
        }
        allocated
    }

    fn install_pinned_chunks_locked(
        &self,
        inner: &mut StateMapInner,
        chunks: Vec<StateChunk>,
    ) -> Vec<StateChunk> {
        let mut rejected = Vec::new();
        for chunk in chunks {
            let bytes = chunk.allocated_bytes();
            if inner
                .pinned_allocated_bytes
                .checked_add(bytes)
                .is_some_and(|total| total <= self.max_pinned_bytes)
            {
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
                inner.take_empty_chunks()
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
                .map(|chunk| chunk.capacity as usize)
                .sum();
            (
                clamped.saturating_sub(existing_pinned_slots),
                self.max_pinned_bytes
                    .saturating_sub(inner.pinned_allocated_bytes),
            )
        };

        let fresh = self.allocate_pinned_chunks_outside_lock(want_slots, remaining_budget);
        let retired = {
            let mut inner = self.inner.lock();
            let mut retired = if inner.reserved_entries > 0 {
                let rejected = self.install_pinned_chunks_locked(&mut inner, fresh);
                let mut pageable_ids: Vec<usize> = inner.pageable.keys().copied().collect();
                pageable_ids.sort_unstable();
                for entry_id in pageable_ids {
                    let Some(dst_idx) = inner.find_idle_free_pinned(None, false) else {
                        break;
                    };
                    if let Some(bytes) = inner.pageable.get(&entry_id).cloned() {
                        // SAFETY: `bytes` is a live `entry_bytes` buffer disjoint from pinned chunks.
                        unsafe {
                            inner.write_new_pinned_slot(
                                dst_idx,
                                entry_id,
                                bytes.as_ptr(),
                                self.entry_bytes,
                            );
                        }
                    }
                }
                rejected
            } else {
                fresh
            };
            compact_pinned_locked(&mut inner, self.entry_bytes);
            retired.extend(inner.take_empty_chunks());
            retired
        };
        drop(retired);
    }

    /// Clear pinned reservation, move live pinned chunks into pageable RAM (best-effort within
    /// `max_pageable_bytes`, never dropping live state), and unpin all emptied pinned chunks.
    pub fn release_pinned(&self) {
        let retired = {
            let mut inner = self.inner.lock();
            inner.reserved_entries = 0;
            compact_pinned_locked(&mut inner, self.entry_bytes);
            let mut pinned_chunks: Vec<(usize, usize)> = inner
                .chunks
                .iter()
                .enumerate()
                .filter_map(|(idx, maybe_chunk)| {
                    let chunk = maybe_chunk.as_ref()?;
                    (chunk.live_count > 0 && chunk.is_idle())
                        .then_some((chunk.live_count as usize, idx))
                })
                .collect();
            pinned_chunks.sort_unstable();
            let mut pageable_free = self.pageable_free_slots(&inner);
            for (live, chunk_idx) in pinned_chunks {
                if pageable_free < live {
                    break;
                }
                let copied: Result<Vec<(usize, Arc<[u8]>)>> = {
                    let chunk = inner.chunks[chunk_idx].as_ref().expect("live chunk");
                    let src_base = chunk.get_pointer();
                    chunk
                        .slot_owners
                        .iter()
                        .enumerate()
                        .filter(|&(_, &owner)| owner != u32::MAX)
                        .map(|(slot_idx, &owner)| {
                            // SAFETY: `src_base` is live under `&mut inner` for `capacity * entry_bytes`.
                            let buf = unsafe {
                                chunk::allocate_pageable_copy(
                                    src_base.add(slot_idx * self.entry_bytes),
                                    self.entry_bytes,
                                )?
                            };
                            Ok((owner as usize, buf))
                        })
                        .collect()
                };
                let Ok(copied) = copied else {
                    break;
                };
                for (entry_id, buf) in copied {
                    inner.remove_entry(entry_id);
                    inner.locations[entry_id] = SlotLocation::PAGEABLE;
                    inner.pageable.insert(entry_id, buf);
                    inner.live_entries += 1;
                }
                pageable_free -= live;
            }
            inner.take_empty_chunks()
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
    /// When `pageable` is `true`, prefers pageable entries first (falling back to pinned only if
    /// `max_pageable_bytes` cannot fit the batch). Returns logical IDs newly inserted.
    pub fn put_batch(&self, ids: &[usize], data: &[u8], pageable: bool) -> Result<Vec<usize>> {
        self.validate_batch(ids, data.len(), "state payload length")?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut fresh_pinned = Vec::new();
        let mut tried_pinned_alloc = false;
        loop {
            let (outcome, retired) = {
                let mut inner = self.inner.lock();
                let mut retired = self
                    .install_pinned_chunks_locked(&mut inner, std::mem::take(&mut fresh_pinned));
                let result =
                    self.try_put_batch_locked(&mut inner, ids, data, pageable, tried_pinned_alloc);
                if !matches!(result, Ok(PutStep::NeedPinned { .. })) {
                    retired.extend(inner.take_empty_chunks());
                }
                (result, retired)
            };
            drop(retired);
            match outcome? {
                PutStep::Done(inserted) => return Ok(inserted),
                PutStep::NeedPinned { need, budget } => {
                    fresh_pinned = self.allocate_pinned_chunks_outside_lock(need, budget);
                    tried_pinned_alloc = true;
                }
            }
        }
    }

    fn try_put_batch_locked(
        &self,
        inner: &mut StateMapInner,
        ids: &[usize],
        data: &[u8],
        pageable: bool,
        tried_pinned_alloc: bool,
    ) -> Result<PutStep> {
        let actual_new = inner.count_new_and_check_idle(ids.iter().copied())?;
        let pinned_free = inner.count_idle_pinned_free();
        let mut rem_pageable_free = self.pageable_free_slots(inner);
        let pinned_budget = self
            .max_pinned_bytes
            .saturating_sub(inner.pinned_allocated_bytes);
        let need_pinned = if pageable {
            actual_new
                .saturating_sub(rem_pageable_free)
                .saturating_sub(pinned_free)
        } else {
            actual_new.saturating_sub(pinned_free)
        };
        if need_pinned > 0
            && !tried_pinned_alloc
            && self.runtime.is_some()
            && max_slots_in_budget(pinned_budget, self.entry_bytes) > 0
        {
            return Ok(PutStep::NeedPinned {
                need: need_pinned,
                budget: pinned_budget,
            });
        }
        let total_free = pinned_free.saturating_add(rem_pageable_free);
        if actual_new > total_free {
            return Err(self.capacity_error(inner, actual_new - total_free));
        }

        let mut newly_inserted = Vec::with_capacity(actual_new);
        for (index, &entry_id) in ids.iter().enumerate() {
            let src = data[index * self.entry_bytes..].as_ptr();
            // SAFETY: `src` points to `entry_bytes` of `data`, disjoint from `HostStateMap`.
            if unsafe {
                inner.upsert_entry(
                    entry_id,
                    src,
                    self.entry_bytes,
                    pageable,
                    &mut rem_pageable_free,
                )?
            } {
                newly_inserted.push(entry_id);
            }
        }
        Ok(PutStep::Done(newly_inserted))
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
    /// `destination_bytes <= isize::MAX` bytes and disjoint from `HostStateMap` storage.
    pub unsafe fn read_batch_into_raw(
        &self,
        ids: &[usize],
        destination: *mut u8,
        destination_bytes: usize,
    ) -> Result<Vec<bool>> {
        validate_host_range(destination as usize, destination_bytes)?;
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
            let src_ptr = if loc.is_pageable() {
                inner.pageable[&entry_id].as_ptr()
            } else {
                let base = inner.chunks[loc.chunk_index as usize]
                    .as_ref()
                    .expect("live chunk")
                    .get_pointer();
                // SAFETY: `loc.slot_index < capacity`, so offset is in bounds of `chunk`.
                unsafe { base.add((loc.slot_index as usize) * self.entry_bytes) }
            };
            // SAFETY: `validate_batch` verified `ids.len() * entry_bytes == destination_bytes`,
            // `inner` lock keeps `src_ptr` live for `entry_bytes`, and caller guarantees
            // `destination` is exclusively writable and disjoint from `HostStateMap` storage.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_ptr,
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
            if ids.iter().filter(|&&id| inner.remove_entry(id)).count() == 0 {
                return;
            }
            compact_pinned_locked(&mut inner, self.entry_bytes);
            inner.take_empty_chunks()
        };
        drop(retired);
    }

    pub fn clear(&self) {
        let retired = {
            let mut inner = self.inner.lock();
            inner.clear_epoch = inner.clear_epoch.wrapping_add(1);
            if inner.live_entries > 0 {
                inner.locations.fill(SlotLocation::EMPTY);
                inner.pageable.clear();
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
                if kept_pinned_slots < reserved_entries {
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

enum PutStep {
    Done(Vec<usize>),
    NeedPinned { need: usize, budget: usize },
}

impl Drop for HostStateMap {
    fn drop(&mut self) {
        let retired = {
            let mut inner = self.inner.lock();
            inner.reserved_entries = 0;
            inner.live_entries = 0;
            inner.pinned_allocated_bytes = 0;
            inner.pageable.clear();
            std::mem::take(&mut inner.chunks)
        };
        drop(retired);
    }
}
