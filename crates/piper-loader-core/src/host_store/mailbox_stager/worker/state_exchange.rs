//! Zero-GPU-API `ExclusiveState` exchange staging, abort, and post-done commit for
//! [`super::run_worker_loop`].

use std::sync::Arc;

use super::super::wire::BounceRegion;
use super::{ActiveExchange, RequestContext, SharedState};
use crate::error::{LoaderError, Result};
use crate::host_store::ram_cache::{EntryReadLease, MailboxReadHit, RamCache, RamTier};
use crate::host_store::state_map::{
    HostStateMap, SlabWriter, SlotLocation, StateMapInner, StateSlab, allocate_halving_slots,
};
use crate::host_store::{EntryId, HostStore};

/// Per-exchange state carried between stage and commit/abort (reused across loop iterations).
#[derive(Default)]
pub(super) struct PendingStateExchange {
    state_map: Option<Arc<HostStateMap>>,
    promoted_ids: Vec<usize>,
    direct_evicts: Vec<(usize, SlotLocation)>,
    bounce_evicts: Vec<(usize, usize)>,
}

impl PendingStateExchange {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn is_active(&self) -> bool {
        self.state_map.is_some()
    }

    fn clear(&mut self) {
        self.state_map = None;
        self.promoted_ids.clear();
        self.direct_evicts.clear();
        self.bounce_evicts.clear();
    }
}

#[derive(Clone, Copy, Default)]
struct SlabScratch {
    hit: Option<MailboxReadHit>,
    fetch_count: u32,
    leased: bool,
}

/// Reusable worker-thread scratch buffers so steady-state `ExclusiveState` exchanges perform
/// zero heap allocations.
#[derive(Default)]
pub(super) struct StateExchangeScratch {
    slabs: Vec<SlabScratch>,
    dirty: Vec<usize>,
    protect_ids: Vec<EntryId>,
    promoted_flags: Vec<u8>,
    host_copies: Vec<(*const u8, *mut u8)>,
    zero_fills: Vec<*mut u8>,
}

impl StateExchangeScratch {
    pub(super) fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self, num_slabs: usize) {
        for idx in self.dirty.drain(..) {
            if let Some(slot) = self.slabs.get_mut(idx) {
                *slot = SlabScratch::default();
            }
        }
        if self.slabs.len() < num_slabs {
            self.slabs.resize(num_slabs, SlabScratch::default());
        }
        self.protect_ids.clear();
        self.host_copies.clear();
        self.zero_fills.clear();
    }

    fn lease_slab<'a>(
        &mut self,
        store: &'a HostStore,
        guard: &mut RamCache,
        leases: &mut Vec<EntryReadLease<'a>>,
        slab_idx: usize,
        entry_id: EntryId,
    ) {
        if slab_idx >= self.slabs.len() {
            self.slabs.resize(slab_idx + 1, SlabScratch::default());
        }
        if !self.slabs[slab_idx].leased {
            self.slabs[slab_idx].leased = true;
            self.dirty.push(slab_idx);
            self.protect_ids.push(entry_id);
            leases.reserve(1);
            leases.push(EntryReadLease::acquire(store.cache(), guard, entry_id));
        }
    }
}

fn next_bounce_slot(
    region: &BounceRegion,
    cursor: &mut usize,
    entry_bytes: usize,
    label: &str,
) -> Result<(usize, *mut u8, u64)> {
    let idx = *cursor;
    let (host_ptr, dev_ptr, stride) = region.get_slot_pointers(0, idx)?;
    if entry_bytes > stride {
        return Err(LoaderError::InvalidArgument(format!(
            "ExclusiveState entry_bytes ({entry_bytes}) > {label} ({stride})"
        )));
    }
    *cursor += 1;
    Ok((idx, host_ptr, dev_ptr))
}

fn stage_fetches_locked<'a>(
    context: &RequestContext<'a, '_>,
    state_map: &HostStateMap,
    inner: &StateMapInner,
    guard: &mut RamCache,
    active: &mut ActiveExchange<'a>,
    scratch: &mut StateExchangeScratch,
) -> Result<()> {
    let entry_bytes = state_map.entry_bytes;
    // Resolve each fetched slab once and acquire ONE `EntryReadLease` per slab. Record actual
    // fetched bytes BEFORE `lookup_mailbox_read` so cooled pageable slabs promote on reload.
    for &slab_idx in &scratch.dirty {
        let slab = inner.slabs[slab_idx].as_ref().expect("live slab");
        let fetched_bytes = (scratch.slabs[slab_idx].fetch_count as usize)
            .saturating_mul(entry_bytes)
            .min(slab.slab_bytes);
        guard.record_access(slab.entry_id, fetched_bytes);
        let Some(hit) = guard.lookup_mailbox_read(
            slab.entry_id,
            slab.slab_bytes,
            &scratch.protect_ids,
            false,
            false,
        )?
        else {
            return Err(LoaderError::State(format!(
                "ExclusiveState slab EntryId {} missing from HostStore RAM",
                slab.entry_id.0
            )));
        };
        active.acquire_entry_lease(&context.shared.store, guard, slab.entry_id);
        scratch.slabs[slab_idx].hit = Some(hit);
    }

    let (mut bounce_cursor, mut pinned_hits, mut pageable_hits) = (0usize, 0u64, 0u64);
    for (position, &raw_id) in context.fetch_entries.iter().enumerate() {
        if raw_id < 0 {
            context.slot.write_source_pointer(0, position, 0);
            continue;
        }
        let entry_index = raw_id as usize;
        let loc = inner.locations[entry_index];
        if loc.is_empty() {
            let (_, dst_ptr, dev_ptr) = next_bounce_slot(
                &context.shared.bounce_fetch,
                &mut bounce_cursor,
                entry_bytes,
                "bounce stride",
            )?;
            scratch.zero_fills.push(dst_ptr);
            context.slot.write_source_pointer(0, position, dev_ptr);
            continue;
        }
        if scratch.promoted_flags[position] != 0 {
            active.state.promoted_ids.push(entry_index);
        }
        let offset = (loc.slot_index as usize) * entry_bytes;
        match scratch.slabs[loc.slab_index as usize]
            .hit
            .expect("resolved slab")
        {
            MailboxReadHit::MappedPinned { device_pointer } => {
                context
                    .slot
                    .write_source_pointer(0, position, device_pointer + offset as u64);
                pinned_hits += 1;
            }
            MailboxReadHit::HostCopy { host_pointer, tier } => {
                let (_, dst_ptr, dev_ptr) = next_bounce_slot(
                    &context.shared.bounce_fetch,
                    &mut bounce_cursor,
                    entry_bytes,
                    "bounce stride",
                )?;
                // SAFETY: `host_pointer` is protected by `active.read_leases` for `slab_bytes`.
                scratch
                    .host_copies
                    .push((unsafe { host_pointer.add(offset) }, dst_ptr));
                context.slot.write_source_pointer(0, position, dev_ptr);
                match tier {
                    RamTier::Pinned => pinned_hits += 1,
                    RamTier::Pageable => pageable_hits += 1,
                }
            }
        }
    }
    if pinned_hits > 0 || pageable_hits > 0 {
        guard.record_stats(pinned_hits, pageable_hits, 0);
    }
    Ok(())
}

struct MappedEvictCursor<'a, 'b> {
    store: &'a HostStore,
    state_map: &'b HostStateMap,
    scan_index: usize,
    current_slab: Option<(usize, u64)>,
}

impl<'a> MappedEvictCursor<'a, '_> {
    fn acquire_slot(
        &mut self,
        inner: &mut StateMapInner,
        guard: &mut RamCache,
        pending_evicts: usize,
        leases: &mut Vec<EntryReadLease<'a>>,
        scratch: &mut StateExchangeScratch,
    ) -> Result<Option<(SlotLocation, u64)>> {
        let entry_bytes = self.state_map.entry_bytes;

        // 1. Active mapped slab -> 2. scan existing mapped slabs -> 3. allocate fresh mapped slab.
        let claimed = if let Some((slab_idx, base_dev)) = self.current_slab
            && let Some(slot_index) = inner.slabs[slab_idx].as_mut().and_then(StateSlab::pop_free)
        {
            Some((slab_idx, slot_index, base_dev))
        } else {
            self.current_slab = None;
            let mut found = None;
            while self.scan_index < inner.slabs.len() {
                let slab_idx = self.scan_index;
                self.scan_index += 1;
                if let Some(slab) = inner.slabs[slab_idx]
                    .as_mut()
                    .filter(|s| s.free_count() > 0)
                    && let Some(base_dev) = guard.lookup_mapped_pinned_device_pointer(slab.entry_id)
                {
                    let (entry_id, slot_index) = (slab.entry_id, slab.pop_free().expect("free"));
                    scratch.lease_slab(self.store, guard, leases, slab_idx, entry_id);
                    found = Some((slab_idx, slot_index, base_dev));
                    break;
                }
            }
            if found.is_none() {
                let desired = self.state_map.desired_slab_slots(inner, pending_evicts);
                let alloc = allocate_halving_slots(desired, entry_bytes, |slab_bytes| {
                    guard
                        .allocate_mapped_pinned_state_slab(
                            slab_bytes,
                            self.state_map.reservation_id,
                            &scratch.protect_ids,
                        )?
                        .ok_or_else(|| LoaderError::Capacity(String::new()))
                });
                match alloc {
                    Ok((slots, slab_bytes, (entry_id, base_dev))) => {
                        let mut slab = StateSlab::new(entry_id, slots, slab_bytes);
                        let slot_index = slab.pop_free().expect("slots >= 1");
                        let slab_idx = inner.insert_slab(slab) as usize;
                        scratch.lease_slab(self.store, guard, leases, slab_idx, entry_id);
                        self.scan_index = self.scan_index.max(slab_idx + 1);
                        found = Some((slab_idx, slot_index, base_dev));
                    }
                    Err(LoaderError::Capacity(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            if let Some((slab_idx, _, base_dev)) = found {
                self.current_slab = Some((slab_idx, base_dev));
            }
            found
        };

        Ok(claimed.map(|(slab_idx, slot_index, base_dev)| {
            (
                SlotLocation {
                    slab_index: slab_idx as u32,
                    slot_index,
                },
                base_dev + ((slot_index as usize) * entry_bytes) as u64,
            )
        }))
    }
}

fn stage_evicts_locked<'a>(
    context: &RequestContext<'a, '_>,
    state_map: &HostStateMap,
    inner: &mut StateMapInner,
    guard: &mut RamCache,
    valid_evicts: usize,
    active: &mut ActiveExchange<'a>,
    scratch: &mut StateExchangeScratch,
) -> Result<()> {
    let entry_bytes = state_map.entry_bytes;
    let bounce_evict = context.shared.bounce_evict.as_ref();
    let (mut bounce_cursor, mut done_evicts) = (0usize, 0usize);
    let mut direct_cursor = MappedEvictCursor {
        store: &context.shared.store,
        state_map,
        scan_index: 0,
        current_slab: None,
    };
    let mut direct_exhausted = !guard.has_mapped_pinned_chunk();

    for (position, &raw_id) in context.evict_entries.iter().enumerate() {
        if raw_id < 0 {
            context.slot.write_destination_pointer(0, position, 0);
            continue;
        }
        let entry_index = raw_id as usize;
        let pending_evicts = valid_evicts - done_evicts;
        done_evicts += 1;

        let direct = if direct_exhausted {
            None
        } else {
            let claimed = direct_cursor.acquire_slot(
                inner,
                guard,
                pending_evicts,
                &mut active.read_leases,
                scratch,
            )?;
            if claimed.is_none() {
                direct_exhausted = true;
            }
            claimed
        };

        if let Some((loc, dev_ptr)) = direct {
            active.state.direct_evicts.push((entry_index, loc));
            context.slot.write_destination_pointer(0, position, dev_ptr);
        } else {
            let region = bounce_evict.expect("validated bounce_evict");
            let (bounce_idx, _, dev_ptr) = next_bounce_slot(
                region,
                &mut bounce_cursor,
                entry_bytes,
                "evict bounce stride",
            )?;
            active.state.bounce_evicts.push((entry_index, bounce_idx));
            context.slot.write_destination_pointer(0, position, dev_ptr);
        }
    }
    Ok(())
}

/// Stage one `HostMailbox` `ExclusiveState` exchange in a single `inner` + `cache` lock pair.
pub(super) fn stage_exclusive_state<'a>(
    context: &RequestContext<'a, '_>,
    state_map: &Arc<HostStateMap>,
    active: &mut ActiveExchange<'a>,
    scratch: &mut StateExchangeScratch,
) -> Result<()> {
    if context.num_slabs != 1 {
        return Err(LoaderError::InvalidArgument(format!(
            "ExclusiveState requires num_slabs == 1, got {}",
            context.num_slabs
        )));
    }
    let max_entries = state_map.max_entries;
    let validate_ids = |ids: &[i32], kind: &str| -> Result<usize> {
        let mut valid = 0usize;
        for &raw_id in ids {
            if raw_id >= 0 {
                if (raw_id as usize) >= max_entries {
                    return Err(LoaderError::InvalidArgument(format!(
                        "ExclusiveState {kind} entry_index {raw_id} out of range [0, {max_entries})"
                    )));
                }
                valid += 1;
            }
        }
        Ok(valid)
    };
    validate_ids(context.fetch_entries, "fetch")?;
    let valid_evicts = validate_ids(context.evict_entries, "evict")?;
    if valid_evicts > 0 && context.shared.bounce_evict.is_none() {
        return Err(LoaderError::InvalidArgument(
            "MailboxStager was created with enable_evict=false".into(),
        ));
    }

    active.state.clear();
    active.state.state_map = Some(Arc::clone(state_map));
    context
        .slot
        .read_promoted_flags(context.fetch_entries.len(), &mut scratch.promoted_flags);

    let retired = {
        let mut inner = state_map.lock_inner();
        scratch.reset(inner.slabs.len());

        for &raw_id in context.fetch_entries {
            if raw_id < 0 {
                continue;
            }
            let loc = inner.locations[raw_id as usize];
            if !loc.is_empty() {
                let slab_idx = loc.slab_index as usize;
                let entry = &mut scratch.slabs[slab_idx];
                if !entry.leased {
                    entry.leased = true;
                    scratch.dirty.push(slab_idx);
                    scratch
                        .protect_ids
                        .push(inner.slabs[slab_idx].as_ref().expect("live slab").entry_id);
                }
                entry.fetch_count += 1;
            }
        }

        let mut guard = context.shared.store.cache().lock();
        if !context.fetch_entries.is_empty() {
            stage_fetches_locked(context, state_map, &inner, &mut guard, active, scratch)?;
        }
        if !context.evict_entries.is_empty() {
            stage_evicts_locked(
                context,
                state_map,
                &mut inner,
                &mut guard,
                valid_evicts,
                active,
                scratch,
            )?;
        }
        guard.take_retired_pageable()
    };
    drop(retired);

    let entry_bytes = state_map.entry_bytes;
    for &dst_ptr in &scratch.zero_fills {
        // SAFETY: Exclusive CPU ownership of `bounce_fetch` slot until `ack_sequence`.
        unsafe { std::ptr::write_bytes(dst_ptr, 0, entry_bytes) };
    }
    for &(src_ptr, dst_ptr) in &scratch.host_copies {
        // SAFETY: `src_ptr` is protected by `active.read_leases`; `dst_ptr` is a disjoint
        // `bounce_fetch` slot exclusively owned by CPU until `ack_sequence`.
        unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, entry_bytes) };
    }
    Ok(())
}

/// Abort an uncommitted `ExclusiveState` exchange (caller ensures GPU is idle on leased slabs).
pub(super) fn abort_exclusive_state(active: &mut ActiveExchange<'_>) {
    let Some(state_map) = active.state.state_map.take() else {
        return;
    };
    let retired = {
        let mut inner = state_map.lock_inner();
        let mut guard = state_map.store.cache().lock();
        for lease in active.read_leases.drain(..) {
            lease.release_locked(&mut guard);
        }
        for (_, loc) in active.state.direct_evicts.drain(..) {
            if let Some(slab) = inner
                .slabs
                .get_mut(loc.slab_index as usize)
                .and_then(Option::as_mut)
            {
                slab.push_free(loc.slot_index);
            }
        }
        inner.release_empty_slabs(&mut guard);
        guard.take_retired_pageable()
    };
    drop(retired);
    active.state.clear();
}

/// Finalize an `ExclusiveState` exchange after GPU `done_sequence` in one lock acquisition pair
/// (releasing leases and freeing promoted entries BEFORE draining evicted entries for ~1x RAM).
pub(super) fn finish_exclusive_state(
    shared: &SharedState,
    active: &mut ActiveExchange<'_>,
) -> Result<()> {
    let Some(state_map) = active.state.state_map.take() else {
        return Ok(());
    };
    let entry_bytes = state_map.entry_bytes;
    let (mut inserted, mut deleted, mut first_error) = (0usize, 0usize, None);

    let retired = {
        let mut inner = state_map.lock_inner();
        let mut guard = state_map.store.cache().lock();

        for lease in active.read_leases.drain(..) {
            lease.release_locked(&mut guard);
        }
        for &entry_index in &active.state.promoted_ids {
            deleted += usize::from(inner.remove_entry(entry_index));
        }
        for (entry_index, loc) in active.state.direct_evicts.drain(..) {
            deleted += usize::from(inner.commit_slot(entry_index, loc));
            inserted += 1;
        }

        if !active.state.bounce_evicts.is_empty() {
            if let Some(region) = shared.bounce_evict.as_ref() {
                let total = active.state.bounce_evicts.len();
                let mut writer = SlabWriter::new(entry_bytes, Some(false), false);
                for (pos, (entry_index, bounce_idx)) in
                    active.state.bounce_evicts.drain(..).enumerate()
                {
                    let res = region
                        .get_slot_pointers(0, bounce_idx)
                        .and_then(|(p, _, _)| {
                            // SAFETY: GPU signaled `done_sequence` (Acquire), so `p` is exclusively
                            // CPU-owned and disjoint from `RamCache`.
                            unsafe {
                                writer.write_entry(
                                    &mut inner,
                                    &mut guard,
                                    entry_index,
                                    p as *const u8,
                                    |i, g| state_map.allocate_slab_nonblocking(i, g, total - pos),
                                )
                            }
                        });
                    match res {
                        Ok(is_new) => inserted += usize::from(is_new),
                        Err(err) if first_error.is_none() => first_error = Some(err),
                        Err(_) => {}
                    }
                }
            } else {
                first_error = Some(LoaderError::State("missing bounce_evict buffer".into()));
                active.state.bounce_evicts.clear();
            }
        }

        if inserted != deleted {
            guard.record_state_stats(inserted, deleted, entry_bytes);
        }
        inner.release_empty_slabs(&mut guard);
        guard.take_retired_pageable()
    };
    drop(retired);
    active.state.clear();

    first_error.map_or(Ok(()), Err)
}
