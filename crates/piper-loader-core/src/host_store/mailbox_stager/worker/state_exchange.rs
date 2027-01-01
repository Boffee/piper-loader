//! Zero-GPU-API `ExclusiveState` exchange staging, abort, and post-done commit for
//! [`super::run_worker_loop`].
//!
//! Operates directly on [`HostStateMap`]'s owned pinned/pageable slabs under a single lock
//! (`HostStateMap::inner`) with zero dependency on `HostStore::RamCache`.

use std::sync::Arc;

use super::super::wire::BounceRegion;
use super::{ActiveExchange, RequestContext, SharedState};
use crate::error::{LoaderError, Result};
use crate::host_store::state_map::{HostStateMap, SlotLocation, StateMapInner, StateSlab};

/// Per-exchange state carried between stage and commit/abort (reused across loop iterations).
#[derive(Default)]
pub(super) struct PendingStateExchange {
    state_map: Option<Arc<HostStateMap>>,
    leased_slabs: Vec<(u32, u64)>,
    promoted_entries: Vec<(usize, SlotLocation, u64)>,
    direct_evicts: Vec<(usize, SlotLocation, u64)>,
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
        self.leased_slabs.clear();
        self.promoted_entries.clear();
        self.direct_evicts.clear();
        self.bounce_evicts.clear();
    }
}

/// Reusable worker-thread scratch buffers so steady-state `ExclusiveState` exchanges perform
/// zero heap allocations.
#[derive(Default)]
pub(super) struct StateExchangeScratch {
    leased: Vec<bool>,
    promoted_flags: Vec<u8>,
    host_copies: Vec<(*const u8, *mut u8)>,
    zero_fill: Option<*mut u8>,
}

impl StateExchangeScratch {
    pub(super) fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self, num_slabs: usize) {
        self.leased.clear();
        self.leased.resize(num_slabs, false);
        self.host_copies.clear();
        self.zero_fill = None;
    }

    fn lease_slab(
        &mut self,
        inner: &mut StateMapInner,
        leased_slabs: &mut Vec<(u32, u64)>,
        slab_idx: usize,
    ) -> u64 {
        let slab = inner.slabs[slab_idx].as_mut().expect("live slab");
        let slab_id = slab.id;
        if !self.leased[slab_idx] {
            self.leased[slab_idx] = true;
            leased_slabs.reserve(1);
            slab.acquire_lease();
            leased_slabs.push((slab_idx as u32, slab_id));
        }
        slab_id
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

fn stage_fetches_locked(
    context: &RequestContext<'_, '_>,
    entry_bytes: usize,
    inner: &mut StateMapInner,
    active: &mut ActiveExchange<'_>,
    scratch: &mut StateExchangeScratch,
) -> Result<()> {
    let mut bounce_cursor = 0usize;
    let mut zero_slot_dev_ptr: Option<u64> = None;
    for (position, &raw_id) in context.fetch_entries.iter().enumerate() {
        if raw_id < 0 {
            context.slot.write_source_pointer(0, position, 0);
            continue;
        }
        let entry_index = raw_id as usize;
        let loc = inner.locations[entry_index];
        if loc.is_empty() {
            // Share one read-only zero-filled bounce slot across all empty fetches in this exchange.
            let dev_ptr = match zero_slot_dev_ptr {
                Some(ptr) => ptr,
                None => {
                    let (_, dst_ptr, ptr) = next_bounce_slot(
                        &context.shared.bounce_fetch,
                        &mut bounce_cursor,
                        entry_bytes,
                        "bounce stride",
                    )?;
                    scratch.zero_fill = Some(dst_ptr);
                    zero_slot_dev_ptr = Some(ptr);
                    ptr
                }
            };
            context.slot.write_source_pointer(0, position, dev_ptr);
            continue;
        }
        let slab_idx = loc.slab_index as usize;
        let slab_id = scratch.lease_slab(inner, &mut active.state.leased_slabs, slab_idx);
        if scratch.promoted_flags[position] != 0 {
            active
                .state
                .promoted_entries
                .push((entry_index, loc, slab_id));
        }
        let slab = inner.slabs[slab_idx].as_ref().expect("live slab");
        let offset = (loc.slot_index as usize) * entry_bytes;
        if let Some(device_pointer) = slab.mapped_device_pointer() {
            context
                .slot
                .write_source_pointer(0, position, device_pointer + offset as u64);
        } else {
            let (_, dst_ptr, dev_ptr) = next_bounce_slot(
                &context.shared.bounce_fetch,
                &mut bounce_cursor,
                entry_bytes,
                "bounce stride",
            )?;
            // SAFETY: `slab` is protected by `active_leases > 0` until `done_sequence`
            // and `offset + entry_bytes <= slab.allocated_bytes()`.
            scratch
                .host_copies
                .push((unsafe { slab.get_pointer().add(offset) }, dst_ptr));
            context.slot.write_source_pointer(0, position, dev_ptr);
        }
    }
    Ok(())
}

fn acquire_mapped_evict_slot(
    inner: &mut StateMapInner,
    entry_bytes: usize,
    scan_index: &mut usize,
    current_slab: &mut Option<(usize, u64, u64)>,
    leased_slabs: &mut Vec<(u32, u64)>,
    scratch: &mut StateExchangeScratch,
) -> Option<(SlotLocation, u64, u64)> {
    let claimed = if let Some((slab_idx, slab_id, base_dev)) = *current_slab
        && let Some(slot_index) = inner.slabs[slab_idx].as_mut().and_then(StateSlab::pop_free)
    {
        Some((slab_idx, slab_id, slot_index, base_dev))
    } else {
        *current_slab = None;
        let mut found = None;
        while *scan_index < inner.slabs.len() {
            let slab_idx = *scan_index;
            *scan_index += 1;
            if let Some(slab) = inner.slabs[slab_idx]
                .as_mut()
                .filter(|s| s.free_count() > 0)
                && let Some(base_dev) = slab.mapped_device_pointer()
            {
                let slot_index = slab.pop_free().expect("checked free slot");
                let slab_id = scratch.lease_slab(inner, leased_slabs, slab_idx);
                found = Some((slab_idx, slab_id, slot_index, base_dev));
                *current_slab = Some((slab_idx, slab_id, base_dev));
                break;
            }
        }
        found
    };
    claimed.map(|(slab_idx, slab_id, slot_index, base_dev)| {
        (
            SlotLocation {
                slab_index: slab_idx as u32,
                slot_index,
            },
            slab_id,
            base_dev + ((slot_index as usize) * entry_bytes) as u64,
        )
    })
}

fn stage_evicts_locked(
    context: &RequestContext<'_, '_>,
    entry_bytes: usize,
    inner: &mut StateMapInner,
    active: &mut ActiveExchange<'_>,
    scratch: &mut StateExchangeScratch,
) -> Result<()> {
    let bounce_evict = context.shared.bounce_evict.as_ref();
    let mut bounce_cursor = 0usize;
    let mut scan_index = 0usize;
    let mut current_slab: Option<(usize, u64, u64)> = None;
    let mut direct_exhausted = false;

    for (position, &raw_id) in context.evict_entries.iter().enumerate() {
        if raw_id < 0 {
            context.slot.write_destination_pointer(0, position, 0);
            continue;
        }
        let entry_index = raw_id as usize;
        let direct = if direct_exhausted {
            None
        } else {
            let claimed = acquire_mapped_evict_slot(
                inner,
                entry_bytes,
                &mut scan_index,
                &mut current_slab,
                &mut active.state.leased_slabs,
                scratch,
            );
            if claimed.is_none() {
                direct_exhausted = true;
            }
            claimed
        };

        if let Some((loc, slab_id, dev_ptr)) = direct {
            active.state.direct_evicts.push((entry_index, loc, slab_id));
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

/// Stage one `HostMailbox` `ExclusiveState` exchange under a single `HostStateMap` lock.
pub(super) fn stage_exclusive_state(
    context: &RequestContext<'_, '_>,
    state_map: &Arc<HostStateMap>,
    active: &mut ActiveExchange<'_>,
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

    let entry_bytes = state_map.entry_bytes;
    {
        let mut inner = state_map.lock_inner();
        scratch.reset(inner.slabs.len());
        if !context.fetch_entries.is_empty() {
            stage_fetches_locked(context, entry_bytes, &mut inner, active, scratch)?;
        }
        if !context.evict_entries.is_empty() {
            stage_evicts_locked(context, entry_bytes, &mut inner, active, scratch)?;
        }
    }

    if let Some(dst_ptr) = scratch.zero_fill {
        // SAFETY: Exclusive CPU ownership of `bounce_fetch` slot until `ack_sequence`.
        unsafe { std::ptr::write_bytes(dst_ptr, 0, entry_bytes) };
    }
    for &(src_ptr, dst_ptr) in &scratch.host_copies {
        // SAFETY: `src_ptr` is protected by `active.state.leased_slabs` (`active_leases > 0`);
        // `dst_ptr` is a disjoint `bounce_fetch` slot exclusively owned by CPU until `ack_sequence`.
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
        for (slab_idx, slab_id) in active.state.leased_slabs.drain(..) {
            if let Some(slab) = inner.get_slab_mut_matching(slab_idx, slab_id) {
                slab.release_lease();
            }
        }
        for (_, loc, slab_id) in active.state.direct_evicts.drain(..) {
            if let Some(slab) = inner.get_slab_mut_matching(loc.slab_index, slab_id) {
                slab.push_free(loc.slot_index);
            }
        }
        inner.take_empty_slabs(false)
    };
    drop(retired);
    active.state.clear();
}

/// Finalize an `ExclusiveState` exchange after GPU `done_sequence` under one lock
/// (releasing slab leases and deleting promoted entries BEFORE draining evicted entries for ~1× RAM).
pub(super) fn finish_exclusive_state(
    shared: &SharedState,
    active: &mut ActiveExchange<'_>,
) -> Result<()> {
    let Some(state_map) = active.state.state_map.take() else {
        return Ok(());
    };
    let mut first_error = None;

    let retired = {
        let mut inner = state_map.lock_inner();
        for (slab_idx, slab_id) in active.state.leased_slabs.drain(..) {
            if let Some(slab) = inner.get_slab_mut_matching(slab_idx, slab_id) {
                slab.release_lease();
            }
        }
        for (entry_index, loc, slab_id) in active.state.promoted_entries.drain(..) {
            inner.remove_entry_if_matching(entry_index, loc, slab_id);
        }
        for (entry_index, loc, slab_id) in active.state.direct_evicts.drain(..) {
            inner.commit_slot_if_live(entry_index, loc, slab_id);
        }

        if !active.state.bounce_evicts.is_empty() {
            if let Some(region) = shared.bounce_evict.as_ref() {
                let total = active.state.bounce_evicts.len();
                for (pos, (entry_index, bounce_idx)) in
                    active.state.bounce_evicts.drain(..).enumerate()
                {
                    let res = region
                        .get_slot_pointers(0, bounce_idx)
                        .and_then(|(ptr, _, _)| {
                            // SAFETY: GPU signaled `done_sequence` (Acquire), so `ptr` is
                            // exclusively CPU-owned and disjoint from `state_map`'s slabs.
                            unsafe {
                                state_map.write_entry_from_worker(
                                    &mut inner,
                                    entry_index,
                                    ptr as *const u8,
                                    total - pos,
                                )
                            }
                        });
                    if let Err(err) = res
                        && first_error.is_none()
                    {
                        first_error = Some(err);
                    }
                }
            } else {
                first_error = Some(LoaderError::State("missing bounce_evict buffer".into()));
                active.state.bounce_evicts.clear();
            }
        }

        // Release only empty pageable slabs on the worker thread (zero GPU API calls).
        inner.take_empty_slabs(false)
    };
    drop(retired);
    active.state.clear();

    first_error.map_or(Ok(()), Err)
}
