//! Encapsulated zero-GPU-API `ExclusiveState` exchange staging, abort, and atomic post-done
//! commit methods on [`HostStateMap`].
//!
//! Uses pure pointer/stride descriptors ([`StateBounceBuffer`]) and writer callbacks so
//! `state_map` has zero dependency on `mailbox_stager` (strict 1-way DAG) while keeping
//! `StateMapInner`, `StateChunk`, and `SlotLocation` private to `state_map`.

use std::collections::HashSet;
use std::sync::Arc;

use super::HostStateMap;
use super::chunk::{SlotLocation, StateChunk, StateMapInner};
use crate::error::{LoaderError, Result};

/// Pure 1-slab coherent bounce buffer view passed by `MailboxStager` (avoids sibling cycles).
#[derive(Clone, Copy)]
pub(in crate::host_store) struct StateBounceBuffer {
    pub(in crate::host_store) host_pointer: usize,
    pub(in crate::host_store) device_pointer: u64,
    pub(in crate::host_store) stride_bytes: usize,
    pub(in crate::host_store) max_entries: usize,
}

impl StateBounceBuffer {
    #[inline]
    fn get_pointers(self, index: usize) -> Result<(*mut u8, u64, usize)> {
        if index >= self.max_entries {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce slot (0, {index}) out of bounds (1, {})",
                self.max_entries
            )));
        }
        let offset = index * self.stride_bytes;
        Ok((
            (self.host_pointer + offset) as *mut u8,
            self.device_pointer + offset as u64,
            self.stride_bytes,
        ))
    }

    fn next_slot(
        self,
        cursor: &mut usize,
        entry_bytes: usize,
        label: &str,
    ) -> Result<(usize, *mut u8, u64)> {
        let idx = *cursor;
        let (host_ptr, dev_ptr, stride) = self.get_pointers(idx)?;
        if entry_bytes > stride {
            return Err(LoaderError::InvalidArgument(format!(
                "ExclusiveState entry_bytes ({entry_bytes}) > {label} ({stride})"
            )));
        }
        *cursor += 1;
        Ok((idx, host_ptr, dev_ptr))
    }
}

/// Per-exchange state carried between stage and commit/abort (reused across worker iterations).
#[derive(Default)]
pub(in crate::host_store) struct PendingStateExchange {
    state_map: Option<Arc<HostStateMap>>,
    leased_chunks: Vec<(u32, u64)>,
    promoted_entries: Vec<(usize, SlotLocation, u64)>,
    direct_evicts: Vec<(usize, SlotLocation, u64)>,
    bounce_evicts: Vec<(usize, usize)>,
}

impl PendingStateExchange {
    pub(in crate::host_store) fn new() -> Self {
        Self::default()
    }

    pub(in crate::host_store) fn is_active(&self) -> bool {
        self.state_map.is_some()
    }

    fn clear(&mut self) {
        self.state_map = None;
        self.leased_chunks.clear();
        self.promoted_entries.clear();
        self.direct_evicts.clear();
        self.bounce_evicts.clear();
    }
}

/// Reusable worker-thread scratch buffers for zero-allocation steady-state exchanges.
#[derive(Default)]
pub(in crate::host_store) struct StateExchangeScratch {
    leased: Vec<bool>,
    pub(in crate::host_store) promoted_flags: Vec<u8>,
    host_copies: Vec<(*const u8, *mut u8)>,
    zero_fill: Option<*mut u8>,
}

impl StateExchangeScratch {
    pub(in crate::host_store) fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self, num_chunks: usize) {
        self.leased.clear();
        self.leased.resize(num_chunks, false);
        self.host_copies.clear();
        self.zero_fill = None;
    }

    fn acquire_chunk_lease(
        &mut self,
        inner: &mut StateMapInner,
        leased_chunks: &mut Vec<(u32, u64)>,
        chunk_idx: usize,
    ) -> u64 {
        let chunk = inner.chunks[chunk_idx].as_mut().expect("live chunk");
        let chunk_id = chunk.id;
        if !self.leased[chunk_idx] {
            self.leased[chunk_idx] = true;
            leased_chunks.reserve(1);
            chunk.acquire_lease();
            leased_chunks.push((chunk_idx as u32, chunk_id));
        }
        chunk_id
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_fetches_locked(
    fetch_entries: &[i32],
    bounce_fetch: StateBounceBuffer,
    entry_bytes: usize,
    inner: &mut StateMapInner,
    pending: &mut PendingStateExchange,
    scratch: &mut StateExchangeScratch,
    mut write_source: impl FnMut(usize, u64),
) -> Result<()> {
    let (mut bounce_cursor, mut zero_slot_dev_ptr) = (0usize, None);
    for (position, &raw_id) in fetch_entries.iter().enumerate() {
        if raw_id < 0 {
            write_source(position, 0);
            continue;
        }
        let entry_index = raw_id as usize;
        let loc = inner.locations[entry_index];
        if loc.is_empty() {
            let dev_ptr = match zero_slot_dev_ptr {
                Some(ptr) => ptr,
                None => {
                    let (_, dst_ptr, ptr) =
                        bounce_fetch.next_slot(&mut bounce_cursor, entry_bytes, "bounce stride")?;
                    scratch.zero_fill = Some(dst_ptr);
                    zero_slot_dev_ptr = Some(ptr);
                    ptr
                }
            };
            write_source(position, dev_ptr);
            continue;
        }
        let chunk_idx = loc.chunk_index as usize;
        let chunk_id = scratch.acquire_chunk_lease(inner, &mut pending.leased_chunks, chunk_idx);
        if scratch.promoted_flags[position] != 0 {
            pending.promoted_entries.push((entry_index, loc, chunk_id));
        }
        let chunk = inner.chunks[chunk_idx].as_ref().expect("live chunk");
        let offset = (loc.slot_index as usize) * entry_bytes;
        if let Some(dev) = chunk.mapped_device_pointer() {
            write_source(position, dev + offset as u64);
        } else {
            let (_, dst_ptr, dev_ptr) =
                bounce_fetch.next_slot(&mut bounce_cursor, entry_bytes, "bounce stride")?;
            // SAFETY: `chunk` is leased until `done_sequence` and `offset + entry_bytes` fits.
            scratch
                .host_copies
                .push((unsafe { chunk.get_pointer().add(offset) }, dst_ptr));
            write_source(position, dev_ptr);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stage_evicts_locked(
    evict_entries: &[i32],
    bounce_evict: Option<StateBounceBuffer>,
    entry_bytes: usize,
    inner: &mut StateMapInner,
    pending: &mut PendingStateExchange,
    scratch: &mut StateExchangeScratch,
    mut write_destination: impl FnMut(usize, u64),
) -> Result<()> {
    let (mut bounce_cursor, mut scan_index, mut direct_exhausted) = (0usize, 0usize, false);
    let mut current_chunk: Option<(usize, u64, u64)> = None;

    for (position, &raw_id) in evict_entries.iter().enumerate() {
        if raw_id < 0 {
            write_destination(position, 0);
            continue;
        }
        let entry_index = raw_id as usize;
        let claimed = if direct_exhausted {
            None
        } else if let Some((idx, cid, base)) = current_chunk
            && let Some(slot) = inner.chunks[idx]
                .as_mut()
                .and_then(StateChunk::pop_free_for_write)
        {
            Some((idx, cid, slot, base))
        } else {
            current_chunk = None;
            let mut found = None;
            while scan_index < inner.chunks.len() {
                let idx = scan_index;
                scan_index += 1;
                if let Some(chunk) = inner.chunks[idx].as_mut().filter(|c| c.free_count() > 0)
                    && let Some(base) = chunk.mapped_device_pointer()
                {
                    let slot = chunk.pop_free_for_write().expect("checked free slot");
                    let cid = scratch.acquire_chunk_lease(inner, &mut pending.leased_chunks, idx);
                    current_chunk = Some((idx, cid, base));
                    found = Some((idx, cid, slot, base));
                    break;
                }
            }
            if found.is_none() {
                direct_exhausted = true;
            }
            found
        };

        if let Some((idx, cid, slot_index, base)) = claimed {
            pending.direct_evicts.push((
                entry_index,
                SlotLocation {
                    chunk_index: idx as u32,
                    slot_index,
                },
                cid,
            ));
            write_destination(
                position,
                base + ((slot_index as usize) * entry_bytes) as u64,
            );
        } else {
            let buffer = bounce_evict.expect("validated bounce_evict");
            let (bounce_idx, _, dev_ptr) =
                buffer.next_slot(&mut bounce_cursor, entry_bytes, "evict bounce stride")?;
            pending.bounce_evicts.push((entry_index, bounce_idx));
            write_destination(position, dev_ptr);
        }
    }
    Ok(())
}

impl HostStateMap {
    /// Stage one `HostMailbox` `ExclusiveState` exchange under one lock with zero GPU APIs.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::host_store) fn stage_exchange(
        self: &Arc<Self>,
        num_slabs: usize,
        fetch_entries: &[i32],
        evict_entries: &[i32],
        bounce_fetch: StateBounceBuffer,
        bounce_evict: Option<StateBounceBuffer>,
        pending: &mut PendingStateExchange,
        scratch: &mut StateExchangeScratch,
        write_source: impl FnMut(usize, u64),
        write_destination: impl FnMut(usize, u64),
    ) -> Result<()> {
        if num_slabs != 1 {
            return Err(LoaderError::InvalidArgument(format!(
                "ExclusiveState requires num_slabs == 1, got {num_slabs}"
            )));
        }
        let max_entries = self.max_entries;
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
        validate_ids(fetch_entries, "fetch")?;
        if validate_ids(evict_entries, "evict")? > 0 && bounce_evict.is_none() {
            return Err(LoaderError::InvalidArgument(
                "MailboxStager was created with enable_evict=false".into(),
            ));
        }

        pending.clear();
        pending.state_map = Some(Arc::clone(self));
        let entry_bytes = self.entry_bytes;
        {
            let mut inner = self.inner.lock();
            scratch.reset(inner.chunks.len());
            if !fetch_entries.is_empty() {
                stage_fetches_locked(
                    fetch_entries,
                    bounce_fetch,
                    entry_bytes,
                    &mut inner,
                    pending,
                    scratch,
                    write_source,
                )?;
            }
            if !evict_entries.is_empty() {
                stage_evicts_locked(
                    evict_entries,
                    bounce_evict,
                    entry_bytes,
                    &mut inner,
                    pending,
                    scratch,
                    write_destination,
                )?;
            }
        }
        if let Some(dst_ptr) = scratch.zero_fill {
            // SAFETY: Exclusive CPU ownership of `bounce_fetch` slot until `ack_sequence`.
            unsafe { std::ptr::write_bytes(dst_ptr, 0, entry_bytes) };
        }
        for &(src_ptr, dst_ptr) in &scratch.host_copies {
            // SAFETY: `src_ptr` is leased in `pending.leased_chunks`; `dst_ptr` is disjoint bounce.
            unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, entry_bytes) };
        }
        Ok(())
    }

    pub(in crate::host_store) fn abort_exchange(pending: &mut PendingStateExchange) {
        let Some(state_map) = pending.state_map.take() else {
            return;
        };
        let retired = {
            let mut inner = state_map.inner.lock();
            for (idx, cid) in pending.leased_chunks.drain(..) {
                if let Some(chunk) = inner.get_chunk_mut_matching(idx, cid) {
                    chunk.release_lease();
                }
            }
            for (_, loc, cid) in pending.direct_evicts.drain(..) {
                if let Some(chunk) = inner.get_chunk_mut_matching(loc.chunk_index, cid) {
                    chunk.abort_in_flight_write(loc.slot_index);
                }
            }
            inner.take_empty_chunks(false)
        };
        drop(retired);
        pending.clear();
    }

    pub(in crate::host_store) fn commit_exchange(
        pending: &mut PendingStateExchange,
        bounce_evict: Option<StateBounceBuffer>,
    ) -> Result<()> {
        let Some(state_map) = pending.state_map.take() else {
            return Ok(());
        };
        let (phase1, retired) = {
            let mut inner = state_map.inner.lock();
            for (idx, cid) in pending.leased_chunks.drain(..) {
                if let Some(chunk) = inner.get_chunk_mut_matching(idx, cid) {
                    chunk.release_lease();
                }
            }
            for (entry_index, loc, cid) in pending.promoted_entries.drain(..) {
                inner.remove_entry_if_matching(entry_index, loc, cid);
            }
            for (entry_index, loc, cid) in pending.direct_evicts.drain(..) {
                inner.commit_slot_if_live(entry_index, loc, cid);
            }
            let step = if pending.bounce_evicts.is_empty() {
                Ok(None)
            } else if let Some(buffer) = bounce_evict {
                state_map.try_commit_bounce_evicts_locked(
                    &mut inner,
                    buffer,
                    &pending.bounce_evicts,
                )
            } else {
                Err(LoaderError::State("missing bounce_evict buffer".into()))
            };
            let retired = if matches!(step, Ok(Some(_))) {
                Vec::new()
            } else {
                inner.take_empty_chunks(false)
            };
            (step, retired)
        };
        drop(retired);

        let result = match phase1 {
            Ok(None) => Ok(()),
            Err(error) => Err(error),
            Ok(Some((need, budget))) => {
                let buffer = bounce_evict.expect("validated bounce_evict");
                // Allocate new pageable chunks strictly outside `state_map.inner.lock()`.
                let (fresh, _) = state_map.allocate_chunks_outside_lock(false, need, budget);
                let (res, retired_after) = {
                    let mut inner = state_map.inner.lock();
                    let mut retired_after = state_map.install_chunks_locked(&mut inner, fresh);
                    let res = match state_map.try_commit_bounce_evicts_locked(
                        &mut inner,
                        buffer,
                        &pending.bounce_evicts,
                    ) {
                        Ok(None) => Ok(()),
                        Err(error) => Err(error),
                        Ok(Some((shortfall, _))) => Err(LoaderError::Capacity(format!(
                            "StateCache host RAM capacity exhausted during eviction \
                             (shortfall={shortfall} entries, pinned={}B/{}B, pageable={}B/{}B)",
                            inner.pinned_allocated_bytes,
                            state_map.max_pinned_bytes,
                            inner.pageable_allocated_bytes,
                            state_map.max_pageable_bytes
                        ))),
                    };
                    retired_after.extend(inner.take_empty_chunks(false));
                    (res, retired_after)
                };
                drop(retired_after);
                res
            }
        };
        pending.clear();
        result
    }

    /// Commit `evicts` if existing idle capacity suffices; otherwise return `Ok(Some((need,
    /// remaining_pageable_budget)))` so the caller can allocate pageable chunks outside lock.
    fn try_commit_bounce_evicts_locked(
        &self,
        inner: &mut StateMapInner,
        buffer: StateBounceBuffer,
        evicts: &[(usize, usize)],
    ) -> Result<Option<(usize, usize)>> {
        let mut sources = Vec::with_capacity(evicts.len());
        let (mut seen_new, mut unique_new) = (HashSet::new(), 0usize);
        for &(entry_index, bounce_idx) in evicts {
            let (ptr, _, _) = buffer.get_pointers(bounce_idx)?;
            let existing = inner.locations[entry_index];
            if existing.is_empty() {
                unique_new += usize::from(seen_new.insert(entry_index));
            } else if !inner.chunks[existing.chunk_index as usize]
                .as_ref()
                .is_some_and(StateChunk::is_idle)
            {
                return Err(LoaderError::State(format!(
                    "state entry {entry_index} chunk is busy during bounce evict"
                )));
            }
            sources.push((entry_index, ptr as *const u8));
        }

        let need =
            unique_new.saturating_sub(inner.count_idle_free(true) + inner.count_idle_free(false));
        if need > 0 {
            let budget = self
                .max_pageable_bytes
                .saturating_sub(inner.pageable_allocated_bytes);
            return Ok(Some((need, budget)));
        }

        for (entry_index, src) in sources {
            let existing = inner.locations[entry_index];
            if !existing.is_empty() {
                // SAFETY: GPU signaled `done_sequence`, so `src` is CPU-owned and disjoint.
                unsafe { inner.overwrite_slot(existing, src, self.entry_bytes) };
            } else {
                let dst = inner
                    .find_idle_free_chunk(true)
                    .expect("verified idle free capacity");
                // SAFETY: Same as above.
                unsafe { inner.write_new_slot(dst, entry_index, src, self.entry_bytes) };
            }
        }
        Ok(None)
    }
}
