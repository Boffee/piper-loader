//! Per-target request preparation handlers (`IndexedEntries`, `SegmentedBatch`,
//! `RowTable`, `ExclusiveState`) and [`BounceBatch`] staging helper for the
//! mailbox worker thread (zero GPU API calls).

use std::sync::Arc;

use super::super::wire::{BounceRegion, is_promoted_bit};
use super::{ActiveExchange, PendingEvictBounce, PendingEvictDirect, RequestContext};
use crate::error::{LoaderError, Result};
use crate::host_store::ram_cache::MailboxReadHit;
use crate::host_store::{CpuReadRange, EntryId, HostStateMap, HostStore};
use crate::row_store::RowStore;

/// Accumulates host-to-bounce read ranges and zero-filled padding tails for one slab,
/// then populates `bounce_fetch` outside `RamCache::lock()`.
struct BounceBatch {
    slab: usize,
    stride: usize,
    cursor: usize,
    ranges: Vec<CpuReadRange>,
    zero_tails: Vec<(usize, usize)>,
}

impl BounceBatch {
    fn new(bounce: &BounceRegion, slab: usize, slot_bytes: usize, label: &str) -> Result<Self> {
        let stride = bounce.slab_strides.get(slab).copied().unwrap_or(0);
        if slot_bytes > stride {
            return Err(LoaderError::InvalidArgument(format!(
                "{label} ({slot_bytes}) exceeds bounce stride ({stride})"
            )));
        }
        Ok(Self {
            slab,
            stride,
            cursor: 0,
            ranges: Vec::new(),
            zero_tails: Vec::new(),
        })
    }

    fn push_zero(&mut self, bounce: &BounceRegion, size_bytes: usize) -> Result<u64> {
        let (_, device_pointer, _) = bounce.get_slot_pointers(self.slab, self.cursor)?;
        let destination_offset = self.cursor * self.stride;
        self.cursor += 1;
        self.zero_tails.push((destination_offset, size_bytes));
        Ok(device_pointer)
    }

    fn push_range(
        &mut self,
        bounce: &BounceRegion,
        id: EntryId,
        source_offset: usize,
        size_bytes: usize,
        slot_bytes: usize,
    ) -> Result<u64> {
        let (_, device_pointer, _) = bounce.get_slot_pointers(self.slab, self.cursor)?;
        let destination_offset = self.cursor * self.stride;
        self.cursor += 1;
        if size_bytes > 0 {
            self.ranges.push(CpuReadRange {
                id,
                source_offset,
                destination_offset,
                size_bytes,
            });
        }
        if size_bytes < slot_bytes {
            self.zero_tails
                .push((destination_offset + size_bytes, slot_bytes - size_bytes));
        }
        Ok(device_pointer)
    }

    fn flush(self, store: &HostStore, bounce: &BounceRegion) -> Result<()> {
        if self.ranges.is_empty() && self.zero_tails.is_empty() {
            return Ok(());
        }
        let (slab_host_base, _, slab_total_bytes) = bounce.get_slab_base_pointers(self.slab)?;
        // SAFETY: Caller guarantees `bounce_fetch` slab is exclusively owned by CPU until
        // `ack_sequence`.
        let slab_buffer =
            unsafe { std::slice::from_raw_parts_mut(slab_host_base, slab_total_bytes) };
        for &(offset, size_bytes) in &self.zero_tails {
            slab_buffer[offset..offset + size_bytes].fill(0);
        }
        if !self.ranges.is_empty() {
            store.read_cpu_ranges(slab_buffer, &self.ranges)?;
        }
        Ok(())
    }
}

pub(super) fn prepare_indexed_entries<'a>(
    context: &RequestContext<'a, '_>,
    slab_entry_ids: &[Vec<EntryId>],
    slab_slot_bytes: &[usize],
    active: &mut ActiveExchange<'a>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_entries) = (
        context.shared,
        context.slot,
        context.num_slabs,
        context.fetch_entries,
    );
    if !context.evict_entries.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "IndexedEntries target does not support evict_entries".into(),
        ));
    }
    if num_slabs != slab_entry_ids.len() {
        return Err(LoaderError::InvalidArgument(format!(
            "IndexedEntries num_slabs ({num_slabs}) != registered slabs ({})",
            slab_entry_ids.len()
        )));
    }
    let store = &shared.store;
    // Collect active EntryIds to protect siblings from self-eviction during pageable->pinned promotion.
    let mut batch_ids: Vec<EntryId> = Vec::new();
    for (slab_index, table) in slab_entry_ids.iter().enumerate().take(num_slabs) {
        for &raw_id in fetch_entries {
            if raw_id < 0 {
                continue;
            }
            let entry_index = raw_id as usize;
            if entry_index >= table.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "IndexedEntries entry_index {entry_index} out of bounds ({}) for slab {slab_index}",
                    table.len()
                )));
            }
            batch_ids.push(table[entry_index]);
        }
    }

    for (slab_index, table) in slab_entry_ids.iter().enumerate().take(num_slabs) {
        let slot_bytes = slab_slot_bytes[slab_index];
        let mut batch = BounceBatch::new(
            &shared.bounce_fetch,
            slab_index,
            slot_bytes,
            "IndexedEntries slot_bytes",
        )?;

        {
            let mut guard = store.cache().lock();
            for (position, &raw_id) in fetch_entries.iter().enumerate() {
                if raw_id < 0 {
                    slot.write_source_pointer(slab_index, position, 0);
                    continue;
                }
                let entry_id = table[raw_id as usize];
                let entry_bytes = guard.get_entry_bytes(entry_id)?;
                if entry_bytes > slot_bytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "IndexedEntries EntryId {} bytes ({entry_bytes}) > slot_bytes ({slot_bytes})",
                        entry_id.0
                    )));
                }
                if entry_bytes == 0 {
                    let device_pointer = batch.push_zero(&shared.bounce_fetch, slot_bytes)?;
                    slot.write_source_pointer(slab_index, position, device_pointer);
                    continue;
                }
                // `ChunkArena` spans are 4 KiB-aligned and zero-filled through `allocated_bytes`;
                // allow direct zero-copy `MappedPinned` reads whenever the span covers `slot_bytes`.
                let span_covers_slot = entry_bytes
                    .checked_next_multiple_of(4096)
                    .is_some_and(|aligned| aligned >= slot_bytes);
                if span_covers_slot
                    && let Some(MailboxReadHit::MappedPinned { device_pointer }) =
                        guard.lookup_mailbox_read(entry_id, entry_bytes, &batch_ids, true, true)?
                {
                    active.acquire_entry_lease(store, &mut guard, entry_id);
                    slot.write_source_pointer(slab_index, position, device_pointer);
                } else {
                    let device_pointer = batch.push_range(
                        &shared.bounce_fetch,
                        entry_id,
                        0,
                        entry_bytes,
                        slot_bytes,
                    )?;
                    slot.write_source_pointer(slab_index, position, device_pointer);
                }
            }
            let retired = guard.take_retired_pageable();
            drop(guard);
            drop(retired);
        }

        batch.flush(store, &shared.bounce_fetch)?;
    }
    Ok(())
}

pub(super) fn prepare_segmented_batch<'a>(
    context: &RequestContext<'a, '_>,
    segment_bytes: usize,
    segments: &[(EntryId, usize, usize)],
    active: &mut ActiveExchange<'a>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_entries) = (
        context.shared,
        context.slot,
        context.num_slabs,
        context.fetch_entries,
    );
    if !context.evict_entries.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "SegmentedBatch target does not support evict_entries".into(),
        ));
    }
    if num_slabs != 1 {
        return Err(LoaderError::InvalidArgument(format!(
            "SegmentedBatch requires num_slabs == 1, got {num_slabs}"
        )));
    }
    let store = &shared.store;
    let mut batch = BounceBatch::new(
        &shared.bounce_fetch,
        0,
        segment_bytes,
        "SegmentedBatch segment_bytes",
    )?;

    let mut batch_ids: Vec<EntryId> = Vec::with_capacity(fetch_entries.len());
    for &raw_id in fetch_entries {
        if raw_id >= 0
            && let Some(&(entry_id, _, _)) = segments.get(raw_id as usize)
            && !batch_ids.contains(&entry_id)
        {
            batch_ids.push(entry_id);
        }
    }

    {
        let mut guard = store.cache().lock();
        for (position, &raw_id) in fetch_entries.iter().enumerate() {
            if raw_id < 0 {
                slot.write_source_pointer(0, position, 0);
                continue;
            }
            let segment_index = raw_id as usize;
            let &(entry_id, source_offset, size_bytes) =
                segments.get(segment_index).ok_or_else(|| {
                    LoaderError::InvalidArgument(format!(
                        "SegmentedBatch segment_id {segment_index} out of bounds ({})",
                        segments.len()
                    ))
                })?;
            if size_bytes > segment_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "SegmentedBatch segment bytes ({size_bytes}) exceeds segment_bytes ({segment_bytes})"
                )));
            }
            // Fast path: full segment inside a mapped pinned entry at a 16B-aligned offset
            // streams 100% zero-copy; record logical access only at `source_offset == 0` so a
            // multi-segment entry counts once (matching `read_ranges_gpu_api_free`).
            if size_bytes == segment_bytes && source_offset.is_multiple_of(16) {
                let entry_bytes = guard.get_entry_bytes(entry_id)?;
                if source_offset
                    .checked_add(size_bytes)
                    .is_some_and(|end| end <= entry_bytes)
                    && let Some(MailboxReadHit::MappedPinned { device_pointer }) = guard
                        .lookup_mailbox_read(
                            entry_id,
                            entry_bytes,
                            &batch_ids,
                            true,
                            source_offset == 0,
                        )?
                {
                    active.acquire_entry_lease(store, &mut guard, entry_id);
                    slot.write_source_pointer(0, position, device_pointer + source_offset as u64);
                    continue;
                }
            }
            let device_pointer = batch.push_range(
                &shared.bounce_fetch,
                entry_id,
                source_offset,
                size_bytes,
                segment_bytes,
            )?;
            slot.write_source_pointer(0, position, device_pointer);
        }
        let retired = guard.take_retired_pageable();
        drop(guard);
        drop(retired);
    }

    batch.flush(store, &shared.bounce_fetch)
}

pub(super) fn prepare_row_table(
    context: &RequestContext<'_, '_>,
    row_store: &RowStore,
    table_id: usize,
    field_row_bytes: &[usize],
    field_aligned_strides: &[usize],
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_entries) = (
        context.shared,
        context.slot,
        context.num_slabs,
        context.fetch_entries,
    );
    if !context.evict_entries.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "RowTable target does not support evict_entries".into(),
        ));
    }
    if num_slabs != field_row_bytes.len() {
        return Err(LoaderError::InvalidArgument(format!(
            "RowTable num_slabs ({num_slabs}) != registered fields ({})",
            field_row_bytes.len()
        )));
    }
    let mut row_ids_i64: Vec<i64> = Vec::with_capacity(fetch_entries.len());
    let mut active_positions: Vec<usize> = Vec::with_capacity(fetch_entries.len());
    for (position, &raw_id) in fetch_entries.iter().enumerate() {
        if raw_id < 0 {
            for slab_index in 0..num_slabs {
                slot.write_source_pointer(slab_index, position, 0);
            }
        } else {
            row_ids_i64.push(i64::from(raw_id));
            active_positions.push(position);
        }
    }
    if row_ids_i64.is_empty() {
        return Ok(());
    }
    let num_active = row_ids_i64.len();
    if num_active > shared.bounce_fetch.max_entries {
        return Err(LoaderError::InvalidArgument(format!(
            "RowTable request ({num_active} rows) exceeds max_bounce_entries ({})",
            shared.bounce_fetch.max_entries
        )));
    }

    // Fast path: when every field's row_bytes equals its bounce stride (multiple of 64B),
    // gather directly into `bounce_fetch` with zero extra host copy.
    let direct_ok = (0..num_slabs).all(|slab_index| {
        field_row_bytes[slab_index] == shared.bounce_fetch.slab_strides[slab_index]
    });
    if direct_ok {
        let field_offsets: Vec<usize> = shared
            .bounce_fetch
            .slab_offsets
            .iter()
            .copied()
            .take(num_slabs)
            .collect();
        // SAFETY: `bounce_fetch` is exclusively owned by CPU until `ack_sequence`.
        let full_buffer = unsafe {
            std::slice::from_raw_parts_mut(
                shared.bounce_fetch.host_pointer as *mut u8,
                shared.bounce_fetch.size_bytes,
            )
        };
        row_store.gather_packed_i64(table_id, &row_ids_i64, full_buffer, &field_offsets)?;
        for slab_index in 0..num_slabs {
            for (position, &entry_position) in active_positions.iter().enumerate() {
                let (_, device_pointer, _) = shared
                    .bounce_fetch
                    .get_slot_pointers(slab_index, position)?;
                slot.write_source_pointer(slab_index, entry_position, device_pointer);
            }
        }
        return Ok(());
    }

    // General path: gather tightly packed rows into reusable `scratch`, then scatter into
    // 64B-aligned bounce slots (guaranteeing 16B `vec16` alignment for every row).
    let (field_offsets, total_packed) =
        crate::row_store::compute_packed_field_offsets(field_row_bytes, num_active)?;
    if scratch.len() < total_packed {
        scratch.resize(total_packed, 0);
    }
    row_store.gather_packed_i64(
        table_id,
        &row_ids_i64,
        &mut scratch[..total_packed],
        &field_offsets,
    )?;
    for slab_index in 0..num_slabs {
        let row_bytes = field_row_bytes[slab_index];
        let aligned = field_aligned_strides[slab_index];
        let field_base = field_offsets[slab_index];
        for (position, &entry_position) in active_positions.iter().enumerate() {
            let (destination_pointer, device_pointer, stride) = shared
                .bounce_fetch
                .get_slot_pointers(slab_index, position)?;
            debug_assert!(aligned <= stride);
            let source_slice = &scratch
                [field_base + position * row_bytes..field_base + (position + 1) * row_bytes];
            // SAFETY: `destination_pointer` points to a disjoint `stride`-byte bounce slot.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source_slice.as_ptr(),
                    destination_pointer,
                    row_bytes,
                );
                if aligned > row_bytes {
                    std::ptr::write_bytes(
                        destination_pointer.add(row_bytes),
                        0,
                        aligned - row_bytes,
                    );
                }
            }
            slot.write_source_pointer(slab_index, entry_position, device_pointer);
        }
    }
    Ok(())
}

pub(super) fn prepare_exclusive_state<'a>(
    context: &RequestContext<'a, '_>,
    state_map: &Arc<HostStateMap>,
    active: &mut ActiveExchange<'a>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_entries, evict_entries, promoted_mask) = (
        context.shared,
        context.slot,
        context.num_slabs,
        context.fetch_entries,
        context.evict_entries,
        &context.promoted_mask,
    );
    if num_slabs != 1 {
        return Err(LoaderError::InvalidArgument(format!(
            "ExclusiveState requires num_slabs == 1, got {num_slabs}"
        )));
    }
    let store = &shared.store;
    let entry_bytes = state_map.entry_bytes;
    let max_entries = state_map.max_entries;
    active.state_map = Some(Arc::clone(state_map));

    // 1. Snapshot `Option<EntryId>` for fetched entries under brief `entries` lock.
    let mut fetch_entry_ids: Vec<Option<EntryId>> = Vec::with_capacity(fetch_entries.len());
    let mut protect_ids: Vec<EntryId> = Vec::new();
    if !fetch_entries.is_empty() {
        let entries = state_map.entries.lock();
        for (position, &raw_id) in fetch_entries.iter().enumerate() {
            if raw_id < 0 {
                fetch_entry_ids.push(None);
                continue;
            }
            let entry_index = raw_id as usize;
            if entry_index >= max_entries {
                return Err(LoaderError::InvalidArgument(format!(
                    "ExclusiveState fetch entry_index {entry_index} out of range [0, {max_entries})"
                )));
            }
            let entry_id = entries[entry_index];
            if let Some(id) = entry_id {
                protect_ids.push(id);
                if is_promoted_bit(promoted_mask, position) {
                    active.promoted_entry_ids.push(entry_index);
                }
            }
            fetch_entry_ids.push(entry_id);
        }
    }

    // Validate evict_entries bounds up front before mutating any state.
    for &raw_id in evict_entries {
        if raw_id >= 0 && (raw_id as usize) >= max_entries {
            return Err(LoaderError::InvalidArgument(format!(
                "ExclusiveState evict entry_index {raw_id} out of range [0, {max_entries})"
            )));
        }
    }

    // 2. Prepare H2D fetch pointers (`source_pointers`): zero-copy mapped pinned or bounce copy.
    if !fetch_entries.is_empty() {
        let mut bounce_cursor = 0usize;
        let mut host_copies: Vec<(*const u8, *mut u8, usize)> = Vec::new();
        {
            let mut guard = store.cache().lock();
            for (position, &raw_id) in fetch_entries.iter().enumerate() {
                if raw_id < 0 {
                    slot.write_source_pointer(0, position, 0);
                    continue;
                }
                let Some(entry_id) = fetch_entry_ids[position] else {
                    let (destination_pointer, device_pointer, stride) =
                        shared.bounce_fetch.get_slot_pointers(0, bounce_cursor)?;
                    if entry_bytes > stride {
                        return Err(LoaderError::InvalidArgument(format!(
                            "ExclusiveState entry_bytes ({entry_bytes}) > bounce stride ({stride})"
                        )));
                    }
                    bounce_cursor += 1;
                    // SAFETY: Exclusive CPU ownership of bounce slot until `ack_sequence`.
                    unsafe { std::ptr::write_bytes(destination_pointer, 0, entry_bytes) };
                    slot.write_source_pointer(0, position, device_pointer);
                    continue;
                };
                match guard.lookup_mailbox_read(entry_id, entry_bytes, &protect_ids, false, true)? {
                    Some(MailboxReadHit::MappedPinned { device_pointer }) => {
                        active.acquire_entry_lease(store, &mut guard, entry_id);
                        slot.write_source_pointer(0, position, device_pointer);
                    }
                    Some(MailboxReadHit::HostCopy { host_pointer }) => {
                        let (destination_pointer, device_pointer, stride) =
                            shared.bounce_fetch.get_slot_pointers(0, bounce_cursor)?;
                        if entry_bytes > stride {
                            return Err(LoaderError::InvalidArgument(format!(
                                "ExclusiveState entry_bytes ({entry_bytes}) > bounce stride ({stride})"
                            )));
                        }
                        bounce_cursor += 1;
                        active.acquire_entry_lease(store, &mut guard, entry_id);
                        host_copies.push((host_pointer, destination_pointer, entry_bytes));
                        slot.write_source_pointer(0, position, device_pointer);
                    }
                    None => {
                        return Err(LoaderError::State(format!(
                            "ExclusiveState EntryId {} missing from HostStore RAM",
                            entry_id.0
                        )));
                    }
                }
            }
            let retired = guard.take_retired_pageable();
            drop(guard);
            drop(retired);
        }
        for (source_pointer, destination_pointer, size_bytes) in host_copies {
            // SAFETY: `source_pointer` is protected by `active.read_leases`; `destination_pointer`
            // is a disjoint bounce slot exclusively owned by CPU until `ack_sequence`.
            unsafe {
                std::ptr::copy_nonoverlapping(source_pointer, destination_pointer, size_bytes)
            };
        }
    }

    // 3. Prepare D2H eviction pointers (`destination_pointers`): reserve zero-copy mapped pinned
    //    spans when available, else allocate coherent `bounce_evict` slots.
    if !evict_entries.is_empty() {
        let bounce_evict = shared.bounce_evict.as_ref().ok_or_else(|| {
            LoaderError::InvalidArgument("MailboxStager was created with enable_evict=false".into())
        })?;
        let mut evict_bounce_cursor = 0usize;
        let mut guard = store.cache().lock();
        for (position, &raw_id) in evict_entries.iter().enumerate() {
            if raw_id < 0 {
                slot.write_destination_pointer(0, position, 0);
                continue;
            }
            let entry_index = raw_id as usize;
            if let Some((new_entry_id, device_pointer)) = guard.reserve_pinned_state_write(
                entry_bytes,
                state_map.reservation_id,
                &protect_ids,
            )? {
                active.direct_evicts.push(PendingEvictDirect {
                    entry_index,
                    entry_id: new_entry_id,
                });
                slot.write_destination_pointer(0, position, device_pointer);
            } else {
                let (_, device_pointer, stride) =
                    bounce_evict.get_slot_pointers(0, evict_bounce_cursor)?;
                if entry_bytes > stride {
                    return Err(LoaderError::InvalidArgument(format!(
                        "ExclusiveState entry_bytes ({entry_bytes}) > evict bounce stride ({stride})"
                    )));
                }
                active.bounce_evicts.push(PendingEvictBounce {
                    entry_index,
                    bounce_index: evict_bounce_cursor,
                    nbytes: entry_bytes,
                });
                evict_bounce_cursor += 1;
                slot.write_destination_pointer(0, position, device_pointer);
            }
        }
        let retired = guard.take_retired_pageable();
        drop(guard);
        drop(retired);
    }

    Ok(())
}
