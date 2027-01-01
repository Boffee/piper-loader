//! Per-target request staging handlers (`IndexedEntries`, `SegmentedBatch`,
//! `RowTable`) and [`BounceBatch`] staging helper for the mailbox worker thread
//! (zero GPU API calls).

use super::super::wire::{BounceRegion, MAILBOX_MAX_SLABS};
use super::{ActiveExchange, RequestContext};
use crate::error::{LoaderError, Result};
use crate::host_store::{CpuReadRange, EntryId, HostStore};
use crate::row_store::RowStore;

/// Accumulates host-to-bounce read ranges and zero-filled padding tails across one or more
/// slabs of `BounceRegion`, then populates `bounce_fetch` in a single coalesced batch outside
/// `RamCache::lock()`.
struct BounceBatch {
    cursors: [usize; MAILBOX_MAX_SLABS],
    ranges: Vec<CpuReadRange>,
    zero_tails: Vec<(usize, usize)>,
}

impl BounceBatch {
    fn new() -> Self {
        Self {
            cursors: [0; MAILBOX_MAX_SLABS],
            ranges: Vec::new(),
            zero_tails: Vec::new(),
        }
    }

    fn validate_slab_slot_bytes(
        bounce: &BounceRegion,
        slab: usize,
        slot_bytes: usize,
        label: &str,
    ) -> Result<()> {
        let Some(&stride) = bounce.slab_strides.get(slab) else {
            return Err(LoaderError::InvalidArgument(format!(
                "{label} slab {slab} out of bounds ({})",
                bounce.slab_strides.len()
            )));
        };
        if slab >= MAILBOX_MAX_SLABS || slot_bytes > stride {
            return Err(LoaderError::InvalidArgument(format!(
                "{label} ({slot_bytes}) exceeds bounce stride ({stride}) for slab {slab}"
            )));
        }
        Ok(())
    }

    fn allocate_slot(&mut self, bounce: &BounceRegion, slab: usize) -> Result<(usize, u64, usize)> {
        if slab >= MAILBOX_MAX_SLABS {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce slab {slab} exceeds MAILBOX_MAX_SLABS ({MAILBOX_MAX_SLABS})"
            )));
        }
        let cursor = self.cursors[slab];
        let (_, device_pointer, stride) = bounce.get_slot_pointers(slab, cursor)?;
        let destination_offset = bounce.slab_offsets[slab] + cursor * stride;
        self.cursors[slab] = cursor + 1;
        Ok((destination_offset, device_pointer, stride))
    }

    fn push_zero(&mut self, bounce: &BounceRegion, slab: usize, size_bytes: usize) -> Result<u64> {
        let (destination_offset, device_pointer, stride) = self.allocate_slot(bounce, slab)?;
        debug_assert!(size_bytes <= stride);
        if size_bytes > 0 {
            self.zero_tails.push((destination_offset, size_bytes));
        }
        Ok(device_pointer)
    }

    fn push_range(
        &mut self,
        bounce: &BounceRegion,
        slab: usize,
        id: EntryId,
        source_offset: usize,
        size_bytes: usize,
        slot_bytes: usize,
    ) -> Result<u64> {
        let (destination_offset, device_pointer, stride) = self.allocate_slot(bounce, slab)?;
        debug_assert!(size_bytes <= slot_bytes && slot_bytes <= stride);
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
        // SAFETY: Caller guarantees `bounce_fetch` is exclusively owned by CPU until
        // `ack_sequence`.
        let full_buffer = unsafe {
            std::slice::from_raw_parts_mut(bounce.host_pointer as *mut u8, bounce.size_bytes)
        };
        for &(offset, size_bytes) in &self.zero_tails {
            full_buffer[offset..offset + size_bytes].fill(0);
        }
        if !self.ranges.is_empty() {
            store.read_cpu_ranges(full_buffer, &self.ranges)?;
        }
        Ok(())
    }
}

pub(super) fn stage_indexed_entries<'a>(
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
    let store = shared
        .store
        .as_deref()
        .ok_or_else(|| LoaderError::State("IndexedEntries target requires a HostStore".into()))?;
    // Validate bounce strides and collect active EntryIds to protect siblings from self-eviction
    // during pageable->pinned promotion.
    let mut batch_ids: Vec<EntryId> = Vec::new();
    for (slab_index, table) in slab_entry_ids.iter().enumerate().take(num_slabs) {
        BounceBatch::validate_slab_slot_bytes(
            &shared.bounce_fetch,
            slab_index,
            slab_slot_bytes[slab_index],
            "IndexedEntries slot_bytes",
        )?;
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

    let mut batch = BounceBatch::new();
    {
        let mut guard = store.cache().lock();
        for (slab_index, table) in slab_entry_ids.iter().enumerate().take(num_slabs) {
            let slot_bytes = slab_slot_bytes[slab_index];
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
                    let device_pointer =
                        batch.push_zero(&shared.bounce_fetch, slab_index, slot_bytes)?;
                    slot.write_source_pointer(slab_index, position, device_pointer);
                    continue;
                }
                // `ChunkArena` spans are 4 KiB-aligned and zero-filled through `allocated_bytes`;
                // allow direct zero-copy `MappedPinned` reads whenever the span covers `slot_bytes`.
                let span_covers_slot = entry_bytes
                    .checked_next_multiple_of(4096)
                    .is_some_and(|aligned| aligned >= slot_bytes);
                if span_covers_slot
                    && let Some(device_pointer) =
                        guard.lookup_mapped_mailbox_read(entry_id, entry_bytes, &batch_ids, true)?
                {
                    active.acquire_entry_lease(store, &mut guard, entry_id);
                    slot.write_source_pointer(slab_index, position, device_pointer);
                } else {
                    let device_pointer = batch.push_range(
                        &shared.bounce_fetch,
                        slab_index,
                        entry_id,
                        0,
                        entry_bytes,
                        slot_bytes,
                    )?;
                    slot.write_source_pointer(slab_index, position, device_pointer);
                }
            }
        }
        let retired = guard.take_retired_pageable();
        drop(guard);
        drop(retired);
    }

    batch.flush(store, &shared.bounce_fetch)
}

pub(super) fn stage_segmented_batch<'a>(
    context: &RequestContext<'a, '_>,
    segment_bytes: usize,
    segments: &[Vec<(EntryId, usize, usize, usize)>],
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
    let store = shared
        .store
        .as_deref()
        .ok_or_else(|| LoaderError::State("SegmentedBatch target requires a HostStore".into()))?;
    BounceBatch::validate_slab_slot_bytes(
        &shared.bounce_fetch,
        0,
        segment_bytes,
        "SegmentedBatch segment_bytes",
    )?;
    let mut batch = BounceBatch::new();

    let mut batch_ids: Vec<EntryId> = Vec::with_capacity(fetch_entries.len());
    for &raw_id in fetch_entries {
        if raw_id >= 0
            && let Some(spans) = segments.get(raw_id as usize)
        {
            for &(entry_id, _, _, _) in spans {
                if !batch_ids.contains(&entry_id) {
                    batch_ids.push(entry_id);
                }
            }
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
            let spans = segments.get(segment_index).ok_or_else(|| {
                LoaderError::InvalidArgument(format!(
                    "SegmentedBatch segment_id {segment_index} out of bounds ({})",
                    segments.len()
                ))
            })?;
            // Fast path: single full-segment span inside a mapped pinned entry at a 16B-aligned
            // offset streams 100% zero-copy; record logical access only at `source_offset == 0`.
            if spans.len() == 1 {
                let (entry_id, source_offset, destination_offset, size_bytes) = spans[0];
                if destination_offset == 0
                    && size_bytes == segment_bytes
                    && source_offset.is_multiple_of(16)
                {
                    let entry_bytes = guard.get_entry_bytes(entry_id)?;
                    if source_offset
                        .checked_add(size_bytes)
                        .is_some_and(|end| end <= entry_bytes)
                        && let Some(device_pointer) = guard.lookup_mapped_mailbox_read(
                            entry_id,
                            entry_bytes,
                            &batch_ids,
                            source_offset == 0,
                        )?
                    {
                        active.acquire_entry_lease(store, &mut guard, entry_id);
                        slot.write_source_pointer(
                            0,
                            position,
                            device_pointer + source_offset as u64,
                        );
                        continue;
                    }
                }
            }
            // Multi-span or unmapped/cold segment: stage all sorted disjoint spans into one
            // bounce slot and zero-fill every uncovered gap/tail inside `[0..segment_bytes)`.
            let (slot_base, device_pointer, _stride) =
                batch.allocate_slot(&shared.bounce_fetch, 0)?;
            let mut cursor = 0usize;
            for &(entry_id, source_offset, destination_offset, size_bytes) in spans {
                if destination_offset > cursor {
                    batch
                        .zero_tails
                        .push((slot_base + cursor, destination_offset - cursor));
                }
                batch.ranges.push(CpuReadRange {
                    id: entry_id,
                    source_offset,
                    destination_offset: slot_base + destination_offset,
                    size_bytes,
                });
                cursor = destination_offset + size_bytes;
            }
            if cursor < segment_bytes {
                batch
                    .zero_tails
                    .push((slot_base + cursor, segment_bytes - cursor));
            }
            slot.write_source_pointer(0, position, device_pointer);
        }
        let retired = guard.take_retired_pageable();
        drop(guard);
        drop(retired);
    }

    batch.flush(store, &shared.bounce_fetch)
}

/// Reusable worker-thread scratch buffers for zero-allocation steady-state `RowTable` staging.
#[derive(Default)]
pub(super) struct RowTableScratch {
    row_ids: Vec<u64>,
    active_positions: Vec<usize>,
    field_offsets: Vec<usize>,
    bytes: Vec<u8>,
}

pub(super) fn stage_row_table(
    context: &RequestContext<'_, '_>,
    row_store: &RowStore,
    table_ids: &[usize],
    field_row_bytes: &[usize],
    field_aligned_strides: &[usize],
    scratch: &mut RowTableScratch,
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
    scratch.row_ids.clear();
    scratch.active_positions.clear();

    let num_tables = table_ids.len();
    let num_active = if num_tables == 1 {
        for (position, &raw_id) in fetch_entries.iter().enumerate() {
            if raw_id < 0 {
                for slab_index in 0..num_slabs {
                    slot.write_source_pointer(slab_index, position, 0);
                }
            } else {
                scratch.row_ids.push(raw_id as u64);
                scratch.active_positions.push(position);
            }
        }
        scratch.row_ids.len()
    } else {
        if !fetch_entries.len().is_multiple_of(num_tables) {
            return Err(LoaderError::InvalidArgument(format!(
                "RowTable batch fetch_entries len ({}) is not a multiple of num_tables ({num_tables})",
                fetch_entries.len()
            )));
        }
        let rows_per_table = fetch_entries.len() / num_tables;
        if fetch_entries.iter().all(|&raw_id| raw_id < 0) {
            for position in 0..fetch_entries.len() {
                for slab_index in 0..num_slabs {
                    slot.write_source_pointer(slab_index, position, 0);
                }
            }
            return Ok(());
        }
        let first_ids = &fetch_entries[..rows_per_table];
        for &raw_id in first_ids {
            if raw_id < 0 {
                return Err(LoaderError::InvalidArgument(
                    "RowTable multi-table batch does not support mixed negative skip entries"
                        .into(),
                ));
            }
            scratch.row_ids.push(raw_id as u64);
        }
        for table_position in 1..num_tables {
            let slice = &fetch_entries
                [table_position * rows_per_table..(table_position + 1) * rows_per_table];
            if slice != first_ids {
                return Err(LoaderError::InvalidArgument(
                    "RowTable multi-table batch fetch_entries must repeat identical row IDs".into(),
                ));
            }
        }
        scratch.active_positions.extend(0..fetch_entries.len());
        fetch_entries.len()
    };

    if num_active == 0 {
        return Ok(());
    }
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
        let field_offsets = &shared.bounce_fetch.slab_offsets[..num_slabs];
        // SAFETY: `bounce_fetch` is exclusively owned by CPU until `ack_sequence`.
        let full_buffer = unsafe {
            std::slice::from_raw_parts_mut(
                shared.bounce_fetch.host_pointer as *mut u8,
                shared.bounce_fetch.size_bytes,
            )
        };
        row_store.gather_tables_packed(table_ids, &scratch.row_ids, full_buffer, field_offsets)?;
        for slab_index in 0..num_slabs {
            for (position, &entry_position) in scratch.active_positions.iter().enumerate() {
                let (_, device_pointer, _) = shared
                    .bounce_fetch
                    .get_slot_pointers(slab_index, position)?;
                slot.write_source_pointer(slab_index, entry_position, device_pointer);
            }
        }
        return Ok(());
    }

    // General path: gather tightly packed rows into reusable `scratch.bytes`, then scatter into
    // 64B-aligned bounce slots (guaranteeing 16B `vec16` alignment for every row).
    let total_packed = crate::row_store::compute_packed_field_offsets_into(
        field_row_bytes,
        num_active,
        &mut scratch.field_offsets,
    )?;
    if scratch.bytes.len() < total_packed {
        scratch
            .bytes
            .try_reserve(total_packed - scratch.bytes.len())
            .map_err(|_| {
                LoaderError::InvalidArgument("RowTable scratch allocation failed".into())
            })?;
        scratch.bytes.resize(total_packed, 0);
    }
    row_store.gather_tables_packed(
        table_ids,
        &scratch.row_ids,
        &mut scratch.bytes[..total_packed],
        &scratch.field_offsets,
    )?;
    for slab_index in 0..num_slabs {
        let row_bytes = field_row_bytes[slab_index];
        let aligned = field_aligned_strides[slab_index];
        let field_base = scratch.field_offsets[slab_index];
        for (position, &entry_position) in scratch.active_positions.iter().enumerate() {
            let (destination_pointer, device_pointer, stride) = shared
                .bounce_fetch
                .get_slot_pointers(slab_index, position)?;
            debug_assert!(aligned <= stride);
            let source_slice = &scratch.bytes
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
