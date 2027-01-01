//! Per-target request staging handlers (`WeightSlabs`, `RowTable`) and [`BounceBatch`]
//! staging helper for the mailbox worker thread (zero GPU API calls).

use super::super::WeightSpan;
use super::super::wire::{BounceRegion, MAILBOX_MAX_SLABS};
use super::{ActiveExchange, RequestContext, WeightSlab};
use crate::error::{LoaderError, Result};
use crate::host_memory::checked_align_span;
use crate::host_store::{CpuReadRange, EntryId, HostStore};
use crate::row_store::RowStore;

/// Accumulates host-to-bounce read ranges and zero-filled padding tails across one or more
/// slabs of `BounceRegion`, then populates `bounce_fetch` in a single coalesced batch outside
/// `RamCache::lock()`.
struct BounceBatch {
    cursors: [usize; MAILBOX_MAX_SLABS],
    zero_slots: [Option<u64>; MAILBOX_MAX_SLABS],
    ranges: Vec<CpuReadRange>,
    zero_tails: Vec<(usize, usize)>,
}

impl BounceBatch {
    fn new() -> Self {
        Self {
            cursors: [0; MAILBOX_MAX_SLABS],
            zero_slots: [None; MAILBOX_MAX_SLABS],
            ranges: Vec::new(),
            zero_tails: Vec::new(),
        }
    }

    fn allocate_slot(&mut self, bounce: &BounceRegion, slab: usize) -> Result<(usize, u64)> {
        if slab >= MAILBOX_MAX_SLABS {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce slab {slab} exceeds MAILBOX_MAX_SLABS ({MAILBOX_MAX_SLABS})"
            )));
        }
        let cursor = self.cursors[slab];
        let (_, device_pointer, stride) = bounce.get_slot_pointers(slab, cursor)?;
        let destination_offset = bounce.slab_offsets[slab] + cursor * stride;
        self.cursors[slab] = cursor + 1;
        Ok((destination_offset, device_pointer))
    }

    /// Share one read-only zero-filled bounce slot per slab across all empty fetches in a doorbell.
    fn push_zero(&mut self, bounce: &BounceRegion, slab: usize, size_bytes: usize) -> Result<u64> {
        if slab < MAILBOX_MAX_SLABS
            && let Some(device_pointer) = self.zero_slots[slab]
        {
            return Ok(device_pointer);
        }
        let (destination_offset, device_pointer) = self.allocate_slot(bounce, slab)?;
        debug_assert!(size_bytes <= bounce.slab_strides[slab]);
        if size_bytes > 0 {
            self.zero_tails.push((destination_offset, size_bytes));
        }
        self.zero_slots[slab] = Some(device_pointer);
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

/// Return `true` when `span` can stream 100% zero-copy from a mapped pinned `ChunkArena` span:
/// starts at destination offset 0 with a 16B-aligned source offset, and either fills `slot_bytes`
/// exactly or ends at `entry_bytes` with `[entry_bytes..allocated_bytes)` zero-padded inside the
/// same `ChunkArena` span (`checked_align_span`).
#[inline]
fn can_zero_copy_span(span: WeightSpan, entry_bytes: usize, slot_bytes: usize) -> bool {
    let Some(span_end) = span.source_offset.checked_add(span.size_bytes) else {
        return false;
    };
    if span_end > entry_bytes {
        return false;
    }
    if span.size_bytes == slot_bytes {
        return true;
    }
    span_end == entry_bytes
        && checked_align_span(entry_bytes).is_some_and(|allocated| {
            span.source_offset
                .checked_add(slot_bytes)
                .is_some_and(|read_end| read_end <= allocated)
        })
}

pub(super) fn stage_weight_slabs<'a>(
    context: &RequestContext<'a, '_>,
    slabs: &[WeightSlab],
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
            "WeightSlabs target does not support evict_entries".into(),
        ));
    }
    if num_slabs != slabs.len() {
        return Err(LoaderError::InvalidArgument(format!(
            "WeightSlabs num_slabs ({num_slabs}) != registered slabs ({})",
            slabs.len()
        )));
    }
    let store = shared
        .store
        .as_deref()
        .ok_or_else(|| LoaderError::State("WeightSlabs target requires a HostStore".into()))?;

    // Validate entry indices and collect active EntryIds to protect siblings from self-eviction
    // during pageable -> pinned promotion.
    let mut batch_ids: Vec<EntryId> = Vec::with_capacity(fetch_entries.len() * num_slabs);
    for (slab_index, slab) in slabs.iter().enumerate() {
        debug_assert!(
            slab_index < shared.bounce_fetch.slab_strides.len()
                && slab.slot_bytes <= shared.bounce_fetch.slab_strides[slab_index]
        );
        for &raw_id in fetch_entries {
            if raw_id < 0 {
                continue;
            }
            let entry_index = raw_id as usize;
            let Some(spans) = slab.entry_spans(entry_index) else {
                return Err(LoaderError::InvalidArgument(format!(
                    "WeightSlabs entry_index {entry_index} out of bounds ({}) for slab {slab_index}",
                    slab.num_entries()
                )));
            };
            for span in spans {
                batch_ids.push(span.entry_id);
            }
        }
    }
    batch_ids.sort_unstable_by_key(|id| id.0);
    batch_ids.dedup();

    let mut batch = BounceBatch::new();
    {
        let mut guard = store.cache().lock();
        for (slab_index, slab) in slabs.iter().enumerate() {
            let slot_bytes = slab.slot_bytes;
            for (position, &raw_id) in fetch_entries.iter().enumerate() {
                if raw_id < 0 {
                    slot.write_source_pointer(slab_index, position, 0);
                    continue;
                }
                let spans = slab
                    .entry_spans(raw_id as usize)
                    .expect("validated entry_index");
                if spans.is_empty() {
                    let device_pointer =
                        batch.push_zero(&shared.bounce_fetch, slab_index, slot_bytes)?;
                    slot.write_source_pointer(slab_index, position, device_pointer);
                    continue;
                }
                // Fast path: single 16B-aligned span at offset 0 streams zero-copy from mapped
                // pinned RAM; record logical access only at `source_offset == 0`.
                if let [span] = *spans
                    && span.destination_offset == 0
                    && span.source_offset.is_multiple_of(16)
                {
                    let entry_bytes = guard.get_entry_bytes(span.entry_id)?;
                    if can_zero_copy_span(span, entry_bytes, slot_bytes)
                        && let Some(device_pointer) = guard.lookup_mapped_mailbox_read(
                            span.entry_id,
                            entry_bytes,
                            &batch_ids,
                            span.source_offset == 0,
                        )?
                    {
                        active.acquire_entry_lease(store, &mut guard, span.entry_id);
                        slot.write_source_pointer(
                            slab_index,
                            position,
                            device_pointer + span.source_offset as u64,
                        );
                        continue;
                    }
                }
                // Multi-span or unmapped/pageable/cold entry: stage all sorted disjoint spans into
                // one bounce slot and zero-fill every uncovered gap/tail inside `[0..slot_bytes)`.
                let (slot_base, device_pointer) =
                    batch.allocate_slot(&shared.bounce_fetch, slab_index)?;
                let mut cursor = 0usize;
                for &span in spans {
                    if span.destination_offset > cursor {
                        batch
                            .zero_tails
                            .push((slot_base + cursor, span.destination_offset - cursor));
                    }
                    batch.ranges.push(CpuReadRange {
                        id: span.entry_id,
                        source_offset: span.source_offset,
                        destination_offset: slot_base + span.destination_offset,
                        size_bytes: span.size_bytes,
                    });
                    cursor = span.destination_offset + span.size_bytes;
                }
                if cursor < slot_bytes {
                    batch
                        .zero_tails
                        .push((slot_base + cursor, slot_bytes - cursor));
                }
                slot.write_source_pointer(slab_index, position, device_pointer);
            }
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
