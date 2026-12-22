//! Per-target request preparation handlers (`IndexedEntries`, `SegmentedBatch`,
//! `RowTable`, `ExclusiveState`) and [`BounceBatch`] staging helper for the
//! mailbox worker thread (zero GPU API calls).

use std::sync::Arc;

use super::super::wire::{BounceRegion, promoted_bit};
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

    fn push_zero(&mut self, bounce: &BounceRegion, len: usize) -> Result<u64> {
        let (_, dev_ptr, _) = bounce.slot_ptrs(self.slab, self.cursor)?;
        let dst_off = self.cursor * self.stride;
        self.cursor += 1;
        self.zero_tails.push((dst_off, len));
        Ok(dev_ptr)
    }

    fn push_range(
        &mut self,
        bounce: &BounceRegion,
        id: EntryId,
        src_offset: usize,
        len: usize,
        slot_bytes: usize,
    ) -> Result<u64> {
        let (_, dev_ptr, _) = bounce.slot_ptrs(self.slab, self.cursor)?;
        let dst_off = self.cursor * self.stride;
        self.cursor += 1;
        if len > 0 {
            self.ranges.push(CpuReadRange {
                id,
                src_offset,
                dst_offset: dst_off,
                len,
            });
        }
        if len < slot_bytes {
            self.zero_tails.push((dst_off + len, slot_bytes - len));
        }
        Ok(dev_ptr)
    }

    fn flush(self, store: &HostStore, bounce: &BounceRegion) -> Result<()> {
        if self.ranges.is_empty() && self.zero_tails.is_empty() {
            return Ok(());
        }
        let (slab_host_base, _, slab_total_len) = bounce.slab_base_ptrs(self.slab)?;
        // SAFETY: Caller guarantees `bounce_fetch` slab is exclusively owned by CPU until `ack_seq`.
        let slab_buf = unsafe { std::slice::from_raw_parts_mut(slab_host_base, slab_total_len) };
        for &(off, len) in &self.zero_tails {
            slab_buf[off..off + len].fill(0);
        }
        if !self.ranges.is_empty() {
            store.read_cpu_ranges(slab_buf, &self.ranges)?;
        }
        Ok(())
    }
}

pub(super) fn prepare_indexed_entries<'a>(
    ctx: &RequestContext<'a, '_>,
    slab_entry_ids: &[Vec<EntryId>],
    slab_slot_bytes: &[usize],
    active: &mut ActiveExchange<'a>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_items) =
        (ctx.shared, ctx.slot, ctx.num_slabs, ctx.fetch_items);
    if !ctx.evict_items.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "IndexedEntries target does not support evict_items".into(),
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
    for (s, table) in slab_entry_ids.iter().enumerate().take(num_slabs) {
        for &raw_id in fetch_items {
            if raw_id < 0 {
                continue;
            }
            let idx = raw_id as usize;
            if idx >= table.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "IndexedEntries item_id {idx} out of bounds ({}) for slab {s}",
                    table.len()
                )));
            }
            batch_ids.push(table[idx]);
        }
    }

    for (s, table) in slab_entry_ids.iter().enumerate().take(num_slabs) {
        let slot_bytes = slab_slot_bytes[s];
        let mut batch = BounceBatch::new(
            &shared.bounce_fetch,
            s,
            slot_bytes,
            "IndexedEntries slot_bytes",
        )?;

        {
            let mut guard = store.cache().lock();
            for (i, &raw_id) in fetch_items.iter().enumerate() {
                if raw_id < 0 {
                    slot.write_src_ptr(s, i, 0);
                    continue;
                }
                let eid = table[raw_id as usize];
                let entry_len = guard.entry_bytes(eid)?;
                if entry_len > slot_bytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "IndexedEntries EntryId {} len ({entry_len}) > slot_bytes ({slot_bytes})",
                        eid.0
                    )));
                }
                if entry_len == 0 {
                    let dev_ptr = batch.push_zero(&shared.bounce_fetch, slot_bytes)?;
                    slot.write_src_ptr(s, i, dev_ptr);
                    continue;
                }
                // `ChunkArena` spans are 4 KiB-aligned and zero-filled through `alloc_len`;
                // allow direct zero-copy `MappedPinned` reads whenever the span covers `slot_bytes`.
                let span_covers_slot = entry_len
                    .checked_next_multiple_of(4096)
                    .is_some_and(|n| n >= slot_bytes);
                if span_covers_slot
                    && let Some(MailboxReadHit::MappedPinned { dev_ptr }) =
                        guard.lookup_mailbox_read(eid, entry_len, &batch_ids, true, true)?
                {
                    active.lease_entry(store, &mut guard, eid);
                    slot.write_src_ptr(s, i, dev_ptr);
                } else {
                    let dev_ptr =
                        batch.push_range(&shared.bounce_fetch, eid, 0, entry_len, slot_bytes)?;
                    slot.write_src_ptr(s, i, dev_ptr);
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
    ctx: &RequestContext<'a, '_>,
    segment_bytes: usize,
    segments: &[(EntryId, usize, usize)],
    active: &mut ActiveExchange<'a>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_items) =
        (ctx.shared, ctx.slot, ctx.num_slabs, ctx.fetch_items);
    if !ctx.evict_items.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "SegmentedBatch target does not support evict_items".into(),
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

    let mut batch_ids: Vec<EntryId> = Vec::with_capacity(fetch_items.len());
    for &raw_id in fetch_items {
        if raw_id >= 0
            && let Some(&(eid, _, _)) = segments.get(raw_id as usize)
            && !batch_ids.contains(&eid)
        {
            batch_ids.push(eid);
        }
    }

    {
        let mut guard = store.cache().lock();
        for (i, &raw_id) in fetch_items.iter().enumerate() {
            if raw_id < 0 {
                slot.write_src_ptr(0, i, 0);
                continue;
            }
            let idx = raw_id as usize;
            let &(eid, src_off, len) = segments.get(idx).ok_or_else(|| {
                LoaderError::InvalidArgument(format!(
                    "SegmentedBatch segment_id {idx} out of bounds ({})",
                    segments.len()
                ))
            })?;
            if len > segment_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "SegmentedBatch segment len ({len}) exceeds segment_bytes ({segment_bytes})"
                )));
            }
            // Fast path: full segment inside a mapped pinned entry at a 16B-aligned offset
            // streams 100% zero-copy; record logical access only at `src_off == 0` so a
            // multi-segment entry counts once (matching `read_ranges_gpu_api_free`).
            if len == segment_bytes && src_off.is_multiple_of(16) {
                let entry_len = guard.entry_bytes(eid)?;
                if src_off.checked_add(len).is_some_and(|end| end <= entry_len)
                    && let Some(MailboxReadHit::MappedPinned { dev_ptr }) =
                        guard.lookup_mailbox_read(eid, entry_len, &batch_ids, true, src_off == 0)?
                {
                    active.lease_entry(store, &mut guard, eid);
                    slot.write_src_ptr(0, i, dev_ptr + src_off as u64);
                    continue;
                }
            }
            let dev_ptr =
                batch.push_range(&shared.bounce_fetch, eid, src_off, len, segment_bytes)?;
            slot.write_src_ptr(0, i, dev_ptr);
        }
        let retired = guard.take_retired_pageable();
        drop(guard);
        drop(retired);
    }

    batch.flush(store, &shared.bounce_fetch)
}

pub(super) fn prepare_row_table(
    ctx: &RequestContext<'_, '_>,
    row_store: &RowStore,
    table_id: usize,
    field_row_bytes: &[usize],
    field_aligned_strides: &[usize],
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_items) =
        (ctx.shared, ctx.slot, ctx.num_slabs, ctx.fetch_items);
    if !ctx.evict_items.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "RowTable target does not support evict_items".into(),
        ));
    }
    if num_slabs != field_row_bytes.len() {
        return Err(LoaderError::InvalidArgument(format!(
            "RowTable num_slabs ({num_slabs}) != registered fields ({})",
            field_row_bytes.len()
        )));
    }
    let mut row_ids_i64: Vec<i64> = Vec::with_capacity(fetch_items.len());
    let mut active_positions: Vec<usize> = Vec::with_capacity(fetch_items.len());
    for (i, &raw_id) in fetch_items.iter().enumerate() {
        if raw_id < 0 {
            for s in 0..num_slabs {
                slot.write_src_ptr(s, i, 0);
            }
        } else {
            row_ids_i64.push(i64::from(raw_id));
            active_positions.push(i);
        }
    }
    if row_ids_i64.is_empty() {
        return Ok(());
    }
    let n_active = row_ids_i64.len();
    if n_active > shared.bounce_fetch.max_items {
        return Err(LoaderError::InvalidArgument(format!(
            "RowTable request ({n_active} rows) exceeds max_bounce_items ({})",
            shared.bounce_fetch.max_items
        )));
    }

    // Fast path: when every field's row_bytes equals its bounce stride (multiple of 64B),
    // gather directly into `bounce_fetch` with zero extra host copy.
    let direct_ok =
        (0..num_slabs).all(|s| field_row_bytes[s] == shared.bounce_fetch.slab_strides[s]);
    if direct_ok {
        let field_offs: Vec<usize> = shared
            .bounce_fetch
            .slab_offsets
            .iter()
            .copied()
            .take(num_slabs)
            .collect();
        // SAFETY: `bounce_fetch` is exclusively owned by CPU until `ack_seq`.
        let full_buf = unsafe {
            std::slice::from_raw_parts_mut(
                shared.bounce_fetch.host_ptr as *mut u8,
                shared.bounce_fetch.len,
            )
        };
        row_store.gather_packed_i64(table_id, &row_ids_i64, full_buf, &field_offs)?;
        for s in 0..num_slabs {
            for (pos, &item_idx) in active_positions.iter().enumerate() {
                let (_, dev_ptr, _) = shared.bounce_fetch.slot_ptrs(s, pos)?;
                slot.write_src_ptr(s, item_idx, dev_ptr);
            }
        }
        return Ok(());
    }

    // General path: gather tightly packed rows into reusable `scratch`, then scatter into
    // 64B-aligned bounce slots (guaranteeing 16B `vec16` alignment for every row).
    let (field_offs, total_packed) =
        crate::row_store::compute_packed_field_offsets(field_row_bytes, n_active)?;
    if scratch.len() < total_packed {
        scratch.resize(total_packed, 0);
    }
    row_store.gather_packed_i64(
        table_id,
        &row_ids_i64,
        &mut scratch[..total_packed],
        &field_offs,
    )?;
    for s in 0..num_slabs {
        let rb = field_row_bytes[s];
        let aligned = field_aligned_strides[s];
        let f_base = field_offs[s];
        for (pos, &item_idx) in active_positions.iter().enumerate() {
            let (dst_ptr, dev_ptr, stride) = shared.bounce_fetch.slot_ptrs(s, pos)?;
            debug_assert!(aligned <= stride);
            let src_slice = &scratch[f_base + pos * rb..f_base + (pos + 1) * rb];
            // SAFETY: `dst_ptr` points to a disjoint `stride`-byte bounce slot.
            unsafe {
                std::ptr::copy_nonoverlapping(src_slice.as_ptr(), dst_ptr, rb);
                if aligned > rb {
                    std::ptr::write_bytes(dst_ptr.add(rb), 0, aligned - rb);
                }
            }
            slot.write_src_ptr(s, item_idx, dev_ptr);
        }
    }
    Ok(())
}

pub(super) fn prepare_exclusive_state<'a>(
    ctx: &RequestContext<'a, '_>,
    state_map: &Arc<HostStateMap>,
    active: &mut ActiveExchange<'a>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_items, evict_items, promoted_mask) = (
        ctx.shared,
        ctx.slot,
        ctx.num_slabs,
        ctx.fetch_items,
        ctx.evict_items,
        &ctx.promoted_mask,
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

    // 1. Snapshot `Option<EntryId>` for fetched items under brief `entries` lock.
    let mut fetch_eids: Vec<Option<EntryId>> = Vec::with_capacity(fetch_items.len());
    let mut protect_ids: Vec<EntryId> = Vec::new();
    if !fetch_items.is_empty() {
        let entries = state_map.entries.lock();
        for (i, &raw_id) in fetch_items.iter().enumerate() {
            if raw_id < 0 {
                fetch_eids.push(None);
                continue;
            }
            let item_id = raw_id as usize;
            if item_id >= max_entries {
                return Err(LoaderError::InvalidArgument(format!(
                    "ExclusiveState fetch item_id {item_id} out of range [0, {max_entries})"
                )));
            }
            let eid = entries[item_id];
            if let Some(id) = eid {
                protect_ids.push(id);
                if promoted_bit(promoted_mask, i) {
                    active.promoted_item_ids.push(item_id);
                }
            }
            fetch_eids.push(eid);
        }
    }

    // Validate evict_items bounds up front before mutating any state.
    for &raw_id in evict_items {
        if raw_id >= 0 && (raw_id as usize) >= max_entries {
            return Err(LoaderError::InvalidArgument(format!(
                "ExclusiveState evict item_id {raw_id} out of range [0, {max_entries})"
            )));
        }
    }

    // 2. Prepare H2D fetch pointers (`src_ptrs`): zero-copy mapped pinned or bounce copy.
    if !fetch_items.is_empty() {
        let mut bounce_cursor = 0usize;
        let mut host_copies: Vec<(*const u8, *mut u8, usize)> = Vec::new();
        {
            let mut guard = store.cache().lock();
            for (i, &raw_id) in fetch_items.iter().enumerate() {
                if raw_id < 0 {
                    slot.write_src_ptr(0, i, 0);
                    continue;
                }
                let Some(eid) = fetch_eids[i] else {
                    let (dst_ptr, dev_ptr, stride) =
                        shared.bounce_fetch.slot_ptrs(0, bounce_cursor)?;
                    if entry_bytes > stride {
                        return Err(LoaderError::InvalidArgument(format!(
                            "ExclusiveState entry_bytes ({entry_bytes}) > bounce stride ({stride})"
                        )));
                    }
                    bounce_cursor += 1;
                    // SAFETY: Exclusive CPU ownership of bounce slot until `ack_seq`.
                    unsafe { std::ptr::write_bytes(dst_ptr, 0, entry_bytes) };
                    slot.write_src_ptr(0, i, dev_ptr);
                    continue;
                };
                match guard.lookup_mailbox_read(eid, entry_bytes, &protect_ids, false, true)? {
                    Some(MailboxReadHit::MappedPinned { dev_ptr }) => {
                        active.lease_entry(store, &mut guard, eid);
                        slot.write_src_ptr(0, i, dev_ptr);
                    }
                    Some(MailboxReadHit::HostCopy { host_ptr }) => {
                        let (dst_ptr, dev_ptr, stride) =
                            shared.bounce_fetch.slot_ptrs(0, bounce_cursor)?;
                        if entry_bytes > stride {
                            return Err(LoaderError::InvalidArgument(format!(
                                "ExclusiveState entry_bytes ({entry_bytes}) > bounce stride ({stride})"
                            )));
                        }
                        bounce_cursor += 1;
                        active.lease_entry(store, &mut guard, eid);
                        host_copies.push((host_ptr, dst_ptr, entry_bytes));
                        slot.write_src_ptr(0, i, dev_ptr);
                    }
                    None => {
                        return Err(LoaderError::State(format!(
                            "ExclusiveState EntryId {} missing from HostStore RAM",
                            eid.0
                        )));
                    }
                }
            }
            let retired = guard.take_retired_pageable();
            drop(guard);
            drop(retired);
        }
        for (src_ptr, dst_ptr, len) in host_copies {
            // SAFETY: `src_ptr` is protected by `active.read_pins`; `dst_ptr` is a disjoint
            // bounce slot exclusively owned by CPU until `ack_seq`.
            unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, len) };
        }
    }

    // 3. Prepare D2H eviction pointers (`dst_ptrs`): reserve zero-copy mapped pinned spans
    //    when available, else allocate coherent `bounce_evict` slots.
    if !evict_items.is_empty() {
        let bounce_evict = shared.bounce_evict.as_ref().ok_or_else(|| {
            LoaderError::InvalidArgument("MailboxStager was created with enable_evict=false".into())
        })?;
        let mut evict_bounce_cursor = 0usize;
        let mut guard = store.cache().lock();
        for (i, &raw_id) in evict_items.iter().enumerate() {
            if raw_id < 0 {
                slot.write_dst_ptr(0, i, 0);
                continue;
            }
            let item_id = raw_id as usize;
            if let Some((new_eid, dev_ptr)) =
                guard.reserve_pinned_state_write(entry_bytes, state_map.res_id, &protect_ids)?
            {
                active.direct_evicts.push(PendingEvictDirect {
                    item_id,
                    entry_id: new_eid,
                });
                slot.write_dst_ptr(0, i, dev_ptr);
            } else {
                let (_, dev_ptr, stride) = bounce_evict.slot_ptrs(0, evict_bounce_cursor)?;
                if entry_bytes > stride {
                    return Err(LoaderError::InvalidArgument(format!(
                        "ExclusiveState entry_bytes ({entry_bytes}) > evict bounce stride ({stride})"
                    )));
                }
                active.bounce_evicts.push(PendingEvictBounce {
                    item_id,
                    bounce_idx: evict_bounce_cursor,
                    nbytes: entry_bytes,
                });
                evict_bounce_cursor += 1;
                slot.write_dst_ptr(0, i, dev_ptr);
            }
        }
        let retired = guard.take_retired_pageable();
        drop(guard);
        drop(retired);
    }

    Ok(())
}
