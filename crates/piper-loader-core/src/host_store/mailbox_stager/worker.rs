//! Lock-free-I/O mailbox worker thread and target request handlers (zero GPU API calls).

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::thread;
use std::time::Duration;

use parking_lot::Mutex;

use super::super::ram_cache::{CacheStep, EntryReadPin, MailboxReadHit, RamCache};
use super::super::{CpuReadRange, EntryId, HostStore};
use super::ChunkSpanSpec;
use super::state_map::HostStateMap;
use super::wire::{BounceRegion, SlotView, promoted_bit};
use crate::error::{LoaderError, Result};
use crate::row_store::RowStore;

const SPIN_IDLE_ITERS: u32 = 4096;
const YIELD_IDLE_ITERS: u32 = 64;
pub(super) const SPIN_DONE_ITERS: u32 = 65536;
const IDLE_SLEEP: Duration = Duration::from_micros(50);
pub(super) const DONE_SLEEP: Duration = Duration::from_micros(10);

pub(super) enum TargetKind {
    IndexedWeights {
        slab_entry_ids: Vec<Vec<EntryId>>,
        slab_slot_bytes: Vec<usize>,
    },
    ChunkedBatch {
        chunk_bytes: usize,
        chunks: Vec<ChunkSpanSpec>,
    },
    RowTable {
        row_store: Arc<RowStore>,
        table_id: usize,
        field_row_bytes: Vec<usize>,
        field_aligned_strides: Vec<usize>,
    },
    ExclusiveState {
        state_map: Arc<HostStateMap>,
    },
}

pub(super) struct SharedState {
    pub(super) store: Arc<HostStore>,
    pub(super) ring_host_ptr: usize,
    pub(super) num_slots: usize,
    pub(super) max_items: usize,
    pub(super) max_slabs: usize,
    pub(super) off_evict_items: usize,
    pub(super) off_src_ptrs: usize,
    pub(super) off_dst_ptrs: usize,
    pub(super) slot_stride_bytes: usize,
    pub(super) bounce_fetch: BounceRegion,
    pub(super) bounce_evict: Option<BounceRegion>,
    pub(super) targets: Mutex<HashMap<i32, Arc<TargetKind>>>,
    pub(super) abort: AtomicBool,
    pub(super) stop: AtomicBool,
    pub(super) sync_failed: AtomicBool,
    pub(super) completed_seq: AtomicI64,
    pub(super) latched_error: Mutex<Option<String>>,
}

impl SharedState {
    #[inline]
    pub(super) fn slot_view(&self, slot_idx: usize) -> SlotView {
        SlotView::from_parts(
            self.ring_host_ptr + slot_idx * self.slot_stride_bytes,
            self.off_evict_items,
            self.off_src_ptrs,
            self.off_dst_ptrs,
            self.max_items,
        )
    }

    #[inline]
    pub(super) fn latch_error(&self, msg: String) {
        let mut guard = self.latched_error.lock();
        if guard.is_none() {
            *guard = Some(msg);
        }
        self.abort.store(true, Ordering::Release);
    }
}

struct PendingEvictBounce {
    item_id: usize,
    bounce_idx: usize,
    nbytes: usize,
}

struct PendingEvictDirect {
    item_id: usize,
    entry_id: EntryId,
}

struct ActiveExchange<'a> {
    read_pins: Vec<EntryReadPin<'a>>,
    state_map: Option<Arc<HostStateMap>>,
    promoted_item_ids: Vec<usize>,
    direct_evicts: Vec<PendingEvictDirect>,
    bounce_evicts: Vec<PendingEvictBounce>,
}

impl<'a> ActiveExchange<'a> {
    fn new() -> Self {
        Self {
            read_pins: Vec::new(),
            state_map: None,
            promoted_item_ids: Vec::new(),
            direct_evicts: Vec::new(),
            bounce_evicts: Vec::new(),
        }
    }

    /// Reserve storage before acquiring `EntryReadPin` so an allocation failure can never
    /// drop a live pin while `guard` is held.
    #[inline]
    fn pin_entry(&mut self, store: &'a HostStore, guard: &mut RamCache, eid: EntryId) {
        self.read_pins.reserve(1);
        self.read_pins
            .push(EntryReadPin::acquire(store.cache(), guard, eid));
    }

    fn abort_before_ack(mut self, store: &HostStore) {
        let mut guard = store.cache().lock();
        for pin in self.read_pins.drain(..) {
            pin.release_locked(&mut guard);
        }
        for ev in self.direct_evicts.drain(..) {
            guard.abort_pinned_state_write(ev.entry_id);
        }
        let retired = guard.take_retired_pageable();
        drop(guard);
        drop(retired);
    }

    fn finish_after_done(mut self, shared: &SharedState) -> Result<()> {
        let store = &shared.store;
        // 1. Release all read pins first so promoted entries become idle immediately.
        {
            let mut guard = store.cache().lock();
            for pin in self.read_pins.drain(..) {
                pin.release_locked(&mut guard);
            }
        }

        let Some(state_map) = self.state_map.take() else {
            return Ok(());
        };

        // 2. Exclusive deletion: free host copies of promoted items BEFORE committing
        //    or inserting newly evicted items so swap host RAM stays strictly ~1x.
        if !self.promoted_item_ids.is_empty() {
            let mut to_delete: Vec<EntryId> = Vec::with_capacity(self.promoted_item_ids.len());
            {
                let mut entries = state_map.entries.lock();
                for &item_id in &self.promoted_item_ids {
                    if let Some(eid) = entries[item_id].take() {
                        to_delete.push(eid);
                    }
                }
            }
            if !to_delete.is_empty() {
                let mut guard = store.cache().lock();
                for eid in to_delete {
                    guard.delete_state_no_gpu_api(eid);
                }
            }
        }

        // 3. Commit direct zero-copy D2H pinned writes and install into `HostStateMap`.
        if !self.direct_evicts.is_empty() {
            {
                let mut guard = store.cache().lock();
                for ev in &self.direct_evicts {
                    guard.commit_pinned_state_write(ev.entry_id);
                }
            }
            let mut replaced_old: Vec<EntryId> = Vec::new();
            {
                let mut entries = state_map.entries.lock();
                for ev in self.direct_evicts.drain(..) {
                    if let Some(old) = entries[ev.item_id].replace(ev.entry_id) {
                        replaced_old.push(old);
                    }
                }
            }
            if !replaced_old.is_empty() {
                let mut guard = store.cache().lock();
                for old in replaced_old {
                    guard.delete_state_no_gpu_api(old);
                }
            }
        }

        // 4. Drain bounce-buffered D2H writes into `HostStore` (mandatory 2-pass state
        //    allocator, zero GPU API calls).
        if !self.bounce_evicts.is_empty() {
            let bounce_evict = shared
                .bounce_evict
                .as_ref()
                .ok_or_else(|| LoaderError::State("missing bounce_evict buffer".into()))?;
            let mut first_err: Option<LoaderError> = None;
            for ev in self.bounce_evicts.drain(..) {
                let (ptr, _, stride) = bounce_evict.slot_ptrs(0, ev.bounce_idx)?;
                debug_assert!(ev.nbytes <= stride);
                // SAFETY: GPU wrote `done_seq` with Release (observed with Acquire),
                // so `[ptr .. ptr + ev.nbytes)` is fully visible and exclusively owned
                // by CPU until `free_gen` is written.
                let data = unsafe { std::slice::from_raw_parts(ptr as *const u8, ev.nbytes) };
                let existing = state_map.entries.lock()[ev.item_id];
                let res = if let Some(eid) = existing {
                    let mut guard = store.cache().lock();
                    let r = guard.overwrite_state(eid, data, false, false);
                    let retired = guard.take_retired_pageable();
                    drop(guard);
                    drop(retired);
                    r
                } else {
                    let (step, retired) = {
                        let mut guard = store.cache().lock();
                        let s = guard.insert_state(data, false, false, false, &[]);
                        let r = guard.take_retired_pageable();
                        (s, r)
                    };
                    drop(retired);
                    match step {
                        Ok(CacheStep::Done(new_id)) => {
                            let old = state_map.entries.lock()[ev.item_id].replace(new_id);
                            if let Some(old_id) = old {
                                store.cache().lock().delete_state_no_gpu_api(old_id);
                            }
                            Ok(())
                        }
                        Ok(CacheStep::NeedPinnedChunk(_)) => Err(LoaderError::State(
                            "unexpected NeedPinnedChunk in mailbox worker".into(),
                        )),
                        Err(e) => Err(e),
                    }
                };
                if let Err(err) = res
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }
        Ok(())
    }
}

struct RequestContext<'a, 'b> {
    shared: &'a SharedState,
    slot: SlotView,
    num_slabs: usize,
    fetch_items: &'b [i32],
    evict_items: &'b [i32],
    promoted_mask: [u64; 4],
}

fn fill_bounce_slab(
    store: &HostStore,
    slab_host_base: *mut u8,
    slab_total_len: usize,
    zero_tails: &[(usize, usize)],
    bounce_ranges: &[CpuReadRange],
) -> Result<()> {
    if bounce_ranges.is_empty() && zero_tails.is_empty() {
        return Ok(());
    }
    // SAFETY: Caller guarantees `bounce_fetch` slab is exclusively owned by CPU until `ack_seq`.
    let slab_buf = unsafe { std::slice::from_raw_parts_mut(slab_host_base, slab_total_len) };
    for &(off, len) in zero_tails {
        slab_buf[off..off + len].fill(0);
    }
    if !bounce_ranges.is_empty() {
        store.read_cpu_ranges(slab_buf, bounce_ranges)?;
    }
    Ok(())
}

fn prepare_indexed_weights<'a>(
    ctx: &RequestContext<'a, '_>,
    slab_entry_ids: &[Vec<EntryId>],
    slab_slot_bytes: &[usize],
    active: &mut ActiveExchange<'a>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_items) =
        (ctx.shared, ctx.slot, ctx.num_slabs, ctx.fetch_items);
    if !ctx.evict_items.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "IndexedWeights target does not support evict_items".into(),
        ));
    }
    if num_slabs != slab_entry_ids.len() {
        return Err(LoaderError::InvalidArgument(format!(
            "IndexedWeights num_slabs ({num_slabs}) != registered slabs ({})",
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
                    "IndexedWeights item_id {idx} out of bounds ({}) for slab {s}",
                    table.len()
                )));
            }
            batch_ids.push(table[idx]);
        }
    }

    for (s, table) in slab_entry_ids.iter().enumerate().take(num_slabs) {
        let slot_bytes = slab_slot_bytes[s];
        let mut bounce_ranges: Vec<CpuReadRange> = Vec::new();
        let mut zero_tails: Vec<(usize, usize)> = Vec::new();
        let mut bounce_cursor = 0usize;
        let (slab_host_base, _, slab_total_len) = shared.bounce_fetch.slab_base_ptrs(s)?;
        let slab_stride = shared.bounce_fetch.slab_strides[s];
        if slot_bytes > slab_stride {
            return Err(LoaderError::InvalidArgument(format!(
                "IndexedWeights slab {s} slot_bytes ({slot_bytes}) exceeds bounce stride ({slab_stride})"
            )));
        }

        {
            let mut guard = store.cache().lock();
            for (i, &raw_id) in fetch_items.iter().enumerate() {
                if raw_id < 0 {
                    slot.write_src_ptr(s, i, 0);
                    continue;
                }
                let eid = table[raw_id as usize];
                let entry_len = guard.entry_nbytes(eid)?;
                if entry_len > slot_bytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "IndexedWeights EntryId {} len ({entry_len}) > slot_bytes ({slot_bytes})",
                        eid.0
                    )));
                }
                if entry_len == 0 {
                    let (_, dev_ptr, _) = shared.bounce_fetch.slot_ptrs(s, bounce_cursor)?;
                    let dst_off = bounce_cursor * slab_stride;
                    bounce_cursor += 1;
                    zero_tails.push((dst_off, slot_bytes));
                    slot.write_src_ptr(s, i, dev_ptr);
                    continue;
                }
                // `ChunkArena` spans are 4 KiB-aligned; require the span to cover `slot_bytes`
                // before exposing a direct zero-copy `MappedPinned` pointer to GPU kernels.
                let span_covers_slot = entry_len
                    .checked_next_multiple_of(4096)
                    .is_some_and(|n| n >= slot_bytes);
                if span_covers_slot
                    && let Some(MailboxReadHit::MappedPinned { dev_ptr }) =
                        guard.lookup_mailbox_read(eid, entry_len, &batch_ids, true)?
                {
                    active.pin_entry(store, &mut guard, eid);
                    slot.write_src_ptr(s, i, dev_ptr);
                } else {
                    let (_, dev_ptr, _) = shared.bounce_fetch.slot_ptrs(s, bounce_cursor)?;
                    let dst_off = bounce_cursor * slab_stride;
                    bounce_cursor += 1;
                    slot.write_src_ptr(s, i, dev_ptr);
                    bounce_ranges.push(CpuReadRange {
                        id: eid,
                        src_offset: 0,
                        dst_offset: dst_off,
                        len: entry_len,
                    });
                    if entry_len < slot_bytes {
                        zero_tails.push((dst_off + entry_len, slot_bytes - entry_len));
                    }
                }
            }
            let retired = guard.take_retired_pageable();
            drop(guard);
            drop(retired);
        }

        fill_bounce_slab(
            store,
            slab_host_base,
            slab_total_len,
            &zero_tails,
            &bounce_ranges,
        )?;
    }
    Ok(())
}

fn prepare_chunked_batch<'a>(
    ctx: &RequestContext<'a, '_>,
    chunk_bytes: usize,
    chunks: &[ChunkSpanSpec],
    active: &mut ActiveExchange<'a>,
) -> Result<()> {
    let (shared, slot, num_slabs, fetch_items) =
        (ctx.shared, ctx.slot, ctx.num_slabs, ctx.fetch_items);
    if !ctx.evict_items.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "ChunkedBatch target does not support evict_items".into(),
        ));
    }
    if num_slabs != 1 {
        return Err(LoaderError::InvalidArgument(format!(
            "ChunkedBatch requires num_slabs == 1, got {num_slabs}"
        )));
    }
    let store = &shared.store;
    let (slab_host_base, _, slab_total_len) = shared.bounce_fetch.slab_base_ptrs(0)?;
    let slab_stride = shared.bounce_fetch.slab_strides[0];
    if chunk_bytes > slab_stride {
        return Err(LoaderError::InvalidArgument(format!(
            "ChunkedBatch chunk_bytes ({chunk_bytes}) exceeds bounce stride ({slab_stride})"
        )));
    }

    let mut bounce_ranges: Vec<CpuReadRange> = Vec::new();
    let mut zero_tails: Vec<(usize, usize)> = Vec::new();
    let mut bounce_cursor = 0usize;

    {
        let mut guard = store.cache().lock();
        for (i, &raw_id) in fetch_items.iter().enumerate() {
            if raw_id < 0 {
                slot.write_src_ptr(0, i, 0);
                continue;
            }
            let idx = raw_id as usize;
            let spec = chunks.get(idx).ok_or_else(|| {
                LoaderError::InvalidArgument(format!(
                    "ChunkedBatch chunk_id {idx} out of bounds ({})",
                    chunks.len()
                ))
            })?;
            // Fast path: single range covering [0..chunk_bytes) inside a mapped pinned entry
            // at a 16B-aligned source offset streams 100% zero-copy!
            if spec.ranges.len() == 1 {
                let (eid, src_off, dst_off, len) = spec.ranges[0];
                if dst_off == 0 && len == chunk_bytes && src_off.is_multiple_of(16) {
                    let entry_len = guard.entry_nbytes(eid)?;
                    if src_off.saturating_add(len) <= entry_len
                        && let Some(MailboxReadHit::MappedPinned { dev_ptr }) =
                            guard.lookup_mailbox_read(eid, entry_len, &[], true)?
                    {
                        active.pin_entry(store, &mut guard, eid);
                        slot.write_src_ptr(0, i, dev_ptr + src_off as u64);
                        continue;
                    }
                }
            }
            // Bounce path: stage ranges into bounce slot `bounce_cursor`.
            let (_, dev_ptr, _) = shared.bounce_fetch.slot_ptrs(0, bounce_cursor)?;
            let base_off = bounce_cursor * slab_stride;
            bounce_cursor += 1;
            slot.write_src_ptr(0, i, dev_ptr);
            let mut covered = 0usize;
            for &(eid, src_off, dst_off, len) in &spec.ranges {
                let end = dst_off.checked_add(len).ok_or_else(|| {
                    LoaderError::InvalidArgument("ChunkedBatch range overflow".into())
                })?;
                if end > chunk_bytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "ChunkedBatch range [{dst_off}..{end}) exceeds chunk_bytes ({chunk_bytes})"
                    )));
                }
                covered = covered.saturating_add(len);
                bounce_ranges.push(CpuReadRange {
                    id: eid,
                    src_offset: src_off,
                    dst_offset: base_off + dst_off,
                    len,
                });
            }
            // Zero the full bounce slot whenever ranges might leave gaps or an uninitialized tail.
            let single_full =
                spec.ranges.len() == 1 && spec.ranges[0].2 == 0 && covered == chunk_bytes;
            if !single_full {
                zero_tails.push((base_off, chunk_bytes));
            }
        }
        let retired = guard.take_retired_pageable();
        drop(guard);
        drop(retired);
    }

    fill_bounce_slab(
        store,
        slab_host_base,
        slab_total_len,
        &zero_tails,
        &bounce_ranges,
    )
}

fn prepare_row_table(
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

fn prepare_exclusive_state<'a>(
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
                match guard.lookup_mailbox_read(eid, entry_bytes, &protect_ids, false)? {
                    Some(MailboxReadHit::MappedPinned { dev_ptr }) => {
                        active.pin_entry(store, &mut guard, eid);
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
                        active.pin_entry(store, &mut guard, eid);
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
                guard.reserve_pinned_state_write(entry_bytes, &protect_ids)?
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

pub(super) fn worker_loop(shared: Arc<SharedState>) {
    let mut expected_seq: i64 = 1;
    let mut fetch_items: Vec<i32> = Vec::with_capacity(shared.max_items);
    let mut evict_items: Vec<i32> = Vec::with_capacity(shared.max_items);
    let mut row_scratch: Vec<u8> = Vec::new();
    let mut idle_spins: u32 = 0;

    let wait_until_stop = |shared: &SharedState| {
        while !shared.stop.load(Ordering::Acquire) {
            thread::sleep(DONE_SLEEP);
        }
    };

    loop {
        if shared.stop.load(Ordering::Acquire) {
            break;
        }
        let slot_idx = ((expected_seq - 1) % (shared.num_slots as i64)) as usize;
        let slot_gen = (expected_seq - 1) / (shared.num_slots as i64);
        let slot = shared.slot_view(slot_idx);

        if slot.read_req_seq() != expected_seq {
            if idle_spins < SPIN_IDLE_ITERS {
                idle_spins += 1;
                std::hint::spin_loop();
            } else if idle_spins < SPIN_IDLE_ITERS + YIELD_IDLE_ITERS {
                idle_spins += 1;
                thread::yield_now();
            } else {
                thread::sleep(IDLE_SLEEP);
            }
            continue;
        }
        idle_spins = 0;

        // If aborted (prior fatal error or `close()` in progress), immediately NACK once
        // without waiting for `done_seq`, then wait quietly until `stop` (GPU latches
        // `mailbox.status` and will not advance `seq` or ring again).
        if shared.abort.load(Ordering::Acquire) {
            slot.write_ack(expected_seq, -1);
            wait_until_stop(&shared);
            break;
        }

        let mut active = ActiveExchange::new();
        let prepare_res = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
            let (raw_nf, raw_ne, raw_ns, tag, _flags, promoted_mask) = slot.read_header();
            if raw_nf < 0
                || raw_ne < 0
                || raw_ns <= 0
                || (raw_nf as usize) > shared.max_items
                || (raw_ne as usize) > shared.max_items
                || (raw_ns as usize) > shared.max_slabs
            {
                return Err(LoaderError::InvalidArgument(format!(
                    "invalid HostMailbox header: num_fetch={raw_nf}, num_evict={raw_ne}, num_slabs={raw_ns}"
                )));
            }
            let num_fetch = raw_nf as usize;
            let num_evict = raw_ne as usize;
            let num_slabs = raw_ns as usize;
            slot.read_fetch_items(num_fetch, &mut fetch_items);
            slot.read_evict_items(num_evict, &mut evict_items);

            let target = shared.targets.lock().get(&tag).cloned().ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown HostMailbox tag {tag}"))
            })?;

            let ctx = RequestContext {
                shared: &shared,
                slot,
                num_slabs,
                fetch_items: &fetch_items,
                evict_items: &evict_items,
                promoted_mask,
            };

            match target.as_ref() {
                TargetKind::IndexedWeights {
                    slab_entry_ids,
                    slab_slot_bytes,
                } => prepare_indexed_weights(&ctx, slab_entry_ids, slab_slot_bytes, &mut active),
                TargetKind::ChunkedBatch {
                    chunk_bytes,
                    chunks,
                } => prepare_chunked_batch(&ctx, *chunk_bytes, chunks, &mut active),
                TargetKind::RowTable {
                    row_store,
                    table_id,
                    field_row_bytes,
                    field_aligned_strides,
                } => prepare_row_table(
                    &ctx,
                    row_store,
                    *table_id,
                    field_row_bytes,
                    field_aligned_strides,
                    &mut row_scratch,
                ),
                TargetKind::ExclusiveState { state_map } => {
                    prepare_exclusive_state(&ctx, state_map, &mut active)
                }
            }
        }));

        match prepare_res {
            Ok(Ok(())) => {
                // Publish pointers + status = 0 with Release fence.
                slot.write_ack(expected_seq, 0);
            }
            Ok(Err(err)) => {
                active.abort_before_ack(&shared.store);
                shared.latch_error(err.to_string());
                slot.write_ack(expected_seq, -1);
                wait_until_stop(&shared);
                break;
            }
            Err(_) => {
                active.abort_before_ack(&shared.store);
                shared
                    .latch_error("MailboxStager worker panicked during request preparation".into());
                slot.write_ack(expected_seq, -1);
                wait_until_stop(&shared);
                break;
            }
        }

        // Wait for GPU to finish reading `src_ptrs` and writing `dst_ptrs` (`done_seq == seq`).
        let mut done_spins: u32 = 0;
        let mut saw_done = false;
        loop {
            if slot.read_done_seq() == expected_seq {
                saw_done = true;
                break;
            }
            if shared.stop.load(Ordering::Acquire) {
                break;
            }
            if done_spins < SPIN_DONE_ITERS {
                done_spins += 1;
                std::hint::spin_loop();
            } else {
                thread::sleep(DONE_SLEEP);
            }
        }

        if !saw_done {
            if shared.sync_failed.load(Ordering::Acquire) {
                // Leak-over-UAF: `device_synchronize()` failed in `close()`, so GPU may still
                // hold zero-copy pointers into `HostStore` slabs. Keep read pins & reserved D2H
                // spans alive forever rather than letting them be reused or unmapped.
                std::mem::forget(active);
            } else {
                // `close()` finished `device_synchronize()`, so GPU is idle; release read pins
                // and discard any uncommitted direct D2H writes cleanly before exiting.
                active.abort_before_ack(&shared.store);
            }
            break;
        }

        let finish_res = catch_unwind(AssertUnwindSafe(|| active.finish_after_done(&shared)));
        match finish_res {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                shared.latch_error(err.to_string());
            }
            Err(_) => {
                shared.latch_error("MailboxStager worker panicked during post-done commit".into());
            }
        }

        // Release slot for future reuse only AFTER all pins are released and bounce D2H drained.
        slot.write_free_gen(slot_gen + 1);
        shared.completed_seq.store(expected_seq, Ordering::Release);
        expected_seq += 1;
    }
}
