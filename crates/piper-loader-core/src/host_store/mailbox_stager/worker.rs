//! Lock-free-I/O mailbox worker thread, exchange lifecycle state, and dispatch loop
//! (zero GPU API calls).

mod handlers;

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::thread;
use std::time::Duration;

use parking_lot::Mutex;

use self::handlers::{
    prepare_exclusive_state, prepare_indexed_entries, prepare_row_table, prepare_segmented_batch,
};
use super::super::ram_cache::{CacheStep, EntryReadLease, RamCache};
use super::super::{EntryId, HostStateMap, HostStore};
use super::wire::{BounceRegion, SlotView};
use crate::error::{LoaderError, Result};
use crate::row_store::RowStore;

const SPIN_IDLE_ITERS: u32 = 4096;
const YIELD_IDLE_ITERS: u32 = 64;
pub(super) const SPIN_DONE_ITERS: u32 = 65536;
const IDLE_SLEEP: Duration = Duration::from_micros(50);
pub(super) const DONE_SLEEP: Duration = Duration::from_micros(10);

pub(super) enum TargetKind {
    IndexedEntries {
        slab_entry_ids: Vec<Vec<EntryId>>,
        slab_slot_bytes: Vec<usize>,
    },
    SegmentedBatch {
        segment_bytes: usize,
        segments: Vec<(EntryId, usize, usize)>,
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
    fn latch_error(&self, msg: String) {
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
    read_leases: Vec<EntryReadLease<'a>>,
    state_map: Option<Arc<HostStateMap>>,
    promoted_item_ids: Vec<usize>,
    direct_evicts: Vec<PendingEvictDirect>,
    bounce_evicts: Vec<PendingEvictBounce>,
}

impl<'a> ActiveExchange<'a> {
    fn new() -> Self {
        Self {
            read_leases: Vec::new(),
            state_map: None,
            promoted_item_ids: Vec::new(),
            direct_evicts: Vec::new(),
            bounce_evicts: Vec::new(),
        }
    }

    /// Reserve storage before acquiring `EntryReadLease` so an allocation failure can never
    /// drop a live lease while `guard` is held.
    #[inline]
    fn lease_entry(&mut self, store: &'a HostStore, guard: &mut RamCache, eid: EntryId) {
        self.read_leases.reserve(1);
        self.read_leases
            .push(EntryReadLease::acquire(store.cache(), guard, eid));
    }

    fn abort_before_ack(mut self, store: &HostStore) {
        let mut guard = store.cache().lock();
        for lease in self.read_leases.drain(..) {
            lease.release_locked(&mut guard);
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
        // 1. Release all read leases first so promoted entries become idle immediately.
        {
            let mut guard = store.cache().lock();
            for lease in self.read_leases.drain(..) {
                lease.release_locked(&mut guard);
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
                        let s =
                            guard.insert_state(data, false, state_map.res_id, false, false, &[]);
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
                TargetKind::IndexedEntries {
                    slab_entry_ids,
                    slab_slot_bytes,
                } => prepare_indexed_entries(&ctx, slab_entry_ids, slab_slot_bytes, &mut active),
                TargetKind::SegmentedBatch {
                    segment_bytes,
                    segments,
                } => prepare_segmented_batch(&ctx, *segment_bytes, segments, &mut active),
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
                // hold zero-copy pointers into `HostStore` chunks. Keep read leases & reserved D2H
                // spans alive forever rather than letting them be reused or unmapped.
                std::mem::forget(active);
            } else {
                // `close()` finished `device_synchronize()`, so GPU is idle; release read leases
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

        // Release slot for future reuse only AFTER all leases are released and bounce D2H drained.
        slot.write_free_gen(slot_gen + 1);
        shared.completed_seq.store(expected_seq, Ordering::Release);
        expected_seq += 1;
    }
}
