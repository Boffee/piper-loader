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
    pub(super) ring_host_pointer: usize,
    pub(super) num_slots: usize,
    pub(super) max_entries: usize,
    pub(super) max_slabs: usize,
    pub(super) offset_evict_entries: usize,
    pub(super) offset_source_pointers: usize,
    pub(super) offset_destination_pointers: usize,
    pub(super) slot_stride_bytes: usize,
    pub(super) bounce_fetch: BounceRegion,
    pub(super) bounce_evict: Option<BounceRegion>,
    pub(super) targets: Mutex<HashMap<i32, Arc<TargetKind>>>,
    pub(super) abort: AtomicBool,
    pub(super) stop: AtomicBool,
    pub(super) synchronize_failed: AtomicBool,
    pub(super) completed_sequence: AtomicI64,
    pub(super) latched_error: Mutex<Option<String>>,
}

impl SharedState {
    #[inline]
    pub(super) fn get_slot_view(&self, slot_index: usize) -> SlotView {
        SlotView::from_parts(
            self.ring_host_pointer + slot_index * self.slot_stride_bytes,
            self.offset_evict_entries,
            self.offset_source_pointers,
            self.offset_destination_pointers,
            self.max_entries,
        )
    }

    #[inline]
    fn latch_error(&self, message: String) {
        let mut guard = self.latched_error.lock();
        if guard.is_none() {
            *guard = Some(message);
        }
        self.abort.store(true, Ordering::Release);
    }
}

struct PendingEvictBounce {
    entry_index: usize,
    bounce_index: usize,
    nbytes: usize,
}

struct PendingEvictDirect {
    entry_index: usize,
    entry_id: EntryId,
}

struct ActiveExchange<'a> {
    read_leases: Vec<EntryReadLease<'a>>,
    state_map: Option<Arc<HostStateMap>>,
    promoted_entry_ids: Vec<usize>,
    direct_evicts: Vec<PendingEvictDirect>,
    bounce_evicts: Vec<PendingEvictBounce>,
}

impl<'a> ActiveExchange<'a> {
    fn new() -> Self {
        Self {
            read_leases: Vec::new(),
            state_map: None,
            promoted_entry_ids: Vec::new(),
            direct_evicts: Vec::new(),
            bounce_evicts: Vec::new(),
        }
    }

    /// Reserve storage before acquiring `EntryReadLease` so an allocation failure can never
    /// drop a live lease while `guard` is held.
    #[inline]
    fn acquire_entry_lease(
        &mut self,
        store: &'a HostStore,
        guard: &mut RamCache,
        entry_id: EntryId,
    ) {
        self.read_leases.reserve(1);
        self.read_leases
            .push(EntryReadLease::acquire(store.cache(), guard, entry_id));
    }

    fn abort_before_ack(mut self, store: &HostStore) {
        let mut guard = store.cache().lock();
        for lease in self.read_leases.drain(..) {
            lease.release_locked(&mut guard);
        }
        for evict in self.direct_evicts.drain(..) {
            guard.abort_pinned_state_write(evict.entry_id);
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

        // 2. Exclusive deletion: free host copies of promoted entries BEFORE committing
        //    or inserting newly evicted entries so swap host RAM stays strictly ~1x.
        if !self.promoted_entry_ids.is_empty() {
            let mut to_delete: Vec<EntryId> = Vec::with_capacity(self.promoted_entry_ids.len());
            {
                let mut entries = state_map.entries.lock();
                for &entry_index in &self.promoted_entry_ids {
                    if let Some(entry_id) = entries[entry_index].take() {
                        to_delete.push(entry_id);
                    }
                }
            }
            if !to_delete.is_empty() {
                let mut guard = store.cache().lock();
                for entry_id in to_delete {
                    guard.delete_state_no_gpu_api(entry_id);
                }
            }
        }

        // 3. Commit direct zero-copy D2H pinned writes and install into `HostStateMap`.
        if !self.direct_evicts.is_empty() {
            {
                let mut guard = store.cache().lock();
                for evict in &self.direct_evicts {
                    guard.commit_pinned_state_write(evict.entry_id);
                }
            }
            let mut replaced_old: Vec<EntryId> = Vec::new();
            {
                let mut entries = state_map.entries.lock();
                for evict in self.direct_evicts.drain(..) {
                    if let Some(old) = entries[evict.entry_index].replace(evict.entry_id) {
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
            let mut first_error: Option<LoaderError> = None;
            for evict in self.bounce_evicts.drain(..) {
                let (pointer, _, stride) = bounce_evict.get_slot_pointers(0, evict.bounce_index)?;
                debug_assert!(evict.nbytes <= stride);
                // SAFETY: GPU wrote `done_sequence` with Release (observed with Acquire),
                // so `[pointer .. pointer + evict.nbytes)` is fully visible and exclusively owned
                // by CPU until `free_generation` is written.
                let data =
                    unsafe { std::slice::from_raw_parts(pointer as *const u8, evict.nbytes) };
                let existing = state_map.entries.lock()[evict.entry_index];
                let result = if let Some(entry_id) = existing {
                    let mut guard = store.cache().lock();
                    let overwrite_result = guard.overwrite_state(entry_id, data, false, false);
                    let retired = guard.take_retired_pageable();
                    drop(guard);
                    drop(retired);
                    overwrite_result
                } else {
                    let (step, retired) = {
                        let mut guard = store.cache().lock();
                        let insert_step = guard.insert_state(
                            data,
                            false,
                            state_map.reservation_id,
                            false,
                            false,
                            &[],
                        );
                        let retired = guard.take_retired_pageable();
                        (insert_step, retired)
                    };
                    drop(retired);
                    match step {
                        Ok(CacheStep::Done(new_id)) => {
                            let old = state_map.entries.lock()[evict.entry_index].replace(new_id);
                            if let Some(old_id) = old {
                                store.cache().lock().delete_state_no_gpu_api(old_id);
                            }
                            Ok(())
                        }
                        Ok(CacheStep::NeedPinnedChunk(_)) => Err(LoaderError::State(
                            "unexpected NeedPinnedChunk in mailbox worker".into(),
                        )),
                        Err(error) => Err(error),
                    }
                };
                if let Err(error) = result
                    && first_error.is_none()
                {
                    first_error = Some(error);
                }
            }
            if let Some(error) = first_error {
                return Err(error);
            }
        }
        Ok(())
    }
}

struct RequestContext<'a, 'b> {
    shared: &'a SharedState,
    slot: SlotView,
    num_slabs: usize,
    fetch_entries: &'b [i32],
    evict_entries: &'b [i32],
    promoted_mask: [u64; 4],
}

pub(super) fn run_worker_loop(shared: Arc<SharedState>) {
    let mut expected_sequence: i64 = 1;
    let mut fetch_entries: Vec<i32> = Vec::with_capacity(shared.max_entries);
    let mut evict_entries: Vec<i32> = Vec::with_capacity(shared.max_entries);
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
        let slot_index = ((expected_sequence - 1) % (shared.num_slots as i64)) as usize;
        let slot_generation = (expected_sequence - 1) / (shared.num_slots as i64);
        let slot = shared.get_slot_view(slot_index);

        if slot.read_request_sequence() != expected_sequence {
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
        // without waiting for `done_sequence`, then wait quietly until `stop` (GPU latches
        // `mailbox.status` and will not advance `sequence` or ring again).
        if shared.abort.load(Ordering::Acquire) {
            slot.write_ack(expected_sequence, -1);
            wait_until_stop(&shared);
            break;
        }

        let mut active = ActiveExchange::new();
        let prepare_result = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
            let (raw_num_fetch, raw_num_evict, raw_num_slabs, tag, _flags, promoted_mask) =
                slot.read_header();
            if raw_num_fetch < 0
                || raw_num_evict < 0
                || raw_num_slabs <= 0
                || (raw_num_fetch as usize) > shared.max_entries
                || (raw_num_evict as usize) > shared.max_entries
                || (raw_num_slabs as usize) > shared.max_slabs
            {
                return Err(LoaderError::InvalidArgument(format!(
                    "invalid HostMailbox header: num_fetch={raw_num_fetch}, num_evict={raw_num_evict}, num_slabs={raw_num_slabs}"
                )));
            }
            let num_fetch = raw_num_fetch as usize;
            let num_evict = raw_num_evict as usize;
            let num_slabs = raw_num_slabs as usize;
            slot.read_fetch_entries(num_fetch, &mut fetch_entries);
            slot.read_evict_entries(num_evict, &mut evict_entries);

            let target = shared.targets.lock().get(&tag).cloned().ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown HostMailbox tag {tag}"))
            })?;

            let context = RequestContext {
                shared: &shared,
                slot,
                num_slabs,
                fetch_entries: &fetch_entries,
                evict_entries: &evict_entries,
                promoted_mask,
            };

            match target.as_ref() {
                TargetKind::IndexedEntries {
                    slab_entry_ids,
                    slab_slot_bytes,
                } => {
                    prepare_indexed_entries(&context, slab_entry_ids, slab_slot_bytes, &mut active)
                }
                TargetKind::SegmentedBatch {
                    segment_bytes,
                    segments,
                } => prepare_segmented_batch(&context, *segment_bytes, segments, &mut active),
                TargetKind::RowTable {
                    row_store,
                    table_id,
                    field_row_bytes,
                    field_aligned_strides,
                } => prepare_row_table(
                    &context,
                    row_store,
                    *table_id,
                    field_row_bytes,
                    field_aligned_strides,
                    &mut row_scratch,
                ),
                TargetKind::ExclusiveState { state_map } => {
                    prepare_exclusive_state(&context, state_map, &mut active)
                }
            }
        }));

        match prepare_result {
            Ok(Ok(())) => {
                // Publish pointers + status = 0 with Release fence.
                slot.write_ack(expected_sequence, 0);
            }
            Ok(Err(error)) => {
                active.abort_before_ack(&shared.store);
                shared.latch_error(error.to_string());
                slot.write_ack(expected_sequence, -1);
                wait_until_stop(&shared);
                break;
            }
            Err(_) => {
                active.abort_before_ack(&shared.store);
                shared
                    .latch_error("MailboxStager worker panicked during request preparation".into());
                slot.write_ack(expected_sequence, -1);
                wait_until_stop(&shared);
                break;
            }
        }

        // Wait for GPU to finish reading `source_pointers` and writing `destination_pointers`
        // (`done_sequence == sequence`).
        let mut done_spins: u32 = 0;
        let mut saw_done = false;
        loop {
            if slot.read_done_sequence() == expected_sequence {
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
            if shared.synchronize_failed.load(Ordering::Acquire) {
                // Leak-over-UAF: `synchronize_device()` failed in `close()`, so GPU may still
                // hold zero-copy pointers into `HostStore` chunks. Keep read leases & reserved D2H
                // spans alive forever rather than letting them be reused or unmapped.
                std::mem::forget(active);
            } else {
                // `close()` finished `synchronize_device()`, so GPU is idle; release read leases
                // and discard any uncommitted direct D2H writes cleanly before exiting.
                active.abort_before_ack(&shared.store);
            }
            break;
        }

        let finish_result = catch_unwind(AssertUnwindSafe(|| active.finish_after_done(&shared)));
        match finish_result {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                shared.latch_error(error.to_string());
            }
            Err(_) => {
                shared.latch_error("MailboxStager worker panicked during post-done commit".into());
            }
        }

        // Release slot for future reuse only AFTER all leases are released and bounce D2H drained.
        slot.write_free_generation(slot_generation + 1);
        shared
            .completed_sequence
            .store(expected_sequence, Ordering::Release);
        expected_sequence += 1;
    }
}
