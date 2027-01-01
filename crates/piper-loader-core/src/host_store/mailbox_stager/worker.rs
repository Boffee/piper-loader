//! Lock-free-I/O mailbox worker thread, exchange lifecycle state, and dispatch loop
//! (zero GPU API calls).

mod handlers;
mod state_exchange;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use self::handlers::{RowTableScratch, stage_row_table, stage_weight_slabs};
use self::state_exchange::{
    PendingStateExchange, StateExchangeScratch, abort_exclusive_state, finish_exclusive_state,
    stage_exclusive_state,
};
use super::super::ram_cache::{EntryReadLease, RamCache};
use super::super::state_map::HostStateMap;
use super::super::{EntryId, HostStore};
use super::WeightSpan;
use super::wire::{BounceRegion, SlotView, parse_mailbox_fault};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::MappedHostBuffer;
use crate::row_store::RowStore;

/// Active busy-wait window after the last mailbox request before sleeping, avoiding OS sleep
/// wakeups between layers and across decode steps (~4–15 ms) while dropping to ~0% CPU when idle.
#[cfg(not(miri))]
const IDLE_SPIN_LIMIT: Duration = Duration::from_millis(20);
#[cfg(miri)]
const IDLE_SPIN_LIMIT: Duration = Duration::ZERO;
const IDLE_CHECK_INTERVAL: u32 = 1024;
const IDLE_SLEEP: Duration = Duration::from_micros(50);
pub(super) const SPIN_DONE_ITERATIONS: u32 = 65536;
pub(super) const DONE_SLEEP: Duration = Duration::from_micros(10);

/// Compact CSR slab table storing validated [`WeightSpan`] lists for every entry index.
pub(super) struct WeightSlab {
    pub(super) slot_bytes: usize,
    pub(super) spans: Vec<WeightSpan>,
    pub(super) entry_offsets: Vec<usize>,
}

impl WeightSlab {
    #[inline]
    pub(super) fn num_entries(&self) -> usize {
        self.entry_offsets.len().saturating_sub(1)
    }

    #[inline]
    pub(super) fn entry_spans(&self, entry_index: usize) -> Option<&[WeightSpan]> {
        let start = *self.entry_offsets.get(entry_index)?;
        let end = *self.entry_offsets.get(entry_index + 1)?;
        Some(&self.spans[start..end])
    }
}

pub(super) enum TargetKind {
    WeightSlabs {
        slabs: Vec<WeightSlab>,
    },
    RowTable {
        row_store: Arc<RowStore>,
        table_ids: Vec<usize>,
        field_row_bytes: Vec<usize>,
        field_aligned_strides: Vec<usize>,
    },
    ExclusiveState {
        state_map: Arc<HostStateMap>,
    },
}

/// Owns all mapped host buffers allocated for a live [`super::MailboxStager`].
pub(super) struct MappedBuffers {
    _ring: MappedHostBuffer,
    _bounce_fetch: MappedHostBuffer,
    _bounce_evict: Option<MappedHostBuffer>,
}

impl MappedBuffers {
    pub(super) fn new(
        ring: MappedHostBuffer,
        bounce_fetch: MappedHostBuffer,
        bounce_evict: Option<MappedHostBuffer>,
    ) -> Self {
        Self {
            _ring: ring,
            _bounce_fetch: bounce_fetch,
            _bounce_evict: bounce_evict,
        }
    }
}

/// Open-state resources guarded by [`SharedState::active`] (the single leaf mutex).
///
/// The worker thread only reads `targets`; `worker` and `buffers` are managed solely by
/// [`super::MailboxStager`], which joins the worker while still holding `Arc<SharedState>` so
/// [`MappedBuffers`] never drops on the worker thread.
pub(super) struct ActiveResources {
    pub(super) worker: Option<JoinHandle<()>>,
    pub(super) buffers: Arc<MappedBuffers>,
    pub(super) targets: Vec<Arc<TargetKind>>,
}

impl ActiveResources {
    #[inline]
    pub(super) fn get_target(&self, tag: i32) -> Option<Arc<TargetKind>> {
        let index = usize::try_from(tag.checked_sub(1)?).ok()?;
        self.targets.get(index).cloned()
    }
}

pub(super) struct SharedState {
    pub(super) store: Option<Arc<HostStore>>,
    pub(super) ring_host_pointer: usize,
    pub(super) num_slots: usize,
    pub(super) max_entries: usize,
    pub(super) max_slabs: usize,
    pub(super) offset_evict_entries: usize,
    pub(super) offset_promoted_flags: usize,
    pub(super) offset_source_pointers: usize,
    pub(super) offset_destination_pointers: usize,
    pub(super) slot_stride_bytes: usize,
    pub(super) offset_fault: usize,
    pub(super) bounce_fetch: BounceRegion,
    pub(super) bounce_evict: Option<BounceRegion>,
    pub(super) active: Mutex<Option<ActiveResources>>,
    pub(super) abort: AtomicBool,
    pub(super) stop: AtomicBool,
    pub(super) synchronize_failed: AtomicBool,
    pub(super) completed_sequence: AtomicI64,
    pub(super) latched_error: OnceLock<String>,
}

impl SharedState {
    #[inline]
    pub(super) fn get_target(&self, tag: i32) -> Option<Arc<TargetKind>> {
        self.active
            .lock()
            .as_ref()
            .and_then(|active| active.get_target(tag))
    }

    #[inline]
    pub(super) fn get_slot_view(&self, slot_index: usize) -> SlotView {
        SlotView::from_parts(
            self.ring_host_pointer + slot_index * self.slot_stride_bytes,
            self.offset_evict_entries,
            self.offset_promoted_flags,
            self.offset_source_pointers,
            self.offset_destination_pointers,
            self.max_entries,
        )
    }

    /// Return the dedicated 64B-aligned GPU->CPU fault trailer atomic at `ring[offset_fault]`.
    ///
    /// # Safety
    /// Caller must ensure `ring_buffer` (backing `self.ring_host_pointer`) remains live for the
    /// duration of the returned reference.
    #[inline]
    pub(super) unsafe fn get_fault_atomic(&self) -> &AtomicI64 {
        // SAFETY: `ring_host_pointer` is 128B-aligned (`MappedHostBuffer`), `offset_fault` is a
        // 64B-aligned multiple of `MAILBOX_ALIGNMENT`, and `ring_bytes = offset_fault + 64` keeps
        // this cacheline in bounds while `ring_buffer` is alive.
        unsafe { AtomicI64::from_ptr((self.ring_host_pointer + self.offset_fault) as *mut i64) }
    }

    /// Decode and latch a GPU fault word if nonzero, returning `true` when faulted.
    #[inline]
    pub(super) fn record_gpu_fault_word(&self, word: i64) -> bool {
        if let Some(message) = parse_mailbox_fault(word) {
            self.latch_error(message);
            return true;
        }
        false
    }

    /// Poll the GPU fault trailer lock-free; if nonzero, record the decoded fault (preserving any
    /// earlier host root-cause error) and return `true`.
    ///
    /// # Safety
    /// Caller must ensure `ring_buffer` remains live during this call.
    #[inline]
    pub(super) unsafe fn record_gpu_fault_if_set(&self) -> bool {
        // SAFETY: Forwarded from caller's `ring_buffer` liveness guarantee.
        let word = unsafe { self.get_fault_atomic() }.load(Ordering::Acquire);
        self.record_gpu_fault_word(word)
    }

    #[inline]
    fn latch_error(&self, message: String) {
        let _ = self.latched_error.set(message);
        self.abort.store(true, Ordering::Release);
    }
}

struct ActiveExchange<'a> {
    read_leases: Vec<EntryReadLease<'a>>,
    state: PendingStateExchange,
}

impl<'a> ActiveExchange<'a> {
    fn new() -> Self {
        Self {
            read_leases: Vec::new(),
            state: PendingStateExchange::new(),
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

    fn abort_before_ack(&mut self, store: Option<&HostStore>) {
        if self.state.is_active() {
            abort_exclusive_state(self);
            return;
        }
        if !self.read_leases.is_empty()
            && let Some(host_store) = store
        {
            let mut guard = host_store.cache().lock();
            for lease in self.read_leases.drain(..) {
                lease.release_locked(&mut guard);
            }
            let retired = guard.take_retired_pageable();
            drop(guard);
            drop(retired);
        }
    }

    fn finish_after_done(&mut self, shared: &SharedState) -> Result<()> {
        if self.state.is_active() {
            return finish_exclusive_state(shared, self);
        }
        if !self.read_leases.is_empty()
            && let Some(host_store) = shared.store.as_deref()
        {
            let mut guard = host_store.cache().lock();
            for lease in self.read_leases.drain(..) {
                lease.release_locked(&mut guard);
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
}

pub(super) fn run_worker_loop(shared: Arc<SharedState>) {
    let mut expected_sequence: i64 = 1;
    let mut fetch_entries: Vec<i32> = Vec::with_capacity(shared.max_entries);
    let mut evict_entries: Vec<i32> = Vec::with_capacity(shared.max_entries);
    let mut row_scratch = RowTableScratch::default();
    let mut state_scratch = StateExchangeScratch::new();
    let mut active = ActiveExchange::new();
    let mut last_active: Option<Instant> = None;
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
        // SAFETY: `close()` joins this worker thread before dropping `ring_buffer`.
        if unsafe { shared.record_gpu_fault_if_set() } {
            wait_until_stop(&shared);
            break;
        }
        let slot_index = ((expected_sequence - 1) % (shared.num_slots as i64)) as usize;
        let slot_generation = (expected_sequence - 1) / (shared.num_slots as i64);
        let slot = shared.get_slot_view(slot_index);

        if slot.read_request_sequence() != expected_sequence {
            if let Some(since) = last_active {
                idle_spins = idle_spins.wrapping_add(1);
                if idle_spins.is_multiple_of(IDLE_CHECK_INTERVAL)
                    && since.elapsed() >= IDLE_SPIN_LIMIT
                {
                    last_active = None;
                } else {
                    std::hint::spin_loop();
                    continue;
                }
            }
            thread::sleep(IDLE_SLEEP);
            continue;
        }
        idle_spins = 0;

        // Re-check fault trailer before staging so a request whose doorbell already timed out on
        // GPU is never staged or ACKed.
        // SAFETY: `close()` joins this worker thread before dropping `ring_buffer`.
        if unsafe { shared.record_gpu_fault_if_set() } {
            wait_until_stop(&shared);
            break;
        }

        // If aborted (prior fatal error or `close()` in progress), immediately NACK once
        // without waiting for `done_sequence`, then wait quietly until `stop` (GPU poisons
        // `state[2]` and will not advance `sequence` or ring again).
        if shared.abort.load(Ordering::Acquire) {
            slot.write_ack(expected_sequence, -1);
            wait_until_stop(&shared);
            break;
        }

        let prepare_result = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
            let (raw_num_fetch, raw_num_evict, raw_num_slabs, tag, _flags) = slot.read_header();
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

            let target = shared.get_target(tag).ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown HostMailbox tag {tag}"))
            })?;

            let context = RequestContext {
                shared: &shared,
                slot,
                num_slabs,
                fetch_entries: &fetch_entries,
                evict_entries: &evict_entries,
            };

            match target.as_ref() {
                TargetKind::WeightSlabs { slabs } => {
                    stage_weight_slabs(&context, slabs, &mut active)
                }
                TargetKind::RowTable {
                    row_store,
                    table_ids,
                    field_row_bytes,
                    field_aligned_strides,
                } => stage_row_table(
                    &context,
                    row_store,
                    table_ids,
                    field_row_bytes,
                    field_aligned_strides,
                    &mut row_scratch,
                ),
                TargetKind::ExclusiveState { state_map } => {
                    stage_exclusive_state(&context, state_map, &mut active, &mut state_scratch)
                }
            }
        }));

        match prepare_result {
            Ok(Ok(())) => {
                // Publish pointers + status = 0 with Release fence.
                slot.write_ack(expected_sequence, 0);
            }
            Ok(Err(error)) => {
                active.abort_before_ack(shared.store.as_deref());
                shared.latch_error(error.to_string());
                slot.write_ack(expected_sequence, -1);
                wait_until_stop(&shared);
                break;
            }
            Err(_) => {
                active.abort_before_ack(shared.store.as_deref());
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
            // SAFETY: `close()` joins this worker thread before dropping `ring_buffer`.
            if unsafe { shared.record_gpu_fault_if_set() } {
                // Release-acquire transitivity: if request `N` wrote `done_sequence = N` before
                // request `N + 1` faulted on the same stream, one re-check is guaranteed to
                // observe `done_sequence == expected_sequence` so `N` commits cleanly.
                if slot.read_done_sequence() == expected_sequence {
                    saw_done = true;
                }
                break;
            }
            if shared.stop.load(Ordering::Acquire) {
                break;
            }
            if done_spins < SPIN_DONE_ITERATIONS {
                done_spins += 1;
                std::hint::spin_loop();
            } else {
                thread::sleep(DONE_SLEEP);
            }
        }

        if !saw_done {
            // Wait for `close()` to synchronize the GPU before releasing active leases (prevents
            // UAF even under cross-stream misuse; leaks on `synchronize_device()` failure).
            wait_until_stop(&shared);
            if shared.synchronize_failed.load(Ordering::Acquire) {
                // Leak-over-UAF: `synchronize_device()` failed in `close()`, so GPU may still
                // hold zero-copy pointers into `HostStore` chunks or `HostStateMap` slabs. Keep
                // active leases alive forever rather than letting memory be reused or unmapped.
                std::mem::forget(active);
            } else {
                // `close()` finished `synchronize_device()`, so GPU is idle; release read leases
                // and return any uncommitted direct D2H slots cleanly before exiting.
                active.abort_before_ack(shared.store.as_deref());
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
        if !IDLE_SPIN_LIMIT.is_zero() {
            last_active = Some(Instant::now());
        }
    }
}
