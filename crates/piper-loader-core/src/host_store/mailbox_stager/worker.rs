//! Lock-free-I/O mailbox worker thread, `WorkerPhase` lifecycle state machine, and
//! lock-free target-snapshot dispatch loop (zero GPU API calls).

mod handlers;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicI64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use self::handlers::{RowTableScratch, stage_row_table, stage_weight_slabs};
use super::super::ram_cache::{EntryReadLease, RamCache};
use super::super::state_map::{
    HostStateMap, PendingStateExchange, StateBounceBuffer, StateExchangeScratch,
};
use super::super::{EntryId, EntrySpan, HostStore};
use super::wire::{BounceLayout, SlotView, parse_mailbox_fault};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::MappedHostBuffer;
use crate::row_store::RowStore;

#[cfg(not(miri))]
const IDLE_SPIN_LIMIT: Duration = Duration::from_millis(20);
#[cfg(miri)]
const IDLE_SPIN_LIMIT: Duration = Duration::ZERO;
const IDLE_CHECK_INTERVAL: u32 = 1024;
const IDLE_SLEEP: Duration = Duration::from_micros(50);
const SPIN_DONE_ITERATIONS: u32 = 65536;
const DONE_SLEEP: Duration = Duration::from_micros(10);

/// Monotonic worker lifecycle state (`Running -> Aborting -> StoppedClean | StoppedLeaked`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WorkerPhase {
    Running = 0,
    Aborting = 1,
    StoppedClean = 2,
    StoppedLeaked = 3,
}

#[derive(PartialEq, Eq)]
pub(super) struct WeightSlab {
    pub(super) entry_bytes: usize,
    pub(super) spans: Vec<EntrySpan>,
    pub(super) entry_offsets: Vec<usize>,
}

impl WeightSlab {
    #[inline]
    pub(super) fn num_entries(&self) -> usize {
        self.entry_offsets.len().saturating_sub(1)
    }

    #[inline]
    pub(super) fn entry_spans(&self, entry_index: usize) -> Option<&[EntrySpan]> {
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

impl TargetKind {
    pub(super) fn is_same_target(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::WeightSlabs { slabs: a }, Self::WeightSlabs { slabs: b }) => a == b,
            (
                Self::RowTable {
                    row_store: ra,
                    table_ids: ia,
                    field_row_bytes: ba,
                    ..
                },
                Self::RowTable {
                    row_store: rb,
                    table_ids: ib,
                    field_row_bytes: bb,
                    ..
                },
            ) => Arc::ptr_eq(ra, rb) && ia == ib && ba == bb,
            (Self::ExclusiveState { state_map: a }, Self::ExclusiveState { state_map: b }) => {
                Arc::ptr_eq(a, b)
            }
            _ => false,
        }
    }
}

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

/// Open-state resources guarded by [`SharedState::active`]; worker caches `targets` lock-free.
pub(super) struct ActiveResources {
    pub(super) worker: Option<JoinHandle<()>>,
    pub(super) buffers: Arc<MappedBuffers>,
    pub(super) targets: Arc<[Arc<TargetKind>]>,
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
    pub(super) bounce_fetch: BounceLayout,
    pub(super) bounce_evict: Option<BounceLayout>,
    pub(super) active: Mutex<Option<ActiveResources>>,
    pub(super) phase: AtomicU8,
    pub(super) lifecycle_lock: Mutex<()>,
    pub(super) lifecycle_cv: Condvar,
    pub(super) drain_waiters: AtomicUsize,
    pub(super) completed_sequence: AtomicI64,
    pub(super) latched_error: OnceLock<String>,
}

impl SharedState {
    #[inline]
    pub(super) fn is_aborting(&self) -> bool {
        self.phase.load(Ordering::Acquire) >= WorkerPhase::Aborting as u8
    }

    #[inline]
    pub(super) fn is_stopped(&self) -> bool {
        self.phase.load(Ordering::Acquire) >= WorkerPhase::StoppedClean as u8
    }

    #[inline]
    pub(super) fn is_leaked(&self) -> bool {
        self.phase.load(Ordering::Acquire) == WorkerPhase::StoppedLeaked as u8
    }

    pub(super) fn set_phase(&self, target: WorkerPhase) {
        self.phase.fetch_max(target as u8, Ordering::AcqRel);
        let _guard = self.lifecycle_lock.lock();
        self.lifecycle_cv.notify_all();
    }

    fn wait_until_stopped(&self) {
        if self.is_stopped() {
            return;
        }
        let mut guard = self.lifecycle_lock.lock();
        while !self.is_stopped() {
            self.lifecycle_cv.wait(&mut guard);
        }
    }

    #[inline]
    pub(super) fn get_target(&self, tag: i32) -> Option<Arc<TargetKind>> {
        let index = usize::try_from(tag.checked_sub(1)?).ok()?;
        self.active
            .lock()
            .as_ref()
            .and_then(|active| active.targets.get(index).cloned())
    }

    pub(super) fn get_targets_snapshot(&self) -> Arc<[Arc<TargetKind>]> {
        self.active
            .lock()
            .as_ref()
            .map_or_else(|| Arc::from([]), |active| Arc::clone(&active.targets))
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

    /// Return the 64B-aligned GPU->CPU fault trailer atomic at `ring[offset_fault]`.
    ///
    /// # Safety
    /// Caller must ensure `ring_buffer` remains live for the duration of the returned reference.
    #[inline]
    pub(super) unsafe fn get_fault_atomic(&self) -> &AtomicI64 {
        // SAFETY: `ring_host_pointer` is 128B-aligned and `offset_fault + 64 == ring_bytes`.
        unsafe { AtomicI64::from_ptr((self.ring_host_pointer + self.offset_fault) as *mut i64) }
    }

    #[inline]
    pub(super) fn record_gpu_fault_word(&self, word: i64) -> bool {
        if let Some(message) = parse_mailbox_fault(word) {
            self.record_error(message);
            return true;
        }
        false
    }

    /// # Safety
    /// Caller must ensure `ring_buffer` remains live during this call.
    #[inline]
    pub(super) unsafe fn record_gpu_fault_if_set(&self) -> bool {
        // SAFETY: Forwarded from caller's `ring_buffer` liveness guarantee.
        self.record_gpu_fault_word(unsafe { self.get_fault_atomic() }.load(Ordering::Acquire))
    }

    #[inline]
    fn record_error(&self, message: String) {
        let _ = self.latched_error.set(message);
        self.set_phase(WorkerPhase::Aborting);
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

    #[inline]
    fn get_state_bounce(layout: &BounceLayout) -> StateBounceBuffer {
        StateBounceBuffer {
            host_pointer: layout.host_pointer,
            device_pointer: layout.device_pointer,
            stride_bytes: layout.slab_strides[0],
            max_entries: layout.max_entries,
        }
    }

    fn release_read_leases(&mut self, store: Option<&HostStore>) {
        if !self.read_leases.is_empty()
            && let Some(host_store) = store
        {
            let mut guard = host_store.cache().lock();
            for lease in self.read_leases.drain(..) {
                lease.release_locked(&mut guard);
            }
        }
    }

    fn abort_before_ack(&mut self, store: Option<&HostStore>) {
        if self.state.is_active() {
            HostStateMap::abort_exchange(&mut self.state);
        } else {
            self.release_read_leases(store);
        }
    }

    fn leak_permanently(&mut self, store: Option<&HostStore>) {
        if let Some(host_store) = store {
            EntryReadLease::leak_all(host_store.cache(), &mut self.read_leases);
        }
        if self.state.is_active() {
            std::mem::forget(std::mem::take(&mut self.state));
        }
    }

    fn finish_after_done(&mut self, shared: &SharedState) -> Result<()> {
        if self.state.is_active() {
            return HostStateMap::commit_exchange(
                &mut self.state,
                shared.bounce_evict.as_ref().map(Self::get_state_bounce),
            );
        }
        self.release_read_leases(shared.store.as_deref());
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

/// # Safety
/// Caller must ensure `ring_buffer` stays live for the duration of this call.
unsafe fn wait_for_done_sequence(
    shared: &SharedState,
    slot: SlotView,
    expected_sequence: i64,
) -> bool {
    let mut done_spins: u32 = 0;
    loop {
        if slot.read_done_sequence() == expected_sequence {
            return true;
        }
        // SAFETY: Forwarded from caller's `ring_buffer` liveness guarantee.
        if unsafe { shared.record_gpu_fault_if_set() } {
            return slot.read_done_sequence() == expected_sequence;
        }
        if shared.is_stopped() {
            return false;
        }
        if done_spins < SPIN_DONE_ITERATIONS {
            done_spins += 1;
            std::hint::spin_loop();
        } else {
            thread::sleep(DONE_SLEEP);
        }
    }
}

pub(super) fn run_worker_loop(shared: Arc<SharedState>) {
    let mut expected_sequence: i64 = 1;
    let mut fetch_entries = Vec::with_capacity(shared.max_entries);
    let mut evict_entries = Vec::with_capacity(shared.max_entries);
    let mut weight_batch_ids: Vec<EntryId> = Vec::new();
    let mut row_scratch = RowTableScratch::default();
    let mut state_scratch = StateExchangeScratch::new();
    let mut cached_targets: Arc<[Arc<TargetKind>]> = Arc::from([]);
    let mut active = ActiveExchange::new();
    let (mut last_active, mut idle_spins): (Option<Instant>, u32) = (None, 0);

    loop {
        if shared.is_stopped() {
            break;
        }
        // SAFETY: `close()` joins this worker before dropping `ring_buffer`.
        if unsafe { shared.record_gpu_fault_if_set() } {
            shared.wait_until_stopped();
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

        // SAFETY: `close()` joins this worker before dropping `ring_buffer`.
        if unsafe { shared.record_gpu_fault_if_set() } {
            shared.wait_until_stopped();
            break;
        }
        if shared.is_aborting() {
            slot.write_ack(expected_sequence, -1);
            shared.wait_until_stopped();
            break;
        }

        let prepare_result = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
            let (raw_fetch, raw_evict, raw_slabs, tag, _flags) = slot.read_header();
            if raw_fetch < 0
                || raw_evict < 0
                || raw_slabs <= 0
                || (raw_fetch as usize) > shared.max_entries
                || (raw_evict as usize) > shared.max_entries
                || (raw_slabs as usize) > shared.max_slabs
            {
                return Err(LoaderError::InvalidArgument(format!(
                    "invalid HostMailbox header: num_fetch={raw_fetch}, num_evict={raw_evict}, num_slabs={raw_slabs}"
                )));
            }
            slot.read_fetch_entries(raw_fetch as usize, &mut fetch_entries);
            slot.read_evict_entries(raw_evict as usize, &mut evict_entries);

            let target = tag
                .checked_sub(1)
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|index| {
                    if index >= cached_targets.len() {
                        cached_targets = shared.get_targets_snapshot();
                    }
                    cached_targets.get(index).cloned()
                })
                .ok_or_else(|| {
                    LoaderError::InvalidArgument(format!("unknown HostMailbox tag {tag}"))
                })?;

            let context = RequestContext {
                shared: &shared,
                slot,
                num_slabs: raw_slabs as usize,
                fetch_entries: &fetch_entries,
                evict_entries: &evict_entries,
            };
            match target.as_ref() {
                TargetKind::WeightSlabs { slabs } => {
                    stage_weight_slabs(&context, slabs, &mut active, &mut weight_batch_ids)
                }
                TargetKind::RowTable {
                    row_store,
                    table_ids,
                    field_row_bytes,
                    ..
                } => stage_row_table(
                    &context,
                    row_store,
                    table_ids,
                    field_row_bytes,
                    &mut row_scratch,
                ),
                TargetKind::ExclusiveState { state_map } => {
                    slot.read_promoted_flags(
                        fetch_entries.len(),
                        &mut state_scratch.promoted_flags,
                    );
                    state_map.stage_exchange(
                        raw_slabs as usize,
                        &fetch_entries,
                        &evict_entries,
                        ActiveExchange::get_state_bounce(&shared.bounce_fetch),
                        shared
                            .bounce_evict
                            .as_ref()
                            .map(ActiveExchange::get_state_bounce),
                        &mut active.state,
                        &mut state_scratch,
                        |pos, ptr| slot.write_source_pointer(0, pos, ptr),
                        |pos, ptr| slot.write_destination_pointer(0, pos, ptr),
                    )
                }
            }
        }));

        match prepare_result {
            Ok(Ok(())) => slot.write_ack(expected_sequence, 0),
            Ok(Err(error)) => {
                active.abort_before_ack(shared.store.as_deref());
                shared.record_error(error.to_string());
                slot.write_ack(expected_sequence, -1);
                shared.wait_until_stopped();
                break;
            }
            Err(_) => {
                active.abort_before_ack(shared.store.as_deref());
                shared.record_error(
                    "MailboxStager worker panicked during request preparation".into(),
                );
                slot.write_ack(expected_sequence, -1);
                shared.wait_until_stopped();
                break;
            }
        }

        // SAFETY: `close()` joins this worker before dropping `ring_buffer`.
        if !unsafe { wait_for_done_sequence(&shared, slot, expected_sequence) } {
            shared.wait_until_stopped();
            if shared.is_leaked() {
                active.leak_permanently(shared.store.as_deref());
            } else {
                active.abort_before_ack(shared.store.as_deref());
            }
            break;
        }

        match catch_unwind(AssertUnwindSafe(|| active.finish_after_done(&shared))) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => shared.record_error(error.to_string()),
            Err(_) => {
                shared.record_error("MailboxStager worker panicked during post-done commit".into())
            }
        }

        slot.write_free_generation(slot_generation + 1);
        shared
            .completed_sequence
            .store(expected_sequence, Ordering::SeqCst);
        if shared.drain_waiters.load(Ordering::SeqCst) > 0 {
            let _guard = shared.lifecycle_lock.lock();
            shared.lifecycle_cv.notify_all();
        }
        expected_sequence += 1;
        if !IDLE_SPIN_LIMIT.is_zero() {
            last_active = Some(Instant::now());
        }
    }
}
