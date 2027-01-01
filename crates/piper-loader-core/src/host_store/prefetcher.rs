//! Layer 3: GPU-API-free background disk-to-RAM prefetcher for [`HostStore`].
//!
//! Reads upcoming missing [`EntryId`]s in bounded `<= 16 MiB` chunks directly into
//! 4 KiB-aligned [`RamCache`] chunk spans (`Pinned` pre-reserved chunks when available,
//! otherwise `Pageable` chunks), using only `(&Mutex<RamCache>, &DirectFileReader)` so
//! zero CUDA/HIP APIs can ever run on the worker thread (structurally safe alongside
//! concurrent CUDA/HIP Graph capture).
//!
//! - **Per-owner isolation:** each `owner_id` (e.g., `ModelLoader` / GPU) maintains its own
//!   pending list in a round-robin `VecDeque<OwnerSlot>`; new hints for owner A supersede only
//!   stale work for owner A (preserving any in-progress entry still in the new window) and never
//!   cancel owner B.
//! - **Single cancellation token:** every cancellation path (per-owner update/clear, per-entry
//!   `unregister_entry`, step-boundary drain, and `Drop`) flips the active `InFlightEntry`'s
//!   `AtomicBool`, checked between `<= 16 MiB` chunks.
//! - **In-flight join:** foreground `transfer_batch_to_gpu` waits on an entry's `Condvar` if it
//!   is currently mid-read instead of issuing a duplicate disk read.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex};

use super::cpu_read::read_backing_range_with;
use super::entry::EntryId;
use super::ram_cache::{PrefetchSpan, RamCache};
use crate::direct_io::DirectFileReader;

/// Per-chunk read size so cancellation responds within one chunk (~120 ms on NFS, ~2 ms on NVMe).
const PREFETCH_CHUNK_BYTES: usize = 16 * 1024 * 1024;

struct InFlightEntry {
    done: Mutex<bool>,
    ready: Condvar,
    cancelled: AtomicBool,
}

impl InFlightEntry {
    fn new() -> Self {
        Self {
            done: Mutex::new(false),
            ready: Condvar::new(),
            cancelled: AtomicBool::new(false),
        }
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn wait(&self) {
        let mut done = self.done.lock();
        while !*done {
            self.ready.wait(&mut done);
        }
    }

    fn notify_done(&self) {
        *self.done.lock() = true;
        self.ready.notify_all();
    }
}

struct OwnerSlot {
    owner_id: u64,
    pending: VecDeque<EntryId>,
    window_ids: Arc<[EntryId]>,
    active: Option<(EntryId, Arc<InFlightEntry>)>,
}

struct PrefetchState {
    owners: VecDeque<OwnerSlot>,
    in_flight: HashMap<EntryId, Arc<InFlightEntry>>,
    active_tasks: usize,
    draining: usize,
    shutdown: bool,
}

struct PrefetchShared {
    cache: Arc<Mutex<RamCache>>,
    reader: Arc<DirectFileReader>,
    state: Mutex<PrefetchState>,
    task_ready: Condvar,
    idle: Condvar,
    /// Fast-path count of entries currently queued in `owners[*].pending` or active in `in_flight`.
    pending_or_active: AtomicUsize,
}

impl PrefetchShared {
    fn sync_pending_or_active(&self, state: &PrefetchState) {
        let count = state.in_flight.len()
            + state
                .owners
                .iter()
                .map(|owner| owner.pending.len())
                .sum::<usize>();
        self.pending_or_active.store(count, Ordering::Release);
    }
}

struct PrefetchTask {
    owner_id: u64,
    entry_id: EntryId,
    window_ids: Arc<[EntryId]>,
    signal: Arc<InFlightEntry>,
}

/// RAII guard returning an uncommitted [`PrefetchSpan`] to [`RamCache`] on cancel, error, or unwind.
struct PrefetchWriteGuard<'a> {
    cache: &'a Mutex<RamCache>,
    reservation: Option<PrefetchSpan>,
}

impl<'a> PrefetchWriteGuard<'a> {
    fn new(cache: &'a Mutex<RamCache>, reservation: PrefetchSpan) -> Self {
        Self {
            cache,
            reservation: Some(reservation),
        }
    }

    fn reservation(&self) -> &PrefetchSpan {
        self.reservation
            .as_ref()
            .expect("PrefetchWriteGuard reservation still active")
    }

    fn commit(mut self, count_disk_read: bool) {
        let Some(reservation) = self.reservation.take() else {
            return;
        };
        let retired = {
            let mut guard = self.cache.lock();
            guard.commit_prefetch_span(reservation, count_disk_read);
            guard.take_retired_pageable()
        };
        drop(retired);
    }
}

impl Drop for PrefetchWriteGuard<'_> {
    fn drop(&mut self) {
        if let Some(reservation) = self.reservation.take() {
            let retired = {
                let mut guard = self.cache.lock();
                guard.abort_prefetch_span(reservation);
                guard.take_retired_pageable()
            };
            drop(retired);
        }
    }
}

/// RAII guard releasing the in-flight slot and waking foreground waiters even on panic unwind.
struct InFlightGuard<'a> {
    shared: &'a PrefetchShared,
    owner_id: u64,
    entry_id: EntryId,
    signal: Arc<InFlightEntry>,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock();
            state.in_flight.remove(&self.entry_id);
            if let Some(pos) = state
                .owners
                .iter()
                .position(|owner| owner.owner_id == self.owner_id)
            {
                let owner = &mut state.owners[pos];
                if owner
                    .active
                    .as_ref()
                    .is_some_and(|(_, sig)| Arc::ptr_eq(sig, &self.signal))
                {
                    owner.active = None;
                }
                if owner.active.is_none() && owner.pending.is_empty() {
                    state.owners.remove(pos);
                }
            }
            state.active_tasks = state.active_tasks.saturating_sub(1);
            self.shared.sync_pending_or_active(&state);
            if state.active_tasks == 0 {
                self.shared.idle.notify_all();
            }
        }
        self.signal.notify_done();
    }
}

/// RAII barrier suppressing new prefetch launches across `set_budgets` / `clear_idle`.
pub(super) struct PrefetchDrainGuard<'a> {
    shared: &'a PrefetchShared,
}

impl Drop for PrefetchDrainGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock();
        state.draining = state.draining.saturating_sub(1);
        if state.draining == 0 && !state.owners.is_empty() {
            self.shared.task_ready.notify_one();
        }
    }
}

pub(super) struct Prefetcher {
    shared: Arc<PrefetchShared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Prefetcher {
    pub(super) fn new(cache: Arc<Mutex<RamCache>>, reader: Arc<DirectFileReader>) -> Self {
        Self {
            shared: Arc::new(PrefetchShared {
                cache,
                reader,
                state: Mutex::new(PrefetchState {
                    owners: VecDeque::new(),
                    in_flight: HashMap::new(),
                    active_tasks: 0,
                    draining: 0,
                    shutdown: false,
                }),
                task_ready: Condvar::new(),
                idle: Condvar::new(),
                pending_or_active: AtomicUsize::new(0),
            }),
            worker: Mutex::new(None),
        }
    }

    fn ensure_worker_started(&self) {
        let mut handle = self.worker.lock();
        if handle.is_some() || self.shared.state.lock().shutdown {
            return;
        }
        let shared = Arc::clone(&self.shared);
        if let Ok(joined) = thread::Builder::new()
            .name("piper-prefetch".into())
            .spawn(move || run_worker_loop(shared))
        {
            *handle = Some(joined);
        }
    }

    /// Submit a non-blocking lookahead entry list for `owner_id`.
    ///
    /// Preserves an already-running read for `owner_id` if its entry remains in the new window;
    /// otherwise cancels `owner_id`'s stale read between chunks without affecting other owners.
    pub(super) fn prefetch_entries(&self, owner_id: u64, entry_ids: Vec<EntryId>) {
        if entry_ids.is_empty() {
            self.clear_owner(owner_id);
            return;
        }
        let mut sorted = entry_ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        let window_ids: Arc<[EntryId]> = Arc::from(sorted);

        {
            let mut state = self.shared.state.lock();
            if state.shutdown || state.draining > 0 {
                return;
            }
            let pos = match state.owners.iter().position(|o| o.owner_id == owner_id) {
                Some(index) => index,
                None => {
                    state.owners.push_back(OwnerSlot {
                        owner_id,
                        pending: VecDeque::new(),
                        window_ids: Arc::from([]),
                        active: None,
                    });
                    state.owners.len() - 1
                }
            };
            let owner = &mut state.owners[pos];
            let keep_active = owner.active.as_ref().is_some_and(|(id, sig)| {
                !sig.is_cancelled() && window_ids.binary_search(id).is_ok()
            });
            if !keep_active && let Some((_, sig)) = owner.active.take() {
                sig.cancel();
            }
            let active_id = owner.active.as_ref().map(|(id, _)| *id);
            owner.window_ids = window_ids;
            owner.pending.clear();
            let mut seen = HashSet::with_capacity(entry_ids.len());
            for id in entry_ids {
                if Some(id) != active_id && seen.insert(id) {
                    owner.pending.push_back(id);
                }
            }
            self.shared.sync_pending_or_active(&state);
            self.shared.task_ready.notify_one();
        }
        self.ensure_worker_started();
    }

    /// Cancel pending and in-progress prefetch work belonging strictly to `owner_id`.
    pub(super) fn clear_owner(&self, owner_id: u64) {
        let mut state = self.shared.state.lock();
        if let Some(pos) = state.owners.iter().position(|o| o.owner_id == owner_id) {
            if let Some((_, sig)) = state.owners[pos].active.take() {
                sig.cancel();
            }
            state.owners.remove(pos);
            self.shared.sync_pending_or_active(&state);
            if state.active_tasks == 0 {
                self.shared.idle.notify_all();
            }
        }
    }

    /// Remove `id` from all pending prefetch queues, cancel any in-flight prefetch of `id`,
    /// and wait for it to finish aborting before unregistering `id`.
    pub(super) fn clear_and_wait_entry(&self, id: EntryId) {
        if self.shared.pending_or_active.load(Ordering::Acquire) == 0 {
            return;
        }
        let signal = {
            let mut state = self.shared.state.lock();
            for owner in &mut state.owners {
                owner.pending.retain(|&queued| queued != id);
            }
            state
                .owners
                .retain(|owner| owner.active.is_some() || !owner.pending.is_empty());
            self.shared.sync_pending_or_active(&state);
            if state.active_tasks == 0 {
                self.shared.idle.notify_all();
            }
            state.in_flight.get(&id).map(Arc::clone)
        };
        if let Some(signal) = signal {
            signal.cancel();
            signal.wait();
        }
    }

    /// Strip `ids` from pending prefetch queues (preventing a background worker from starting
    /// a duplicate read or stealing a chunk while foreground stages `ids`) and wait for any
    /// entry in `ids` already mid-read on the prefetch worker so foreground GPU transfers hit
    /// `RamCache` directly without issuing duplicate disk reads.
    pub(super) fn wait_for_in_flight(&self, ids: &[EntryId]) {
        if ids.is_empty() || self.shared.pending_or_active.load(Ordering::Acquire) == 0 {
            return;
        }
        let signals: Vec<Arc<InFlightEntry>> = {
            let mut state = self.shared.state.lock();
            for owner in &mut state.owners {
                owner.pending.retain(|queued| !ids.contains(queued));
            }
            state
                .owners
                .retain(|owner| owner.active.is_some() || !owner.pending.is_empty());
            self.shared.sync_pending_or_active(&state);
            if state.active_tasks == 0 {
                self.shared.idle.notify_all();
            }
            ids.iter()
                .filter_map(|id| state.in_flight.get(id).map(Arc::clone))
                .collect()
        };
        for signal in signals {
            signal.wait();
        }
    }

    /// Cancel all queued and in-progress prefetch reads across all owners, wait until zero
    /// unpublished spans remain checked out, and suppress new launches until dropped.
    pub(super) fn start_drain(&self) -> PrefetchDrainGuard<'_> {
        let mut state = self.shared.state.lock();
        state.draining += 1;
        for sig in state.in_flight.values() {
            sig.cancel();
        }
        state.owners.clear();
        self.shared.sync_pending_or_active(&state);
        while state.active_tasks > 0 {
            self.shared.idle.wait(&mut state);
        }
        PrefetchDrainGuard {
            shared: &self.shared,
        }
    }

    /// Permanently stop the background worker thread and join it before `RamCache::drop`.
    pub(super) fn shutdown(&self) {
        {
            let mut state = self.shared.state.lock();
            state.shutdown = true;
            for sig in state.in_flight.values() {
                sig.cancel();
            }
            state.owners.clear();
            self.shared.sync_pending_or_active(&state);
            self.shared.task_ready.notify_all();
        }
        if let Some(handle) = self.worker.lock().take() {
            let _ = handle.join();
        }
    }

    /// Deterministic test helper: wait until all queued and active prefetch work completes.
    #[cfg(test)]
    pub(super) fn wait_idle(&self) {
        let mut state = self.shared.state.lock();
        while state.active_tasks > 0 || state.owners.iter().any(|o| !o.pending.is_empty()) {
            self.shared.idle.wait(&mut state);
        }
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn pop_next_task(shared: &PrefetchShared) -> Option<PrefetchTask> {
    let mut state = shared.state.lock();
    loop {
        if state.shutdown {
            return None;
        }
        if state.draining == 0 {
            let remaining = state.owners.len();
            for _ in 0..remaining {
                let Some(mut owner) = state.owners.pop_front() else {
                    break;
                };
                while let Some(entry_id) = owner.pending.pop_front() {
                    if state.in_flight.contains_key(&entry_id) {
                        continue;
                    }
                    let signal = Arc::new(InFlightEntry::new());
                    owner.active = Some((entry_id, Arc::clone(&signal)));
                    let owner_id = owner.owner_id;
                    let window_ids = Arc::clone(&owner.window_ids);
                    state.owners.push_back(owner);
                    state.in_flight.insert(entry_id, Arc::clone(&signal));
                    state.active_tasks += 1;
                    shared.sync_pending_or_active(&state);
                    return Some(PrefetchTask {
                        owner_id,
                        entry_id,
                        window_ids,
                        signal,
                    });
                }
                if owner.active.is_some() {
                    state.owners.push_back(owner);
                }
            }
            shared.sync_pending_or_active(&state);
        }
        if state.active_tasks == 0 {
            shared.idle.notify_all();
        }
        shared.task_ready.wait(&mut state);
    }
}

fn run_worker_loop(shared: Arc<PrefetchShared>) {
    while let Some(task) = pop_next_task(&shared) {
        let _in_flight_guard = InFlightGuard {
            shared: &shared,
            owner_id: task.owner_id,
            entry_id: task.entry_id,
            signal: Arc::clone(&task.signal),
        };
        if !task.signal.is_cancelled() {
            execute_prefetch_task(&shared, &task);
        }
    }
}

fn execute_prefetch_task(shared: &PrefetchShared, task: &PrefetchTask) {
    let (reservation, retired) = {
        let mut guard = shared.cache.lock();
        let reserved = guard
            .reserve_prefetch_span(task.entry_id, &task.window_ids)
            .ok()
            .flatten();
        let retired = guard.take_retired_pageable();
        (reserved, retired)
    };
    drop(retired);
    let Some(reservation) = reservation else {
        return;
    };

    let write_guard = PrefetchWriteGuard::new(&shared.cache, reservation);
    let info = write_guard.reservation();
    let (nbytes, allocated_bytes, destination) =
        (info.nbytes, info.allocated_bytes(), info.destination);
    let registered = info.registered.clone();

    let mut offset = 0usize;
    while offset < nbytes {
        if task.signal.is_cancelled() {
            return;
        }
        let take = (nbytes - offset).min(PREFETCH_CHUNK_BYTES);
        // SAFETY: `write_guard` exclusively owns `[0..allocated_bytes)` inside an allocated
        // `ChunkArena` span (`chunk.used_bytes > 0` and `active_prefetch_writes > 0`), disjoint
        // from all other spans and guaranteed live until `write_guard` commits or aborts.
        let destination_slice =
            unsafe { std::slice::from_raw_parts_mut(destination.add(offset), take) };
        if read_backing_range_with(&shared.reader, &registered, offset, destination_slice).is_err()
        {
            return;
        }
        offset += take;
    }
    if task.signal.is_cancelled() {
        return;
    }
    let tail = allocated_bytes.saturating_sub(nbytes);
    if tail > 0 {
        // SAFETY: `[nbytes..allocated_bytes)` lies strictly within our exclusively owned span.
        unsafe { std::ptr::write_bytes(destination.add(nbytes), 0, tail) };
    }
    write_guard.commit(registered.has_file_backing());
}
