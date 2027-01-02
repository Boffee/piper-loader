//! Layer 3: GPU-API-free single-worker background disk-to-RAM prefetcher for [`super::HostStore`].
//!
//! Reads upcoming missing [`EntryId`]s in `<= 16 MiB` chunks directly into 4 KiB-aligned
//! [`RamCache`] spans using only `(&Mutex<RamCache>, &DirectFileReader)` (zero GPU APIs).

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex};

use super::cpu_read::read_backing_range_with;
use super::entry::EntryId;
use super::ram_cache::{CacheStep, RamCache, UnpublishedSpanGuard};
use crate::direct_io::DirectFileReader;

const PREFETCH_CHUNK_BYTES: usize = 16 * 1024 * 1024;

struct OwnerPending {
    owner_id: u64,
    pending: VecDeque<EntryId>,
    window_ids: Arc<[EntryId]>,
}

struct ActivePrefetch {
    owner_id: u64,
    entry_id: EntryId,
    cancelled: Arc<AtomicBool>,
}

struct PrefetchState {
    worker: Option<JoinHandle<()>>,
    owners: VecDeque<OwnerPending>,
    active: Option<ActivePrefetch>,
    suspended: usize,
    shutdown: bool,
}

impl PrefetchState {
    fn cancel_active(&self) {
        if let Some(active) = &self.active {
            active.cancelled.store(true, Ordering::Release);
        }
    }
}

struct PrefetchShared {
    cache: Arc<Mutex<RamCache>>,
    reader: Arc<DirectFileReader>,
    state: Mutex<PrefetchState>,
    task_ready: Condvar,
    idle: Condvar,
    pending_or_active: AtomicUsize,
}

impl PrefetchShared {
    fn sync_pending(&self, state: &PrefetchState) {
        let pending: usize = state.owners.iter().map(|owner| owner.pending.len()).sum();
        self.pending_or_active.store(
            usize::from(state.active.is_some()) + pending,
            Ordering::Release,
        );
    }
}

/// RAII barrier suppressing new prefetch launches across `set_budgets` / `clear_idle`.
pub(super) struct PrefetchSuspendGuard<'a>(&'a PrefetchShared);

impl Drop for PrefetchSuspendGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock();
        state.suspended = state.suspended.saturating_sub(1);
        if state.suspended == 0 && !state.owners.is_empty() {
            self.0.task_ready.notify_one();
        }
    }
}

pub(super) struct Prefetcher {
    shared: Arc<PrefetchShared>,
}

impl Prefetcher {
    pub(super) fn new(cache: Arc<Mutex<RamCache>>, reader: Arc<DirectFileReader>) -> Self {
        Self {
            shared: Arc::new(PrefetchShared {
                cache,
                reader,
                state: Mutex::new(PrefetchState {
                    worker: None,
                    owners: VecDeque::new(),
                    active: None,
                    suspended: 0,
                    shutdown: false,
                }),
                task_ready: Condvar::new(),
                idle: Condvar::new(),
                pending_or_active: AtomicUsize::new(0),
            }),
        }
    }

    /// Submit a non-blocking lookahead entry list for `owner_id`, preserving an in-flight read
    /// if its entry remains in the new window and cancelling stale reads otherwise.
    pub(super) fn prefetch_entries(&self, owner_id: u64, entry_ids: Vec<EntryId>) {
        if entry_ids.is_empty() {
            self.clear_owner(owner_id);
            return;
        }
        let mut sorted = entry_ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        let window_ids: Arc<[EntryId]> = Arc::from(sorted);

        let mut state = self.shared.state.lock();
        if state.shutdown || state.suspended > 0 {
            return;
        }
        let mut kept_active_id = None;
        if let Some(active) = &state.active
            && active.owner_id == owner_id
        {
            if !active.cancelled.load(Ordering::Acquire)
                && window_ids.binary_search(&active.entry_id).is_ok()
            {
                kept_active_id = Some(active.entry_id);
            } else {
                active.cancelled.store(true, Ordering::Release);
            }
        }
        let mut seen = HashSet::with_capacity(entry_ids.len());
        let pending: VecDeque<EntryId> = entry_ids
            .into_iter()
            .filter(|&id| Some(id) != kept_active_id && seen.insert(id))
            .collect();

        if let Some(pos) = state.owners.iter().position(|o| o.owner_id == owner_id) {
            if pending.is_empty() {
                state.owners.remove(pos);
            } else {
                state.owners[pos].pending = pending;
                state.owners[pos].window_ids = window_ids;
            }
        } else if !pending.is_empty() {
            state.owners.push_back(OwnerPending {
                owner_id,
                pending,
                window_ids,
            });
        }

        if state.worker.is_none() && !state.owners.is_empty() {
            let shared = Arc::clone(&self.shared);
            match thread::Builder::new()
                .name("piper-prefetch".into())
                .spawn(move || run_worker_loop(shared))
            {
                Ok(joined) => state.worker = Some(joined),
                Err(_) => state.owners.clear(),
            }
        }
        self.shared.sync_pending(&state);
        if !state.owners.is_empty() {
            self.shared.task_ready.notify_one();
        }
    }

    /// Cancel pending and in-progress prefetch work belonging strictly to `owner_id`.
    pub(super) fn clear_owner(&self, owner_id: u64) {
        let mut state = self.shared.state.lock();
        if state
            .active
            .as_ref()
            .is_some_and(|a| a.owner_id == owner_id)
        {
            state.cancel_active();
        }
        state.owners.retain(|o| o.owner_id != owner_id);
        self.shared.sync_pending(&state);
        if state.active.is_none() && state.owners.is_empty() {
            self.shared.idle.notify_all();
        }
    }

    fn wait_entries(&self, ids: &[EntryId], cancel: bool) {
        if ids.is_empty() || self.shared.pending_or_active.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut state = self.shared.state.lock();
        for owner in &mut state.owners {
            owner.pending.retain(|queued| !ids.contains(queued));
        }
        state.owners.retain(|owner| !owner.pending.is_empty());
        self.shared.sync_pending(&state);
        if let Some(token) = state
            .active
            .as_ref()
            .filter(|active| ids.contains(&active.entry_id))
            .map(|active| Arc::clone(&active.cancelled))
        {
            if cancel {
                token.store(true, Ordering::Release);
            }
            while state
                .active
                .as_ref()
                .is_some_and(|active| Arc::ptr_eq(&active.cancelled, &token))
            {
                self.shared.idle.wait(&mut state);
            }
        }
        if state.active.is_none() && state.owners.is_empty() {
            self.shared.idle.notify_all();
        }
    }

    pub(super) fn clear_and_wait_entry(&self, id: EntryId) {
        self.wait_entries(&[id], true);
    }

    pub(super) fn wait_for_in_flight(&self, ids: &[EntryId]) {
        self.wait_entries(ids, false);
    }

    /// Cancel all queued/in-progress prefetch reads, wait until idle, and suppress new launches.
    pub(super) fn suspend(&self) -> PrefetchSuspendGuard<'_> {
        let mut state = self.shared.state.lock();
        state.suspended += 1;
        state.cancel_active();
        state.owners.clear();
        self.shared.sync_pending(&state);
        while state.active.is_some() {
            self.shared.idle.wait(&mut state);
        }
        PrefetchSuspendGuard(&self.shared)
    }

    #[cfg(test)]
    pub(super) fn wait_idle(&self) {
        let mut state = self.shared.state.lock();
        while state.active.is_some() || !state.owners.is_empty() {
            self.shared.idle.wait(&mut state);
        }
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        let handle = {
            let mut state = self.shared.state.lock();
            state.shutdown = true;
            state.cancel_active();
            state.owners.clear();
            self.shared.sync_pending(&state);
            self.shared.task_ready.notify_all();
            state.worker.take()
        };
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

fn pop_next_task(shared: &PrefetchShared) -> Option<(EntryId, Arc<[EntryId]>, Arc<AtomicBool>)> {
    let mut state = shared.state.lock();
    loop {
        if state.shutdown {
            return None;
        }
        if state.suspended == 0
            && let Some(mut owner) = state.owners.pop_front()
            && let Some(entry_id) = owner.pending.pop_front()
        {
            let cancelled = Arc::new(AtomicBool::new(false));
            let (owner_id, window_ids) = (owner.owner_id, Arc::clone(&owner.window_ids));
            if !owner.pending.is_empty() {
                state.owners.push_back(owner);
            }
            state.active = Some(ActivePrefetch {
                owner_id,
                entry_id,
                cancelled: Arc::clone(&cancelled),
            });
            shared.sync_pending(&state);
            return Some((entry_id, window_ids, cancelled));
        }
        shared.sync_pending(&state);
        shared.idle.notify_all();
        shared.task_ready.wait(&mut state);
    }
}

fn run_worker_loop(shared: Arc<PrefetchShared>) {
    struct ActiveGuard<'a>(&'a PrefetchShared);
    impl Drop for ActiveGuard<'_> {
        fn drop(&mut self) {
            let mut state = self.0.state.lock();
            state.active = None;
            self.0.sync_pending(&state);
            self.0.idle.notify_all();
        }
    }
    while let Some((entry_id, window_ids, cancelled)) = pop_next_task(&shared) {
        let _active_guard = ActiveGuard(&shared);
        if cancelled.load(Ordering::Acquire) {
            continue;
        }
        let Ok(CacheStep::Done(Some(reservation))) =
            shared
                .cache
                .lock()
                .reserve_unpublished_span(entry_id, false, false, true, &window_ids)
        else {
            continue;
        };
        let mut write_guard = UnpublishedSpanGuard::new(&shared.cache, reservation);
        let registered = write_guard.span().registered.clone();
        let nbytes = write_guard.span().nbytes;
        // SAFETY: `write_guard` exclusively owns `[0..nbytes)` until committed or aborted.
        let full_slice = unsafe { write_guard.get_mut_slice() };
        let mut offset = 0usize;
        let mut ok = true;
        while offset < nbytes {
            if cancelled.load(Ordering::Acquire) {
                ok = false;
                break;
            }
            let take = (nbytes - offset).min(PREFETCH_CHUNK_BYTES);
            if read_backing_range_with(
                &shared.reader,
                &registered,
                offset,
                &mut full_slice[offset..offset + take],
            )
            .is_err()
            {
                ok = false;
                break;
            }
            offset += take;
        }
        if ok && !cancelled.load(Ordering::Acquire) {
            write_guard.span().zero_alignment_tail();
            write_guard.commit(registered.has_file_backing());
        }
    }
}
