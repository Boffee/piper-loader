use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, EventHandle, GpuRuntime, StreamHandle};

/// Default number of reusable GPU events in a `TicketRing`.
pub(crate) const DEFAULT_RING_CAPACITY: usize = 256;

/// RAII wrapper around one GPU event handle so concurrent `synchronize_host` callers
/// holding an `Arc<ManagedEvent>` never race with ring wraparound reuse or
/// destruction.
struct ManagedEvent {
    runtime: Arc<dyn GpuRuntime>,
    device_id: i32,
    handle: EventHandle,
}

impl ManagedEvent {
    fn create(runtime: &Arc<dyn GpuRuntime>, device_id: i32) -> Result<Self> {
        let _device = DeviceGuard::enter(runtime.as_ref(), device_id)?;
        let handle = runtime.create_event()?;
        Ok(Self {
            runtime: Arc::clone(runtime),
            device_id,
            handle,
        })
    }
}

impl Drop for ManagedEvent {
    fn drop(&mut self) {
        let _device = DeviceGuard::enter(self.runtime.as_ref(), self.device_id).ok();
        let _ = self.runtime.destroy_event(self.handle);
    }
}

struct RingEntry {
    event: Option<Arc<ManagedEvent>>,
    stream: StreamHandle,
    ticket: u64,
}

struct RingInner {
    entries: Vec<RingEntry>,
    next_ticket: u64,
}

impl RingInner {
    fn slot_index(&self, ticket: u64) -> usize {
        (ticket as usize) % self.entries.len()
    }
}

/// Monotonic "deli-ticket" GPU event ring bound to one GPU device.
///
/// - Every async transfer calls `stamp(stream)` and gets a monotonic `u64`
///   ticket (`0` means already complete / never used).
/// - Callers query completion via `is_complete(ticket)` or block via `synchronize_host(ticket)`.
/// - When the ring wraps around, the oldest uncompleted entry is host-synced
///   before reusing its GPU event handle.
/// - Every GPU event call runs under [`DeviceGuard`] for `device_id` so
///   single-process multi-GPU loaders never mix device contexts.
pub(crate) struct TicketRing {
    device_id: i32,
    runtime: Arc<dyn GpuRuntime>,
    /// Single source of truth for the contiguous completed watermark; mutated exclusively under
    /// `inner.lock()` (`Relaxed` load / `Release` store) and read lock-free with `Acquire`.
    completed_watermark: AtomicU64,
    /// Single source of truth for per-slot completion; mutated exclusively under `inner.lock()`
    /// (`Relaxed` load / `Release` store) and read lock-free with `Acquire` even when an
    /// unrelated stream holds an older incomplete ticket behind `completed_watermark`.
    slot_completed: Vec<AtomicU64>,
    inner: Mutex<RingInner>,
}

impl TicketRing {
    pub(crate) fn new(
        runtime: Arc<dyn GpuRuntime>,
        capacity: usize,
        device_id: i32,
    ) -> Result<Self> {
        if capacity == 0 {
            return Err(LoaderError::InvalidArgument(
                "TicketRing capacity must be > 0".into(),
            ));
        }
        if device_id < 0 {
            return Err(LoaderError::InvalidArgument(format!(
                "TicketRing device_id must be >= 0, got {device_id}"
            )));
        }
        let entries = (0..capacity)
            .map(|_| RingEntry {
                event: None,
                stream: StreamHandle(0),
                ticket: 0,
            })
            .collect();
        let slot_completed = (0..capacity).map(|_| AtomicU64::new(0)).collect();
        Ok(Self {
            device_id,
            runtime,
            completed_watermark: AtomicU64::new(0),
            slot_completed,
            inner: Mutex::new(RingInner {
                entries,
                next_ticket: 1,
            }),
        })
    }

    #[must_use]
    pub(crate) fn device_id(&self) -> i32 {
        self.device_id
    }

    #[must_use]
    pub(crate) fn runtime(&self) -> &Arc<dyn GpuRuntime> {
        &self.runtime
    }

    fn is_slot_complete_locked(&self, index: usize, ticket: u64) -> bool {
        self.slot_completed[index].load(Ordering::Relaxed) >= ticket
    }

    fn lookup_pending_locked(&self, guard: &RingInner, ticket: u64) -> Option<Arc<ManagedEvent>> {
        if ticket == 0 || ticket <= self.completed_watermark.load(Ordering::Relaxed) {
            return None;
        }
        let index = guard.slot_index(ticket);
        let entry = &guard.entries[index];
        if entry.ticket != ticket || self.is_slot_complete_locked(index, ticket) {
            return None;
        }
        entry.event.as_ref().map(Arc::clone)
    }

    fn mark_completed_locked(&self, guard: &mut RingInner, ticket: u64) {
        let index = guard.slot_index(ticket);
        if guard.entries[index].ticket == ticket {
            let stream = guard.entries[index].stream;
            // CUDA/HIP streams are strictly FIFO: once `ticket` completes on `stream`,
            // every earlier pending ticket stamped on the same `stream` is also complete.
            for (i, entry) in guard.entries.iter().enumerate() {
                if entry.ticket > 0
                    && entry.ticket <= ticket
                    && entry.stream == stream
                    && self.slot_completed[i].load(Ordering::Relaxed) < entry.ticket
                {
                    self.slot_completed[i].store(entry.ticket, Ordering::Release);
                }
            }
        }
        self.advance_completed_watermark_locked(guard);
    }

    /// Advance `completed_watermark` contiguously without skipping older incomplete
    /// tickets on other streams.
    fn advance_completed_watermark_locked(&self, guard: &mut RingInner) {
        let capacity = guard.entries.len();
        let latest = guard.next_ticket - 1;
        let initial = self.completed_watermark.load(Ordering::Relaxed);
        let mut watermark = initial;
        while watermark < latest {
            let candidate = watermark + 1;
            let index = (candidate as usize) % capacity;
            let entry = &guard.entries[index];
            if entry.ticket == candidate && !self.is_slot_complete_locked(index, candidate) {
                break;
            }
            watermark = candidate;
        }
        if watermark > initial {
            self.completed_watermark.store(watermark, Ordering::Release);
        }
    }

    /// Lock-free, GPU-API-free check returning the highest ticket already known complete
    /// (safe to call from GPU-API-free host staging workers).
    #[must_use]
    pub(crate) fn completed_watermark(&self) -> u64 {
        self.completed_watermark.load(Ordering::Acquire)
    }

    pub(crate) fn is_known_complete(&self, ticket: u64) -> bool {
        if ticket == 0 || ticket <= self.completed_watermark.load(Ordering::Acquire) {
            return true;
        }
        let index = (ticket as usize) % self.slot_completed.len();
        self.slot_completed[index].load(Ordering::Acquire) >= ticket
    }

    /// Record a GPU event on `stream` and return its monotonic ticket number.
    pub(crate) fn stamp(&self, stream: StreamHandle) -> Result<u64> {
        let _device = DeviceGuard::enter(self.runtime.as_ref(), self.device_id)?;
        let mut guard = loop {
            let mut guard = self.inner.lock();
            let ticket = guard.next_ticket;
            let index = guard.slot_index(ticket);

            // If this ring slot still holds an older uncompleted ticket, drain it first.
            // Release `self.inner` before blocking `synchronize_event`: `RamCache` calls
            // `is_complete()` under `HostStore::cache.lock()`, and concurrent host
            // staging workers also acquire `HostStore::cache.lock()`.
            let previous_ticket = guard.entries[index].ticket;
            if previous_ticket > self.completed_watermark.load(Ordering::Relaxed)
                && !self.is_slot_complete_locked(index, previous_ticket)
                && let Some(event) = guard.entries[index].event.clone()
            {
                if self.runtime.is_event_complete(event.handle)? {
                    self.mark_completed_locked(&mut guard, previous_ticket);
                    break guard;
                }
                drop(guard);
                self.runtime.synchronize_event(event.handle)?;
                let mut guard = self.inner.lock();
                self.mark_completed_locked(&mut guard, previous_ticket);
                continue;
            }
            break guard;
        };
        let ticket = guard.next_ticket;
        let index = guard.slot_index(ticket);

        // Reuse the cached event if no concurrent waiter holds a reference; otherwise
        // allocate a fresh event so a concurrent `synchronize_host` never races `record_event`.
        let event = match guard.entries[index].event.as_ref() {
            Some(event) if Arc::strong_count(event) == 1 => Arc::clone(event),
            _ => {
                let fresh = Arc::new(ManagedEvent::create(&self.runtime, self.device_id)?);
                guard.entries[index].event = Some(Arc::clone(&fresh));
                fresh
            }
        };

        self.runtime.record_event(event.handle, stream)?;
        guard.entries[index].stream = stream;
        guard.entries[index].ticket = ticket;
        guard.next_ticket = ticket + 1;
        Ok(ticket)
    }

    /// Block the host thread until `ticket` has finished on the GPU.
    pub(crate) fn synchronize_host(&self, ticket: u64) -> Result<()> {
        if self.is_known_complete(ticket) {
            return Ok(());
        }
        let event = {
            let guard = self.inner.lock();
            match self.lookup_pending_locked(&guard, ticket) {
                Some(event) => event,
                None => return Ok(()),
            }
        };
        let _device = DeviceGuard::enter(self.runtime.as_ref(), self.device_id)?;
        if !self.runtime.is_event_complete(event.handle)? {
            self.runtime.synchronize_event(event.handle)?;
        }
        let mut guard = self.inner.lock();
        self.mark_completed_locked(&mut guard, ticket);
        Ok(())
    }

    /// Non-blocking check whether `ticket` has finished on the GPU.
    pub(crate) fn is_complete(&self, ticket: u64) -> Result<bool> {
        if self.is_known_complete(ticket) {
            return Ok(true);
        }
        let mut guard = self.inner.lock();
        let Some(event) = self.lookup_pending_locked(&guard, ticket) else {
            return Ok(true);
        };
        let _device = DeviceGuard::enter(self.runtime.as_ref(), self.device_id)?;
        if self.runtime.is_event_complete(event.handle)? {
            self.mark_completed_locked(&mut guard, ticket);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn completed_ticket(&self) -> u64 {
        self.completed_watermark.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use proptest::prelude::*;

    use super::*;
    use crate::gpu_ffi::FakeGpuRuntime;

    #[test]
    fn ticket_ring_wraps_cleanly() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_auto_ready(false);
        let ring = TicketRing::new(gpu.clone(), 4, 0).unwrap();
        let copy_s = StreamHandle(10);

        let t1 = ring.stamp(copy_s).unwrap();
        assert_eq!(t1, 1);
        assert!(!ring.is_complete(t1).unwrap());

        let mut last = t1;
        for _ in 0..4 {
            last = ring.stamp(copy_s).unwrap();
        }
        assert!(gpu.stats().event_synchronizations >= 1);
        assert!(ring.is_complete(t1).unwrap());

        for t in 1..=last {
            ring.synchronize_host(t).unwrap();
        }
        assert_eq!(ring.completed_ticket(), last);
        drop(ring);
        assert_eq!(gpu.stats().events_created, gpu.stats().events_destroyed);
    }

    #[test]
    fn ticket_ring_does_not_skip_older_incomplete_stream_ticket() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_auto_ready(false);
        let ring = TicketRing::new(gpu.clone(), 8, 0).unwrap();
        let copy_s = StreamHandle(10);
        let compute_s = StreamHandle(20);

        let t_copy = ring.stamp(copy_s).unwrap();
        let t_compute = ring.stamp(compute_s).unwrap();
        assert_eq!((t_copy, t_compute), (1, 2));

        gpu.synchronize_stream(compute_s).unwrap();
        assert!(ring.is_complete(t_compute).unwrap());
        assert_eq!(ring.completed_ticket(), 0);
        assert!(!ring.is_complete(t_copy).unwrap());

        gpu.synchronize_stream(copy_s).unwrap();
        assert!(ring.is_complete(t_copy).unwrap());
        assert_eq!(ring.completed_ticket(), t_compute);
    }

    #[test]
    fn ticket_ring_device_guard_isolates_and_restores_active_device() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_device(0).unwrap();

        let ring0 = TicketRing::new(gpu.clone(), 4, 0).unwrap();
        let ring1 = TicketRing::new(gpu.clone(), 4, 1).unwrap();
        assert_eq!(ring0.device_id(), 0);
        assert_eq!(ring1.device_id(), 1);
        assert!(TicketRing::new(gpu.clone(), 0, 0).is_err());
        assert!(TicketRing::new(gpu.clone(), 4, -1).is_err());

        let t1 = ring1.stamp(StreamHandle(101)).unwrap();
        assert_eq!(gpu.last_event_device(), 1);
        assert_eq!(gpu.get_device().unwrap(), 0);

        gpu.set_device(2).unwrap();
        for _ in 0..5 {
            ring1.stamp(StreamHandle(101)).unwrap();
        }
        assert_eq!(gpu.last_event_device(), 1);
        assert_eq!(gpu.get_device().unwrap(), 2);

        ring1.synchronize_host(t1).unwrap();
        assert_eq!(gpu.get_device().unwrap(), 2);

        drop(ring1);
        drop(ring0);
        assert_eq!(gpu.get_device().unwrap(), 2);
        assert_eq!(gpu.stats().events_created, gpu.stats().events_destroyed);
    }

    #[test]
    fn ticket_ring_concurrent_wraparound_never_deadlocks_or_loses_tickets() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_auto_ready(false);
        let ring = Arc::new(TicketRing::new(gpu.clone(), 2, 0).unwrap());

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for tid in 0..4usize {
                let ring = Arc::clone(&ring);
                handles.push(s.spawn(move || {
                    let mut tickets = Vec::with_capacity(16);
                    for i in 0..16usize {
                        let tk = ring.stamp(StreamHandle(10 + (tid + i) % 3)).unwrap();
                        tickets.push(tk);
                        let _ = ring.is_complete(tk).unwrap();
                    }
                    tickets
                }));
            }
            let mut all: Vec<u64> = handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect();
            all.sort_unstable();
            assert_eq!(all, (1..=64u64).collect::<Vec<_>>());
        });

        for tk in 1..=64u64 {
            ring.synchronize_host(tk).unwrap();
            assert!(ring.is_complete(tk).unwrap());
        }
        drop(ring);
        assert_eq!(gpu.stats().events_created, gpu.stats().events_destroyed);
    }

    #[derive(Debug, Clone)]
    enum RingOp {
        Stamp { stream: usize },
        SyncHost { pick: usize },
        IsComplete { pick: usize },
    }

    fn arb_ring_op() -> impl Strategy<Value = RingOp> {
        prop_oneof![
            5 => (1usize..=4).prop_map(|stream| RingOp::Stamp { stream }),
            3 => (0usize..100).prop_map(|pick| RingOp::SyncHost { pick }),
            3 => (0usize..100).prop_map(|pick| RingOp::IsComplete { pick }),
        ]
    }

    const RING_PROP_MAX_OPS: usize = if cfg!(miri) { 24 } else { 64 };

    proptest! {
        #![proptest_config(crate::build_proptest_config(96, 4))]

        #[test]
        fn prop_ticket_ring_monotonic_completion_and_wraparound(
            capacity in 1usize..=8,
            auto_ready in any::<bool>(),
            ops in prop::collection::vec(arb_ring_op(), 1..=RING_PROP_MAX_OPS),
        ) {
            let fake = Arc::new(FakeGpuRuntime::new());
            fake.set_auto_ready(auto_ready);
            let rt: Arc<dyn GpuRuntime> = fake.clone();
            let ring = TicketRing::new(rt, capacity, 0).expect("TicketRing");

            prop_assert!(ring.is_complete(0).expect("is_complete(0)"));

            let mut stamped: Vec<(usize, u64)> = Vec::new();
            let mut known_complete: HashMap<u64, bool> = HashMap::new();
            let mut expected_next = 1u64;

            let mark_stream_done = |stamped: &[(usize, u64)],
                                    known: &mut HashMap<u64, bool>,
                                    stream: usize,
                                    up_to_ticket: u64| {
                for &(s, t) in stamped {
                    if s == stream && t <= up_to_ticket {
                        known.insert(t, true);
                    }
                }
            };

            for op in ops {
                match op {
                    RingOp::Stamp { stream } => {
                        let ticket = ring.stamp(StreamHandle(stream)).expect("stamp");
                        prop_assert_eq!(ticket, expected_next);
                        expected_next += 1;
                        if ticket > capacity as u64 {
                            let displaced = ticket - capacity as u64;
                            if let Some(&(s, _)) = stamped.get((displaced - 1) as usize) {
                                mark_stream_done(&stamped, &mut known_complete, s, displaced);
                            }
                        }
                        stamped.push((stream, ticket));
                        known_complete.insert(ticket, false);
                    }
                    RingOp::SyncHost { pick } => {
                        if !stamped.is_empty() {
                            let (stream, ticket) = stamped[pick % stamped.len()];
                            ring.synchronize_host(ticket).expect("synchronize_host");
                            prop_assert!(ring.is_complete(ticket).expect("is_complete after sync"));
                            mark_stream_done(&stamped, &mut known_complete, stream, ticket);
                        }
                    }
                    RingOp::IsComplete { pick } => {
                        if !stamped.is_empty() {
                            let (_, ticket) = stamped[pick % stamped.len()];
                            let done = ring.is_complete(ticket).expect("is_complete");
                            let oracle = *known_complete.get(&ticket).unwrap_or(&false);
                            if !auto_ready {
                                prop_assert_eq!(
                                    ring.is_known_complete(ticket),
                                    oracle,
                                    "lock-free is_known_complete drifted for ticket {}",
                                    ticket
                                );
                                prop_assert_eq!(
                                    done,
                                    oracle,
                                    "ticket {} completion drifted from exact oracle",
                                    ticket
                                );
                            } else if oracle {
                                prop_assert!(done, "completed ticket {ticket} regressed to incomplete");
                            }
                            if done {
                                known_complete.insert(ticket, true);
                            }
                        }
                    }
                }
            }

            for (&ticket, &was_done) in &known_complete {
                if was_done {
                    prop_assert!(ring.is_complete(ticket).expect("final monotonicity check"));
                }
            }
            for &(_, ticket) in &stamped {
                ring.synchronize_host(ticket).expect("final synchronize_host");
                prop_assert!(ring.is_complete(ticket).expect("all complete after final sync"));
            }
            drop(ring);
            let rt_stats = fake.stats();
            prop_assert_eq!(rt_stats.events_created, rt_stats.events_destroyed);
        }
    }

    #[test]
    fn ticket_ring_stream_fifo_and_lock_free_known_complete() {
        let rt = Arc::new(FakeGpuRuntime::new());
        rt.set_auto_ready(false);
        let ring = TicketRing::new(rt, 4, 0).unwrap();

        // 1. Multi-ticket batch on one stream: syncing ONLY the final ticket completes
        //    all earlier tickets on that stream and advances `completed_watermark`.
        let t1 = ring.stamp(StreamHandle(10)).unwrap();
        let t2 = ring.stamp(StreamHandle(10)).unwrap();
        let t3 = ring.stamp(StreamHandle(10)).unwrap();
        ring.synchronize_host(t3).unwrap();
        assert_eq!(ring.completed_watermark.load(Ordering::Acquire), t3);
        assert!(ring.is_known_complete(t1));
        assert!(ring.is_known_complete(t2));
        assert!(ring.is_known_complete(t3));

        // 2. Cross-stream out-of-order completion: syncing s1's later ticket makes it
        //    lock-free `is_known_complete` without falsely completing s2's older ticket!
        let s2_old = ring.stamp(StreamHandle(20)).unwrap();
        let s1_new = ring.stamp(StreamHandle(10)).unwrap();
        ring.synchronize_host(s1_new).unwrap();
        assert!(ring.is_known_complete(s1_new));
        assert!(!ring.is_known_complete(s2_old));
        assert_eq!(ring.completed_watermark.load(Ordering::Acquire), t3);
    }
}
