use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, EventHandle, GpuRuntime, StreamHandle};

/// Default number of reusable GPU events in a `TicketRing`.
pub const DEFAULT_RING_CAPACITY: usize = 256;

static NEXT_RING_ID: AtomicU64 = AtomicU64::new(1);

/// RAII wrapper around one GPU event handle so concurrent `sync_host` /
/// `sync_all` callers holding an `Arc<ManagedEvent>` never race with ring
/// wraparound reuse or destruction.
struct ManagedEvent {
    runtime: Arc<dyn GpuRuntime>,
    device_id: Option<i32>,
    handle: EventHandle,
}

impl ManagedEvent {
    fn create(runtime: &Arc<dyn GpuRuntime>, device_id: Option<i32>) -> Result<Self> {
        let _dev = DeviceGuard::enter_optional(runtime.as_ref(), device_id)?;
        let handle = runtime.event_create_disable_timing()?;
        Ok(Self {
            runtime: Arc::clone(runtime),
            device_id,
            handle,
        })
    }
}

impl Drop for ManagedEvent {
    fn drop(&mut self) {
        let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id).ok();
        let _ = self.runtime.event_destroy(self.handle);
    }
}

struct RingEntry {
    event: Option<Arc<ManagedEvent>>,
    ticket: u64,
    stream: StreamHandle,
    completed: bool,
}

struct RingInner {
    entries: Vec<RingEntry>,
    next_ticket: u64,
    completed_ticket: u64,
}

impl RingInner {
    fn idx(&self, ticket: u64) -> usize {
        (ticket as usize) % self.entries.len()
    }

    fn lookup_pending(&self, ticket: u64) -> Option<(usize, StreamHandle, Arc<ManagedEvent>)> {
        if ticket == 0 || ticket <= self.completed_ticket {
            return None;
        }
        let idx = self.idx(ticket);
        let entry = &self.entries[idx];
        if entry.ticket != ticket || entry.completed {
            return None;
        }
        entry
            .event
            .as_ref()
            .map(|ev| (idx, entry.stream, Arc::clone(ev)))
    }

    fn mark_completed(&mut self, ticket: u64) {
        let idx = self.idx(ticket);
        if self.entries[idx].ticket == ticket {
            self.entries[idx].completed = true;
        }
        self.advance_completed_watermark();
    }

    /// Advance `completed_ticket` contiguously without skipping older incomplete
    /// tickets on other streams.
    fn advance_completed_watermark(&mut self) {
        let cap = self.entries.len();
        let latest = self.next_ticket - 1;
        while self.completed_ticket < latest {
            let cand = self.completed_ticket + 1;
            let entry = &self.entries[(cand as usize) % cap];
            if entry.ticket == cand && !entry.completed {
                break;
            }
            self.completed_ticket = cand;
        }
    }
}

/// Monotonic "deli-ticket" GPU event ring.
///
/// - Every completed transfer or compute wave calls `stamp(stream)` and gets a
///   monotonic `u64` ticket (`0` means already complete / never used).
/// - Consumers/writers call `wait_on_stream(stream, ticket)` or `sync_host(ticket)`.
/// - When the ring wraps around, the oldest uncompleted entry is host-synced
///   before reusing its GPU event handle.
/// - When constructed with `device_id = Some(dev)`, every GPU event call runs
///   under [`DeviceGuard`] so single-process multi-GPU loaders never mix device
///   contexts.
pub struct TicketRing {
    id: u64,
    device_id: Option<i32>,
    runtime: Arc<dyn GpuRuntime>,
    /// Lock-free mirror of `inner.completed_ticket` for fast already-complete checks.
    completed_watermark: AtomicU64,
    inner: Mutex<RingInner>,
}

impl TicketRing {
    pub fn new(runtime: Arc<dyn GpuRuntime>, capacity: usize) -> Result<Self> {
        Self::new_on_device(runtime, capacity, None)
    }

    pub fn new_on_device(
        runtime: Arc<dyn GpuRuntime>,
        capacity: usize,
        device_id: Option<i32>,
    ) -> Result<Self> {
        if capacity == 0 {
            return Err(LoaderError::InvalidArgument(
                "TicketRing capacity must be > 0".into(),
            ));
        }
        if let Some(dev) = device_id
            && dev < 0
        {
            return Err(LoaderError::InvalidArgument(format!(
                "TicketRing device_id must be >= 0, got {dev}"
            )));
        }
        let entries = (0..capacity)
            .map(|_| RingEntry {
                event: None,
                ticket: 0,
                stream: StreamHandle(0),
                completed: true,
            })
            .collect();
        Ok(Self {
            id: NEXT_RING_ID.fetch_add(1, Ordering::Relaxed),
            device_id,
            runtime,
            completed_watermark: AtomicU64::new(0),
            inner: Mutex::new(RingInner {
                entries,
                next_ticket: 1,
                completed_ticket: 0,
            }),
        })
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub fn device_id(&self) -> Option<i32> {
        self.device_id
    }

    #[must_use]
    pub fn runtime(&self) -> &Arc<dyn GpuRuntime> {
        &self.runtime
    }

    fn publish_watermark(&self, completed: u64) {
        self.completed_watermark
            .fetch_max(completed, Ordering::Release);
    }

    /// Record a GPU event on `stream` and return its monotonic ticket number.
    pub fn stamp(&self, stream: StreamHandle) -> Result<u64> {
        let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
        let mut guard = self.inner.lock();
        let ticket = guard.next_ticket;
        let idx = guard.idx(ticket);

        // If this ring slot still holds an older uncompleted ticket, drain it first.
        let prev_ticket = guard.entries[idx].ticket;
        if prev_ticket > guard.completed_ticket
            && !guard.entries[idx].completed
            && let Some(ev) = guard.entries[idx].event.clone()
        {
            if !self.runtime.event_query(ev.handle)? {
                self.runtime.event_synchronize(ev.handle)?;
            }
            guard.mark_completed(prev_ticket);
            self.publish_watermark(guard.completed_ticket);
        }

        // Reuse the cached event if no concurrent waiter holds a reference; otherwise
        // allocate a fresh event so a concurrent `sync_host` never races `event_record`.
        let event = match guard.entries[idx].event.as_ref() {
            Some(ev) if Arc::strong_count(ev) == 1 => Arc::clone(ev),
            _ => {
                let fresh = Arc::new(ManagedEvent::create(&self.runtime, self.device_id)?);
                guard.entries[idx].event = Some(Arc::clone(&fresh));
                fresh
            }
        };

        self.runtime.event_record(event.handle, stream)?;
        guard.entries[idx].ticket = ticket;
        guard.entries[idx].stream = stream;
        guard.entries[idx].completed = false;
        guard.next_ticket = ticket + 1;
        Ok(ticket)
    }

    /// Order `stream` after `ticket` without blocking the host.
    pub fn wait_on_stream(&self, stream: StreamHandle, ticket: u64) -> Result<()> {
        if ticket == 0 || ticket <= self.completed_watermark.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut guard = self.inner.lock();
        let Some((_, entry_stream, ev)) = guard.lookup_pending(ticket) else {
            return Ok(());
        };
        if entry_stream == stream {
            return Ok(());
        }
        let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
        if self.runtime.event_query(ev.handle)? {
            guard.mark_completed(ticket);
            self.publish_watermark(guard.completed_ticket);
            return Ok(());
        }
        self.runtime.stream_wait_event(stream, ev.handle)
    }

    /// Block the host thread until `ticket` has finished on the GPU.
    pub fn sync_host(&self, ticket: u64) -> Result<()> {
        if ticket == 0 || ticket <= self.completed_watermark.load(Ordering::Acquire) {
            return Ok(());
        }
        let ev = {
            let guard = self.inner.lock();
            match guard.lookup_pending(ticket) {
                Some((_, _, ev)) => ev,
                None => return Ok(()),
            }
        };
        let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
        if !self.runtime.event_query(ev.handle)? {
            self.runtime.event_synchronize(ev.handle)?;
        }
        let mut guard = self.inner.lock();
        guard.mark_completed(ticket);
        self.publish_watermark(guard.completed_ticket);
        Ok(())
    }

    /// Non-blocking check whether `ticket` has finished on the GPU.
    pub fn is_complete(&self, ticket: u64) -> Result<bool> {
        if ticket == 0 || ticket <= self.completed_watermark.load(Ordering::Acquire) {
            return Ok(true);
        }
        let mut guard = self.inner.lock();
        let Some((_, _, ev)) = guard.lookup_pending(ticket) else {
            return Ok(true);
        };
        let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
        if self.runtime.event_query(ev.handle)? {
            guard.mark_completed(ticket);
            self.publish_watermark(guard.completed_ticket);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Host-synchronize every stamped ticket up to the latest one.
    pub fn sync_all(&self) -> Result<()> {
        let live_events: Vec<(u64, Arc<ManagedEvent>)> = {
            let guard = self.inner.lock();
            if guard.next_ticket <= 1 {
                return Ok(());
            }
            guard
                .entries
                .iter()
                .filter(|e| e.ticket > guard.completed_ticket && !e.completed)
                .filter_map(|e| e.event.as_ref().map(|ev| (e.ticket, Arc::clone(ev))))
                .collect()
        };
        if !live_events.is_empty() {
            let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
            for (_, ev) in &live_events {
                if !self.runtime.event_query(ev.handle)? {
                    self.runtime.event_synchronize(ev.handle)?;
                }
            }
            let mut guard = self.inner.lock();
            for (ticket, _) in live_events {
                let idx = guard.idx(ticket);
                if guard.entries[idx].ticket == ticket {
                    guard.entries[idx].completed = true;
                }
            }
            guard.advance_completed_watermark();
            self.publish_watermark(guard.completed_ticket);
        }
        Ok(())
    }

    #[must_use]
    pub fn latest_ticket(&self) -> u64 {
        self.inner.lock().next_ticket - 1
    }

    #[must_use]
    pub fn completed_ticket(&self) -> u64 {
        self.completed_watermark.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_ffi::FakeGpuRuntime;

    #[test]
    fn ticket_ring_orders_cross_stream_and_wraps_cleanly() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_auto_ready(false);
        let ring = TicketRing::new(gpu.clone(), 4).unwrap();
        let copy_s = StreamHandle(10);
        let compute_s = StreamHandle(20);

        let t1 = ring.stamp(copy_s).unwrap();
        assert_eq!(t1, 1);
        assert!(!ring.is_complete(t1).unwrap());

        ring.wait_on_stream(copy_s, t1).unwrap();
        assert_eq!(gpu.stats().stream_waits, 0);
        ring.wait_on_stream(compute_s, t1).unwrap();
        assert_eq!(gpu.stats().stream_waits, 1);

        for _ in 0..4 {
            ring.stamp(copy_s).unwrap();
        }
        assert!(gpu.stats().event_syncs >= 1);
        assert!(ring.is_complete(t1).unwrap());

        ring.sync_all().unwrap();
        assert_eq!(ring.completed_ticket(), ring.latest_ticket());
        drop(ring);
        assert_eq!(gpu.stats().events_created, gpu.stats().events_destroyed);
    }

    #[test]
    fn ticket_ring_does_not_skip_older_incomplete_stream_ticket() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_auto_ready(false);
        let ring = TicketRing::new(gpu.clone(), 8).unwrap();
        let copy_s = StreamHandle(10);
        let compute_s = StreamHandle(20);

        let t_copy = ring.stamp(copy_s).unwrap();
        let t_compute = ring.stamp(compute_s).unwrap();
        assert_eq!((t_copy, t_compute), (1, 2));

        gpu.stream_synchronize(compute_s).unwrap();
        assert!(ring.is_complete(t_compute).unwrap());
        assert_eq!(ring.completed_ticket(), 0);
        assert!(!ring.is_complete(t_copy).unwrap());

        gpu.stream_synchronize(copy_s).unwrap();
        assert!(ring.is_complete(t_copy).unwrap());
        assert_eq!(ring.completed_ticket(), t_compute);
    }

    #[test]
    fn ticket_ring_device_guard_isolates_and_restores_active_device() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_device(0).unwrap();

        let ring0 = TicketRing::new_on_device(gpu.clone(), 4, Some(0)).unwrap();
        let ring1 = TicketRing::new_on_device(gpu.clone(), 4, Some(1)).unwrap();
        assert_ne!(ring0.id(), ring1.id());
        assert_eq!(ring1.device_id(), Some(1));
        assert!(TicketRing::new_on_device(gpu.clone(), 4, Some(-1)).is_err());

        let t1 = ring1.stamp(StreamHandle(101)).unwrap();
        assert_eq!(gpu.last_event_device(), 1);
        assert_eq!(gpu.get_device().unwrap(), 0);

        gpu.set_device(2).unwrap();
        for _ in 0..5 {
            ring1.stamp(StreamHandle(101)).unwrap();
        }
        assert_eq!(gpu.last_event_device(), 1);
        assert_eq!(gpu.get_device().unwrap(), 2);

        ring1.sync_host(t1).unwrap();
        assert_eq!(gpu.get_device().unwrap(), 2);

        drop(ring1);
        drop(ring0);
        assert_eq!(gpu.get_device().unwrap(), 2);
        assert_eq!(gpu.stats().events_created, gpu.stats().events_destroyed);
    }
}
