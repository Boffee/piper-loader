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
/// Replaces per-slot `StreamLease` objects and locks across `ResidentStore`,
/// `BlockStreamer`, `ExpertPool`, and `HostStore` bounce/pin lifetimes:
/// - Every completed transfer or compute wave calls `stamp(stream)` and gets a
///   monotonic `u64` ticket (`0` means already complete / never used).
/// - Consumers/writers call `wait_on_stream(stream, ticket)` or `sync_host(ticket)`.
/// - When the ring wraps around, the oldest uncompleted entry is host-synced
///   before reusing its GPU event handle.
/// - When constructed with `device_id = Some(dev)`, every event creation,
///   recording, query, wait, synchronization, and destruction switches the
///   calling thread's active GPU to `dev` via [`DeviceGuard`] and restores it
///   on exit so single-process multi-GPU loaders never mix device contexts.
pub struct TicketRing {
    id: u64,
    device_id: Option<i32>,
    runtime: Arc<dyn GpuRuntime>,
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
        let mut entries = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            entries.push(RingEntry {
                event: None,
                ticket: 0,
                stream: StreamHandle(0),
                completed: true,
            });
        }
        Ok(Self {
            id: NEXT_RING_ID.fetch_add(1, Ordering::Relaxed),
            device_id,
            runtime,
            inner: Mutex::new(RingInner {
                entries,
                next_ticket: 1,
                completed_ticket: 0,
            }),
        })
    }

    /// Process-unique identifier distinguishing this ring's ticket space from
    /// other rings sharing the same `HostStore`.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Optional GPU device index bound to this ring's events and streams.
    #[must_use]
    pub fn device_id(&self) -> Option<i32> {
        self.device_id
    }

    #[must_use]
    pub fn runtime(&self) -> &Arc<dyn GpuRuntime> {
        &self.runtime
    }

    /// Record a GPU event on `stream` and return its monotonic ticket number.
    pub fn stamp(&self, stream: StreamHandle) -> Result<u64> {
        let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
        let mut guard = self.inner.lock();
        let cap = guard.entries.len();
        let ticket = guard.next_ticket;
        let idx = (ticket as usize) % cap;

        // If this ring slot still holds an older uncompleted ticket, drain it first.
        let prev_ticket = guard.entries[idx].ticket;
        if prev_ticket > guard.completed_ticket
            && !guard.entries[idx].completed
            && let Some(ev) = guard.entries[idx].event.clone()
        {
            if !self.runtime.event_query(ev.handle)? {
                self.runtime.event_synchronize(ev.handle)?;
            }
            guard.entries[idx].completed = true;
            guard.advance_completed_watermark();
        }

        // Reuse the cached event if no concurrent `sync_host` / `sync_all` is
        // holding a reference to it; otherwise allocate a fresh event so the
        // concurrent waiter never races with `event_record`.
        let reuse = guard.entries[idx]
            .event
            .as_ref()
            .is_some_and(|ev| Arc::strong_count(ev) == 1);
        let event = if reuse {
            Arc::clone(guard.entries[idx].event.as_ref().expect("checked"))
        } else {
            let fresh = Arc::new(ManagedEvent::create(&self.runtime, self.device_id)?);
            guard.entries[idx].event = Some(Arc::clone(&fresh));
            fresh
        };

        self.runtime.event_record(event.handle, stream)?;
        guard.entries[idx].ticket = ticket;
        guard.entries[idx].stream = stream;
        guard.entries[idx].completed = false;
        guard.next_ticket = ticket + 1;
        Ok(ticket)
    }

    /// Order `stream` after `ticket` without blocking the host.
    ///
    /// Skips the GPU wait if `ticket` is `0`, already completed, or recorded on
    /// the exact same stream.
    pub fn wait_on_stream(&self, stream: StreamHandle, ticket: u64) -> Result<()> {
        if ticket == 0 {
            return Ok(());
        }
        let mut guard = self.inner.lock();
        if ticket <= guard.completed_ticket {
            return Ok(());
        }
        let cap = guard.entries.len();
        let idx = (ticket as usize) % cap;
        let entry = &guard.entries[idx];
        if entry.ticket != ticket || entry.completed {
            // Overwritten on ring wraparound or already completed.
            return Ok(());
        }
        if entry.stream == stream {
            return Ok(());
        }
        if let Some(ev) = entry.event.clone() {
            let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
            if self.runtime.event_query(ev.handle)? {
                guard.entries[idx].completed = true;
                guard.advance_completed_watermark();
                return Ok(());
            }
            self.runtime.stream_wait_event(stream, ev.handle)?;
        }
        Ok(())
    }

    /// Block the host thread until `ticket` has finished on the GPU.
    pub fn sync_host(&self, ticket: u64) -> Result<()> {
        if ticket == 0 {
            return Ok(());
        }
        let ev_to_sync = {
            let guard = self.inner.lock();
            if ticket <= guard.completed_ticket {
                return Ok(());
            }
            let cap = guard.entries.len();
            let entry = &guard.entries[(ticket as usize) % cap];
            if entry.ticket != ticket || entry.completed {
                return Ok(());
            }
            entry.event.clone()
        };
        if let Some(ev) = ev_to_sync {
            let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
            if !self.runtime.event_query(ev.handle)? {
                self.runtime.event_synchronize(ev.handle)?;
            }
            let mut guard = self.inner.lock();
            let cap = guard.entries.len();
            let idx = (ticket as usize) % cap;
            if guard.entries[idx].ticket == ticket {
                guard.entries[idx].completed = true;
            }
            guard.advance_completed_watermark();
        }
        Ok(())
    }

    /// Non-blocking check whether `ticket` has finished on the GPU.
    pub fn is_complete(&self, ticket: u64) -> Result<bool> {
        if ticket == 0 {
            return Ok(true);
        }
        let mut guard = self.inner.lock();
        if ticket <= guard.completed_ticket {
            return Ok(true);
        }
        let cap = guard.entries.len();
        let idx = (ticket as usize) % cap;
        let entry = &guard.entries[idx];
        if entry.ticket != ticket || entry.completed {
            return Ok(true);
        }
        let Some(ev) = entry.event.clone() else {
            return Ok(true);
        };
        let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
        if self.runtime.event_query(ev.handle)? {
            guard.entries[idx].completed = true;
            guard.advance_completed_watermark();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Non-blocking poll advancing the completed watermark as far as possible.
    pub fn poll_completed(&self) -> Result<u64> {
        let mut guard = self.inner.lock();
        let cap = guard.entries.len();
        let latest = guard.next_ticket - 1;
        let mut cur = guard.completed_ticket;
        if cur >= latest {
            return Ok(cur);
        }
        let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id)?;
        while cur < latest {
            let cand = cur + 1;
            let idx = (cand as usize) % cap;
            let entry = &guard.entries[idx];
            if entry.ticket != cand || entry.completed {
                cur = cand;
                continue;
            }
            let Some(ev) = entry.event.clone() else {
                cur = cand;
                continue;
            };
            if self.runtime.event_query(ev.handle)? {
                guard.entries[idx].completed = true;
                cur = cand;
            } else {
                break;
            }
        }
        guard.completed_ticket = cur;
        Ok(cur)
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
            let cap = guard.entries.len();
            for (ticket, _) in live_events {
                let idx = (ticket as usize) % cap;
                if guard.entries[idx].ticket == ticket {
                    guard.entries[idx].completed = true;
                }
            }
            guard.advance_completed_watermark();
        }
        Ok(())
    }

    #[must_use]
    pub fn latest_ticket(&self) -> u64 {
        self.inner.lock().next_ticket - 1
    }

    #[must_use]
    pub fn completed_ticket(&self) -> u64 {
        self.inner.lock().completed_ticket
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

        // Same-stream wait is a no-op; cross-stream wait emits 1 stream_wait_event.
        ring.wait_on_stream(copy_s, t1).unwrap();
        assert_eq!(gpu.stats().stream_waits, 0);
        ring.wait_on_stream(compute_s, t1).unwrap();
        assert_eq!(gpu.stats().stream_waits, 1);

        // Stamp 4 more tickets -> wraps ring capacity=4, forcing sync on oldest ticket t1.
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

        // Newer compute_stream ticket finishes first while older copy_stream DMA is still pending!
        gpu.stream_synchronize(compute_s).unwrap();
        assert!(ring.is_complete(t_compute).unwrap());
        assert_eq!(ring.completed_ticket(), 0);
        assert!(!ring.is_complete(t_copy).unwrap());

        // Once copy_stream completes, watermark advances contiguously through both tickets.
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

        // Active thread device is 0; stamping ring1 must switch to 1 and restore 0.
        let t1 = ring1.stamp(StreamHandle(101)).unwrap();
        assert_eq!(gpu.last_event_device(), 1);
        assert_eq!(gpu.get_device().unwrap(), 0);

        // Switch thread device to 2; re-recording ring1's wrapped events still uses device 1!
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
