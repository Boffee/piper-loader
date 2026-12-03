use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{EventHandle, GpuRuntime, StreamHandle};

/// Default number of reusable GPU events in a `TicketRing`.
pub const DEFAULT_RING_CAPACITY: usize = 256;

struct RingEntry {
    event: Option<EventHandle>,
    ticket: u64,
    stream: StreamHandle,
}

struct RingInner {
    entries: Vec<RingEntry>,
    next_ticket: u64,
    completed_ticket: u64,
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
pub struct TicketRing {
    runtime: Arc<dyn GpuRuntime>,
    inner: Mutex<RingInner>,
}

impl TicketRing {
    pub fn new(runtime: Arc<dyn GpuRuntime>, capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(LoaderError::InvalidArgument(
                "TicketRing capacity must be > 0".into(),
            ));
        }
        let mut entries = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            entries.push(RingEntry {
                event: None,
                ticket: 0,
                stream: StreamHandle(0),
            });
        }
        Ok(Self {
            runtime,
            inner: Mutex::new(RingInner {
                entries,
                next_ticket: 1,
                completed_ticket: 0,
            }),
        })
    }

    #[must_use]
    pub fn runtime(&self) -> &Arc<dyn GpuRuntime> {
        &self.runtime
    }

    /// Record a GPU event on `stream` and return its monotonic ticket number.
    pub fn stamp(&self, stream: StreamHandle) -> Result<u64> {
        let mut guard = self.inner.lock();
        let cap = guard.entries.len();
        let ticket = guard.next_ticket;
        let idx = (ticket as usize) % cap;

        // If this ring slot still holds an older uncompleted ticket, drain it first.
        let prev_ticket = guard.entries[idx].ticket;
        if prev_ticket > guard.completed_ticket
            && let Some(ev) = guard.entries[idx].event
        {
            if !self.runtime.event_query(ev)? {
                self.runtime.event_synchronize(ev)?;
            }
            if prev_ticket > guard.completed_ticket {
                guard.completed_ticket = prev_ticket;
            }
        }

        let event = match guard.entries[idx].event {
            Some(ev) => ev,
            None => {
                let ev = self.runtime.event_create_disable_timing()?;
                guard.entries[idx].event = Some(ev);
                ev
            }
        };

        self.runtime.event_record(event, stream)?;
        guard.entries[idx].ticket = ticket;
        guard.entries[idx].stream = stream;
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
        if entry.ticket != ticket {
            // Overwritten on ring wraparound => guaranteed already synchronized.
            return Ok(());
        }
        if entry.stream == stream {
            return Ok(());
        }
        if let Some(ev) = entry.event {
            if self.runtime.event_query(ev)? {
                if ticket > guard.completed_ticket {
                    guard.completed_ticket = ticket;
                }
                return Ok(());
            }
            self.runtime.stream_wait_event(stream, ev)?;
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
            if entry.ticket != ticket {
                return Ok(());
            }
            entry.event
        };
        if let Some(ev) = ev_to_sync {
            if !self.runtime.event_query(ev)? {
                self.runtime.event_synchronize(ev)?;
            }
            let mut guard = self.inner.lock();
            if ticket > guard.completed_ticket {
                guard.completed_ticket = ticket;
            }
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
        let entry = &guard.entries[(ticket as usize) % cap];
        if entry.ticket != ticket {
            return Ok(true);
        }
        let Some(ev) = entry.event else {
            return Ok(true);
        };
        if self.runtime.event_query(ev)? {
            if ticket > guard.completed_ticket {
                guard.completed_ticket = ticket;
            }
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
        while cur < latest {
            let cand = cur + 1;
            let entry = &guard.entries[(cand as usize) % cap];
            if entry.ticket != cand {
                cur = cand;
                continue;
            }
            let Some(ev) = entry.event else {
                cur = cand;
                continue;
            };
            if self.runtime.event_query(ev)? {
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
        let latest = {
            let guard = self.inner.lock();
            guard.next_ticket - 1
        };
        if latest == 0 {
            return Ok(());
        }
        // Synchronize every still-live event in the ring (streams may complete out of order).
        let live_events: Vec<EventHandle> = {
            let guard = self.inner.lock();
            guard
                .entries
                .iter()
                .filter(|e| e.ticket > guard.completed_ticket)
                .filter_map(|e| e.event)
                .collect()
        };
        for ev in live_events {
            if !self.runtime.event_query(ev)? {
                self.runtime.event_synchronize(ev)?;
            }
        }
        let mut guard = self.inner.lock();
        if latest > guard.completed_ticket {
            guard.completed_ticket = latest;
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

impl Drop for TicketRing {
    fn drop(&mut self) {
        let guard = self.inner.get_mut();
        for entry in &mut guard.entries {
            if let Some(ev) = entry.event.take() {
                let _ = self.runtime.event_destroy(ev);
            }
        }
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
}
