//! Layer 1: Cross-ring DMA completion leases, stream-synchronize RAII guard,
//! and unwind-safe synchronous host-to-GPU batch copy helpers.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::Result;
use crate::gpu_ffi::{DeviceGuard, StreamHandle};
use crate::ticket_ring::TicketRing;

/// Shared GPU stream, ticket ring, and optional sync-failure signals threaded through all
/// main-thread transfer helpers.
#[derive(Clone, Copy)]
pub(super) struct TransferContext<'a> {
    pub(super) stream: StreamHandle,
    pub(super) ticket_ring: &'a Arc<TicketRing>,
    pub(super) synchronize_failed: Option<&'a AtomicBool>,
}

impl<'a> TransferContext<'a> {
    pub(super) const fn with_synchronize_failed(
        stream: StreamHandle,
        ticket_ring: &'a Arc<TicketRing>,
        synchronize_failed: Option<&'a AtomicBool>,
    ) -> Self {
        Self {
            stream,
            ticket_ring,
            synchronize_failed,
        }
    }

    pub(super) fn synchronize_guard(self) -> StreamSynchronizeGuard<'a> {
        StreamSynchronizeGuard::new(self.ticket_ring, self.stream, self.synchronize_failed, None)
    }
}

/// Source address for one synchronous host-to-GPU copy inside a single-stamp batch.
#[derive(Clone, Copy)]
pub(super) enum HostCopySource {
    /// Direct host pointer kept live by an `EntryReadLease`, `UnpublishedSpanGuard`, or
    /// `Arc<[u8]>` owned inside the batch's `owner`.
    Direct(*const u8),
    /// Byte offset inside the staging slice returned by `as_staging(&owner)` (keeps pointers
    /// strictly derived from `OwnedLeakGuard` under Miri Stacked Borrows).
    Staging(usize),
}

/// One synchronous host -> GPU copy descriptor targeting a validated GPU destination.
#[derive(Clone, Copy)]
pub(super) struct HostCopy {
    pub(super) source: HostCopySource,
    pub(super) destination_gpu_pointer: usize,
    pub(super) size_bytes: usize,
}

/// RAII guard that leaks `owner` via `on_leak` on `Err` or panic unwind whenever fallback stream
/// synchronization failed (`synchronize_failed == true`), upholding Tier-1 leak-over-UAF.
struct OwnedLeakGuard<'a, T, L: FnOnce(T)> {
    owner: Option<T>,
    synchronize_failed: &'a AtomicBool,
    on_leak: Option<L>,
}

impl<T, L: FnOnce(T)> OwnedLeakGuard<'_, T, L> {
    fn get(&self) -> &T {
        self.owner.as_ref().expect("owner alive until drop")
    }
}

impl<T, L: FnOnce(T)> Drop for OwnedLeakGuard<'_, T, L> {
    fn drop(&mut self) {
        if self.synchronize_failed.load(Ordering::Acquire)
            && let (Some(owner), Some(on_leak)) = (self.owner.take(), self.on_leak.take())
        {
            on_leak(owner);
        }
    }
}

/// Synchronously copy one or more host spans owned by `owner` to GPU destinations on
/// `context.stream` under ONE `DeviceGuard`, ONE `TicketRing::stamp`, and ONE `synchronize_host`.
///
/// Local LIFO drop order (`synchronize_guard` -> `_device_guard` -> `leak_guard`) guarantees
/// that on BOTH `Err` and panic unwind, fallback stream synchronization runs first; if it fails,
/// `on_leak(owner)` runs so active GPU DMA never UAFs any leased span, `Arc<[u8]>`, or staging
/// buffer inside `owner`.
///
/// # Safety
/// - Every `HostCopy` in `copies` must point to readable host memory live for the duration of
///   `owner` (`Staging(offset)` must satisfy `offset + size_bytes <= as_staging(&owner).len()`)
///   and a valid writable `destination_gpu_pointer` of at least `size_bytes` bytes on
///   `context.ticket_ring`'s bound GPU.
/// - `context.stream` must belong to `context.ticket_ring`'s GPU device.
pub(super) unsafe fn copy_h2d_host_copies_and_synchronize<T>(
    owner: T,
    as_staging: impl FnOnce(&T) -> &[u8],
    on_leak: impl FnOnce(T),
    copies: &[HostCopy],
    context: TransferContext<'_>,
) -> Result<u64> {
    if copies.is_empty() {
        return Ok(0);
    }
    let local_synchronize_failed = AtomicBool::new(false);
    let leak_guard = OwnedLeakGuard {
        owner: Some(owner),
        synchronize_failed: &local_synchronize_failed,
        on_leak: Some(on_leak),
    };
    let staging = as_staging(leak_guard.get());
    let runtime = context.ticket_ring.runtime();
    let _device_guard = DeviceGuard::enter(runtime.as_ref(), context.ticket_ring.device_id())?;
    let mut synchronize_guard = StreamSynchronizeGuard::new(
        context.ticket_ring,
        context.stream,
        context.synchronize_failed,
        Some(&local_synchronize_failed),
    );
    let mut copied = false;
    for &copy in copies {
        if copy.size_bytes == 0 {
            continue;
        }
        let source_pointer = match copy.source {
            HostCopySource::Direct(ptr) => ptr,
            HostCopySource::Staging(offset) => {
                debug_assert!(
                    offset
                        .checked_add(copy.size_bytes)
                        .is_some_and(|end| end <= staging.len())
                );
                // SAFETY: Caller guarantees `offset + copy.size_bytes <= staging.len()`.
                unsafe { staging.as_ptr().add(offset) }
            }
        };
        // SAFETY: `source_pointer` is backed by `leak_guard.owner` (which outlives
        // `synchronize_guard`) for `copy.size_bytes` bytes, and `destination_gpu_pointer` is a
        // valid writable GPU buffer on `context.ticket_ring`'s active device; LIFO drop
        // synchronizes `stream` (or leaks `owner`) before `owner` drops.
        unsafe {
            runtime.copy_h2d_async(
                copy.destination_gpu_pointer,
                source_pointer,
                copy.size_bytes,
                context.stream,
            )?;
        }
        synchronize_guard.arm();
        copied = true;
    }
    if !copied {
        return Ok(0);
    }
    let ticket = context.ticket_ring.stamp(context.stream)?;
    context.ticket_ring.synchronize_host(ticket)?;
    synchronize_guard.disarm();
    Ok(ticket)
}

/// Completion lease binding an async H2D transfer on `(ring, stream)` to a ticket.
#[derive(Clone)]
pub(super) struct TicketLease {
    ring: Arc<TicketRing>,
    stream: StreamHandle,
    ticket: u64,
}

impl TicketLease {
    pub(super) fn new(ring: &Arc<TicketRing>, stream: StreamHandle, ticket: u64) -> Self {
        Self {
            ring: Arc::clone(ring),
            stream,
            ticket,
        }
    }

    pub(super) fn matches(&self, ring: &Arc<TicketRing>, stream: StreamHandle) -> bool {
        Arc::ptr_eq(&self.ring, ring) && self.stream == stream
    }

    pub(super) fn device_id(&self) -> i32 {
        self.ring.device_id()
    }

    pub(super) fn extend_ticket(&mut self, ticket: u64) {
        self.ticket = self.ticket.max(ticket);
    }

    pub(super) fn is_complete(&self) -> Result<bool> {
        self.ring.is_complete(self.ticket)
    }

    /// Pure atomic completion check with zero GPU API calls (safe in `MailboxStager` workers).
    pub(super) fn is_known_complete(&self) -> bool {
        self.ring.is_known_complete(self.ticket)
    }

    pub(super) fn synchronize_host(&self) -> Result<()> {
        self.ring.synchronize_host(self.ticket)
    }
}

/// RAII guard that synchronizes `stream` under `DeviceGuard` on `Err` or panic
/// unwind whenever `armed` is true.
pub(super) struct StreamSynchronizeGuard<'a> {
    tickets: &'a TicketRing,
    stream: StreamHandle,
    armed: bool,
    synchronize_failed: Option<&'a AtomicBool>,
    local_synchronize_failed: Option<&'a AtomicBool>,
}

impl<'a> StreamSynchronizeGuard<'a> {
    pub(super) fn new(
        tickets: &'a TicketRing,
        stream: StreamHandle,
        synchronize_failed: Option<&'a AtomicBool>,
        local_synchronize_failed: Option<&'a AtomicBool>,
    ) -> Self {
        Self {
            tickets,
            stream,
            armed: false,
            synchronize_failed,
            local_synchronize_failed,
        }
    }

    pub(super) fn arm(&mut self) {
        self.armed = true;
    }

    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }

    /// Synchronize `stream` if armed, disarming afterwards. Returns `false` only when `armed`
    /// was true and fallback stream synchronization failed.
    pub(super) fn synchronize_if_armed(&mut self) -> bool {
        if !self.armed {
            return true;
        }
        self.armed = false;
        let runtime = self.tickets.runtime();
        let ok = DeviceGuard::enter(runtime.as_ref(), self.tickets.device_id())
            .and_then(|_device_guard| runtime.synchronize_stream(self.stream))
            .is_ok();
        if !ok {
            if let Some(flag) = self.synchronize_failed {
                flag.store(true, Ordering::Release);
            }
            if let Some(flag) = self.local_synchronize_failed {
                flag.store(true, Ordering::Release);
            }
        }
        ok
    }
}

impl Drop for StreamSynchronizeGuard<'_> {
    fn drop(&mut self) {
        let _ = self.synchronize_if_armed();
    }
}
