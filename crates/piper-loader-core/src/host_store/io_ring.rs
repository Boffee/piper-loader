//! Layer 1: Cross-ring DMA completion leases, stream-sync RAII guard,
//! safe H2D helpers, and the sticky pre-pinned circular `IoBufferRing`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime, PinnedHostRegion, StreamHandle};
use crate::host_memory::SPAN_ALIGNMENT;
use crate::ticket_ring::TicketRing;

/// Shared GPU stream, ticket ring, and optional cancellation/sync-failure signals threaded
/// through all transfer helpers.
#[derive(Clone, Copy)]
pub(super) struct TransferContext<'a> {
    pub(super) stream: StreamHandle,
    pub(super) ticket_ring: &'a Arc<TicketRing>,
    pub(super) cancel: Option<&'a AtomicBool>,
    pub(super) synchronize_failed: Option<&'a AtomicBool>,
}

impl<'a> TransferContext<'a> {
    pub(super) const fn new(stream: StreamHandle, ticket_ring: &'a Arc<TicketRing>) -> Self {
        Self {
            stream,
            ticket_ring,
            cancel: None,
            synchronize_failed: None,
        }
    }

    #[inline]
    pub(super) fn require_active(self) -> Result<()> {
        if self.cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(LoaderError::State("transfer cancelled".into()));
        }
        Ok(())
    }

    pub(super) fn synchronize_guard(self) -> StreamSynchronizeGuard<'a> {
        StreamSynchronizeGuard::new(self.ticket_ring, self.stream, self.synchronize_failed)
    }
}

/// One sub-range copy from a staged bounce or pageable host buffer to a GPU destination.
#[derive(Clone, Copy)]
pub(super) struct BounceCopy {
    pub(super) bounce_offset: usize,
    pub(super) destination_gpu_pointer: usize,
    pub(super) size_bytes: usize,
}

/// Enqueue one or more async H2D copies from `source_base` and stamp one completion ticket
/// under the ring's `DeviceGuard`. If any copy or stamp fails or unwinds after a copy was
/// enqueued, `StreamSynchronizeGuard` synchronizes `stream` before returning so `source_base`
/// is never UAF'd; sets `*sync_failed = true` if that fallback stream synchronization fails.
///
/// # Safety
/// - Every `BounceCopy` in `copies` must have `bounce_offset + size_bytes` within `source_base`
///   and `destination_gpu_pointer` valid and writable for `size_bytes` bytes on
///   `context.ticket_ring`'s bound GPU until the returned ticket completes (or until `Err` /
///   unwind synchronizes `context.stream`).
/// - `source_base` must remain live and immutable for the same lifetime.
/// - `context.stream` must belong to `context.ticket_ring`'s GPU device.
unsafe fn copy_h2d_batch_and_stamp(
    source_base: *const u8,
    copies: &[BounceCopy],
    context: TransferContext<'_>,
    sync_failed: &mut bool,
) -> Result<u64> {
    if copies.is_empty() {
        return Ok(0);
    }
    let runtime = context.ticket_ring.runtime();
    let _device_guard = DeviceGuard::enter(runtime.as_ref(), context.ticket_ring.device_id())?;
    let mut synchronize_guard = context.synchronize_guard();
    let result = (|| -> Result<u64> {
        let mut copied = false;
        for copy in copies {
            if copy.size_bytes == 0 {
                continue;
            }
            // SAFETY: Caller guarantees `source_base.add(copy.bounce_offset)` and
            // `copy.destination_gpu_pointer` are valid for `copy.size_bytes` bytes on
            // `context.ticket_ring`'s active device, and either the returned ticket or
            // `synchronize_guard` bounds the asynchronous read lifetime of `source_base`.
            unsafe {
                runtime.copy_h2d_async(
                    copy.destination_gpu_pointer,
                    source_base.add(copy.bounce_offset),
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
        context.ticket_ring.stamp(context.stream)
    })();
    match result {
        Ok(ticket) => {
            synchronize_guard.disarm();
            Ok(ticket)
        }
        Err(error) => {
            if !synchronize_guard.synchronize_if_armed() {
                *sync_failed = true;
            }
            Err(error)
        }
    }
}

/// Synchronously copy one or more slices of a pageable host buffer to GPU destinations on
/// `context.stream`, ensuring the GPU finishes reading `source` before returning or unwinding
/// even if event sync fails. Sets `*sync_failed = true` if fallback stream synchronization fails
/// so callers can leak `source` rather than UAFing active DMA.
///
/// # Safety
/// - Every `BounceCopy` in `copies` must have `bounce_offset + size_bytes <= source.len()` and
///   a valid writable `destination_gpu_pointer` of at least `size_bytes` bytes on
///   `context.ticket_ring`'s bound GPU.
/// - `context.stream` must belong to `context.ticket_ring`'s GPU device.
pub(super) unsafe fn copy_h2d_pageable_batch_and_synchronize(
    source: &[u8],
    copies: &[BounceCopy],
    context: TransferContext<'_>,
    sync_failed: &mut bool,
) -> Result<u64> {
    let mut synchronize_guard = context.synchronize_guard();
    // SAFETY: `source` is a live readable slice, each `copy` is validated in-bounds by caller,
    // and `synchronize_host` / `synchronize_guard` guarantees GPU completion before returning.
    let ticket =
        unsafe { copy_h2d_batch_and_stamp(source.as_ptr(), copies, context, sync_failed)? };
    if ticket == 0 {
        return Ok(0);
    }
    synchronize_guard.arm();
    if let Err(error) = context.ticket_ring.synchronize_host(ticket) {
        if !synchronize_guard.synchronize_if_armed() {
            *sync_failed = true;
        }
        return Err(error);
    }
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
}

impl<'a> StreamSynchronizeGuard<'a> {
    pub(super) fn new(
        tickets: &'a TicketRing,
        stream: StreamHandle,
        synchronize_failed: Option<&'a AtomicBool>,
    ) -> Self {
        Self {
            tickets,
            stream,
            armed: false,
            synchronize_failed,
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
        if !ok && let Some(flag) = self.synchronize_failed {
            flag.store(true, Ordering::Release);
        }
        ok
    }
}

impl Drop for StreamSynchronizeGuard<'_> {
    fn drop(&mut self) {
        let _ = self.synchronize_if_armed();
    }
}

enum BounceSlot {
    Idle,
    InFlight(TicketLease),
    SyncFailed,
}

/// Sticky pre-pinned circular I/O staging buffer ring for pipelined disk/pageable -> GPU H2D.
pub(super) struct IoBufferRing {
    region: Option<PinnedHostRegion>,
    buffer_bytes: usize,
    buffers: Vec<Mutex<BounceSlot>>,
    cursor: AtomicUsize,
}

impl IoBufferRing {
    pub(super) fn new(
        num_buffers: usize,
        buffer_bytes: usize,
        runtime: Arc<dyn GpuRuntime>,
    ) -> Result<Option<Self>> {
        if num_buffers == 0 || buffer_bytes == 0 {
            return Ok(None);
        }
        let aligned_buffer = buffer_bytes
            .checked_add(SPAN_ALIGNMENT - 1)
            .map(|value| value & !(SPAN_ALIGNMENT - 1))
            .ok_or_else(|| LoaderError::InvalidArgument("io_buffer_bytes overflowed".into()))?;
        let total_bytes = aligned_buffer
            .checked_mul(num_buffers)
            .filter(|&size| size <= isize::MAX as usize)
            .ok_or_else(|| {
                LoaderError::InvalidArgument(
                    "num_io_buffers * io_buffer_bytes exceeds isize::MAX".into(),
                )
            })?;
        let region = match runtime.allocate_pinned_host(total_bytes) {
            Ok(region) => region,
            Err(_) => return Ok(None),
        };
        let buffers = (0..num_buffers)
            .map(|_| Mutex::new(BounceSlot::Idle))
            .collect();
        Ok(Some(Self {
            region: Some(region),
            buffer_bytes: aligned_buffer,
            buffers,
            cursor: AtomicUsize::new(0),
        }))
    }

    pub(super) const fn buffer_bytes(&self) -> usize {
        self.buffer_bytes
    }

    pub(super) fn total_bytes(&self) -> usize {
        self.region.as_ref().map_or(0, PinnedHostRegion::size_bytes)
    }

    pub(super) fn is_idle(&self) -> Result<bool> {
        let mut all_idle = true;
        for buffer_mutex in &self.buffers {
            let Some(mut slot) = buffer_mutex.try_lock() else {
                return Ok(false);
            };
            match &*slot {
                BounceSlot::Idle => {}
                BounceSlot::InFlight(lease) => {
                    if lease.is_complete()? {
                        *slot = BounceSlot::Idle;
                    } else {
                        all_idle = false;
                    }
                }
                BounceSlot::SyncFailed => all_idle = false,
            }
        }
        Ok(all_idle)
    }

    /// Acquire the next I/O buffer, fill `segment_bytes <= buffer_bytes` bytes via `fill_segment`,
    /// launch all async H2D `copies` from that buffer under one `TicketRing::stamp`, and attach
    /// the resulting `TicketLease` to the buffer slot.
    ///
    /// # Safety
    /// Every `BounceCopy` in `copies` must have `bounce_offset + size_bytes <= segment_bytes` and
    /// target a valid writable GPU allocation on `context.ticket_ring`'s bound device until the
    /// returned ticket completes.
    pub(super) unsafe fn stream_segment_copies<F>(
        &self,
        segment_bytes: usize,
        copies: &[BounceCopy],
        context: TransferContext<'_>,
        fill_segment: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut [u8]) -> Result<()>,
    {
        if segment_bytes > self.buffer_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "I/O staging segment {segment_bytes}B exceeds io_buffer_bytes {}B",
                self.buffer_bytes
            )));
        }
        context.require_active()?;
        let region = self
            .region
            .as_ref()
            .ok_or_else(|| LoaderError::State("I/O bounce ring is closed".into()))?;
        let buffer_index = self.cursor.fetch_add(1, Ordering::Relaxed) % self.buffers.len();
        let mut slot = self.buffers[buffer_index].lock();
        match &*slot {
            BounceSlot::Idle => {}
            BounceSlot::InFlight(previous_lease) => {
                previous_lease.synchronize_host()?;
                *slot = BounceSlot::Idle;
            }
            BounceSlot::SyncFailed => {
                return Err(LoaderError::State(
                    "I/O bounce buffer unavailable after stream synchronize failure".into(),
                ));
            }
        }
        context.require_active()?;
        let offset = buffer_index * self.buffer_bytes;
        if offset
            .checked_add(segment_bytes)
            .is_none_or(|end| end > region.size_bytes())
        {
            return Err(LoaderError::State(format!(
                "I/O buffer range [{offset}..+{segment_bytes}) exceeds region {}B",
                region.size_bytes()
            )));
        }
        // SAFETY: `self.buffers[buffer_index]` exclusively guards this disjoint
        // I/O buffer, `offset + segment_bytes <= region.size_bytes()`, and any
        // previous DMA lease on it has completed above.
        let (pointer, buffer) = unsafe {
            let pointer = region.get_pointer().add(offset).cast_mut();
            let buffer = std::slice::from_raw_parts_mut(pointer, segment_bytes);
            (pointer, buffer)
        };
        fill_segment(buffer)?;
        context.require_active()?;

        // Pre-mark `SyncFailed` across `copy_h2d_batch_and_stamp` so even a panic unwind after a
        // failed stream sync cannot expose an active DMA bounce slot for reuse.
        let mut sync_failed = false;
        *slot = BounceSlot::SyncFailed;
        // SAFETY: `pointer` points into this pinned I/O buffer for `segment_bytes` bytes;
        // `*slot` retains the returned `TicketLease` (or stays `SyncFailed` on failed stream sync)
        // so the buffer is never reused or freed while DMA may be in flight.
        let result =
            unsafe { copy_h2d_batch_and_stamp(pointer, copies, context, &mut sync_failed) };
        match result {
            Ok(ticket) => {
                *slot = if ticket != 0 {
                    BounceSlot::InFlight(TicketLease::new(
                        context.ticket_ring,
                        context.stream,
                        ticket,
                    ))
                } else {
                    BounceSlot::Idle
                };
                Ok(ticket)
            }
            Err(error) => {
                if !sync_failed {
                    *slot = BounceSlot::Idle;
                }
                Err(error)
            }
        }
    }
}

impl Drop for IoBufferRing {
    fn drop(&mut self) {
        let mut all_quiescent = true;
        for buffer_mutex in &mut self.buffers {
            match std::mem::replace(buffer_mutex.get_mut(), BounceSlot::Idle) {
                BounceSlot::Idle => {}
                BounceSlot::InFlight(lease) => {
                    if lease.synchronize_host().is_err() {
                        all_quiescent = false;
                    }
                }
                BounceSlot::SyncFailed => all_quiescent = false,
            }
        }
        if !all_quiescent {
            // Tier-1 leak-over-UAF: keep pinned bounce region alive if DMA quiescence failed.
            std::mem::forget(self.region.take());
        }
    }
}
