//! Layer 1: Cross-ring DMA completion leases, stream-sync RAII guard,
//! safe H2D helpers, and the sticky pre-pinned circular `BounceRing`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;

use super::slab_arena::SPAN_ALIGNMENT;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime, StreamHandle};
use crate::host_memory::AlignedRegion;
use crate::ticket_ring::TicketRing;

/// Enqueue an async H2D copy and stamp a completion ticket under the ring's
/// `DeviceGuard`. If stamping fails or unwinds after the copy was already enqueued,
/// `StreamSyncGuard` synchronizes `stream` before returning so `src_host` is never UAF'd.
///
/// # Safety
/// - `dst_gpu` must be a valid writable device buffer of at least `nbytes` bytes
///   on `ticket_ring`'s bound GPU (or active GPU when `device_id` is `None`).
/// - `src_host` must be readable for `nbytes` bytes and remain live and
///   immutable until the returned ticket completes on `ticket_ring` (or until
///   this function returns `Err` / unwinds, in which case `stream` has been synchronized).
/// - `stream` must belong to `ticket_ring`'s GPU device.
pub(super) unsafe fn h2d_and_stamp(
    dst_gpu: usize,
    src_host: *const u8,
    nbytes: usize,
    stream: StreamHandle,
    ticket_ring: &Arc<TicketRing>,
) -> Result<u64> {
    let runtime = ticket_ring.runtime();
    let _dev = DeviceGuard::enter_optional(runtime.as_ref(), ticket_ring.device_id())?;
    let mut sync_guard = StreamSyncGuard::new(ticket_ring, stream);
    // SAFETY: Caller guarantees `dst_gpu` and `src_host` are valid for `nbytes`
    // bytes on `ticket_ring`'s device, `DeviceGuard` activated that device, and
    // either the returned ticket or `sync_guard`'s `stream_synchronize` bounds
    // the asynchronous read lifetime of `src_host`.
    unsafe {
        runtime.memcpy_h2d_async(dst_gpu, src_host, nbytes, stream)?;
    }
    sync_guard.arm();
    let ticket = ticket_ring.stamp(stream)?;
    sync_guard.disarm();
    Ok(ticket)
}

/// Synchronously copy a pageable host slice to `dst_gpu` on `stream`, ensuring
/// the GPU has finished reading `src` before returning or unwinding even if event
/// sync fails.
///
/// # Safety
/// - `dst_gpu` must be a valid writable device buffer of at least `src.len()`
///   bytes on `ticket_ring`'s bound GPU (or active GPU when `device_id` is `None`).
/// - `stream` must belong to `ticket_ring`'s GPU device.
pub(super) unsafe fn h2d_pageable_and_sync(
    dst_gpu: usize,
    src: &[u8],
    stream: StreamHandle,
    ticket_ring: &Arc<TicketRing>,
) -> Result<u64> {
    let mut sync_guard = StreamSyncGuard::new(ticket_ring, stream);
    // SAFETY: `src` is a live readable slice for `src.len()` bytes, `dst_gpu` is
    // valid per caller precondition, and `sync_host` / `sync_guard` below guarantees
    // the GPU finishes reading `src` before this function returns or unwinds.
    let ticket = unsafe { h2d_and_stamp(dst_gpu, src.as_ptr(), src.len(), stream, ticket_ring)? };
    sync_guard.arm();
    ticket_ring.sync_host(ticket)?;
    sync_guard.disarm();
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
        self.ring.id() == ring.id() && self.stream == stream
    }

    pub(super) fn extend_ticket(&mut self, ticket: u64) {
        self.ticket = self.ticket.max(ticket);
    }

    pub(super) fn is_complete(&self) -> Result<bool> {
        self.ring.is_complete(self.ticket)
    }

    pub(super) fn sync_host(&self) -> Result<()> {
        self.ring.sync_host(self.ticket)
    }
}

/// RAII guard that synchronizes `stream` under `DeviceGuard` on `Err` or panic
/// unwind whenever `armed` is true.
pub(super) struct StreamSyncGuard<'a> {
    tickets: &'a TicketRing,
    stream: StreamHandle,
    armed: bool,
}

impl<'a> StreamSyncGuard<'a> {
    pub(super) fn new(tickets: &'a TicketRing, stream: StreamHandle) -> Self {
        Self {
            tickets,
            stream,
            armed: false,
        }
    }

    pub(super) fn arm(&mut self) {
        self.armed = true;
    }

    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamSyncGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let rt = self.tickets.runtime();
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id()).ok();
            let _ = rt.stream_synchronize(self.stream);
        }
    }
}

/// Sticky pre-pinned circular bounce buffer for pipelined disk/pageable -> GPU H2D.
pub(super) struct BounceRing {
    region: AlignedRegion,
    slot_bytes: usize,
    slots: Vec<Mutex<Option<TicketLease>>>,
    cursor: AtomicUsize,
}

impl BounceRing {
    pub(super) fn new(
        num_slots: usize,
        slot_bytes: usize,
        runtime: Arc<dyn GpuRuntime>,
    ) -> Result<Option<Self>> {
        if num_slots == 0 || slot_bytes == 0 {
            return Ok(None);
        }
        let aligned_slot = slot_bytes
            .checked_add(SPAN_ALIGNMENT - 1)
            .map(|n| n & !(SPAN_ALIGNMENT - 1))
            .ok_or_else(|| LoaderError::InvalidArgument("bounce_slot_bytes overflowed".into()))?;
        let total_bytes = aligned_slot
            .checked_mul(num_slots)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| {
                LoaderError::InvalidArgument(
                    "bounce_slots * bounce_slot_bytes exceeds isize::MAX".into(),
                )
            })?;
        let region = match AlignedRegion::allocate_pinned(total_bytes, runtime) {
            Ok(r) => r,
            Err(_) => return Ok(None),
        };
        let slots = (0..num_slots).map(|_| Mutex::new(None)).collect();
        Ok(Some(Self {
            region,
            slot_bytes: aligned_slot,
            slots,
            cursor: AtomicUsize::new(0),
        }))
    }

    pub(super) const fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub(super) fn bytes(&self) -> usize {
        self.region.len()
    }

    pub(super) fn is_idle(&self) -> Result<bool> {
        let mut all_idle = true;
        for slot_mtx in &self.slots {
            let Some(mut slot) = slot_mtx.try_lock() else {
                return Ok(false);
            };
            if let Some(lease) = slot.as_ref() {
                if lease.is_complete()? {
                    *slot = None;
                } else {
                    all_idle = false;
                }
            }
        }
        Ok(all_idle)
    }

    /// Acquire the next bounce slot, fill `chunk_len <= slot_bytes` bytes via `fill_chunk`,
    /// launch one async H2D to `dst_gpu`, and attach its `TicketLease` to the slot.
    ///
    /// # Safety
    /// `[dst_gpu .. dst_gpu + chunk_len)` must be a valid writable GPU allocation on
    /// `ticket_ring`'s bound device until the returned ticket completes.
    pub(super) unsafe fn stream_chunk<F>(
        &self,
        chunk_len: usize,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        fill_chunk: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut [u8]) -> Result<()>,
    {
        if chunk_len > self.slot_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce chunk {chunk_len}B exceeds slot_bytes {}B",
                self.slot_bytes
            )));
        }
        let slot_idx = self.cursor.fetch_add(1, Ordering::Relaxed) % self.slots.len();
        let mut slot = self.slots[slot_idx].lock();
        if let Some(prev_lease) = slot.as_ref() {
            prev_lease.sync_host()?;
            *slot = None;
        }
        let offset = slot_idx * self.slot_bytes;
        if offset
            .checked_add(chunk_len)
            .is_none_or(|e| e > self.region.len())
        {
            return Err(LoaderError::State(format!(
                "bounce slot range [{offset}..+{chunk_len}) exceeds region {}B",
                self.region.len()
            )));
        }
        // SAFETY: `self.slots[slot_idx]` exclusively guards this disjoint
        // bounce slot, `offset + chunk_len <= self.region.len()`, and any
        // previous DMA lease on it has completed above.
        let (ptr, buf) = unsafe {
            let ptr = self.region.as_ptr().add(offset).cast_mut();
            let buf = std::slice::from_raw_parts_mut(ptr, chunk_len);
            (ptr, buf)
        };
        fill_chunk(buf)?;

        // SAFETY: `ptr` points into this pinned bounce slot for `chunk_len`
        // bytes; `*slot` records the returned `TicketLease` so the slot is
        // neither reused nor dropped until the DMA completes, and `dst_gpu`
        // is valid for `chunk_len` bytes per caller contract.
        let ticket = unsafe { h2d_and_stamp(dst_gpu, ptr, chunk_len, stream, ticket_ring)? };
        *slot = Some(TicketLease::new(ticket_ring, stream, ticket));
        Ok(ticket)
    }

    /// Stream `total_len` bytes to `dst_gpu` in `<= slot_bytes` chunks using
    /// per-slot locks completely outside `HostStore.cache`.
    ///
    /// # Safety
    /// `[dst_gpu .. dst_gpu + total_len)` must be a valid writable GPU allocation on
    /// `ticket_ring`'s bound device until the returned ticket completes.
    pub(super) unsafe fn stream_all<F>(
        &self,
        total_len: usize,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        mut fill_chunk: F,
    ) -> Result<u64>
    where
        F: FnMut(usize, &mut [u8]) -> Result<()>,
    {
        let mut sync_guard = StreamSyncGuard::new(ticket_ring, stream);
        let mut pos = 0usize;
        let mut last_ticket = 0u64;
        while pos < total_len {
            let chunk_len = (total_len - pos).min(self.slot_bytes);
            // SAFETY: `[dst_gpu + pos .. dst_gpu + pos + chunk_len)` lies inside
            // caller's verified `[dst_gpu .. dst_gpu + total_len)` GPU buffer.
            last_ticket = unsafe {
                self.stream_chunk(chunk_len, dst_gpu + pos, stream, ticket_ring, |buf| {
                    fill_chunk(pos, buf)
                })?
            };
            sync_guard.arm();
            pos += chunk_len;
        }
        sync_guard.disarm();
        Ok(last_ticket)
    }
}

impl Drop for BounceRing {
    fn drop(&mut self) {
        for slot_mtx in &mut self.slots {
            if let Some(lease) = slot_mtx.get_mut().take() {
                let _ = lease.sync_host();
            }
        }
    }
}
