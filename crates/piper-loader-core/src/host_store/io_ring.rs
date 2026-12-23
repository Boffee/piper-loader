//! Layer 1: Cross-ring DMA completion leases, stream-sync RAII guard,
//! safe H2D helpers, and the sticky pre-pinned circular `IoBufferRing`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime, StreamHandle};
use crate::host_memory::{AlignedRegion, SPAN_ALIGNMENT};
use crate::ticket_ring::TicketRing;

/// Enqueue an async H2D copy and stamp a completion ticket under the ring's
/// `DeviceGuard`. If stamping fails or unwinds after the copy was already enqueued,
/// `StreamSynchronizeGuard` synchronizes `stream` before returning so `source_host` is never UAF'd.
///
/// # Safety
/// - `destination_gpu_pointer` must be a valid writable device buffer of at least `size_bytes`
///   bytes on `ticket_ring`'s bound GPU.
/// - `source_host` must be readable for `size_bytes` bytes and remain live and
///   immutable until the returned ticket completes on `ticket_ring` (or until
///   this function returns `Err` / unwinds, in which case `stream` has been synchronized).
/// - `stream` must belong to `ticket_ring`'s GPU device.
unsafe fn copy_h2d_and_stamp(
    destination_gpu_pointer: usize,
    source_host: *const u8,
    size_bytes: usize,
    stream: StreamHandle,
    ticket_ring: &Arc<TicketRing>,
) -> Result<u64> {
    let runtime = ticket_ring.runtime();
    let _device_guard = DeviceGuard::enter(runtime.as_ref(), ticket_ring.device_id())?;
    let mut synchronize_guard = StreamSynchronizeGuard::new(ticket_ring, stream);
    // SAFETY: Caller guarantees `destination_gpu_pointer` and `source_host` are valid for
    // `size_bytes` bytes on `ticket_ring`'s device, `DeviceGuard` activated that device, and
    // either the returned ticket or `synchronize_guard`'s `synchronize_stream` bounds
    // the asynchronous read lifetime of `source_host`.
    unsafe {
        runtime.copy_h2d_async(destination_gpu_pointer, source_host, size_bytes, stream)?;
    }
    synchronize_guard.arm();
    let ticket = ticket_ring.stamp(stream)?;
    synchronize_guard.disarm();
    Ok(ticket)
}

/// Synchronously copy a pageable host slice to `destination_gpu_pointer` on `stream`, ensuring
/// the GPU has finished reading `source` before returning or unwinding even if event
/// sync fails.
///
/// # Safety
/// - `destination_gpu_pointer` must be a valid writable device buffer of at least `source.len()`
///   bytes on `ticket_ring`'s bound GPU.
/// - `stream` must belong to `ticket_ring`'s GPU device.
pub(super) unsafe fn copy_h2d_pageable_and_synchronize(
    destination_gpu_pointer: usize,
    source: &[u8],
    stream: StreamHandle,
    ticket_ring: &Arc<TicketRing>,
) -> Result<u64> {
    let mut synchronize_guard = StreamSynchronizeGuard::new(ticket_ring, stream);
    // SAFETY: `source` is a live readable slice for `source.len()` bytes, `destination_gpu_pointer`
    // is valid per caller precondition, and `synchronize_host` / `synchronize_guard` below
    // guarantees the GPU finishes reading `source` before this function returns or unwinds.
    let ticket = unsafe {
        copy_h2d_and_stamp(
            destination_gpu_pointer,
            source.as_ptr(),
            source.len(),
            stream,
            ticket_ring,
        )?
    };
    synchronize_guard.arm();
    ticket_ring.synchronize_host(ticket)?;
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
}

impl<'a> StreamSynchronizeGuard<'a> {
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

impl Drop for StreamSynchronizeGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let runtime = self.tickets.runtime();
            let _device_guard = DeviceGuard::enter(runtime.as_ref(), self.tickets.device_id()).ok();
            let _ = runtime.synchronize_stream(self.stream);
        }
    }
}

/// Sticky pre-pinned circular I/O staging buffer ring for pipelined disk/pageable -> GPU H2D.
pub(super) struct IoBufferRing {
    region: AlignedRegion,
    buffer_bytes: usize,
    buffers: Vec<Mutex<Option<TicketLease>>>,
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
        let region = match AlignedRegion::allocate_pinned(total_bytes, runtime) {
            Ok(region) => region,
            Err(_) => return Ok(None),
        };
        let buffers = (0..num_buffers).map(|_| Mutex::new(None)).collect();
        Ok(Some(Self {
            region,
            buffer_bytes: aligned_buffer,
            buffers,
            cursor: AtomicUsize::new(0),
        }))
    }

    pub(super) const fn buffer_bytes(&self) -> usize {
        self.buffer_bytes
    }

    pub(super) fn total_bytes(&self) -> usize {
        self.region.size_bytes()
    }

    pub(super) fn is_idle(&self) -> Result<bool> {
        let mut all_idle = true;
        for buffer_mutex in &self.buffers {
            let Some(mut buffer_lease) = buffer_mutex.try_lock() else {
                return Ok(false);
            };
            if let Some(lease) = buffer_lease.as_ref() {
                if lease.is_complete()? {
                    *buffer_lease = None;
                } else {
                    all_idle = false;
                }
            }
        }
        Ok(all_idle)
    }

    /// Acquire the next I/O buffer, fill `segment_bytes <= buffer_bytes` bytes via `fill_segment`,
    /// launch one async H2D to `destination_gpu_pointer`, and attach its `TicketLease` to the
    /// buffer.
    ///
    /// # Safety
    /// `[destination_gpu_pointer .. destination_gpu_pointer + segment_bytes)` must be a valid
    /// writable GPU allocation on `ticket_ring`'s bound device until the returned ticket completes.
    pub(super) unsafe fn stream_segment<F>(
        &self,
        segment_bytes: usize,
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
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
        let buffer_index = self.cursor.fetch_add(1, Ordering::Relaxed) % self.buffers.len();
        let mut buffer_lease = self.buffers[buffer_index].lock();
        if let Some(previous_lease) = buffer_lease.as_ref() {
            previous_lease.synchronize_host()?;
            *buffer_lease = None;
        }
        let offset = buffer_index * self.buffer_bytes;
        if offset
            .checked_add(segment_bytes)
            .is_none_or(|end| end > self.region.size_bytes())
        {
            return Err(LoaderError::State(format!(
                "I/O buffer range [{offset}..+{segment_bytes}) exceeds region {}B",
                self.region.size_bytes()
            )));
        }
        // SAFETY: `self.buffers[buffer_index]` exclusively guards this disjoint
        // I/O buffer, `offset + segment_bytes <= self.region.size_bytes()`, and any
        // previous DMA lease on it has completed above.
        let (pointer, buffer) = unsafe {
            let pointer = self.region.as_pointer().add(offset).cast_mut();
            let buffer = std::slice::from_raw_parts_mut(pointer, segment_bytes);
            (pointer, buffer)
        };
        fill_segment(buffer)?;

        // SAFETY: `pointer` points into this pinned I/O buffer for `segment_bytes`
        // bytes; `*buffer_lease` records the returned `TicketLease` so the buffer is
        // neither reused nor dropped until the DMA completes, and `destination_gpu_pointer`
        // is valid for `segment_bytes` bytes per caller contract.
        let ticket = unsafe {
            copy_h2d_and_stamp(
                destination_gpu_pointer,
                pointer,
                segment_bytes,
                stream,
                ticket_ring,
            )?
        };
        *buffer_lease = Some(TicketLease::new(ticket_ring, stream, ticket));
        Ok(ticket)
    }
}

impl Drop for IoBufferRing {
    fn drop(&mut self) {
        for buffer_mutex in &mut self.buffers {
            if let Some(lease) = buffer_mutex.get_mut().take() {
                let _ = lease.synchronize_host();
            }
        }
    }
}
