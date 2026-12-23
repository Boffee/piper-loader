//! Layer 3: GPU DMA and bounce/pageable staging transport for [`HostStore`].
//!
//! Performs all H2D DMA submission, `TicketRing::stamp`, and bounce-ring staging
//! strictly outside `HostStore.cache.lock()`.

mod region;

use std::sync::Arc;

use super::HostStore;
use super::entry::{EntryBacking, EntryId, RegisteredEntry};
use super::io_ring::{IoBufferRing, StreamSynchronizeGuard, copy_h2d_pageable_and_synchronize};
use super::ram_cache::{CacheStep, CachedHitPointer, EntryReadLease};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, StreamHandle, validate_gpu_range};
use crate::host_memory::SPAN_ALIGNMENT;
use crate::ticket_ring::TicketRing;

/// Maximum alignment/size-class padding gap bridged when coalescing adjacent GPU
/// targets inside one caller-owned contiguous GPU buffer.
pub(super) const MAX_GPU_COALESCE_GAP: usize = 64 * 1024;
/// Maximum consecutive pinned hits grouped under one lock acquisition, one
/// `DeviceGuard`, and one `TicketRing::stamp` during batched H2D transfers.
pub(super) const MAX_PINNED_DMA_BATCH: usize = 64;

/// One pinned host -> GPU copy descriptor guarded by a live `EntryReadLease`.
#[derive(Clone, Copy)]
struct PinnedCopy {
    id: EntryId,
    destination_gpu_pointer: usize,
    source_host: *const u8,
    size_bytes: usize,
}

/// Cache lookup outcome with RAII read lease keeping the backing host span live.
enum CachedHit<'a> {
    Pinned(PinnedCopy, EntryReadLease<'a>),
    Pageable(*const u8, EntryReadLease<'a>),
}

impl HostStore {
    /// Transfer `entry_id` asynchronously into GPU address `destination_gpu_pointer` on `stream`.
    ///
    /// # Safety
    /// `destination_gpu_pointer` must be a valid writable GPU buffer of at least
    /// `get_entry_bytes(id)` bytes on `device_id` (or the active device when `device_id` is
    /// `None`) until the returned ticket completes, and `stream` must belong to that device.
    #[cfg(test)]
    pub(super) unsafe fn transfer_to_gpu(
        &self,
        id: EntryId,
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        let ticket_ring = self.get_ticket_ring(device_id)?;
        // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + get_entry_bytes(id))` and
        // `stream` belong to `device_id` until the returned ticket completes per caller contract.
        unsafe { self.transfer_to_gpu_with_ring(id, destination_gpu_pointer, stream, &ticket_ring) }
    }

    /// Enqueue GPU transfers for every `(entry_id, destination_gpu_pointer)` pair in one call,
    /// batching consecutive pinned hits under shared `TicketRing` stamps.
    ///
    /// If any target fails after earlier targets were enqueued on `stream`, synchronizes
    /// `stream` before returning `Err` so callers may safely free destination buffers.
    ///
    /// # Safety
    /// Each `destination_gpu_pointers[i]` must be a valid writable GPU buffer for
    /// `get_entry_bytes(id)` bytes on `device_id` (or the active device when `device_id` is
    /// `None`) until the returned ticket completes, and `stream` must belong to that device.
    pub unsafe fn transfer_batch_to_gpu(
        &self,
        entry_ids: &[EntryId],
        destination_gpu_pointers: &[usize],
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        if entry_ids.len() != destination_gpu_pointers.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "transfer_batch_to_gpu length mismatch: {} entries vs {} destination_gpu_pointers",
                entry_ids.len(),
                destination_gpu_pointers.len()
            )));
        }
        let device = self.resolve_device_id(device_id)?;
        if entry_ids.is_empty() {
            return Ok(0);
        }
        let ticket_ring = self.get_ticket_ring(Some(device))?;
        let mut synchronize_guard = StreamSynchronizeGuard::new(&ticket_ring, stream);
        let mut last_ticket = 0u64;
        let mut index = 0usize;
        while index < entry_ids.len() {
            let mut copies: Vec<PinnedCopy> = Vec::new();
            let mut leases: Vec<EntryReadLease<'_>> = Vec::new();
            {
                let mut guard = self.cache.lock();
                let limit = (index + MAX_PINNED_DMA_BATCH).min(entry_ids.len());
                for (&entry_id, &destination_gpu_pointer) in entry_ids[index..limit]
                    .iter()
                    .zip(&destination_gpu_pointers[index..limit])
                {
                    let Ok(size_bytes) = guard.get_entry_bytes(entry_id) else {
                        break;
                    };
                    if size_bytes == 0
                        || validate_gpu_range(destination_gpu_pointer, size_bytes).is_err()
                    {
                        break;
                    }
                    let Some(source_host) = guard.lookup_pinned_hit(entry_id, size_bytes) else {
                        break;
                    };
                    // Reserve before constructing `EntryReadLease` so an allocation failure
                    // cannot drop a live lease while `guard` is held.
                    leases.reserve(1);
                    copies.reserve(1);
                    leases.push(EntryReadLease::acquire(&self.cache, &mut guard, entry_id));
                    copies.push(PinnedCopy {
                        id: entry_id,
                        destination_gpu_pointer,
                        source_host,
                        size_bytes,
                    });
                }
            }
            if !copies.is_empty() {
                let num_copies = copies.len();
                // SAFETY: Every `PinnedCopy` passed `validate_gpu_range`, targets caller's
                // valid GPU buffer, and is protected by a matching `EntryReadLease` in `leases`.
                let ticket =
                    unsafe { self.submit_pinned_h2d_batch(&copies, leases, stream, &ticket_ring)? };
                if ticket != 0 {
                    synchronize_guard.arm();
                    last_ticket = last_ticket.max(ticket);
                }
                index += num_copies;
                continue;
            }

            // SAFETY: Caller guarantees `destination_gpu_pointers[index]` is valid for
            // `entry_ids[index]`'s size.
            let ticket = unsafe {
                self.transfer_to_gpu_with_ring(
                    entry_ids[index],
                    destination_gpu_pointers[index],
                    stream,
                    &ticket_ring,
                )?
            };
            if ticket != 0 {
                synchronize_guard.arm();
                last_ticket = last_ticket.max(ticket);
            }
            index += 1;
        }
        synchronize_guard.disarm();
        Ok(last_ticket)
    }

    pub(super) fn try_release_idle_bounce(&self) -> Result<()> {
        let mut bounce_guard = self.bounce.lock();
        if let Some(ref ring) = *bounce_guard
            && Arc::strong_count(ring) == 1
            && ring.is_idle()?
        {
            *bounce_guard = None;
        }
        Ok(())
    }

    unsafe fn transfer_to_gpu_with_ring(
        &self,
        id: EntryId,
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        let registered = {
            let mut guard = self.cache.lock();
            let registered = guard.get_backing(id)?;
            let size_bytes = registered.nbytes();
            if size_bytes == 0 {
                return Ok(0);
            }
            validate_gpu_range(destination_gpu_pointer, size_bytes)?;
            guard.record_access(id, size_bytes);
            registered
        };
        let size_bytes = registered.nbytes();
        // SAFETY: Caller guarantees `[destination_gpu_pointer .. destination_gpu_pointer + size_bytes)`
        // is a valid GPU allocation.
        let cached_ticket = unsafe {
            self.try_transfer_cached(id, size_bytes, destination_gpu_pointer, stream, ticket_ring)?
        };
        if let Some(ticket) = cached_ticket {
            return Ok(ticket);
        }

        if registered.is_state() {
            return Err(LoaderError::State(format!(
                "state EntryId {} is missing from RAM cache",
                id.0
            )));
        }

        // Cache miss: check whether Door 1/2 would admit before allocating a full-entry staging Vec.
        if !self
            .cache
            .lock()
            .should_admit_miss(id, size_bytes, true, true)?
        {
            // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + size_bytes)` is valid
            // per caller contract.
            return unsafe {
                self.stream_uncached_to_gpu(
                    &registered,
                    destination_gpu_pointer,
                    stream,
                    ticket_ring,
                )
            };
        }

        // Read payload outside the cache lock (multi-threaded NVMe I/O).
        let mut staging = vec![0u8; size_bytes];
        self.read_backing_range_into(&registered, 0, &mut staging)?;

        let pinned_dma: Option<(PinnedCopy, EntryReadLease<'_>)> = self
            .with_cache_pinned_allocation(|guard, allow_new_pinned| {
                match guard.insert_after_disk_read(id, &staging, allow_new_pinned)? {
                    CacheStep::NeedPinnedChunk(capacity) => {
                        Ok(CacheStep::NeedPinnedChunk(capacity))
                    }
                    CacheStep::Done(hit) => Ok(CacheStep::Done(hit.map(|source_host| {
                        (
                            PinnedCopy {
                                id,
                                destination_gpu_pointer,
                                source_host,
                                size_bytes,
                            },
                            EntryReadLease::acquire(&self.cache, guard, id),
                        )
                    }))),
                }
            })?;

        if let Some((copy, lease)) = pinned_dma {
            // SAFETY: `copy.destination_gpu_pointer` is valid per caller contract and `lease`
            // protects the pinned span until `submit_pinned_h2d_batch` attaches its lease.
            return unsafe {
                self.submit_pinned_h2d_batch(&[copy], vec![lease], stream, ticket_ring)
            };
        }
        // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + size_bytes)` is valid per
        // caller contract.
        unsafe { self.stream_slice_to_gpu(&staging, destination_gpu_pointer, stream, ticket_ring) }
    }

    fn get_or_initialize_bounce(&self) -> Result<Option<Arc<IoBufferRing>>> {
        let mut bounce_guard = self.bounce.lock();
        if let Some(ref existing) = *bounce_guard {
            return Ok(Some(Arc::clone(existing)));
        }
        let (can_bounce, epoch, reserved) = self.cache.lock().pinned_growth_state();
        if !can_bounce {
            return Ok(None);
        }
        let created = IoBufferRing::new(
            self.num_io_buffers_config,
            self.io_buffer_bytes_config,
            self.runtime.clone(),
        )?
        .map(Arc::new);
        let pin_failed =
            created.is_none() && self.num_io_buffers_config > 0 && self.io_buffer_bytes_config > 0;
        *bounce_guard = created.clone();
        drop(bounce_guard);
        if pin_failed {
            let failed_capacity = self
                .io_buffer_bytes_config
                .saturating_add(SPAN_ALIGNMENT - 1)
                & !(SPAN_ALIGNMENT - 1);
            let total_capacity = failed_capacity.saturating_mul(self.num_io_buffers_config);
            self.cache
                .lock()
                .record_pinned_allocation_failed(epoch, reserved, total_capacity);
        }
        Ok(created)
    }

    /// Stage one `segment_bytes`-byte transfer into `destination_gpu_pointer` using `bounce` when
    /// pinned bounce buffers are available, or `pageable_buffer` + synchronized H2D otherwise.
    ///
    /// # Safety
    /// `[destination_gpu_pointer .. destination_gpu_pointer + segment_bytes)` must be a valid
    /// writable GPU allocation on `ticket_ring`'s bound device until the returned ticket completes.
    #[allow(clippy::too_many_arguments)]
    unsafe fn stage_segment_to_gpu<F>(
        &self,
        bounce: Option<&IoBufferRing>,
        pageable_buffer: &mut Vec<u8>,
        segment_bytes: usize,
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        fill_segment: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut [u8]) -> Result<()>,
    {
        if let Some(ring) = bounce {
            // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + segment_bytes)` is
            // valid per caller contract.
            unsafe {
                ring.stream_segment(
                    segment_bytes,
                    destination_gpu_pointer,
                    stream,
                    ticket_ring,
                    fill_segment,
                )
            }
        } else {
            if pageable_buffer.len() < segment_bytes {
                pageable_buffer.resize(segment_bytes, 0);
            }
            fill_segment(&mut pageable_buffer[..segment_bytes])?;
            // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + segment_bytes)` is
            // valid per caller contract, and `copy_h2d_pageable_and_synchronize` drains GPU
            // completion before returning.
            unsafe {
                copy_h2d_pageable_and_synchronize(
                    destination_gpu_pointer,
                    &pageable_buffer[..segment_bytes],
                    stream,
                    ticket_ring,
                )
            }
        }
    }

    /// Stream `total_bytes` bytes to `destination_gpu_pointer` in segments using `bounce` when
    /// available, or a segmented pageable staging buffer + synchronized H2D otherwise.
    ///
    /// # Safety
    /// `[destination_gpu_pointer .. destination_gpu_pointer + total_bytes)` must be a valid
    /// writable GPU allocation on `ticket_ring`'s bound device until the returned ticket completes.
    unsafe fn stage_all_with_bounce<F>(
        &self,
        bounce: Option<&IoBufferRing>,
        total_bytes: usize,
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        mut fill_segment: F,
    ) -> Result<u64>
    where
        F: FnMut(usize, &mut [u8]) -> Result<()>,
    {
        let segment_capacity = bounce.map_or_else(
            || {
                self.io_buffer_bytes_config
                    .max(SPAN_ALIGNMENT)
                    .min(total_bytes)
            },
            IoBufferRing::buffer_bytes,
        );
        let mut pageable_buffer = Vec::new();
        let mut synchronize_guard = StreamSynchronizeGuard::new(ticket_ring, stream);
        let mut position = 0usize;
        let mut last_ticket = 0u64;
        while position < total_bytes {
            let segment_bytes = (total_bytes - position).min(segment_capacity);
            // SAFETY: `[destination_gpu_pointer + position .. +segment_bytes)` lies inside caller's
            // GPU buffer.
            last_ticket = unsafe {
                self.stage_segment_to_gpu(
                    bounce,
                    &mut pageable_buffer,
                    segment_bytes,
                    destination_gpu_pointer + position,
                    stream,
                    ticket_ring,
                    |buffer| fill_segment(position, buffer),
                )?
            };
            synchronize_guard.arm();
            position += segment_bytes;
        }
        synchronize_guard.disarm();
        Ok(last_ticket)
    }

    /// Stream an existing host byte slice into `destination_gpu_pointer` via `IoBufferRing`, or
    /// directly via `copy_h2d_pageable_and_synchronize` (zero extra copy) when pinned memory is
    /// disabled.
    ///
    /// # Safety
    /// `[destination_gpu_pointer .. destination_gpu_pointer + source.len())` must be a valid
    /// writable GPU allocation on `ticket_ring`'s bound device until the returned ticket completes.
    unsafe fn stream_slice_to_gpu(
        &self,
        source: &[u8],
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        if source.is_empty() {
            return Ok(0);
        }
        if let Some(bounce) = self.get_or_initialize_bounce()? {
            // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + source.len())` is
            // valid per caller contract.
            unsafe {
                self.stage_all_with_bounce(
                    Some(&bounce),
                    source.len(),
                    destination_gpu_pointer,
                    stream,
                    ticket_ring,
                    |position, buffer| {
                        buffer.copy_from_slice(&source[position..position + buffer.len()]);
                        Ok(())
                    },
                )
            }
        } else {
            // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + source.len())` is
            // valid per caller contract, and `copy_h2d_pageable_and_synchronize` drains GPU
            // completion before returning.
            unsafe {
                copy_h2d_pageable_and_synchronize(
                    destination_gpu_pointer,
                    source,
                    stream,
                    ticket_ring,
                )
            }
        }
    }

    /// Submit a batch of zero-copy pinned H2D copies under one `DeviceGuard` and one
    /// `TicketRing::stamp`, then attach the completion lease and release all `leases`.
    ///
    /// `HostStore.cache` is never held across H2D DMA or `TicketRing::stamp`. Local
    /// declaration order (`leases` -> `lease_synchronize` -> `guard`) guarantees LIFO unwind drops
    /// `guard` (unlocks `cache`), then `lease_synchronize` (synchronizes `stream`), then `leases`
    /// (releases `active_readers`), preventing both premature lease release and self-deadlock.
    ///
    /// # Safety
    /// Every `PinnedCopy` must target a valid writable GPU buffer on `ticket_ring`'s bound
    /// device (disjoint from `HostStore` chunks) and have a corresponding live
    /// `EntryReadLease` in `leases`.
    unsafe fn submit_pinned_h2d_batch(
        &self,
        copies: &[PinnedCopy],
        leases: Vec<EntryReadLease<'_>>,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        if copies.is_empty() {
            return Ok(0);
        }
        let mut leases = leases;
        let mut lease_synchronize = StreamSynchronizeGuard::new(ticket_ring, stream);
        let ticket = {
            let _device_guard = DeviceGuard::enter(self.runtime.as_ref(), ticket_ring.device_id())?;
            for copy in copies {
                // SAFETY: Caller guarantees `copy.destination_gpu_pointer` is a valid writable GPU
                // buffer disjoint from `HostStore` chunks, `copy.source_host` is protected by
                // `leases` (`active_readers > 0`), and `lease_synchronize` synchronizes `stream`
                // before `leases` drop on error or unwind.
                unsafe {
                    self.runtime.copy_h2d_async(
                        copy.destination_gpu_pointer,
                        copy.source_host,
                        copy.size_bytes,
                        stream,
                    )?;
                }
                lease_synchronize.arm();
            }
            ticket_ring.stamp(stream)?
        };
        let mut guard = self.cache.lock();
        for copy in copies {
            guard.record_lease(copy.id, ticket_ring, stream, ticket);
        }
        for lease in leases.drain(..) {
            lease.release_locked(&mut guard);
        }
        drop(guard);
        lease_synchronize.disarm();
        Ok(ticket)
    }

    unsafe fn try_transfer_cached(
        &self,
        id: EntryId,
        size_bytes: usize,
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<Option<u64>> {
        let cached_hit: Option<CachedHit<'_>> =
            self.with_cache_pinned_allocation(|guard, allow_new_pinned| {
                match guard.lookup_or_promote_cached(id, size_bytes, allow_new_pinned)? {
                    CacheStep::NeedPinnedChunk(capacity) => {
                        Ok(CacheStep::NeedPinnedChunk(capacity))
                    }
                    CacheStep::Done(hit) => Ok(CacheStep::Done(hit.map(|hit_pointer| {
                        let lease = EntryReadLease::acquire(&self.cache, guard, id);
                        match hit_pointer {
                            CachedHitPointer::Pinned(source_host) => CachedHit::Pinned(
                                PinnedCopy {
                                    id,
                                    destination_gpu_pointer,
                                    source_host,
                                    size_bytes,
                                },
                                lease,
                            ),
                            CachedHitPointer::Pageable(source_host) => {
                                CachedHit::Pageable(source_host, lease)
                            }
                        }
                    }))),
                }
            })?;

        let Some(hit) = cached_hit else {
            return Ok(None);
        };
        let ticket = match hit {
            CachedHit::Pinned(copy, lease) => {
                // SAFETY: `copy.destination_gpu_pointer` is valid per caller contract and `lease`
                // holds `active_readers > 0` protecting `copy.source_host` until lease attachment.
                unsafe { self.submit_pinned_h2d_batch(&[copy], vec![lease], stream, ticket_ring)? }
            }
            CachedHit::Pageable(source_pointer, _lease) => {
                // SAFETY: `_lease` holds `active_readers > 0`, protecting `source_pointer`
                // until `stream_slice_to_gpu` finishes reading it.
                let source_slice =
                    unsafe { std::slice::from_raw_parts(source_pointer, size_bytes) };
                // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + size_bytes)` is
                // valid per caller contract.
                unsafe {
                    self.stream_slice_to_gpu(
                        source_slice,
                        destination_gpu_pointer,
                        stream,
                        ticket_ring,
                    )?
                }
            }
        };
        Ok(Some(ticket))
    }

    unsafe fn stream_uncached_to_gpu(
        &self,
        registered: &RegisteredEntry,
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        self.cache.lock().record_stats(0, 0, 1);
        if let EntryBacking::Memory(bytes) = &registered.backing {
            // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + bytes.len())` is
            // valid per caller contract.
            return unsafe {
                self.stream_slice_to_gpu(bytes, destination_gpu_pointer, stream, ticket_ring)
            };
        }
        let bounce = self.get_or_initialize_bounce()?;
        // SAFETY: `[destination_gpu_pointer .. destination_gpu_pointer + registered.nbytes())` is
        // valid per caller contract.
        unsafe {
            self.stage_all_with_bounce(
                bounce.as_deref(),
                registered.nbytes(),
                destination_gpu_pointer,
                stream,
                ticket_ring,
                |position, buffer| self.read_backing_range_into(registered, position, buffer),
            )
        }
    }
}
