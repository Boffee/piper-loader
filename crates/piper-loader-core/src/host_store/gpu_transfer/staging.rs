//! Single-entry, bounce-ring, and pre-read host-prefetch GPU staging helpers for [`HostStore`].

use std::sync::Arc;

use super::prefetch::PrefetchReader;
use super::{GpuTarget, PinnedCopy};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::validate_gpu_range;
use crate::host_memory::SPAN_ALIGNMENT;
use crate::host_store::HostStore;
use crate::host_store::cpu_read::CpuReadStats;
use crate::host_store::entry::{EntryBacking, EntryId, RegisteredEntry};
use crate::host_store::io_ring::{
    BounceCopy, IoBufferRing, TransferContext, copy_h2d_pageable_batch_and_synchronize,
};
use crate::host_store::ram_cache::{CacheStep, CachedHitPointer, EntryReadLease};

impl HostStore {
    pub(in crate::host_store) fn try_release_idle_bounce(&self) -> Result<()> {
        let mut bounce_guard = self.bounce.lock();
        if let Some(ref ring) = *bounce_guard
            && Arc::strong_count(ring) == 1
            && ring.is_idle()?
        {
            *bounce_guard = None;
        }
        Ok(())
    }

    /// Stage one pre-read `PrefetchChunk::Batch` into GPU destinations, recording logical access
    /// stats and admitting qualifying entries into `RamCache` on the caller thread.
    ///
    /// # Safety
    /// Every target in `targets` must point to a valid writable GPU allocation of `size_bytes`
    /// bytes on `context.ticket_ring`'s bound device until the returned ticket completes.
    pub(super) unsafe fn transfer_prefetched_batch(
        &self,
        targets: &[GpuTarget],
        entries: &[(EntryId, usize, usize)],
        bytes: Vec<u8>,
        stats: CpuReadStats,
        bounce: Option<&IoBufferRing>,
        context: TransferContext<'_>,
    ) -> Result<u64> {
        if entries.len() != targets.len() {
            return Err(LoaderError::State(
                "host prefetch batch entry count mismatch".into(),
            ));
        }
        let mut copies = Vec::with_capacity(entries.len());
        for (&(_, offset, size_bytes), target) in entries.iter().zip(targets.iter()) {
            if size_bytes != target.size_bytes
                || offset
                    .checked_add(size_bytes)
                    .is_none_or(|end| end > bytes.len())
            {
                return Err(LoaderError::State(
                    "host prefetch batch slice out of bounds".into(),
                ));
            }
            copies.push(BounceCopy {
                bounce_offset: offset,
                destination_gpu_pointer: target.destination_gpu_pointer,
                size_bytes,
            });
        }
        {
            let mut guard = self.cache.lock();
            for &(id, _, size_bytes) in entries {
                guard.record_access(id, size_bytes);
            }
            guard.record_stats(stats.pinned_hits, stats.pageable_hits, stats.disk_reads);
        }
        let mut synchronize_guard = context.synchronize_guard();
        let ticket = if let Some(ring) = bounce {
            // SAFETY: Every `BounceCopy` was validated in-bounds of `bytes.len()` above and
            // targets caller's validated GPU allocations.
            let ticket = unsafe {
                ring.stream_segment_copies(bytes.len(), &copies, context, |buffer| {
                    buffer.copy_from_slice(&bytes);
                    Ok(())
                })?
            };
            if ticket != 0 {
                synchronize_guard.arm();
            }
            ticket
        } else {
            let mut sync_failed = false;
            // SAFETY: Every `BounceCopy` was validated in-bounds of `bytes` above and targets
            // caller's validated GPU buffers.
            let result = unsafe {
                copy_h2d_pageable_batch_and_synchronize(&bytes, &copies, context, &mut sync_failed)
            };
            if sync_failed {
                std::mem::forget(bytes);
                return result;
            }
            result?
        };
        let slices: Vec<(EntryId, &[u8])> = entries
            .iter()
            .map(|&(id, offset, size_bytes)| (id, &bytes[offset..offset + size_bytes]))
            .collect();
        let mut cursor = 0usize;
        self.with_cache_pinned_allocation(|guard, allow_new_pinned| {
            guard.admit_or_promote_batch(&slices, &mut cursor, allow_new_pinned)
        })?;
        synchronize_guard.disarm();
        Ok(ticket)
    }

    /// Consume streamed `PrefetchChunk::Slice`s for one oversized (`> segment_capacity`) entry,
    /// pipelining each slice directly onto `copy_stream` when uncached or assembling for pinned
    /// admission when `RamCache` admits it.
    ///
    /// # Safety
    /// `target.destination_gpu_pointer` must be valid for `target.size_bytes` bytes on
    /// `context.ticket_ring`'s bound device until the returned ticket completes.
    pub(super) unsafe fn transfer_prefetched_oversized(
        &self,
        target: GpuTarget,
        bounce: Option<&IoBufferRing>,
        pageable_buffer: &mut Vec<u8>,
        context: TransferContext<'_>,
        reader: &mut PrefetchReader,
    ) -> Result<u64> {
        let should_admit = {
            let mut guard = self.cache.lock();
            guard.record_access(target.id, target.size_bytes);
            guard.should_admit_miss(target.id, target.size_bytes, true, true)?
        };
        let mut position = 0usize;
        if should_admit {
            let mut staging = vec![0u8; target.size_bytes];
            while position < target.size_bytes {
                let bytes = reader.take_matching_slice(
                    target.id,
                    position,
                    target.size_bytes - position,
                )?;
                let end = position + bytes.len();
                staging[position..end].copy_from_slice(&bytes);
                position = end;
            }
            // `admit_and_transfer_staged` records `disk_reads += 1` inside `insert_after_disk_read`.
            // SAFETY: `target.destination_gpu_pointer` is valid per caller contract.
            return unsafe { self.admit_and_transfer_staged(target, staging, context) };
        }

        self.cache.lock().record_stats(0, 0, 1);
        let mut synchronize_guard = context.synchronize_guard();
        let mut last_ticket = 0u64;
        while position < target.size_bytes {
            let bytes =
                reader.take_matching_slice(target.id, position, target.size_bytes - position)?;
            let segment_bytes = bytes.len();
            let copy = [BounceCopy {
                bounce_offset: 0,
                destination_gpu_pointer: target.destination_gpu_pointer + position,
                size_bytes: segment_bytes,
            }];
            // SAFETY: `take_matching_slice` verified `position + segment_bytes <= target.size_bytes`,
            // so `[destination_gpu_pointer + position .. +segment_bytes)` lies inside caller's
            // validated GPU allocation.
            last_ticket = unsafe {
                self.stage_segment_copies(
                    bounce,
                    pageable_buffer,
                    segment_bytes,
                    &copy,
                    context,
                    |buffer| {
                        buffer.copy_from_slice(&bytes);
                        Ok(())
                    },
                )?
            };
            synchronize_guard.arm();
            position += segment_bytes;
        }
        synchronize_guard.disarm();
        Ok(last_ticket)
    }

    unsafe fn admit_and_transfer_staged(
        &self,
        target: GpuTarget,
        staging: Vec<u8>,
        context: TransferContext<'_>,
    ) -> Result<u64> {
        let pinned_dma: Option<(PinnedCopy, EntryReadLease<'_>)> = self
            .with_cache_pinned_allocation(|guard, allow_new_pinned| {
                match guard.insert_after_disk_read(target.id, &staging, allow_new_pinned)? {
                    CacheStep::NeedPinnedChunk(capacity) => {
                        Ok(CacheStep::NeedPinnedChunk(capacity))
                    }
                    CacheStep::Done(hit) => Ok(CacheStep::Done(hit.map(|source_host| {
                        (
                            PinnedCopy {
                                id: target.id,
                                destination_gpu_pointer: target.destination_gpu_pointer,
                                source_host,
                                size_bytes: target.size_bytes,
                            },
                            EntryReadLease::acquire(&self.cache, guard, target.id),
                        )
                    }))),
                }
            })?;
        if let Some((copy, lease)) = pinned_dma {
            // SAFETY: `copy.destination_gpu_pointer` is valid per caller contract and `lease`
            // protects the pinned span until `submit_pinned_h2d_batch` attaches its lease.
            return unsafe { self.submit_pinned_h2d_batch(&[copy], vec![lease], context) };
        }
        let mut sync_failed = false;
        // SAFETY: `[destination_gpu_pointer .. +size_bytes)` is valid per caller contract.
        let result = unsafe {
            self.stream_slice_to_gpu(
                &staging,
                target.destination_gpu_pointer,
                context,
                &mut sync_failed,
            )
        };
        if sync_failed {
            // Tier-1 leak-over-UAF: GPU DMA may still read `staging` after failed stream sync.
            std::mem::forget(staging);
        }
        result
    }

    pub(super) unsafe fn transfer_to_gpu_with_ring(
        &self,
        id: EntryId,
        destination_gpu_pointer: usize,
        context: TransferContext<'_>,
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
        // SAFETY: Caller guarantees `[destination_gpu_pointer .. +size_bytes)` is valid.
        let cached_ticket =
            unsafe { self.try_transfer_cached(id, size_bytes, destination_gpu_pointer, context)? };
        if let Some(ticket) = cached_ticket {
            return Ok(ticket);
        }
        if registered.is_state() {
            return Err(LoaderError::State(format!(
                "state EntryId {} is missing from RAM cache",
                id.0
            )));
        }
        if !self
            .cache
            .lock()
            .should_admit_miss(id, size_bytes, true, true)?
        {
            // SAFETY: `[destination_gpu_pointer .. +size_bytes)` is valid per caller contract.
            return unsafe {
                self.stream_uncached_to_gpu(&registered, destination_gpu_pointer, context)
            };
        }

        let mut staging = vec![0u8; size_bytes];
        self.read_backing_range_into(&registered, 0, &mut staging)?;
        let target = GpuTarget {
            id,
            destination_gpu_pointer,
            size_bytes,
            is_pinned: false,
        };
        // SAFETY: `[destination_gpu_pointer .. +size_bytes)` is valid per caller contract.
        unsafe { self.admit_and_transfer_staged(target, staging, context) }
    }

    pub(super) fn get_or_initialize_bounce(&self) -> Result<Option<Arc<IoBufferRing>>> {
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

    pub(super) unsafe fn stage_segment_copies<F>(
        &self,
        bounce: Option<&IoBufferRing>,
        pageable_buffer: &mut Vec<u8>,
        segment_bytes: usize,
        copies: &[BounceCopy],
        context: TransferContext<'_>,
        fill_segment: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut [u8]) -> Result<()>,
    {
        if let Some(ring) = bounce {
            // SAFETY: Every `BounceCopy` is valid per caller contract.
            unsafe { ring.stream_segment_copies(segment_bytes, copies, context, fill_segment) }
        } else {
            if pageable_buffer.len() < segment_bytes {
                pageable_buffer.resize(segment_bytes, 0);
            }
            fill_segment(&mut pageable_buffer[..segment_bytes])?;
            let mut sync_failed = false;
            // SAFETY: Every `BounceCopy` is valid per caller contract, and
            // `copy_h2d_pageable_batch_and_synchronize` drains GPU completion before returning.
            let result = unsafe {
                copy_h2d_pageable_batch_and_synchronize(
                    &pageable_buffer[..segment_bytes],
                    copies,
                    context,
                    &mut sync_failed,
                )
            };
            if sync_failed {
                // Tier-1 leak-over-UAF: GPU DMA may still read `pageable_buffer`.
                std::mem::forget(std::mem::take(pageable_buffer));
            }
            result
        }
    }

    unsafe fn stage_all_with_bounce<F>(
        &self,
        bounce: Option<&IoBufferRing>,
        total_bytes: usize,
        destination_gpu_pointer: usize,
        context: TransferContext<'_>,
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
        let mut synchronize_guard = context.synchronize_guard();
        let mut position = 0usize;
        let mut last_ticket = 0u64;
        while position < total_bytes {
            let segment_bytes = (total_bytes - position).min(segment_capacity);
            let copy = [BounceCopy {
                bounce_offset: 0,
                destination_gpu_pointer: destination_gpu_pointer + position,
                size_bytes: segment_bytes,
            }];
            // SAFETY: `[destination_gpu_pointer + position .. +segment_bytes)` lies inside caller's
            // GPU buffer.
            last_ticket = unsafe {
                self.stage_segment_copies(
                    bounce,
                    &mut pageable_buffer,
                    segment_bytes,
                    &copy,
                    context,
                    |buffer| fill_segment(position, buffer),
                )?
            };
            synchronize_guard.arm();
            position += segment_bytes;
        }
        synchronize_guard.disarm();
        Ok(last_ticket)
    }

    unsafe fn stream_slice_to_gpu(
        &self,
        source: &[u8],
        destination_gpu_pointer: usize,
        context: TransferContext<'_>,
        sync_failed: &mut bool,
    ) -> Result<u64> {
        if source.is_empty() {
            return Ok(0);
        }
        if let Some(bounce) = self.get_or_initialize_bounce()? {
            // SAFETY: `[destination_gpu_pointer .. +source.len())` is valid per caller contract.
            unsafe {
                self.stage_all_with_bounce(
                    Some(&bounce),
                    source.len(),
                    destination_gpu_pointer,
                    context,
                    |position, buffer| {
                        buffer.copy_from_slice(&source[position..position + buffer.len()]);
                        Ok(())
                    },
                )
            }
        } else {
            let copy = [BounceCopy {
                bounce_offset: 0,
                destination_gpu_pointer,
                size_bytes: source.len(),
            }];
            // SAFETY: `[destination_gpu_pointer .. +source.len())` is valid per caller contract,
            // and `copy_h2d_pageable_batch_and_synchronize` drains GPU completion before returning.
            unsafe { copy_h2d_pageable_batch_and_synchronize(source, &copy, context, sync_failed) }
        }
    }

    unsafe fn try_transfer_cached(
        &self,
        id: EntryId,
        size_bytes: usize,
        destination_gpu_pointer: usize,
        context: TransferContext<'_>,
    ) -> Result<Option<u64>> {
        let cached: Option<(CachedHitPointer, EntryReadLease<'_>)> = self
            .with_cache_pinned_allocation(|guard, allow_new_pinned| {
                match guard.lookup_or_promote_cached(id, size_bytes, allow_new_pinned)? {
                    CacheStep::NeedPinnedChunk(capacity) => {
                        Ok(CacheStep::NeedPinnedChunk(capacity))
                    }
                    CacheStep::Done(hit) => Ok(CacheStep::Done(hit.map(|pointer| {
                        (pointer, EntryReadLease::acquire(&self.cache, guard, id))
                    }))),
                }
            })?;
        let Some((pointer, lease)) = cached else {
            return Ok(None);
        };
        let ticket = match pointer {
            CachedHitPointer::Pinned(source_host) => {
                let copy = PinnedCopy {
                    id,
                    destination_gpu_pointer,
                    source_host,
                    size_bytes,
                };
                // SAFETY: `copy.destination_gpu_pointer` is valid per caller contract and `lease`
                // protects `source_host` until `submit_pinned_h2d_batch` attaches its lease.
                unsafe { self.submit_pinned_h2d_batch(&[copy], vec![lease], context)? }
            }
            CachedHitPointer::Pageable(source_pointer) => {
                // SAFETY: `lease` holds `active_readers > 0`, protecting `source_pointer` until
                // `stream_slice_to_gpu` finishes reading it.
                let source_slice =
                    unsafe { std::slice::from_raw_parts(source_pointer, size_bytes) };
                let mut sync_failed = false;
                // SAFETY: `[destination_gpu_pointer .. +size_bytes)` is valid per caller contract.
                let result = unsafe {
                    self.stream_slice_to_gpu(
                        source_slice,
                        destination_gpu_pointer,
                        context,
                        &mut sync_failed,
                    )
                };
                if sync_failed {
                    // Tier-1 leak-over-UAF: GPU DMA may still read `source_pointer`; keep
                    // `active_readers > 0` so `HostStore` never reuses or frees this chunk.
                    std::mem::forget(lease);
                } else {
                    drop(lease);
                }
                result?
            }
        };
        Ok(Some(ticket))
    }

    unsafe fn stream_uncached_to_gpu(
        &self,
        registered: &RegisteredEntry,
        destination_gpu_pointer: usize,
        context: TransferContext<'_>,
    ) -> Result<u64> {
        self.cache.lock().record_stats(0, 0, 1);
        if let EntryBacking::Memory(bytes) = &registered.backing {
            let mut sync_failed = false;
            // SAFETY: `[destination_gpu_pointer .. +bytes.len())` is valid per caller contract.
            let result = unsafe {
                self.stream_slice_to_gpu(bytes, destination_gpu_pointer, context, &mut sync_failed)
            };
            if sync_failed {
                std::mem::forget(Arc::clone(bytes));
            }
            return result;
        }
        let bounce = self.get_or_initialize_bounce()?;
        // SAFETY: `[destination_gpu_pointer .. +registered.nbytes())` is valid per caller contract.
        unsafe {
            self.stage_all_with_bounce(
                bounce.as_deref(),
                registered.nbytes(),
                destination_gpu_pointer,
                context,
                |position, buffer| self.read_backing_range_into(registered, position, buffer),
            )
        }
    }
}
