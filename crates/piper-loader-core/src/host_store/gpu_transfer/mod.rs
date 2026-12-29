//! Layer 3: Unified main-thread GPU DMA batch/region executor and GPU-API-free host read-ahead
//! for [`HostStore`].
//!
//! Performs all H2D DMA submission, `TicketRing::stamp`, and bounce-ring staging strictly on the
//! caller thread and outside `HostStore.cache.lock()`.

mod prefetch;
mod staging;

use std::sync::atomic::AtomicBool;

pub use self::prefetch::HostPrefetch;
use self::prefetch::{PrefetchChunk, PrefetchReader};
use super::HostStore;
use super::cpu_read::{CpuReadMode, read_ranges_gpu_api_free};
use super::entry::{CpuReadRange, EntryId};
use super::io_ring::{BounceCopy, StreamSynchronizeGuard, TransferContext};
use super::ram_cache::EntryReadLease;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, StreamHandle, validate_gpu_range};
use crate::host_memory::SPAN_ALIGNMENT;

/// Maximum alignment/size-class padding gap bridged when coalescing adjacent GPU
/// targets inside one caller-owned contiguous GPU buffer.
pub(super) const MAX_GPU_COALESCE_GAP: usize = 64 * 1024;
/// Maximum consecutive pinned hits grouped under one lock acquisition, one
/// `DeviceGuard`, and one `TicketRing::stamp` during batched H2D transfers.
pub(super) const MAX_PINNED_DMA_BATCH: usize = 64;

/// One validated GPU destination target shared across batch and region transfers.
#[derive(Clone, Copy)]
pub(super) struct GpuTarget {
    pub(super) id: EntryId,
    pub(super) destination_gpu_pointer: usize,
    pub(super) size_bytes: usize,
    pub(super) is_pinned: bool,
}

/// One pinned host -> GPU copy descriptor guarded by a live `EntryReadLease`.
#[derive(Clone, Copy)]
struct PinnedCopy {
    id: EntryId,
    destination_gpu_pointer: usize,
    source_host: *const u8,
    size_bytes: usize,
}

enum ResolvedBatch<'a> {
    Empty,
    AllPinned(Vec<PinnedCopy>, Vec<EntryReadLease<'a>>),
    Targets(Vec<GpuTarget>),
}

/// RAII guard tying pinned `EntryReadLease` lifetimes to `StreamSynchronizeGuard`.
///
/// On `Err` or unwind, synchronizes `stream` before releasing any remaining leases; if fallback
/// stream synchronization fails, leaks remaining leases (`active_readers > 0`) so `HostStore`
/// never evicts or frees pinned spans while GPU DMA may still read them.
struct PinnedBatchGuard<'a> {
    leases: Vec<EntryReadLease<'a>>,
    synchronize: StreamSynchronizeGuard<'a>,
}

impl Drop for PinnedBatchGuard<'_> {
    fn drop(&mut self) {
        if !self.synchronize.synchronize_if_armed() {
            std::mem::forget(std::mem::take(&mut self.leases));
        }
    }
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
        let context = TransferContext::new(stream, &ticket_ring);
        // SAFETY: `[destination_gpu_pointer .. +get_entry_bytes(id))` and `stream` belong to
        // `device_id` until the returned ticket completes per caller contract.
        unsafe { self.transfer_to_gpu_with_ring(id, destination_gpu_pointer, context) }
    }

    /// Enqueue GPU transfers for every `(entry_id, destination_gpu_pointer)` pair in one call,
    /// batching consecutive pinned hits under shared `TicketRing` stamps and packing consecutive
    /// small non-pinned entries into coalesced `IoBufferRing` scatter reads.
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
        // SAFETY: Preconditions forwarded directly from caller.
        unsafe {
            self.transfer_batch_to_gpu_with_prefetch(
                entry_ids,
                destination_gpu_pointers,
                stream,
                device_id,
                None,
                None,
            )
        }
    }

    /// Variant of [`Self::transfer_batch_to_gpu`] that consumes pre-read host chunks from an
    /// optional GPU-API-free [`HostPrefetch`] producer and reports fallback stream-sync failures
    /// through `synchronize_failed`.
    ///
    /// # Safety
    /// Same preconditions as [`Self::transfer_batch_to_gpu`].
    pub unsafe fn transfer_batch_to_gpu_with_prefetch(
        &self,
        entry_ids: &[EntryId],
        destination_gpu_pointers: &[usize],
        stream: StreamHandle,
        device_id: Option<i32>,
        prefetch: Option<&HostPrefetch>,
        synchronize_failed: Option<&AtomicBool>,
    ) -> Result<u64> {
        // Validate originating store and take the prefetch reader up front so foreign handles are
        // rejected without being consumed and any early validation error or `AllPinned` fast path
        // deterministically cancels and joins this store's producer on drop.
        let mut prefetch_reader = match prefetch {
            Some(handle) => handle.take_reader(&self.cache)?,
            None => None,
        };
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
        let (copies_and_leases, targets) =
            match self.resolve_batch_targets(entry_ids, destination_gpu_pointers)? {
                ResolvedBatch::Empty => return Ok(0),
                ResolvedBatch::AllPinned(copies, leases) => (Some((copies, leases)), None),
                ResolvedBatch::Targets(targets) => (None, Some(targets)),
            };
        let ticket_ring = self.get_ticket_ring(Some(device))?;
        let context =
            TransferContext::with_synchronize_failed(stream, &ticket_ring, synchronize_failed);
        if let Some((copies, leases)) = copies_and_leases {
            // SAFETY: Every `PinnedCopy` passed `validate_gpu_range` and is guarded by a
            // live `EntryReadLease` in `leases`. `prefetch_reader` cancels/joins on drop right
            // after async pinned DMA is enqueued.
            return unsafe { self.submit_pinned_h2d_batch(&copies, leases, context) };
        }
        let targets = targets.expect("either AllPinned or Targets");
        let _device_guard = DeviceGuard::enter(self.runtime.as_ref(), device)?;
        // SAFETY: Every `GpuTarget` in `targets` passed `validate_gpu_range` and targets
        // caller's live writable GPU allocation on `device`.
        unsafe { self.run_gpu_targets(&targets, context, false, prefetch_reader.as_mut()) }
    }

    /// Transfer `(entry_id, byte_offset)` targets into a caller-owned contiguous GPU
    /// allocation `[destination_gpu_pointer .. destination_gpu_pointer + destination_bytes)`.
    ///
    /// # Safety
    /// `[destination_gpu_pointer .. destination_gpu_pointer + destination_bytes)` must be a valid,
    /// exclusively writable GPU allocation on `device_id` (or the active device when `device_id`
    /// is `None`) until the returned ticket completes, and `stream` must belong to that device.
    pub unsafe fn transfer_region_to_gpu(
        &self,
        destination_gpu_pointer: usize,
        destination_bytes: usize,
        targets: &[(EntryId, usize)],
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        let device = self.resolve_device_id(device_id)?;
        if targets.is_empty() {
            return Ok(0);
        }
        let resolved =
            self.resolve_region_targets(destination_gpu_pointer, destination_bytes, targets)?;
        if resolved.is_empty() {
            return Ok(0);
        }
        let ticket_ring = self.get_ticket_ring(Some(device))?;
        let context = TransferContext::new(stream, &ticket_ring);
        let _device_guard = DeviceGuard::enter(self.runtime.as_ref(), device)?;
        // SAFETY: Every `GpuTarget` in `resolved` lies disjointly within caller's verified
        // contiguous GPU region on `device`.
        unsafe { self.run_gpu_targets(&resolved, context, true, None) }
    }

    /// Validate all `(entry_id, destination_gpu_pointer)` pairs under one `cache.lock()`.
    ///
    /// When every non-empty target is already in pinned RAM, immediately acquires
    /// `EntryReadLease`s under the same lock acquisition, avoiding both a second lock round-trip
    /// and any race with concurrent eviction.
    fn resolve_batch_targets(
        &self,
        entry_ids: &[EntryId],
        destination_gpu_pointers: &[usize],
    ) -> Result<ResolvedBatch<'_>> {
        let mut resolved = Vec::with_capacity(entry_ids.len());
        let mut all_pinned = true;
        let mut guard = self.cache.lock();
        for (&id, &destination_gpu_pointer) in entry_ids.iter().zip(destination_gpu_pointers) {
            let size_bytes = guard.get_entry_bytes(id)?;
            if size_bytes == 0 {
                continue;
            }
            validate_gpu_range(destination_gpu_pointer, size_bytes)?;
            let is_pinned = guard.is_pinned_cached(id);
            all_pinned &= is_pinned;
            resolved.push(GpuTarget {
                id,
                destination_gpu_pointer,
                size_bytes,
                is_pinned,
            });
        }
        if resolved.is_empty() {
            return Ok(ResolvedBatch::Empty);
        }
        if all_pinned {
            let mut copies = Vec::with_capacity(resolved.len());
            let mut leases = Vec::with_capacity(resolved.len());
            for target in &resolved {
                let source_host = guard
                    .lookup_pinned_hit(target.id, target.size_bytes)
                    .expect("checked pinned under the same cache lock");
                leases.push(EntryReadLease::acquire(&self.cache, &mut guard, target.id));
                copies.push(PinnedCopy {
                    id: target.id,
                    destination_gpu_pointer: target.destination_gpu_pointer,
                    source_host,
                    size_bytes: target.size_bytes,
                });
            }
            return Ok(ResolvedBatch::AllPinned(copies, leases));
        }
        Ok(ResolvedBatch::Targets(resolved))
    }

    fn resolve_region_targets(
        &self,
        destination_gpu_pointer: usize,
        destination_bytes: usize,
        targets: &[(EntryId, usize)],
    ) -> Result<Vec<GpuTarget>> {
        let mut resolved: Vec<(EntryId, usize, usize, bool)> = Vec::with_capacity(targets.len());
        {
            let guard = self.cache.lock();
            for &(id, offset) in targets {
                let size_bytes = guard.get_entry_bytes(id)?;
                let end = offset.checked_add(size_bytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("GPU target offset + entry size overflowed".into())
                })?;
                if end > destination_bytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "GPU target range [{offset}..{end}) exceeds region length {destination_bytes}"
                    )));
                }
                if size_bytes == 0 {
                    continue;
                }
                resolved.push((id, offset, size_bytes, guard.is_pinned_cached(id)));
            }
        }
        if resolved.is_empty() {
            return Ok(Vec::new());
        }
        validate_gpu_range(destination_gpu_pointer, destination_bytes)?;
        if resolved.len() > 1 {
            resolved.sort_unstable_by_key(|&(_, offset, _, _)| offset);
            for pair in resolved.windows(2) {
                if pair[0].1 + pair[0].2 > pair[1].1 {
                    return Err(LoaderError::InvalidArgument(format!(
                        "overlapping GPU region targets: [{}..{}) and [{}..{})",
                        pair[0].1,
                        pair[0].1 + pair[0].2,
                        pair[1].1,
                        pair[1].1 + pair[1].2,
                    )));
                }
            }
        }
        Ok(resolved
            .into_iter()
            .map(|(id, offset, size_bytes, is_pinned)| GpuTarget {
                id,
                destination_gpu_pointer: destination_gpu_pointer + offset,
                size_bytes,
                is_pinned,
            })
            .collect())
    }

    /// Unified GPU target executor serving both `transfer_batch_to_gpu` and
    /// `transfer_region_to_gpu`, optionally consuming streamed chunks from a `PrefetchReader`.
    ///
    /// # Safety
    /// Every `GpuTarget` in `targets` must point to a valid writable GPU range of `size_bytes`
    /// bytes on `context.ticket_ring`'s bound device until the returned ticket completes. When
    /// `coalesce_gaps` is `true`, targets must be sorted by `destination_gpu_pointer` and lie
    /// inside a single caller-owned contiguous GPU buffer where `<= MAX_GPU_COALESCE_GAP` gaps
    /// may be zero-filled.
    unsafe fn run_gpu_targets(
        &self,
        targets: &[GpuTarget],
        context: TransferContext<'_>,
        coalesce_gaps: bool,
        mut prefetch_reader: Option<&mut PrefetchReader>,
    ) -> Result<u64> {
        let mut synchronize_guard = context.synchronize_guard();
        let mut last_ticket = 0u64;

        let bounce = if targets.iter().any(|target| !target.is_pinned) {
            self.get_or_initialize_bounce()?
        } else {
            None
        };
        let segment_capacity = bounce.as_ref().map_or_else(
            || self.io_buffer_bytes_config.max(SPAN_ALIGNMENT),
            |ring| ring.buffer_bytes(),
        );
        let mut pageable_buffer: Vec<u8> = Vec::new();
        let mut read_ranges: Vec<CpuReadRange> = Vec::new();
        let mut copies: Vec<BounceCopy> = Vec::new();

        let mut index = 0usize;
        while index < targets.len() {
            let first = targets[index];
            if first.is_pinned {
                let mut end_index = index + 1;
                while end_index < targets.len()
                    && end_index - index < MAX_PINNED_DMA_BATCH
                    && targets[end_index].is_pinned
                {
                    end_index += 1;
                }
                // SAFETY: Every target in `targets[index..end_index]` is validated by caller.
                let ticket = unsafe {
                    self.transfer_pinned_run(
                        &targets[index..end_index],
                        context,
                        &mut synchronize_guard,
                    )?
                };
                last_ticket = last_ticket.max(ticket);
                index = end_index;
                continue;
            }

            // Drain streamed chunks from `HostPrefetch` whenever the next chunk aligns with
            // `targets[index..]` (skipping any stale chunk whose target was already pinned).
            if let Some(prefetch) = prefetch_reader.as_deref_mut()
                && let Some((count, ticket)) = unsafe {
                    // SAFETY: `targets[index..]` are validated writable GPU ranges on `device`.
                    self.try_transfer_prefetched_targets(
                        &targets[index..],
                        bounce.as_deref(),
                        &mut pageable_buffer,
                        segment_capacity,
                        context,
                        prefetch,
                    )?
                }
            {
                if ticket != 0 {
                    synchronize_guard.arm();
                    last_ticket = last_ticket.max(ticket);
                }
                index += count;
                continue;
            }

            let (count, batch_bytes) = if first.size_bytes > segment_capacity {
                (0, 0)
            } else {
                Self::pack_staging_batch(
                    &targets[index..],
                    segment_capacity,
                    coalesce_gaps,
                    &mut read_ranges,
                    &mut copies,
                )
            };
            // Oversized targets, or single non-coalesced targets without a bounce ring, go
            // directly through `transfer_to_gpu_with_ring` to stream uncached/memory entries
            // without extra staging copies.
            if count == 0 || (!coalesce_gaps && bounce.is_none() && count == 1) {
                // SAFETY: `first.destination_gpu_pointer` is valid for `first.size_bytes` bytes.
                let ticket = unsafe {
                    self.transfer_to_gpu_with_ring(
                        first.id,
                        first.destination_gpu_pointer,
                        context,
                    )?
                };
                if ticket != 0 {
                    synchronize_guard.arm();
                    last_ticket = last_ticket.max(ticket);
                }
                index += 1;
                continue;
            }

            // SAFETY: Every `BounceCopy` in `copies` is in-bounds of `batch_bytes` and targets
            // caller's validated GPU buffer(s) on `context.ticket_ring`'s device.
            let ticket = unsafe {
                self.stage_segment_copies(
                    bounce.as_deref(),
                    &mut pageable_buffer,
                    batch_bytes,
                    &copies,
                    context,
                    |buffer| {
                        if coalesce_gaps {
                            let mut previous_end = 0usize;
                            for range in &read_ranges {
                                if range.destination_offset > previous_end {
                                    buffer[previous_end..range.destination_offset].fill(0);
                                }
                                previous_end = range.destination_offset + range.size_bytes;
                            }
                        }
                        read_ranges_gpu_api_free(
                            &self.cache,
                            &self.reader,
                            buffer,
                            &read_ranges,
                            CpuReadMode::CountStatsOnly,
                            None,
                        )?;
                        let entries: Vec<(EntryId, &[u8])> = read_ranges
                            .iter()
                            .map(|range| {
                                (
                                    range.id,
                                    &buffer[range.destination_offset
                                        ..range.destination_offset + range.size_bytes],
                                )
                            })
                            .collect();
                        let mut cursor = 0usize;
                        self.with_cache_pinned_allocation(|guard, allow_new_pinned| {
                            guard.admit_or_promote_batch(&entries, &mut cursor, allow_new_pinned)
                        })?;
                        Ok(())
                    },
                )?
            };
            if ticket != 0 {
                synchronize_guard.arm();
                last_ticket = last_ticket.max(ticket);
            }
            index += count;
        }

        synchronize_guard.disarm();
        Ok(last_ticket)
    }

    unsafe fn try_transfer_prefetched_targets(
        &self,
        targets: &[GpuTarget],
        bounce: Option<&super::io_ring::IoBufferRing>,
        pageable_buffer: &mut Vec<u8>,
        segment_capacity: usize,
        context: TransferContext<'_>,
        reader: &mut PrefetchReader,
    ) -> Result<Option<(usize, u64)>> {
        let first = targets[0];
        loop {
            let Some(chunk) = reader.peek()? else {
                return Ok(None);
            };
            match chunk {
                PrefetchChunk::Slice {
                    entry_id,
                    source_offset,
                    ..
                } => {
                    if *entry_id == first.id && *source_offset == 0 {
                        // SAFETY: `first` targets caller's validated writable GPU range.
                        let ticket = unsafe {
                            self.transfer_prefetched_oversized(
                                first,
                                bounce,
                                pageable_buffer,
                                context,
                                reader,
                            )?
                        };
                        return Ok(Some((1, ticket)));
                    }
                    // If this slice belongs to a later non-pinned target in `targets`, keep it
                    // peeked and let `first` fall back (e.g., `first` was already in pageable RAM).
                    if targets[1..]
                        .iter()
                        .any(|t| !t.is_pinned && t.id == *entry_id)
                    {
                        return Ok(None);
                    }
                    let _ = reader.take_peeked();
                }
                PrefetchChunk::Batch { entries, .. } => {
                    let count = entries.len();
                    let matches = count > 0
                        && count <= targets.len()
                        && entries
                            .iter()
                            .zip(targets.iter())
                            .all(|(&(id, _, size), target)| {
                                id == target.id && size == target.size_bytes && !target.is_pinned
                            });
                    if matches {
                        let Some(PrefetchChunk::Batch {
                            entries,
                            bytes,
                            stats,
                        }) = reader.take_peeked()
                        else {
                            unreachable!("just peeked Batch");
                        };
                        if bytes.len() > segment_capacity {
                            return Ok(None);
                        }
                        // SAFETY: Every matched target in `targets[..count]` is validated.
                        let ticket = unsafe {
                            self.transfer_prefetched_batch(
                                &targets[..count],
                                &entries,
                                bytes,
                                stats,
                                bounce,
                                context,
                            )?
                        };
                        return Ok(Some((count, ticket)));
                    }
                    if entries.first().is_some_and(|&(id, _, _)| {
                        targets[1..].iter().any(|t| !t.is_pinned && t.id == id)
                    }) {
                        return Ok(None);
                    }
                    let _ = reader.take_peeked();
                }
            }
        }
    }

    fn pack_staging_batch(
        targets: &[GpuTarget],
        segment_capacity: usize,
        coalesce_gaps: bool,
        read_ranges: &mut Vec<CpuReadRange>,
        copies: &mut Vec<BounceCopy>,
    ) -> (usize, usize) {
        read_ranges.clear();
        copies.clear();
        let first = targets[0];
        let mut cursor = 0usize;
        let mut previous_gpu_end = first.destination_gpu_pointer;
        let mut count = 0usize;
        while count < targets.len() {
            let target = targets[count];
            if target.is_pinned || target.size_bytes > segment_capacity {
                break;
            }
            let gap = if coalesce_gaps && count > 0 {
                target.destination_gpu_pointer - previous_gpu_end
            } else {
                0
            };
            if count > 0
                && (gap > MAX_GPU_COALESCE_GAP
                    || cursor.saturating_add(gap).saturating_add(target.size_bytes)
                        > segment_capacity)
            {
                break;
            }
            cursor += gap;
            read_ranges.push(CpuReadRange {
                id: target.id,
                source_offset: 0,
                destination_offset: cursor,
                size_bytes: target.size_bytes,
            });
            if !coalesce_gaps {
                copies.push(BounceCopy {
                    bounce_offset: cursor,
                    destination_gpu_pointer: target.destination_gpu_pointer,
                    size_bytes: target.size_bytes,
                });
            }
            cursor += target.size_bytes;
            previous_gpu_end = target.destination_gpu_pointer + target.size_bytes;
            count += 1;
        }
        if coalesce_gaps {
            copies.push(BounceCopy {
                bounce_offset: 0,
                destination_gpu_pointer: first.destination_gpu_pointer,
                size_bytes: cursor,
            });
        }
        (count, cursor)
    }

    unsafe fn transfer_pinned_run(
        &self,
        targets: &[GpuTarget],
        context: TransferContext<'_>,
        outer_synchronize: &mut StreamSynchronizeGuard<'_>,
    ) -> Result<u64> {
        let mut last_ticket = 0u64;
        let mut copies: Vec<PinnedCopy> = Vec::with_capacity(targets.len());
        let mut leases: Vec<EntryReadLease<'_>> = Vec::with_capacity(targets.len());
        let mut fallbacks: Vec<GpuTarget> = Vec::new();
        {
            let mut guard = self.cache.lock();
            for &target in targets {
                if let Some(source_host) = guard.lookup_pinned_hit(target.id, target.size_bytes) {
                    leases.push(EntryReadLease::acquire(&self.cache, &mut guard, target.id));
                    copies.push(PinnedCopy {
                        id: target.id,
                        destination_gpu_pointer: target.destination_gpu_pointer,
                        source_host,
                        size_bytes: target.size_bytes,
                    });
                } else {
                    fallbacks.push(target);
                }
            }
        }
        if !copies.is_empty() {
            // SAFETY: Every `PinnedCopy` targets caller's validated GPU buffer and is guarded by a
            // matching `EntryReadLease` in `leases`.
            let ticket = unsafe { self.submit_pinned_h2d_batch(&copies, leases, context)? };
            if ticket != 0 {
                outer_synchronize.arm();
                last_ticket = last_ticket.max(ticket);
            }
        }
        for target in fallbacks {
            // SAFETY: `target.destination_gpu_pointer` is valid for `target.size_bytes` bytes.
            let ticket = unsafe {
                self.transfer_to_gpu_with_ring(target.id, target.destination_gpu_pointer, context)?
            };
            if ticket != 0 {
                outer_synchronize.arm();
                last_ticket = last_ticket.max(ticket);
            }
        }
        Ok(last_ticket)
    }

    /// Submit zero-copy pinned H2D copies in chunks of `MAX_PINNED_DMA_BATCH` (one
    /// `TicketRing::stamp` per chunk), then attach completion leases and release `leases`.
    ///
    /// `HostStore.cache` is never held across H2D DMA or `TicketRing::stamp`. Local declaration
    /// order (`_device_guard` -> `batch_guard` -> `guard`) guarantees LIFO unwind drops `guard`
    /// (unlocks `cache`), then `batch_guard` (synchronizes `stream`, leaking remaining `leases`
    /// if fallback sync fails, or releasing `active_readers` if sync succeeds), then
    /// `_device_guard`, preventing both premature lease release and deadlock.
    ///
    /// # Safety
    /// Every `PinnedCopy` must target a valid writable GPU buffer on `context.ticket_ring`'s bound
    /// device (disjoint from `HostStore` chunks) and have a matching `EntryReadLease` in `leases`.
    unsafe fn submit_pinned_h2d_batch(
        &self,
        copies: &[PinnedCopy],
        leases: Vec<EntryReadLease<'_>>,
        context: TransferContext<'_>,
    ) -> Result<u64> {
        if copies.is_empty() {
            return Ok(0);
        }
        let _device_guard =
            DeviceGuard::enter(self.runtime.as_ref(), context.ticket_ring.device_id())?;
        let mut batch_guard = PinnedBatchGuard {
            leases,
            synchronize: context.synchronize_guard(),
        };
        let mut last_ticket = 0u64;
        for chunk in copies.chunks(MAX_PINNED_DMA_BATCH) {
            for copy in chunk {
                // SAFETY: Caller guarantees `copy.destination_gpu_pointer` is a valid writable
                // GPU buffer disjoint from `HostStore` chunks, `copy.source_host` is protected
                // by `batch_guard.leases` (`active_readers > 0`), and `batch_guard` synchronizes
                // `stream` (or leaks remaining `leases` on sync failure) before releasing them.
                unsafe {
                    self.runtime.copy_h2d_async(
                        copy.destination_gpu_pointer,
                        copy.source_host,
                        copy.size_bytes,
                        context.stream,
                    )?;
                }
                batch_guard.synchronize.arm();
            }
            let ticket = context.ticket_ring.stamp(context.stream)?;
            let mut guard = self.cache.lock();
            for copy in chunk {
                guard.record_lease(copy.id, context.ticket_ring, context.stream, ticket);
            }
            for lease in batch_guard.leases.drain(..chunk.len()) {
                lease.release_locked(&mut guard);
            }
            drop(guard);
            last_ticket = last_ticket.max(ticket);
        }
        batch_guard.synchronize.disarm();
        Ok(last_ticket)
    }
}
