//! Layer 3: Main-thread GPU DMA batch executor for [`HostStore`].
//!
//! - **Pinned fast path (`AllPinned` / `try_transfer_pinned_batch_to_gpu`):** Submits zero-copy
//!   `copy_h2d_async` transfers on the hardware DMA engine (zero SM contention) guarded by
//!   `TicketRing` completion leases.
//! - **Cold / pageable staging:** Partitions already-pinned targets up front, then stages
//!   non-pinned targets in `<= 16 MiB` batches (`read_ranges_gpu_api_free` ->
//!   `admit_or_promote_batch`), launching async pinned H2D for entries that land in pinned RAM
//!   and synchronized pageable H2D for uncached/pageable entries.

use std::sync::atomic::AtomicBool;

use super::HostStore;
use super::cpu_read::{CpuReadMode, read_ranges_gpu_api_free};
use super::entry::{CpuReadRange, EntryBacking, EntryId, RegisteredEntry};
use super::ram_cache::{EntryReadLease, RamTier};
use super::transfer_guard::{
    PageableCopy, StreamSynchronizeGuard, TransferContext, copy_h2d_pageable_batch_and_synchronize,
};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, StreamHandle, validate_gpu_range};

/// Maximum consecutive pinned hits grouped under one lock acquisition, one
/// `DeviceGuard`, and one `TicketRing::stamp` during batched H2D transfers.
pub(super) const MAX_PINNED_DMA_BATCH: usize = 64;
/// Staging chunk size for cold/pageable main-thread uploads (matches the 16 MiB `io_uring`
/// ring budget for full sequential NVMe saturation without a permanent bounce ring).
const STAGE_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// One validated GPU destination target.
#[derive(Clone, Copy)]
struct GpuTarget {
    id: EntryId,
    destination_gpu_pointer: usize,
    size_bytes: usize,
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
        // SAFETY: Preconditions forwarded directly from caller.
        unsafe { self.transfer_batch_to_gpu(&[id], &[destination_gpu_pointer], stream, device_id) }
    }

    /// Enqueue GPU transfers for every `(entry_id, destination_gpu_pointer)` pair in one call.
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
            self.transfer_batch_to_gpu_checked(
                entry_ids,
                destination_gpu_pointers,
                stream,
                device_id,
                None,
            )
        }
    }

    /// Same as [`Self::transfer_batch_to_gpu`], additionally reporting fallback stream-sync
    /// failures through `synchronize_failed` so callers can retain `HostStore` alive.
    ///
    /// # Safety
    /// Same preconditions as [`Self::transfer_batch_to_gpu`].
    pub unsafe fn transfer_batch_to_gpu_checked(
        &self,
        entry_ids: &[EntryId],
        destination_gpu_pointers: &[usize],
        stream: StreamHandle,
        device_id: Option<i32>,
        synchronize_failed: Option<&AtomicBool>,
    ) -> Result<u64> {
        Self::validate_batch_lengths(entry_ids, destination_gpu_pointers)?;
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
            // live `EntryReadLease` in `leases`.
            return unsafe { self.submit_pinned_h2d_batch(&copies, leases, context) };
        }
        let targets = targets.expect("either AllPinned or Targets");
        let _device_guard = DeviceGuard::enter(self.runtime.as_ref(), device)?;
        // SAFETY: Every `GpuTarget` in `targets` passed `validate_gpu_range` and targets
        // caller's live writable GPU allocation on `device`.
        unsafe { self.run_gpu_targets(&targets, context) }
    }

    /// Submit zero-copy pinned H2D DMA for `entry_ids` iff every non-empty entry is already
    /// cached in pinned RAM; returns `Ok(None)` without mutating stats or issuing I/O if any
    /// entry is cold or pageable (so callers like `BlockStreamer` can immediately route cold
    /// transfers through `MailboxStager`).
    ///
    /// # Safety
    /// Same preconditions as [`Self::transfer_batch_to_gpu`].
    pub unsafe fn try_transfer_pinned_batch_to_gpu(
        &self,
        entry_ids: &[EntryId],
        destination_gpu_pointers: &[usize],
        stream: StreamHandle,
        device_id: Option<i32>,
        synchronize_failed: Option<&AtomicBool>,
    ) -> Result<Option<u64>> {
        Self::validate_batch_lengths(entry_ids, destination_gpu_pointers)?;
        let device = self.resolve_device_id(device_id)?;
        if entry_ids.is_empty() {
            return Ok(Some(0));
        }
        match self.resolve_batch_targets(entry_ids, destination_gpu_pointers)? {
            ResolvedBatch::Empty => Ok(Some(0)),
            ResolvedBatch::Targets(_) => Ok(None),
            ResolvedBatch::AllPinned(copies, leases) => {
                let ticket_ring = self.get_ticket_ring(Some(device))?;
                let context = TransferContext::with_synchronize_failed(
                    stream,
                    &ticket_ring,
                    synchronize_failed,
                );
                // SAFETY: Every `PinnedCopy` passed `validate_gpu_range` and is guarded by a
                // live `EntryReadLease` in `leases`.
                let ticket = unsafe { self.submit_pinned_h2d_batch(&copies, leases, context)? };
                Ok(Some(ticket))
            }
        }
    }

    fn validate_batch_lengths(
        entry_ids: &[EntryId],
        destination_gpu_pointers: &[usize],
    ) -> Result<()> {
        if entry_ids.len() != destination_gpu_pointers.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "transfer_batch_to_gpu length mismatch: {} entries vs {} destination_gpu_pointers",
                entry_ids.len(),
                destination_gpu_pointers.len()
            )));
        }
        Ok(())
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
            all_pinned &= guard.is_pinned_cached(id);
            resolved.push(GpuTarget {
                id,
                destination_gpu_pointer,
                size_bytes,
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

    unsafe fn run_gpu_targets(
        &self,
        targets: &[GpuTarget],
        context: TransferContext<'_>,
    ) -> Result<u64> {
        let mut synchronize_guard = context.synchronize_guard();
        let mut last_ticket = 0u64;

        // Partition already-pinned hits under one lock so async pinned DMA starts immediately
        // and overlaps with subsequent NVMe reads for non-pinned targets.
        let mut initial_pinned: Vec<PinnedCopy> = Vec::with_capacity(targets.len());
        let mut initial_leases: Vec<EntryReadLease<'_>> = Vec::with_capacity(targets.len());
        let mut pending: Vec<GpuTarget> = Vec::with_capacity(targets.len());
        {
            let mut guard = self.cache.lock();
            for &target in targets {
                if let Some(source_host) = guard.lookup_pinned_hit(target.id, target.size_bytes) {
                    initial_leases.push(EntryReadLease::acquire(
                        &self.cache,
                        &mut guard,
                        target.id,
                    ));
                    initial_pinned.push(PinnedCopy {
                        id: target.id,
                        destination_gpu_pointer: target.destination_gpu_pointer,
                        source_host,
                        size_bytes: target.size_bytes,
                    });
                } else {
                    pending.push(target);
                }
            }
        }
        if !initial_pinned.is_empty() {
            // SAFETY: Every `PinnedCopy` targets caller's validated GPU buffer and is guarded by
            // its matching `EntryReadLease` in `initial_leases`.
            let ticket =
                unsafe { self.submit_pinned_h2d_batch(&initial_pinned, initial_leases, context)? };
            if ticket != 0 {
                synchronize_guard.arm();
                last_ticket = last_ticket.max(ticket);
            }
        }

        let mut staging: Vec<u8> = Vec::new();
        let mut read_ranges: Vec<CpuReadRange> = Vec::new();
        let mut index = 0usize;
        while index < pending.len() {
            let first = pending[index];
            if first.size_bytes > STAGE_CHUNK_BYTES {
                // SAFETY: `first.destination_gpu_pointer` is valid for `first.size_bytes` bytes.
                let ticket =
                    unsafe { self.transfer_oversized_entry(first, &mut staging, context)? };
                if ticket != 0 {
                    // `copy_h2d_pageable_batch_and_synchronize` already synchronized `context.stream`,
                    // completing all prior async pinned transfers on this stream as well.
                    synchronize_guard.disarm();
                    last_ticket = last_ticket.max(ticket);
                }
                index += 1;
                continue;
            }

            read_ranges.clear();
            let mut cursor = 0usize;
            let mut count = 0usize;
            while index + count < pending.len() {
                let target = pending[index + count];
                if target.size_bytes > STAGE_CHUNK_BYTES
                    || (count > 0 && cursor.saturating_add(target.size_bytes) > STAGE_CHUNK_BYTES)
                {
                    break;
                }
                read_ranges.push(CpuReadRange {
                    id: target.id,
                    source_offset: 0,
                    destination_offset: cursor,
                    size_bytes: target.size_bytes,
                });
                cursor += target.size_bytes;
                count += 1;
            }

            if staging.len() < cursor {
                staging.resize(cursor, 0);
            }
            let batch_slice = &mut staging[..cursor];
            read_ranges_gpu_api_free(
                &self.cache,
                &self.reader,
                batch_slice,
                &read_ranges,
                CpuReadMode::CountStatsOnly,
            )?;

            let entries: Vec<(EntryId, Option<&[u8]>)> = read_ranges
                .iter()
                .map(|range| {
                    (
                        range.id,
                        Some(
                            &batch_slice[range.destination_offset
                                ..range.destination_offset + range.size_bytes],
                        ),
                    )
                })
                .collect();
            let mut admit_cursor = 0usize;
            self.with_cache_pinned_allocation(|guard, allow_new_pinned| {
                guard.admit_or_promote_batch(&entries, &mut admit_cursor, allow_new_pinned)
            })?;

            // Split the staged batch into zero-copy pinned H2D (entries admitted/promoted above)
            // and synchronous pageable H2D (uncached/pageable entries). Pre-reserve before locking
            // `self.cache` so pushing `EntryReadLease` never allocates under the mutex.
            let mut pinned_copies: Vec<PinnedCopy> = Vec::with_capacity(count);
            let mut pinned_leases: Vec<EntryReadLease<'_>> = Vec::with_capacity(count);
            let mut pageable_copies: Vec<PageableCopy> = Vec::with_capacity(count);
            {
                let mut guard = self.cache.lock();
                for (target, range) in pending[index..index + count].iter().zip(&read_ranges) {
                    if let Some((RamTier::Pinned, source_host)) =
                        guard.lookup_any_cached(target.id, false)
                    {
                        pinned_leases.push(EntryReadLease::acquire(
                            &self.cache,
                            &mut guard,
                            target.id,
                        ));
                        pinned_copies.push(PinnedCopy {
                            id: target.id,
                            destination_gpu_pointer: target.destination_gpu_pointer,
                            source_host,
                            size_bytes: target.size_bytes,
                        });
                    } else {
                        pageable_copies.push(PageableCopy {
                            source_offset: range.destination_offset,
                            destination_gpu_pointer: target.destination_gpu_pointer,
                            size_bytes: target.size_bytes,
                        });
                    }
                }
            }

            if !pinned_copies.is_empty() {
                // SAFETY: Every `PinnedCopy` targets caller's validated GPU buffer and is guarded
                // by its matching `EntryReadLease` in `pinned_leases`.
                let ticket = unsafe {
                    self.submit_pinned_h2d_batch(&pinned_copies, pinned_leases, context)?
                };
                if ticket != 0 {
                    // `copy_h2d_pageable_batch_and_synchronize` already synchronized `context.stream`,
                    // completing all prior async pinned transfers on this stream as well.
                    synchronize_guard.disarm();
                    last_ticket = last_ticket.max(ticket);
                }
            }
            if !pageable_copies.is_empty() {
                // SAFETY: Every `PageableCopy` is in-bounds of `staging[..cursor]` and targets
                // caller's validated GPU buffer on `context.ticket_ring`'s device; on sync
                // failure or unwind, `staging` is leaked rather than UAF'd.
                let ticket = unsafe {
                    copy_h2d_pageable_batch_and_synchronize(
                        &mut staging,
                        |buffer| &buffer[..cursor],
                        |buffer| std::mem::forget(std::mem::take(buffer)),
                        &pageable_copies,
                        context,
                    )?
                };
                if ticket != 0 {
                    // `copy_h2d_pageable_batch_and_synchronize` already synchronized `context.stream`,
                    // completing all prior async pinned transfers on this stream as well.
                    synchronize_guard.disarm();
                    last_ticket = last_ticket.max(ticket);
                }
            }
            index += count;
        }

        synchronize_guard.disarm();
        Ok(last_ticket)
    }

    /// Transfer a single entry larger than `STAGE_CHUNK_BYTES`, avoiding a full host allocation
    /// when already cached or uncached-streaming.
    unsafe fn transfer_oversized_entry(
        &self,
        target: GpuTarget,
        staging: &mut Vec<u8>,
        context: TransferContext<'_>,
    ) -> Result<u64> {
        let (registered, initial_tier) = {
            let mut guard = self.cache.lock();
            let registered = guard.get_backing(target.id)?;
            guard.record_access(target.id, target.size_bytes);
            let tier = guard.lookup_any_cached(target.id, false).map(|(t, _)| t);
            (registered, tier)
        };
        if initial_tier == Some(RamTier::Pageable) {
            let mut cursor = 0usize;
            self.with_cache_pinned_allocation(|guard, allow_new_pinned| {
                guard.admit_or_promote_batch(&[(target.id, None)], &mut cursor, allow_new_pinned)
            })?;
        }
        if initial_tier.is_some() {
            let cached = {
                let mut guard = self.cache.lock();
                guard
                    .lookup_any_cached(target.id, true)
                    .map(|(tier, pointer)| {
                        match initial_tier {
                            Some(RamTier::Pinned) => guard.record_stats(1, 0, 0),
                            Some(RamTier::Pageable) => guard.record_stats(0, 1, 0),
                            None => {}
                        }
                        (
                            tier,
                            pointer,
                            EntryReadLease::acquire(&self.cache, &mut guard, target.id),
                        )
                    })
            };
            if let Some((tier, pointer, lease)) = cached {
                return match tier {
                    RamTier::Pinned => {
                        let copy = PinnedCopy {
                            id: target.id,
                            destination_gpu_pointer: target.destination_gpu_pointer,
                            source_host: pointer,
                            size_bytes: target.size_bytes,
                        };
                        // SAFETY: `destination_gpu_pointer` is valid per caller contract and
                        // `lease` protects `pointer`.
                        unsafe { self.submit_pinned_h2d_batch(&[copy], vec![lease], context) }
                    }
                    RamTier::Pageable => {
                        let copy = [PageableCopy {
                            source_offset: 0,
                            destination_gpu_pointer: target.destination_gpu_pointer,
                            size_bytes: target.size_bytes,
                        }];
                        // SAFETY: `lease` holds `active_readers > 0`, protecting `pointer` for
                        // `target.size_bytes` bytes; on sync failure or unwind, `lease` is leaked.
                        unsafe {
                            copy_h2d_pageable_batch_and_synchronize(
                                lease,
                                |_| std::slice::from_raw_parts(pointer, target.size_bytes),
                                std::mem::forget,
                                &copy,
                                context,
                            )
                        }
                    }
                };
            }
        }
        if registered.is_state() {
            return Err(LoaderError::State(format!(
                "state EntryId {} is missing from RAM cache",
                target.id.0
            )));
        }
        if !self
            .cache
            .lock()
            .should_admit_miss(target.id, target.size_bytes, true, true)?
        {
            // SAFETY: `target.destination_gpu_pointer` is valid for `target.size_bytes` bytes.
            return unsafe {
                self.stream_uncached_to_gpu(
                    &registered,
                    target.destination_gpu_pointer,
                    staging,
                    STAGE_CHUNK_BYTES,
                    context,
                )
            };
        }

        #[allow(clippy::slow_vector_initialization)]
        let mut full = Vec::new();
        if full.try_reserve_exact(target.size_bytes).is_err() {
            // SAFETY: `target.destination_gpu_pointer` is valid for `target.size_bytes` bytes.
            return unsafe {
                self.stream_uncached_to_gpu(
                    &registered,
                    target.destination_gpu_pointer,
                    staging,
                    STAGE_CHUNK_BYTES,
                    context,
                )
            };
        }
        full.resize(target.size_bytes, 0);
        self.read_backing_range_into(&registered, 0, &mut full)?;
        let mut cursor = 0usize;
        self.with_cache_pinned_allocation(|guard, allow_new_pinned| {
            guard.admit_or_promote_batch(&[(target.id, Some(&full))], &mut cursor, allow_new_pinned)
        })?;
        let pinned_dma = {
            let mut guard = self.cache.lock();
            guard.record_stats(0, 0, 1);
            match guard.lookup_any_cached(target.id, false) {
                Some((RamTier::Pinned, source_host)) => Some((
                    PinnedCopy {
                        id: target.id,
                        destination_gpu_pointer: target.destination_gpu_pointer,
                        source_host,
                        size_bytes: target.size_bytes,
                    },
                    EntryReadLease::acquire(&self.cache, &mut guard, target.id),
                )),
                _ => None,
            }
        };
        if let Some((copy, lease)) = pinned_dma {
            // SAFETY: `copy.destination_gpu_pointer` is valid per caller contract and `lease`
            // protects `source_host`.
            return unsafe { self.submit_pinned_h2d_batch(&[copy], vec![lease], context) };
        }
        let copy = [PageableCopy {
            source_offset: 0,
            destination_gpu_pointer: target.destination_gpu_pointer,
            size_bytes: full.len(),
        }];
        // SAFETY: `target.destination_gpu_pointer` is valid for `full.len()` bytes; `full` is
        // leaked on fallback sync failure or unwind rather than UAF'd.
        unsafe {
            copy_h2d_pageable_batch_and_synchronize(
                full,
                |buffer| buffer.as_slice(),
                std::mem::forget,
                &copy,
                context,
            )
        }
    }

    pub(super) unsafe fn stream_uncached_to_gpu(
        &self,
        registered: &RegisteredEntry,
        destination_gpu_pointer: usize,
        staging: &mut Vec<u8>,
        max_chunk_bytes: usize,
        context: TransferContext<'_>,
    ) -> Result<u64> {
        self.cache.lock().record_stats(0, 0, 1);
        if let EntryBacking::Memory(bytes) = &registered.backing {
            let copy = [PageableCopy {
                source_offset: 0,
                destination_gpu_pointer,
                size_bytes: bytes.len(),
            }];
            // SAFETY: `destination_gpu_pointer` is valid for `bytes.len()` bytes; on fallback
            // sync failure or unwind, an `Arc` clone is leaked so the backing `Vec` stays live.
            return unsafe {
                copy_h2d_pageable_batch_and_synchronize(
                    bytes,
                    |buffer| buffer.as_slice(),
                    |buffer| std::mem::forget(std::sync::Arc::clone(buffer)),
                    &copy,
                    context,
                )
            };
        }
        let total_bytes = registered.nbytes();
        let chunk_bytes = total_bytes.min(max_chunk_bytes.max(1));
        if staging.len() < chunk_bytes {
            staging.resize(chunk_bytes, 0);
        }
        let mut position = 0usize;
        let mut last_ticket = 0u64;
        while position < total_bytes {
            let take = (total_bytes - position).min(chunk_bytes);
            self.read_backing_range_into(registered, position, &mut staging[..take])?;
            let copy = [PageableCopy {
                source_offset: 0,
                destination_gpu_pointer: destination_gpu_pointer + position,
                size_bytes: take,
            }];
            // SAFETY: `[destination_gpu_pointer + position .. +take)` lies inside caller's
            // validated GPU buffer; on fallback sync failure or unwind, `staging` is leaked.
            let ticket = unsafe {
                copy_h2d_pageable_batch_and_synchronize(
                    &mut *staging,
                    |buffer| &buffer[..take],
                    |buffer| std::mem::forget(std::mem::take(buffer)),
                    &copy,
                    context,
                )?
            };
            last_ticket = last_ticket.max(ticket);
            position += take;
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
        debug_assert_eq!(copies.len(), leases.len());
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
