//! Layer 3: Main-thread GPU DMA batch executor for [`HostStore`].
//!
//! - **Single-lock partition:** `resolve_batch_targets` validates all targets and partitions
//!   already-pinned hits (with active `EntryReadLease`s) from unpinned targets under one lock.
//! - **Direct unpublished-span admission (any size):** Cold admitted misses (`<= 16 MiB` or
//!   `> 16 MiB`) reserve target spans via [`UnpublishedSpanGuard`], scatter-read straight from
//!   `DirectFileReader` (zero staging double-copy, 1× peak RAM), zero alignment tails, commit
//!   under one lock, and enqueue H2D DMA.
//! - **Direct leased pageable H2D:** Non-promoting `Pageable` hits transfer directly from their
//!   leased `AlignedRegion` span (zero staging copy).
//! - **Bounded streaming:** Only unadmitted cold misses stage or stream via `<= 16 MiB` chunks.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use super::HostStore;
use super::cpu_read::{copy_host_spans, lower_backing_into_buffer};
use super::entry::{EntryId, RegisteredEntry};
use super::ram_cache::{
    CacheStep, CommittedTransfer, EntryReadLease, RamCache, RamTier, UnpublishedSpanGuard,
};
use super::transfer_guard::{
    HostCopy, HostCopySource, StreamSynchronizeGuard, TransferContext,
    copy_h2d_host_copies_and_synchronize,
};
use crate::direct_io::FileRead;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, StreamHandle, validate_gpu_range};

pub(super) const MAX_PINNED_DMA_BATCH: usize = 64;
const STAGE_CHUNK_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy)]
struct GpuTarget {
    id: EntryId,
    destination_gpu_pointer: usize,
    size_bytes: usize,
}

impl GpuTarget {
    #[inline]
    fn pinned_copy(self, source_host: *const u8) -> PinnedCopy {
        PinnedCopy {
            id: self.id,
            destination_gpu_pointer: self.destination_gpu_pointer,
            source_host,
            size_bytes: self.size_bytes,
        }
    }

    #[inline]
    fn host_copy(self, source: HostCopySource) -> HostCopy {
        HostCopy {
            source,
            destination_gpu_pointer: self.destination_gpu_pointer,
            size_bytes: self.size_bytes,
        }
    }
}

#[derive(Clone, Copy)]
struct PinnedCopy {
    id: EntryId,
    destination_gpu_pointer: usize,
    source_host: *const u8,
    size_bytes: usize,
}

#[derive(Default)]
struct PinnedBatch<'a> {
    copies: Vec<PinnedCopy>,
    leases: Vec<EntryReadLease<'a>>,
}

impl<'a> PinnedBatch<'a> {
    fn push(
        &mut self,
        cache: &'a parking_lot::Mutex<RamCache>,
        guard: &mut RamCache,
        target: GpuTarget,
        source_host: *const u8,
    ) {
        self.leases
            .push(EntryReadLease::acquire(cache, guard, target.id));
        self.copies.push(target.pinned_copy(source_host));
    }
}

#[derive(Default)]
struct PreparedWave<'a> {
    promoted: PinnedBatch<'a>,
    pageable_hits: Vec<(GpuTarget, *const u8, EntryReadLease<'a>)>,
    reserved_cold: Vec<(UnpublishedSpanGuard<'a>, Vec<GpuTarget>)>,
    unadmitted_cold: Vec<(GpuTarget, RegisteredEntry)>,
}

/// RAII guard tying pinned `EntryReadLease` lifetimes to `StreamSynchronizeGuard` (leak-over-UAF).
struct PinnedBatchGuard<'a> {
    cache: &'a parking_lot::Mutex<RamCache>,
    leases: Vec<EntryReadLease<'a>>,
    synchronize: StreamSynchronizeGuard<'a>,
}

impl Drop for PinnedBatchGuard<'_> {
    fn drop(&mut self) {
        if !self.synchronize.synchronize_if_armed() {
            EntryReadLease::leak_all(self.cache, &mut self.leases);
        }
    }
}

#[inline]
fn record_wave_ticket(
    ticket: u64,
    max_ticket: &mut u64,
    synchronize_guard: &mut StreamSynchronizeGuard<'_>,
) {
    if ticket != 0 {
        synchronize_guard.arm();
        *max_ticket = (*max_ticket).max(ticket);
    }
}

impl HostStore {
    /// Enqueue GPU transfers for every `(entry_id, destination_gpu_pointer)` pair in one call.
    ///
    /// # Safety
    /// Each `destination_gpu_pointers[i]` must be a valid writable GPU buffer for
    /// `get_entry_bytes(id)` bytes on `device_id` (or active device when `None`) until the
    /// returned ticket completes, and `stream` must belong to that device.
    pub unsafe fn transfer_batch_to_gpu(
        &self,
        entry_ids: &[EntryId],
        destination_gpu_pointers: &[usize],
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        // SAFETY: Preconditions forwarded directly from caller.
        Ok(unsafe {
            self.transfer_batch_to_gpu_checked(
                entry_ids,
                destination_gpu_pointers,
                stream,
                device_id,
                None,
                false,
            )?
        }
        .unwrap_or(0))
    }

    /// Same as [`Self::transfer_batch_to_gpu`], additionally reporting fallback stream-sync
    /// failures through `synchronize_failed` and supporting zero-I/O `pinned_only` fast checks.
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
        pinned_only: bool,
    ) -> Result<Option<u64>> {
        if entry_ids.len() != destination_gpu_pointers.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "transfer_batch_to_gpu length mismatch: {} entries vs {} destination_gpu_pointers",
                entry_ids.len(),
                destination_gpu_pointers.len()
            )));
        }
        let device = self.resolve_device_id(device_id)?;
        if entry_ids.is_empty() {
            return Ok(Some(0));
        }
        if !pinned_only {
            self.prefetcher.wait_for_in_flight(entry_ids);
        }
        let Some((pinned, unpinned_targets)) =
            self.resolve_batch_targets(entry_ids, destination_gpu_pointers, pinned_only)?
        else {
            return Ok(None);
        };
        if pinned.copies.is_empty() && unpinned_targets.is_empty() {
            return Ok(Some(0));
        }
        let ticket_ring = self.get_ticket_ring(Some(device))?;
        let context =
            TransferContext::with_synchronize_failed(stream, &ticket_ring, synchronize_failed);
        if unpinned_targets.is_empty() {
            // SAFETY: Every `PinnedCopy` passed `validate_gpu_range` and is leased in `pinned`.
            return unsafe { self.submit_pinned_h2d_batch(pinned, context) }.map(Some);
        }
        let _device_guard = DeviceGuard::enter(self.runtime.as_ref(), device)?;
        // SAFETY: Every target passed `validate_gpu_range` on `device`.
        unsafe { self.run_gpu_targets(pinned, &unpinned_targets, context) }.map(Some)
    }

    /// Validate all targets and partition pinned hits (with leases) from unpinned targets in
    /// one `cache.lock()`. Errors and `pinned_only` misses leave cache state untouched.
    fn resolve_batch_targets(
        &self,
        entry_ids: &[EntryId],
        destination_gpu_pointers: &[usize],
        pinned_only: bool,
    ) -> Result<Option<(PinnedBatch<'_>, Vec<GpuTarget>)>> {
        // Declared outside `cache.lock()` so panic unwinds release the mutex before dropping leases.
        let mut pinned = PinnedBatch::default();
        let mut unpinned = Vec::new();
        {
            let mut validated = Vec::with_capacity(entry_ids.len());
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
                validated.push((
                    GpuTarget {
                        id,
                        destination_gpu_pointer,
                        size_bytes,
                    },
                    is_pinned,
                ));
            }
            if pinned_only && !all_pinned {
                return Ok(None);
            }
            for (target, is_pinned) in validated {
                if is_pinned {
                    let ptr = guard
                        .lookup_pinned_hit(target.id, target.size_bytes)
                        .expect("checked pinned under same lock");
                    pinned.push(&self.cache, &mut guard, target, ptr);
                } else {
                    unpinned.push(target);
                }
            }
        }
        Ok(Some((pinned, unpinned)))
    }

    unsafe fn run_gpu_targets(
        &self,
        initial_pinned: PinnedBatch<'_>,
        pending: &[GpuTarget],
        context: TransferContext<'_>,
    ) -> Result<u64> {
        let mut synchronize_guard = context.synchronize_guard();
        let mut max_ticket = 0u64;
        if !initial_pinned.copies.is_empty() {
            // SAFETY: Every `PinnedCopy` targets caller's validated GPU buffer and is leased.
            let ticket = unsafe { self.submit_pinned_h2d_batch(initial_pinned, context)? };
            record_wave_ticket(ticket, &mut max_ticket, &mut synchronize_guard);
        }

        let mut staging = Vec::new();
        let mut index = 0usize;
        while index < pending.len() {
            let (mut wave_bytes, mut count) = (0usize, 0usize);
            while index + count < pending.len() {
                let size = pending[index + count].size_bytes;
                if count > 0
                    && (size > STAGE_CHUNK_BYTES
                        || wave_bytes.saturating_add(size) > STAGE_CHUNK_BYTES)
                {
                    break;
                }
                wave_bytes = wave_bytes.saturating_add(size);
                count += 1;
                if size > STAGE_CHUNK_BYTES {
                    break;
                }
            }
            // SAFETY: Every target in wave passed `validate_gpu_range` on bound device.
            let ticket = unsafe {
                self.execute_unpinned_wave(&pending[index..index + count], &mut staging, context)?
            };
            record_wave_ticket(ticket, &mut max_ticket, &mut synchronize_guard);
            index += count;
        }
        synchronize_guard.disarm();
        Ok(max_ticket)
    }

    fn prepare_unpinned_wave(&self, wave: &[GpuTarget]) -> Result<PreparedWave<'_>> {
        let mut batch_ids: Vec<EntryId> = wave.iter().map(|t| t.id).collect();
        batch_ids.sort_unstable();
        batch_ids.dedup();

        // Declared outside `with_cache_pinned_allocation` so mutex drops BEFORE RAII guards.
        let mut prepared = PreparedWave::default();
        let (mut cursor, mut recorded_up_to) = (0usize, 0usize);

        self.with_cache_pinned_allocation(|guard, allow_new_pinned| {
            while cursor < wave.len() {
                let target = wave[cursor];
                if cursor >= recorded_up_to {
                    guard.record_access(target.id, target.size_bytes);
                    recorded_up_to = cursor + 1;
                }
                if let Some((_, targets)) = prepared
                    .reserved_cold
                    .iter_mut()
                    .find(|(span_guard, _)| span_guard.span().id == target.id)
                {
                    targets.push(target);
                    cursor += 1;
                    continue;
                }
                match guard.lookup_any_cached(target.id, false) {
                    Some((RamTier::Pinned, ptr)) => {
                        guard.record_stats(1, 0, 0);
                        prepared.promoted.push(&self.cache, guard, target, ptr);
                    }
                    Some((RamTier::Pageable, ptr)) => {
                        let freq = guard.get_frequency(target.id);
                        match guard.promote_pageable_to_pinned(
                            target.id,
                            freq,
                            allow_new_pinned,
                            true,
                            &batch_ids,
                        )? {
                            CacheStep::NeedPinnedChunk(cap) => {
                                return Ok(CacheStep::NeedPinnedChunk(cap));
                            }
                            CacheStep::Done(Some(pinned_ptr)) => {
                                guard.record_stats(0, 1, 0);
                                prepared
                                    .promoted
                                    .push(&self.cache, guard, target, pinned_ptr);
                            }
                            CacheStep::Done(None) => {
                                let live_ptr = guard
                                    .lookup_any_cached(target.id, true)
                                    .map_or(ptr, |(_, p)| p);
                                guard.record_stats(0, 1, 0);
                                let lease = EntryReadLease::acquire(&self.cache, guard, target.id);
                                prepared.pageable_hits.push((target, live_ptr, lease));
                            }
                        }
                    }
                    None => match guard.reserve_transfer_span(
                        target.id,
                        allow_new_pinned,
                        &batch_ids,
                    )? {
                        CacheStep::NeedPinnedChunk(cap) => {
                            return Ok(CacheStep::NeedPinnedChunk(cap));
                        }
                        CacheStep::Done(Some(span)) => {
                            prepared
                                .reserved_cold
                                .push((UnpublishedSpanGuard::new(&self.cache, span), vec![target]));
                        }
                        CacheStep::Done(None) => {
                            prepared
                                .unadmitted_cold
                                .push((target, guard.get_backing(target.id)?));
                        }
                    },
                }
                cursor += 1;
            }
            Ok(CacheStep::Done(()))
        })?;
        Ok(prepared)
    }

    fn read_reserved_cold(
        &self,
        reserved_cold: &mut [(UnpublishedSpanGuard<'_>, Vec<GpuTarget>)],
    ) -> Result<()> {
        if reserved_cold.is_empty() {
            return Ok(());
        }
        let registered: Vec<RegisteredEntry> = reserved_cold
            .iter()
            .map(|(g, _)| g.span().registered.clone())
            .collect();
        let mut buffers: Vec<&mut [u8]> = reserved_cold
            .iter_mut()
            // SAFETY: Each `UnpublishedSpanGuard` owns a distinct disjoint RAM span.
            .map(|(g, _)| unsafe { g.get_mut_slice() })
            .collect();
        let mut file_reads: Vec<FileRead<'_>> = Vec::new();
        for (buf_idx, (reg, buf)) in registered.iter().zip(buffers.iter_mut()).enumerate() {
            let mut mem_copies = Vec::new();
            lower_backing_into_buffer(
                reg,
                0,
                buf_idx,
                buf,
                0,
                buf.len(),
                &mut mem_copies,
                &mut file_reads,
            )?;
            if !mem_copies.is_empty() {
                // SAFETY: `registered` outlives copy; normalized fields are disjoint.
                unsafe { copy_host_spans(buf, &mem_copies) };
            }
        }
        if !file_reads.is_empty() {
            self.reader
                .read_scatter_buffers(&mut buffers, &file_reads)?;
        }
        for (g, _) in reserved_cold.iter() {
            g.span().zero_alignment_tail();
        }
        Ok(())
    }

    fn stage_unadmitted_wave<'a>(
        &'a self,
        unadmitted_cold: Vec<(GpuTarget, RegisteredEntry)>,
        staging: &mut Vec<u8>,
        host_copies: &mut Vec<HostCopy>,
        host_leases: &mut Vec<EntryReadLease<'a>>,
        host_memory_arcs: &mut Vec<Arc<[u8]>>,
    ) -> Result<(usize, Vec<(GpuTarget, RegisteredEntry)>)> {
        if unadmitted_cold.is_empty() {
            return Ok((0, Vec::new()));
        }
        // Re-check `RamCache` first: if a duplicate cold `EntryId` crossed the `DiskAdaptive`
        // threshold later in the same wave (and committed in Step 3), read directly from RAM
        // instead of issuing a second disk read.
        let mut remaining_cold = Vec::with_capacity(unadmitted_cold.len());
        {
            let mut guard = self.cache.lock();
            for (target, reg) in unadmitted_cold {
                if let Some((_, ptr)) = guard.lookup_any_cached(target.id, false) {
                    host_leases.push(EntryReadLease::acquire(&self.cache, &mut guard, target.id));
                    host_copies.push(target.host_copy(HostCopySource::Direct(ptr)));
                } else {
                    remaining_cold.push((target, reg));
                }
            }
        }
        let (mut staged_small, mut streaming_cold) = (Vec::new(), Vec::new());
        let (mut staged_bytes, mut reads) = (0usize, 0u64);
        for (target, reg) in remaining_cold {
            if let Some(bytes) = reg.get_single_memory() {
                host_copies.push(target.host_copy(HostCopySource::Direct(bytes.as_ptr())));
                host_memory_arcs.push(Arc::clone(bytes));
                reads += 1;
            } else if target.size_bytes <= STAGE_CHUNK_BYTES {
                staged_small.push((target, reg, staged_bytes));
                staged_bytes += target.size_bytes;
                reads += 1;
            } else {
                streaming_cold.push((target, reg));
            }
        }
        if !staged_small.is_empty() {
            if staging.len() < staged_bytes {
                staging.resize(staged_bytes, 0);
            }
            let slice = &mut staging[..staged_bytes];
            let (mut mem_copies, mut file_reads) = (Vec::new(), Vec::new());
            for (target, reg, offset) in &staged_small {
                lower_backing_into_buffer(
                    reg,
                    0,
                    0,
                    slice,
                    *offset,
                    target.size_bytes,
                    &mut mem_copies,
                    &mut file_reads,
                )?;
                host_copies.push(target.host_copy(HostCopySource::Staging(*offset)));
            }
            if !mem_copies.is_empty() {
                // SAFETY: `staged_small` owns `RegisteredEntry`s and destination offsets are disjoint.
                unsafe { copy_host_spans(slice, &mem_copies) };
            }
            if !file_reads.is_empty() {
                self.reader.read_scatter_ranges(slice, &file_reads)?;
            }
        }
        if reads > 0 {
            self.cache.lock().record_stats(0, 0, reads);
        }
        Ok((staged_bytes, streaming_cold))
    }

    unsafe fn execute_unpinned_wave(
        &self,
        wave: &[GpuTarget],
        staging: &mut Vec<u8>,
        context: TransferContext<'_>,
    ) -> Result<u64> {
        let mut prepared = self.prepare_unpinned_wave(wave)?;
        let mut synchronize_guard = context.synchronize_guard();
        let mut max_ticket = 0u64;

        // 1. Launch promoted pinned H2D immediately to overlap DMA with NVMe reads below.
        if !prepared.promoted.copies.is_empty() {
            // SAFETY: Every `PinnedCopy` is leased in `prepared.promoted`.
            let ticket = unsafe { self.submit_pinned_h2d_batch(prepared.promoted, context)? };
            record_wave_ticket(ticket, &mut max_ticket, &mut synchronize_guard);
        }

        // 2. Scatter-read admitted cold misses directly into their unpublished spans.
        self.read_reserved_cold(&mut prepared.reserved_cold)?;

        // 3. Batch-commit populated spans under ONE lock and merge with leased pageable hits.
        let mut committed_pinned = PinnedBatch::default();
        let mut host_copies = Vec::with_capacity(prepared.pageable_hits.len() + wave.len());
        let mut host_leases = Vec::with_capacity(prepared.pageable_hits.len());
        let mut host_unpublished = Vec::new();
        for (target, ptr, lease) in prepared.pageable_hits {
            host_leases.push(lease);
            host_copies.push(target.host_copy(HostCopySource::Direct(ptr)));
        }
        let reserved_cold = prepared.reserved_cold;
        if !reserved_cold.is_empty() {
            // Iterator lives outside `cache.lock()` so unwinds release the mutex before dropping spans.
            let mut iter = reserved_cold.into_iter();
            let mut guard = self.cache.lock();
            for (span_guard, targets) in &mut iter {
                match guard.commit_unpublished_for_transfer(&self.cache, span_guard.take()) {
                    CommittedTransfer::Pinned { source_host, lease } => {
                        let mut first = Some(lease);
                        for target in targets {
                            committed_pinned
                                .leases
                                .push(first.take().unwrap_or_else(|| {
                                    EntryReadLease::acquire(&self.cache, &mut guard, target.id)
                                }));
                            committed_pinned
                                .copies
                                .push(target.pinned_copy(source_host));
                        }
                    }
                    CommittedTransfer::Pageable { source_host, lease } => {
                        host_leases.push(lease);
                        for target in targets {
                            host_copies.push(target.host_copy(HostCopySource::Direct(source_host)));
                        }
                    }
                    CommittedTransfer::Unpublished(fallback) => {
                        let src = fallback.span().destination as *const u8;
                        host_unpublished.push(fallback);
                        for target in targets {
                            host_copies.push(target.host_copy(HostCopySource::Direct(src)));
                        }
                    }
                }
            }
        }
        if !committed_pinned.copies.is_empty() {
            // SAFETY: Every `PinnedCopy` is leased in `committed_pinned`.
            let ticket = unsafe { self.submit_pinned_h2d_batch(committed_pinned, context)? };
            record_wave_ticket(ticket, &mut max_ticket, &mut synchronize_guard);
        }

        // 4. Stage only small unadmitted non-memory misses and submit one synchronous H2D batch.
        let mut host_memory_arcs = Vec::new();
        let (staged_bytes, streaming_cold) = self.stage_unadmitted_wave(
            prepared.unadmitted_cold,
            staging,
            &mut host_copies,
            &mut host_leases,
            &mut host_memory_arcs,
        )?;
        if !host_copies.is_empty() {
            let owners = (
                host_leases,
                host_unpublished,
                host_memory_arcs,
                &mut *staging,
            );
            // SAFETY: Every `Direct` pointer is guarded by `owners`; every `Staging` offset lies
            // inside `owners.3[..staged_bytes]`.
            let ticket = unsafe {
                copy_h2d_host_copies_and_synchronize(
                    owners,
                    |o| &o.3[..staged_bytes],
                    |(mut leases, unpublished, arcs, buf)| {
                        EntryReadLease::leak_all(&self.cache, &mut leases);
                        std::mem::forget((unpublished, arcs, std::mem::take(buf)));
                    },
                    &host_copies,
                    context,
                )?
            };
            record_wave_ticket(ticket, &mut max_ticket, &mut synchronize_guard);
        }

        // 5. Stream any oversized (> 16 MiB) unadmitted cold misses in bounded 16 MiB chunks.
        for (target, reg) in streaming_cold {
            // SAFETY: `target.destination_gpu_pointer` is valid for `target.size_bytes` bytes.
            let ticket = unsafe {
                self.stream_uncached_to_gpu(
                    &reg,
                    target.destination_gpu_pointer,
                    staging,
                    STAGE_CHUNK_BYTES,
                    context,
                )?
            };
            record_wave_ticket(ticket, &mut max_ticket, &mut synchronize_guard);
        }
        synchronize_guard.disarm();
        Ok(max_ticket)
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
        if let Some(bytes) = registered.get_single_memory() {
            let copy = [HostCopy {
                source: HostCopySource::Staging(0),
                destination_gpu_pointer,
                size_bytes: bytes.len(),
            }];
            // SAFETY: `destination_gpu_pointer` is valid for `bytes.len()` bytes; `Arc` leaked on
            // fallback sync failure rather than UAF'd.
            return unsafe {
                copy_h2d_host_copies_and_synchronize(
                    Arc::clone(bytes),
                    |buf| buf.as_ref(),
                    std::mem::forget,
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
        let (mut position, mut max_ticket) = (0usize, 0u64);
        while position < total_bytes {
            let take = (total_bytes - position).min(chunk_bytes);
            self.read_backing_range_into(registered, position, &mut staging[..take])?;
            let copy = [HostCopy {
                source: HostCopySource::Staging(0),
                destination_gpu_pointer: destination_gpu_pointer + position,
                size_bytes: take,
            }];
            // SAFETY: `[destination_gpu_pointer + position .. +take)` lies inside caller's
            // validated GPU buffer; `staging` is leaked on fallback sync failure.
            let ticket = unsafe {
                copy_h2d_host_copies_and_synchronize(
                    &mut *staging,
                    |buf| &buf[..take],
                    |buf| std::mem::forget(std::mem::take(buf)),
                    &copy,
                    context,
                )?
            };
            max_ticket = max_ticket.max(ticket);
            position += take;
        }
        Ok(max_ticket)
    }

    /// Submit zero-copy pinned H2D copies in chunks of `MAX_PINNED_DMA_BATCH`, attach completion
    /// leases, and release `EntryReadLease`s (leak-over-UAF on sync failure).
    ///
    /// # Safety
    /// Every `PinnedCopy` targets a valid writable GPU buffer on `context.ticket_ring`'s bound
    /// device and has a matching `EntryReadLease` in `batch.leases`.
    unsafe fn submit_pinned_h2d_batch(
        &self,
        batch: PinnedBatch<'_>,
        context: TransferContext<'_>,
    ) -> Result<u64> {
        debug_assert_eq!(batch.copies.len(), batch.leases.len());
        if batch.copies.is_empty() {
            return Ok(0);
        }
        let _device_guard =
            DeviceGuard::enter(self.runtime.as_ref(), context.ticket_ring.device_id())?;
        let mut batch_guard = PinnedBatchGuard {
            cache: &self.cache,
            leases: batch.leases,
            synchronize: context.synchronize_guard(),
        };
        let mut max_ticket = 0u64;
        for chunk in batch.copies.chunks(MAX_PINNED_DMA_BATCH) {
            for copy in chunk {
                // SAFETY: `destination_gpu_pointer` is valid per caller contract; `source_host`
                // is protected by `batch_guard.leases` until synced or leaked.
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
            max_ticket = max_ticket.max(ticket);
        }
        batch_guard.synchronize.disarm();
        Ok(max_ticket)
    }
}
