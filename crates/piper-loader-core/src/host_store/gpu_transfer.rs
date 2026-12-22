//! Layer 3: GPU DMA and bounce/pageable staging transport for [`HostStore`].
//!
//! Performs all H2D DMA submission, `TicketRing::stamp`, and bounce-ring staging
//! strictly outside `HostStore.cache.lock()`.

use std::sync::Arc;

use super::HostStore;
use super::cpu_read::CpuReadMode;
use super::entry::{EntryBacking, EntryId, RegisteredEntry};
use super::io_ring::{IoBufferRing, StreamSyncGuard, h2d_pageable_and_sync};
use super::ram_cache::{CacheStep, CachedHitPtr, EntryReadLease};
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
    dst_gpu_ptr: usize,
    src_host: *const u8,
    size_bytes: usize,
}

/// Cache lookup outcome with RAII read lease keeping the backing host span live.
enum CachedHit<'a> {
    Pinned(PinnedCopy, EntryReadLease<'a>),
    Pageable(*const u8, EntryReadLease<'a>),
}

#[derive(Clone, Copy)]
struct ResolvedGpuItem {
    id: EntryId,
    offset: usize,
    nbytes: usize,
    is_pinned: bool,
}

impl HostStore {
    /// Transfer `entry_id` asynchronously into GPU address `dst_gpu_ptr` on `stream`.
    ///
    /// # Safety
    /// `dst_gpu_ptr` must be a valid writable GPU buffer of at least `entry_bytes(id)` bytes
    /// on `device_id` (or the active device when `device_id` is `None`) until the returned
    /// ticket completes, and `stream` must belong to that device.
    #[cfg(test)]
    pub(super) unsafe fn transfer_to_gpu(
        &self,
        id: EntryId,
        dst_gpu_ptr: usize,
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        let ticket_ring = self.ticket_ring(device_id)?;
        // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + entry_bytes(id))` and `stream` belong to `device_id`
        // until the returned ticket completes per caller contract.
        unsafe { self.transfer_to_gpu_with_ring(id, dst_gpu_ptr, stream, &ticket_ring) }
    }

    /// Enqueue GPU transfers for every `(entry_id, dst_gpu_ptr)` pair in one call,
    /// batching consecutive pinned hits under shared `TicketRing` stamps.
    ///
    /// If any item fails after earlier items were enqueued on `stream`, synchronizes
    /// `stream` before returning `Err` so callers may safely free destination buffers.
    ///
    /// # Safety
    /// Each `dst_gpu_ptrs[i]` must be a valid writable GPU buffer for `entry_bytes(id)` bytes
    /// on `device_id` (or the active device when `device_id` is `None`) until the returned
    /// ticket completes, and `stream` must belong to that device.
    pub unsafe fn transfer_batch_to_gpu(
        &self,
        entry_ids: &[EntryId],
        dst_gpu_ptrs: &[usize],
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        if entry_ids.len() != dst_gpu_ptrs.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "transfer_batch_to_gpu length mismatch: {} entries vs {} dst_gpu_ptrs",
                entry_ids.len(),
                dst_gpu_ptrs.len()
            )));
        }
        let dev = self.resolve_device_id(device_id)?;
        if entry_ids.is_empty() {
            return Ok(0);
        }
        let ticket_ring = self.ticket_ring(Some(dev))?;
        let mut sync_guard = StreamSyncGuard::new(&ticket_ring, stream);
        let mut last_ticket = 0u64;
        let mut i = 0usize;
        while i < entry_ids.len() {
            let mut copies: Vec<PinnedCopy> = Vec::new();
            let mut leases: Vec<EntryReadLease<'_>> = Vec::new();
            {
                let mut guard = self.cache.lock();
                let limit = (i + MAX_PINNED_DMA_BATCH).min(entry_ids.len());
                for (&eid, &dst_gpu_ptr) in entry_ids[i..limit].iter().zip(&dst_gpu_ptrs[i..limit])
                {
                    let Ok(size_bytes) = guard.entry_bytes(eid) else {
                        break;
                    };
                    if size_bytes == 0 || validate_gpu_range(dst_gpu_ptr, size_bytes).is_err() {
                        break;
                    }
                    let Some(src_host) = guard.lookup_pinned_hit(eid, size_bytes) else {
                        break;
                    };
                    // Reserve before constructing `EntryReadLease` so an allocation failure
                    // cannot drop a live lease while `guard` is held.
                    leases.reserve(1);
                    copies.reserve(1);
                    leases.push(EntryReadLease::acquire(&self.cache, &mut guard, eid));
                    copies.push(PinnedCopy {
                        id: eid,
                        dst_gpu_ptr,
                        src_host,
                        size_bytes,
                    });
                }
            }
            if !copies.is_empty() {
                let count = copies.len();
                // SAFETY: Every `PinnedCopy` passed `validate_gpu_range`, targets caller's
                // valid GPU buffer, and is protected by a matching `EntryReadLease` in `leases`.
                let t =
                    unsafe { self.submit_pinned_h2d_batch(&copies, leases, stream, &ticket_ring)? };
                if t != 0 {
                    sync_guard.arm();
                    last_ticket = last_ticket.max(t);
                }
                i += count;
                continue;
            }

            // SAFETY: Caller guarantees `dst_gpu_ptrs[i]` is valid for `entry_ids[i]`'s size.
            let t = unsafe {
                self.transfer_to_gpu_with_ring(entry_ids[i], dst_gpu_ptrs[i], stream, &ticket_ring)?
            };
            if t != 0 {
                sync_guard.arm();
                last_ticket = last_ticket.max(t);
            }
            i += 1;
        }
        sync_guard.disarm();
        Ok(last_ticket)
    }

    /// Transfer `(entry_id, byte_offset)` targets into a caller-owned contiguous GPU
    /// allocation `[dst_gpu_ptr .. dst_gpu_ptr + dst_bytes)`.
    ///
    /// # Safety
    /// `[dst_gpu_ptr .. dst_gpu_ptr + dst_bytes)` must be a valid, exclusively writable
    /// GPU allocation on `device_id` (or the active device when `device_id` is `None`)
    /// until the returned ticket completes, and `stream` must belong to that device.
    pub unsafe fn transfer_region_to_gpu(
        &self,
        dst_gpu_ptr: usize,
        dst_bytes: usize,
        targets: &[(EntryId, usize)],
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        let dev = self.resolve_device_id(device_id)?;
        if targets.is_empty() {
            return Ok(0);
        }
        let resolved = self.resolve_sorted_gpu_targets(dst_bytes, targets)?;
        if resolved.is_empty() {
            return Ok(0);
        }
        validate_gpu_range(dst_gpu_ptr, dst_bytes)?;
        let ticket_ring = self.ticket_ring(Some(dev))?;

        let mut sync_guard = StreamSyncGuard::new(&ticket_ring, stream);
        let mut last_ticket = 0u64;

        let needs_staging = resolved.iter().any(|it| !it.is_pinned);
        let bounce = if needs_staging {
            self.get_or_init_bounce()?
        } else {
            None
        };
        let chunk_cap = bounce.as_ref().map_or_else(
            || self.io_buffer_bytes_cfg.max(SPAN_ALIGNMENT),
            |b| b.buffer_bytes(),
        );
        let mut pageable_buf: Vec<u8> = Vec::new();
        let mut rel_targets: Vec<(EntryId, usize)> = Vec::new();

        let mut i = 0usize;
        while i < resolved.len() {
            let first = resolved[i];
            if first.is_pinned {
                let mut j = i + 1;
                while j < resolved.len() && j - i < MAX_PINNED_DMA_BATCH && resolved[j].is_pinned {
                    j += 1;
                }
                // SAFETY: Every item in `resolved[i..j]` lies within caller's verified
                // GPU region and is non-overlapping with every other target.
                let t = unsafe {
                    self.transfer_pinned_region_run(
                        &resolved[i..j],
                        dst_gpu_ptr,
                        stream,
                        &ticket_ring,
                        &mut sync_guard,
                    )?
                };
                last_ticket = last_ticket.max(t);
                i = j;
                continue;
            }
            if first.nbytes > chunk_cap {
                // SAFETY: `[dst_gpu_ptr + first.offset .. +first.nbytes)` lies within
                // caller's verified GPU region and is non-overlapping.
                let t = unsafe {
                    self.transfer_to_gpu_with_ring(
                        first.id,
                        dst_gpu_ptr + first.offset,
                        stream,
                        &ticket_ring,
                    )?
                };
                if t != 0 {
                    sync_guard.arm();
                    last_ticket = last_ticket.max(t);
                }
                i += 1;
                continue;
            }

            let batch_base = first.offset;
            let mut batch_end = first.offset + first.nbytes;
            let mut j = i + 1;
            while j < resolved.len() {
                let nxt = resolved[j];
                if nxt.is_pinned || nxt.nbytes > chunk_cap {
                    break;
                }
                let gap = nxt.offset - batch_end;
                let cand_end = nxt.offset + nxt.nbytes;
                if gap > MAX_GPU_COALESCE_GAP || cand_end - batch_base > chunk_cap {
                    break;
                }
                batch_end = cand_end;
                j += 1;
            }

            let batch_slice = &resolved[i..j];
            let batch_len = batch_end - batch_base;
            rel_targets.clear();
            for it in batch_slice {
                rel_targets.push((it.id, it.offset - batch_base));
            }

            // SAFETY: `[dst_gpu_ptr + batch_base .. +batch_len)` lies inside caller's
            // verified GPU region.
            let ticket = unsafe {
                self.stage_chunk_to_gpu(
                    bounce.as_deref(),
                    &mut pageable_buf,
                    batch_len,
                    dst_gpu_ptr + batch_base,
                    stream,
                    &ticket_ring,
                    |buf| {
                        let mut prev_end = 0usize;
                        for it in batch_slice {
                            let rel_start = it.offset - batch_base;
                            if rel_start > prev_end {
                                buf[prev_end..rel_start].fill(0);
                            }
                            prev_end = rel_start + it.nbytes;
                        }
                        self.read_cpu_region_inner(buf, &rel_targets, CpuReadMode::CountStatsOnly)?;
                        let items: Vec<(EntryId, &[u8])> = batch_slice
                            .iter()
                            .map(|it| {
                                let s = it.offset - batch_base;
                                (it.id, &buf[s..s + it.nbytes])
                            })
                            .collect();
                        let mut cursor = 0usize;
                        self.with_cache_pinned_alloc(|guard, allow_new_pinned| {
                            guard.admit_or_promote_batch(&items, &mut cursor, allow_new_pinned)
                        })?;
                        Ok(())
                    },
                )?
            };
            if ticket != 0 {
                sync_guard.arm();
                last_ticket = last_ticket.max(ticket);
            }
            i = j;
        }

        sync_guard.disarm();
        Ok(last_ticket)
    }

    pub(super) fn try_release_idle_bounce(&self) -> Result<()> {
        let mut bguard = self.bounce.lock();
        if let Some(ref b) = *bguard
            && Arc::strong_count(b) == 1
            && b.is_idle()?
        {
            *bguard = None;
        }
        Ok(())
    }

    unsafe fn transfer_to_gpu_with_ring(
        &self,
        id: EntryId,
        dst_gpu_ptr: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        let reg = {
            let mut guard = self.cache.lock();
            let reg = guard.get_backing(id)?;
            let size_bytes = reg.nbytes();
            if size_bytes == 0 {
                return Ok(0);
            }
            validate_gpu_range(dst_gpu_ptr, size_bytes)?;
            guard.record_access(id, size_bytes);
            reg
        };
        let size_bytes = reg.nbytes();
        // SAFETY: Caller guarantees `[dst_gpu_ptr .. dst_gpu_ptr + size_bytes)` is a valid GPU allocation.
        let cached_ticket =
            unsafe { self.try_transfer_cached(id, size_bytes, dst_gpu_ptr, stream, ticket_ring)? };
        if let Some(ticket) = cached_ticket {
            return Ok(ticket);
        }

        if reg.is_state() {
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
            // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + size_bytes)` is valid per caller contract.
            return unsafe { self.stream_uncached_to_gpu(&reg, dst_gpu_ptr, stream, ticket_ring) };
        }

        // Read payload outside the cache lock (multi-threaded NVMe I/O).
        let mut staging = vec![0u8; size_bytes];
        self.read_backing_range_into(&reg, 0, &mut staging)?;

        let pinned_dma: Option<(PinnedCopy, EntryReadLease<'_>)> =
            self.with_cache_pinned_alloc(|guard, allow_new_pinned| {
                match guard.insert_after_disk_read(id, &staging, allow_new_pinned)? {
                    CacheStep::NeedPinnedChunk(cap) => Ok(CacheStep::NeedPinnedChunk(cap)),
                    CacheStep::Done(hit) => Ok(CacheStep::Done(hit.map(|src_host| {
                        (
                            PinnedCopy {
                                id,
                                dst_gpu_ptr,
                                src_host,
                                size_bytes,
                            },
                            EntryReadLease::acquire(&self.cache, guard, id),
                        )
                    }))),
                }
            })?;

        if let Some((copy, lease)) = pinned_dma {
            // SAFETY: `copy.dst_gpu_ptr` is valid per caller contract and `lease` protects
            // the pinned span until `submit_pinned_h2d_batch` attaches its lease.
            return unsafe {
                self.submit_pinned_h2d_batch(&[copy], vec![lease], stream, ticket_ring)
            };
        }
        // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + size_bytes)` is valid per caller contract.
        unsafe { self.stream_slice_to_gpu(&staging, dst_gpu_ptr, stream, ticket_ring) }
    }

    fn get_or_init_bounce(&self) -> Result<Option<Arc<IoBufferRing>>> {
        let mut bguard = self.bounce.lock();
        if let Some(ref existing) = *bguard {
            return Ok(Some(Arc::clone(existing)));
        }
        let (can_bounce, epoch, reserved) = self.cache.lock().pinned_growth_state();
        if !can_bounce {
            return Ok(None);
        }
        let created = IoBufferRing::new(
            self.num_io_buffers_cfg,
            self.io_buffer_bytes_cfg,
            self.runtime.clone(),
        )?
        .map(Arc::new);
        let pin_failed =
            created.is_none() && self.num_io_buffers_cfg > 0 && self.io_buffer_bytes_cfg > 0;
        *bguard = created.clone();
        drop(bguard);
        if pin_failed {
            let failed_cap =
                self.io_buffer_bytes_cfg.saturating_add(SPAN_ALIGNMENT - 1) & !(SPAN_ALIGNMENT - 1);
            let total_cap = failed_cap.saturating_mul(self.num_io_buffers_cfg);
            self.cache
                .lock()
                .note_pinned_alloc_failed(epoch, reserved, total_cap);
        }
        Ok(created)
    }

    /// Stage one `chunk_len`-byte transfer into `dst_gpu_ptr` using `bounce` when pinned
    /// bounce buffers are available, or `pageable_buf` + sync H2D otherwise.
    ///
    /// # Safety
    /// `[dst_gpu_ptr .. dst_gpu_ptr + chunk_len)` must be a valid writable GPU allocation on
    /// `ticket_ring`'s bound device until the returned ticket completes.
    #[allow(clippy::too_many_arguments)]
    unsafe fn stage_chunk_to_gpu<F>(
        &self,
        bounce: Option<&IoBufferRing>,
        pageable_buf: &mut Vec<u8>,
        chunk_len: usize,
        dst_gpu_ptr: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        fill_chunk: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut [u8]) -> Result<()>,
    {
        if let Some(b) = bounce {
            // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + chunk_len)` is valid per caller contract.
            unsafe { b.stream_chunk(chunk_len, dst_gpu_ptr, stream, ticket_ring, fill_chunk) }
        } else {
            if pageable_buf.len() < chunk_len {
                pageable_buf.resize(chunk_len, 0);
            }
            fill_chunk(&mut pageable_buf[..chunk_len])?;
            // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + chunk_len)` is valid per caller contract,
            // and `h2d_pageable_and_sync` drains GPU completion before returning.
            unsafe {
                h2d_pageable_and_sync(dst_gpu_ptr, &pageable_buf[..chunk_len], stream, ticket_ring)
            }
        }
    }

    /// Stream `total_len` bytes to `dst_gpu_ptr` in chunks using `bounce` when available,
    /// or a chunked pageable staging buffer + sync H2D otherwise.
    ///
    /// # Safety
    /// `[dst_gpu_ptr .. dst_gpu_ptr + total_len)` must be a valid writable GPU allocation on
    /// `ticket_ring`'s bound device until the returned ticket completes.
    unsafe fn stage_all_with_bounce<F>(
        &self,
        bounce: Option<&IoBufferRing>,
        total_len: usize,
        dst_gpu_ptr: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        mut fill_chunk: F,
    ) -> Result<u64>
    where
        F: FnMut(usize, &mut [u8]) -> Result<()>,
    {
        let chunk_cap = bounce.map_or_else(
            || self.io_buffer_bytes_cfg.max(SPAN_ALIGNMENT).min(total_len),
            IoBufferRing::buffer_bytes,
        );
        let mut pageable_buf = Vec::new();
        let mut sync_guard = StreamSyncGuard::new(ticket_ring, stream);
        let mut pos = 0usize;
        let mut last_ticket = 0u64;
        while pos < total_len {
            let chunk_len = (total_len - pos).min(chunk_cap);
            // SAFETY: `[dst_gpu_ptr + pos .. +chunk_len)` lies inside caller's GPU buffer.
            last_ticket = unsafe {
                self.stage_chunk_to_gpu(
                    bounce,
                    &mut pageable_buf,
                    chunk_len,
                    dst_gpu_ptr + pos,
                    stream,
                    ticket_ring,
                    |buf| fill_chunk(pos, buf),
                )?
            };
            sync_guard.arm();
            pos += chunk_len;
        }
        sync_guard.disarm();
        Ok(last_ticket)
    }

    /// Stream an existing host byte slice into `dst_gpu_ptr` via `IoBufferRing`, or directly
    /// via `h2d_pageable_and_sync` (zero extra copy) when pinned memory is disabled.
    ///
    /// # Safety
    /// `[dst_gpu_ptr .. dst_gpu_ptr + src.len())` must be a valid writable GPU allocation on
    /// `ticket_ring`'s bound device until the returned ticket completes.
    unsafe fn stream_slice_to_gpu(
        &self,
        src: &[u8],
        dst_gpu_ptr: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        if src.is_empty() {
            return Ok(0);
        }
        if let Some(bounce) = self.get_or_init_bounce()? {
            // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + src.len())` is valid per caller contract.
            unsafe {
                self.stage_all_with_bounce(
                    Some(&bounce),
                    src.len(),
                    dst_gpu_ptr,
                    stream,
                    ticket_ring,
                    |pos, buf| {
                        buf.copy_from_slice(&src[pos..pos + buf.len()]);
                        Ok(())
                    },
                )
            }
        } else {
            // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + src.len())` is valid per caller contract,
            // and `h2d_pageable_and_sync` drains GPU completion before returning.
            unsafe { h2d_pageable_and_sync(dst_gpu_ptr, src, stream, ticket_ring) }
        }
    }

    /// Submit a batch of zero-copy pinned H2D copies under one `DeviceGuard` and one
    /// `TicketRing::stamp`, then attach the completion lease and release all `leases`.
    ///
    /// `HostStore.cache` is never held across H2D DMA or `TicketRing::stamp`. Local
    /// declaration order (`leases` -> `lease_sync` -> `guard`) guarantees LIFO unwind drops
    /// `guard` (unlocks `cache`), then `lease_sync` (synchronizes `stream`), then `leases`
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
        let mut lease_sync = StreamSyncGuard::new(ticket_ring, stream);
        let ticket = {
            let _dev = DeviceGuard::enter(self.runtime.as_ref(), ticket_ring.device_id())?;
            for copy in copies {
                // SAFETY: Caller guarantees `copy.dst_gpu_ptr` is a valid writable GPU buffer
                // disjoint from `HostStore` chunks, `copy.src_host` is protected by `leases`
                // (`active_readers > 0`), and `lease_sync` synchronizes `stream` before
                // `leases` drop on error or unwind.
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        copy.dst_gpu_ptr,
                        copy.src_host,
                        copy.size_bytes,
                        stream,
                    )?;
                }
                lease_sync.arm();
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
        lease_sync.disarm();
        Ok(ticket)
    }

    unsafe fn try_transfer_cached(
        &self,
        id: EntryId,
        size_bytes: usize,
        dst_gpu_ptr: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<Option<u64>> {
        let cached_hit: Option<CachedHit<'_>> =
            self.with_cache_pinned_alloc(|guard, allow_new_pinned| {
                match guard.lookup_or_promote_cached(id, size_bytes, allow_new_pinned)? {
                    CacheStep::NeedPinnedChunk(cap) => Ok(CacheStep::NeedPinnedChunk(cap)),
                    CacheStep::Done(hit) => Ok(CacheStep::Done(hit.map(|hit_ptr| {
                        let lease = EntryReadLease::acquire(&self.cache, guard, id);
                        match hit_ptr {
                            CachedHitPtr::Pinned(src_host) => CachedHit::Pinned(
                                PinnedCopy {
                                    id,
                                    dst_gpu_ptr,
                                    src_host,
                                    size_bytes,
                                },
                                lease,
                            ),
                            CachedHitPtr::Pageable(src_host) => {
                                CachedHit::Pageable(src_host, lease)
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
                // SAFETY: `copy.dst_gpu_ptr` is valid per caller contract and `lease` holds
                // `active_readers > 0` protecting `copy.src_host` until lease attachment.
                unsafe { self.submit_pinned_h2d_batch(&[copy], vec![lease], stream, ticket_ring)? }
            }
            CachedHit::Pageable(src_ptr, _lease) => {
                // SAFETY: `_lease` holds `active_readers > 0`, protecting `src_ptr`
                // until `stream_slice_to_gpu` finishes reading it.
                let src_slice = unsafe { std::slice::from_raw_parts(src_ptr, size_bytes) };
                // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + size_bytes)` is valid per caller contract.
                unsafe { self.stream_slice_to_gpu(src_slice, dst_gpu_ptr, stream, ticket_ring)? }
            }
        };
        Ok(Some(ticket))
    }

    unsafe fn stream_uncached_to_gpu(
        &self,
        reg: &RegisteredEntry,
        dst_gpu_ptr: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        self.cache.lock().record_stats(0, 0, 1);
        if let EntryBacking::Memory(bytes) = &reg.backing {
            // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + bytes.len())` is valid per caller contract.
            return unsafe { self.stream_slice_to_gpu(bytes, dst_gpu_ptr, stream, ticket_ring) };
        }
        let bounce = self.get_or_init_bounce()?;
        // SAFETY: `[dst_gpu_ptr .. dst_gpu_ptr + reg.nbytes())` is valid per caller contract.
        unsafe {
            self.stage_all_with_bounce(
                bounce.as_deref(),
                reg.nbytes(),
                dst_gpu_ptr,
                stream,
                ticket_ring,
                |pos, buf| self.read_backing_range_into(reg, pos, buf),
            )
        }
    }

    fn resolve_sorted_gpu_targets(
        &self,
        dst_bytes: usize,
        targets: &[(EntryId, usize)],
    ) -> Result<Vec<ResolvedGpuItem>> {
        let mut resolved: Vec<ResolvedGpuItem> = Vec::with_capacity(targets.len());
        {
            let guard = self.cache.lock();
            for &(id, offset) in targets {
                let nbytes = guard.entry_bytes(id)?;
                let end = offset.checked_add(nbytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("GPU target offset + entry size overflowed".into())
                })?;
                if end > dst_bytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "GPU target range [{offset}..{end}) exceeds region length {dst_bytes}"
                    )));
                }
                if nbytes == 0 {
                    continue;
                }
                resolved.push(ResolvedGpuItem {
                    id,
                    offset,
                    nbytes,
                    is_pinned: guard.is_pinned_cached(id),
                });
            }
        }
        if resolved.len() > 1 {
            resolved.sort_unstable_by_key(|it| it.offset);
            for pair in resolved.windows(2) {
                if pair[0].offset + pair[0].nbytes > pair[1].offset {
                    return Err(LoaderError::InvalidArgument(format!(
                        "overlapping GPU region targets: [{}..{}) and [{}..{})",
                        pair[0].offset,
                        pair[0].offset + pair[0].nbytes,
                        pair[1].offset,
                        pair[1].offset + pair[1].nbytes,
                    )));
                }
            }
        }
        Ok(resolved)
    }

    unsafe fn transfer_pinned_region_run(
        &self,
        items: &[ResolvedGpuItem],
        dst_gpu_ptr: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        outer_sync: &mut StreamSyncGuard<'_>,
    ) -> Result<u64> {
        let mut last_ticket = 0u64;
        let mut copies: Vec<PinnedCopy> = Vec::with_capacity(items.len());
        let mut leases: Vec<EntryReadLease<'_>> = Vec::with_capacity(items.len());
        let mut fallbacks: Vec<ResolvedGpuItem> = Vec::new();
        {
            let mut guard = self.cache.lock();
            for &it in items {
                if let Some(src_host) = guard.lookup_pinned_hit(it.id, it.nbytes) {
                    leases.push(EntryReadLease::acquire(&self.cache, &mut guard, it.id));
                    copies.push(PinnedCopy {
                        id: it.id,
                        dst_gpu_ptr: dst_gpu_ptr + it.offset,
                        src_host,
                        size_bytes: it.nbytes,
                    });
                } else {
                    fallbacks.push(it);
                }
            }
        }
        if !copies.is_empty() {
            // SAFETY: Every `PinnedCopy` lies in caller's verified disjoint GPU region and is
            // guarded by a matching `EntryReadLease` in `leases`.
            let t = unsafe { self.submit_pinned_h2d_batch(&copies, leases, stream, ticket_ring)? };
            if t != 0 {
                outer_sync.arm();
                last_ticket = last_ticket.max(t);
            }
        }
        for it in fallbacks {
            // SAFETY: `[dst_gpu_ptr + it.offset .. +it.nbytes)` lies inside caller's GPU region.
            let t = unsafe {
                self.transfer_to_gpu_with_ring(it.id, dst_gpu_ptr + it.offset, stream, ticket_ring)?
            };
            if t != 0 {
                outer_sync.arm();
                last_ticket = last_ticket.max(t);
            }
        }
        Ok(last_ticket)
    }
}
