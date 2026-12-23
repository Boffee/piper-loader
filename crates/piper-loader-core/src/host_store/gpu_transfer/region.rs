//! Bulk coalesced GPU region transfers for [`HostStore`].

use std::sync::Arc;

use super::{MAX_GPU_COALESCE_GAP, MAX_PINNED_DMA_BATCH, PinnedCopy};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{StreamHandle, validate_gpu_range};
use crate::host_memory::SPAN_ALIGNMENT;
use crate::host_store::HostStore;
use crate::host_store::cpu_read::CpuReadMode;
use crate::host_store::entry::EntryId;
use crate::host_store::io_ring::StreamSynchronizeGuard;
use crate::host_store::ram_cache::EntryReadLease;
use crate::ticket_ring::TicketRing;

#[derive(Clone, Copy)]
struct ResolvedGpuTarget {
    id: EntryId,
    offset: usize,
    nbytes: usize,
    is_pinned: bool,
}

impl HostStore {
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
        let resolved = self.resolve_sorted_gpu_targets(destination_bytes, targets)?;
        if resolved.is_empty() {
            return Ok(0);
        }
        validate_gpu_range(destination_gpu_pointer, destination_bytes)?;
        let ticket_ring = self.get_ticket_ring(Some(device))?;

        let mut synchronize_guard = StreamSynchronizeGuard::new(&ticket_ring, stream);
        let mut last_ticket = 0u64;

        let needs_staging = resolved.iter().any(|target| !target.is_pinned);
        let bounce = if needs_staging {
            self.get_or_initialize_bounce()?
        } else {
            None
        };
        let segment_capacity = bounce.as_ref().map_or_else(
            || self.io_buffer_bytes_config.max(SPAN_ALIGNMENT),
            |ring| ring.buffer_bytes(),
        );
        let mut pageable_buffer: Vec<u8> = Vec::new();
        let mut relative_targets: Vec<(EntryId, usize)> = Vec::new();

        let mut index = 0usize;
        while index < resolved.len() {
            let first = resolved[index];
            if first.is_pinned {
                let mut end_index = index + 1;
                while end_index < resolved.len()
                    && end_index - index < MAX_PINNED_DMA_BATCH
                    && resolved[end_index].is_pinned
                {
                    end_index += 1;
                }
                // SAFETY: Every target in `resolved[index..end_index]` lies within caller's
                // verified GPU region and is non-overlapping with every other target.
                let ticket = unsafe {
                    self.transfer_pinned_region_run(
                        &resolved[index..end_index],
                        destination_gpu_pointer,
                        stream,
                        &ticket_ring,
                        &mut synchronize_guard,
                    )?
                };
                last_ticket = last_ticket.max(ticket);
                index = end_index;
                continue;
            }
            if first.nbytes > segment_capacity {
                // SAFETY: `[destination_gpu_pointer + first.offset .. +first.nbytes)` lies within
                // caller's verified GPU region and is non-overlapping.
                let ticket = unsafe {
                    self.transfer_to_gpu_with_ring(
                        first.id,
                        destination_gpu_pointer + first.offset,
                        stream,
                        &ticket_ring,
                    )?
                };
                if ticket != 0 {
                    synchronize_guard.arm();
                    last_ticket = last_ticket.max(ticket);
                }
                index += 1;
                continue;
            }

            let batch_base = first.offset;
            let mut batch_end = first.offset + first.nbytes;
            let mut end_index = index + 1;
            while end_index < resolved.len() {
                let next = resolved[end_index];
                if next.is_pinned || next.nbytes > segment_capacity {
                    break;
                }
                let gap = next.offset - batch_end;
                let candidate_end = next.offset + next.nbytes;
                if gap > MAX_GPU_COALESCE_GAP || candidate_end - batch_base > segment_capacity {
                    break;
                }
                batch_end = candidate_end;
                end_index += 1;
            }

            let batch_slice = &resolved[index..end_index];
            let batch_bytes = batch_end - batch_base;
            relative_targets.clear();
            for target in batch_slice {
                relative_targets.push((target.id, target.offset - batch_base));
            }

            // SAFETY: `[destination_gpu_pointer + batch_base .. +batch_bytes)` lies inside
            // caller's verified GPU region.
            let ticket = unsafe {
                self.stage_segment_to_gpu(
                    bounce.as_deref(),
                    &mut pageable_buffer,
                    batch_bytes,
                    destination_gpu_pointer + batch_base,
                    stream,
                    &ticket_ring,
                    |buffer| {
                        let mut previous_end = 0usize;
                        for target in batch_slice {
                            let relative_start = target.offset - batch_base;
                            if relative_start > previous_end {
                                buffer[previous_end..relative_start].fill(0);
                            }
                            previous_end = relative_start + target.nbytes;
                        }
                        self.read_cpu_region_inner(
                            buffer,
                            &relative_targets,
                            CpuReadMode::CountStatsOnly,
                        )?;
                        let entries: Vec<(EntryId, &[u8])> = batch_slice
                            .iter()
                            .map(|target| {
                                let start = target.offset - batch_base;
                                (target.id, &buffer[start..start + target.nbytes])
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
            index = end_index;
        }

        synchronize_guard.disarm();
        Ok(last_ticket)
    }

    fn resolve_sorted_gpu_targets(
        &self,
        destination_bytes: usize,
        targets: &[(EntryId, usize)],
    ) -> Result<Vec<ResolvedGpuTarget>> {
        let mut resolved: Vec<ResolvedGpuTarget> = Vec::with_capacity(targets.len());
        {
            let guard = self.cache.lock();
            for &(id, offset) in targets {
                let nbytes = guard.get_entry_bytes(id)?;
                let end = offset.checked_add(nbytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("GPU target offset + entry size overflowed".into())
                })?;
                if end > destination_bytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "GPU target range [{offset}..{end}) exceeds region length {destination_bytes}"
                    )));
                }
                if nbytes == 0 {
                    continue;
                }
                resolved.push(ResolvedGpuTarget {
                    id,
                    offset,
                    nbytes,
                    is_pinned: guard.is_pinned_cached(id),
                });
            }
        }
        if resolved.len() > 1 {
            resolved.sort_unstable_by_key(|target| target.offset);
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
        targets: &[ResolvedGpuTarget],
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        outer_synchronize: &mut StreamSynchronizeGuard<'_>,
    ) -> Result<u64> {
        let mut last_ticket = 0u64;
        let mut copies: Vec<PinnedCopy> = Vec::with_capacity(targets.len());
        let mut leases: Vec<EntryReadLease<'_>> = Vec::with_capacity(targets.len());
        let mut fallbacks: Vec<ResolvedGpuTarget> = Vec::new();
        {
            let mut guard = self.cache.lock();
            for &target in targets {
                if let Some(source_host) = guard.lookup_pinned_hit(target.id, target.nbytes) {
                    leases.push(EntryReadLease::acquire(&self.cache, &mut guard, target.id));
                    copies.push(PinnedCopy {
                        id: target.id,
                        destination_gpu_pointer: destination_gpu_pointer + target.offset,
                        source_host,
                        size_bytes: target.nbytes,
                    });
                } else {
                    fallbacks.push(target);
                }
            }
        }
        if !copies.is_empty() {
            // SAFETY: Every `PinnedCopy` lies in caller's verified disjoint GPU region and is
            // guarded by a matching `EntryReadLease` in `leases`.
            let ticket =
                unsafe { self.submit_pinned_h2d_batch(&copies, leases, stream, ticket_ring)? };
            if ticket != 0 {
                outer_synchronize.arm();
                last_ticket = last_ticket.max(ticket);
            }
        }
        for target in fallbacks {
            // SAFETY: `[destination_gpu_pointer + target.offset .. +target.nbytes)` lies inside
            // caller's GPU region.
            let ticket = unsafe {
                self.transfer_to_gpu_with_ring(
                    target.id,
                    destination_gpu_pointer + target.offset,
                    stream,
                    ticket_ring,
                )?
            };
            if ticket != 0 {
                outer_synchronize.arm();
                last_ticket = last_ticket.max(ticket);
            }
        }
        Ok(last_ticket)
    }
}
