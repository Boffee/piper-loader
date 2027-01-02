//! Deterministic CPU GPU-side doorbell simulator for `FakeGpuRuntime` tests.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

use super::MailboxStager;
use super::wire::{
    MAILBOX_OFFSET_ACK_SEQUENCE, MAILBOX_OFFSET_DONE_SEQUENCE, MAILBOX_OFFSET_FETCH_ENTRIES,
    MAILBOX_OFFSET_FLAGS, MAILBOX_OFFSET_FREE_GENERATION, MAILBOX_OFFSET_NUM_EVICT,
    MAILBOX_OFFSET_NUM_FETCH, MAILBOX_OFFSET_NUM_SLABS, MAILBOX_OFFSET_REQUEST_SEQUENCE,
    MAILBOX_OFFSET_STATUS, MAILBOX_OFFSET_TAG, SlotView,
};
use super::worker::TargetKind;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuBackendKind;

/// Write Cacheline 0 metadata plus `fetch_entries`, `promoted_flags`, and `evict_entries`.
///
/// # Safety
/// Caller guarantees exclusive ownership of `slot` until `request_sequence` Release,
/// `fetch_entries.len() <= slot.max_entries`, `evict_entries.len() <= slot.max_entries`,
/// and `promoted_flags.is_empty() || promoted_flags.len() == fetch_entries.len()`.
unsafe fn write_simulation_request(
    slot: SlotView,
    tag: i32,
    num_slabs: usize,
    fetch_entries: &[i32],
    evict_entries: &[i32],
    promoted_flags: &[u8],
) {
    // SAFETY: Caller guarantees exclusive ownership of `slot` until `request_sequence` Release.
    unsafe {
        *((slot.base + MAILBOX_OFFSET_NUM_FETCH) as *mut i32) = fetch_entries.len() as i32;
        *((slot.base + MAILBOX_OFFSET_NUM_EVICT) as *mut i32) = evict_entries.len() as i32;
        *((slot.base + MAILBOX_OFFSET_NUM_SLABS) as *mut i32) = num_slabs as i32;
        *((slot.base + MAILBOX_OFFSET_TAG) as *mut i32) = tag;
        *((slot.base + MAILBOX_OFFSET_FLAGS) as *mut i32) = 0;
        if !fetch_entries.is_empty() {
            std::ptr::copy_nonoverlapping(
                fetch_entries.as_ptr(),
                (slot.base + MAILBOX_OFFSET_FETCH_ENTRIES) as *mut i32,
                fetch_entries.len(),
            );
            let flags_destination = (slot.base + slot.offset_promoted_flags) as *mut u8;
            if promoted_flags.is_empty() {
                std::ptr::write_bytes(flags_destination, 0, fetch_entries.len());
            } else {
                std::ptr::copy_nonoverlapping(
                    promoted_flags.as_ptr(),
                    flags_destination,
                    promoted_flags.len(),
                );
            }
        }
        if !evict_entries.is_empty() {
            std::ptr::copy_nonoverlapping(
                evict_entries.as_ptr(),
                (slot.base + slot.offset_evict_entries) as *mut i32,
                evict_entries.len(),
            );
        }
    }
}

#[derive(Clone, Copy)]
enum SimulatedCopyDirection {
    EvictToRing,
    FetchFromRing,
}

/// Copy one simulated slab direction (`EvictToRing`: CPU source -> ring dest; `FetchFromRing`: ring src -> CPU dest).
///
/// # Safety
/// `ring_row` must be 8-byte aligned and point to `entries.len()` initialized `u64`
/// `FakeGpuRuntime` host pointers (published before `ack_sequence` Release), each nonzero
/// pointer valid for `nbytes` bytes and kept live by `_buffers_keep`/worker pin.
/// `caller_pointers.len()` must equal `entries.len()`, and every nonzero entry in
/// `caller_pointers` must be valid for `nbytes` bytes in the respective direction and
/// non-overlapping with its paired ring buffer.
unsafe fn copy_simulated_slab_pointers(
    ring_row: *const u64,
    nbytes: usize,
    entries: &[i32],
    caller_pointers: &[usize],
    direction: SimulatedCopyDirection,
) {
    debug_assert_eq!(entries.len(), caller_pointers.len());
    if nbytes == 0 {
        return;
    }
    for (position, (&raw_id, &caller_pointer)) in entries.iter().zip(caller_pointers).enumerate() {
        if raw_id < 0 || caller_pointer == 0 {
            continue;
        }
        // SAFETY: `ring_row.add(position)` was published before `ack_sequence` Release.
        let ring_pointer = unsafe { *ring_row.add(position) };
        if ring_pointer == 0 {
            continue;
        }
        let (source, destination) = match direction {
            SimulatedCopyDirection::EvictToRing => {
                (caller_pointer as *const u8, ring_pointer as *mut u8)
            }
            SimulatedCopyDirection::FetchFromRing => {
                (ring_pointer as *const u8, caller_pointer as *mut u8)
            }
        };
        // SAFETY: On `FakeGpuRuntime`, `device_pointer == host_pointer`; `_buffers_keep`/worker
        // pin keeps `ring_pointer` live and caller guarantees `caller_pointer` is valid and
        // non-overlapping for `nbytes` bytes.
        unsafe { std::ptr::copy_nonoverlapping(source, destination, nbytes) };
    }
}

impl MailboxStager {
    fn validate_simulation_target_slab_bytes(
        &self,
        tag: i32,
        slab_copy_bytes: &[usize],
    ) -> Result<bool> {
        let Some(target) = self.shared.get_target(tag) else {
            return Ok(false);
        };
        for (slab_index, &nbytes) in slab_copy_bytes.iter().enumerate() {
            let target_max = match target.as_ref() {
                TargetKind::WeightSlabs { slabs } => {
                    slabs.get(slab_index).map_or(0, |slab| slab.entry_bytes)
                }
                TargetKind::RowTable {
                    field_aligned_strides,
                    ..
                } => field_aligned_strides.get(slab_index).copied().unwrap_or(0),
                TargetKind::ExclusiveState { state_map } => {
                    if slab_index == 0 {
                        state_map.entry_bytes
                    } else {
                        0
                    }
                }
            };
            if nbytes > target_max {
                return Err(LoaderError::InvalidArgument(format!(
                    "slab_copy_bytes[{slab_index}] ({nbytes}) exceeds registered target slab size ({target_max})"
                )));
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_simulation_exchange(
        &self,
        tag: i32,
        fetch_entries: &[i32],
        evict_entries: &[i32],
        promoted_flags: &[u8],
        slab_copy_bytes: &[usize],
        fetch_destination_pointers: &[Vec<usize>],
        evict_source_pointers: &[Vec<usize>],
    ) -> Result<bool> {
        if self.runtime.backend() != GpuBackendKind::Fake {
            return Err(LoaderError::InvalidArgument(
                "simulate_gpu_exchange is only supported on FakeGpuRuntime".into(),
            ));
        }
        self.validate_status()?;
        if !promoted_flags.is_empty() && promoted_flags.len() != fetch_entries.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "promoted_flags len ({}) must be empty or match fetch_entries len ({})",
                promoted_flags.len(),
                fetch_entries.len()
            )));
        }
        let num_slabs = slab_copy_bytes.len();
        if num_slabs == 0 || num_slabs > self.shared.max_slabs {
            return Err(LoaderError::InvalidArgument(format!(
                "invalid num_slabs {num_slabs}"
            )));
        }
        if fetch_entries.len() > self.shared.max_entries
            || evict_entries.len() > self.shared.max_entries
        {
            return Err(LoaderError::InvalidArgument(
                "simulate_gpu_exchange entries exceed max_entries".into(),
            ));
        }
        for (label, entries, pointers) in [
            (
                "fetch_destination_pointers",
                fetch_entries,
                fetch_destination_pointers,
            ),
            (
                "evict_source_pointers",
                evict_entries,
                evict_source_pointers,
            ),
        ] {
            if !entries.is_empty() {
                if pointers.len() != num_slabs {
                    return Err(LoaderError::InvalidArgument(format!(
                        "{label} len ({}) != num_slabs ({num_slabs})",
                        pointers.len()
                    )));
                }
                for (slab_index, row) in pointers.iter().enumerate() {
                    if row.len() != entries.len() {
                        return Err(LoaderError::InvalidArgument(format!(
                            "{label}[{slab_index}] len ({}) != entries len ({})",
                            row.len(),
                            entries.len()
                        )));
                    }
                }
            }
        }
        for (slab_index, &nbytes) in slab_copy_bytes.iter().enumerate() {
            let fetch_max = self
                .shared
                .bounce_fetch
                .slab_strides
                .get(slab_index)
                .copied()
                .unwrap_or(0);
            if nbytes > fetch_max {
                return Err(LoaderError::InvalidArgument(format!(
                    "slab_copy_bytes[{slab_index}] ({nbytes}) exceeds bounce fetch stride ({fetch_max})"
                )));
            }
            if !evict_entries.is_empty()
                && let Some(bounce_evict) = &self.shared.bounce_evict
            {
                let evict_max = bounce_evict
                    .slab_strides
                    .get(slab_index)
                    .copied()
                    .unwrap_or(0);
                if nbytes > evict_max {
                    return Err(LoaderError::InvalidArgument(format!(
                        "slab_copy_bytes[{slab_index}] ({nbytes}) exceeds bounce evict stride ({evict_max})"
                    )));
                }
            }
        }
        self.validate_simulation_target_slab_bytes(tag, slab_copy_bytes)
    }

    /// Execute one GPU-side doorbell round-trip on CPU for deterministic `FakeGpuRuntime`
    /// testing (exercises the real ring buffer, worker thread, zero-copy/bounce paths,
    /// `promoted_flags`, and error latching without GPU hardware).
    ///
    /// # Safety
    /// Every nonzero pointer in `fetch_destination_pointers[s][i]` must point to a writable CPU
    /// buffer of `slab_copy_bytes[s]` bytes, and every nonzero pointer in
    /// `evict_source_pointers[s][i]` must point to a readable CPU buffer of `slab_copy_bytes[s]`
    /// bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn simulate_gpu_exchange(
        &self,
        tag: i32,
        fetch_entries: &[i32],
        evict_entries: &[i32],
        promoted_flags: &[u8],
        slab_copy_bytes: &[usize],
        fetch_destination_pointers: &[Vec<usize>],
        evict_source_pointers: &[Vec<usize>],
    ) -> Result<()> {
        let tag_validated = self.validate_simulation_exchange(
            tag,
            fetch_entries,
            evict_entries,
            promoted_flags,
            slab_copy_bytes,
            fetch_destination_pointers,
            evict_source_pointers,
        )?;
        let num_slabs = slab_copy_bytes.len();

        let buffers_keep = {
            let guard = self.shared.active.lock();
            guard
                .as_ref()
                .filter(|_| !self.is_closed())
                .map(|active| Arc::clone(&active.buffers))
        };
        let Some(_buffers_keep) = buffers_keep else {
            return Err(LoaderError::State("MailboxStager is closed".into()));
        };
        if self.shared.is_aborting() {
            self.validate_status()?;
            return Err(LoaderError::State("MailboxStager is aborted".into()));
        }
        let sequence = self.simulation_sequence.fetch_add(1, Ordering::Relaxed);
        let slot_index = ((sequence - 1) % (self.shared.num_slots as i64)) as usize;
        let slot_generation = (sequence - 1) / (self.shared.num_slots as i64);
        let slot = self.shared.get_slot_view(slot_index);

        if slot_generation > 0 {
            let free_pointer = slot.get_atomic_i64(MAILBOX_OFFSET_FREE_GENERATION);
            while free_pointer.load(Ordering::Acquire) < slot_generation {
                if self.shared.is_stopped() {
                    return Err(LoaderError::State(
                        "MailboxStager closed during exchange".into(),
                    ));
                }
                thread::yield_now();
            }
        }

        // SAFETY: `FakeGpuRuntime` host memory is kept alive by `_buffers_keep` and exclusively
        // owned by this GPU simulator until `request_sequence` is published with Release.
        unsafe {
            write_simulation_request(
                slot,
                tag,
                num_slabs,
                fetch_entries,
                evict_entries,
                promoted_flags,
            );
        }

        slot.get_atomic_i64(MAILBOX_OFFSET_REQUEST_SEQUENCE)
            .store(sequence, Ordering::Release);

        while slot
            .get_atomic_i64(MAILBOX_OFFSET_ACK_SEQUENCE)
            .load(Ordering::Acquire)
            != sequence
        {
            if self.shared.is_stopped() {
                return Err(LoaderError::State(
                    "MailboxStager closed during exchange".into(),
                ));
            }
            thread::yield_now();
        }
        let status = slot
            .get_atomic_i32(MAILBOX_OFFSET_STATUS)
            .load(Ordering::Relaxed);
        if status != 0 {
            self.validate_status()?;
            return Err(LoaderError::State(format!(
                "HostMailbox request {sequence} failed with status {status}"
            )));
        }

        // Guard against TOCTOU where a concurrently registered `tag` appeared between
        // `validate_simulation_exchange` and worker resolution with smaller slab sizes than
        // `slab_copy_bytes`: complete `done_sequence` cleanly without issuing OOB copies.
        let copy_validation = if tag_validated {
            Ok(())
        } else {
            self.validate_simulation_target_slab_bytes(tag, slab_copy_bytes)
                .and_then(|found| {
                    if found {
                        Ok(())
                    } else {
                        Err(LoaderError::State(format!(
                            "HostMailbox request {sequence} resolved unregistered target tag {tag}"
                        )))
                    }
                })
        };

        if copy_validation.is_ok() {
            // Simulate GPU D2H first, then H2D (exact same order as `exchange.py`!).
            for (slab_index, &nbytes) in slab_copy_bytes.iter().enumerate() {
                let row_offset = slab_index * self.shared.max_entries;
                if !evict_entries.is_empty() {
                    // SAFETY: Pointers validated above and published before `ack_sequence` Release.
                    unsafe {
                        let ring_row = ((slot.base + slot.offset_destination_pointers)
                            as *const u64)
                            .add(row_offset);
                        copy_simulated_slab_pointers(
                            ring_row,
                            nbytes,
                            evict_entries,
                            &evict_source_pointers[slab_index],
                            SimulatedCopyDirection::EvictToRing,
                        );
                    }
                }
                if !fetch_entries.is_empty() {
                    // SAFETY: Pointers validated above and published before `ack_sequence` Release.
                    unsafe {
                        let ring_row = ((slot.base + slot.offset_source_pointers) as *const u64)
                            .add(row_offset);
                        copy_simulated_slab_pointers(
                            ring_row,
                            nbytes,
                            fetch_entries,
                            &fetch_destination_pointers[slab_index],
                            SimulatedCopyDirection::FetchFromRing,
                        );
                    }
                }
            }
        }

        slot.get_atomic_i64(MAILBOX_OFFSET_DONE_SEQUENCE)
            .store(sequence, Ordering::Release);
        while slot
            .get_atomic_i64(MAILBOX_OFFSET_FREE_GENERATION)
            .load(Ordering::Acquire)
            < slot_generation + 1
        {
            if self.shared.is_stopped() {
                return Err(LoaderError::State(
                    "MailboxStager closed during exchange".into(),
                ));
            }
            thread::yield_now();
        }
        copy_validation?;
        self.validate_status()
    }
}
