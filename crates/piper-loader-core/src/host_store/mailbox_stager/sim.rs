//! Deterministic CPU GPU-side doorbell simulator for `FakeGpuRuntime` tests.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

use super::MailboxStager;
use super::worker::TargetKind;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuBackendKind;

/// Copy one simulated slab direction (`evict_to_ring`: CPU source -> ring dest; else ring src -> CPU dest).
///
/// # Safety
/// `ring_row` must be 8B-aligned with `entries.len()` initialized `FakeGpuRuntime` host pointers
/// (published before `ack_sequence` Release), each valid for `nbytes` bytes; `caller_pointers`
/// must match `entries.len()` with valid non-overlapping `nbytes` buffers for each nonzero pointer.
unsafe fn copy_simulated_slab(
    ring_row: *const u64,
    nbytes: usize,
    entries: &[i32],
    caller_pointers: &[usize],
    evict_to_ring: bool,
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
        let (src, dst) = if evict_to_ring {
            (caller_pointer as *const u8, ring_pointer as *mut u8)
        } else {
            (ring_pointer as *const u8, caller_pointer as *mut u8)
        };
        // SAFETY: On `FakeGpuRuntime`, `device_pointer == host_pointer`; caller and worker keep
        // both buffers live and non-overlapping for `nbytes` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, nbytes) };
    }
}

impl MailboxStager {
    fn wait_slot(&self, ready: impl Fn() -> bool) -> Result<()> {
        while !ready() {
            if self.shared.is_stopped() {
                return Err(LoaderError::State(
                    "MailboxStager closed during exchange".into(),
                ));
            }
            thread::yield_now();
        }
        Ok(())
    }

    fn validate_target_slab_bytes(&self, tag: i32, slab_copy_bytes: &[usize]) -> Result<bool> {
        let Some(target) = self.shared.get_target(tag) else {
            return Ok(false);
        };
        for (slab_index, &nbytes) in slab_copy_bytes.iter().enumerate() {
            let limit = match target.as_ref() {
                TargetKind::WeightSlabs { slabs } => {
                    slabs.get(slab_index).map_or(0, |s| s.entry_bytes)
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
            if nbytes > limit {
                return Err(LoaderError::InvalidArgument(format!(
                    "slab_copy_bytes[{slab_index}] ({nbytes}) exceeds registered target slab size ({limit})"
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
        let max_entries = self.shared.layout.max_entries;
        if num_slabs == 0 || num_slabs > self.shared.max_slabs {
            return Err(LoaderError::InvalidArgument(format!(
                "invalid num_slabs {num_slabs}"
            )));
        }
        if fetch_entries.len() > max_entries || evict_entries.len() > max_entries {
            return Err(LoaderError::InvalidArgument(
                "simulate_gpu_exchange entries exceed max_entries".into(),
            ));
        }
        for (label, entries, pointers, bounce) in [
            (
                "fetch_destination_pointers",
                fetch_entries,
                fetch_destination_pointers,
                Some(&self.shared.bounce_fetch),
            ),
            (
                "evict_source_pointers",
                evict_entries,
                evict_source_pointers,
                self.shared.bounce_evict.as_ref(),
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
            if let Some(layout) = bounce
                && (!entries.is_empty() || std::ptr::eq(layout, &self.shared.bounce_fetch))
            {
                for (slab_index, &nbytes) in slab_copy_bytes.iter().enumerate() {
                    let limit = layout.slab_strides.get(slab_index).copied().unwrap_or(0);
                    if nbytes > limit {
                        return Err(LoaderError::InvalidArgument(format!(
                            "slab_copy_bytes[{slab_index}] ({nbytes}) exceeds bounce stride ({limit})"
                        )));
                    }
                }
            }
        }
        self.validate_target_slab_bytes(tag, slab_copy_bytes)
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
        let buffers_keep = self
            .shared
            .active
            .lock()
            .as_ref()
            .filter(|_| !self.is_closed())
            .map(|active| Arc::clone(&active.buffers));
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
            self.wait_slot(|| slot.read_free_generation() >= slot_generation)?;
        }
        // SAFETY: `_buffers_keep` keeps the ring live; exclusive slot ownership until Release.
        unsafe {
            slot.write_request(
                tag,
                slab_copy_bytes.len(),
                fetch_entries,
                evict_entries,
                promoted_flags,
            );
        }
        slot.write_request_sequence(sequence);
        self.wait_slot(|| slot.read_ack_sequence() == sequence)?;

        let status = slot.read_status();
        if status != 0 {
            self.validate_status()?;
            return Err(LoaderError::State(format!(
                "HostMailbox request {sequence} failed with status {status}"
            )));
        }

        // Guard against TOCTOU where a concurrently registered `tag` appeared between
        // pre-validation and worker resolution with smaller slab sizes: complete `done_sequence`
        // cleanly without issuing OOB copies.
        let copy_validation = if tag_validated {
            Ok(())
        } else {
            match self.validate_target_slab_bytes(tag, slab_copy_bytes) {
                Ok(true) => Ok(()),
                Ok(false) => Err(LoaderError::State(format!(
                    "HostMailbox request {sequence} resolved unregistered target tag {tag}"
                ))),
                Err(error) => Err(error),
            }
        };

        if copy_validation.is_ok() {
            // Simulate GPU D2H first, then H2D (exact same order as `exchange.py`).
            for (entries, pointers, ring_offset, evict_to_ring) in [
                (
                    evict_entries,
                    evict_source_pointers,
                    slot.layout.offset_destination_pointers,
                    true,
                ),
                (
                    fetch_entries,
                    fetch_destination_pointers,
                    slot.layout.offset_source_pointers,
                    false,
                ),
            ] {
                if entries.is_empty() {
                    continue;
                }
                for (slab_index, &nbytes) in slab_copy_bytes.iter().enumerate() {
                    // SAFETY: Pointers validated above and published before `ack_sequence` Release.
                    unsafe {
                        let ring_row = ((slot.base + ring_offset) as *const u64)
                            .add(slab_index * slot.layout.max_entries);
                        copy_simulated_slab(
                            ring_row,
                            nbytes,
                            entries,
                            &pointers[slab_index],
                            evict_to_ring,
                        );
                    }
                }
            }
        }

        slot.write_done_sequence(sequence);
        self.wait_slot(|| slot.read_free_generation() > slot_generation)?;
        copy_validation?;
        self.validate_status()
    }
}
