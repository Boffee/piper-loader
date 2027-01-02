//! Binary wire ABI constants, slot layout, `BounceLayout`, and `SlotView`
//! matching `piper_kernels.cache.HostMailbox`.

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicI64, Ordering};

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{GpuRuntime, MappedHostBuffer};

pub(super) const MAILBOX_ALIGNMENT: usize = 64;
pub(super) const MAILBOX_MIN_SLOTS: usize = 2;
pub(super) const MAILBOX_MAX_SLOTS: usize = 64;
pub(super) const MAILBOX_MIN_ENTRIES: usize = 16;
pub(super) const MAILBOX_MAX_ENTRIES: usize = 2048;
pub(super) const MAILBOX_MAX_SLABS: usize = 16;

/// Packed `int64` GPU->CPU fault word encoding at `ring[num_slots * slot_stride_bytes]`:
/// `0` = healthy, nonzero = `(sequence << MAILBOX_FAULT_SEQ_SHIFT) | fault_code`.
pub(super) const MAILBOX_FAULT_SEQ_SHIFT: u32 = 8;
pub(super) const MAILBOX_FAULT_ACK_TIMEOUT: u8 = 1;
pub(super) const MAILBOX_FAULT_FREE_GEN_TIMEOUT: u8 = 2;
pub(super) const MAILBOX_FAULT_HOST_STATUS: u8 = 3;
pub(super) const MAILBOX_FAULT_ACTIVE_IN_FLIGHT: u8 = 4;
pub(super) const MAILBOX_FAULT_INVALID_PENDING: u8 = 5;

/// Decode a nonzero GPU fault trailer word into a human-readable diagnostic message.
#[must_use]
pub(super) fn parse_mailbox_fault(word: i64) -> Option<String> {
    if word == 0 {
        return None;
    }
    let sequence = word >> MAILBOX_FAULT_SEQ_SHIFT;
    let code = (word as u64 & 0xff) as u8;
    let name = match code {
        MAILBOX_FAULT_ACK_TIMEOUT => "ack_timeout",
        MAILBOX_FAULT_FREE_GEN_TIMEOUT => "free_gen_timeout",
        MAILBOX_FAULT_HOST_STATUS => "host_status",
        MAILBOX_FAULT_ACTIVE_IN_FLIGHT => "active_in_flight",
        MAILBOX_FAULT_INVALID_PENDING => "invalid_pending",
        _ => "unknown",
    };
    Some(format!(
        "GPU HostMailbox fault {name} (code={code}, sequence={sequence})"
    ))
}

pub(super) const MAILBOX_OFFSET_REQUEST_SEQUENCE: usize = 0;
pub(super) const MAILBOX_OFFSET_NUM_FETCH: usize = 8;
pub(super) const MAILBOX_OFFSET_NUM_EVICT: usize = 12;
pub(super) const MAILBOX_OFFSET_NUM_SLABS: usize = 16;
pub(super) const MAILBOX_OFFSET_TAG: usize = 20;
pub(super) const MAILBOX_OFFSET_FLAGS: usize = 24;
pub(super) const MAILBOX_OFFSET_ACK_SEQUENCE: usize = 64;
pub(super) const MAILBOX_OFFSET_STATUS: usize = 72;
pub(super) const MAILBOX_OFFSET_DONE_SEQUENCE: usize = 128;
pub(super) const MAILBOX_OFFSET_FREE_GENERATION: usize = 192;
pub(super) const MAILBOX_OFFSET_FETCH_ENTRIES: usize = 256;

#[inline]
pub(super) const fn align_up(value: usize, alignment: usize) -> Option<usize> {
    match value.checked_add(alignment - 1) {
        Some(rounded) => Some(rounded & !(alignment - 1)),
        None => None,
    }
}

/// Compute `(offset_evict_entries, offset_promoted_flags, offset_source_pointers,
/// offset_destination_pointers, slot_stride_bytes)` matching
/// `piper_kernels.cache.host_mailbox_specs(num_slots, max_items, max_slabs)`.
#[must_use]
pub(super) fn compute_mailbox_slot_layout(
    max_entries: usize,
    max_slabs: usize,
) -> (usize, usize, usize, usize, usize) {
    let entries_raw = max_entries.checked_mul(4).expect("mailbox layout overflow");
    let entries_bytes = align_up(entries_raw, MAILBOX_ALIGNMENT).expect("mailbox layout overflow");
    let promoted_bytes = align_up(max_entries, MAILBOX_ALIGNMENT).expect("mailbox layout overflow");
    let pointers_raw = max_slabs
        .checked_mul(max_entries)
        .and_then(|count| count.checked_mul(8))
        .expect("mailbox layout overflow");
    let pointers_bytes =
        align_up(pointers_raw, MAILBOX_ALIGNMENT).expect("mailbox layout overflow");
    let offset_evict = MAILBOX_OFFSET_FETCH_ENTRIES
        .checked_add(entries_bytes)
        .expect("mailbox layout overflow");
    let offset_promoted = offset_evict
        .checked_add(entries_bytes)
        .expect("mailbox layout overflow");
    let offset_source = offset_promoted
        .checked_add(promoted_bytes)
        .expect("mailbox layout overflow");
    let offset_destination = offset_source
        .checked_add(pointers_bytes)
        .expect("mailbox layout overflow");
    let stride = offset_destination
        .checked_add(pointers_bytes)
        .expect("mailbox layout overflow");
    (
        offset_evict,
        offset_promoted,
        offset_source,
        offset_destination,
        stride,
    )
}

/// Compute `(offset_fault, ring_bytes)` for a ring of `num_slots` slots plus the trailing
/// 64-byte GPU->CPU fault cacheline matching `piper_kernels.cache.host_mailbox_specs`.
#[must_use]
pub(super) const fn compute_mailbox_ring_bytes(
    num_slots: usize,
    slot_stride_bytes: usize,
) -> Option<(usize, usize)> {
    let Some(offset_fault) = slot_stride_bytes.checked_mul(num_slots) else {
        return None;
    };
    let Some(ring_bytes) = offset_fault.checked_add(MAILBOX_ALIGNMENT) else {
        return None;
    };
    Some((offset_fault, ring_bytes))
}

pub(super) struct BounceLayout {
    pub(super) host_pointer: usize,
    pub(super) device_pointer: u64,
    pub(super) size_bytes: usize,
    pub(super) slab_offsets: Vec<usize>,
    pub(super) slab_strides: Vec<usize>,
    pub(super) max_entries: usize,
}

impl BounceLayout {
    pub(super) fn allocate(
        runtime: &Arc<dyn GpuRuntime>,
        device_id: i32,
        max_slab_bytes: &[usize],
        max_entries: usize,
    ) -> Result<(MappedHostBuffer, Self)> {
        let mut slab_offsets = Vec::with_capacity(max_slab_bytes.len());
        let mut slab_strides = Vec::with_capacity(max_slab_bytes.len());
        let mut cursor = 0usize;
        for &raw_slab_bytes in max_slab_bytes {
            let stride = align_up(raw_slab_bytes.max(MAILBOX_ALIGNMENT), MAILBOX_ALIGNMENT)
                .ok_or_else(|| LoaderError::InvalidArgument("bounce stride overflow".into()))?;
            let slab_total = stride.checked_mul(max_entries).ok_or_else(|| {
                LoaderError::InvalidArgument("bounce region size overflow".into())
            })?;
            slab_offsets.push(cursor);
            slab_strides.push(stride);
            cursor = cursor.checked_add(slab_total).ok_or_else(|| {
                LoaderError::InvalidArgument("bounce region total overflow".into())
            })?;
        }
        let allocated_bytes = cursor.max(MAILBOX_ALIGNMENT);
        let buffer = MappedHostBuffer::allocate(Arc::clone(runtime), allocated_bytes)?;
        let device_pointer = buffer.get_device_pointer(device_id)? as u64;
        let layout = Self {
            host_pointer: buffer.host_pointer(),
            device_pointer,
            size_bytes: buffer.size_bytes(),
            slab_offsets,
            slab_strides,
            max_entries,
        };
        Ok((buffer, layout))
    }

    #[inline]
    pub(super) fn get_bounce_pointers(
        &self,
        slab: usize,
        index: usize,
    ) -> Result<(*mut u8, u64, usize)> {
        if slab >= self.slab_offsets.len() || index >= self.max_entries {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce slot ({slab}, {index}) out of bounds ({}, {})",
                self.slab_offsets.len(),
                self.max_entries
            )));
        }
        let stride = self.slab_strides[slab];
        let offset = self.slab_offsets[slab] + index * stride;
        debug_assert!(offset + stride <= self.size_bytes);
        Ok((
            (self.host_pointer + offset) as *mut u8,
            self.device_pointer + offset as u64,
            stride,
        ))
    }
}

/// Per-slot raw pointer view over one 64B-aligned ring slot in `MappedHostBuffer`.
///
/// # Safety invariant
/// Every offset is validated against `slot_stride_bytes` and 64B/8B/4B aligned by
/// [`compute_mailbox_slot_layout`]. Atomic accesses on `request_sequence`, `ack_sequence`,
/// `done_sequence`, `free_generation`, and `status` synchronize GPU <-> CPU visibility across PCIe.
#[derive(Clone, Copy)]
pub(super) struct SlotView {
    pub(super) base: usize,
    pub(super) offset_evict_entries: usize,
    pub(super) offset_promoted_flags: usize,
    pub(super) offset_source_pointers: usize,
    pub(super) offset_destination_pointers: usize,
    pub(super) max_entries: usize,
}

impl SlotView {
    #[inline]
    pub(super) fn from_parts(
        base: usize,
        offset_evict_entries: usize,
        offset_promoted_flags: usize,
        offset_source_pointers: usize,
        offset_destination_pointers: usize,
        max_entries: usize,
    ) -> Self {
        Self {
            base,
            offset_evict_entries,
            offset_promoted_flags,
            offset_source_pointers,
            offset_destination_pointers,
            max_entries,
        }
    }

    #[inline]
    pub(super) fn get_atomic_i64(&self, offset: usize) -> &AtomicI64 {
        // SAFETY: `self.base` is 64B-aligned (`slot_stride_bytes` is a multiple of 64B from a
        // 128B-aligned `MappedHostBuffer`) and `offset` is a 64B-aligned cacheline offset within
        // the live ring slot (satisfying 8B alignment for `AtomicI64`).
        unsafe { AtomicI64::from_ptr((self.base + offset) as *mut i64) }
    }

    #[inline]
    pub(super) fn get_atomic_i32(&self, offset: usize) -> &AtomicI32 {
        // SAFETY: `self.base + offset` is 4B-aligned within the live ring slot.
        unsafe { AtomicI32::from_ptr((self.base + offset) as *mut i32) }
    }

    #[inline]
    pub(super) fn read_request_sequence(&self) -> i64 {
        self.get_atomic_i64(MAILBOX_OFFSET_REQUEST_SEQUENCE)
            .load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn read_done_sequence(&self) -> i64 {
        self.get_atomic_i64(MAILBOX_OFFSET_DONE_SEQUENCE)
            .load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn write_ack(&self, sequence: i64, status: i32) {
        self.get_atomic_i32(MAILBOX_OFFSET_STATUS)
            .store(status, Ordering::Relaxed);
        self.get_atomic_i64(MAILBOX_OFFSET_ACK_SEQUENCE)
            .store(sequence, Ordering::Release);
    }

    #[inline]
    pub(super) fn write_free_generation(&self, next_generation: i64) {
        self.get_atomic_i64(MAILBOX_OFFSET_FREE_GENERATION)
            .store(next_generation, Ordering::Release);
    }

    #[inline]
    pub(super) fn read_header(&self) -> (i32, i32, i32, i32, i32) {
        // SAFETY: Called only after `read_request_sequence()` Acquire fence observed GPU's Release
        // store; GPU does not write Cacheline 0 again until CPU writes `free_generation`.
        unsafe {
            let num_fetch = *((self.base + MAILBOX_OFFSET_NUM_FETCH) as *const i32);
            let num_evict = *((self.base + MAILBOX_OFFSET_NUM_EVICT) as *const i32);
            let num_slabs = *((self.base + MAILBOX_OFFSET_NUM_SLABS) as *const i32);
            let tag = *((self.base + MAILBOX_OFFSET_TAG) as *const i32);
            let flags = *((self.base + MAILBOX_OFFSET_FLAGS) as *const i32);
            (num_fetch, num_evict, num_slabs, tag, flags)
        }
    }

    #[inline]
    fn read_slot_span<T: Copy>(&self, offset: usize, num_entries: usize, output: &mut Vec<T>) {
        output.clear();
        if num_entries == 0 {
            return;
        }
        debug_assert!(num_entries <= self.max_entries);
        debug_assert!((self.base + offset).is_multiple_of(std::mem::align_of::<T>()));
        // SAFETY: Caller guarantees `num_entries <= max_entries`, `self.base + offset` is
        // 64B-aligned and valid for `num_entries` elements of `T`, and synchronized by
        // `request_sequence` Acquire load.
        let source =
            unsafe { std::slice::from_raw_parts((self.base + offset) as *const T, num_entries) };
        output.extend_from_slice(source);
    }

    #[inline]
    pub(super) fn read_promoted_flags(&self, num_entries: usize, output: &mut Vec<u8>) {
        self.read_slot_span(self.offset_promoted_flags, num_entries, output);
    }

    #[inline]
    pub(super) fn read_fetch_entries(&self, num_entries: usize, output: &mut Vec<i32>) {
        self.read_slot_span(MAILBOX_OFFSET_FETCH_ENTRIES, num_entries, output);
    }

    #[inline]
    pub(super) fn read_evict_entries(&self, num_entries: usize, output: &mut Vec<i32>) {
        self.read_slot_span(self.offset_evict_entries, num_entries, output);
    }

    #[inline]
    pub(super) fn write_source_pointer(&self, slab: usize, index: usize, pointer: u64) {
        // SAFETY: `slab < max_slabs && index < max_entries`; exclusive CPU ownership between
        // `request_sequence` and `ack_sequence`.
        unsafe {
            let destination = (self.base + self.offset_source_pointers) as *mut u64;
            *destination.add(slab * self.max_entries + index) = pointer;
        }
    }

    #[inline]
    pub(super) fn write_destination_pointer(&self, slab: usize, index: usize, pointer: u64) {
        // SAFETY: `slab < max_slabs && index < max_entries`; exclusive CPU ownership between
        // `request_sequence` and `ack_sequence`.
        unsafe {
            let destination = (self.base + self.offset_destination_pointers) as *mut u64;
            *destination.add(slab * self.max_entries + index) = pointer;
        }
    }
}
