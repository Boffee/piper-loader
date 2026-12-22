//! Binary wire ABI constants, slot layout, `BounceRegion`, and `SlotView`
//! matching `piper_kernels.cache.HostMailbox`.

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicI64, Ordering};

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{GpuRuntime, MappedHostBuffer};

pub const MAILBOX_ALIGNMENT: usize = 64;
pub const MAILBOX_MIN_SLOTS: usize = 2;
pub const MAILBOX_MAX_SLOTS: usize = 64;
pub const MAILBOX_MIN_ITEMS: usize = 16;
pub const MAILBOX_MAX_ITEMS: usize = 256;
pub const MAILBOX_MAX_SLABS: usize = 16;

pub const MAILBOX_OFF_REQ_SEQ: usize = 0;
pub const MAILBOX_OFF_NUM_FETCH: usize = 8;
pub const MAILBOX_OFF_NUM_EVICT: usize = 12;
pub const MAILBOX_OFF_NUM_SLABS: usize = 16;
pub const MAILBOX_OFF_TAG: usize = 20;
pub const MAILBOX_OFF_FLAGS: usize = 24;
pub const MAILBOX_OFF_PROMOTED_MASK: usize = 32; // [u64; 4] = 256 bits
pub const MAILBOX_OFF_ACK_SEQ: usize = 64;
pub const MAILBOX_OFF_STATUS: usize = 72;
pub const MAILBOX_OFF_DONE_SEQ: usize = 128;
pub const MAILBOX_OFF_FREE_GEN: usize = 192;
pub const MAILBOX_OFF_FETCH_ITEMS: usize = 256;

#[inline]
pub(super) const fn align_up(value: usize, align: usize) -> Option<usize> {
    match value.checked_add(align - 1) {
        Some(v) => Some(v & !(align - 1)),
        None => None,
    }
}

/// Compute `(off_evict_items, off_src_ptrs, off_dst_ptrs, slot_stride_bytes)` matching
/// `piper_kernels.cache.host_mailbox_specs(num_slots, max_items, max_slabs)`.
#[must_use]
pub fn mailbox_slot_layout(max_items: usize, max_slabs: usize) -> (usize, usize, usize, usize) {
    let items_raw = max_items.checked_mul(4).expect("mailbox layout overflow");
    let items_bytes = align_up(items_raw, MAILBOX_ALIGNMENT).expect("mailbox layout overflow");
    let ptrs_raw = max_slabs
        .checked_mul(max_items)
        .and_then(|n| n.checked_mul(8))
        .expect("mailbox layout overflow");
    let ptrs_bytes = align_up(ptrs_raw, MAILBOX_ALIGNMENT).expect("mailbox layout overflow");
    let off_evict = MAILBOX_OFF_FETCH_ITEMS
        .checked_add(items_bytes)
        .expect("mailbox layout overflow");
    let off_src = off_evict
        .checked_add(items_bytes)
        .expect("mailbox layout overflow");
    let off_dst = off_src
        .checked_add(ptrs_bytes)
        .expect("mailbox layout overflow");
    let stride = off_dst
        .checked_add(ptrs_bytes)
        .expect("mailbox layout overflow");
    (off_evict, off_src, off_dst, stride)
}

#[inline]
pub(super) const fn promoted_bit(mask: &[u64; 4], idx: usize) -> bool {
    ((mask[idx >> 6] >> (idx & 63)) & 1) != 0
}

pub(super) struct BounceRegion {
    pub(super) host_ptr: usize,
    pub(super) dev_ptr: u64,
    pub(super) len: usize,
    pub(super) slab_offsets: Vec<usize>,
    pub(super) slab_strides: Vec<usize>,
    pub(super) max_items: usize,
}

impl BounceRegion {
    pub(super) fn allocate(
        runtime: &Arc<dyn GpuRuntime>,
        device_id: i32,
        max_slab_bytes: &[usize],
        max_items: usize,
    ) -> Result<(MappedHostBuffer, Self)> {
        let mut slab_offsets = Vec::with_capacity(max_slab_bytes.len());
        let mut slab_strides = Vec::with_capacity(max_slab_bytes.len());
        let mut cursor = 0usize;
        for &raw_sb in max_slab_bytes {
            let stride = align_up(raw_sb.max(MAILBOX_ALIGNMENT), MAILBOX_ALIGNMENT)
                .ok_or_else(|| LoaderError::InvalidArgument("bounce stride overflow".into()))?;
            let slab_total = stride.checked_mul(max_items).ok_or_else(|| {
                LoaderError::InvalidArgument("bounce region size overflow".into())
            })?;
            slab_offsets.push(cursor);
            slab_strides.push(stride);
            cursor = cursor.checked_add(slab_total).ok_or_else(|| {
                LoaderError::InvalidArgument("bounce region total overflow".into())
            })?;
        }
        let alloc_len = cursor.max(MAILBOX_ALIGNMENT);
        let buf = MappedHostBuffer::alloc(Arc::clone(runtime), alloc_len)?;
        let dev_ptr = buf.device_ptr(device_id)? as u64;
        let region = Self {
            host_ptr: buf.host_ptr(),
            dev_ptr,
            len: buf.size_bytes(),
            slab_offsets,
            slab_strides,
            max_items,
        };
        Ok((buf, region))
    }

    #[inline]
    pub(super) fn slot_ptrs(&self, slab: usize, idx: usize) -> Result<(*mut u8, u64, usize)> {
        if slab >= self.slab_offsets.len() || idx >= self.max_items {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce slot ({slab}, {idx}) out of bounds ({}, {})",
                self.slab_offsets.len(),
                self.max_items
            )));
        }
        let stride = self.slab_strides[slab];
        let off = self.slab_offsets[slab] + idx * stride;
        debug_assert!(off + stride <= self.len);
        Ok((
            (self.host_ptr + off) as *mut u8,
            self.dev_ptr + off as u64,
            stride,
        ))
    }

    #[inline]
    pub(super) fn slab_base_ptrs(&self, slab: usize) -> Result<(*mut u8, u64, usize)> {
        if slab >= self.slab_offsets.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce slab {slab} out of bounds ({})",
                self.slab_offsets.len()
            )));
        }
        let off = self.slab_offsets[slab];
        let total = self.slab_strides[slab] * self.max_items;
        Ok((
            (self.host_ptr + off) as *mut u8,
            self.dev_ptr + off as u64,
            total,
        ))
    }
}

/// Per-slot raw pointer view over one 64B-aligned ring slot in `MappedHostBuffer`.
///
/// # Safety invariant
/// Every offset is validated against `slot_stride_bytes` and 64B/8B/4B aligned by
/// [`mailbox_slot_layout`]. Atomic accesses on `req_seq`, `ack_seq`, `done_seq`,
/// `free_gen`, and `status` synchronize GPU <-> CPU visibility across PCIe.
#[derive(Clone, Copy)]
pub(super) struct SlotView {
    pub(super) base: usize,
    pub(super) off_evict_items: usize,
    pub(super) off_src_ptrs: usize,
    pub(super) off_dst_ptrs: usize,
    pub(super) max_items: usize,
}

impl SlotView {
    #[inline]
    pub(super) fn from_parts(
        base: usize,
        off_evict_items: usize,
        off_src_ptrs: usize,
        off_dst_ptrs: usize,
        max_items: usize,
    ) -> Self {
        Self {
            base,
            off_evict_items,
            off_src_ptrs,
            off_dst_ptrs,
            max_items,
        }
    }

    #[inline]
    pub(super) fn atomic_i64(&self, off: usize) -> &AtomicI64 {
        // SAFETY: `self.base` is 64B-aligned (`slot_stride_bytes` is a multiple of 64B from a
        // 128B-aligned `MappedHostBuffer`) and `off` is a 64B-aligned cacheline offset within the
        // live ring slot (satisfying 8B alignment for `AtomicI64`).
        unsafe { AtomicI64::from_ptr((self.base + off) as *mut i64) }
    }

    #[inline]
    pub(super) fn atomic_i32(&self, off: usize) -> &AtomicI32 {
        // SAFETY: `self.base + off` is 4B-aligned within the live ring slot.
        unsafe { AtomicI32::from_ptr((self.base + off) as *mut i32) }
    }

    #[inline]
    pub(super) fn read_req_seq(&self) -> i64 {
        self.atomic_i64(MAILBOX_OFF_REQ_SEQ).load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn read_done_seq(&self) -> i64 {
        self.atomic_i64(MAILBOX_OFF_DONE_SEQ)
            .load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn write_ack(&self, seq: i64, status: i32) {
        self.atomic_i32(MAILBOX_OFF_STATUS)
            .store(status, Ordering::Relaxed);
        self.atomic_i64(MAILBOX_OFF_ACK_SEQ)
            .store(seq, Ordering::Release);
    }

    #[inline]
    pub(super) fn write_free_gen(&self, next_gen: i64) {
        self.atomic_i64(MAILBOX_OFF_FREE_GEN)
            .store(next_gen, Ordering::Release);
    }

    #[inline]
    pub(super) fn read_header(&self) -> (i32, i32, i32, i32, i32, [u64; 4]) {
        // SAFETY: Called only after `read_req_seq()` Acquire fence observed GPU's Release
        // store; GPU does not write Cacheline 0 again until CPU writes `free_gen`.
        unsafe {
            let num_fetch = *((self.base + MAILBOX_OFF_NUM_FETCH) as *const i32);
            let num_evict = *((self.base + MAILBOX_OFF_NUM_EVICT) as *const i32);
            let num_slabs = *((self.base + MAILBOX_OFF_NUM_SLABS) as *const i32);
            let tag = *((self.base + MAILBOX_OFF_TAG) as *const i32);
            let flags = *((self.base + MAILBOX_OFF_FLAGS) as *const i32);
            let mask_ptr = (self.base + MAILBOX_OFF_PROMOTED_MASK) as *const u64;
            let mask = [
                *mask_ptr,
                *mask_ptr.add(1),
                *mask_ptr.add(2),
                *mask_ptr.add(3),
            ];
            (num_fetch, num_evict, num_slabs, tag, flags, mask)
        }
    }

    #[inline]
    pub(super) fn read_fetch_items(&self, count: usize, out: &mut Vec<i32>) {
        out.clear();
        if count == 0 {
            return;
        }
        // SAFETY: `count <= max_items`, synchronized by `req_seq` Acquire load.
        let src = unsafe {
            std::slice::from_raw_parts((self.base + MAILBOX_OFF_FETCH_ITEMS) as *const i32, count)
        };
        out.extend_from_slice(src);
    }

    #[inline]
    pub(super) fn read_evict_items(&self, count: usize, out: &mut Vec<i32>) {
        out.clear();
        if count == 0 {
            return;
        }
        // SAFETY: `count <= max_items`, synchronized by `req_seq` Acquire load.
        let src = unsafe {
            std::slice::from_raw_parts((self.base + self.off_evict_items) as *const i32, count)
        };
        out.extend_from_slice(src);
    }

    #[inline]
    pub(super) fn write_src_ptr(&self, slab: usize, idx: usize, ptr: u64) {
        // SAFETY: `slab < max_slabs && idx < max_items`; exclusive CPU ownership between
        // `req_seq` and `ack_seq`.
        unsafe {
            let dst = (self.base + self.off_src_ptrs) as *mut u64;
            *dst.add(slab * self.max_items + idx) = ptr;
        }
    }

    #[inline]
    pub(super) fn write_dst_ptr(&self, slab: usize, idx: usize, ptr: u64) {
        // SAFETY: `slab < max_slabs && idx < max_items`; exclusive CPU ownership between
        // `req_seq` and `ack_seq`.
        unsafe {
            let dst = (self.base + self.off_dst_ptrs) as *mut u64;
            *dst.add(slab * self.max_items + idx) = ptr;
        }
    }
}
