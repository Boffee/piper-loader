//! Layer 1: Chunked page-aligned slab allocator backing `HostStore`'s pinned
//! and pageable host RAM arenas.

use crate::error::Result;
use crate::host_memory::{AlignedRegion, align_down, align_up, os_page_size};

pub(super) const SPAN_ALIGNMENT: usize = 4096;

/// Round `nbytes.max(1)` up to `SPAN_ALIGNMENT`, returning `None` if it would
/// overflow or exceed `isize::MAX`.
pub(super) fn checked_align_span(nbytes: usize) -> Option<usize> {
    let max_span = (isize::MAX as usize) - (SPAN_ALIGNMENT - 1);
    let clamped = nbytes.max(1);
    (clamped <= max_span).then(|| align_up(clamped, SPAN_ALIGNMENT))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlabSpan {
    slab_idx: usize,
    offset: usize,
    alloc_len: usize,
}

impl SlabSpan {
    pub(super) const fn alloc_len(self) -> usize {
        self.alloc_len
    }
}

struct Slab {
    region: AlignedRegion,
    free_list: Vec<(usize, usize)>, // sorted (offset, len)
    used_bytes: usize,
}

impl Slab {
    fn new(region: AlignedRegion) -> Self {
        let cap = region.len();
        Self {
            region,
            free_list: vec![(0, cap)],
            used_bytes: 0,
        }
    }

    fn alloc(&mut self, aligned_len: usize) -> Option<usize> {
        for i in 0..self.free_list.len() {
            let (off, avail) = self.free_list[i];
            if avail >= aligned_len {
                if avail == aligned_len {
                    self.free_list.remove(i);
                } else {
                    self.free_list[i] = (off + aligned_len, avail - aligned_len);
                }
                self.used_bytes += aligned_len;
                return Some(off);
            }
        }
        None
    }

    fn free(&mut self, offset: usize, aligned_len: usize) {
        self.used_bytes = self.used_bytes.saturating_sub(aligned_len);
        let pos = self.free_list.partition_point(|&(off, _)| off < offset);
        self.free_list.insert(pos, (offset, aligned_len));
        if pos + 1 < self.free_list.len() {
            let (o1, l1) = self.free_list[pos];
            let (o2, l2) = self.free_list[pos + 1];
            if o1 + l1 == o2 {
                self.free_list[pos] = (o1, l1 + l2);
                self.free_list.remove(pos + 1);
            }
        }
        if pos > 0 {
            let (o0, l0) = self.free_list[pos - 1];
            let (o1, l1) = self.free_list[pos];
            if o0 + l0 == o1 {
                self.free_list[pos - 1] = (o0, l0 + l1);
                self.free_list.remove(pos);
            }
        }
    }

    fn ptr_at(&self, offset: usize) -> *const u8 {
        debug_assert!(offset <= self.region.len());
        // SAFETY: All `SlabSpan` offsets are allocated within `[0, self.region.len())`.
        unsafe { self.region.as_ptr().add(offset) }
    }

    fn mut_ptr_at(&mut self, offset: usize) -> *mut u8 {
        debug_assert!(offset <= self.region.len());
        // SAFETY: All `SlabSpan` offsets are allocated within `[0, self.region.len())`.
        unsafe { self.region.as_mut_ptr().add(offset) }
    }
}

pub(super) struct SlabArena {
    pinned: bool,
    max_bytes: usize,
    slab_bytes: usize,
    slabs: Vec<Option<Slab>>,
    reserved_bytes: usize,
    used_bytes: usize,
}

impl SlabArena {
    pub(super) fn new(pinned: bool, max_bytes: usize, aligned_slab_bytes: usize) -> Self {
        debug_assert!(
            aligned_slab_bytes >= SPAN_ALIGNMENT
                && aligned_slab_bytes.is_multiple_of(SPAN_ALIGNMENT)
        );
        Self {
            pinned,
            max_bytes,
            slab_bytes: aligned_slab_bytes,
            slabs: Vec::new(),
            reserved_bytes: 0,
            used_bytes: 0,
        }
    }

    pub(super) const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub(super) const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub(super) const fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub(super) fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
    }

    /// Allocate from already-reserved slabs without invoking any OS or GPU APIs.
    pub(super) fn try_alloc_existing(&mut self, nbytes: usize) -> Option<SlabSpan> {
        let aligned_len = checked_align_span(nbytes)?;
        if aligned_len > self.max_bytes {
            return None;
        }
        for (idx, maybe_slab) in self.slabs.iter_mut().enumerate() {
            if let Some(slab) = maybe_slab
                && let Some(off) = slab.alloc(aligned_len)
            {
                self.used_bytes += aligned_len;
                return Some(SlabSpan {
                    slab_idx: idx,
                    offset: off,
                    alloc_len: aligned_len,
                });
            }
        }
        None
    }

    /// Compute the capacity of a fresh slab if `max_bytes - reserved_bytes` can fit `nbytes`.
    pub(super) fn planned_new_slab_cap(&self, nbytes: usize) -> Option<usize> {
        let aligned_len = checked_align_span(nbytes)?;
        let page = os_page_size().max(SPAN_ALIGNMENT);
        let max_len = (isize::MAX as usize) - (page - 1);
        if aligned_len > max_len {
            return None;
        }
        let min_slab = align_up(aligned_len, page);
        if min_slab > self.max_bytes {
            return None;
        }
        let remaining = self.max_bytes.saturating_sub(self.reserved_bytes);
        if remaining < min_slab {
            return None;
        }
        Some(align_down(
            self.slab_bytes.max(min_slab).min(remaining),
            page,
        ))
    }

    /// Install an externally allocated (and possibly pinned) slab into this arena.
    ///
    /// Returns `Some(region)` if `max_bytes` shrank concurrently so the caller drops
    /// `region` (`host_unregister`) strictly outside `HostStore.cache`.
    pub(super) fn install_slab(&mut self, region: AlignedRegion) -> Option<AlignedRegion> {
        let actual_cap = region.len();
        if self.reserved_bytes.saturating_add(actual_cap) > self.max_bytes {
            return Some(region);
        }
        let slab = Slab::new(region);
        if let Some(empty_idx) = self.slabs.iter().position(Option::is_none) {
            self.slabs[empty_idx] = Some(slab);
        } else {
            self.slabs.push(Some(slab));
        }
        self.reserved_bytes += actual_cap;
        None
    }

    /// Allocate a span in a pageable arena, creating a fresh OS-allocated slab if needed.
    /// Never calls any GPU runtime API (`!self.pinned`).
    pub(super) fn try_alloc_pageable(&mut self, nbytes: usize) -> Result<Option<SlabSpan>> {
        debug_assert!(!self.pinned);
        if let Some(span) = self.try_alloc_existing(nbytes) {
            return Ok(Some(span));
        }
        let Some(new_cap) = self.planned_new_slab_cap(nbytes) else {
            return Ok(None);
        };
        let region = AlignedRegion::allocate(new_cap)?;
        let _ = self.install_slab(region);
        Ok(self.try_alloc_existing(nbytes))
    }

    pub(super) fn free(&mut self, span: SlabSpan) {
        if let Some(Some(slab)) = self.slabs.get_mut(span.slab_idx) {
            slab.free(span.offset, span.alloc_len);
            self.used_bytes = self.used_bytes.saturating_sub(span.alloc_len);
        }
    }

    /// Detach all empty slabs into `retired` so callers drop them (`host_unregister`)
    /// strictly outside `HostStore.cache`.
    pub(super) fn trim_empty_slabs(&mut self, retired: &mut Vec<AlignedRegion>) {
        for slot in &mut self.slabs {
            if let Some(slab) = slot
                && slab.used_bytes == 0
            {
                self.reserved_bytes = self.reserved_bytes.saturating_sub(slab.region.len());
                if let Some(removed) = slot.take() {
                    retired.push(removed.region);
                }
            }
        }
    }

    pub(super) fn ptr(&self, span: SlabSpan) -> *const u8 {
        self.slabs[span.slab_idx]
            .as_ref()
            .expect("live slab")
            .ptr_at(span.offset)
    }

    pub(super) fn mut_ptr(&mut self, span: SlabSpan) -> *mut u8 {
        self.slabs[span.slab_idx]
            .as_mut()
            .expect("live slab")
            .mut_ptr_at(span.offset)
    }
}
