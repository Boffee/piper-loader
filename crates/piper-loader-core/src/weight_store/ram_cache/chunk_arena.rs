//! Layer 1: Page-aligned chunked allocator backing `WeightStore`'s pinned
//! and pageable host RAM arenas.

use crate::error::Result;
use crate::host_memory::{AlignedRegion, align_down, align_up, os_page_size};

pub(in crate::weight_store) const SPAN_ALIGNMENT: usize = 4096;

/// Round `nbytes.max(1)` up to `SPAN_ALIGNMENT`, returning `None` if it would
/// overflow or exceed `isize::MAX`.
pub(in crate::weight_store) fn checked_align_span(nbytes: usize) -> Option<usize> {
    let max_span = (isize::MAX as usize) - (SPAN_ALIGNMENT - 1);
    let clamped = nbytes.max(1);
    (clamped <= max_span).then(|| align_up(clamped, SPAN_ALIGNMENT))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ChunkSpan {
    chunk_idx: usize,
    offset: usize,
    alloc_len: usize,
}

impl ChunkSpan {
    pub(super) const fn alloc_len(self) -> usize {
        self.alloc_len
    }

    pub(super) const fn chunk_idx(self) -> usize {
        self.chunk_idx
    }
}

struct Chunk {
    region: AlignedRegion,
    free_list: Vec<(usize, usize)>, // sorted (offset, len)
    used_bytes: usize,
}

impl Chunk {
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
        // SAFETY: All `ChunkSpan` offsets are allocated within `[0, self.region.len())`.
        unsafe { self.region.as_ptr().add(offset) }
    }

    fn mut_ptr_at(&mut self, offset: usize) -> *mut u8 {
        debug_assert!(offset <= self.region.len());
        // SAFETY: All `ChunkSpan` offsets are allocated within `[0, self.region.len())`.
        unsafe { self.region.as_mut_ptr().add(offset) }
    }
}

pub(super) struct ChunkArena {
    pinned: bool,
    max_bytes: usize,
    chunk_bytes: usize,
    chunks: Vec<Option<Chunk>>,
    reserved_bytes: usize,
    used_bytes: usize,
}

impl ChunkArena {
    pub(super) fn new(pinned: bool, max_bytes: usize, aligned_chunk_bytes: usize) -> Self {
        debug_assert!(
            aligned_chunk_bytes >= SPAN_ALIGNMENT
                && aligned_chunk_bytes.is_multiple_of(SPAN_ALIGNMENT)
        );
        Self {
            pinned,
            max_bytes,
            chunk_bytes: aligned_chunk_bytes,
            chunks: Vec::new(),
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

    /// Allocate from already-reserved chunks without invoking any OS or GPU APIs.
    pub(super) fn try_alloc_existing(&mut self, nbytes: usize) -> Option<ChunkSpan> {
        let aligned_len = checked_align_span(nbytes)?;
        if self.used_bytes.saturating_add(aligned_len) > self.max_bytes {
            return None;
        }
        for (idx, maybe_chunk) in self.chunks.iter_mut().enumerate() {
            if let Some(chunk) = maybe_chunk
                && let Some(off) = chunk.alloc(aligned_len)
            {
                self.used_bytes += aligned_len;
                return Some(ChunkSpan {
                    chunk_idx: idx,
                    offset: off,
                    alloc_len: aligned_len,
                });
            }
        }
        None
    }

    /// Whether any existing chunk already contains a contiguous free run of at least `aligned_len`.
    pub(super) fn has_contiguous_free(&self, aligned_len: usize) -> bool {
        self.chunks
            .iter()
            .flatten()
            .any(|c| c.free_list.iter().any(|&(_, avail)| avail >= aligned_len))
    }

    /// Compute the capacity of the next chunk to grow `reserved_bytes` toward `target_bytes`
    /// (clamped to `max_bytes`), using at least `min_chunk_bytes` when needed for oversized items.
    pub(super) fn planned_reserve_chunk_cap(
        &self,
        target_bytes: usize,
        min_chunk_bytes: usize,
    ) -> Option<usize> {
        let page = os_page_size().max(SPAN_ALIGNMENT);
        let max_len = (isize::MAX as usize) - (page - 1);
        let clamped_target = target_bytes.min(self.max_bytes).min(max_len);
        if self.reserved_bytes >= clamped_target {
            return None;
        }
        let remaining = self.max_bytes.saturating_sub(self.reserved_bytes);
        let avail_aligned = align_down(remaining, page);
        if avail_aligned == 0 {
            return None;
        }
        let deficit = clamped_target - self.reserved_bytes;
        let min_aligned = if min_chunk_bytes > 0 && min_chunk_bytes <= max_len {
            align_up(min_chunk_bytes, page)
        } else {
            0
        };
        let step = self.chunk_bytes.max(min_aligned);
        let desired = if min_aligned > 0 && !self.has_chunk_of_at_least(min_aligned) {
            deficit.max(min_aligned).min(step)
        } else {
            deficit.min(self.chunk_bytes)
        };
        let cap = align_up(desired.min(max_len), page).min(avail_aligned);
        (cap > 0).then_some(cap)
    }

    fn has_chunk_of_at_least(&self, min_len: usize) -> bool {
        self.chunks
            .iter()
            .flatten()
            .any(|c| c.region.len() >= min_len)
    }

    pub(super) fn chunk_len(&self, span: ChunkSpan) -> usize {
        self.chunks
            .get(span.chunk_idx)
            .and_then(Option::as_ref)
            .map_or(0, |c| c.region.len())
    }

    pub(super) fn chunk_free_bytes(&self, span: ChunkSpan) -> usize {
        self.chunks
            .get(span.chunk_idx)
            .and_then(Option::as_ref)
            .map_or(0, |c| c.region.len().saturating_sub(c.used_bytes))
    }

    /// Compute the capacity of a fresh chunk if `max_bytes - reserved_bytes` can fit `nbytes`.
    pub(super) fn planned_new_chunk_cap(&self, nbytes: usize) -> Option<usize> {
        let aligned_len = checked_align_span(nbytes)?;
        let page = os_page_size().max(SPAN_ALIGNMENT);
        let max_len = (isize::MAX as usize) - (page - 1);
        if aligned_len > max_len {
            return None;
        }
        let min_chunk = align_up(aligned_len, page);
        if min_chunk > self.max_bytes {
            return None;
        }
        let remaining = self.max_bytes.saturating_sub(self.reserved_bytes);
        if remaining < min_chunk {
            return None;
        }
        Some(align_down(
            self.chunk_bytes.max(min_chunk).min(remaining),
            page,
        ))
    }

    /// Install an externally allocated (and possibly pinned) chunk into this arena.
    ///
    /// Returns `Some(region)` if `max_bytes` shrank concurrently so the caller drops
    /// `region` (`host_unregister`) strictly outside `WeightStore.cache`.
    pub(super) fn install_chunk(&mut self, region: AlignedRegion) -> Option<AlignedRegion> {
        let actual_cap = region.len();
        if self
            .reserved_bytes
            .checked_add(actual_cap)
            .is_none_or(|n| n > self.max_bytes)
        {
            return Some(region);
        }
        let chunk = Chunk::new(region);
        if let Some(empty_idx) = self.chunks.iter().position(Option::is_none) {
            self.chunks[empty_idx] = Some(chunk);
        } else {
            self.chunks.push(Some(chunk));
        }
        self.reserved_bytes += actual_cap;
        None
    }

    /// Allocate a span in a pageable arena, creating a fresh OS-allocated chunk if needed.
    /// Never calls any GPU runtime API (`!self.pinned`).
    pub(super) fn try_alloc_pageable(&mut self, nbytes: usize) -> Result<Option<ChunkSpan>> {
        debug_assert!(!self.pinned);
        if let Some(span) = self.try_alloc_existing(nbytes) {
            return Ok(Some(span));
        }
        let Some(new_cap) = self.planned_new_chunk_cap(nbytes) else {
            return Ok(None);
        };
        let region = AlignedRegion::allocate(new_cap)?;
        let _ = self.install_chunk(region);
        Ok(self.try_alloc_existing(nbytes))
    }

    pub(super) fn free(&mut self, span: ChunkSpan) {
        if let Some(Some(chunk)) = self.chunks.get_mut(span.chunk_idx) {
            chunk.free(span.offset, span.alloc_len);
            self.used_bytes = self.used_bytes.saturating_sub(span.alloc_len);
        }
    }

    /// Detach all empty chunks into `retired` so callers drop them (`host_unregister`)
    /// strictly outside `WeightStore.cache`.
    pub(super) fn trim_empty_chunks(&mut self, retired: &mut Vec<AlignedRegion>) {
        for entry in &mut self.chunks {
            if let Some(chunk) = entry
                && chunk.used_bytes == 0
            {
                self.reserved_bytes = self.reserved_bytes.saturating_sub(chunk.region.len());
                if let Some(removed) = entry.take() {
                    retired.push(removed.region);
                }
            }
        }
    }

    pub(super) fn ptr(&self, span: ChunkSpan) -> *const u8 {
        self.chunks[span.chunk_idx]
            .as_ref()
            .expect("live chunk")
            .ptr_at(span.offset)
    }

    pub(super) fn mut_ptr(&mut self, span: ChunkSpan) -> *mut u8 {
        self.chunks[span.chunk_idx]
            .as_mut()
            .expect("live chunk")
            .mut_ptr_at(span.offset)
    }
}
