use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::direct_io::{DirectFileReader, ScatterRead};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime, StreamHandle};
use crate::host_memory::{AlignedRegion, align_down, align_up, default_host_budgets, os_page_size};
use crate::safetensors::{FileFingerprint, SliceLayout};
use crate::ticket_ring::TicketRing;

const SPAN_ALIGNMENT: usize = 4096;
const DEFAULT_SLAB_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_BOUNCE_SLOTS: usize = 4;
const DEFAULT_BOUNCE_SLOT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum alignment/size-class padding gap bridged when coalescing adjacent GPU
/// targets inside one caller-owned contiguous GPU buffer.
const MAX_GPU_COALESCE_GAP: usize = 64 * 1024;

/// Opaque ID for a weight or packed expert record registered in `HostStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightId(pub u64);

/// One source field inside a contiguous 1-DMA packed record.
#[derive(Debug, Clone)]
pub enum PackedFieldSource {
    File {
        fp: Arc<FileFingerprint>,
        layout: SliceLayout,
        nbytes: usize,
    },
    Memory(Arc<Vec<u8>>),
}

/// Field placement inside a packed record buffer.
#[derive(Debug, Clone)]
pub struct PackedField {
    pub record_offset: usize,
    pub nbytes: usize,
    pub source: PackedFieldSource,
}

/// Backing storage descriptor for a registered weight.
#[derive(Debug, Clone)]
pub enum WeightBacking {
    File {
        fp: Arc<FileFingerprint>,
        layout: SliceLayout,
        nbytes: usize,
    },
    Memory(Arc<Vec<u8>>),
    PackedRecord {
        record_stride: usize,
        fields: Vec<PackedField>,
    },
}

impl WeightBacking {
    #[must_use]
    pub fn nbytes(&self) -> usize {
        match self {
            Self::File { nbytes, .. } => *nbytes,
            Self::Memory(v) => v.len(),
            Self::PackedRecord { record_stride, .. } => *record_stride,
        }
    }
}

/// Configuration for `HostStore`.
#[derive(Debug, Clone)]
pub struct HostStoreConfig {
    pub max_pinned_bytes: usize,
    pub max_private_bytes: usize,
    pub slab_bytes: usize,
    pub bounce_slots: usize,
    pub bounce_slot_bytes: usize,
    pub enable_direct_io: bool,
}

impl Default for HostStoreConfig {
    fn default() -> Self {
        let (pin, priv_b) = default_host_budgets();
        Self {
            max_pinned_bytes: pin,
            max_private_bytes: priv_b,
            slab_bytes: DEFAULT_SLAB_BYTES,
            bounce_slots: DEFAULT_BOUNCE_SLOTS,
            bounce_slot_bytes: DEFAULT_BOUNCE_SLOT_BYTES,
            enable_direct_io: true,
        }
    }
}

/// Snapshot of `HostStore` accounting and cache hits.
#[derive(Debug, Clone, Default)]
pub struct HostStoreStats {
    pub pinned_used_bytes: usize,
    pub pinned_reserved_bytes: usize,
    /// Page-aligned bytes currently reserved by GPU-mapped host slabs (e.g. `SlabPool`).
    pub mapped_pinned_bytes: usize,
    pub private_used_bytes: usize,
    pub private_reserved_bytes: usize,
    pub bounce_bytes: usize,
    pub max_pinned_bytes: usize,
    pub max_private_bytes: usize,
    pub tier2a_entries: usize,
    pub tier2b_entries: usize,
    pub tier2a_hits: u64,
    pub tier2b_hits: u64,
    pub disk_reads: u64,
    pub promotions: u64,
    pub demotions: u64,
}

// --- Chunked aligned slab allocator (Tier 2a pinned & Tier 2b private) ------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlabSpan {
    slab_idx: usize,
    offset: usize,
    alloc_len: usize,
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
        unsafe { self.region.as_ptr().add(offset) }
    }

    fn mut_ptr_at(&mut self, offset: usize) -> *mut u8 {
        unsafe { self.region.as_mut_ptr().add(offset) }
    }
}

struct SlabArena {
    pinned: bool,
    max_bytes: usize,
    slab_bytes: usize,
    page_bytes: usize,
    slabs: Vec<Option<Slab>>,
    reserved_bytes: usize,
    used_bytes: usize,
}

impl SlabArena {
    fn new(pinned: bool, max_bytes: usize, slab_bytes: usize) -> Self {
        let page_bytes = os_page_size().max(SPAN_ALIGNMENT);
        let max_slab = align_down(isize::MAX as usize, page_bytes);
        let aligned_slab = align_up(slab_bytes.clamp(page_bytes, max_slab), page_bytes);
        Self {
            pinned,
            max_bytes,
            slab_bytes: aligned_slab,
            page_bytes,
            slabs: Vec::new(),
            reserved_bytes: 0,
            used_bytes: 0,
        }
    }

    fn span_and_min_slab(&self, nbytes: usize) -> Option<(usize, usize)> {
        let max_len = (isize::MAX as usize) - (self.page_bytes - 1);
        let len = nbytes.max(1);
        if len > max_len {
            return None;
        }
        Some((
            align_up(len, SPAN_ALIGNMENT),
            align_up(len, self.page_bytes),
        ))
    }

    fn try_alloc(
        &mut self,
        nbytes: usize,
        runtime: &Arc<dyn GpuRuntime>,
    ) -> Result<Option<SlabSpan>> {
        let Some((aligned_len, min_slab)) = self.span_and_min_slab(nbytes) else {
            return Ok(None);
        };
        if aligned_len > self.max_bytes
            || self.reserved_bytes > self.max_bytes
            || self.used_bytes.saturating_add(aligned_len) > self.max_bytes
        {
            return Ok(None);
        }
        for (idx, maybe_slab) in self.slabs.iter_mut().enumerate() {
            if let Some(slab) = maybe_slab
                && let Some(off) = slab.alloc(aligned_len)
            {
                self.used_bytes += aligned_len;
                return Ok(Some(SlabSpan {
                    slab_idx: idx,
                    offset: off,
                    alloc_len: aligned_len,
                }));
            }
        }
        let remaining = self.max_bytes.saturating_sub(self.reserved_bytes);
        if remaining < min_slab {
            return Ok(None);
        }
        let new_cap = align_down(
            self.slab_bytes.max(min_slab).min(remaining),
            self.page_bytes,
        );
        let region = if self.pinned {
            match AlignedRegion::allocate_pinned(new_cap, runtime.clone()) {
                Ok(r) => r,
                Err(_) => return Ok(None), // Graceful fallback if driver pin quota exhausted.
            }
        } else {
            match AlignedRegion::allocate(new_cap) {
                Ok(r) => r,
                Err(LoaderError::Io(_)) => return Ok(None), // Graceful fallback to Tier 3 on host OOM.
                Err(err) => return Err(err),
            }
        };
        let actual_cap = region.len();
        debug_assert!(actual_cap <= remaining);
        let mut slab = Slab::new(region);
        let off = slab.alloc(aligned_len).expect("fresh slab fits span");
        let idx = if let Some(empty_idx) = self.slabs.iter().position(Option::is_none) {
            self.slabs[empty_idx] = Some(slab);
            empty_idx
        } else {
            self.slabs.push(Some(slab));
            self.slabs.len() - 1
        };
        self.reserved_bytes += actual_cap;
        self.used_bytes += aligned_len;
        Ok(Some(SlabSpan {
            slab_idx: idx,
            offset: off,
            alloc_len: aligned_len,
        }))
    }

    fn free(&mut self, span: SlabSpan) {
        if let Some(Some(slab)) = self.slabs.get_mut(span.slab_idx) {
            slab.free(span.offset, span.alloc_len);
            self.used_bytes = self.used_bytes.saturating_sub(span.alloc_len);
        }
    }

    fn take_empty_slabs(&mut self, out: &mut Vec<Slab>) {
        for slot in &mut self.slabs {
            if let Some(slab) = slot
                && slab.used_bytes == 0
            {
                self.reserved_bytes = self.reserved_bytes.saturating_sub(slab.region.len());
                if let Some(removed) = slot.take() {
                    out.push(removed);
                }
            }
        }
    }

    fn trim_empty_slabs(&mut self) {
        let mut dropped = Vec::new();
        self.take_empty_slabs(&mut dropped);
    }

    fn ptr(&self, span: SlabSpan) -> *const u8 {
        self.slabs[span.slab_idx]
            .as_ref()
            .expect("live slab")
            .ptr_at(span.offset)
    }

    fn mut_ptr(&mut self, span: SlabSpan) -> *mut u8 {
        self.slabs[span.slab_idx]
            .as_mut()
            .expect("live slab")
            .mut_ptr_at(span.offset)
    }
}

// --- Cross-ring DMA completion lease & safe H2D helpers ---------------------

/// Enqueue an async H2D copy and stamp a completion ticket under the ring's
/// `DeviceGuard`. If stamping fails after the copy was already enqueued,
/// synchronize `stream` before returning `Err` so `src_host` is never UAF'd.
///
/// # Safety
/// - `dst_gpu` must be a valid writable device buffer of at least `nbytes` bytes
///   on `ticket_ring`'s bound GPU (or active GPU when `device_id` is `None`).
/// - `src_host` must be readable for `nbytes` bytes and remain live and
///   immutable until the returned ticket completes on `ticket_ring` (or until
///   this function returns `Err`, in which case `stream` has been synchronized).
/// - `stream` must belong to `ticket_ring`'s GPU device.
unsafe fn h2d_and_stamp(
    runtime: &Arc<dyn GpuRuntime>,
    dst_gpu: usize,
    src_host: *const u8,
    nbytes: usize,
    stream: StreamHandle,
    ticket_ring: &Arc<TicketRing>,
) -> Result<u64> {
    let _dev = DeviceGuard::enter_optional(runtime.as_ref(), ticket_ring.device_id())?;
    // SAFETY: Caller guarantees `dst_gpu` and `src_host` are valid for `nbytes`
    // bytes on `ticket_ring`'s device, `DeviceGuard` activated that device, and
    // either the returned ticket or the `Err`-path `stream_synchronize` bounds
    // the asynchronous read lifetime of `src_host`.
    unsafe {
        runtime.memcpy_h2d_async(dst_gpu, src_host, nbytes, stream)?;
    }
    match ticket_ring.stamp(stream) {
        Ok(ticket) => Ok(ticket),
        Err(err) => {
            let _ = runtime.stream_synchronize(stream);
            Err(err)
        }
    }
}

/// Synchronously copy a pageable host slice to `dst_gpu` on `stream`, ensuring
/// the GPU has finished reading `src` before returning even if event sync fails.
///
/// # Safety
/// - `dst_gpu` must be a valid writable device buffer of at least `src.len()`
///   bytes on `ticket_ring`'s bound GPU (or active GPU when `device_id` is `None`).
/// - `stream` must belong to `ticket_ring`'s GPU device.
unsafe fn h2d_pageable_and_sync(
    runtime: &Arc<dyn GpuRuntime>,
    dst_gpu: usize,
    src: &[u8],
    stream: StreamHandle,
    ticket_ring: &Arc<TicketRing>,
) -> Result<u64> {
    // SAFETY: `src` is a live readable slice for `src.len()` bytes, `dst_gpu` is
    // valid per caller precondition, and `sync_host` / `stream_synchronize` below
    // guarantees the GPU finishes reading `src` before this function returns.
    let ticket = unsafe {
        h2d_and_stamp(
            runtime,
            dst_gpu,
            src.as_ptr(),
            src.len(),
            stream,
            ticket_ring,
        )?
    };
    if let Err(err) = ticket_ring.sync_host(ticket) {
        let _dev = DeviceGuard::enter_optional(runtime.as_ref(), ticket_ring.device_id()).ok();
        let _ = runtime.stream_synchronize(stream);
        return Err(err);
    }
    Ok(ticket)
}

#[derive(Clone)]
struct TicketLease {
    ring: Arc<TicketRing>,
    stream: StreamHandle,
    ticket: u64,
}

impl TicketLease {
    fn new(ring: &Arc<TicketRing>, stream: StreamHandle, ticket: u64) -> Self {
        Self {
            ring: Arc::clone(ring),
            stream,
            ticket,
        }
    }

    fn is_complete(&self) -> Result<bool> {
        self.ring.is_complete(self.ticket)
    }

    fn sync_host(&self) -> Result<()> {
        self.ring.sync_host(self.ticket)
    }
}

// --- Sticky circular PinnedBounceRing ---------------------------------------

struct BounceRing {
    region: AlignedRegion,
    slot_bytes: usize,
    slots: Vec<Mutex<Option<TicketLease>>>,
    cursor: AtomicUsize,
}

impl BounceRing {
    fn new(
        num_slots: usize,
        slot_bytes: usize,
        runtime: Arc<dyn GpuRuntime>,
    ) -> Result<Option<Self>> {
        if num_slots == 0 || slot_bytes == 0 {
            return Ok(None);
        }
        let aligned_slot = slot_bytes
            .checked_add(SPAN_ALIGNMENT - 1)
            .map(|n| n & !(SPAN_ALIGNMENT - 1))
            .ok_or_else(|| LoaderError::InvalidArgument("bounce_slot_bytes overflowed".into()))?;
        let total_bytes = aligned_slot
            .checked_mul(num_slots)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| {
                LoaderError::InvalidArgument(
                    "bounce_slots * bounce_slot_bytes exceeds isize::MAX".into(),
                )
            })?;
        let region = match AlignedRegion::allocate_pinned(total_bytes, runtime) {
            Ok(r) => r,
            Err(_) => return Ok(None),
        };
        let slots = (0..num_slots).map(|_| Mutex::new(None)).collect();
        Ok(Some(Self {
            region,
            slot_bytes: aligned_slot,
            slots,
            cursor: AtomicUsize::new(0),
        }))
    }

    fn bytes(&self) -> usize {
        self.region.len()
    }

    fn is_idle(&self) -> Result<bool> {
        let mut all_idle = true;
        for slot_mtx in &self.slots {
            let Some(mut slot) = slot_mtx.try_lock() else {
                return Ok(false);
            };
            if let Some(lease) = slot.as_ref() {
                if lease.is_complete()? {
                    *slot = None;
                } else {
                    all_idle = false;
                }
            }
        }
        Ok(all_idle)
    }

    /// Acquire the next bounce slot, fill `chunk_len <= slot_bytes` bytes via `fill_chunk`,
    /// launch one async H2D to `dst_gpu`, and attach its `TicketLease` to the slot.
    fn stream_chunk<F>(
        &self,
        chunk_len: usize,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        fill_chunk: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut [u8]) -> Result<()>,
    {
        if chunk_len > self.slot_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "bounce chunk {chunk_len}B exceeds slot_bytes {}B",
                self.slot_bytes
            )));
        }
        let slot_idx = self.cursor.fetch_add(1, Ordering::Relaxed) % self.slots.len();
        let mut slot = self.slots[slot_idx].lock();
        if let Some(prev_lease) = slot.as_ref() {
            prev_lease.sync_host()?;
            *slot = None;
        }
        let offset = slot_idx * self.slot_bytes;
        if offset
            .checked_add(chunk_len)
            .is_none_or(|e| e > self.region.len())
        {
            return Err(LoaderError::State(format!(
                "bounce slot range [{offset}..+{chunk_len}) exceeds region {}B",
                self.region.len()
            )));
        }
        // SAFETY: `self.slots[slot_idx]` exclusively guards this disjoint
        // bounce slot, `offset + chunk_len <= self.region.len()`, and any
        // previous DMA lease on it has completed above.
        let ptr = unsafe { self.region.as_ptr().add(offset).cast_mut() };
        let buf = unsafe { std::slice::from_raw_parts_mut(ptr, chunk_len) };
        fill_chunk(buf)?;

        // SAFETY: `ptr` points into this pinned bounce slot for `chunk_len`
        // bytes; `*slot` records the returned `TicketLease` so the slot is
        // neither reused nor dropped until the DMA completes, and `dst_gpu`
        // is valid for `chunk_len` bytes per caller contract.
        let ticket = unsafe {
            h2d_and_stamp(
                ticket_ring.runtime(),
                dst_gpu,
                ptr,
                chunk_len,
                stream,
                ticket_ring,
            )?
        };
        *slot = Some(TicketLease::new(ticket_ring, stream, ticket));
        Ok(ticket)
    }

    /// Stream `total_len` bytes to `dst_gpu` in `<= slot_bytes` chunks using
    /// per-slot locks completely outside `HostStore.inner`.
    fn stream_all<F>(
        &self,
        total_len: usize,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        mut fill_chunk: F,
    ) -> Result<u64>
    where
        F: FnMut(usize, &mut [u8]) -> Result<()>,
    {
        let mut sync_guard = StreamSyncGuard {
            tickets: ticket_ring,
            stream,
            armed: false,
        };
        let mut pos = 0usize;
        let mut last_ticket = 0u64;
        while pos < total_len {
            let chunk_len = (total_len - pos).min(self.slot_bytes);
            last_ticket =
                self.stream_chunk(chunk_len, dst_gpu + pos, stream, ticket_ring, |buf| {
                    fill_chunk(pos, buf)
                })?;
            sync_guard.armed = true;
            pos += chunk_len;
        }
        sync_guard.armed = false;
        Ok(last_ticket)
    }
}

impl Drop for BounceRing {
    fn drop(&mut self) {
        for slot_mtx in &mut self.slots {
            if let Some(lease) = slot_mtx.get_mut().take() {
                let _ = lease.sync_host();
            }
        }
    }
}

// --- Unified 3-tier HostStore -----------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostTier {
    Tier2aPinned,
    Tier2bPrivate,
}

struct CachedWeight {
    tier: HostTier,
    span: SlabSpan,
    nbytes: usize,
    inflight: Vec<TicketLease>,
    active_readers: u32,
    transfer_hits: u32,
    last_seq: u64,
}

impl CachedWeight {
    fn new(tier: HostTier, span: SlabSpan, nbytes: usize, seq: u64) -> Self {
        Self {
            tier,
            span,
            nbytes,
            inflight: Vec::new(),
            active_readers: 0,
            transfer_hits: 1,
            last_seq: seq,
        }
    }

    fn record_lease(&mut self, ring: &Arc<TicketRing>, stream: StreamHandle, ticket: u64) {
        if ticket == 0 {
            return;
        }
        let rid = ring.id();
        if let Some(existing) = self
            .inflight
            .iter_mut()
            .find(|l| l.ring.id() == rid && l.stream == stream)
        {
            existing.ticket = existing.ticket.max(ticket);
        } else {
            self.inflight.push(TicketLease::new(ring, stream, ticket));
        }
        self.inflight.retain(|l| {
            (l.ring.id() == rid && l.stream == stream) || !l.is_complete().unwrap_or(false)
        });
    }

    fn is_idle(&mut self) -> Result<bool> {
        if self.active_readers > 0 {
            return Ok(false);
        }
        let mut i = 0;
        while i < self.inflight.len() {
            if self.inflight[i].is_complete()? {
                self.inflight.swap_remove(i);
            } else {
                i += 1;
            }
        }
        Ok(self.inflight.is_empty())
    }
}

struct HostStoreInner {
    next_id: u64,
    seq: u64,
    registry: HashMap<WeightId, WeightBacking>,
    cached: HashMap<WeightId, CachedWeight>,
    seen_once: HashMap<WeightId, u64>, // 2-hit scan-resistance probation table
    /// Configured total pinned RAM ceiling shared across Tier 2a slabs and
    /// external mapped-host regions (`SlabPool`).
    max_pinned_bytes: usize,
    /// Page-aligned bytes currently held by live mapped-host regions allocated
    /// via [`HostStore::allocate_mapped_region`].
    mapped_pinned_bytes: usize,
    tier2a: SlabArena,
    tier2b: SlabArena,
    tier2a_hits: u64,
    tier2b_hits: u64,
    disk_reads: u64,
    promotions: u64,
    demotions: u64,
}

impl HostStoreInner {
    fn recompute_tier2a_budget(&mut self) {
        self.tier2a.max_bytes = self
            .max_pinned_bytes
            .saturating_sub(self.mapped_pinned_bytes);
    }

    fn arena(&self, tier: HostTier) -> &SlabArena {
        match tier {
            HostTier::Tier2aPinned => &self.tier2a,
            HostTier::Tier2bPrivate => &self.tier2b,
        }
    }

    fn arena_mut(&mut self, tier: HostTier) -> &mut SlabArena {
        match tier {
            HostTier::Tier2aPinned => &mut self.tier2a,
            HostTier::Tier2bPrivate => &mut self.tier2b,
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    fn drop_cached(&mut self, id: WeightId) {
        if let Some(entry) = self.cached.remove(&id) {
            self.arena_mut(entry.tier).free(entry.span);
        }
    }

    /// Bounded O(1) 32-entry sample over randomized HashMap order (Redis-style).
    fn pick_victim(
        &mut self,
        tier: HostTier,
        exclude: Option<WeightId>,
    ) -> Result<Option<WeightId>> {
        let mut best: Option<(WeightId, u32, u64)> = None;
        let mut checked = 0usize;
        for (&id, entry) in &mut self.cached {
            if entry.tier != tier || exclude == Some(id) || !entry.is_idle()? {
                continue;
            }
            let cand = (entry.transfer_hits, entry.last_seq);
            if best.is_none_or(|(_, bh, bs)| cand < (bh, bs)) {
                best = Some((id, entry.transfer_hits, entry.last_seq));
            }
            checked += 1;
            if checked >= 32 {
                break;
            }
        }
        Ok(best.map(|(id, _, _)| id))
    }

    /// Evict/demote idle entries in `tier` until physical reserved slab bytes
    /// fit within `target_max`, collecting emptied slabs in `evicted_slabs` so
    /// the caller can unregister/unmap them outside `inner`.
    fn shrink_arena_to_budget(
        &mut self,
        tier: HostTier,
        target_max: usize,
        runtime: &Arc<dyn GpuRuntime>,
        evicted_slabs: &mut Vec<Slab>,
    ) -> Result<()> {
        self.arena_mut(tier).take_empty_slabs(evicted_slabs);
        if self.arena(tier).reserved_bytes > target_max {
            // Group entries by slab in one pass; drain coldest completely-idle slabs whole
            // so OS slabs actually free without scattering holes across hotter slabs.
            let mut by_slab: Vec<(bool, u32, u64, Vec<WeightId>)> =
                vec![(false, 0, 0, Vec::new()); self.arena(tier).slabs.len()];
            for (&id, entry) in &mut self.cached {
                if entry.tier != tier {
                    continue;
                }
                let s = &mut by_slab[entry.span.slab_idx];
                if s.0 || !entry.is_idle()? {
                    s.0 = true;
                    continue;
                }
                s.1 = s.1.max(entry.transfer_hits);
                s.2 = s.2.max(entry.last_seq);
                s.3.push(id);
            }
            let mut idle_slabs: Vec<(u32, u64, Vec<WeightId>)> = by_slab
                .into_iter()
                .filter_map(|(busy, hits, seq, ids)| {
                    (!busy && !ids.is_empty()).then_some((hits, seq, ids))
                })
                .collect();
            idle_slabs.sort_unstable_by_key(|&(hits, seq, _)| (hits, seq));
            for (_, _, ids) in idle_slabs {
                if self.arena(tier).reserved_bytes <= target_max {
                    break;
                }
                for id in ids {
                    self.evict_one(tier, id, runtime, None)?;
                }
                self.arena_mut(tier).take_empty_slabs(evicted_slabs);
            }
        }
        // If busy entries pinned remaining slabs above `target_max`, still evict idle entries.
        while self.arena(tier).used_bytes > target_max {
            let Some(victim) = self.pick_victim(tier, None)? else {
                break;
            };
            self.evict_one(tier, victim, runtime, None)?;
        }
        self.arena_mut(tier).take_empty_slabs(evicted_slabs);
        Ok(())
    }

    fn evict_one(
        &mut self,
        tier: HostTier,
        victim_id: WeightId,
        runtime: &Arc<dyn GpuRuntime>,
        exclude_tier2b: Option<WeightId>,
    ) -> Result<()> {
        if tier == HostTier::Tier2bPrivate {
            self.drop_cached(victim_id);
            return Ok(());
        }
        let Some((entry_span, entry_nbytes)) = self
            .cached
            .get(&victim_id)
            .filter(|e| e.tier == HostTier::Tier2aPinned)
            .map(|e| (e.span, e.nbytes))
        else {
            return Ok(());
        };
        // Allocate Tier 2b destination BEFORE removing `victim_id` so an error
        // never leaks `entry_span` in Tier 2a (`victim_id` is Tier 2a, so Tier 2b
        // eviction cannot select it).
        let demote_span = if self.tier2b.max_bytes >= entry_span.alloc_len {
            self.alloc_with_eviction(
                HostTier::Tier2bPrivate,
                entry_nbytes,
                runtime,
                exclude_tier2b,
            )?
        } else {
            None
        };
        let Some(entry) = self.cached.remove(&victim_id) else {
            if let Some(span) = demote_span {
                self.tier2b.free(span);
            }
            return Ok(());
        };
        if let Some(priv_span) = demote_span {
            let src_ptr = self.tier2a.ptr(entry.span);
            let dst_ptr = self.tier2b.mut_ptr(priv_span);
            // SAFETY: `entry.span` (in `tier2a`) and `priv_span` (in `tier2b`) are
            // disjoint live allocations of at least `entry.nbytes` bytes.
            unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, entry.nbytes) };
            self.tier2a.free(entry.span);
            self.cached.insert(
                victim_id,
                CachedWeight {
                    tier: HostTier::Tier2bPrivate,
                    span: priv_span,
                    nbytes: entry.nbytes,
                    inflight: Vec::new(),
                    active_readers: 0,
                    transfer_hits: entry.transfer_hits,
                    last_seq: entry.last_seq,
                },
            );
            self.demotions += 1;
        } else {
            self.tier2a.free(entry.span);
        }
        Ok(())
    }

    fn alloc_with_eviction(
        &mut self,
        tier: HostTier,
        nbytes: usize,
        runtime: &Arc<dyn GpuRuntime>,
        exclude_tier2b: Option<WeightId>,
    ) -> Result<Option<SlabSpan>> {
        let Some((_aligned, min_slab)) = self.arena(tier).span_and_min_slab(nbytes) else {
            return Ok(None);
        };
        if min_slab > self.arena(tier).max_bytes {
            return Ok(None);
        }
        if let Some(span) = self.arena_mut(tier).try_alloc(nbytes, runtime)? {
            return Ok(Some(span));
        }
        if self.arena(tier).reserved_bytes.saturating_add(min_slab) > self.arena(tier).max_bytes {
            self.arena_mut(tier).trim_empty_slabs();
            if let Some(span) = self.arena_mut(tier).try_alloc(nbytes, runtime)? {
                return Ok(Some(span));
            }
        }
        let exclude = if tier == HostTier::Tier2bPrivate {
            exclude_tier2b
        } else {
            None
        };
        while let Some(victim) = self.pick_victim(tier, exclude)? {
            self.evict_one(tier, victim, runtime, exclude_tier2b)?;
            if self.arena(tier).reserved_bytes.saturating_add(min_slab) > self.arena(tier).max_bytes
            {
                self.arena_mut(tier).trim_empty_slabs();
            }
            if let Some(span) = self.arena_mut(tier).try_alloc(nbytes, runtime)? {
                return Ok(Some(span));
            }
        }
        Ok(None)
    }

    /// Copy `src_ptr` into a freshly allocated Tier 2a `dst_span` and enqueue an
    /// async H2D DMA, freeing `dst_span` automatically if DMA/stamping fails.
    ///
    /// # Safety
    /// - `src_ptr` must be valid for reads of `nbytes` bytes and must not overlap
    ///   `dst_span` inside `self.tier2a`.
    /// - `dst_span` must be a live span in `self.tier2a` with `alloc_len >= nbytes`.
    /// - `dst_gpu` must be a valid writable GPU buffer of at least `nbytes` bytes
    ///   on `ticket_ring`'s GPU, and the caller must record the returned ticket as
    ///   a `TicketLease` on the owning Tier 2a entry before releasing `HostStore.inner`.
    unsafe fn stage_new_tier2a_and_dma(
        &mut self,
        src_ptr: *const u8,
        dst_span: SlabSpan,
        nbytes: usize,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        let dst_ptr = self.tier2a.mut_ptr(dst_span);
        // SAFETY: `src_ptr` is readable for `nbytes` and disjoint from `dst_span`,
        // which is freshly allocated and exclusively owned inside `self.tier2a`.
        unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, nbytes) };
        // SAFETY: `dst_ptr` points to pinned portable Tier 2a storage of at least
        // `nbytes` bytes; on `Ok`, the caller records the returned ticket as an
        // in-flight lease before unlocking; on `Err`, `h2d_and_stamp` has already
        // synchronized `stream` so freeing `dst_span` immediately is safe.
        match unsafe {
            h2d_and_stamp(
                ticket_ring.runtime(),
                dst_gpu,
                dst_ptr,
                nbytes,
                stream,
                ticket_ring,
            )
        } {
            Ok(ticket) => Ok(ticket),
            Err(err) => {
                self.tier2a.free(dst_span);
                Err(err)
            }
        }
    }
}

impl Drop for HostStoreInner {
    fn drop(&mut self) {
        for entry in self.cached.values_mut() {
            for lease in entry.inflight.drain(..) {
                let _ = lease.sync_host();
            }
        }
    }
}

/// RAII pin keeping a cached Tier 2a or Tier 2b span alive while reading or
/// submitting an H2D DMA outside `HostStore.inner`.
struct EntryReadPin<'a> {
    store: &'a HostStore,
    id: WeightId,
    released: bool,
}

impl<'a> EntryReadPin<'a> {
    fn new(store: &'a HostStore, id: WeightId) -> Self {
        Self {
            store,
            id,
            released: false,
        }
    }

    fn release_locked(mut self, guard: &mut HostStoreInner) {
        if let Some(entry) = guard.cached.get_mut(&self.id) {
            entry.active_readers = entry.active_readers.saturating_sub(1);
        }
        self.released = true;
    }
}

impl Drop for EntryReadPin<'_> {
    fn drop(&mut self) {
        if !self.released {
            let mut guard = self.store.inner.lock();
            if let Some(entry) = guard.cached.get_mut(&self.id) {
                entry.active_readers = entry.active_readers.saturating_sub(1);
            }
        }
    }
}

/// Unified 3-tier Host Weight Store shared across models and 1–4 local GPUs.
///
/// - **Tier 2a (`tier2a`):** Portable pre-pinned slabs ranked by H2D transfer heat.
/// - **Tier 2b (`tier2b`):** Pageable slabs holding overflow & paused models (WDDM safe).
/// - **Bounce Ring:** Sticky pre-pinned ring for cold or `cache_in_ram=false` sweeps.
pub struct HostStore {
    runtime: Arc<dyn GpuRuntime>,
    reader: DirectFileReader,
    bounce_slots_cfg: usize,
    bounce_slot_bytes_cfg: usize,
    bounce: Mutex<Option<Arc<BounceRing>>>,
    inner: Mutex<HostStoreInner>,
}

impl HostStore {
    pub fn new(runtime: Arc<dyn GpuRuntime>, cfg: HostStoreConfig) -> Result<Self> {
        Ok(Self {
            runtime,
            reader: DirectFileReader::new(cfg.enable_direct_io),
            bounce_slots_cfg: cfg.bounce_slots,
            bounce_slot_bytes_cfg: cfg.bounce_slot_bytes,
            bounce: Mutex::new(None),
            inner: Mutex::new(HostStoreInner {
                next_id: 1,
                seq: 1,
                registry: HashMap::new(),
                cached: HashMap::new(),
                seen_once: HashMap::new(),
                max_pinned_bytes: cfg.max_pinned_bytes,
                mapped_pinned_bytes: 0,
                tier2a: SlabArena::new(true, cfg.max_pinned_bytes, cfg.slab_bytes),
                tier2b: SlabArena::new(false, cfg.max_private_bytes, cfg.slab_bytes),
                tier2a_hits: 0,
                tier2b_hits: 0,
                disk_reads: 0,
                promotions: 0,
                demotions: 0,
            }),
        })
    }

    fn get_or_init_bounce(&self) -> Result<Option<Arc<BounceRing>>> {
        let allow_pinned = self.inner.lock().max_pinned_bytes > 0;
        let mut bguard = self.bounce.lock();
        if let Some(ref existing) = *bguard {
            return Ok(Some(Arc::clone(existing)));
        }
        if !allow_pinned {
            return Ok(None);
        }
        let created = BounceRing::new(
            self.bounce_slots_cfg,
            self.bounce_slot_bytes_cfg,
            self.runtime.clone(),
        )?
        .map(Arc::new);
        *bguard = created.clone();
        Ok(created)
    }

    fn try_release_idle_bounce(&self) -> Result<()> {
        let mut bguard = self.bounce.lock();
        if let Some(ref b) = *bguard
            && Arc::strong_count(b) == 1
            && b.is_idle()?
        {
            *bguard = None;
        }
        Ok(())
    }

    fn stream_slice_via_bounce(
        &self,
        src: &[u8],
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        if let Some(bounce) = self.get_or_init_bounce()? {
            bounce.stream_all(src.len(), dst_gpu, stream, ticket_ring, |pos, buf| {
                buf.copy_from_slice(&src[pos..pos + buf.len()]);
                Ok(())
            })
        } else {
            // SAFETY: `dst_gpu` is valid for `src.len()` bytes on `ticket_ring`'s
            // device per caller contract, and `h2d_pageable_and_sync` drains GPU
            // completion before returning.
            unsafe { h2d_pageable_and_sync(&self.runtime, dst_gpu, src, stream, ticket_ring) }
        }
    }

    #[must_use]
    pub fn runtime(&self) -> &Arc<dyn GpuRuntime> {
        &self.runtime
    }

    /// Register a weight or packed expert record and return its opaque `WeightId`.
    pub fn register_weight(&self, backing: WeightBacking) -> WeightId {
        let mut guard = self.inner.lock();
        let id = WeightId(guard.next_id);
        guard.next_id += 1;
        guard.registry.insert(id, backing);
        id
    }

    /// Unregister a weight and release its cached span once all in-flight DMA
    /// leases and bounce readers complete.
    pub fn unregister_weight(&self, id: WeightId) -> Result<()> {
        {
            let mut guard = self.inner.lock();
            guard.registry.remove(&id);
            guard.seen_once.remove(&id);
        }
        loop {
            let (pending_leases, has_readers) = {
                let mut guard = self.inner.lock();
                if let Some(entry) = guard.cached.get_mut(&id) {
                    if !entry.is_idle()? {
                        (entry.inflight.clone(), entry.active_readers > 0)
                    } else {
                        guard.drop_cached(id);
                        return Ok(());
                    }
                } else {
                    return Ok(());
                }
            };
            for lease in pending_leases {
                lease.sync_host()?;
            }
            if has_readers {
                std::thread::yield_now();
            }
        }
    }

    pub fn weight_nbytes(&self, id: WeightId) -> Result<usize> {
        self.inner
            .lock()
            .registry
            .get(&id)
            .map(WeightBacking::nbytes)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown WeightId {}", id.0)))
    }

    /// Read a registered weight's exact bytes into a CPU `Vec<u8>`.
    pub fn read_cpu_bytes(&self, id: WeightId) -> Result<Vec<u8>> {
        {
            let guard = self.inner.lock();
            if let Some(entry) = guard.cached.get(&id) {
                let ptr = guard.arena(entry.tier).ptr(entry.span);
                return Ok(unsafe { std::slice::from_raw_parts(ptr, entry.nbytes) }.to_vec());
            }
        }
        let backing = self.get_backing(id)?;
        let mut out = vec![0u8; backing.nbytes()];
        self.populate_buffer(&backing, &mut out)?;
        Ok(out)
    }

    /// Adjust Tier 2a pinned and Tier 2b private RAM ceilings, evicting idle
    /// entries and freeing empty slabs immediately down to the new budgets.
    ///
    /// Live mapped-host reservations (from [`HostStore::allocate_mapped_region`])
    /// remain accounted against `max_pinned_bytes`, so Tier 2a's effective cap
    /// becomes `max_pinned_bytes.saturating_sub(mapped_pinned_bytes)`.
    pub fn set_budgets(&self, max_pinned_bytes: usize, max_private_bytes: usize) -> Result<()> {
        let mut evicted_slabs = Vec::new();
        {
            let mut guard = self.inner.lock();
            guard.max_pinned_bytes = max_pinned_bytes;
            guard.recompute_tier2a_budget();
            guard.tier2b.max_bytes = max_private_bytes;

            let (t2b, t2a) = (guard.tier2b.max_bytes, guard.tier2a.max_bytes);
            // Shrink Tier 2b first so over-budget private slabs clear cleanly
            // before Tier 2a demotes into Tier 2b.
            let r2b = guard.shrink_arena_to_budget(
                HostTier::Tier2bPrivate,
                t2b,
                &self.runtime,
                &mut evicted_slabs,
            );
            let r2a = guard.shrink_arena_to_budget(
                HostTier::Tier2aPinned,
                t2a,
                &self.runtime,
                &mut evicted_slabs,
            );
            r2b.and(r2a)?;
        }
        drop(evicted_slabs);
        if max_pinned_bytes == 0 {
            self.try_release_idle_bounce()?;
        }
        Ok(())
    }

    /// Allocate an [`AlignedRegion`] intended for GPU-mapped host storage (such as
    /// `SlabPool`'s cold expert slab) coordinated with this store's `max_pinned_bytes`
    /// ceiling.
    ///
    /// Reserves the page-aligned allocation size against `mapped_pinned_bytes`,
    /// evicts/demotes idle Tier 2a slabs and unmaps empty slabs outside `inner`
    /// *before* allocating OS RAM, and attaches an automatic release hook that
    /// restores Tier 2a's budget once the region is unregistered and unmapped.
    pub fn allocate_mapped_region(self: &Arc<Self>, nbytes: usize) -> Result<AlignedRegion> {
        let alloc_len = AlignedRegion::aligned_len(nbytes)?;
        let mut evicted_slabs = Vec::new();
        {
            let mut guard = self.inner.lock();
            let new_mapped = guard
                .mapped_pinned_bytes
                .checked_add(alloc_len)
                .ok_or_else(|| {
                    LoaderError::Capacity("mapped_pinned_bytes accounting overflow".into())
                })?;
            let target_tier2a = guard.max_pinned_bytes.saturating_sub(new_mapped);
            guard.shrink_arena_to_budget(
                HostTier::Tier2aPinned,
                target_tier2a,
                &self.runtime,
                &mut evicted_slabs,
            )?;
            guard.mapped_pinned_bytes = new_mapped;
            guard.recompute_tier2a_budget();
        }
        // Drop evicted Tier 2a slabs outside `inner` before allocating so OS RAM
        // and GPU pin quota are freed first.
        drop(evicted_slabs);

        let mut region = match AlignedRegion::allocate(nbytes) {
            Ok(r) => r,
            Err(err) => {
                self.release_mapped_pinned(alloc_len);
                return Err(err);
            }
        };
        debug_assert_eq!(region.len(), alloc_len);
        let weak = Arc::downgrade(self);
        region.set_on_free(Box::new(move || {
            if let Some(store) = weak.upgrade() {
                store.release_mapped_pinned(alloc_len);
            }
        }));
        Ok(region)
    }

    fn release_mapped_pinned(&self, bytes: usize) {
        let mut guard = self.inner.lock();
        debug_assert!(guard.mapped_pinned_bytes >= bytes);
        guard.mapped_pinned_bytes = guard.mapped_pinned_bytes.saturating_sub(bytes);
        guard.recompute_tier2a_budget();
    }

    /// Clear all idle Tier 2a/2b cached entries, trim empty slabs, and release the
    /// bounce ring if idle.
    pub fn clear_idle(&self) -> Result<()> {
        let mut evicted_slabs = Vec::new();
        {
            let mut guard = self.inner.lock();
            let ids: Vec<WeightId> = guard.cached.keys().copied().collect();
            for id in ids {
                if guard
                    .cached
                    .get_mut(&id)
                    .map_or(Ok(false), CachedWeight::is_idle)?
                {
                    guard.drop_cached(id);
                }
            }
            guard.seen_once.clear();
            guard.tier2a.take_empty_slabs(&mut evicted_slabs);
            guard.tier2b.take_empty_slabs(&mut evicted_slabs);
        }
        drop(evicted_slabs);
        self.try_release_idle_bounce()?;
        self.reader.clear_handles();
        Ok(())
    }

    /// Transfer `weight_id` asynchronously into GPU address `dst_gpu` on `stream`.
    ///
    /// # Safety
    /// `dst_gpu` must be a valid GPU buffer of at least `weight_nbytes(id)` bytes.
    pub unsafe fn transfer_to_gpu(
        &self,
        id: WeightId,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        cache_in_ram: bool,
    ) -> Result<u64> {
        let backing = self.get_backing(id)?;
        let nbytes = backing.nbytes();
        if nbytes == 0 {
            return Ok(0);
        }

        // Fast paths: check Tier 2a pinned hit or Tier 2b private hit/promotion.
        // Both Tier 2a H2D submission and Tier 2b bounce streaming run outside
        // `HostStore.inner` under `EntryReadPin` so 2–4 GPUs submit DMAs in parallel.
        enum FastHit<'a> {
            Tier2a(*const u8, EntryReadPin<'a>),
            Tier2b(*const u8, EntryReadPin<'a>),
        }

        let fast_hit: Option<FastHit<'_>> = {
            let mut guard = self.inner.lock();
            if let Some(entry) = guard.cached.get(&id) {
                match entry.tier {
                    HostTier::Tier2aPinned => {
                        let ptr = guard.tier2a.ptr(entry.span);
                        guard.tier2a_hits += 1;
                        let seq = guard.next_seq();
                        if let Some(e) = guard.cached.get_mut(&id) {
                            e.active_readers += 1;
                            if cache_in_ram {
                                e.transfer_hits = e.transfer_hits.saturating_add(1);
                                e.last_seq = seq;
                            }
                        }
                        Some(FastHit::Tier2a(ptr, EntryReadPin::new(self, id)))
                    }
                    HostTier::Tier2bPrivate => {
                        let src_span = entry.span;
                        let can_promote = cache_in_ram && entry.active_readers == 0;
                        guard.tier2b_hits += 1;
                        let seq = guard.next_seq();
                        if cache_in_ram && let Some(e) = guard.cached.get_mut(&id) {
                            e.transfer_hits = e.transfer_hits.saturating_add(1);
                            e.last_seq = seq;
                        }
                        // Promote to Tier 2a if idle & budget permits (never self-evicting `id`).
                        if can_promote
                            && let Some(dst_span) = guard.alloc_with_eviction(
                                HostTier::Tier2aPinned,
                                nbytes,
                                &self.runtime,
                                Some(id),
                            )?
                        {
                            let src_ptr = guard.tier2b.ptr(src_span);
                            // SAFETY: `src_span` is live in `tier2b` (`active_readers == 0`,
                            // excluded from Tier 2b eviction), `dst_span` is newly allocated
                            // in `tier2a`, and we record the returned ticket lease before
                            // dropping `guard`.
                            let ticket = unsafe {
                                guard.stage_new_tier2a_and_dma(
                                    src_ptr,
                                    dst_span,
                                    nbytes,
                                    dst_gpu,
                                    stream,
                                    ticket_ring,
                                )?
                            };
                            guard.tier2b.free(src_span);
                            if let Some(e) = guard.cached.get_mut(&id) {
                                e.tier = HostTier::Tier2aPinned;
                                e.span = dst_span;
                                e.record_lease(ticket_ring, stream, ticket);
                            }
                            guard.promotions += 1;
                            return Ok(ticket);
                        }
                        // Pin Tier 2b span while CPU-copying into BounceRing outside `inner`.
                        let src_ptr = guard.tier2b.ptr(src_span);
                        if let Some(e) = guard.cached.get_mut(&id) {
                            e.active_readers += 1;
                        }
                        Some(FastHit::Tier2b(src_ptr, EntryReadPin::new(self, id)))
                    }
                }
            } else {
                None
            }
        };

        if let Some(hit) = fast_hit {
            return match hit {
                FastHit::Tier2a(ptr, pin) => {
                    // SAFETY: `pin` holds `active_readers > 0`, preventing eviction,
                    // demotion, trimming, or unregistration of `ptr`'s Tier 2a span
                    // until `record_lease` runs under `inner` before `pin` releases.
                    let ticket = unsafe {
                        h2d_and_stamp(&self.runtime, dst_gpu, ptr, nbytes, stream, ticket_ring)?
                    };
                    let mut guard = self.inner.lock();
                    if let Some(e) = guard.cached.get_mut(&id) {
                        e.record_lease(ticket_ring, stream, ticket);
                    }
                    pin.release_locked(&mut guard);
                    Ok(ticket)
                }
                FastHit::Tier2b(src_ptr, _pin) => {
                    // SAFETY: `_pin` holds `active_readers > 0`, protecting `src_ptr`
                    // until the CPU copy into BounceRing (or sync pageable H2D) finishes.
                    let src_slice = unsafe { std::slice::from_raw_parts(src_ptr, nbytes) };
                    self.stream_slice_via_bounce(src_slice, dst_gpu, stream, ticket_ring)
                }
            };
        }

        // Cache miss: apply 2-hit scan resistance when both tiers are full.
        let admit_ram = cache_in_ram && {
            let mut guard = self.inner.lock();
            let aligned = guard
                .tier2a
                .span_and_min_slab(nbytes)
                .map_or(usize::MAX, |(a, _)| a);
            let has_room = (guard.tier2a.reserved_bytes <= guard.tier2a.max_bytes
                && guard.tier2a.used_bytes.saturating_add(aligned) <= guard.tier2a.max_bytes)
                || (guard.tier2b.reserved_bytes <= guard.tier2b.max_bytes
                    && guard.tier2b.used_bytes.saturating_add(aligned) <= guard.tier2b.max_bytes);
            if has_room {
                guard.seen_once.remove(&id);
                true
            } else if guard.seen_once.remove(&id).is_some() {
                true
            } else {
                if guard.seen_once.len() > 65_536 {
                    guard.seen_once.clear();
                }
                let seq = guard.next_seq();
                guard.seen_once.insert(id, seq);
                false
            }
        };

        if !admit_ram {
            return self.stream_uncached_via_bounce(&backing, dst_gpu, stream, ticket_ring);
        }

        // Read payload outside the store lock (multi-threaded NVMe I/O).
        let mut staging = vec![0u8; nbytes];
        self.populate_buffer(&backing, &mut staging)?;

        let tier2a_ticket = {
            let mut guard = self.inner.lock();
            guard.disk_reads += 1;
            let seq = guard.next_seq();
            if !guard.registry.contains_key(&id) {
                None
            } else if let Some(existing) = guard.cached.get(&id) {
                match existing.tier {
                    HostTier::Tier2aPinned => {
                        let ptr = guard.tier2a.ptr(existing.span);
                        // SAFETY: `guard` keeps `existing.span` pinned and live until
                        // `record_lease` below attaches the returned ticket.
                        let ticket = unsafe {
                            h2d_and_stamp(&self.runtime, dst_gpu, ptr, nbytes, stream, ticket_ring)?
                        };
                        if let Some(e) = guard.cached.get_mut(&id) {
                            e.record_lease(ticket_ring, stream, ticket);
                        }
                        Some(ticket)
                    }
                    HostTier::Tier2bPrivate => None,
                }
            } else if let Some(span) =
                guard.alloc_with_eviction(HostTier::Tier2aPinned, nbytes, &self.runtime, None)?
            {
                // SAFETY: `staging` is a live `nbytes`-byte buffer disjoint from
                // freshly allocated `span`, and we record `ticket` before unlocking.
                let ticket = unsafe {
                    guard.stage_new_tier2a_and_dma(
                        staging.as_ptr(),
                        span,
                        nbytes,
                        dst_gpu,
                        stream,
                        ticket_ring,
                    )?
                };
                let mut entry = CachedWeight::new(HostTier::Tier2aPinned, span, nbytes, seq);
                entry.record_lease(ticket_ring, stream, ticket);
                guard.cached.insert(id, entry);
                Some(ticket)
            } else {
                if let Some(span) = guard.alloc_with_eviction(
                    HostTier::Tier2bPrivate,
                    nbytes,
                    &self.runtime,
                    None,
                )? {
                    let dst_ptr = guard.tier2b.mut_ptr(span);
                    // SAFETY: `staging` and freshly allocated `span` in `tier2b` are
                    // disjoint and valid for `nbytes` bytes.
                    unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), dst_ptr, nbytes) };
                    guard.cached.insert(
                        id,
                        CachedWeight::new(HostTier::Tier2bPrivate, span, nbytes, seq),
                    );
                }
                None
            }
        };

        if let Some(ticket) = tier2a_ticket {
            return Ok(ticket);
        }
        self.stream_slice_via_bounce(&staging, dst_gpu, stream, ticket_ring)
    }

    /// Enqueue `transfer_to_gpu` for every `(weight_id, dst_ptr)` pair in one call.
    ///
    /// If any item fails after earlier items were enqueued on `stream`, synchronizes
    /// `stream` before returning `Err` so callers may safely free destination buffers.
    ///
    /// # Safety
    /// Each `dst_ptr` must be a valid GPU buffer for `weight_nbytes(id)` bytes.
    pub unsafe fn transfer_batch(
        &self,
        weight_ids: &[WeightId],
        dst_ptrs: &[usize],
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        cache_in_ram: bool,
    ) -> Result<u64> {
        if weight_ids.len() != dst_ptrs.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "transfer_batch length mismatch: {} weights vs {} dst_ptrs",
                weight_ids.len(),
                dst_ptrs.len()
            )));
        }
        let mut sync_guard = StreamSyncGuard {
            tickets: ticket_ring,
            stream,
            armed: false,
        };
        let mut last_ticket = 0u64;
        for (&wid, &dst_gpu) in weight_ids.iter().zip(dst_ptrs) {
            let t =
                unsafe { self.transfer_to_gpu(wid, dst_gpu, stream, ticket_ring, cache_in_ram)? };
            if t != 0 {
                sync_guard.armed = true;
                last_ticket = t;
            }
        }
        sync_guard.armed = false;
        Ok(last_ticket)
    }

    fn stream_uncached_via_bounce(
        &self,
        backing: &WeightBacking,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        self.inner.lock().disk_reads += 1;
        match backing {
            WeightBacking::File { fp, layout, nbytes } => {
                if let Some(bounce) = self.get_or_init_bounce()? {
                    bounce.stream_all(*nbytes, dst_gpu, stream, ticket_ring, |pos, buf| {
                        self.reader.read_layout_range(fp, layout, pos, buf)
                    })
                } else {
                    let chunk_cap = self.bounce_slot_bytes_cfg.max(SPAN_ALIGNMENT).min(*nbytes);
                    let mut tmp = vec![0u8; chunk_cap];
                    let mut pos = 0usize;
                    let mut last_ticket = 0u64;
                    while pos < *nbytes {
                        let len = (*nbytes - pos).min(chunk_cap);
                        self.reader
                            .read_layout_range(fp, layout, pos, &mut tmp[..len])?;
                        // SAFETY: `dst_gpu + pos` is valid for `len` bytes on `ticket_ring`'s
                        // device per caller contract, and `h2d_pageable_and_sync` drains GPU
                        // completion before returning (including on error).
                        last_ticket = unsafe {
                            h2d_pageable_and_sync(
                                &self.runtime,
                                dst_gpu + pos,
                                &tmp[..len],
                                stream,
                                ticket_ring,
                            )?
                        };
                        pos += len;
                    }
                    Ok(last_ticket)
                }
            }
            WeightBacking::Memory(bytes) => {
                self.stream_slice_via_bounce(bytes, dst_gpu, stream, ticket_ring)
            }
            WeightBacking::PackedRecord { .. } => {
                let mut tmp = vec![0u8; backing.nbytes()];
                self.populate_buffer(backing, &mut tmp)?;
                self.stream_slice_via_bounce(&tmp, dst_gpu, stream, ticket_ring)
            }
        }
    }

    fn get_backing(&self, id: WeightId) -> Result<WeightBacking> {
        self.inner
            .lock()
            .registry
            .get(&id)
            .cloned()
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown WeightId {}", id.0)))
    }

    /// Populate multiple `(weight_id, dst_offset)` targets inside `dst` in parallel
    /// via `DirectFileReader::read_scatter_into` without admitting copies into Tier 2a/2b.
    pub fn populate_weights_into_slice(
        &self,
        dst: &mut [u8],
        targets: &[(WeightId, usize)],
    ) -> Result<()> {
        self.populate_targets_into_slice(dst, targets, false)
    }

    fn populate_targets_into_slice(
        &self,
        dst: &mut [u8],
        targets: &[(WeightId, usize)],
        count_cache_hits: bool,
    ) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }

        let mut pins: Vec<EntryReadPin<'_>> = Vec::new();
        let mut cached_copies: Vec<(*const u8, usize, usize)> = Vec::new();
        let mut misses: Vec<(WeightBacking, usize)> = Vec::new();
        let mut dst_ranges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
        let (mut add_t2a_hits, mut add_t2b_hits) = (0u64, 0u64);

        {
            let mut g = self.inner.lock();
            for &(id, dst_off) in targets {
                let nbytes = g
                    .registry
                    .get(&id)
                    .ok_or_else(|| {
                        LoaderError::InvalidArgument(format!("unknown WeightId {}", id.0))
                    })?
                    .nbytes();
                let dst_end = dst_off.checked_add(nbytes).ok_or_else(|| {
                    LoaderError::InvalidArgument(
                        "destination offset + weight size overflowed".into(),
                    )
                })?;
                if dst_end > dst.len() {
                    return Err(LoaderError::InvalidArgument(format!(
                        "destination slice [{}..{dst_end}) exceeds buffer length {} (weight {}B)",
                        dst_off,
                        dst.len(),
                        nbytes
                    )));
                }
                if nbytes == 0 {
                    continue;
                }
                dst_ranges.push((dst_off, dst_end));
                let cached_loc = if let Some(entry) = g.cached.get_mut(&id) {
                    entry.active_readers += 1;
                    Some((entry.tier, entry.span))
                } else {
                    None
                };
                if let Some((tier, span)) = cached_loc {
                    if count_cache_hits {
                        match tier {
                            HostTier::Tier2aPinned => add_t2a_hits += 1,
                            HostTier::Tier2bPrivate => add_t2b_hits += 1,
                        }
                    }
                    let ptr = match tier {
                        HostTier::Tier2aPinned => g.tier2a.ptr(span),
                        HostTier::Tier2bPrivate => g.tier2b.ptr(span),
                    };
                    pins.push(EntryReadPin::new(self, id));
                    cached_copies.push((ptr, dst_off, nbytes));
                } else {
                    misses.push((g.registry[&id].clone(), dst_off));
                }
            }
        }

        check_disjoint_ranges(&mut dst_ranges, "populate_weights_into_slice")?;

        for &(src_ptr, dst_off, nbytes) in &cached_copies {
            // SAFETY: `pins` hold `active_readers > 0` for every cached entry in
            // `cached_copies`, preventing eviction/demotion/unregistration until copied.
            let src = unsafe { std::slice::from_raw_parts(src_ptr, nbytes) };
            dst[dst_off..dst_off + nbytes].copy_from_slice(src);
        }
        if !pins.is_empty() {
            let mut g = self.inner.lock();
            for pin in pins {
                pin.release_locked(&mut g);
            }
            if misses.is_empty() && (add_t2a_hits > 0 || add_t2b_hits > 0) {
                g.tier2a_hits += add_t2a_hits;
                g.tier2b_hits += add_t2b_hits;
            }
        }

        if misses.is_empty() {
            return Ok(());
        }

        let mut scatter_reads: Vec<ScatterRead> = Vec::with_capacity(misses.len());
        let miss_count = misses.len() as u64;
        for (backing, dst_off) in misses {
            lower_backing_into(&backing, dst, dst_off, &mut scatter_reads)?;
        }

        self.reader.read_scatter_into(dst, &scatter_reads)?;
        let mut g = self.inner.lock();
        g.disk_reads += miss_count;
        g.tier2a_hits += add_t2a_hits;
        g.tier2b_hits += add_t2b_hits;
        Ok(())
    }

    /// Bulk-transfer `(weight_id, byte_offset)` targets into one caller-owned contiguous
    /// GPU allocation `[dst_gpu_base .. dst_gpu_base + dst_gpu_len)` without admitting
    /// copies into Tier 2a/2b RAM (`cache_in_ram = false`).
    ///
    /// Adjacent targets (bridging `<= 64 KiB` alignment/size-class padding gaps, zero-filled
    /// in staging) are coalesced into `<= BounceRing::slot_bytes` chunks, filled in parallel
    /// via `IoPool`, and pipelined through `BounceRing` (or a reused pageable buffer when
    /// pinned memory is disabled). If any error occurs after earlier DMAs were enqueued,
    /// `stream` is synchronized before returning `Err`.
    ///
    /// # Safety
    /// `[dst_gpu_base .. dst_gpu_base + dst_gpu_len)` must be a valid, exclusively writable
    /// GPU allocation on `ticket_ring`'s bound device until the returned ticket completes.
    pub unsafe fn transfer_weights_into_gpu_region(
        &self,
        dst_gpu_base: usize,
        dst_gpu_len: usize,
        targets: &[(WeightId, usize)],
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        if targets.is_empty() {
            return Ok(0);
        }
        if dst_gpu_base == 0 {
            return Err(LoaderError::InvalidArgument(
                "dst_gpu_base must be non-null for non-empty transfer".into(),
            ));
        }
        dst_gpu_base.checked_add(dst_gpu_len).ok_or_else(|| {
            LoaderError::InvalidArgument("dst_gpu_base + dst_gpu_len overflowed".into())
        })?;

        #[derive(Clone, Copy)]
        struct ResolvedGpuItem {
            id: WeightId,
            offset: usize,
            nbytes: usize,
            is_tier2a: bool,
        }

        let mut resolved: Vec<ResolvedGpuItem> = Vec::with_capacity(targets.len());
        {
            let g = self.inner.lock();
            for &(id, offset) in targets {
                let nbytes = g
                    .registry
                    .get(&id)
                    .ok_or_else(|| {
                        LoaderError::InvalidArgument(format!("unknown WeightId {}", id.0))
                    })?
                    .nbytes();
                let end = offset.checked_add(nbytes).ok_or_else(|| {
                    LoaderError::InvalidArgument(
                        "GPU target offset + weight size overflowed".into(),
                    )
                })?;
                if end > dst_gpu_len {
                    return Err(LoaderError::InvalidArgument(format!(
                        "GPU target range [{offset}..{end}) exceeds region length {dst_gpu_len}"
                    )));
                }
                if nbytes == 0 {
                    continue;
                }
                let is_tier2a = g
                    .cached
                    .get(&id)
                    .is_some_and(|e| e.tier == HostTier::Tier2aPinned);
                resolved.push(ResolvedGpuItem {
                    id,
                    offset,
                    nbytes,
                    is_tier2a,
                });
            }
        }

        if resolved.is_empty() {
            return Ok(0);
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

        // RAII guard guarantees `stream` is synchronized on both `Err` and panic unwind
        // once any DMA has been enqueued, so callers can safely release destination VRAM.
        let mut sync_guard = StreamSyncGuard {
            tickets: ticket_ring,
            stream,
            armed: false,
        };
        let mut last_ticket = 0u64;

        let needs_staging = resolved.iter().any(|it| !it.is_tier2a);
        let bounce = if needs_staging {
            self.get_or_init_bounce()?
        } else {
            None
        };
        let chunk_cap = bounce.as_ref().map_or_else(
            || self.bounce_slot_bytes_cfg.max(SPAN_ALIGNMENT),
            |b| b.slot_bytes,
        );
        let mut pageable_buf: Vec<u8> = Vec::new();
        let mut rel_targets: Vec<(WeightId, usize)> = Vec::new();

        let mut i = 0usize;
        while i < resolved.len() {
            let first = resolved[i];
            // Tier 2a hits (zero-copy pinned H2D) and single items > bounce slot stream directly.
            if first.is_tier2a || first.nbytes > chunk_cap {
                // SAFETY: `dst_gpu_base + first.offset..+first.nbytes` is within the verified
                // caller GPU region and non-overlapping with every other target.
                let t = unsafe {
                    self.transfer_to_gpu(
                        first.id,
                        dst_gpu_base + first.offset,
                        stream,
                        ticket_ring,
                        false,
                    )?
                };
                if t != 0 {
                    sync_guard.armed = true;
                    last_ticket = last_ticket.max(t);
                }
                i += 1;
                continue;
            }

            // Coalesce consecutive non-Tier-2a items across small alignment/class padding gaps
            // into one <= chunk_cap GPU transfer. Stopping before any Tier 2a or oversized item
            // guarantees zero-filled gaps never overwrite another target.
            let batch_base = first.offset;
            let mut batch_end = first.offset + first.nbytes;
            let mut j = i + 1;
            while j < resolved.len() {
                let nxt = resolved[j];
                if nxt.is_tier2a || nxt.nbytes > chunk_cap {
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

            let fill_batch = |buf: &mut [u8]| -> Result<()> {
                let mut prev_end = 0usize;
                for it in batch_slice {
                    let rel_start = it.offset - batch_base;
                    if rel_start > prev_end {
                        buf[prev_end..rel_start].fill(0);
                    }
                    prev_end = rel_start + it.nbytes;
                }
                self.populate_targets_into_slice(buf, &rel_targets, true)
            };

            let ticket = if let Some(ref b) = bounce {
                b.stream_chunk(
                    batch_len,
                    dst_gpu_base + batch_base,
                    stream,
                    ticket_ring,
                    fill_batch,
                )?
            } else {
                if pageable_buf.len() < batch_len {
                    pageable_buf.resize(batch_len, 0);
                }
                fill_batch(&mut pageable_buf[..batch_len])?;
                // SAFETY: `dst_gpu_base + batch_base..+batch_len` lies inside caller's GPU
                // region, and `h2d_pageable_and_sync` drains GPU completion before returning.
                unsafe {
                    h2d_pageable_and_sync(
                        &self.runtime,
                        dst_gpu_base + batch_base,
                        &pageable_buf[..batch_len],
                        stream,
                        ticket_ring,
                    )?
                }
            };
            if ticket != 0 {
                sync_guard.armed = true;
                last_ticket = last_ticket.max(ticket);
            }
            i = j;
        }

        sync_guard.armed = false;
        Ok(last_ticket)
    }

    fn populate_buffer(&self, backing: &WeightBacking, dst: &mut [u8]) -> Result<()> {
        let mut scatter_reads = Vec::new();
        lower_backing_into(backing, dst, 0, &mut scatter_reads)?;
        self.reader.read_scatter_into(dst, &scatter_reads)
    }

    /// Copy a small temporary host byte slice asynchronously to `dst_gpu` via the
    /// pinned bounce ring (safe to drop `src` immediately upon return).
    ///
    /// # Safety
    /// `dst_gpu` must be a valid GPU buffer of at least `src.len()` bytes.
    pub unsafe fn copy_slice_to_gpu(
        &self,
        src: &[u8],
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        if src.is_empty() {
            return Ok(0);
        }
        self.stream_slice_via_bounce(src, dst_gpu, stream, ticket_ring)
    }

    /// Return current memory accounting and hit/miss counters.
    #[must_use]
    pub fn stats(&self) -> HostStoreStats {
        let bounce_bytes = self.bounce.lock().as_ref().map_or(0, |b| b.bytes());
        let g = self.inner.lock();
        let tier2a_entries = g
            .cached
            .values()
            .filter(|c| c.tier == HostTier::Tier2aPinned)
            .count();
        let tier2b_entries = g.cached.len() - tier2a_entries;
        HostStoreStats {
            pinned_used_bytes: g.tier2a.used_bytes,
            pinned_reserved_bytes: g.tier2a.reserved_bytes,
            mapped_pinned_bytes: g.mapped_pinned_bytes,
            private_used_bytes: g.tier2b.used_bytes,
            private_reserved_bytes: g.tier2b.reserved_bytes,
            bounce_bytes,
            max_pinned_bytes: g.max_pinned_bytes,
            max_private_bytes: g.tier2b.max_bytes,
            tier2a_entries,
            tier2b_entries,
            tier2a_hits: g.tier2a_hits,
            tier2b_hits: g.tier2b_hits,
            disk_reads: g.disk_reads,
            promotions: g.promotions,
            demotions: g.demotions,
        }
    }
}

/// RAII guard that synchronizes `stream` under `DeviceGuard` on `Err` or panic unwind
/// whenever `armed` is true.
pub(crate) struct StreamSyncGuard<'a> {
    pub(crate) tickets: &'a TicketRing,
    pub(crate) stream: StreamHandle,
    pub(crate) armed: bool,
}

impl Drop for StreamSyncGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let rt = self.tickets.runtime();
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id()).ok();
            let _ = rt.stream_synchronize(self.stream);
        }
    }
}

/// Reject overlapping `[start..end)` destination ranges before parallel or GPU writes.
fn check_disjoint_ranges(ranges: &mut [(usize, usize)], label: &str) -> Result<()> {
    if ranges.len() > 1 {
        ranges.sort_unstable_by_key(|&(start, _)| start);
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(LoaderError::InvalidArgument(format!(
                    "overlapping destination ranges in {label}: [{}..{}) and [{}..{})",
                    pair[0].0, pair[0].1, pair[1].0, pair[1].1
                )));
            }
        }
    }
    Ok(())
}

/// Copy in-memory fields, zero uncovered `PackedRecord` padding, and enqueue file-backed
/// spans from `backing` targeting `dst[dst_off..dst_off + backing.nbytes()]`.
fn lower_backing_into(
    backing: &WeightBacking,
    dst: &mut [u8],
    dst_off: usize,
    scatter_reads: &mut Vec<ScatterRead>,
) -> Result<()> {
    match backing {
        WeightBacking::File { fp, layout, nbytes } => {
            scatter_reads.push(ScatterRead {
                fp: Arc::clone(fp),
                layout: layout.clone(),
                dst_offset: dst_off,
                len: *nbytes,
            });
            Ok(())
        }
        WeightBacking::Memory(src) => {
            let end = dst_off.checked_add(src.len()).ok_or_else(|| {
                LoaderError::InvalidArgument("memory backing offset overflowed".into())
            })?;
            if end > dst.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "destination slice [{dst_off}..{end}) exceeds buffer length {}",
                    dst.len()
                )));
            }
            dst[dst_off..end].copy_from_slice(src);
            Ok(())
        }
        WeightBacking::PackedRecord {
            record_stride,
            fields,
        } => {
            let rec_end = dst_off.checked_add(*record_stride).ok_or_else(|| {
                LoaderError::InvalidArgument("packed record offset overflowed".into())
            })?;
            if rec_end > dst.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "destination slice [{dst_off}..{rec_end}) exceeds buffer length {}",
                    dst.len()
                )));
            }
            let rec_dst = &mut dst[dst_off..rec_end];
            let (mut prev_end, mut sorted_disjoint) = (0usize, true);
            for f in fields {
                let end = f.record_offset.checked_add(f.nbytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("packed field offset + nbytes overflowed".into())
                })?;
                if end > *record_stride {
                    return Err(LoaderError::InvalidArgument(format!(
                        "packed field range [{}..{end}) exceeds record_stride {record_stride}",
                        f.record_offset
                    )));
                }
                sorted_disjoint &= f.record_offset >= prev_end;
                prev_end = prev_end.max(end);
            }
            if !sorted_disjoint {
                rec_dst.fill(0);
            }
            let mut cursor = 0usize;
            for f in fields {
                if sorted_disjoint && f.record_offset > cursor {
                    rec_dst[cursor..f.record_offset].fill(0);
                }
                let actual = match &f.source {
                    PackedFieldSource::File { nbytes, .. } => *nbytes,
                    PackedFieldSource::Memory(src) => src.len(),
                };
                if actual > f.nbytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "packed field {actual}B exceeds slot field {}B",
                        f.nbytes
                    )));
                }
                match &f.source {
                    PackedFieldSource::File { fp, layout, nbytes } => {
                        scatter_reads.push(ScatterRead {
                            fp: Arc::clone(fp),
                            layout: layout.clone(),
                            dst_offset: dst_off + f.record_offset,
                            len: *nbytes,
                        });
                    }
                    PackedFieldSource::Memory(src) => {
                        rec_dst[f.record_offset..f.record_offset + src.len()].copy_from_slice(src);
                    }
                }
                if sorted_disjoint && actual < f.nbytes {
                    rec_dst[f.record_offset + actual..f.record_offset + f.nbytes].fill(0);
                }
                cursor = f.record_offset + f.nbytes;
            }
            if sorted_disjoint && cursor < *record_stride {
                rec_dst[cursor..].fill(0);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_ffi::FakeGpuRuntime;
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn tier2a_demotes_to_tier2b_and_promotes_back_without_disk_reread() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("blob.bin");
        let payload_a = vec![0x11u8; 4096];
        let payload_b = vec![0x22u8; 4096];
        let payload_c = vec![0x33u8; 4096];
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&payload_a).unwrap();
            f.write_all(&payload_b).unwrap();
            f.write_all(&payload_c).unwrap();
        }
        let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 4096,
                max_private_bytes: 8192,
                slab_bytes: 4096,
                bounce_slots: 2,
                bounce_slot_bytes: 4096,
                enable_direct_io: true,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::File {
            fp: fp.clone(),
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        });
        let wb = store.register_weight(WeightBacking::File {
            fp: fp.clone(),
            layout: SliceLayout::Contiguous { offset: 4096 },
            nbytes: 4096,
        });
        let wc = store.register_weight(WeightBacking::File {
            fp,
            layout: SliceLayout::Contiguous { offset: 8192 },
            nbytes: 4096,
        });

        let mut dst = vec![0u8; 4096];
        let s = StreamHandle(1);

        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(dst, payload_a);
        assert_eq!(store.stats().tier2a_entries, 1);

        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(store.stats().tier2a_hits, 1);

        unsafe {
            store
                .transfer_to_gpu(wb, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(dst, payload_b);
        assert_eq!(store.stats().demotions, 1);
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().tier2b_entries, 1);

        let reads_before = store.stats().disk_reads;
        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(dst, payload_a);
        assert_eq!(store.stats().disk_reads, reads_before);
        assert_eq!(store.stats().tier2b_hits, 1);
        assert_eq!(store.stats().promotions, 1);

        unsafe {
            store
                .transfer_to_gpu(wc, dst.as_mut_ptr() as usize, s, &ring, false)
                .unwrap();
        }
        assert_eq!(dst, payload_c);
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().tier2b_entries, 1);
    }

    #[test]
    fn packed_record_assembles_fields_into_single_dma() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 8).unwrap());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 16384,
                max_private_bytes: 0,
                slab_bytes: 16384,
                bounce_slots: 2,
                bounce_slot_bytes: 4096,
                enable_direct_io: false,
            },
        )
        .unwrap();

        let rec_id = store.register_weight(WeightBacking::PackedRecord {
            record_stride: 128,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 16,
                    source: PackedFieldSource::Memory(Arc::new(vec![0xAA; 16])),
                },
                PackedField {
                    record_offset: 64,
                    nbytes: 32,
                    source: PackedFieldSource::Memory(Arc::new(vec![0xBB; 32])),
                },
            ],
        });

        let mut dst = vec![0u8; 128];
        let before = gpu.stats().h2d_calls;
        unsafe {
            store
                .transfer_to_gpu(
                    rec_id,
                    dst.as_mut_ptr() as usize,
                    StreamHandle(1),
                    &ring,
                    true,
                )
                .unwrap();
        }
        assert_eq!(gpu.stats().h2d_calls - before, 1);
        assert_eq!(&dst[0..16], &[0xAA; 16]);
        assert_eq!(&dst[64..96], &[0xBB; 32]);
    }

    #[test]
    fn shared_host_store_protects_inflight_tier2a_and_bounce_across_gpu_rings() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_auto_ready(false);
        gpu.set_device(0).unwrap();

        let ring0 = Arc::new(TicketRing::new_on_device(gpu.clone(), 8, Some(0)).unwrap());
        let ring1 = Arc::new(TicketRing::new_on_device(gpu.clone(), 8, Some(1)).unwrap());

        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 4096,
                max_private_bytes: 0,
                slab_bytes: 4096,
                bounce_slots: 1,
                bounce_slot_bytes: 4096,
                enable_direct_io: false,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x11; 4096])));
        let wb = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x22; 4096])));
        let wc = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x33; 4096])));

        let mut dst0 = vec![0u8; 4096];
        let mut dst1 = vec![0u8; 4096];

        let t0 = unsafe {
            store
                .transfer_to_gpu(
                    wa,
                    dst0.as_mut_ptr() as usize,
                    StreamHandle(10),
                    &ring0,
                    true,
                )
                .unwrap()
        };
        assert!(!ring0.is_complete(t0).unwrap());
        assert_eq!(store.stats().tier2a_entries, 1);

        for _ in 0..2 {
            unsafe {
                store
                    .transfer_to_gpu(
                        wb,
                        dst1.as_mut_ptr() as usize,
                        StreamHandle(20),
                        &ring1,
                        true,
                    )
                    .unwrap();
            }
            assert_eq!(gpu.last_h2d_device(), 1);
            assert_eq!(gpu.get_device().unwrap(), 0);
        }
        assert_eq!(dst1, vec![0x22; 4096]);
        assert_eq!(store.stats().tier2a_entries, 1);
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 1);
        assert!(store.stats().bounce_bytes > 0);

        let syncs_before = gpu.stats().event_syncs;
        unsafe {
            store
                .transfer_to_gpu(
                    wc,
                    dst0.as_mut_ptr() as usize,
                    StreamHandle(10),
                    &ring0,
                    false,
                )
                .unwrap();
        }
        assert!(gpu.stats().event_syncs > syncs_before);
        assert_eq!(dst0, vec![0x33; 4096]);

        let syncs_before_unreg = gpu.stats().event_syncs;
        store.unregister_weight(wa).unwrap();
        assert!(gpu.stats().event_syncs > syncs_before_unreg);
        assert!(ring0.is_complete(t0).unwrap());
        assert_eq!(store.stats().tier2a_entries, 0);
    }

    #[test]
    fn tier2b_promotion_under_full_tier2b_never_evicts_itself() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 4096,
                max_private_bytes: 4096,
                slab_bytes: 4096,
                bounce_slots: 1,
                bounce_slot_bytes: 4096,
                enable_direct_io: false,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xAA; 4096])));
        let wb = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xBB; 4096])));
        let mut dst = vec![0u8; 4096];
        let s = StreamHandle(1);

        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
            store
                .transfer_to_gpu(wb, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().tier2b_entries, 1);

        dst.fill(0);
        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(dst, vec![0xAA; 4096]);
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().pinned_used_bytes, 4096);
        assert_eq!(store.stats().private_used_bytes, 0);
    }

    #[test]
    fn cached_weight_tracks_distinct_streams_on_same_ring() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_auto_ready(false);
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 4096,
                max_private_bytes: 0,
                slab_bytes: 4096,
                bounce_slots: 1,
                bounce_slot_bytes: 4096,
                enable_direct_io: false,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x42; 4096])));
        let mut dst1 = vec![0u8; 4096];
        let mut dst2 = vec![0u8; 4096];
        let s1 = StreamHandle(10);
        let s2 = StreamHandle(20);

        unsafe {
            store
                .transfer_to_gpu(wa, dst1.as_mut_ptr() as usize, s1, &ring, true)
                .unwrap();
            store
                .transfer_to_gpu(wa, dst2.as_mut_ptr() as usize, s2, &ring, true)
                .unwrap();
        }
        gpu.stream_synchronize(s2).unwrap();
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 1);

        gpu.stream_synchronize(s1).unwrap();
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 0);
    }

    #[test]
    fn transfer_batch_copies_all_and_syncs_stream_on_partial_failure() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        gpu.set_auto_ready(false);
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 16384,
                max_private_bytes: 0,
                slab_bytes: 16384,
                bounce_slots: 1,
                bounce_slot_bytes: 4096,
                enable_direct_io: false,
            },
        )
        .unwrap();

        let w1 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x11; 64])));
        let w2 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x22; 64])));
        let copy = StreamHandle(2);

        let mut d1 = vec![0u8; 64];
        let mut d2 = vec![0u8; 64];
        let t = unsafe {
            store
                .transfer_batch(
                    &[w1, w2],
                    &[d1.as_mut_ptr() as usize, d2.as_mut_ptr() as usize],
                    copy,
                    &ring,
                    true,
                )
                .unwrap()
        };
        assert!(t > 0);
        assert_eq!(d1, vec![0x11; 64]);
        assert_eq!(d2, vec![0x22; 64]);

        // Failure on item 2 must synchronize `copy` so item 1's DMA finishes before returning Err.
        let syncs_before = gpu.stats().stream_syncs;
        let res = unsafe {
            store.transfer_batch(
                &[w1, WeightId(999_999)],
                &[d1.as_mut_ptr() as usize, d2.as_mut_ptr() as usize],
                copy,
                &ring,
                true,
            )
        };
        assert!(res.is_err());
        assert_eq!(gpu.stats().stream_syncs, syncs_before + 1);
    }

    #[test]
    fn alloc_with_eviction_trims_empty_slabs_for_oversized_weight() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        // Two 4096B slabs fill the 8192B cap; then an 8192B weight requires trimming them!
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 8192,
                max_private_bytes: 0,
                slab_bytes: 4096,
                bounce_slots: 1,
                bounce_slot_bytes: 4096,
                enable_direct_io: false,
            },
        )
        .unwrap();

        let s1 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x11; 4096])));
        let s2 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x22; 4096])));
        let big = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x99; 8192])));
        let mut dst4 = vec![0u8; 4096];
        let mut dst8 = vec![0u8; 8192];
        let s = StreamHandle(1);

        unsafe {
            store
                .transfer_to_gpu(s1, dst4.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
            store
                .transfer_to_gpu(s2, dst4.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(store.stats().pinned_reserved_bytes, 8192);

        // Two touches pass 2-hit scan resistance; on the 2nd touch, `big` evicts s1+s2,
        // trims the empty 4096B slabs, and caches in a fresh 8192B slab!
        for _ in 0..2 {
            unsafe {
                store
                    .transfer_to_gpu(big, dst8.as_mut_ptr() as usize, s, &ring, true)
                    .unwrap();
            }
        }
        assert_eq!(dst8, vec![0x99; 8192]);
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().pinned_used_bytes, 8192);
    }

    #[test]
    fn tier2b_promotion_is_deferred_while_active_reader_holds_pin() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 4096,
                max_private_bytes: 4096,
                slab_bytes: 4096,
                bounce_slots: 1,
                bounce_slot_bytes: 4096,
                enable_direct_io: false,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xAA; 4096])));
        let wb = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xBB; 4096])));
        let mut dst = vec![0u8; 4096];
        let s = StreamHandle(1);

        // Put `wa` in Tier 2b by loading `wa`, then `wb` (demotes `wa` to Tier 2b).
        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
            store
                .transfer_to_gpu(wb, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(store.stats().tier2b_entries, 1);

        // Simulate an active Tier 2b bounce reader holding `EntryReadPin` outside `inner`.
        let pin = {
            let mut g = store.inner.lock();
            g.cached.get_mut(&wa).unwrap().active_readers += 1;
            EntryReadPin::new(&store, wa)
        };
        let promos_before = store.stats().promotions;
        dst.fill(0);
        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        // Must bounce-stream without promoting or freeing `wa`'s Tier 2b span!
        assert_eq!(dst, vec![0xAA; 4096]);
        assert_eq!(store.stats().promotions, promos_before);
        assert_eq!(store.stats().tier2b_entries, 1);

        // Once the active reader drops its pin, the next cached hit promotes cleanly.
        drop(pin);
        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(store.stats().promotions, promos_before + 1);
    }

    #[test]
    fn strided_and_gather_file_weights_and_packed_records_transfer_in_one_dma() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("matrix.bin");
        // 8 rows × 16 bytes (128 bytes total)
        let data: Vec<u8> = (0u8..128).collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 32768,
                max_private_bytes: 0,
                slab_bytes: 32768,
                bounce_slots: 2,
                bounce_slot_bytes: 4096,
                enable_direct_io: true,
            },
        )
        .unwrap();

        // Columns [4..12) across 8 rows (8 × 8 = 64B).
        let strided_layout = SliceLayout::strided_2d(4, 8, 16, 8);
        let w_strided = store.register_weight(WeightBacking::File {
            fp: fp.clone(),
            layout: strided_layout.clone(),
            nbytes: 64,
        });
        let gather_layout = SliceLayout::gather(0, [(1, 5), (22, 7), (99, 4)]);
        let w_gather = store.register_weight(WeightBacking::File {
            fp: fp.clone(),
            layout: gather_layout.clone(),
            nbytes: 16,
        });
        let w_packed = store.register_weight(WeightBacking::PackedRecord {
            record_stride: 128,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 64,
                    source: PackedFieldSource::File {
                        fp: fp.clone(),
                        layout: strided_layout,
                        nbytes: 64,
                    },
                },
                PackedField {
                    record_offset: 64,
                    nbytes: 16,
                    source: PackedFieldSource::File {
                        fp,
                        layout: gather_layout,
                        nbytes: 16,
                    },
                },
            ],
        });

        let mut exp_strided = Vec::new();
        for r in 0..8 {
            exp_strided.extend_from_slice(&data[r * 16 + 4..r * 16 + 12]);
        }
        let mut exp_gather = Vec::new();
        exp_gather.extend_from_slice(&data[1..6]);
        exp_gather.extend_from_slice(&data[22..29]);
        exp_gather.extend_from_slice(&data[99..103]);

        let s = StreamHandle(1);

        // Cached strided transfer -> compacted into Tier 2a, 1 contiguous H2D DMA.
        let mut dst_s = vec![0u8; 64];
        let h2d_before = gpu.stats().h2d_calls;
        unsafe {
            store
                .transfer_to_gpu(w_strided, dst_s.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(gpu.stats().h2d_calls - h2d_before, 1);
        assert_eq!(dst_s, exp_strided);

        // Uncached bounce transfer on gather layout -> exact bytes, does not populate Tier 2a.
        let mut dst_g = vec![0u8; 16];
        unsafe {
            store
                .transfer_to_gpu(w_gather, dst_g.as_mut_ptr() as usize, s, &ring, false)
                .unwrap();
        }
        assert_eq!(dst_g, exp_gather);
        assert_eq!(store.stats().tier2a_entries, 1);

        // PackedRecord combining strided + gather fields -> 1 contiguous H2D DMA.
        let mut dst_p = vec![0u8; 128];
        let h2d_before = gpu.stats().h2d_calls;
        unsafe {
            store
                .transfer_to_gpu(w_packed, dst_p.as_mut_ptr() as usize, s, &ring, true)
                .unwrap();
        }
        assert_eq!(gpu.stats().h2d_calls - h2d_before, 1);
        assert_eq!(&dst_p[0..64], &exp_strided[..]);
        assert_eq!(&dst_p[64..80], &exp_gather[..]);
    }

    #[test]
    fn uncached_strided_and_gather_stream_incrementally_across_bounce_slots() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("multi_bounce.bin");
        // 40 rows × 512B = 20,480B; strided slice of 250B/row = 10,000B (> 2 × 4096B bounce slots,
        // cutting across row boundaries at byte 4096 and byte 8192!).
        let data: Vec<u8> = (0..20_480usize)
            .map(|i| (((i * 29) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

        let strided = SliceLayout::strided_2d(100, 250, 512, 40);
        let mut exp_strided = Vec::with_capacity(10_000);
        for r in 0..40 {
            exp_strided.extend_from_slice(&data[100 + r * 512..350 + r * 512]);
        }

        // Gather of 3 variable-length spans totaling 9,500B (> 2 × 4096B bounce slots).
        let g_spans = [(50u64, 3000usize), (6000, 3500), (14_000, 3000)];
        let gather = SliceLayout::gather(0, g_spans);
        let mut exp_gather = Vec::with_capacity(9500);
        for (off, len) in g_spans {
            exp_gather.extend_from_slice(&data[off as usize..off as usize + len]);
        }

        for max_pinned in [8192usize, 0usize] {
            let gpu = Arc::new(FakeGpuRuntime::new());
            let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
            let store = HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: max_pinned,
                    max_private_bytes: 0,
                    slab_bytes: 4096,
                    bounce_slots: 2,
                    bounce_slot_bytes: 4096,
                    enable_direct_io: true,
                },
            )
            .unwrap();

            let ws = store.register_weight(WeightBacking::File {
                fp: fp.clone(),
                layout: strided.clone(),
                nbytes: 10_000,
            });
            let wg = store.register_weight(WeightBacking::File {
                fp: fp.clone(),
                layout: gather.clone(),
                nbytes: 9500,
            });
            let s = StreamHandle(1);

            let mut dst_s = vec![0u8; 10_000];
            let before = gpu.stats().h2d_calls;
            unsafe {
                store
                    .transfer_to_gpu(ws, dst_s.as_mut_ptr() as usize, s, &ring, false)
                    .unwrap();
            }
            assert_eq!(dst_s, exp_strided);
            assert_eq!(gpu.stats().h2d_calls - before, 3); // ceil(10000 / 4096) incremental chunks

            let mut dst_g = vec![0u8; 9500];
            let before = gpu.stats().h2d_calls;
            unsafe {
                store
                    .transfer_to_gpu(wg, dst_g.as_mut_ptr() as usize, s, &ring, false)
                    .unwrap();
            }
            assert_eq!(dst_g, exp_gather);
            assert_eq!(gpu.stats().h2d_calls - before, 3); // ceil(9500 / 4096) incremental chunks
            assert_eq!(store.stats().tier2a_entries, 0);
        }
    }

    #[test]
    fn bulk_gpu_region_coalesces_preserves_tier2a_gaps_wddm_and_oversized() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("bulk.bin");
        let data: Vec<u8> = (0..128 * 1024usize)
            .map(|i| (((i * 23) ^ (i >> 6)) & 0xFF) as u8)
            .collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

        for max_pinned in [256 * 1024usize, 0usize] {
            let gpu = Arc::new(FakeGpuRuntime::new());
            let ring = Arc::new(TicketRing::new(gpu.clone(), 64).unwrap());
            let store = HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: max_pinned,
                    max_private_bytes: 256 * 1024,
                    slab_bytes: 64 * 1024,
                    bounce_slots: 4,
                    bounce_slot_bytes: 8192,
                    enable_direct_io: true,
                },
            )
            .unwrap();

            // Register 32 small PackedRecords (each 128B: 40B file + 24B pad + 32B memory + 32B pad),
            // 1 Tier-2a cached item in the middle, 1 Tier-2b cached item, and 1 oversized (> 8192B) item.
            let mut w_small = Vec::new();
            for i in 0..32usize {
                let off = (i * 256 + 17) as u64;
                let mem = vec![0x80u8.wrapping_add(i as u8); 32];
                let w = store.register_weight(WeightBacking::PackedRecord {
                    record_stride: 128,
                    fields: vec![
                        PackedField {
                            record_offset: 0,
                            nbytes: 40,
                            source: PackedFieldSource::File {
                                fp: Arc::clone(&fp),
                                layout: SliceLayout::Contiguous { offset: off },
                                nbytes: 40,
                            },
                        },
                        PackedField {
                            record_offset: 64,
                            nbytes: 32,
                            source: PackedFieldSource::Memory(Arc::new(mem)),
                        },
                    ],
                });
                w_small.push(w);
            }
            let w_t2a = store.register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 40_000 },
                nbytes: 256,
            });
            let w_big = store.register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 50_000 },
                nbytes: 12_000, // > 8192B bounce slot
            });

            let s = StreamHandle(1);
            // Warm `w_t2a` into Tier 2a (or Tier 2b when max_pinned == 0).
            let mut warm_buf = vec![0u8; 256];
            unsafe {
                store
                    .transfer_to_gpu(w_t2a, warm_buf.as_mut_ptr() as usize, s, &ring, true)
                    .unwrap();
            }

            // Layout inside one contiguous GPU region with:
            // - items 0..16 placed with 32B alignment gaps (coalesced into 1 H2D!)
            // - w_t2a placed right after item 15 (must NOT be overwritten by neighbor coalescing!)
            // - items 16..32 placed right after w_t2a (coalesced into 1 H2D!)
            // - a large 80 KiB untouched gap (> MAX_GPU_COALESCE_GAP) filled with sentinel 0xCC
            // - w_big (> bounce slot) at the end
            let mut targets = Vec::new();
            let mut off = 0usize;
            for &w in &w_small[..16] {
                targets.push((w, off));
                off += 128 + 32; // 32B inter-item padding gap
            }
            let t2a_off = off;
            targets.push((w_t2a, t2a_off));
            off += 256;
            let after_t2a_off = off;
            for &w in &w_small[16..] {
                targets.push((w, off));
                off += 128;
            }
            let big_gap_start = off;
            let big_gap_len = MAX_GPU_COALESCE_GAP + 16_384;
            let big_off = big_gap_start + big_gap_len;
            targets.push((w_big, big_off));
            let total_region = big_off + 12_000;

            // Pass targets in reverse order to verify internal sorting by offset.
            targets.reverse();

            // Pre-fill region with sentinel 0xCC to prove small gaps & packed padding are zeroed
            // while the > 64 KiB large gap stays untouched!
            let mut gpu_region = vec![0xCCu8; total_region];
            let h2d_before = gpu.stats().h2d_calls;
            let t = unsafe {
                store
                    .transfer_weights_into_gpu_region(
                        gpu_region.as_mut_ptr() as usize,
                        total_region,
                        &targets,
                        s,
                        &ring,
                    )
                    .unwrap()
            };
            ring.sync_host(t).unwrap();
            let h2d_used = gpu.stats().h2d_calls - h2d_before;
            // 34 items total -> coalesced to <= 6 H2D calls (not 34)!
            assert!(
                h2d_used <= 6,
                "expected <= 6 coalesced H2D calls, got {h2d_used}"
            );
            if max_pinned == 0 {
                assert_eq!(store.stats().bounce_bytes, 0);
            }

            // Verify every small packed item + zeroed internal/inter-item padding.
            for i in 0..16usize {
                let base = i * 160;
                let file_off = i * 256 + 17;
                assert_eq!(&gpu_region[base..base + 40], &data[file_off..file_off + 40]);
                assert_eq!(&gpu_region[base + 40..base + 64], &[0u8; 24]);
                assert_eq!(
                    &gpu_region[base + 64..base + 96],
                    &vec![0x80u8.wrapping_add(i as u8); 32][..]
                );
                assert_eq!(&gpu_region[base + 96..base + 128], &[0u8; 32]);
                if i + 1 < 16 {
                    assert_eq!(&gpu_region[base + 128..base + 160], &[0u8; 32]);
                }
            }
            // Verify Tier-2a middle item was NOT clobbered!
            assert_eq!(&gpu_region[t2a_off..t2a_off + 256], &data[40_000..40_256]);
            for i in 16..32usize {
                let base = after_t2a_off + (i - 16) * 128;
                let file_off = i * 256 + 17;
                assert_eq!(&gpu_region[base..base + 40], &data[file_off..file_off + 40]);
                assert_eq!(&gpu_region[base + 40..base + 64], &[0u8; 24]);
                assert_eq!(
                    &gpu_region[base + 64..base + 96],
                    &vec![0x80u8.wrapping_add(i as u8); 32][..]
                );
                assert_eq!(&gpu_region[base + 96..base + 128], &[0u8; 32]);
            }
            // Large > 64 KiB gap must remain untouched (sentinel 0xCC).
            assert!(
                gpu_region[big_gap_start..big_off]
                    .iter()
                    .all(|&b| b == 0xCC)
            );
            // Oversized item matches exactly.
            assert_eq!(
                &gpu_region[big_off..big_off + 12_000],
                &data[50_000..62_000]
            );
        }
    }

    #[test]
    fn bulk_host_and_gpu_reject_invalid_and_sync_stream_on_partial_failure() {
        let dir = tempfile::tempdir().unwrap();
        let p_ok = dir.path().join("ok.bin");
        let p_bad = dir.path().join("bad.bin");
        File::create(&p_ok)
            .unwrap()
            .write_all(&vec![0x11u8; 8192])
            .unwrap();
        File::create(&p_bad)
            .unwrap()
            .write_all(&vec![0x22u8; 8192])
            .unwrap();
        let fp_ok = Arc::new(FileFingerprint::from_path(&p_ok).unwrap());
        let fp_bad = Arc::new(FileFingerprint::from_path(&p_bad).unwrap());

        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 64 * 1024,
                max_private_bytes: 0,
                slab_bytes: 64 * 1024,
                bounce_slots: 2,
                bounce_slot_bytes: 4096,
                enable_direct_io: true,
            },
        )
        .unwrap();

        let w1 = store.register_weight(WeightBacking::File {
            fp: fp_ok,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        });
        let w2 = store.register_weight(WeightBacking::File {
            fp: fp_bad,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        });

        let mut buf = vec![0u8; 8192];
        // Overlapping targets rejected before touching disk or GPU.
        assert!(matches!(
            store.populate_weights_into_slice(&mut buf, &[(w1, 0), (w2, 2048)]),
            Err(LoaderError::InvalidArgument(_))
        ));
        let h2d_before = gpu.stats().h2d_calls;
        let err = unsafe {
            store.transfer_weights_into_gpu_region(
                buf.as_mut_ptr() as usize,
                buf.len(),
                &[(w1, 0), (w2, 2048)],
                StreamHandle(1),
                &ring,
            )
        }
        .unwrap_err();
        assert!(matches!(err, LoaderError::InvalidArgument(_)));
        assert_eq!(gpu.stats().h2d_calls, h2d_before);

        // Unknown WeightId rejected before DMA.
        let err = unsafe {
            store.transfer_weights_into_gpu_region(
                buf.as_mut_ptr() as usize,
                buf.len(),
                &[(WeightId(999_999), 0)],
                StreamHandle(1),
                &ring,
            )
        }
        .unwrap_err();
        assert!(matches!(err, LoaderError::InvalidArgument(_)));

        // Mutate second file so chunk 0 (4096B = full bounce slot) succeeds H2D and chunk 1 fails:
        // must return CheckpointError AND synchronize the stream!
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&p_bad)
            .unwrap();
        f.set_len(128).unwrap();
        drop(f);

        let syncs_before = gpu.stats().stream_syncs;
        let err = unsafe {
            store.transfer_weights_into_gpu_region(
                buf.as_mut_ptr() as usize,
                buf.len(),
                &[(w1, 0), (w2, 4096)],
                StreamHandle(1),
                &ring,
            )
        }
        .unwrap_err();
        assert!(matches!(err, LoaderError::Checkpoint(_)));
        assert!(gpu.stats().stream_syncs > syncs_before);

        // Pure Tier-2a bulk transfer must NOT eagerly allocate BounceRing.
        let gpu2 = Arc::new(FakeGpuRuntime::new());
        let ring2 = Arc::new(TicketRing::new(gpu2.clone(), 16).unwrap());
        let store2 = HostStore::new(
            gpu2.clone(),
            HostStoreConfig {
                max_pinned_bytes: 64 * 1024,
                max_private_bytes: 0,
                slab_bytes: 64 * 1024,
                bounce_slots: 2,
                bounce_slot_bytes: 4096,
                enable_direct_io: true,
            },
        )
        .unwrap();
        let w_hot = store2.register_weight(WeightBacking::Memory(Arc::new(vec![0x77u8; 256])));
        let mut tmp = vec![0u8; 256];
        unsafe {
            store2
                .transfer_to_gpu(
                    w_hot,
                    tmp.as_mut_ptr() as usize,
                    StreamHandle(1),
                    &ring2,
                    true,
                )
                .unwrap();
        }
        assert_eq!(store2.stats().bounce_bytes, 0);
        let mut dst_hot = vec![0u8; 256];
        unsafe {
            store2
                .transfer_weights_into_gpu_region(
                    dst_hot.as_mut_ptr() as usize,
                    dst_hot.len(),
                    &[(w_hot, 0)],
                    StreamHandle(1),
                    &ring2,
                )
                .unwrap();
        }
        assert_eq!(dst_hot, vec![0x77u8; 256]);
        assert_eq!(store2.stats().bounce_bytes, 0);

        // Overflowing BounceRing config must fail cleanly with InvalidArgument (never wrap).
        let store_ovf = HostStore::new(
            gpu2.clone(),
            HostStoreConfig {
                max_pinned_bytes: 64 * 1024,
                max_private_bytes: 0,
                slab_bytes: 64 * 1024,
                bounce_slots: 4,
                bounce_slot_bytes: (isize::MAX as usize) / 2,
                enable_direct_io: false,
            },
        )
        .unwrap();
        let w_ovf = store_ovf.register_weight(WeightBacking::Memory(Arc::new(vec![1u8; 64])));
        let err = unsafe {
            store_ovf.transfer_weights_into_gpu_region(
                dst_hot.as_mut_ptr() as usize,
                dst_hot.len(),
                &[(w_ovf, 0)],
                StreamHandle(1),
                &ring2,
            )
        }
        .unwrap_err();
        assert!(matches!(err, LoaderError::InvalidArgument(_)));
    }

    #[test]
    fn mapped_region_evicts_coldest_tier2a_slabs_caps_growth_and_restores_budget() {
        let page = os_page_size().max(4096);
        let slab = 2 * page;
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 32).unwrap());
        let store = Arc::new(
            HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: 4 * slab,
                    max_private_bytes: 2 * slab,
                    slab_bytes: slab,
                    bounce_slots: 2,
                    bounce_slot_bytes: page,
                    enable_direct_io: false,
                },
            )
            .unwrap(),
        );

        // Fill 4 Tier 2a slabs completely (`4 * slab`).
        let wids: Vec<WeightId> = (0u8..4)
            .map(|i| store.register_weight(WeightBacking::Memory(Arc::new(vec![i + 1; slab]))))
            .collect();
        let mut dst = vec![0u8; slab];
        for &w in &wids {
            unsafe {
                store
                    .transfer_to_gpu(w, dst.as_mut_ptr() as usize, StreamHandle(1), &ring, true)
                    .unwrap();
            }
        }
        // Heat up wids[2] and wids[3] so their slabs are strictly hotter than wids[0]/wids[1].
        for _ in 0..3 {
            for &w in &wids[2..4] {
                unsafe {
                    store
                        .transfer_to_gpu(w, dst.as_mut_ptr() as usize, StreamHandle(1), &ring, true)
                        .unwrap();
                }
            }
        }
        let st0 = store.stats();
        assert_eq!(st0.pinned_reserved_bytes, 4 * slab);
        assert_eq!(st0.tier2a_entries, 4);
        assert_eq!(st0.mapped_pinned_bytes, 0);
        assert_eq!(gpu.stats().registered_regions, 4);

        // Reserve `2 * slab` mapped region: must drain & unpin the 2 coldest slabs (demoting to Tier 2b),
        // keeping the 2 hotter slabs in Tier 2a and total pinned <= max_pinned_bytes.
        let r1 = store.allocate_mapped_region(2 * slab).unwrap();
        let st1 = store.stats();
        assert_eq!(st1.mapped_pinned_bytes, 2 * slab);
        assert_eq!(st1.max_pinned_bytes, 4 * slab);
        assert_eq!(st1.pinned_reserved_bytes, 2 * slab);
        assert_eq!(st1.tier2a_entries, 2);
        assert_eq!(st1.tier2b_entries, 2);
        assert_eq!(st1.demotions, 2);
        // Only the 2 remaining Tier 2a slabs are GPU-registered so far (`r1` is not registered yet).
        assert_eq!(gpu.stats().registered_regions, 2);

        // Hot entries wids[2] and wids[3] must still hit Tier 2a directly.
        let hits_before = store.stats().tier2a_hits;
        for &w in &wids[2..4] {
            unsafe {
                store
                    .transfer_to_gpu(w, dst.as_mut_ptr() as usize, StreamHandle(1), &ring, true)
                    .unwrap();
            }
        }
        assert_eq!(store.stats().tier2a_hits, hits_before + 2);

        // While `r1` holds `2 * slab`, Tier 2a cannot grow past `4 * slab - 2 * slab = 2 * slab`.
        let w4 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x55; slab])));
        for _ in 0..2 {
            unsafe {
                store
                    .transfer_to_gpu(w4, dst.as_mut_ptr() as usize, StreamHandle(1), &ring, true)
                    .unwrap();
            }
        }
        assert!(store.stats().pinned_reserved_bytes <= 2 * slab);
        assert_eq!(store.stats().mapped_pinned_bytes, 2 * slab);

        // Soft eviction-first: a second `4 * slab` mapped region exceeds `max_pinned_bytes` (total `6 * slab`),
        // drains 100% of remaining idle Tier 2a slabs, and still permits `BounceRing` transfers because
        // configured `max_pinned_bytes > 0`.
        let r2 = store.allocate_mapped_region(4 * slab).unwrap();
        let st2 = store.stats();
        assert_eq!(st2.mapped_pinned_bytes, 6 * slab);
        assert_eq!(st2.max_pinned_bytes, 4 * slab);
        assert_eq!(st2.pinned_reserved_bytes, 0);
        assert_eq!(st2.tier2a_entries, 0);

        let w_cold = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xAB; page])));
        let mut dst_small = vec![0u8; page];
        unsafe {
            store
                .transfer_to_gpu(
                    w_cold,
                    dst_small.as_mut_ptr() as usize,
                    StreamHandle(1),
                    &ring,
                    false,
                )
                .unwrap();
        }
        assert_eq!(dst_small, vec![0xAB; page]);
        assert!(store.stats().bounce_bytes > 0);
        assert_eq!(store.stats().pinned_reserved_bytes, 0);

        // Dropping both mapped regions restores full `4 * slab` Tier 2a headroom.
        drop(r1);
        assert_eq!(store.stats().mapped_pinned_bytes, 4 * slab);
        drop(r2);
        assert_eq!(store.stats().mapped_pinned_bytes, 0);

        for &w in &wids {
            for _ in 0..2 {
                unsafe {
                    store
                        .transfer_to_gpu(w, dst.as_mut_ptr() as usize, StreamHandle(1), &ring, true)
                        .unwrap();
                }
            }
        }
        assert_eq!(store.stats().pinned_reserved_bytes, 4 * slab);
        assert_eq!(store.stats().tier2a_entries, 4);
    }

    #[test]
    fn mapped_region_protects_inflight_tier2a_respects_set_budgets_and_handles_edge_cases() {
        let page = os_page_size().max(4096);
        let slab = 4 * page;
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 64).unwrap());
        let store = Arc::new(
            HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: 2 * slab,
                    max_private_bytes: 0,
                    slab_bytes: slab,
                    bounce_slots: 2,
                    bounce_slot_bytes: page,
                    enable_direct_io: false,
                },
            )
            .unwrap(),
        );

        // Put an entry into Tier 2a with an in-flight (non-complete) DMA lease.
        gpu.set_auto_ready(false);
        let w_busy = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x11; page])));
        let w_idle = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x22; page])));
        let mut dst = vec![0u8; page];
        unsafe {
            store
                .transfer_to_gpu(
                    w_busy,
                    dst.as_mut_ptr() as usize,
                    StreamHandle(1),
                    &ring,
                    true,
                )
                .unwrap();
        }
        // Keep w_busy in-flight while allocating mapped region (`6 * page`, leaving `2 * page < slab`).
        let r_big = store.allocate_mapped_region(6 * page).unwrap();
        // Busy slab MUST NOT be evicted while DMA is in flight.
        assert_eq!(store.stats().mapped_pinned_bytes, 6 * page);
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().pinned_reserved_bytes, slab);

        // Because the slab is already over effective Tier 2a budget (`slab > 2 * page`), a new weight
        // must NOT allocate inside that oversized slab and keep it pinned open.
        for _ in 0..2 {
            unsafe {
                store
                    .transfer_to_gpu(
                        w_idle,
                        dst.as_mut_ptr() as usize,
                        StreamHandle(1),
                        &ring,
                        true,
                    )
                    .unwrap();
            }
        }
        assert_eq!(store.stats().tier2a_entries, 1);

        // Complete the DMA; now `set_budgets` can drain the oversized slab cleanly.
        gpu.complete_all_events();
        gpu.set_auto_ready(true);
        store.set_budgets(2 * slab, 0).unwrap();
        assert_eq!(store.stats().pinned_reserved_bytes, 0);
        assert_eq!(store.stats().tier2a_entries, 0);
        assert_eq!(store.stats().mapped_pinned_bytes, 6 * page);

        // `set_budgets` while mapped region is live keeps effective Tier 2a = max - mapped.
        drop(r_big);
        let r_half = store.allocate_mapped_region(slab).unwrap();
        // Refill Tier 2a up to remaining `slab` (1 slab).
        for _ in 0..2 {
            unsafe {
                store
                    .transfer_to_gpu(
                        w_idle,
                        dst.as_mut_ptr() as usize,
                        StreamHandle(1),
                        &ring,
                        true,
                    )
                    .unwrap();
            }
        }
        assert_eq!(store.stats().pinned_reserved_bytes, slab);
        // Shrink total max_pinned_bytes to `6 * page` -> effective Tier 2a = `2 * page < slab` -> drained!
        store.set_budgets(6 * page, 0).unwrap();
        assert_eq!(store.stats().max_pinned_bytes, 6 * page);
        assert_eq!(store.stats().mapped_pinned_bytes, slab);
        assert_eq!(store.stats().pinned_reserved_bytes, 0);
        drop(r_half);
        assert_eq!(store.stats().mapped_pinned_bytes, 0);

        // Non-page-aligned budget and extreme slab_bytes must never overshoot `max_bytes` or overflow.
        let unaligned_store = Arc::new(
            HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: page + (page / 2),
                    max_private_bytes: 0,
                    slab_bytes: usize::MAX,
                    bounce_slots: 1,
                    bounce_slot_bytes: page,
                    enable_direct_io: false,
                },
            )
            .unwrap(),
        );
        let w_u1 = unaligned_store.register_weight(WeightBacking::Memory(Arc::new(vec![1; 512])));
        let w_u2 = unaligned_store.register_weight(WeightBacking::Memory(Arc::new(vec![2; 512])));
        let mut dst_u = vec![0u8; 512];
        for &w in &[w_u1, w_u2] {
            unsafe {
                unaligned_store
                    .transfer_to_gpu(w, dst_u.as_mut_ptr() as usize, StreamHandle(1), &ring, true)
                    .unwrap();
            }
        }
        let st_u = unaligned_store.stats();
        assert_eq!(st_u.pinned_reserved_bytes, page);
        assert!(st_u.pinned_reserved_bytes <= st_u.max_pinned_bytes);

        // Invalid sizes reject cleanly without mutating accounting.
        assert!(matches!(
            store.allocate_mapped_region(0),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert!(matches!(
            store.allocate_mapped_region(usize::MAX),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert_eq!(store.stats().mapped_pinned_bytes, 0);

        // Unregister failure retains OS mapping AND keeps `mapped_pinned_bytes` accounted for.
        let mut r_unreg_fail = store.allocate_mapped_region(page).unwrap();
        r_unreg_fail.register_mapped(gpu.clone()).unwrap();
        assert_eq!(store.stats().mapped_pinned_bytes, page);
        gpu.set_fail_host_unregister(true);
        assert!(matches!(r_unreg_fail.close(), Err(LoaderError::Gpu(_))));
        gpu.set_fail_host_unregister(false);
        drop(r_unreg_fail);
        assert_eq!(store.stats().mapped_pinned_bytes, page);

        // Concurrent allocate/drop + transfer + set_budgets stress (no deadlocks, exact release).
        let store2 = Arc::new(
            HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: 8 * page,
                    max_private_bytes: 4 * page,
                    slab_bytes: 2 * page,
                    bounce_slots: 2,
                    bounce_slot_bytes: page,
                    enable_direct_io: false,
                },
            )
            .unwrap(),
        );
        let w_c = store2.register_weight(WeightBacking::Memory(Arc::new(vec![0x77; page])));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let s = Arc::clone(&store2);
                scope.spawn(move || {
                    for _ in 0..25 {
                        let r = s.allocate_mapped_region(2 * page).unwrap();
                        std::thread::yield_now();
                        drop(r);
                    }
                });
            }
            let s_tx = Arc::clone(&store2);
            let r_tx = Arc::clone(&ring);
            scope.spawn(move || {
                let mut buf = vec![0u8; page];
                for _ in 0..40 {
                    unsafe {
                        s_tx.transfer_to_gpu(
                            w_c,
                            buf.as_mut_ptr() as usize,
                            StreamHandle(2),
                            &r_tx,
                            true,
                        )
                        .unwrap();
                    }
                }
            });
            let s_cfg = Arc::clone(&store2);
            scope.spawn(move || {
                for i in 0..20 {
                    let pin = if i % 2 == 0 { 4 * page } else { 8 * page };
                    s_cfg.set_budgets(pin, 4 * page).unwrap();
                }
            });
        });
        assert_eq!(store2.stats().mapped_pinned_bytes, 0);

        // Dropping HostStore while an AlignedRegion outlives it must be a clean no-op on region drop.
        let r_orphan = store2.allocate_mapped_region(page).unwrap();
        drop(store2);
        drop(r_orphan);
    }
}
