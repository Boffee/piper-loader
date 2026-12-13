use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::direct_io::{DirectFileReader, ScatterRead, check_disjoint_ranges};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime, StreamHandle, validate_gpu_range};
use crate::host_memory::{AlignedRegion, align_up, default_host_budgets};
use crate::safetensors::{FileFingerprint, SliceLayout};
use crate::ticket_ring::TicketRing;

const SPAN_ALIGNMENT: usize = 4096;
pub const DEFAULT_SLAB_BYTES: usize = 64 * 1024 * 1024;
pub const DEFAULT_BOUNCE_SLOTS: usize = 4;
pub const DEFAULT_BOUNCE_SLOT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum alignment/size-class padding gap bridged when coalescing adjacent GPU
/// targets inside one caller-owned contiguous GPU buffer.
const MAX_GPU_COALESCE_GAP: usize = 64 * 1024;
/// Maximum consecutive pinned (Tier 2a) hits grouped under one lock acquisition,
/// one `DeviceGuard`, and one `TicketRing::stamp` during batched H2D transfers.
const MAX_PINNED_DMA_BATCH: usize = 64;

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
    pub direct_io: bool,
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
            direct_io: true,
        }
    }
}

/// Snapshot of `HostStore` accounting and cache hits.
#[derive(Debug, Clone, Default)]
pub struct HostStoreStats {
    pub pinned_used_bytes: usize,
    pub pinned_reserved_bytes: usize,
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

struct SlabArena {
    pinned: bool,
    max_bytes: usize,
    slab_bytes: usize,
    slabs: Vec<Option<Slab>>,
    reserved_bytes: usize,
    used_bytes: usize,
}

impl SlabArena {
    fn new(pinned: bool, max_bytes: usize, slab_bytes: usize) -> Self {
        Self {
            pinned,
            max_bytes,
            slab_bytes: align_up(slab_bytes.max(SPAN_ALIGNMENT), SPAN_ALIGNMENT),
            slabs: Vec::new(),
            reserved_bytes: 0,
            used_bytes: 0,
        }
    }

    fn try_alloc(
        &mut self,
        nbytes: usize,
        runtime: &Arc<dyn GpuRuntime>,
    ) -> Result<Option<SlabSpan>> {
        let aligned_len = align_up(nbytes.max(1), SPAN_ALIGNMENT);
        if aligned_len > self.max_bytes {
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
        if remaining < aligned_len {
            return Ok(None);
        }
        let new_cap = align_up(
            self.slab_bytes.max(aligned_len).min(remaining),
            SPAN_ALIGNMENT,
        );
        let region = if self.pinned {
            match AlignedRegion::allocate_pinned(new_cap, runtime.clone()) {
                Ok(r) => r,
                Err(_) => return Ok(None), // Graceful fallback if driver pin quota exhausted.
            }
        } else {
            AlignedRegion::allocate(new_cap)?
        };
        let actual_cap = region.len();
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

    fn trim_empty_slabs(&mut self) {
        for slot in &mut self.slabs {
            if let Some(slab) = slot
                && slab.used_bytes == 0
            {
                self.reserved_bytes = self.reserved_bytes.saturating_sub(slab.region.len());
                *slot = None;
            }
        }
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
        let (ptr, buf) = unsafe {
            let ptr = self.region.as_ptr().add(offset).cast_mut();
            let buf = std::slice::from_raw_parts_mut(ptr, chunk_len);
            (ptr, buf)
        };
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
    tier2a: SlabArena,
    tier2b: SlabArena,
    tier2a_hits: u64,
    tier2b_hits: u64,
    disk_reads: u64,
    promotions: u64,
    demotions: u64,
}

impl HostStoreInner {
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

    fn touch_cached(&mut self, id: WeightId) {
        let seq = self.next_seq();
        if let Some(e) = self.cached.get_mut(&id) {
            e.transfer_hits = e.transfer_hits.saturating_add(1);
            e.last_seq = seq;
        }
    }

    /// 2-hit scan-resistance admission filter used when both RAM tiers are full.
    fn should_admit(&mut self, id: WeightId, nbytes: usize) -> bool {
        let aligned = align_up(nbytes, SPAN_ALIGNMENT);
        let has_room = self.tier2a.used_bytes + aligned <= self.tier2a.max_bytes
            || self.tier2b.used_bytes + aligned <= self.tier2b.max_bytes;
        let was_seen = self.seen_once.remove(&id).is_some();
        if has_room || was_seen {
            return true;
        }
        if self.seen_once.len() > 65_536 {
            self.seen_once.clear();
        }
        let seq = self.next_seq();
        self.seen_once.insert(id, seq);
        false
    }

    /// Look up an existing pinned-tier (Tier 2a) hit for zero-copy H2D DMA outside `inner`.
    ///
    /// Increments `tier2a_hits` and updates recency/heat when `update_heat` is true.
    /// Caller must immediately acquire an `EntryReadPin` before dropping `inner`.
    fn lookup_pinned_hit(
        &mut self,
        id: WeightId,
        expected_nbytes: usize,
        update_heat: bool,
    ) -> Option<*const u8> {
        if !self.registry.contains_key(&id) {
            return None;
        }
        let span = self
            .cached
            .get(&id)
            .filter(|e| e.tier == HostTier::Tier2aPinned && e.nbytes == expected_nbytes)
            .map(|e| e.span)?;
        let src_host = self.tier2a.ptr(span);
        self.tier2a_hits += 1;
        if update_heat {
            self.touch_cached(id);
        }
        Some(src_host)
    }

    /// Promote an idle private-tier (Tier 2b) entry into Tier 2a pinned RAM.
    ///
    /// Copies from `src_override` when bytes are already staged in a hot buffer, or from
    /// the existing Tier 2b span otherwise. Caller must include `id` in `exclude`.
    fn promote_private_to_pinned(
        &mut self,
        id: WeightId,
        src_override: Option<&[u8]>,
        runtime: &Arc<dyn GpuRuntime>,
        exclude: &[WeightId],
    ) -> Result<Option<*const u8>> {
        assert!(
            exclude.contains(&id),
            "promote_private_to_pinned requires target WeightId in exclude"
        );
        let Some((src_span, nbytes)) = self
            .cached
            .get(&id)
            .filter(|e| e.tier == HostTier::Tier2bPrivate && e.active_readers == 0)
            .map(|e| (e.span, e.nbytes))
        else {
            return Ok(None);
        };
        if let Some(buf) = src_override {
            assert_eq!(
                buf.len(),
                nbytes,
                "promote_private_to_pinned src_override length mismatch"
            );
        }
        let Some(dst_span) =
            self.alloc_with_eviction(HostTier::Tier2aPinned, nbytes, runtime, exclude)?
        else {
            return Ok(None);
        };
        let src_ptr = match src_override {
            Some(buf) => buf.as_ptr(),
            None => self.tier2b.ptr(src_span),
        };
        let dst_ptr = self.tier2a.mut_ptr(dst_span);
        // SAFETY: `src_ptr` points to `nbytes` live bytes (either caller's length-checked
        // staging slice or `src_span` in `tier2b`, protected by `exclude.contains(&id)` and
        // `active_readers == 0`) disjoint from freshly allocated `dst_span` in `tier2a`.
        unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, nbytes) };
        self.tier2b.free(src_span);
        let e = self.cached.get_mut(&id).expect("excluded from eviction");
        e.tier = HostTier::Tier2aPinned;
        e.span = dst_span;
        self.promotions += 1;
        Ok(Some(dst_ptr as *const u8))
    }

    /// Insert freshly read bytes into Tier 2a (falling back to Tier 2b) with eviction.
    ///
    /// Caller must ensure `id` is not already present in `self.cached`.
    fn insert_cached(
        &mut self,
        id: WeightId,
        src: &[u8],
        runtime: &Arc<dyn GpuRuntime>,
        exclude: &[WeightId],
    ) -> Result<Option<(HostTier, *const u8)>> {
        assert!(
            !self.cached.contains_key(&id),
            "insert_cached called for already-cached WeightId"
        );
        let nbytes = src.len();
        let seq = self.next_seq();
        let allocated = if let Some(span) =
            self.alloc_with_eviction(HostTier::Tier2aPinned, nbytes, runtime, exclude)?
        {
            Some((HostTier::Tier2aPinned, span))
        } else {
            self.alloc_with_eviction(HostTier::Tier2bPrivate, nbytes, runtime, exclude)?
                .map(|span| (HostTier::Tier2bPrivate, span))
        };
        let Some((tier, span)) = allocated else {
            return Ok(None);
        };
        let dst_ptr = self.arena_mut(tier).mut_ptr(span);
        // SAFETY: `src` is a live `nbytes`-byte slice disjoint from freshly allocated
        // `span` inside `self.arena_mut(tier)`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, nbytes) };
        self.cached
            .insert(id, CachedWeight::new(tier, span, nbytes, seq));
        Ok(Some((tier, dst_ptr as *const u8)))
    }

    /// Admit a freshly staged slice into Tier 2a/2b (subject to 2-hit scan resistance),
    /// or update recency and promote an idle Tier 2b hit to Tier 2a.
    fn admit_or_promote(
        &mut self,
        id: WeightId,
        src: &[u8],
        runtime: &Arc<dyn GpuRuntime>,
        exclude: &[WeightId],
    ) -> Result<()> {
        let nbytes = src.len();
        if nbytes == 0 || !self.registry.contains_key(&id) {
            return Ok(());
        }
        if self.cached.contains_key(&id) {
            self.touch_cached(id);
            let _ = self.promote_private_to_pinned(id, Some(src), runtime, exclude)?;
            return Ok(());
        }
        if (self.tier2a.max_bytes == 0 && self.tier2b.max_bytes == 0)
            || !self.should_admit(id, nbytes)
        {
            return Ok(());
        }
        let _ = self.insert_cached(id, src, runtime, exclude)?;
        Ok(())
    }

    fn drop_cached(&mut self, id: WeightId) {
        if let Some(entry) = self.cached.remove(&id) {
            self.arena_mut(entry.tier).free(entry.span);
        }
    }

    /// Bounded O(1) 32-entry sample over randomized HashMap order (Redis-style).
    fn pick_victim(&mut self, tier: HostTier, exclude: &[WeightId]) -> Result<Option<WeightId>> {
        let mut best: Option<(WeightId, u32, u64)> = None;
        let mut checked = 0usize;
        for (&id, entry) in &mut self.cached {
            if entry.tier != tier || exclude.contains(&id) || !entry.is_idle()? {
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

    fn evict_one(
        &mut self,
        tier: HostTier,
        victim_id: WeightId,
        runtime: &Arc<dyn GpuRuntime>,
        exclude: &[WeightId],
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
            self.alloc_with_eviction(HostTier::Tier2bPrivate, entry_nbytes, runtime, exclude)?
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
        exclude: &[WeightId],
    ) -> Result<Option<SlabSpan>> {
        let aligned = align_up(nbytes.max(1), SPAN_ALIGNMENT);
        if aligned > self.arena(tier).max_bytes {
            return Ok(None);
        }
        if let Some(span) = self.arena_mut(tier).try_alloc(nbytes, runtime)? {
            return Ok(Some(span));
        }
        if self.arena(tier).reserved_bytes + aligned > self.arena(tier).max_bytes {
            self.arena_mut(tier).trim_empty_slabs();
            if let Some(span) = self.arena_mut(tier).try_alloc(nbytes, runtime)? {
                return Ok(Some(span));
            }
        }
        while let Some(victim) = self.pick_victim(tier, exclude)? {
            self.evict_one(tier, victim, runtime, exclude)?;
            if self.arena(tier).reserved_bytes + aligned > self.arena(tier).max_bytes {
                self.arena_mut(tier).trim_empty_slabs();
            }
            if let Some(span) = self.arena_mut(tier).try_alloc(nbytes, runtime)? {
                return Ok(Some(span));
            }
        }
        Ok(None)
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
    /// Increment `active_readers` on `id` while holding `inner` and return its RAII pin.
    fn acquire(store: &'a HostStore, guard: &mut HostStoreInner, id: WeightId) -> Self {
        if let Some(entry) = guard.cached.get_mut(&id) {
            entry.active_readers += 1;
        }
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
            reader: DirectFileReader::new(cfg.direct_io),
            bounce_slots_cfg: cfg.bounce_slots,
            bounce_slot_bytes_cfg: cfg.bounce_slot_bytes,
            bounce: Mutex::new(None),
            inner: Mutex::new(HostStoreInner {
                next_id: 1,
                seq: 1,
                registry: HashMap::new(),
                cached: HashMap::new(),
                seen_once: HashMap::new(),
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
        let allow_pinned = self.inner.lock().tier2a.max_bytes > 0;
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
                // SAFETY: `self.inner` lock is held, keeping `entry`'s slab live for `entry.nbytes`.
                return Ok(unsafe { std::slice::from_raw_parts(ptr, entry.nbytes) }.to_vec());
            }
        }
        let backing = self.get_backing(id)?;
        let mut out = vec![0u8; backing.nbytes()];
        self.populate_buffer(&backing, &mut out)?;
        Ok(out)
    }

    /// Adjust Tier 2a pinned and Tier 2b private RAM ceilings, evicting idle
    /// entries immediately down to the new budgets.
    pub fn set_budgets(&self, max_pinned_bytes: usize, max_private_bytes: usize) -> Result<()> {
        {
            let mut guard = self.inner.lock();
            guard.tier2a.max_bytes = max_pinned_bytes;
            guard.tier2b.max_bytes = max_private_bytes;

            while guard.tier2a.used_bytes > max_pinned_bytes {
                let Some(victim) = guard.pick_victim(HostTier::Tier2aPinned, &[])? else {
                    break;
                };
                guard.evict_one(HostTier::Tier2aPinned, victim, &self.runtime, &[])?;
            }
            while guard.tier2b.used_bytes > max_private_bytes {
                let Some(victim) = guard.pick_victim(HostTier::Tier2bPrivate, &[])? else {
                    break;
                };
                guard.drop_cached(victim);
            }
            guard.tier2a.trim_empty_slabs();
            guard.tier2b.trim_empty_slabs();
        }
        if max_pinned_bytes == 0 {
            self.try_release_idle_bounce()?;
        }
        Ok(())
    }

    /// Clear all idle Tier 2a/2b cached entries, trim empty slabs, and release the
    /// bounce ring if idle.
    pub fn clear_idle(&self) -> Result<()> {
        {
            let mut guard = self.inner.lock();
            let ids: Vec<WeightId> = guard.cached.keys().copied().collect();
            for id in ids {
                let idle = guard
                    .cached
                    .get_mut(&id)
                    .map_or(Ok(false), CachedWeight::is_idle)?;
                if idle {
                    guard.drop_cached(id);
                }
            }
            guard.seen_once.clear();
            guard.tier2a.trim_empty_slabs();
            guard.tier2b.trim_empty_slabs();
        }
        self.try_release_idle_bounce()?;
        self.reader.clear_handles();
        Ok(())
    }

    /// Submit a batch of zero-copy pinned H2D copies under one `DeviceGuard` and one
    /// `TicketRing::stamp`, then attach the completion lease and release all `pins`.
    ///
    /// `HostStore.inner` is never held across H2D DMA or `TicketRing::stamp`. Local
    /// declaration order (`pins` -> `pin_sync` -> `guard`) guarantees LIFO unwind drops
    /// `guard` (unlocks `inner`), then `pin_sync` (synchronizes `stream`), then `pins`
    /// (releases `active_readers`), preventing both premature unpinning and self-deadlock.
    ///
    /// # Safety
    /// Every `PinnedCopy` must target a valid writable GPU buffer on `ticket_ring`'s bound
    /// device (disjoint from `HostStore` host slabs) and have a corresponding live
    /// `EntryReadPin` in `pins`.
    unsafe fn submit_pinned_h2d_batch(
        &self,
        copies: &[PinnedCopy],
        pins: Vec<EntryReadPin<'_>>,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        if copies.is_empty() {
            return Ok(0);
        }
        let mut pins = pins;
        // Declared AFTER `pins` so LIFO drop synchronizes `stream` before any
        // `EntryReadPin` releases on `Err` or panic unwind.
        let mut pin_sync = StreamSyncGuard {
            tickets: ticket_ring,
            stream,
            armed: false,
        };
        let ticket = {
            let _dev = DeviceGuard::enter_optional(self.runtime.as_ref(), ticket_ring.device_id())?;
            for copy in copies {
                // SAFETY: Caller guarantees `copy.dst_gpu` is a valid writable GPU buffer
                // disjoint from `HostStore` slabs, `copy.src_host` is protected by `pins`
                // (`active_readers > 0`), and `pin_sync` synchronizes `stream` before
                // `pins` drop on error or unwind.
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        copy.dst_gpu,
                        copy.src_host,
                        copy.nbytes,
                        stream,
                    )?;
                }
                pin_sync.armed = true;
            }
            ticket_ring.stamp(stream)?
        };
        // Declared AFTER `pin_sync`: on panic inside `record_lease`, `guard` unlocks
        // first, then `pin_sync` syncs `stream`, then `pins` drop without self-deadlock.
        let mut guard = self.inner.lock();
        for copy in copies {
            if let Some(e) = guard.cached.get_mut(&copy.id) {
                e.record_lease(ticket_ring, stream, ticket);
            }
        }
        for pin in pins.drain(..) {
            pin.release_locked(&mut guard);
        }
        drop(guard);
        pin_sync.armed = false;
        Ok(ticket)
    }

    /// Fast path: check Tier 2a pinned hit or Tier 2b private hit/promotion.
    ///
    /// All GPU DMA submission and BounceRing streaming run outside `HostStore.inner`
    /// under `EntryReadPin` so 2–4 GPUs submit DMAs in parallel.
    unsafe fn try_transfer_cached(
        &self,
        id: WeightId,
        nbytes: usize,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        cache_in_ram: bool,
    ) -> Result<Option<u64>> {
        let cached_hit: Option<CachedHit<'_>> = {
            let mut guard = self.inner.lock();
            if !guard.registry.contains_key(&id) {
                None
            } else if let Some(src_host) = guard.lookup_pinned_hit(id, nbytes, cache_in_ram) {
                Some(CachedHit::Pinned(
                    PinnedCopy {
                        id,
                        dst_gpu,
                        src_host,
                        nbytes,
                    },
                    EntryReadPin::acquire(self, &mut guard, id),
                ))
            } else if let Some(src_span) = guard
                .cached
                .get(&id)
                .filter(|e| e.tier == HostTier::Tier2bPrivate)
                .map(|e| e.span)
            {
                guard.tier2b_hits += 1;
                if cache_in_ram {
                    guard.touch_cached(id);
                }
                if cache_in_ram
                    && let Some(src_host) =
                        guard.promote_private_to_pinned(id, None, &self.runtime, &[id])?
                {
                    Some(CachedHit::Pinned(
                        PinnedCopy {
                            id,
                            dst_gpu,
                            src_host,
                            nbytes,
                        },
                        EntryReadPin::acquire(self, &mut guard, id),
                    ))
                } else {
                    let src_ptr = guard.tier2b.ptr(src_span);
                    Some(CachedHit::Pageable(
                        src_ptr,
                        EntryReadPin::acquire(self, &mut guard, id),
                    ))
                }
            } else {
                None
            }
        };

        let Some(hit) = cached_hit else {
            return Ok(None);
        };
        let ticket = match hit {
            CachedHit::Pinned(copy, pin) => {
                // SAFETY: `copy.dst_gpu` is valid per caller contract and `pin` holds
                // `active_readers > 0` protecting `copy.src_host` until lease attachment.
                unsafe { self.submit_pinned_h2d_batch(&[copy], vec![pin], stream, ticket_ring)? }
            }
            CachedHit::Pageable(src_ptr, _pin) => {
                // SAFETY: `_pin` holds `active_readers > 0`, protecting `src_ptr`
                // until the CPU copy into BounceRing (or sync pageable H2D) finishes.
                let src_slice = unsafe { std::slice::from_raw_parts(src_ptr, nbytes) };
                self.stream_slice_via_bounce(src_slice, dst_gpu, stream, ticket_ring)?
            }
        };
        Ok(Some(ticket))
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
        validate_gpu_range(dst_gpu, nbytes)?;

        // SAFETY: Caller guarantees `[dst_gpu, dst_gpu + nbytes)` is a valid GPU allocation.
        if let Some(ticket) = unsafe {
            self.try_transfer_cached(id, nbytes, dst_gpu, stream, ticket_ring, cache_in_ram)?
        } {
            return Ok(ticket);
        }

        // Cache miss: apply 2-hit scan resistance when both tiers are full.
        if !cache_in_ram || !self.inner.lock().should_admit(id, nbytes) {
            return self.stream_uncached_via_bounce(&backing, dst_gpu, stream, ticket_ring);
        }

        // Read payload outside the store lock (multi-threaded NVMe I/O).
        let mut staging = vec![0u8; nbytes];
        self.populate_buffer(&backing, &mut staging)?;

        let pinned_dma: Option<(PinnedCopy, EntryReadPin<'_>)> = {
            let mut guard = self.inner.lock();
            guard.disk_reads += 1;
            let src_host = if !guard.registry.contains_key(&id) {
                None
            } else if let Some(existing) = guard.cached.get(&id) {
                (existing.tier == HostTier::Tier2aPinned).then(|| guard.tier2a.ptr(existing.span))
            } else {
                guard
                    .insert_cached(id, &staging, &self.runtime, &[])?
                    .filter(|(tier, _)| *tier == HostTier::Tier2aPinned)
                    .map(|(_, ptr)| ptr)
            };
            src_host.map(|src_host| {
                (
                    PinnedCopy {
                        id,
                        dst_gpu,
                        src_host,
                        nbytes,
                    },
                    EntryReadPin::acquire(self, &mut guard, id),
                )
            })
        };

        if let Some((copy, pin)) = pinned_dma {
            // SAFETY: `copy.dst_gpu` is valid per caller contract and `pin` protects
            // the freshly cached Tier 2a span until `submit_pinned_h2d_batch` attaches its lease.
            return unsafe {
                self.submit_pinned_h2d_batch(&[copy], vec![pin], stream, ticket_ring)
            };
        }
        self.stream_slice_via_bounce(&staging, dst_gpu, stream, ticket_ring)
    }

    /// Enqueue GPU transfers for every `(weight_id, dst_ptr)` pair in one call,
    /// batching consecutive pinned (Tier 2a) hits under shared `TicketRing` stamps.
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
        let mut i = 0usize;
        while i < weight_ids.len() {
            // Try batch-pinning a consecutive prefix of valid Tier 2a hits.
            let mut copies: Vec<PinnedCopy> = Vec::new();
            let mut pins: Vec<EntryReadPin<'_>> = Vec::new();
            {
                let mut guard = self.inner.lock();
                let limit = (i + MAX_PINNED_DMA_BATCH).min(weight_ids.len());
                for (&wid, &dst_gpu) in weight_ids[i..limit].iter().zip(&dst_ptrs[i..limit]) {
                    let Some(nbytes) = guard.registry.get(&wid).map(WeightBacking::nbytes) else {
                        break;
                    };
                    if nbytes == 0 || validate_gpu_range(dst_gpu, nbytes).is_err() {
                        break;
                    }
                    let Some(src_host) = guard.lookup_pinned_hit(wid, nbytes, cache_in_ram) else {
                        break;
                    };
                    // Reserve before constructing `EntryReadPin` so an allocation failure
                    // cannot drop a live pin while `guard` is held.
                    pins.reserve(1);
                    copies.reserve(1);
                    pins.push(EntryReadPin::acquire(self, &mut guard, wid));
                    copies.push(PinnedCopy {
                        id: wid,
                        dst_gpu,
                        src_host,
                        nbytes,
                    });
                }
            }
            if !copies.is_empty() {
                let count = copies.len();
                // SAFETY: Every `PinnedCopy` in `copies` passed `validate_gpu_range`,
                // targets caller's valid GPU buffer, and is protected by `pins`.
                let t =
                    unsafe { self.submit_pinned_h2d_batch(&copies, pins, stream, ticket_ring)? };
                if t != 0 {
                    sync_guard.armed = true;
                    last_ticket = last_ticket.max(t);
                }
                i += count;
                continue;
            }

            // SAFETY: Caller guarantees `dst_ptrs[i]` is valid for `weight_ids[i]`'s size.
            let t = unsafe {
                self.transfer_to_gpu(
                    weight_ids[i],
                    dst_ptrs[i],
                    stream,
                    ticket_ring,
                    cache_in_ram,
                )?
            };
            if t != 0 {
                sync_guard.armed = true;
                last_ticket = last_ticket.max(t);
            }
            i += 1;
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
                let cached_loc = g.cached.get(&id).map(|entry| (entry.tier, entry.span));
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
                    pins.reserve(1);
                    cached_copies.reserve(1);
                    pins.push(EntryReadPin::acquire(self, &mut g, id));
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

    fn resolve_sorted_gpu_targets(
        &self,
        dst_nbytes: usize,
        targets: &[(WeightId, usize)],
    ) -> Result<Vec<ResolvedGpuItem>> {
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
                if end > dst_nbytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "GPU target range [{offset}..{end}) exceeds region length {dst_nbytes}"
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

    fn admit_or_promote_batch(
        &self,
        batch_slice: &[ResolvedGpuItem],
        batch_base: usize,
        buf: &[u8],
    ) -> Result<()> {
        let batch_ids: Vec<WeightId> = batch_slice.iter().map(|it| it.id).collect();
        let mut guard = self.inner.lock();
        for it in batch_slice {
            let rel_start = it.offset - batch_base;
            guard.admit_or_promote(
                it.id,
                &buf[rel_start..rel_start + it.nbytes],
                &self.runtime,
                &batch_ids,
            )?;
        }
        Ok(())
    }

    /// Transfer a run of expected Tier 2a hits via `submit_pinned_h2d_batch`, falling back
    /// cleanly to `transfer_to_gpu` if an item was concurrently demoted, evicted, or unregistered.
    ///
    /// # Safety
    /// Every item's `[dst_ptr + offset .. dst_ptr + offset + nbytes)` must lie in
    /// a valid, disjoint writable GPU buffer on `ticket_ring`'s bound device.
    unsafe fn transfer_pinned_region_run(
        &self,
        items: &[ResolvedGpuItem],
        dst_ptr: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        cache_in_ram: bool,
        outer_sync: &mut StreamSyncGuard<'_>,
    ) -> Result<u64> {
        let mut last_ticket = 0u64;
        let mut copies: Vec<PinnedCopy> = Vec::with_capacity(items.len());
        let mut pins: Vec<EntryReadPin<'_>> = Vec::with_capacity(items.len());
        let mut fallbacks: Vec<ResolvedGpuItem> = Vec::new();
        {
            let mut guard = self.inner.lock();
            for &it in items {
                if let Some(src_host) = guard.lookup_pinned_hit(it.id, it.nbytes, cache_in_ram) {
                    pins.push(EntryReadPin::acquire(self, &mut guard, it.id));
                    copies.push(PinnedCopy {
                        id: it.id,
                        dst_gpu: dst_ptr + it.offset,
                        src_host,
                        nbytes: it.nbytes,
                    });
                } else {
                    fallbacks.push(it);
                }
            }
        }
        if !copies.is_empty() {
            // SAFETY: Every `PinnedCopy` lies in caller's verified disjoint GPU region and is
            // guarded by a matching `EntryReadPin` in `pins`.
            let t = unsafe { self.submit_pinned_h2d_batch(&copies, pins, stream, ticket_ring)? };
            if t != 0 {
                outer_sync.armed = true;
                last_ticket = last_ticket.max(t);
            }
        }
        for it in fallbacks {
            // SAFETY: `dst_ptr + it.offset..+it.nbytes` is within the verified caller GPU region.
            let t = unsafe {
                self.transfer_to_gpu(
                    it.id,
                    dst_ptr + it.offset,
                    stream,
                    ticket_ring,
                    cache_in_ram,
                )?
            };
            if t != 0 {
                outer_sync.armed = true;
                last_ticket = last_ticket.max(t);
            }
        }
        Ok(last_ticket)
    }

    /// Bulk-transfer `(weight_id, byte_offset)` targets into one caller-owned contiguous
    /// GPU allocation `[dst_ptr .. dst_ptr + dst_nbytes)`.
    ///
    /// Consecutive Tier 2a hits stream zero-copy from pinned slabs under batched
    /// `TicketRing` stamps. Adjacent non-Tier-2a targets (bridging `<= 64 KiB`
    /// alignment/size-class padding gaps, zero-filled in staging) are coalesced into
    /// `<= BounceRing::slot_bytes` chunks, filled in parallel via `IoPool`, optionally
    /// admitted or promoted into Tier 2a/2b RAM when `cache_in_ram` is `true` (subject to
    /// 2-hit scan resistance), and pipelined through `BounceRing` (or a reused pageable
    /// buffer when pinned memory is disabled). If any error occurs after earlier DMAs were
    /// enqueued, `stream` is synchronized before returning `Err`.
    ///
    /// # Safety
    /// `[dst_ptr .. dst_ptr + dst_nbytes)` must be a valid, exclusively writable
    /// GPU allocation on `ticket_ring`'s bound device until the returned ticket completes.
    pub unsafe fn transfer_weights_into_gpu_region(
        &self,
        dst_ptr: usize,
        dst_nbytes: usize,
        targets: &[(WeightId, usize)],
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        cache_in_ram: bool,
    ) -> Result<u64> {
        if targets.is_empty() {
            return Ok(0);
        }
        let resolved = self.resolve_sorted_gpu_targets(dst_nbytes, targets)?;
        if resolved.is_empty() {
            return Ok(0);
        }
        validate_gpu_range(dst_ptr, dst_nbytes)?;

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
            // Consecutive Tier 2a hits stream zero-copy from pinned slabs under batched stamps.
            if first.is_tier2a {
                let mut j = i + 1;
                while j < resolved.len() && j - i < MAX_PINNED_DMA_BATCH && resolved[j].is_tier2a {
                    j += 1;
                }
                // SAFETY: Every item in `resolved[i..j]` lies within the verified
                // caller GPU region and is non-overlapping with every other target.
                let t = unsafe {
                    self.transfer_pinned_region_run(
                        &resolved[i..j],
                        dst_ptr,
                        stream,
                        ticket_ring,
                        cache_in_ram,
                        &mut sync_guard,
                    )?
                };
                last_ticket = last_ticket.max(t);
                i = j;
                continue;
            }
            // Single items larger than a bounce slot delegate directly to `transfer_to_gpu`.
            if first.nbytes > chunk_cap {
                // SAFETY: `dst_ptr + first.offset..+first.nbytes` is within the verified
                // caller GPU region and non-overlapping with every other target.
                let t = unsafe {
                    self.transfer_to_gpu(
                        first.id,
                        dst_ptr + first.offset,
                        stream,
                        ticket_ring,
                        cache_in_ram,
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
                self.populate_targets_into_slice(buf, &rel_targets, true)?;
                if cache_in_ram {
                    self.admit_or_promote_batch(batch_slice, batch_base, buf)?;
                }
                Ok(())
            };

            let ticket = if let Some(ref b) = bounce {
                b.stream_chunk(
                    batch_len,
                    dst_ptr + batch_base,
                    stream,
                    ticket_ring,
                    fill_batch,
                )?
            } else {
                if pageable_buf.len() < batch_len {
                    pageable_buf.resize(batch_len, 0);
                }
                fill_batch(&mut pageable_buf[..batch_len])?;
                // SAFETY: `dst_ptr + batch_base..+batch_len` lies inside caller's GPU
                // region, and `h2d_pageable_and_sync` drains GPU completion before returning.
                unsafe {
                    h2d_pageable_and_sync(
                        &self.runtime,
                        dst_ptr + batch_base,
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
            private_used_bytes: g.tier2b.used_bytes,
            private_reserved_bytes: g.tier2b.reserved_bytes,
            bounce_bytes,
            max_pinned_bytes: g.tier2a.max_bytes,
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

/// One pinned host -> GPU copy descriptor guarded by a live `EntryReadPin`.
#[derive(Clone, Copy)]
struct PinnedCopy {
    id: WeightId,
    dst_gpu: usize,
    src_host: *const u8,
    nbytes: usize,
}

/// Cache lookup outcome with RAII read pin keeping the backing host span live.
enum CachedHit<'a> {
    Pinned(PinnedCopy, EntryReadPin<'a>),
    Pageable(*const u8, EntryReadPin<'a>),
}

#[derive(Clone, Copy)]
struct ResolvedGpuItem {
    id: WeightId,
    offset: usize,
    nbytes: usize,
    is_tier2a: bool,
}

/// RAII guard that synchronizes `stream` under `DeviceGuard` on `Err` or panic unwind
/// whenever `armed` is true.
struct StreamSyncGuard<'a> {
    tickets: &'a TicketRing,
    stream: StreamHandle,
    armed: bool,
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

    fn transfer_into(
        store: &HostStore,
        id: WeightId,
        dst: &mut [u8],
        stream: StreamHandle,
        ring: &Arc<TicketRing>,
        cache_in_ram: bool,
    ) -> Result<u64> {
        // SAFETY: `dst` is a live writable CPU slice passed to `FakeGpuRuntime` in tests.
        unsafe { store.transfer_to_gpu(id, dst.as_mut_ptr() as usize, stream, ring, cache_in_ram) }
    }

    fn transfer_region_into(
        store: &HostStore,
        dst: &mut [u8],
        targets: &[(WeightId, usize)],
        stream: StreamHandle,
        ring: &Arc<TicketRing>,
        cache_in_ram: bool,
    ) -> Result<u64> {
        // SAFETY: `dst` is a live writable CPU slice of `dst.len()` bytes passed to `FakeGpuRuntime`.
        unsafe {
            store.transfer_weights_into_gpu_region(
                dst.as_mut_ptr() as usize,
                dst.len(),
                targets,
                stream,
                ring,
                cache_in_ram,
            )
        }
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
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
                direct_io: true,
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

        transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap();
        assert_eq!(dst, payload_a);
        assert_eq!(store.stats().tier2a_entries, 1);

        transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap();
        assert_eq!(store.stats().tier2a_hits, 1);

        transfer_into(&store, wb, &mut dst, s, &ring, true).unwrap();
        assert_eq!(dst, payload_b);
        assert_eq!(store.stats().demotions, 1);
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().tier2b_entries, 1);

        let reads_before = store.stats().disk_reads;
        transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap();
        assert_eq!(dst, payload_a);
        assert_eq!(store.stats().disk_reads, reads_before);
        assert_eq!(store.stats().tier2b_hits, 1);
        assert_eq!(store.stats().promotions, 1);

        transfer_into(&store, wc, &mut dst, s, &ring, false).unwrap();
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
                direct_io: false,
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
        transfer_into(&store, rec_id, &mut dst, StreamHandle(1), &ring, true).unwrap();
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
                direct_io: false,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x11; 4096])));
        let wb = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x22; 4096])));
        let wc = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x33; 4096])));

        let mut dst0 = vec![0u8; 4096];
        let mut dst1 = vec![0u8; 4096];

        let t0 = transfer_into(&store, wa, &mut dst0, StreamHandle(10), &ring0, true).unwrap();
        assert!(!ring0.is_complete(t0).unwrap());
        assert_eq!(store.stats().tier2a_entries, 1);

        for _ in 0..2 {
            transfer_into(&store, wb, &mut dst1, StreamHandle(20), &ring1, true).unwrap();
            assert_eq!(gpu.last_h2d_device(), 1);
            assert_eq!(gpu.get_device().unwrap(), 0);
        }
        assert_eq!(dst1, vec![0x22; 4096]);
        assert_eq!(store.stats().tier2a_entries, 1);
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 1);
        assert!(store.stats().bounce_bytes > 0);

        let syncs_before = gpu.stats().event_syncs;
        transfer_into(&store, wc, &mut dst0, StreamHandle(10), &ring0, false).unwrap();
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
                direct_io: false,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xAA; 4096])));
        let wb = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xBB; 4096])));
        let mut dst = vec![0u8; 4096];
        let s = StreamHandle(1);

        transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap();
        transfer_into(&store, wb, &mut dst, s, &ring, true).unwrap();
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().tier2b_entries, 1);

        dst.fill(0);
        transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap();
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
                direct_io: false,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x42; 4096])));
        let mut dst1 = vec![0u8; 4096];
        let mut dst2 = vec![0u8; 4096];
        let s1 = StreamHandle(10);
        let s2 = StreamHandle(20);

        transfer_into(&store, wa, &mut dst1, s1, &ring, true).unwrap();
        transfer_into(&store, wa, &mut dst2, s2, &ring, true).unwrap();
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
                direct_io: false,
            },
        )
        .unwrap();

        let w1 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x11; 64])));
        let w2 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x22; 64])));
        let copy = StreamHandle(2);

        let mut d1 = vec![0u8; 64];
        let mut d2 = vec![0u8; 64];
        // SAFETY: `d1` and `d2` are live writable 64-byte CPU buffers passed to `FakeGpuRuntime`.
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

        // Warm reload of both Tier 2a hits batches into a single TicketRing::stamp (not 2).
        d1.fill(0);
        d2.fill(0);
        let events_before = gpu.stats().events_recorded;
        // SAFETY: `d1` and `d2` are live writable 64-byte CPU buffers passed to `FakeGpuRuntime`.
        let t_warm = unsafe {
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
        assert!(t_warm > 0);
        assert_eq!(gpu.stats().events_recorded - events_before, 1);
        assert_eq!(d1, vec![0x11; 64]);
        assert_eq!(d2, vec![0x22; 64]);

        // Failure on item 2 must synchronize `copy` so item 1's DMA finishes before returning Err.
        let syncs_before = gpu.stats().stream_syncs;
        // SAFETY: `d1` and `d2` are live writable 64-byte CPU buffers passed to `FakeGpuRuntime`.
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
                direct_io: false,
            },
        )
        .unwrap();

        let s1 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x11; 4096])));
        let s2 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x22; 4096])));
        let big = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x99; 8192])));
        let mut dst4 = vec![0u8; 4096];
        let mut dst8 = vec![0u8; 8192];
        let s = StreamHandle(1);

        transfer_into(&store, s1, &mut dst4, s, &ring, true).unwrap();
        transfer_into(&store, s2, &mut dst4, s, &ring, true).unwrap();
        assert_eq!(store.stats().pinned_reserved_bytes, 8192);

        // Two touches pass 2-hit scan resistance; on the 2nd touch, `big` evicts s1+s2,
        // trims the empty 4096B slabs, and caches in a fresh 8192B slab!
        for _ in 0..2 {
            transfer_into(&store, big, &mut dst8, s, &ring, true).unwrap();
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
                direct_io: false,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xAA; 4096])));
        let wb = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xBB; 4096])));
        let mut dst = vec![0u8; 4096];
        let s = StreamHandle(1);

        // Put `wa` in Tier 2b by loading `wa`, then `wb` (demotes `wa` to Tier 2b).
        transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap();
        transfer_into(&store, wb, &mut dst, s, &ring, true).unwrap();
        assert_eq!(store.stats().tier2b_entries, 1);

        // Simulate an active Tier 2b bounce reader holding `EntryReadPin` outside `inner`.
        let pin = {
            let mut g = store.inner.lock();
            EntryReadPin::acquire(&store, &mut g, wa)
        };
        let promos_before = store.stats().promotions;
        dst.fill(0);
        transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap();
        // Must bounce-stream without promoting or freeing `wa`'s Tier 2b span!
        assert_eq!(dst, vec![0xAA; 4096]);
        assert_eq!(store.stats().promotions, promos_before);
        assert_eq!(store.stats().tier2b_entries, 1);

        // Once the active reader drops its pin, the next cached hit promotes cleanly.
        drop(pin);
        transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap();
        assert_eq!(store.stats().promotions, promos_before + 1);
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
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
                direct_io: true,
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
        transfer_into(&store, w_strided, &mut dst_s, s, &ring, true).unwrap();
        assert_eq!(gpu.stats().h2d_calls - h2d_before, 1);
        assert_eq!(dst_s, exp_strided);

        // Uncached bounce transfer on gather layout -> exact bytes, does not populate Tier 2a.
        let mut dst_g = vec![0u8; 16];
        transfer_into(&store, w_gather, &mut dst_g, s, &ring, false).unwrap();
        assert_eq!(dst_g, exp_gather);
        assert_eq!(store.stats().tier2a_entries, 1);

        // PackedRecord combining strided + gather fields -> 1 contiguous H2D DMA.
        let mut dst_p = vec![0u8; 128];
        let h2d_before = gpu.stats().h2d_calls;
        transfer_into(&store, w_packed, &mut dst_p, s, &ring, true).unwrap();
        assert_eq!(gpu.stats().h2d_calls - h2d_before, 1);
        assert_eq!(&dst_p[0..64], &exp_strided[..]);
        assert_eq!(&dst_p[64..80], &exp_gather[..]);
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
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
                    direct_io: true,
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
            transfer_into(&store, ws, &mut dst_s, s, &ring, false).unwrap();
            assert_eq!(dst_s, exp_strided);
            assert_eq!(gpu.stats().h2d_calls - before, 3); // ceil(10000 / 4096) incremental chunks

            let mut dst_g = vec![0u8; 9500];
            let before = gpu.stats().h2d_calls;
            transfer_into(&store, wg, &mut dst_g, s, &ring, false).unwrap();
            assert_eq!(dst_g, exp_gather);
            assert_eq!(gpu.stats().h2d_calls - before, 3); // ceil(9500 / 4096) incremental chunks
            assert_eq!(store.stats().tier2a_entries, 0);
        }
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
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
                    direct_io: true,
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
            transfer_into(&store, w_t2a, &mut warm_buf, s, &ring, true).unwrap();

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
            let t =
                transfer_region_into(&store, &mut gpu_region, &targets, s, &ring, false).unwrap();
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

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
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
                direct_io: true,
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
        let err = transfer_region_into(
            &store,
            &mut buf,
            &[(w1, 0), (w2, 2048)],
            StreamHandle(1),
            &ring,
            false,
        )
        .unwrap_err();
        assert!(matches!(err, LoaderError::InvalidArgument(_)));
        assert_eq!(gpu.stats().h2d_calls, h2d_before);

        // Unknown WeightId rejected before DMA.
        let err = transfer_region_into(
            &store,
            &mut buf,
            &[(WeightId(999_999), 0)],
            StreamHandle(1),
            &ring,
            false,
        )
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
        let err = transfer_region_into(
            &store,
            &mut buf,
            &[(w1, 0), (w2, 4096)],
            StreamHandle(1),
            &ring,
            false,
        )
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
                direct_io: true,
            },
        )
        .unwrap();
        let w_hot = store2.register_weight(WeightBacking::Memory(Arc::new(vec![0x77u8; 256])));
        let mut tmp = vec![0u8; 256];
        transfer_into(&store2, w_hot, &mut tmp, StreamHandle(1), &ring2, true).unwrap();
        assert_eq!(store2.stats().bounce_bytes, 0);
        let mut dst_hot = vec![0u8; 256];
        transfer_region_into(
            &store2,
            &mut dst_hot,
            &[(w_hot, 0)],
            StreamHandle(1),
            &ring2,
            false,
        )
        .unwrap();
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
                direct_io: false,
            },
        )
        .unwrap();
        let w_ovf = store_ovf.register_weight(WeightBacking::Memory(Arc::new(vec![1u8; 64])));
        let err = transfer_region_into(
            &store_ovf,
            &mut dst_hot,
            &[(w_ovf, 0)],
            StreamHandle(1),
            &ring2,
            false,
        )
        .unwrap_err();
        assert!(matches!(err, LoaderError::InvalidArgument(_)));
    }

    #[test]
    fn bulk_gpu_region_caches_in_ram_batches_tier2a_stamps_and_promotes_tier2b() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 64).unwrap());
        let num_items = MAX_PINNED_DMA_BATCH + 6; // 70 items -> spans 2 batched Tier 2a stamps
        let stride = 4096usize;
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: num_items * stride,
                max_private_bytes: num_items * stride,
                slab_bytes: 64 * 1024,
                bounce_slots: 2,
                bounce_slot_bytes: 16 * 1024,
                direct_io: false,
            },
        )
        .unwrap();

        let payloads: Vec<Vec<u8>> = (0..num_items)
            .map(|i| vec![(i as u8).wrapping_mul(7).wrapping_add(1); stride])
            .collect();
        let ids: Vec<WeightId> = payloads
            .iter()
            .map(|p| store.register_weight(WeightBacking::Memory(Arc::new(p.clone()))))
            .collect();
        let targets: Vec<(WeightId, usize)> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i * stride))
            .collect();
        let expected: Vec<u8> = payloads.iter().flatten().copied().collect();

        let s = StreamHandle(1);
        let mut dst = vec![0u8; num_items * stride];

        // 1. Cold load with cache_in_ram=true admits all 70 items into Tier 2a.
        let t = transfer_region_into(&store, &mut dst, &targets, s, &ring, true).unwrap();
        ring.sync_host(t).unwrap();
        assert_eq!(dst, expected);
        let st1 = store.stats();
        assert_eq!(st1.tier2a_entries, num_items);
        assert_eq!(st1.tier2b_entries, 0);
        assert_eq!(st1.disk_reads, num_items as u64);

        // 2. Warm reload hits Tier 2a with 0 new disk_reads and batched TicketRing stamps (2, not 70!).
        dst.fill(0);
        let events_before = gpu.stats().events_recorded;
        let t = transfer_region_into(&store, &mut dst, &targets, s, &ring, true).unwrap();
        ring.sync_host(t).unwrap();
        assert_eq!(dst, expected);
        let st2 = store.stats();
        assert_eq!(st2.disk_reads, st1.disk_reads);
        assert_eq!(st2.tier2a_hits, num_items as u64);
        assert_eq!(gpu.stats().events_recorded - events_before, 2);

        // 3. Competing model weights demote region items from Tier 2a -> Tier 2b; reloading with
        //    cache_in_ram=true serves from Tier 2b (0 disk_reads) and promotes back to Tier 2a.
        let rival_ids: Vec<WeightId> = (0..num_items)
            .map(|i| {
                store.register_weight(WeightBacking::Memory(Arc::new(vec![
                    0xF0u8.wrapping_sub(
                        i as u8
                    );
                    stride
                ])))
            })
            .collect();
        let mut rival_dst = vec![0u8; stride];
        for &rid in &rival_ids {
            let rt = transfer_into(&store, rid, &mut rival_dst, s, &ring, true).unwrap();
            ring.sync_host(rt).unwrap();
        }
        let st_after_rival = store.stats();
        assert!(st_after_rival.demotions > 0);
        assert!(st_after_rival.tier2b_entries > 0);

        dst.fill(0);
        let t = transfer_region_into(&store, &mut dst, &targets, s, &ring, true).unwrap();
        ring.sync_host(t).unwrap();
        assert_eq!(dst, expected);
        let st3 = store.stats();
        assert_eq!(st3.disk_reads, st_after_rival.disk_reads);
        assert!(st3.tier2b_hits > 0);
        assert!(st3.promotions > 0);
        assert_eq!(st3.tier2a_entries, num_items);

        // 4. Mid-batch H2D failure in transfer_pinned_region_run syncs stream and leaks zero pins.
        let syncs_before = gpu.stats().stream_syncs;
        gpu.set_fail_h2d_on_call(4);
        let err = transfer_region_into(&store, &mut dst, &targets, s, &ring, true).unwrap_err();
        assert!(matches!(err, LoaderError::Gpu(_)));
        assert!(gpu.stats().stream_syncs > syncs_before);
        // Zero leaked active_readers pins -> clear_idle() reclaims every cached entry!
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 0);
        assert_eq!(store.stats().tier2b_entries, 0);
    }

    #[test]
    fn bulk_gpu_region_protects_tier2b_siblings_scan_resistance_and_uncached_tier2b() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 32).unwrap());
        const SZ: usize = 4096;
        // Tier 2a fits 2 items (8 KiB), Tier 2b fits 2 items (8 KiB).
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 2 * SZ,
                max_private_bytes: 2 * SZ,
                slab_bytes: 2 * SZ,
                bounce_slots: 2,
                bounce_slot_bytes: 4 * SZ,
                direct_io: false,
            },
        )
        .unwrap();

        let w0 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x10; SZ])));
        let w1 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x20; SZ])));
        let h0 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xA0; SZ])));
        let h1 = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xB0; SZ])));
        let cold = store.register_weight(WeightBacking::Memory(Arc::new(vec![0xCC; SZ])));
        let s = StreamHandle(1);
        let mut one = vec![0u8; SZ];

        // Fill Tier 2b with [w0, w1] and Tier 2a with [h0, h1].
        transfer_into(&store, w0, &mut one, s, &ring, true).unwrap();
        transfer_into(&store, w1, &mut one, s, &ring, true).unwrap();
        transfer_into(&store, h0, &mut one, s, &ring, true).unwrap();
        transfer_into(&store, h1, &mut one, s, &ring, true).unwrap();
        assert_eq!(store.stats().tier2a_entries, 2);
        assert_eq!(store.stats().tier2b_entries, 2);

        // 1. 2-hit scan resistance on bulk miss when both tiers are full: 1st miss stays out of RAM.
        let mut cold_dst = vec![0u8; SZ];
        let reads_before = store.stats().disk_reads;
        transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, &ring, true).unwrap();
        assert_eq!(cold_dst, vec![0xCC; SZ]);
        assert_eq!(store.stats().disk_reads, reads_before + 1);
        // `cold` was not admitted (still in `seen_once`), so a second read with cache_in_ram=false
        // still reads from disk (and does not promote Tier 2b entries).
        transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, &ring, false).unwrap();
        assert_eq!(store.stats().disk_reads, reads_before + 2);

        // 2. cache_in_ram=false on Tier 2b hits serves from Tier 2b without promoting.
        let mut two = vec![0u8; 2 * SZ];
        let promos_before = store.stats().promotions;
        let t2b_before = store.stats().tier2b_hits;
        let reads_before = store.stats().disk_reads;
        transfer_region_into(&store, &mut two, &[(w0, 0), (w1, SZ)], s, &ring, false).unwrap();
        assert_eq!(&two[..SZ], &[0x10; SZ]);
        assert_eq!(&two[SZ..], &[0x20; SZ]);
        assert_eq!(store.stats().disk_reads, reads_before);
        assert_eq!(store.stats().tier2b_hits, t2b_before + 2);
        assert_eq!(store.stats().promotions, promos_before);

        // 3. Within-batch sibling protection: promoting [w0, w1] together under 100% full
        //    Tier 2a + Tier 2b must NOT evict sibling `w1` before promoting it -> both promote!
        two.fill(0);
        let promos_before = store.stats().promotions;
        transfer_region_into(&store, &mut two, &[(w0, 0), (w1, SZ)], s, &ring, true).unwrap();
        assert_eq!(&two[..SZ], &[0x10; SZ]);
        assert_eq!(&two[SZ..], &[0x20; SZ]);
        assert_eq!(store.stats().promotions, promos_before + 2);
        assert_eq!(store.stats().tier2a_entries, 2);

        // 4. 2nd hit on `cold` (now in `seen_once`) admits into Tier 2a via bulk region transfer.
        cold_dst.fill(0);
        let reads_before = store.stats().disk_reads;
        transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, &ring, true).unwrap();
        assert_eq!(cold_dst, vec![0xCC; SZ]);
        assert_eq!(store.stats().disk_reads, reads_before + 1);
        // Subsequent load of `cold` hits Tier 2a with 0 new disk reads.
        cold_dst.fill(0);
        transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, &ring, true).unwrap();
        assert_eq!(cold_dst, vec![0xCC; SZ]);
        assert_eq!(store.stats().disk_reads, reads_before + 1);
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
    #[test]
    fn bulk_gpu_region_caches_file_oversized_and_wddm_tier2b() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("region_cache.bin");
        let data: Vec<u8> = (0..64 * 1024usize)
            .map(|i| (((i * 37) ^ (i >> 4)) & 0xFF) as u8)
            .collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

        for max_pinned in [128 * 1024usize, 0usize] {
            let gpu = Arc::new(FakeGpuRuntime::new());
            let ring = Arc::new(TicketRing::new(gpu.clone(), 32).unwrap());
            let store = HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: max_pinned,
                    max_private_bytes: 128 * 1024,
                    slab_bytes: 64 * 1024,
                    bounce_slots: 2,
                    bounce_slot_bytes: 8192,
                    direct_io: true,
                },
            )
            .unwrap();

            let w0 = store.register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 0 },
                nbytes: 2048,
            });
            let w1 = store.register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 4096 },
                nbytes: 2048,
            });
            let w_big = store.register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 16_384 },
                nbytes: 12_288, // > 8192B bounce slot
            });
            let targets = [(w0, 0), (w1, 2048 + 64), (w_big, 8192)];
            let mut region = vec![0xAAu8; 8192 + 12_288];
            let s = StreamHandle(1);

            let t1 = transfer_region_into(&store, &mut region, &targets, s, &ring, true).unwrap();
            ring.sync_host(t1).unwrap();
            let st1 = store.stats();
            assert_eq!(st1.disk_reads, 3);
            if max_pinned > 0 {
                assert_eq!(st1.tier2a_entries, 3);
                assert_eq!(st1.tier2b_entries, 0);
            } else {
                assert_eq!(st1.tier2a_entries, 0);
                assert_eq!(st1.tier2b_entries, 3);
                assert_eq!(st1.bounce_bytes, 0);
            }

            region.fill(0x55);
            let t2 = transfer_region_into(&store, &mut region, &targets, s, &ring, true).unwrap();
            ring.sync_host(t2).unwrap();
            let st2 = store.stats();
            assert_eq!(st2.disk_reads, 3); // 0 re-reads on warm reload
            if max_pinned > 0 {
                assert_eq!(st2.tier2a_hits, 3);
            } else {
                assert_eq!(st2.tier2b_hits, 3);
            }
            assert_eq!(&region[0..2048], &data[0..2048]);
            assert_eq!(&region[2112..4160], &data[4096..6144]);
            assert_eq!(&region[8192..8192 + 12_288], &data[16_384..16_384 + 12_288]);
        }
    }

    #[test]
    fn transfer_rejects_null_and_wrapping_gpu_pointers() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 8).unwrap());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 8192,
                max_private_bytes: 0,
                slab_bytes: 8192,
                bounce_slots: 1,
                bounce_slot_bytes: 4096,
                direct_io: false,
            },
        )
        .unwrap();
        let w = store.register_weight(WeightBacking::Memory(Arc::new(vec![1u8; 64])));
        let w_empty = store.register_weight(WeightBacking::Memory(Arc::new(Vec::new())));
        let s = StreamHandle(1);

        // SAFETY: `transfer_to_gpu` rejects null/wrapping `dst_gpu` before any DMA, and
        // zero-byte transfers never dereference `dst_gpu`.
        let (r_null, r_wrap, r_empty, r_reg_empty, r_reg_null) = unsafe {
            (
                store.transfer_to_gpu(w, 0, s, &ring, true),
                store.transfer_to_gpu(w, usize::MAX - 8, s, &ring, true),
                store.transfer_to_gpu(w_empty, 0, s, &ring, true),
                store.transfer_weights_into_gpu_region(0, 0, &[(w_empty, 0)], s, &ring, true),
                store.transfer_weights_into_gpu_region(0, 64, &[(w, 0)], s, &ring, true),
            )
        };
        assert!(matches!(r_null, Err(LoaderError::InvalidArgument(_))));
        assert!(matches!(r_wrap, Err(LoaderError::InvalidArgument(_))));
        assert_eq!(r_empty.unwrap(), 0);
        assert_eq!(r_reg_empty.unwrap(), 0);
        assert!(matches!(r_reg_null, Err(LoaderError::InvalidArgument(_))));
        assert_eq!(gpu.stats().h2d_calls, 0);
    }

    #[test]
    fn pinned_h2d_failure_after_cold_insert_promotion_and_batch_leaves_cache_reclaimable() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        const SZ: usize = 4096;
        // Tier 2a holds 1 entry (4 KiB), Tier 2b holds 2 entries (8 KiB).
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: SZ,
                max_private_bytes: 2 * SZ,
                slab_bytes: SZ,
                bounce_slots: 2,
                bounce_slot_bytes: 2 * SZ,
                direct_io: false,
            },
        )
        .unwrap();

        let wa = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x11; SZ])));
        let wb = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x22; SZ])));
        let s = StreamHandle(1);
        let mut dst = vec![0u8; SZ];

        // 1. H2D failure right after cold Tier 2a insert leaves intact, idle cached bytes.
        gpu.set_fail_h2d_on_call(1);
        let err = transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap_err();
        assert!(matches!(err, LoaderError::Gpu(_)));
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.read_cpu_bytes(wa).unwrap(), vec![0x11; SZ]);
        // Zero leaked EntryReadPins -> clear_idle reclaims `wa` cleanly.
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 0);

        // 2. H2D failure right after Tier 2b -> Tier 2a promotion leaves intact, idle bytes.
        transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap();
        transfer_into(&store, wb, &mut dst, s, &ring, true).unwrap(); // demotes `wa` to Tier 2b
        assert_eq!(store.stats().tier2b_entries, 1);
        gpu.set_fail_h2d_on_call(1);
        let err = transfer_into(&store, wa, &mut dst, s, &ring, true).unwrap_err();
        assert!(matches!(err, LoaderError::Gpu(_)));
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.read_cpu_bytes(wa).unwrap(), vec![0x11; SZ]);
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 0);
        assert_eq!(store.stats().tier2b_entries, 0);

        // 3. Mid-batch H2D failure in `transfer_batch` syncs stream and leaks zero pins.
        store.set_budgets(3 * SZ, 0).unwrap();
        let wc = store.register_weight(WeightBacking::Memory(Arc::new(vec![0x33; SZ])));
        let mut b0 = vec![0u8; SZ];
        let mut b1 = vec![0u8; SZ];
        let mut b2 = vec![0u8; SZ];
        for (id, buf) in [(wa, &mut b0), (wb, &mut b1), (wc, &mut b2)] {
            let t = transfer_into(&store, id, buf, s, &ring, true).unwrap();
            ring.sync_host(t).unwrap();
        }
        let syncs_before = gpu.stats().stream_syncs;
        gpu.set_fail_h2d_on_call(2);
        let ptrs = [
            b0.as_mut_ptr() as usize,
            b1.as_mut_ptr() as usize,
            b2.as_mut_ptr() as usize,
        ];
        // SAFETY: `ptrs` point to live writable `FakeGpuRuntime` buffers of `SZ` bytes.
        let err =
            unsafe { store.transfer_batch(&[wa, wb, wc], &ptrs, s, &ring, true) }.unwrap_err();
        assert!(matches!(err, LoaderError::Gpu(_)));
        assert!(gpu.stats().stream_syncs > syncs_before);
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 0);
    }
}
