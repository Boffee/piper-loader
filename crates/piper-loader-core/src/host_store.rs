use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::direct_io::DirectFileReader;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{GpuRuntime, StreamHandle};
use crate::host_memory::{AlignedRegion, align_up, default_host_budgets};
use crate::safetensors::FileFingerprint;
use crate::ticket_ring::TicketRing;

const SPAN_ALIGNMENT: usize = 4096;
const DEFAULT_SLAB_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_BOUNCE_SLOTS: usize = 4;
const DEFAULT_BOUNCE_SLOT_BYTES: usize = 4 * 1024 * 1024;

/// Opaque ID for a weight or packed expert record registered in `HostStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightId(pub u64);

/// One source field inside a contiguous 1-DMA packed record.
#[derive(Debug, Clone)]
pub enum PackedFieldSource {
    File {
        fp: Arc<FileFingerprint>,
        file_offset: u64,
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
        offset: u64,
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
        // Coalesce with next.
        if pos + 1 < self.free_list.len() {
            let (o1, l1) = self.free_list[pos];
            let (o2, l2) = self.free_list[pos + 1];
            if o1 + l1 == o2 {
                self.free_list[pos] = (o1, l1 + l2);
                self.free_list.remove(pos + 1);
            }
        }
        // Coalesce with prev.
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
        // Try existing slabs first.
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
        // Allocate a new slab if budget allows.
        let remaining_budget = self.max_bytes.saturating_sub(self.reserved_bytes);
        if remaining_budget < aligned_len {
            return Ok(None);
        }
        let new_cap = align_up(
            self.slab_bytes.max(aligned_len).min(remaining_budget),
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

// --- Sticky circular PinnedBounceRing ---------------------------------------

struct BounceRing {
    region: AlignedRegion,
    slot_bytes: usize,
    slot_tickets: Vec<u64>,
    cursor: usize,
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
        let aligned_slot = align_up(slot_bytes, SPAN_ALIGNMENT);
        let total = aligned_slot * num_slots;
        let region = match AlignedRegion::allocate_pinned(total, runtime) {
            Ok(r) => r,
            Err(_) => return Ok(None),
        };
        Ok(Some(Self {
            region,
            slot_bytes: aligned_slot,
            slot_tickets: vec![0; num_slots],
            cursor: 0,
        }))
    }

    fn bytes(&self) -> usize {
        self.region.len()
    }

    /// Acquire the next bounce slot (waiting for its prior DMA ticket if still busy),
    /// let `fill_fn` populate it, DMA to `dst_gpu`, and stamp its busy ticket.
    fn stream_chunk<F>(
        &mut self,
        dst_gpu: usize,
        chunk_len: usize,
        stream: StreamHandle,
        ticket_ring: &TicketRing,
        fill_fn: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut [u8]) -> Result<()>,
    {
        debug_assert!(chunk_len <= self.slot_bytes);
        let slot_idx = self.cursor;
        self.cursor = (self.cursor + 1) % self.slot_tickets.len();

        let prev_ticket = self.slot_tickets[slot_idx];
        if prev_ticket != 0 {
            ticket_ring.sync_host(prev_ticket)?;
        }

        let offset = slot_idx * self.slot_bytes;
        let ptr = unsafe { self.region.as_mut_ptr().add(offset) };
        let buf = unsafe { std::slice::from_raw_parts_mut(ptr, chunk_len) };
        fill_fn(buf)?;

        unsafe {
            ticket_ring
                .runtime()
                .memcpy_h2d_async(dst_gpu, ptr, chunk_len, stream)?;
        }
        let ticket = ticket_ring.stamp(stream)?;
        self.slot_tickets[slot_idx] = ticket;
        Ok(ticket)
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
    inflight_ticket: u64,
    transfer_hits: u32,
    last_seq: u64,
}

struct HostStoreInner {
    next_id: u64,
    seq: u64,
    registry: HashMap<WeightId, WeightBacking>,
    cached: HashMap<WeightId, CachedWeight>,
    seen_once: HashMap<WeightId, u64>, // 2-hit scan-resistance probation table
    tier2a: SlabArena,
    tier2b: SlabArena,
    bounce: Option<BounceRing>,
    bounce_slots_cfg: usize,
    bounce_slot_bytes_cfg: usize,
    tier2a_hits: u64,
    tier2b_hits: u64,
    disk_reads: u64,
    promotions: u64,
    demotions: u64,
}

/// Unified 3-tier Host Weight Store shared across all models (DiTs, LLMs, MoEs,
/// LoRAs) and 1–4 local GPUs on a single node.
///
/// - **Tier 2a (`pinned_arena`):** Portable pre-pinned slabs ranked by H2D transfer
///   heat (hot VRAM-resident experts cool out automatically to Tier 2b).
/// - **Tier 2b (`private_arena`):** Private pageable slabs holding remaining warm
///   weights & paused models (critical for Windows WDDM pin limits).
/// - **Direct NVMe + Bounce Ring:** Streams cold or `cache_in_ram=false` weights
///   straight through a sticky pre-pinned ring with zero extra RAM retention.
pub struct HostStore {
    runtime: Arc<dyn GpuRuntime>,
    reader: DirectFileReader,
    inner: Mutex<HostStoreInner>,
}

impl HostStore {
    pub fn new(runtime: Arc<dyn GpuRuntime>, cfg: HostStoreConfig) -> Result<Self> {
        let reader = DirectFileReader::new(cfg.enable_direct_io);
        Ok(Self {
            runtime,
            reader,
            inner: Mutex::new(HostStoreInner {
                next_id: 1,
                seq: 1,
                registry: HashMap::new(),
                cached: HashMap::new(),
                seen_once: HashMap::new(),
                tier2a: SlabArena::new(true, cfg.max_pinned_bytes, cfg.slab_bytes),
                tier2b: SlabArena::new(false, cfg.max_private_bytes, cfg.slab_bytes),
                bounce: None,
                bounce_slots_cfg: cfg.bounce_slots,
                bounce_slot_bytes_cfg: cfg.bounce_slot_bytes,
                tier2a_hits: 0,
                tier2b_hits: 0,
                disk_reads: 0,
                promotions: 0,
                demotions: 0,
            }),
        })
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

    /// Unregister a weight and release its cached Tier 2a/2b span (waiting for
    /// any in-flight DMA ticket first).
    pub fn unregister_weight(&self, id: WeightId, ticket_ring: Option<&TicketRing>) -> Result<()> {
        let pending_ticket = {
            let guard = self.inner.lock();
            guard
                .cached
                .get(&id)
                .map(|c| c.inflight_ticket)
                .unwrap_or(0)
        };
        if pending_ticket != 0
            && let Some(ring) = ticket_ring
        {
            ring.sync_host(pending_ticket)?;
        }
        let mut guard = self.inner.lock();
        guard.registry.remove(&id);
        guard.seen_once.remove(&id);
        if let Some(entry) = guard.cached.remove(&id) {
            match entry.tier {
                HostTier::Tier2aPinned => guard.tier2a.free(entry.span),
                HostTier::Tier2bPrivate => guard.tier2b.free(entry.span),
            }
        }
        Ok(())
    }

    /// Return byte size of a registered weight.
    pub fn weight_nbytes(&self, id: WeightId) -> Result<usize> {
        let guard = self.inner.lock();
        guard
            .registry
            .get(&id)
            .map(WeightBacking::nbytes)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown WeightId {}", id.0)))
    }

    /// Read a registered weight's exact bytes into a CPU `Vec<u8>` (reusing Tier
    /// 2a/2b cache when present without touching disk).
    pub fn read_cpu_bytes(&self, id: WeightId) -> Result<Vec<u8>> {
        {
            let guard = self.inner.lock();
            if let Some(entry) = guard.cached.get(&id) {
                let ptr = match entry.tier {
                    HostTier::Tier2aPinned => guard.tier2a.ptr(entry.span),
                    HostTier::Tier2bPrivate => guard.tier2b.ptr(entry.span),
                };
                let slice = unsafe { std::slice::from_raw_parts(ptr, entry.nbytes) };
                return Ok(slice.to_vec());
            }
        }
        let backing = self.get_backing(id)?;
        let mut out = vec![0u8; backing.nbytes()];
        self.populate_buffer(&backing, &mut out)?;
        Ok(out)
    }

    /// Adjust Tier 2a pinned and Tier 2b private RAM ceilings, evicting idle
    /// entries immediately down to the new budgets.
    pub fn set_budgets(
        &self,
        max_pinned_bytes: usize,
        max_private_bytes: usize,
        ticket_ring: &TicketRing,
    ) -> Result<()> {
        let mut guard = self.inner.lock();
        guard.tier2a.max_bytes = max_pinned_bytes;
        guard.tier2b.max_bytes = max_private_bytes;

        while guard.tier2a.used_bytes > max_pinned_bytes {
            let Some(victim_id) =
                pick_eviction_victim(&guard, HostTier::Tier2aPinned, ticket_ring)?
            else {
                break;
            };
            demote_or_drop_tier2a(&mut guard, victim_id, &self.runtime, ticket_ring)?;
        }
        while guard.tier2b.used_bytes > max_private_bytes {
            let Some(victim_id) =
                pick_eviction_victim(&guard, HostTier::Tier2bPrivate, ticket_ring)?
            else {
                break;
            };
            drop_cached_entry(&mut guard, victim_id);
        }
        guard.tier2a.trim_empty_slabs();
        guard.tier2b.trim_empty_slabs();
        if max_pinned_bytes == 0 {
            guard.bounce = None;
        }
        Ok(())
    }

    /// Clear all idle Tier 2a/2b cached entries, trim empty slabs, and release the
    /// bounce ring.
    pub fn clear_idle(&self, ticket_ring: &TicketRing) -> Result<()> {
        let mut guard = self.inner.lock();
        let ids: Vec<WeightId> = guard.cached.keys().copied().collect();
        for id in ids {
            let ticket = guard.cached[&id].inflight_ticket;
            if ticket_ring.is_complete(ticket)? {
                drop_cached_entry(&mut guard, id);
            }
        }
        guard.seen_once.clear();
        guard.tier2a.trim_empty_slabs();
        guard.tier2b.trim_empty_slabs();
        guard.bounce = None;
        self.reader.clear_handles();
        Ok(())
    }

    /// Transfer `weight_id` asynchronously into GPU address `dst_gpu` on `stream`.
    ///
    /// - `cache_in_ram = true`: Uses/populates Tier 2a (transfer-heat ranked) → Tier 2b
    ///   (overflow/paused) with 2-hit scan resistance when full.
    /// - `cache_in_ram = false`: If already cached in Tier 2a/2b, reuses it without
    ///   polluting priority; otherwise streams `NVMe -> Bounce Ring -> GPU` leaving 0
    ///   bytes in RAM.
    ///
    /// Returns the `TicketRing` completion ticket stamped after the H2D copy.
    ///
    /// # Safety
    /// `dst_gpu` must be a valid GPU buffer of at least `weight_nbytes(id)` bytes.
    pub unsafe fn transfer_to_gpu(
        &self,
        id: WeightId,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &TicketRing,
        cache_in_ram: bool,
    ) -> Result<u64> {
        let backing = self.get_backing(id)?;
        let nbytes = backing.nbytes();
        if nbytes == 0 {
            return Ok(0);
        }

        // Fast path 1: already cached in Tier 2a pinned RAM -> single async DMA!
        {
            let mut guard = self.inner.lock();
            if let Some(entry) = guard.cached.get(&id)
                && entry.tier == HostTier::Tier2aPinned
            {
                let ptr = guard.tier2a.ptr(entry.span);
                unsafe {
                    self.runtime
                        .memcpy_h2d_async(dst_gpu, ptr, nbytes, stream)?;
                }
                let ticket = ticket_ring.stamp(stream)?;
                guard.seq += 1;
                let seq = guard.seq;
                if let Some(e) = guard.cached.get_mut(&id) {
                    e.inflight_ticket = ticket;
                    if cache_in_ram {
                        e.transfer_hits = e.transfer_hits.saturating_add(1);
                        e.last_seq = seq;
                    }
                }
                guard.tier2a_hits += 1;
                return Ok(ticket);
            }
        }

        // Fast path 2: cached in Tier 2b private RAM -> promote to Tier 2a if hot, else bounce-stream.
        {
            let mut guard = self.inner.lock();
            if let Some(entry) = guard.cached.get(&id)
                && entry.tier == HostTier::Tier2bPrivate
            {
                let src_span = entry.span;
                guard.tier2b_hits += 1;
                guard.seq += 1;
                let seq = guard.seq;
                if let Some(e) = guard.cached.get_mut(&id)
                    && cache_in_ram
                {
                    e.transfer_hits = e.transfer_hits.saturating_add(1);
                    e.last_seq = seq;
                }
                // Try promoting to Tier 2a pinned RAM when caching is requested and budget allows.
                if cache_in_ram
                    && guard.tier2a.max_bytes >= align_up(nbytes, SPAN_ALIGNMENT)
                    && let Some(dst_span) =
                        alloc_tier2a_with_demotion(&mut guard, nbytes, &self.runtime, ticket_ring)?
                {
                    let src_ptr = guard.tier2b.ptr(src_span);
                    let dst_ptr = guard.tier2a.mut_ptr(dst_span);
                    unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, nbytes) };
                    guard.tier2b.free(src_span);
                    unsafe {
                        self.runtime
                            .memcpy_h2d_async(dst_gpu, dst_ptr, nbytes, stream)?;
                    }
                    let ticket = ticket_ring.stamp(stream)?;
                    if let Some(e) = guard.cached.get_mut(&id) {
                        e.tier = HostTier::Tier2aPinned;
                        e.span = dst_span;
                        e.inflight_ticket = ticket;
                    }
                    guard.promotions += 1;
                    return Ok(ticket);
                }

                // Stream Tier 2b -> Bounce Ring -> GPU without holding a separate copy.
                let src_ptr = guard.tier2b.ptr(src_span);
                let src_slice = unsafe { std::slice::from_raw_parts(src_ptr, nbytes) };
                let ticket = stream_slice_via_bounce(
                    &mut guard,
                    &self.runtime,
                    src_slice,
                    dst_gpu,
                    stream,
                    ticket_ring,
                )?;
                if let Some(e) = guard.cached.get_mut(&id) {
                    e.inflight_ticket = ticket;
                }
                return Ok(ticket);
            }
        }

        // Cache miss (NVMe or unregistered Memory):
        // Check 2-hit scan resistance when Tier 2a/2b are already full.
        let admit_ram = if !cache_in_ram {
            false
        } else {
            let mut guard = self.inner.lock();
            let aligned = align_up(nbytes, SPAN_ALIGNMENT);
            let has_free_room = guard.tier2a.used_bytes + aligned <= guard.tier2a.max_bytes
                || guard.tier2b.used_bytes + aligned <= guard.tier2b.max_bytes;
            if has_free_room {
                guard.seen_once.remove(&id);
                true
            } else if guard.seen_once.remove(&id).is_some() {
                // Seen twice -> admitted into RAM cache.
                true
            } else {
                // First touch under full RAM -> probation (stream via bounce ring without evicting warm entries).
                if guard.seen_once.len() > 65_536 {
                    guard.seen_once.clear();
                }
                guard.seq += 1;
                let seq = guard.seq;
                guard.seen_once.insert(id, seq);
                false
            }
        };

        if admit_ram {
            // Read payload outside the store lock (multi-threaded NVMe I/O!).
            let mut staging = vec![0u8; nbytes];
            self.populate_buffer(&backing, &mut staging)?;

            let mut guard = self.inner.lock();
            guard.disk_reads += 1;
            guard.seq += 1;
            let seq = guard.seq;
            // Re-check if another thread populated it concurrently.
            if let Some(existing) = guard.cached.get(&id)
                && existing.tier == HostTier::Tier2aPinned
            {
                let ptr = guard.tier2a.ptr(existing.span);
                unsafe {
                    self.runtime
                        .memcpy_h2d_async(dst_gpu, ptr, nbytes, stream)?;
                }
                let ticket = ticket_ring.stamp(stream)?;
                if let Some(e) = guard.cached.get_mut(&id) {
                    e.inflight_ticket = ticket;
                }
                return Ok(ticket);
            }

            if let Some(span) =
                alloc_tier2a_with_demotion(&mut guard, nbytes, &self.runtime, ticket_ring)?
            {
                let dst_ptr = guard.tier2a.mut_ptr(span);
                unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), dst_ptr, nbytes) };
                unsafe {
                    self.runtime
                        .memcpy_h2d_async(dst_gpu, dst_ptr, nbytes, stream)?;
                }
                let ticket = ticket_ring.stamp(stream)?;
                guard.cached.insert(
                    id,
                    CachedWeight {
                        tier: HostTier::Tier2aPinned,
                        span,
                        nbytes,
                        inflight_ticket: ticket,
                        transfer_hits: 1,
                        last_seq: seq,
                    },
                );
                return Ok(ticket);
            }

            if let Some(span) =
                alloc_tier2b_with_eviction(&mut guard, nbytes, &self.runtime, ticket_ring)?
            {
                let dst_ptr = guard.tier2b.mut_ptr(span);
                unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), dst_ptr, nbytes) };
                let ticket = stream_slice_via_bounce(
                    &mut guard,
                    &self.runtime,
                    &staging,
                    dst_gpu,
                    stream,
                    ticket_ring,
                )?;
                guard.cached.insert(
                    id,
                    CachedWeight {
                        tier: HostTier::Tier2bPrivate,
                        span,
                        nbytes,
                        inflight_ticket: ticket,
                        transfer_hits: 1,
                        last_seq: seq,
                    },
                );
                return Ok(ticket);
            }

            // Fallback: RAM budgets too small for this tensor -> bounce directly.
            return stream_slice_via_bounce(
                &mut guard,
                &self.runtime,
                &staging,
                dst_gpu,
                stream,
                ticket_ring,
            );
        }

        // Direct uncached streaming: NVMe/Memory -> Bounce Ring -> GPU (0 bytes retained in RAM).
        self.stream_uncached_via_bounce(&backing, dst_gpu, stream, ticket_ring)
    }

    fn stream_uncached_via_bounce(
        &self,
        backing: &WeightBacking,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &TicketRing,
    ) -> Result<u64> {
        let mut guard = self.inner.lock();
        guard.disk_reads += 1;
        ensure_bounce_ring(&mut guard, &self.runtime)?;
        match backing {
            WeightBacking::File { fp, offset, nbytes } => {
                if let Some(ref mut bounce) = guard.bounce {
                    let chunk_cap = bounce.slot_bytes;
                    let mut pos = 0usize;
                    let mut last_ticket = 0u64;
                    while pos < *nbytes {
                        let chunk = (*nbytes - pos).min(chunk_cap);
                        last_ticket = bounce.stream_chunk(
                            dst_gpu + pos,
                            chunk,
                            stream,
                            ticket_ring,
                            |buf| self.reader.read_exact_at(fp, *offset + pos as u64, buf),
                        )?;
                        pos += chunk;
                    }
                    Ok(last_ticket)
                } else {
                    drop(guard);
                    let mut tmp = vec![0u8; *nbytes];
                    self.reader.read_exact_at(fp, *offset, &mut tmp)?;
                    unsafe {
                        self.runtime
                            .memcpy_h2d_async(dst_gpu, tmp.as_ptr(), *nbytes, stream)?;
                    }
                    let ticket = ticket_ring.stamp(stream)?;
                    ticket_ring.sync_host(ticket)?;
                    Ok(ticket)
                }
            }
            WeightBacking::Memory(bytes) => stream_slice_via_bounce(
                &mut guard,
                &self.runtime,
                bytes,
                dst_gpu,
                stream,
                ticket_ring,
            ),
            WeightBacking::PackedRecord { .. } => {
                drop(guard);
                let mut tmp = vec![0u8; backing.nbytes()];
                self.populate_buffer(backing, &mut tmp)?;
                let mut guard = self.inner.lock();
                stream_slice_via_bounce(
                    &mut guard,
                    &self.runtime,
                    &tmp,
                    dst_gpu,
                    stream,
                    ticket_ring,
                )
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

    fn populate_buffer(&self, backing: &WeightBacking, dst: &mut [u8]) -> Result<()> {
        match backing {
            WeightBacking::File { fp, offset, nbytes } => {
                self.reader.read_exact_at(fp, *offset, &mut dst[..*nbytes])
            }
            WeightBacking::Memory(src) => {
                dst[..src.len()].copy_from_slice(src);
                Ok(())
            }
            WeightBacking::PackedRecord {
                record_stride,
                fields,
            } => {
                debug_assert_eq!(dst.len(), *record_stride);
                for f in fields {
                    let target = &mut dst[f.record_offset..f.record_offset + f.nbytes];
                    match &f.source {
                        PackedFieldSource::File {
                            fp,
                            file_offset,
                            nbytes,
                        } => {
                            self.reader
                                .read_exact_at(fp, *file_offset, &mut target[..*nbytes])?;
                        }
                        PackedFieldSource::Memory(src) => {
                            target[..src.len()].copy_from_slice(src);
                        }
                    }
                }
                Ok(())
            }
        }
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
        ticket_ring: &TicketRing,
    ) -> Result<u64> {
        if src.is_empty() {
            return Ok(0);
        }
        let mut guard = self.inner.lock();
        stream_slice_via_bounce(&mut guard, &self.runtime, src, dst_gpu, stream, ticket_ring)
    }

    /// Return current memory accounting and hit/miss counters.
    #[must_use]
    pub fn stats(&self) -> HostStoreStats {
        let g = self.inner.lock();
        let tier2a_entries = g
            .cached
            .values()
            .filter(|c| c.tier == HostTier::Tier2aPinned)
            .count();
        let tier2b_entries = g
            .cached
            .values()
            .filter(|c| c.tier == HostTier::Tier2bPrivate)
            .count();
        HostStoreStats {
            pinned_used_bytes: g.tier2a.used_bytes,
            pinned_reserved_bytes: g.tier2a.reserved_bytes,
            private_used_bytes: g.tier2b.used_bytes,
            private_reserved_bytes: g.tier2b.reserved_bytes,
            bounce_bytes: g.bounce.as_ref().map_or(0, BounceRing::bytes),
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

fn ensure_bounce_ring(guard: &mut HostStoreInner, runtime: &Arc<dyn GpuRuntime>) -> Result<()> {
    if guard.bounce.is_none() && guard.tier2a.max_bytes > 0 {
        guard.bounce = BounceRing::new(
            guard.bounce_slots_cfg,
            guard.bounce_slot_bytes_cfg,
            runtime.clone(),
        )?;
    }
    Ok(())
}

fn stream_slice_via_bounce(
    guard: &mut HostStoreInner,
    runtime: &Arc<dyn GpuRuntime>,
    src: &[u8],
    dst_gpu: usize,
    stream: StreamHandle,
    ticket_ring: &TicketRing,
) -> Result<u64> {
    ensure_bounce_ring(guard, runtime)?;
    if let Some(ref mut bounce) = guard.bounce {
        let chunk_cap = bounce.slot_bytes;
        let mut pos = 0usize;
        let mut last_ticket = 0u64;
        while pos < src.len() {
            let chunk = (src.len() - pos).min(chunk_cap);
            last_ticket =
                bounce.stream_chunk(dst_gpu + pos, chunk, stream, ticket_ring, |buf| {
                    buf.copy_from_slice(&src[pos..pos + chunk]);
                    Ok(())
                })?;
            pos += chunk;
        }
        Ok(last_ticket)
    } else {
        unsafe { runtime.memcpy_h2d_async(dst_gpu, src.as_ptr(), src.len(), stream)? };
        let ticket = ticket_ring.stamp(stream)?;
        // Pageable memory must remain valid until GPU finishes reading it.
        ticket_ring.sync_host(ticket)?;
        Ok(ticket)
    }
}

fn pick_eviction_victim(
    guard: &HostStoreInner,
    tier: HostTier,
    ticket_ring: &TicketRing,
) -> Result<Option<WeightId>> {
    // Bounded O(1) 32-entry sample over randomized HashMap order (Redis-style):
    // keeps Tier 2a/2b demotion/eviction constant-time even with 20k+ MoE experts.
    let mut best: Option<(WeightId, u32, u64)> = None;
    let mut checked = 0usize;
    for (&id, entry) in &guard.cached {
        if entry.tier != tier {
            continue;
        }
        if !ticket_ring.is_complete(entry.inflight_ticket)? {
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

fn drop_cached_entry(guard: &mut HostStoreInner, id: WeightId) {
    if let Some(entry) = guard.cached.remove(&id) {
        match entry.tier {
            HostTier::Tier2aPinned => guard.tier2a.free(entry.span),
            HostTier::Tier2bPrivate => guard.tier2b.free(entry.span),
        }
    }
}

fn demote_or_drop_tier2a(
    guard: &mut HostStoreInner,
    id: WeightId,
    runtime: &Arc<dyn GpuRuntime>,
    ticket_ring: &TicketRing,
) -> Result<()> {
    let Some(entry) = guard.cached.remove(&id) else {
        return Ok(());
    };
    if entry.tier != HostTier::Tier2aPinned {
        guard.cached.insert(id, entry);
        return Ok(());
    }
    if guard.tier2b.max_bytes >= entry.span.alloc_len
        && let Some(priv_span) =
            alloc_tier2b_with_eviction(guard, entry.nbytes, runtime, ticket_ring)?
    {
        let src_ptr = guard.tier2a.ptr(entry.span);
        let dst_ptr = guard.tier2b.mut_ptr(priv_span);
        unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, entry.nbytes) };
        guard.tier2a.free(entry.span);
        guard.cached.insert(
            id,
            CachedWeight {
                tier: HostTier::Tier2bPrivate,
                span: priv_span,
                nbytes: entry.nbytes,
                inflight_ticket: 0,
                transfer_hits: entry.transfer_hits,
                last_seq: entry.last_seq,
            },
        );
        guard.demotions += 1;
        return Ok(());
    }
    guard.tier2a.free(entry.span);
    Ok(())
}

fn alloc_tier2a_with_demotion(
    guard: &mut HostStoreInner,
    nbytes: usize,
    runtime: &Arc<dyn GpuRuntime>,
    ticket_ring: &TicketRing,
) -> Result<Option<SlabSpan>> {
    let aligned = align_up(nbytes.max(1), SPAN_ALIGNMENT);
    if aligned > guard.tier2a.max_bytes {
        return Ok(None);
    }
    if let Some(span) = guard.tier2a.try_alloc(nbytes, runtime)? {
        return Ok(Some(span));
    }
    loop {
        let Some(victim) = pick_eviction_victim(guard, HostTier::Tier2aPinned, ticket_ring)? else {
            return Ok(None);
        };
        demote_or_drop_tier2a(guard, victim, runtime, ticket_ring)?;
        if let Some(span) = guard.tier2a.try_alloc(nbytes, runtime)? {
            return Ok(Some(span));
        }
    }
}

fn alloc_tier2b_with_eviction(
    guard: &mut HostStoreInner,
    nbytes: usize,
    runtime: &Arc<dyn GpuRuntime>,
    ticket_ring: &TicketRing,
) -> Result<Option<SlabSpan>> {
    let aligned = align_up(nbytes.max(1), SPAN_ALIGNMENT);
    if aligned > guard.tier2b.max_bytes {
        return Ok(None);
    }
    if let Some(span) = guard.tier2b.try_alloc(nbytes, runtime)? {
        return Ok(Some(span));
    }
    loop {
        let Some(victim) = pick_eviction_victim(guard, HostTier::Tier2bPrivate, ticket_ring)?
        else {
            return Ok(None);
        };
        drop_cached_entry(guard, victim);
        if let Some(span) = guard.tier2b.try_alloc(nbytes, runtime)? {
            return Ok(Some(span));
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
        let ring = TicketRing::new(gpu.clone(), 16).unwrap();
        // Tier 2a holds 1 entry (4096B); Tier 2b holds 2 entries (8192B).
        let store = HostStore::new(
            gpu.clone(),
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
            offset: 0,
            nbytes: 4096,
        });
        let wb = store.register_weight(WeightBacking::File {
            fp: fp.clone(),
            offset: 4096,
            nbytes: 4096,
        });
        let wc = store.register_weight(WeightBacking::File {
            fp,
            offset: 8192,
            nbytes: 4096,
        });

        let mut dst = vec![0u8; 4096];
        let s = StreamHandle(1);

        // Load A -> Tier 2a (1 disk read).
        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap()
        };
        assert_eq!(dst, payload_a);
        assert_eq!(store.stats().tier2a_entries, 1);

        // Load A again -> Tier 2a hit!
        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap()
        };
        assert_eq!(store.stats().tier2a_hits, 1);

        // Load B -> Tier 2a full, so A demotes to Tier 2b, B fills Tier 2a!
        unsafe {
            store
                .transfer_to_gpu(wb, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap()
        };
        assert_eq!(dst, payload_b);
        assert_eq!(store.stats().demotions, 1);
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().tier2b_entries, 1);

        // Load A again -> Tier 2b hit + promotion back to Tier 2a (no extra disk read!).
        let reads_before = store.stats().disk_reads;
        unsafe {
            store
                .transfer_to_gpu(wa, dst.as_mut_ptr() as usize, s, &ring, true)
                .unwrap()
        };
        assert_eq!(dst, payload_a);
        assert_eq!(store.stats().disk_reads, reads_before);
        assert_eq!(store.stats().tier2b_hits, 1);
        assert_eq!(store.stats().promotions, 1);

        // Load C with cache_in_ram=false -> streams via Bounce Ring, leaves Tier 2a/2b intact.
        unsafe {
            store
                .transfer_to_gpu(wc, dst.as_mut_ptr() as usize, s, &ring, false)
                .unwrap()
        };
        assert_eq!(dst, payload_c);
        assert_eq!(store.stats().tier2a_entries, 1);
        assert_eq!(store.stats().tier2b_entries, 1);
    }

    #[test]
    fn packed_record_assembles_fields_into_single_dma() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = TicketRing::new(gpu.clone(), 8).unwrap();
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
        // Exactly 1 DMA call for both fields!
        assert_eq!(gpu.stats().h2d_calls - before, 1);
        assert_eq!(&dst[0..16], &[0xAA; 16]);
        assert_eq!(&dst[64..96], &[0xBB; 32]);
    }
}
