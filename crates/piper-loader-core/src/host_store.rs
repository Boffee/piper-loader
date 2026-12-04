use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::direct_io::DirectFileReader;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime, StreamHandle};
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

// --- Cross-ring DMA completion lease & safe H2D helper ----------------------

/// Enqueue an async H2D copy and stamp a completion ticket under the ring's
/// `DeviceGuard`. If stamping fails after the copy was already enqueued,
/// synchronize `stream` before returning `Err` so the caller can safely free
/// or reuse `src_host`.
///
/// # Safety
/// `dst_gpu` must be valid for `nbytes` bytes on `ticket_ring`'s device, and
/// `src_host` must be valid for `nbytes` bytes until the returned ticket
/// completes on `ticket_ring`.
unsafe fn h2d_and_stamp(
    runtime: &Arc<dyn GpuRuntime>,
    dst_gpu: usize,
    src_host: *const u8,
    nbytes: usize,
    stream: StreamHandle,
    ticket_ring: &Arc<TicketRing>,
) -> Result<u64> {
    let _dev = DeviceGuard::enter_optional(runtime.as_ref(), ticket_ring.device_id())?;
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
/// `dst_gpu` must be valid for `src.len()` bytes on `ticket_ring`'s device.
unsafe fn h2d_pageable_and_sync(
    runtime: &Arc<dyn GpuRuntime>,
    dst_gpu: usize,
    src: &[u8],
    stream: StreamHandle,
    ticket_ring: &Arc<TicketRing>,
) -> Result<u64> {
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

/// Pairs a stamped ticket with the [`TicketRing`] and stream that issued it so
/// a shared `HostStore` never queries or synchronizes a ticket against the
/// wrong GPU's ring or drops an older stream's lease when another stream on
/// the same ring finishes earlier.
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
        let aligned_slot = align_up(slot_bytes, SPAN_ALIGNMENT);
        let total = aligned_slot * num_slots;
        let region = match AlignedRegion::allocate_pinned(total, runtime) {
            Ok(r) => r,
            Err(_) => return Ok(None),
        };
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(Mutex::new(None));
        }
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

    /// Acquire the next bounce slot (waiting for its prior owning ring's DMA
    /// ticket if still busy), let `fill_fn` populate it, DMA to `dst_gpu`, and
    /// stamp its busy lease. Runs completely outside `HostStore.inner`.
    fn stream_chunk<F>(
        &self,
        dst_gpu: usize,
        chunk_len: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
        fill_fn: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut [u8]) -> Result<()>,
    {
        debug_assert!(chunk_len <= self.slot_bytes);
        let slot_idx = self.cursor.fetch_add(1, Ordering::Relaxed) % self.slots.len();
        let mut slot = self.slots[slot_idx].lock();

        if let Some(prev_lease) = slot.as_ref() {
            prev_lease.sync_host()?;
            *slot = None;
        }

        let offset = slot_idx * self.slot_bytes;
        // SAFETY: `self.slots[slot_idx]` exclusively guards the disjoint byte
        // range `[offset, offset + self.slot_bytes)` inside `self.region`, and
        // any prior DMA lease on this slot has completed above.
        let ptr = unsafe { self.region.as_ptr().add(offset).cast_mut() };
        let buf = unsafe { std::slice::from_raw_parts_mut(ptr, chunk_len) };
        fill_fn(buf)?;

        // SAFETY: `ptr` points into this pinned bounce slot for `chunk_len` bytes
        // and stays immutable until the stamped lease completes (or `stream` is
        // synchronized inside `h2d_and_stamp` if stamping fails).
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
}

impl Drop for BounceRing {
    fn drop(&mut self) {
        // Ensure no GPU DMA is still reading the pinned bounce region before
        // `AlignedRegion::drop` unregisters and frees it.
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
            if ticket > existing.ticket {
                existing.ticket = ticket;
            }
        } else {
            self.inflight.push(TicketLease::new(ring, stream, ticket));
        }
        // Opportunistically drop completed leases from other rings/streams so
        // dropped loaders' rings are released promptly.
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

impl Drop for HostStoreInner {
    fn drop(&mut self) {
        // Quiesce any in-flight DMAs across all rings before `tier2a`/`tier2b`
        // slabs unregister and deallocate their host memory.
        for entry in self.cached.values_mut() {
            for lease in entry.inflight.drain(..) {
                let _ = lease.sync_host();
            }
        }
    }
}

/// RAII pin keeping a Tier 2b `CachedWeight` span alive while streaming it
/// through the bounce ring outside `HostStore.inner`.
struct Tier2bReadPin<'a> {
    store: &'a HostStore,
    id: WeightId,
}

impl Drop for Tier2bReadPin<'_> {
    fn drop(&mut self) {
        let mut guard = self.store.inner.lock();
        if let Some(entry) = guard.cached.get_mut(&self.id) {
            entry.active_readers = entry.active_readers.saturating_sub(1);
        }
    }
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
    bounce_slots_cfg: usize,
    bounce_slot_bytes_cfg: usize,
    bounce: Mutex<Option<Arc<BounceRing>>>,
    inner: Mutex<HostStoreInner>,
}

impl HostStore {
    pub fn new(runtime: Arc<dyn GpuRuntime>, cfg: HostStoreConfig) -> Result<Self> {
        let reader = DirectFileReader::new(cfg.enable_direct_io);
        Ok(Self {
            runtime,
            reader,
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

    /// Unregister a weight and release its cached Tier 2a/2b span after waiting
    /// for every in-flight DMA lease across all GPU rings and active bounce readers.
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
                        drop_cached_entry(&mut guard, id);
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
    pub fn set_budgets(&self, max_pinned_bytes: usize, max_private_bytes: usize) -> Result<()> {
        {
            let mut guard = self.inner.lock();
            guard.tier2a.max_bytes = max_pinned_bytes;
            guard.tier2b.max_bytes = max_private_bytes;

            while guard.tier2a.used_bytes > max_pinned_bytes {
                let Some(victim_id) =
                    pick_eviction_victim(&mut guard, HostTier::Tier2aPinned, None)?
                else {
                    break;
                };
                demote_or_drop_tier2a(&mut guard, victim_id, &self.runtime, None)?;
            }
            while guard.tier2b.used_bytes > max_private_bytes {
                let Some(victim_id) =
                    pick_eviction_victim(&mut guard, HostTier::Tier2bPrivate, None)?
                else {
                    break;
                };
                drop_cached_entry(&mut guard, victim_id);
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
                    drop_cached_entry(&mut guard, id);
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
        ticket_ring: &Arc<TicketRing>,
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
                let ticket = unsafe {
                    h2d_and_stamp(&self.runtime, dst_gpu, ptr, nbytes, stream, ticket_ring)?
                };
                guard.seq += 1;
                let seq = guard.seq;
                if let Some(e) = guard.cached.get_mut(&id) {
                    e.record_lease(ticket_ring, stream, ticket);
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
        let tier2b_bounce_src: Option<(*const u8, Tier2bReadPin<'_>)> = {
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
                // Exclude `id` from Tier 2b eviction so promotion never evicts itself!
                if cache_in_ram
                    && guard.tier2a.max_bytes >= align_up(nbytes, SPAN_ALIGNMENT)
                    && let Some(dst_span) =
                        alloc_tier2a_with_demotion(&mut guard, nbytes, &self.runtime, Some(id))?
                {
                    let src_ptr = guard.tier2b.ptr(src_span);
                    let dst_ptr = guard.tier2a.mut_ptr(dst_span);
                    unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, nbytes) };
                    let ticket = match unsafe {
                        h2d_and_stamp(&self.runtime, dst_gpu, dst_ptr, nbytes, stream, ticket_ring)
                    } {
                        Ok(t) => t,
                        Err(err) => {
                            guard.tier2a.free(dst_span);
                            return Err(err);
                        }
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

                // Pin the Tier 2b span while streaming through the bounce ring outside `inner`.
                let src_ptr = guard.tier2b.ptr(src_span);
                if let Some(e) = guard.cached.get_mut(&id) {
                    e.active_readers += 1;
                }
                Some((src_ptr, Tier2bReadPin { store: self, id }))
            } else {
                None
            }
        };

        if let Some((src_ptr, _pin)) = tier2b_bounce_src {
            // SAFETY: `_pin` holds `active_readers > 0`, preventing eviction,
            // slab trimming, or `unregister_weight` from freeing `src_ptr` for
            // `nbytes` bytes until `_pin` drops after bounce streaming finishes.
            let src_slice = unsafe { std::slice::from_raw_parts(src_ptr, nbytes) };
            let ticket = self.stream_slice_via_bounce(src_slice, dst_gpu, stream, ticket_ring)?;
            let mut guard = self.inner.lock();
            if let Some(e) = guard.cached.get_mut(&id) {
                e.record_lease(ticket_ring, stream, ticket);
            }
            return Ok(ticket);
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

            enum PostMissAction {
                Done(u64),
                BounceOnly,
                BounceAndRecordTier2b,
            }

            let action = {
                let mut guard = self.inner.lock();
                guard.disk_reads += 1;
                guard.seq += 1;
                let seq = guard.seq;
                // If concurrently unregistered while reading disk, stream via bounce without caching.
                if !guard.registry.contains_key(&id) {
                    PostMissAction::BounceOnly
                } else if let Some(existing) = guard.cached.get(&id) {
                    // Another thread populated `id` concurrently during our disk read.
                    match existing.tier {
                        HostTier::Tier2aPinned => {
                            let ptr = guard.tier2a.ptr(existing.span);
                            let ticket = unsafe {
                                h2d_and_stamp(
                                    &self.runtime,
                                    dst_gpu,
                                    ptr,
                                    nbytes,
                                    stream,
                                    ticket_ring,
                                )?
                            };
                            if let Some(e) = guard.cached.get_mut(&id) {
                                e.record_lease(ticket_ring, stream, ticket);
                            }
                            PostMissAction::Done(ticket)
                        }
                        HostTier::Tier2bPrivate => {
                            // Reuse the already-allocated Tier 2b span; bounce-stream `&staging`
                            // without leaking a duplicate span.
                            PostMissAction::BounceAndRecordTier2b
                        }
                    }
                } else if let Some(span) =
                    alloc_tier2a_with_demotion(&mut guard, nbytes, &self.runtime, None)?
                {
                    let dst_ptr = guard.tier2a.mut_ptr(span);
                    unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), dst_ptr, nbytes) };
                    let ticket = match unsafe {
                        h2d_and_stamp(&self.runtime, dst_gpu, dst_ptr, nbytes, stream, ticket_ring)
                    } {
                        Ok(t) => t,
                        Err(err) => {
                            guard.tier2a.free(span);
                            return Err(err);
                        }
                    };
                    let mut entry = CachedWeight {
                        tier: HostTier::Tier2aPinned,
                        span,
                        nbytes,
                        inflight: Vec::new(),
                        active_readers: 0,
                        transfer_hits: 1,
                        last_seq: seq,
                    };
                    entry.record_lease(ticket_ring, stream, ticket);
                    guard.cached.insert(id, entry);
                    PostMissAction::Done(ticket)
                } else if let Some(span) =
                    alloc_tier2b_with_eviction(&mut guard, nbytes, &self.runtime, None)?
                {
                    let dst_ptr = guard.tier2b.mut_ptr(span);
                    unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), dst_ptr, nbytes) };
                    guard.cached.insert(
                        id,
                        CachedWeight {
                            tier: HostTier::Tier2bPrivate,
                            span,
                            nbytes,
                            inflight: Vec::new(),
                            active_readers: 0,
                            transfer_hits: 1,
                            last_seq: seq,
                        },
                    );
                    PostMissAction::BounceAndRecordTier2b
                } else {
                    // Fallback: RAM budgets too small for this tensor -> bounce directly.
                    PostMissAction::BounceOnly
                }
            };

            return match action {
                PostMissAction::Done(ticket) => Ok(ticket),
                PostMissAction::BounceOnly => {
                    self.stream_slice_via_bounce(&staging, dst_gpu, stream, ticket_ring)
                }
                PostMissAction::BounceAndRecordTier2b => {
                    let ticket =
                        self.stream_slice_via_bounce(&staging, dst_gpu, stream, ticket_ring)?;
                    let mut guard = self.inner.lock();
                    if let Some(e) = guard.cached.get_mut(&id) {
                        e.record_lease(ticket_ring, stream, ticket);
                    }
                    Ok(ticket)
                }
            };
        }

        // Direct uncached streaming: NVMe/Memory -> Bounce Ring -> GPU (0 bytes retained in RAM).
        self.stream_uncached_via_bounce(&backing, dst_gpu, stream, ticket_ring)
    }

    fn stream_uncached_via_bounce(
        &self,
        backing: &WeightBacking,
        dst_gpu: usize,
        stream: StreamHandle,
        ticket_ring: &Arc<TicketRing>,
    ) -> Result<u64> {
        {
            self.inner.lock().disk_reads += 1;
        }
        match backing {
            WeightBacking::File { fp, offset, nbytes } => {
                if let Some(bounce) = self.get_or_init_bounce()? {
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
                    let mut tmp = vec![0u8; *nbytes];
                    self.reader.read_exact_at(fp, *offset, &mut tmp)?;
                    unsafe {
                        h2d_pageable_and_sync(&self.runtime, dst_gpu, &tmp, stream, ticket_ring)
                    }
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

fn pick_eviction_victim(
    guard: &mut HostStoreInner,
    tier: HostTier,
    exclude: Option<WeightId>,
) -> Result<Option<WeightId>> {
    // Bounded O(1) 32-entry sample over randomized HashMap order (Redis-style):
    // keeps Tier 2a/2b demotion/eviction constant-time even with 20k+ MoE experts.
    let mut best: Option<(WeightId, u32, u64)> = None;
    let mut checked = 0usize;
    for (&id, entry) in &mut guard.cached {
        if entry.tier != tier || exclude == Some(id) {
            continue;
        }
        if !entry.is_idle()? {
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
    exclude_tier2b: Option<WeightId>,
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
            alloc_tier2b_with_eviction(guard, entry.nbytes, runtime, exclude_tier2b)?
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
                inflight: Vec::new(),
                active_readers: 0,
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
    exclude_tier2b: Option<WeightId>,
) -> Result<Option<SlabSpan>> {
    let aligned = align_up(nbytes.max(1), SPAN_ALIGNMENT);
    if aligned > guard.tier2a.max_bytes {
        return Ok(None);
    }
    if let Some(span) = guard.tier2a.try_alloc(nbytes, runtime)? {
        return Ok(Some(span));
    }
    loop {
        let Some(victim) = pick_eviction_victim(guard, HostTier::Tier2aPinned, None)? else {
            return Ok(None);
        };
        demote_or_drop_tier2a(guard, victim, runtime, exclude_tier2b)?;
        if let Some(span) = guard.tier2a.try_alloc(nbytes, runtime)? {
            return Ok(Some(span));
        }
    }
}

fn alloc_tier2b_with_eviction(
    guard: &mut HostStoreInner,
    nbytes: usize,
    runtime: &Arc<dyn GpuRuntime>,
    exclude: Option<WeightId>,
) -> Result<Option<SlabSpan>> {
    let aligned = align_up(nbytes.max(1), SPAN_ALIGNMENT);
    if aligned > guard.tier2b.max_bytes {
        return Ok(None);
    }
    if let Some(span) = guard.tier2b.try_alloc(nbytes, runtime)? {
        return Ok(Some(span));
    }
    loop {
        let Some(victim) = pick_eviction_victim(guard, HostTier::Tier2bPrivate, exclude)? else {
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
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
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
        // Exactly 1 DMA call for both fields!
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

        // Tier 2a holds exactly 1 entry (4096B); Tier 2b disabled; 1 bounce slot (4096B).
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

        // GPU 0 caches `wa` in Tier 2a with an in-flight (incomplete) ticket on ring0.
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

        // GPU 1 loads `wb` twice (passing 2-hit scan resistance). Because `wa` is
        // still in-flight on ring0, ring1 MUST NOT evict `wa` (falls back to bounce)!
        // Active thread device is 0; ring1's H2D must run on device 1 and restore 0.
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
        // `wa` is still pinned & untouched in Tier 2a!
        assert_eq!(store.stats().tier2a_entries, 1);
        // Bounce slot 0 is now held by ring1's in-flight ticket; `clear_idle` must keep both!
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 1);
        assert!(store.stats().bounce_bytes > 0);

        // Now GPU 0 uses the single bounce slot via uncached `wc`: it MUST sync ring1's
        // prior bounce lease (not ring0's!) before reusing bounce slot 0.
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

        // Unregistering `wa` must wait for ring0's in-flight DMA before freeing Tier 2a.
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
        // Exactly 1 slot in Tier 2a AND 1 slot in Tier 2b!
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

        // Load A into Tier 2a; load B -> demotes A into Tier 2b (now Tier 2b is 100% full with A).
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

        // Promote A from Tier 2b -> Tier 2a: B drops cleanly, A must NOT evict itself!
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
        // Complete ONLY stream 2 (higher ticket): stream 1 is still active, so clear_idle MUST keep `wa`!
        gpu.stream_synchronize(s2).unwrap();
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 1);

        // Once stream 1 completes too, clear_idle frees `wa`.
        gpu.stream_synchronize(s1).unwrap();
        store.clear_idle().unwrap();
        assert_eq!(store.stats().tier2a_entries, 0);
    }
}
