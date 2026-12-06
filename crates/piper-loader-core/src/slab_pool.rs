use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::arena::{
    ArenaBudgetParams, ArenaMode, ArenaPlan, HostPage, SlabLayoutSummary, VramPage,
    plan_fixed_stride, plan_variable,
};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, MappedHostBuffer, MappedHostLease, StreamHandle};
use crate::host_store::{HostStore, WeightId};
use crate::ticket_ring::TicketRing;

/// Per-step EWMA decay factor (`ewma[i] = 0.9 * ewma[i] + hits[i]`).
const EWMA_DECAY: f32 = 0.9;
/// Flush tiny decayed scores to `0.0` so idle pools never drift into f32 subnormals.
const EWMA_FLUSH_EPS: f32 = 1e-12;
const BYTES_PER_MB: f64 = (1024 * 1024) as f64;

/// Result of partitioning VRAM hits or staging a prefill scratch wave.
#[derive(Debug, Clone)]
pub struct SlabWaveResult {
    /// `(item_id, slot_id)` pairs ready to execute on `compute_stream`.
    pub pairs: Vec<(u32, u32)>,
    /// Remaining items not included in this wave.
    pub remaining: Vec<u32>,
}

/// Snapshot of `SlabPool` placement and execution counters.
#[derive(Debug, Clone, Default)]
pub struct SlabPoolStats {
    pub max_slots: usize,
    pub host_slots: usize,
    pub scratch_slots: usize,
    pub resident_slots: usize,
    pub pinned_slots: usize,
    pub active_sessions: u32,
    pub poisoned: bool,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub promotions: u64,
    pub rebalances: u64,
    pub scratch_waves: u64,
    pub vram_payload_bytes: usize,
    pub host_payload_bytes: usize,
    pub page_bytes: usize,
    pub num_size_classes: usize,
}

/// Arguments for loading VRAM, optional scratch, and optional split variable-byte
/// payload arenas for a planned `plan_id`. When `plan.host_slots > 0`, `SlabPool::load`
/// allocates, populates, GPU-maps, and returns the backing [`MappedHostBuffer`].
#[derive(Default)]
pub struct SlabLoadArgs {
    pub plan_id: u64,
    pub slab_ptr: usize,
    pub scratch_ptr: usize,
    pub gpu_vram_maps_ptr: usize,
    pub gpu_host_maps_ptr: usize,
    pub gpu_hit_counts_ptr: usize,
    pub copy_stream: StreamHandle,
    // Optional split-arena pointers (all 0 when `num_offset_tables == 0`).
    pub vram_payload_ptr: usize,
    pub scratch_payload_ptr: usize,
    pub gpu_vram_offsets_ptr: usize,
    pub gpu_host_offsets_ptr: usize,
    pub gpu_scratch_offsets_ptr: usize,
}

struct GroupInfo {
    offset: usize,
    num_items: usize,
    weights: Vec<WeightId>,
    payload_weights: Option<Vec<WeightId>>,
}

/// Immutable loaded-plan geometry shared via `Arc` across lock-free DMA phases.
#[derive(Default)]
struct ArenaMeta {
    page_bytes: usize,
    max_chunk_bytes: usize,
    num_classes: usize,
    class_chunks: Vec<usize>,
    class_cpp: Vec<usize>,
    class_tail_chunk_offset: Vec<usize>,
    item_class: Vec<usize>,
    item_payload_bytes: Vec<usize>,
    item_sub_offsets: Vec<usize>,
}

/// Mutable VRAM/Host slot placement, offset mirrors, and page ownership.
#[derive(Default, Clone)]
struct PlacementState {
    vram_slot_map: Vec<i32>,
    host_slot_map: Vec<i32>,
    slot_item: Vec<Option<usize>>,
    vram_slot_chunk_offset: Vec<usize>,
    host_slot_chunk_offset: Vec<usize>,
    vram_slot_offsets: Vec<i64>,
    host_slot_offsets: Vec<i64>,
    spare_host_slot: Vec<Option<usize>>,
    vram_pages: Vec<VramPage>,
    host_pages: Vec<HostPage>,
    spare_host_page: Option<usize>,
}

impl PlacementState {
    fn empty(total_items: usize) -> Self {
        Self {
            vram_slot_map: vec![-1; total_items],
            host_slot_map: vec![-1; total_items],
            ..Default::default()
        }
    }

    fn write_offsets(
        offsets: &mut [i64],
        num_slots: usize,
        sid: usize,
        flat: usize,
        chunk_off: usize,
        sub_offsets: &[usize],
        n_off: usize,
    ) {
        for p in 0..n_off {
            offsets[p * num_slots + sid] = (chunk_off + sub_offsets[flat * n_off + p]) as i64;
        }
    }

    fn set_vram(
        &mut self,
        flat: usize,
        vsid: usize,
        chunk_off: usize,
        meta: &ArenaMeta,
        max_slots: usize,
        n_off: usize,
    ) {
        self.vram_slot_map[flat] = vsid as i32;
        self.host_slot_map[flat] = -1;
        self.slot_item[vsid] = Some(flat);
        if n_off > 0 {
            self.vram_slot_chunk_offset[vsid] = chunk_off;
            Self::write_offsets(
                &mut self.vram_slot_offsets,
                max_slots,
                vsid,
                flat,
                chunk_off,
                &meta.item_sub_offsets,
                n_off,
            );
        }
    }

    fn set_host(
        &mut self,
        flat: usize,
        hsid: usize,
        chunk_off: usize,
        meta: &ArenaMeta,
        host_slots: usize,
        n_off: usize,
    ) {
        self.vram_slot_map[flat] = -1;
        self.host_slot_map[flat] = hsid as i32;
        if n_off > 0 {
            self.host_slot_chunk_offset[hsid] = chunk_off;
            Self::write_offsets(
                &mut self.host_slot_offsets,
                host_slots,
                hsid,
                flat,
                chunk_off,
                &meta.item_sub_offsets,
                n_off,
            );
        }
    }

    fn clear_vram(&mut self, vsid: usize, max_slots: usize, n_off: usize) {
        self.slot_item[vsid] = None;
        if n_off > 0 {
            self.vram_slot_chunk_offset[vsid] = 0;
            for p in 0..n_off {
                self.vram_slot_offsets[p * max_slots + vsid] = 0;
            }
        }
    }

    fn clear_host(&mut self, hsid: usize, host_slots: usize, n_off: usize) {
        if n_off > 0 {
            self.host_slot_chunk_offset[hsid] = 0;
            for p in 0..n_off {
                self.host_slot_offsets[p * host_slots + hsid] = 0;
            }
        }
    }

    fn free_vram_slots(&self, max_slots: usize) -> Vec<usize> {
        (0..max_slots)
            .filter(|&s| self.slot_item[s].is_none())
            .collect()
    }

    fn free_host_slots(&self, host_slots: usize) -> Vec<usize> {
        let mut used = vec![false; host_slots];
        for &h in &self.host_slot_map {
            if h >= 0 {
                used[h as usize] = true;
            }
        }
        for &h in self.spare_host_slot.iter().flatten() {
            used[h] = true;
        }
        (0..host_slots).filter(|&h| !used[h]).collect()
    }

    /// Evacuate the sparsest Host page owned by `rc` to become the next `spare_host_page`.
    ///
    /// Caller precondition: `host_payload_base` is pinned alive by a `MappedHostLease` and all
    /// prior `copy_stream` DMAs touching `rc`'s host chunks have completed.
    fn evacuate_host_page(
        &mut self,
        rc: usize,
        meta: &ArenaMeta,
        host_slots: usize,
        n_off: usize,
        host_payload_base: usize,
    ) -> Result<usize> {
        let (cb, cpp, page_bytes) = (meta.class_chunks[rc], meta.class_cpp[rc], meta.page_bytes);
        let in_page = |off: usize, base: usize| off >= base && off < base + page_bytes;
        let rec_hps: Vec<usize> = self
            .host_pages
            .iter()
            .enumerate()
            .filter_map(|(i, hp)| (hp.class_id == rc).then_some(i))
            .collect();
        if rec_hps.is_empty() {
            return Err(LoaderError::State(
                "rebalance: receiver has no HostPage".into(),
            ));
        }
        let rec_cold: Vec<(usize, usize, usize)> = self
            .host_slot_map
            .iter()
            .enumerate()
            .filter(|&(f, &hs)| hs >= 0 && meta.item_class[f] == rc)
            .map(|(f, &hs)| (f, hs as usize, self.host_slot_chunk_offset[hs as usize]))
            .collect();
        let evac_idx = *rec_hps
            .iter()
            .min_by_key(|&&i| {
                let base = self.host_pages[i].offset;
                let cnt = rec_cold
                    .iter()
                    .filter(|&&(_, _, o)| in_page(o, base))
                    .count();
                (cnt, base)
            })
            .unwrap();
        let evac_off = self.host_pages[evac_idx].offset;

        let spare_hsid = self.spare_host_slot[rc];
        let mut occupied: HashSet<usize> = rec_cold
            .iter()
            .map(|&(_, _, o)| o)
            .chain(spare_hsid.map(|s| self.host_slot_chunk_offset[s]))
            .filter(|&o| !in_page(o, evac_off))
            .collect();
        let mut free_chunks: Vec<usize> = rec_hps
            .iter()
            .filter(|&&i| i != evac_idx)
            .flat_map(|&i| {
                let base = self.host_pages[i].offset;
                (0..cpp).map(move |j| base + j * cb)
            })
            .chain(std::iter::once(meta.class_tail_chunk_offset[rc]))
            .filter(|o| occupied.insert(*o))
            .collect();

        for &(flat, hsid, src_off) in &rec_cold {
            if !in_page(src_off, evac_off) {
                continue;
            }
            let dst_off = free_chunks.pop().ok_or_else(|| {
                LoaderError::State("rebalance: no free receiver host chunk".into())
            })?;
            let pbytes = meta.item_payload_bytes[flat];
            // SAFETY: `host_payload_base` is pinned alive by caller's `MappedHostLease`,
            // `copy_stream` was synced before this call, `src_off` lies in `[evac_off, evac_off + page_bytes)`
            // while `dst_off` lies strictly outside and is unoccupied, and `pbytes <= cb`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (host_payload_base + src_off) as *const u8,
                    (host_payload_base + dst_off) as *mut u8,
                    pbytes,
                );
            }
            self.set_host(flat, hsid, dst_off, meta, host_slots, n_off);
        }
        if let Some(sp_hsid) = spare_hsid
            && in_page(self.host_slot_chunk_offset[sp_hsid], evac_off)
        {
            self.host_slot_chunk_offset[sp_hsid] = free_chunks
                .pop()
                .ok_or_else(|| LoaderError::State("rebalance: no free spare host chunk".into()))?;
        }
        self.host_pages.swap_remove(evac_idx);
        Ok(evac_off)
    }
}

struct PoolInner {
    record_stride: usize,
    /// Number of variable-byte offset tables per tier (`0` for fixed-stride 1-DMA mode).
    num_offset_tables: usize,
    slab_ptr: usize,
    max_slots: usize,
    scratch_ptr: usize,
    scratch_slots: usize,

    // Exclusive GPU-mapped pinned host buffer (`meta_slab` + optional aligned `payload_arena`).
    host_slab: Option<Arc<MappedHostLease>>,
    host_slots: usize,

    // Split variable-byte arena buffers & sizing (all 0 in fixed-stride mode).
    vram_payload_ptr: usize,
    vram_payload_bytes: usize,
    scratch_payload_ptr: usize,
    host_payload_offset: usize,
    host_payload_bytes: usize,
    gpu_vram_offsets_ptr: usize,
    gpu_host_offsets_ptr: usize,
    gpu_scratch_offsets_ptr: usize,
    next_plan_id: u64,
    pending_plan: Option<(u64, ArenaPlan)>,

    // Flat contiguous GPU metadata buffers of length `total_items` (`int32`).
    gpu_vram_maps_ptr: usize,
    gpu_host_maps_ptr: usize,
    gpu_hit_counts_ptr: usize,

    // Loaded immutable plan geometry & mutable placement/page state.
    meta: Arc<ArenaMeta>,
    state: PlacementState,
    slot_pinned: Vec<bool>,

    // Exact per-item EWMA hotness & recency tie-breaker (length = `total_items`).
    ewma: Vec<f32>,
    last_access_step: Vec<u64>,
    access_step: u64,

    // Registered per-item variable payload metadata (persists across unload/load).
    item_payload_bytes: Vec<usize>,
    /// Flat per-item relative sub-offsets of length `total_items * num_offset_tables`.
    item_sub_offsets: Vec<usize>,

    // Separate prefill scratch slab state (never touches decode VRAM or EWMA).
    scratch_reader_ticket: Vec<u64>,
    scratch_active: Vec<bool>,

    groups: HashMap<u32, GroupInfo>,
    group_order: Vec<u32>,
    total_items: usize,

    active_sessions: u32,
    mutating: bool,
    poisoned: bool,
    hits: u64,
    misses: u64,
    evictions: u64,
    promotions: u64,
    rebalances: u64,
    scratch_waves: u64,
}

impl PoolInner {
    #[inline]
    fn is_loaded(&self) -> bool {
        self.max_slots > 0 || self.host_slots > 0
    }

    #[inline]
    fn has_payload(&self) -> bool {
        self.num_offset_tables > 0
    }
}

struct MutationGuard<'a> {
    inner: &'a Mutex<PoolInner>,
}

impl Drop for MutationGuard<'_> {
    fn drop(&mut self) {
        self.inner.lock().mutating = false;
    }
}

/// Exclusive VRAM + GPU-mapped pinned host slab pool.
///
/// - **Full-VRAM & Hybrid Decode / MTP (`begin_session` / `end_session`):**
///   Static VRAM + mapped-host slabs and complementary flat `int32` slot maps
///   with **0 GPU calls and 0 syncs** inside CUDA/HIP Graphs.
/// - **Step-boundary `promote()`:**
///   Reads GPU `hit_counts` in 1 coalesced D2H, updates exact per-item EWMA
///   (`0.9 * ewma + hits`), pipelines same-class D2H/H2D swaps through 1 spare
///   mapped-host slot per class with **0 CPU memcpys**, and updates GPU slot
///   maps/offsets in place without recapturing graphs. Poisons the pool if any
///   post-mutation DMA fails so stale GPU maps can never execute silently.
/// - **Turn-pause `rebalance()`:**
///   Flips cold VRAM pages from over-provisioned size classes to hot classes in
///   place with **0 GPU reallocation and 0 CUDA/HIP Graph recapture**.
/// - **Prefill Scratch Streaming (`acquire_vram_hits` + `stage_scratch`):**
///   Streams non-VRAM items directly from pinned `host_slab` into a tiny VRAM
///   scratch slab with 0 disk reads and 0 decode-VRAM eviction.
pub struct SlabPool {
    host: Arc<HostStore>,
    tickets: Arc<TicketRing>,
    inner: Mutex<PoolInner>,
}

impl SlabPool {
    pub fn new(
        host: Arc<HostStore>,
        tickets: Arc<TicketRing>,
        record_stride: usize,
    ) -> Result<Self> {
        Self::new_with_offsets(host, tickets, record_stride, 0)
    }

    pub fn new_with_offsets(
        host: Arc<HostStore>,
        tickets: Arc<TicketRing>,
        record_stride: usize,
        num_offset_tables: usize,
    ) -> Result<Self> {
        if record_stride == 0 {
            return Err(LoaderError::InvalidArgument(
                "record_stride must be > 0".into(),
            ));
        }
        Ok(Self {
            host,
            tickets,
            inner: Mutex::new(PoolInner {
                record_stride,
                num_offset_tables,
                slab_ptr: 0,
                max_slots: 0,
                scratch_ptr: 0,
                scratch_slots: 0,
                host_slab: None,
                host_slots: 0,
                vram_payload_ptr: 0,
                vram_payload_bytes: 0,
                scratch_payload_ptr: 0,
                host_payload_offset: 0,
                host_payload_bytes: 0,
                gpu_vram_offsets_ptr: 0,
                gpu_host_offsets_ptr: 0,
                gpu_scratch_offsets_ptr: 0,
                next_plan_id: 1,
                pending_plan: None,
                gpu_vram_maps_ptr: 0,
                gpu_host_maps_ptr: 0,
                gpu_hit_counts_ptr: 0,
                meta: Arc::default(),
                state: PlacementState::default(),
                slot_pinned: Vec::new(),
                ewma: Vec::new(),
                last_access_step: Vec::new(),
                access_step: 0,
                item_payload_bytes: Vec::new(),
                item_sub_offsets: Vec::new(),
                scratch_reader_ticket: Vec::new(),
                scratch_active: Vec::new(),
                groups: HashMap::new(),
                group_order: Vec::new(),
                total_items: 0,
                active_sessions: 0,
                mutating: false,
                poisoned: false,
                hits: 0,
                misses: 0,
                evictions: 0,
                promotions: 0,
                rebalances: 0,
                scratch_waves: 0,
            }),
        })
    }

    /// Register one group's 1-DMA fixed-stride records while unloaded.
    pub fn register_group(&self, group_id: u32, item_weights: Vec<WeightId>) -> Result<()> {
        self.register_group_split(group_id, item_weights, None, None)
    }

    /// Register one group's fixed metadata records and (when `num_offset_tables > 0`)
    /// variable-byte payload records plus per-item relative sub-offsets while unloaded.
    pub fn register_group_split(
        &self,
        group_id: u32,
        item_weights: Vec<WeightId>,
        payload_weights: Option<Vec<WeightId>>,
        sub_offsets: Option<Vec<Vec<usize>>>,
    ) -> Result<()> {
        if item_weights.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "item_weights must be non-empty".into(),
            ));
        }
        let mut g = self.inner.lock();
        if g.is_loaded() || g.mutating || g.poisoned {
            return Err(LoaderError::State(
                "cannot register_group while SlabPool is loaded; call unload() first".into(),
            ));
        }
        if g.groups.contains_key(&group_id) {
            return Err(LoaderError::InvalidArgument(format!(
                "group_id {group_id} already registered"
            )));
        }
        let has_payload = g.has_payload();
        let n_off = g.num_offset_tables;
        if has_payload != payload_weights.is_some() || has_payload != sub_offsets.is_some() {
            return Err(LoaderError::InvalidArgument(
                "payload_weights and sub_offsets must be provided iff num_offset_tables > 0".into(),
            ));
        }
        let num_items = item_weights.len();
        for &wid in &item_weights {
            let nbytes = self.host.weight_nbytes(wid)?;
            if nbytes > g.record_stride {
                return Err(LoaderError::InvalidArgument(format!(
                    "item weight {nbytes}B exceeds record_stride {}B",
                    g.record_stride
                )));
            }
        }
        let mut new_payload_bytes: Vec<usize> = Vec::new();
        let mut new_sub_offsets: Vec<usize> = Vec::new();
        if let (Some(pwids), Some(soffs)) = (payload_weights.as_ref(), sub_offsets.as_ref()) {
            if pwids.len() != num_items || soffs.len() != num_items {
                return Err(LoaderError::InvalidArgument(
                    "payload_weights and sub_offsets lengths must match item_weights".into(),
                ));
            }
            new_payload_bytes.reserve(num_items);
            new_sub_offsets.reserve(num_items * n_off);
            for (idx, (&pwid, item_subs)) in pwids.iter().zip(soffs.iter()).enumerate() {
                let pbytes = self.host.weight_nbytes(pwid)?;
                if pbytes == 0 || !pbytes.is_multiple_of(4) {
                    return Err(LoaderError::InvalidArgument(format!(
                        "item {idx} payload length {pbytes}B must be positive and 4-byte aligned"
                    )));
                }
                if item_subs.len() != n_off {
                    return Err(LoaderError::InvalidArgument(format!(
                        "item {idx} sub_offsets length {} != num_offset_tables {n_off}",
                        item_subs.len()
                    )));
                }
                for &sub in item_subs {
                    if !sub.is_multiple_of(4) || sub > pbytes {
                        return Err(LoaderError::InvalidArgument(format!(
                            "item {idx} sub_offset {sub} must be 4-byte aligned and <= {pbytes}"
                        )));
                    }
                    new_sub_offsets.push(sub);
                }
                new_payload_bytes.push(pbytes);
            }
        }

        let offset = g.total_items;
        let new_total = offset.checked_add(num_items).ok_or_else(|| {
            LoaderError::InvalidArgument("total registered items overflow".into())
        })?;
        g.groups.insert(
            group_id,
            GroupInfo {
                offset,
                num_items,
                weights: item_weights,
                payload_weights,
            },
        );
        g.group_order.push(group_id);
        g.total_items = new_total;
        g.state.vram_slot_map.resize(new_total, -1);
        g.state.host_slot_map.resize(new_total, -1);
        g.ewma.resize(new_total, 0.0);
        g.last_access_step.resize(new_total, 0);
        if has_payload {
            g.item_payload_bytes.extend_from_slice(&new_payload_bytes);
            g.item_sub_offsets.extend_from_slice(&new_sub_offsets);
        }
        g.pending_plan = None;
        Ok(())
    }

    /// Compute and stage a unified layout plan for fixed-stride or split-arena `load()`.
    pub fn plan(
        &self,
        max_slots: Option<usize>,
        vram_budget: Option<usize>,
        scratch_slots: usize,
    ) -> Result<SlabLayoutSummary> {
        let mut g = self.inner.lock();
        if g.total_items == 0 {
            return Err(LoaderError::InvalidArgument(
                "SlabPool.load() requires at least one registered group".into(),
            ));
        }
        let params = ArenaBudgetParams {
            meta_stride: g.record_stride,
            num_offset_tables: g.num_offset_tables,
            scratch_slots,
        };
        let plan = if g.has_payload() {
            plan_variable(&g.item_payload_bytes, max_slots, vram_budget, params)?
        } else {
            plan_fixed_stride(g.total_items, max_slots, vram_budget, params)?
        };
        let id = g.next_plan_id;
        g.next_plan_id = g.next_plan_id.wrapping_add(1).max(1);
        let summary = plan.summary(id);
        g.pending_plan = Some((id, plan));
        Ok(summary)
    }

    /// Attach VRAM, optional scratch, and optional split payload arenas for the plan staged
    /// by [`SlabPool::plan`], populating every item exclusively into one tier (`1.0x` placement,
    /// zero Tier 2a duplication).
    ///
    /// When the plan includes mapped-host slots (`plan.host_slots > 0`), reserves
    /// and allocates the backing region through [`HostStore::allocate_mapped_region`]
    /// (evicting idle Tier 2a slabs against `max_pinned_bytes`), populates and
    /// GPU-registers it, and returns the [`MappedHostBuffer`] (keeping an internal
    /// [`MappedHostLease`] until `unload()`).
    pub fn load(&self, args: SlabLoadArgs) -> Result<Option<Arc<MappedHostBuffer>>> {
        let SlabLoadArgs {
            plan_id,
            slab_ptr,
            scratch_ptr,
            gpu_vram_maps_ptr,
            gpu_host_maps_ptr,
            gpu_hit_counts_ptr,
            copy_stream,
            vram_payload_ptr,
            scratch_payload_ptr,
            gpu_vram_offsets_ptr,
            gpu_host_offsets_ptr,
            gpu_scratch_offsets_ptr,
        } = args;

        struct OrderedGroup {
            offset: usize,
            weights: Vec<WeightId>,
            payload_weights: Option<Vec<WeightId>>,
        }

        struct LoadSetup {
            plan: ArenaPlan,
            stride: usize,
            num_offset_tables: usize,
            total: usize,
            ordered_groups: Vec<OrderedGroup>,
            item_payload_bytes: Vec<usize>,
            item_sub_offsets: Vec<usize>,
        }

        let setup = {
            let mut g = self.inner.lock();
            if g.is_loaded() || g.mutating || g.poisoned {
                return Err(LoaderError::State(
                    "SlabPool is already loaded or poisoned; call unload() first".into(),
                ));
            }
            let Some((pid, plan)) = g.pending_plan.take() else {
                return Err(LoaderError::InvalidArgument(
                    "no pending plan; call plan() before load()".into(),
                ));
            };
            if pid != plan_id {
                return Err(LoaderError::InvalidArgument(format!(
                    "stale or unknown plan_id {plan_id} (expected {pid})"
                )));
            }
            let has_payload = g.has_payload();
            let is_hybrid = plan.mode == ArenaMode::HybridPaged;
            if (plan.vram_slots > 0) != (slab_ptr != 0)
                || (plan.vram_slots > 0) != (gpu_vram_maps_ptr != 0)
                || (plan.host_slots > 0) != (gpu_host_maps_ptr != 0)
                || (plan.scratch_slots > 0) != (scratch_ptr != 0)
                || is_hybrid != (gpu_hit_counts_ptr != 0)
                || (plan.vram_payload_bytes > 0) != (vram_payload_ptr != 0)
                || (has_payload && plan.vram_slots > 0) != (gpu_vram_offsets_ptr != 0)
                || (has_payload && plan.host_slots > 0) != (gpu_host_offsets_ptr != 0)
                || (has_payload && plan.scratch_slots > 0) != (scratch_payload_ptr != 0)
                || (has_payload && plan.scratch_slots > 0) != (gpu_scratch_offsets_ptr != 0)
            {
                return Err(LoaderError::InvalidArgument(
                    "load buffer pointers do not match planned layout".into(),
                ));
            }
            let ordered_groups = g
                .group_order
                .iter()
                .map(|&gid| {
                    let gr = &g.groups[&gid];
                    OrderedGroup {
                        offset: gr.offset,
                        weights: gr.weights.clone(),
                        payload_weights: gr.payload_weights.clone(),
                    }
                })
                .collect();
            g.mutating = true;
            LoadSetup {
                plan,
                stride: g.record_stride,
                num_offset_tables: g.num_offset_tables,
                total: g.total_items,
                ordered_groups,
                item_payload_bytes: g.item_payload_bytes.clone(),
                item_sub_offsets: g.item_sub_offsets.clone(),
            }
        };
        let _mut_guard = MutationGuard { inner: &self.inner };

        let plan = setup.plan;
        let max_slots = plan.vram_slots;
        let host_slots = plan.host_slots;
        let scratch_slots = plan.scratch_slots;
        let n_off = setup.num_offset_tables;
        let has_payload = n_off > 0;

        let meta = Arc::new(ArenaMeta {
            page_bytes: plan.page_bytes,
            max_chunk_bytes: plan.max_chunk_bytes,
            num_classes: plan.num_classes,
            class_chunks: plan.class_chunks,
            class_cpp: plan.class_cpp,
            class_tail_chunk_offset: plan.class_tail_chunk_offset,
            item_class: plan.item_class,
            item_payload_bytes: setup.item_payload_bytes,
            item_sub_offsets: setup.item_sub_offsets,
        });
        let mut state = PlacementState {
            vram_slot_map: vec![-1i32; setup.total],
            host_slot_map: vec![-1i32; setup.total],
            slot_item: vec![None; max_slots],
            vram_slot_chunk_offset: plan.vram_slot_chunk_offset,
            host_slot_chunk_offset: plan.host_slot_chunk_offset,
            vram_slot_offsets: vec![0i64; n_off * max_slots],
            host_slot_offsets: vec![0i64; n_off * host_slots],
            spare_host_slot: plan.spare_host_slot_per_class,
            vram_pages: plan.vram_pages,
            host_pages: plan.host_pages,
            spare_host_page: plan.spare_host_page_offset,
        };
        let vram_meta_bytes = max_slots
            .checked_mul(setup.stride)
            .ok_or_else(|| LoaderError::InvalidArgument("vram_slab byte size overflow".into()))?;
        let mut vram_meta_targets: Vec<(WeightId, usize)> = Vec::new();
        let mut vram_payload_targets: Vec<(WeightId, usize)> = Vec::new();
        let mut host_targets: Vec<(WeightId, usize)> = Vec::new();

        for og in &setup.ordered_groups {
            for (eid, &wid) in og.weights.iter().enumerate() {
                let flat = og.offset + eid;
                match plan.initial_item_slot[flat] {
                    Ok(sid) => {
                        let meta_off = sid.checked_mul(setup.stride).ok_or_else(|| {
                            LoaderError::InvalidArgument("vram slot offset overflow".into())
                        })?;
                        vram_meta_targets.push((wid, meta_off));
                        let chunk_off = if has_payload {
                            let pwid = og.payload_weights.as_ref().unwrap()[eid];
                            let off = state.vram_slot_chunk_offset[sid];
                            vram_payload_targets.push((pwid, off));
                            off
                        } else {
                            0
                        };
                        state.set_vram(flat, sid, chunk_off, &meta, max_slots, n_off);
                    }
                    Err(hsid) => {
                        let meta_off = hsid.checked_mul(setup.stride).ok_or_else(|| {
                            LoaderError::InvalidArgument("host slot offset overflow".into())
                        })?;
                        host_targets.push((wid, meta_off));
                        let chunk_off = if has_payload {
                            let pwid = og.payload_weights.as_ref().unwrap()[eid];
                            let off = state.host_slot_chunk_offset[hsid];
                            let pay_off =
                                plan.host_payload_offset.checked_add(off).ok_or_else(|| {
                                    LoaderError::InvalidArgument(
                                        "host payload offset overflow".into(),
                                    )
                                })?;
                            host_targets.push((pwid, pay_off));
                            off
                        } else {
                            0
                        };
                        state.set_host(flat, hsid, chunk_off, &meta, host_slots, n_off);
                    }
                }
            }
        }

        // Declare `host_buf` / `host_lease` BEFORE `sync_guard` so reverse-order Rust drop
        // guarantees `sync_guard` drains `copy_stream` before any `MappedHostBuffer` unregisters
        // or frees on `Err` or panic unwind.
        let mut host_buf: Option<Arc<MappedHostBuffer>> = None;
        let mut host_lease: Option<Arc<MappedHostLease>> = None;
        let mut last_ticket = 0u64;
        let mut sync_guard = crate::host_store::StreamSyncGuard {
            tickets: &self.tickets,
            stream: copy_stream,
            armed: false,
        };

        if !vram_meta_targets.is_empty() {
            // SAFETY: `slab_ptr` holds `vram_meta_bytes` writable bytes on the bound
            // device; `sync_guard` syncs `copy_stream` on `Err`/unwind and we `sync_host` below.
            let t = unsafe {
                self.host.transfer_weights_into_gpu_region(
                    slab_ptr,
                    vram_meta_bytes,
                    &vram_meta_targets,
                    copy_stream,
                    &self.tickets,
                )?
            };
            if t != 0 {
                sync_guard.armed = true;
                last_ticket = last_ticket.max(t);
            }
        }
        if !vram_payload_targets.is_empty() {
            // SAFETY: `vram_payload_ptr` holds `plan.vram_payload_bytes` writable bytes
            // on the bound device; `sync_guard` syncs `copy_stream` on `Err`/unwind.
            let tp = unsafe {
                self.host.transfer_weights_into_gpu_region(
                    vram_payload_ptr,
                    plan.vram_payload_bytes,
                    &vram_payload_targets,
                    copy_stream,
                    &self.tickets,
                )?
            };
            if tp != 0 {
                sync_guard.armed = true;
                last_ticket = last_ticket.max(tp);
            }
        }
        if host_slots > 0 {
            let rt = self.tickets.runtime();
            let host_bytes = plan.total_mapped_host_bytes;
            // Reserve against `HostStore`'s pinned budget (evicting/unmapping idle Tier 2a
            // slabs first) and allocate plain OS RAM (0ms anonymous mmap + 2 MiB THP hint
            // on Linux; VirtualAlloc on Windows), populate in parallel via `IoPool` so page
            // faults hide behind NVMe I/O and `O_DIRECT` writes straight into the region,
            // then pin/map once with `HostRegister(PORTABLE | MAPPED)`.
            let mut region = self.host.allocate_mapped_region(host_bytes)?;
            if !host_targets.is_empty() {
                let dst = &mut region.as_mut_slice()[..host_bytes];
                self.host.populate_weights_into_slice(dst, &host_targets)?;
            }
            {
                let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
                region.register_mapped(Arc::clone(rt))?;
            }
            let hb = Arc::new(MappedHostBuffer::from_registered_region(
                region, host_bytes,
            )?);
            let lease = Arc::new(hb.lease(None)?);
            host_buf = Some(hb);
            host_lease = Some(lease);
        }
        let map_ticket = self.upload_maps_and_offsets(
            gpu_vram_maps_ptr,
            gpu_host_maps_ptr,
            gpu_vram_offsets_ptr,
            gpu_host_offsets_ptr,
            &state,
            copy_stream,
            &mut sync_guard.armed,
        )?;
        last_ticket = last_ticket.max(map_ticket);
        if last_ticket != 0 {
            self.tickets.sync_host(last_ticket)?;
        }
        sync_guard.armed = false;

        let mut g = self.inner.lock();
        g.slab_ptr = slab_ptr;
        g.max_slots = max_slots;
        g.scratch_ptr = scratch_ptr;
        g.scratch_slots = scratch_slots;
        g.host_slab = host_lease;
        g.host_slots = host_slots;
        g.vram_payload_ptr = vram_payload_ptr;
        g.vram_payload_bytes = plan.vram_payload_bytes;
        g.scratch_payload_ptr = scratch_payload_ptr;
        g.host_payload_offset = plan.host_payload_offset;
        g.host_payload_bytes = plan.host_payload_bytes;
        g.gpu_vram_offsets_ptr = gpu_vram_offsets_ptr;
        g.gpu_host_offsets_ptr = gpu_host_offsets_ptr;
        g.gpu_scratch_offsets_ptr = gpu_scratch_offsets_ptr;
        g.gpu_vram_maps_ptr = gpu_vram_maps_ptr;
        g.gpu_host_maps_ptr = gpu_host_maps_ptr;
        g.gpu_hit_counts_ptr = gpu_hit_counts_ptr;
        g.meta = meta;
        g.state = state;
        g.slot_pinned = vec![false; max_slots];
        g.ewma.fill(0.0);
        g.last_access_step.fill(0);
        g.access_step = 0;
        g.scratch_reader_ticket = vec![0; scratch_slots];
        g.scratch_active = vec![false; scratch_slots];
        Ok(host_buf)
    }

    /// Release all GPU slabs, mapped host lease, and poisoned state at a step
    /// boundary while keeping registered item records intact.
    pub fn unload(&self, quiesce_streams: &[StreamHandle]) -> Result<()> {
        let was_poisoned = {
            let mut g = self.inner.lock();
            ensure_idle(&g, "unload", true)?;
            if !g.is_loaded() && g.scratch_slots == 0 && !g.poisoned {
                return Ok(());
            }
            let poisoned = g.poisoned;
            g.mutating = true;
            poisoned
        };
        let _mut_guard = MutationGuard { inner: &self.inner };

        self.tickets.sync_all()?;
        let rt = self.tickets.runtime();
        if !quiesce_streams.is_empty() {
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
            for &stream in quiesce_streams {
                rt.stream_synchronize(stream)?;
            }
        }
        if was_poisoned {
            let dev = match self.tickets.device_id() {
                Some(d) => d,
                None => rt.get_device()?,
            };
            rt.device_synchronize(dev)?;
        }

        let old_host_slab = {
            let mut g = self.inner.lock();
            g.slab_ptr = 0;
            g.max_slots = 0;
            g.scratch_ptr = 0;
            g.scratch_slots = 0;
            let old_host_slab = g.host_slab.take();
            g.host_slots = 0;
            g.vram_payload_ptr = 0;
            g.vram_payload_bytes = 0;
            g.scratch_payload_ptr = 0;
            g.host_payload_offset = 0;
            g.host_payload_bytes = 0;
            g.gpu_vram_offsets_ptr = 0;
            g.gpu_host_offsets_ptr = 0;
            g.gpu_scratch_offsets_ptr = 0;
            g.gpu_vram_maps_ptr = 0;
            g.gpu_host_maps_ptr = 0;
            g.gpu_hit_counts_ptr = 0;
            g.meta = Arc::default();
            g.state = PlacementState::empty(g.total_items);
            g.slot_pinned.clear();
            g.ewma.fill(0.0);
            g.last_access_step.fill(0);
            g.access_step = 0;
            g.scratch_reader_ticket.clear();
            g.scratch_active.clear();
            g.poisoned = false;
            old_host_slab
        };
        drop(old_host_slab);
        Ok(())
    }

    /// Enter a zero-overhead CUDA/HIP Graph-safe session (`0` GPU calls or syncs).
    pub fn begin_session(&self) -> Result<()> {
        let mut g = self.inner.lock();
        ensure_ready(&g)?;
        if g.scratch_active.iter().any(|&a| a) {
            return Err(LoaderError::State(
                "cannot enter views() while a scratch wave is active".into(),
            ));
        }
        g.active_sessions = g
            .active_sessions
            .checked_add(1)
            .ok_or_else(|| LoaderError::Capacity("active_sessions overflow".into()))?;
        Ok(())
    }

    /// Exit a session (or VRAM hit wave), stamping **one** completion ticket on
    /// `compute_stream` (skipped while capturing a CUDA/HIP Graph).
    ///
    /// Always releases the session lock; if stamping fails, poisons the pool
    /// until `unload()` drains the device so another stream cannot mutate slabs
    /// while `compute_stream` is still reading them.
    pub fn end_session(&self, compute_stream: StreamHandle) -> Result<u64> {
        let rt = self.tickets.runtime();
        let stamp_res: Result<u64> = (|| {
            let capturing = {
                let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
                rt.is_stream_capturing(compute_stream)?
            };
            if capturing {
                Ok(0)
            } else {
                self.tickets.stamp(compute_stream)
            }
        })();
        let mut g = self.inner.lock();
        if stamp_res.is_err() {
            g.poisoned = true;
        }
        g.active_sessions = g.active_sessions.saturating_sub(1);
        stamp_res
    }

    /// Step-boundary adaptive promotion: reads flat GPU `hit_counts` in 1 D2H,
    /// updates exact per-item EWMA (`0.9 * ewma + hits`), pipelines same-class
    /// D2H/H2D swaps through each class's spare mapped-host slot (0 CPU memcpys,
    /// 1 final sync), and uploads updated flat GPU slot maps/offsets + zeroes `hit_counts`.
    ///
    /// If any DMA or sync fails after VRAM mutation begins, poisons the pool
    /// until `unload()` so stale GPU slot maps can never execute silently.
    pub fn promote(
        &self,
        max_promotions: usize,
        copy_stream: StreamHandle,
        compute_stream: StreamHandle,
    ) -> Result<usize> {
        struct PromoteCtx {
            stride: usize,
            total: usize,
            slab_ptr: usize,
            host_lease: Arc<MappedHostLease>,
            host_base: usize,
            vram_payload_ptr: usize,
            host_payload_base: usize,
            vram_maps_ptr: usize,
            host_maps_ptr: usize,
            vram_offsets_ptr: usize,
            host_offsets_ptr: usize,
            hit_counts_ptr: usize,
            has_payload: bool,
            can_swap: bool,
        }

        let ctx = {
            let mut g = self.inner.lock();
            ensure_idle(&g, "promote", false)?;
            if !g.is_loaded() {
                return Err(LoaderError::State(
                    "SlabPool is not loaded; call load() first".into(),
                ));
            }
            let Some(hl) = g.host_slab.as_ref().map(Arc::clone) else {
                return Ok(0);
            };
            if g.max_slots == 0
                || g.gpu_hit_counts_ptr == 0
                || !g.state.spare_host_slot.iter().any(Option::is_some)
            {
                return Ok(0);
            }
            let h_base = hl.host_ptr();
            if h_base == 0 {
                return Err(LoaderError::State("mapped host slab is closed".into()));
            }
            g.mutating = true;
            PromoteCtx {
                stride: g.record_stride,
                total: g.total_items,
                slab_ptr: g.slab_ptr,
                host_lease: hl,
                host_base: h_base,
                vram_payload_ptr: g.vram_payload_ptr,
                host_payload_base: h_base + g.host_payload_offset,
                vram_maps_ptr: g.gpu_vram_maps_ptr,
                host_maps_ptr: g.gpu_host_maps_ptr,
                vram_offsets_ptr: g.gpu_vram_offsets_ptr,
                host_offsets_ptr: g.gpu_host_offsets_ptr,
                hit_counts_ptr: g.gpu_hit_counts_ptr,
                has_payload: g.has_payload(),
                can_swap: max_promotions > 0,
            }
        };
        let _mut_guard = MutationGuard { inner: &self.inner };
        let _host_keepalive = ctx.host_lease;

        let rt = self.tickets.runtime();
        self.tickets.sync_all()?;
        {
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
            rt.stream_synchronize(compute_stream)?;
            rt.stream_synchronize(copy_stream)?;
        }

        // 1. Single coalesced D2H read of flat `int32[total]` hit_counts.
        let mut host_counts = vec![0i32; ctx.total];
        {
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
            let d2h_res: Result<()> = (|| {
                // SAFETY: Streams/tickets were synchronized above, `hit_counts_ptr` is a valid
                // `int32[total]` GPU buffer, and we sync `copy_stream` before `host_counts` drops.
                unsafe {
                    rt.memcpy_d2h_async(
                        host_counts.as_mut_ptr().cast::<u8>(),
                        ctx.hit_counts_ptr,
                        ctx.total * std::mem::size_of::<i32>(),
                        copy_stream,
                    )?;
                }
                rt.stream_synchronize(copy_stream)
            })();
            if let Err(err) = d2h_res {
                let _ = rt.stream_synchronize(copy_stream);
                return Err(err);
            }
        }

        // 2. Exact EWMA update + same-class swap plan (pure CPU).
        struct PlannedSwap {
            cand_hsid: usize,
            victim_vsid: usize,
            victim_dest_hsid: usize,
            vram_payload_off: usize,
            cand_payload_off: usize,
            dest_payload_off: usize,
            victim_payload_bytes: usize,
            cand_payload_bytes: usize,
        }

        let (swaps, next_state, any_nonzero, add_hits, add_misses) = {
            let mut g = self.inner.lock();
            let any_nz = host_counts.iter().any(|&c| c > 0);
            let mut cold_candidates: Vec<(usize, f32, i32)> = Vec::new();
            let (mut add_hits, mut add_misses) = (0u64, 0u64);

            g.access_step = g.access_step.saturating_add(1);
            let step = g.access_step;
            for (flat, &raw) in host_counts.iter().enumerate() {
                let decayed = EWMA_DECAY * g.ewma[flat];
                let base = if decayed < EWMA_FLUSH_EPS {
                    0.0
                } else {
                    decayed
                };
                let cnt = raw.max(0) as f32;
                g.ewma[flat] = base + cnt;
                if raw > 0 {
                    g.last_access_step[flat] = step;
                    if g.state.vram_slot_map[flat] >= 0 {
                        add_hits += raw as u64;
                    } else {
                        add_misses += raw as u64;
                        if g.state.host_slot_map[flat] >= 0 {
                            cold_candidates.push((flat, g.ewma[flat], raw));
                        }
                    }
                }
            }

            let mut swaps = Vec::new();
            let mut next = g.state.clone();
            let (n_off, max_s, host_s) = (g.num_offset_tables, g.max_slots, g.host_slots);

            if ctx.can_swap && !cold_candidates.is_empty() {
                cold_candidates.sort_by(|a, b| {
                    b.1.total_cmp(&a.1)
                        .then_with(|| b.2.cmp(&a.2))
                        .then_with(|| a.0.cmp(&b.0))
                });
                let mut excluded_vram: HashSet<usize> = HashSet::new();
                for (cand_flat, cand_ewma, _) in cold_candidates {
                    if swaps.len() >= max_promotions {
                        break;
                    }
                    let cand_hsid = next.host_slot_map[cand_flat];
                    if cand_hsid < 0 {
                        continue;
                    }
                    let cid = g.meta.item_class[cand_flat];
                    let Some(victim_dest_hsid) = next.spare_host_slot[cid] else {
                        continue;
                    };
                    let Some((victim_vsid, victim_flat)) =
                        pick_ewma_victim(&g, cid, &excluded_vram)
                    else {
                        continue;
                    };
                    if cand_ewma <= g.ewma[victim_flat] {
                        continue;
                    }
                    let cand_hsid = cand_hsid as usize;
                    excluded_vram.insert(victim_vsid);
                    next.spare_host_slot[cid] = Some(cand_hsid);

                    let (vo, co, doff, v_pbytes, c_pbytes) = if ctx.has_payload {
                        (
                            g.state.vram_slot_chunk_offset[victim_vsid],
                            g.state.host_slot_chunk_offset[cand_hsid],
                            g.state.host_slot_chunk_offset[victim_dest_hsid],
                            g.meta.item_payload_bytes[victim_flat],
                            g.meta.item_payload_bytes[cand_flat],
                        )
                    } else {
                        (0, 0, 0, 0, 0)
                    };
                    next.set_vram(cand_flat, victim_vsid, vo, &g.meta, max_s, n_off);
                    next.set_host(victim_flat, victim_dest_hsid, doff, &g.meta, host_s, n_off);

                    swaps.push(PlannedSwap {
                        cand_hsid,
                        victim_vsid,
                        victim_dest_hsid,
                        vram_payload_off: vo,
                        cand_payload_off: co,
                        dest_payload_off: doff,
                        victim_payload_bytes: v_pbytes,
                        cand_payload_bytes: c_pbytes,
                    });
                }
            }
            (swaps, next, any_nz, add_hits, add_misses)
        };

        if swaps.is_empty() && !any_nonzero {
            return Ok(0);
        }

        // 3. Single async pipeline on `copy_stream`: D2H victim -> spare, H2D cand -> VRAM,
        // upload flat GPU slot maps + offset tables, zero flat `hit_counts`, and sync ONCE.
        let mut any_dma = false;
        let mut vram_mutated = false;
        let zeros = if any_nonzero {
            vec![0i32; ctx.total]
        } else {
            Vec::new()
        };

        let pipe_res: Result<()> = (|| {
            {
                let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
                for sw in &swaps {
                    let vram_addr = ctx.slab_ptr + sw.victim_vsid * ctx.stride;
                    let dest_addr = ctx.host_base + sw.victim_dest_hsid * ctx.stride;
                    let cand_addr = ctx.host_base + sw.cand_hsid * ctx.stride;
                    any_dma = true;
                    // SAFETY: Streams are quiesced, `_host_keepalive` pins `host_base`,
                    // `victim_dest_hsid` is free on `copy_stream` (ordered strictly after any
                    // prior swap's H2D reading that slot), and `stride` fits within both slabs.
                    unsafe {
                        rt.memcpy_d2h_async(
                            dest_addr as *mut u8,
                            vram_addr,
                            ctx.stride,
                            copy_stream,
                        )?;
                    }
                    if ctx.has_payload {
                        // SAFETY: Same size-class chunk bounds verified by `ArenaPlan`.
                        unsafe {
                            rt.memcpy_d2h_async(
                                (ctx.host_payload_base + sw.dest_payload_off) as *mut u8,
                                ctx.vram_payload_ptr + sw.vram_payload_off,
                                sw.victim_payload_bytes,
                                copy_stream,
                            )?;
                        }
                    }
                    vram_mutated = true;
                    // SAFETY: Same FIFO `copy_stream` guarantees D2H above finishes reading
                    // `vram_addr` before H2D overwrites it from pinned `cand_addr`.
                    unsafe {
                        rt.memcpy_h2d_async(
                            vram_addr,
                            cand_addr as *const u8,
                            ctx.stride,
                            copy_stream,
                        )?;
                    }
                    if ctx.has_payload {
                        // SAFETY: FIFO `copy_stream` guarantees victim payload D2H completed first.
                        unsafe {
                            rt.memcpy_h2d_async(
                                ctx.vram_payload_ptr + sw.vram_payload_off,
                                (ctx.host_payload_base + sw.cand_payload_off) as *const u8,
                                sw.cand_payload_bytes,
                                copy_stream,
                            )?;
                        }
                    }
                }
            }

            if !swaps.is_empty() {
                self.upload_maps_and_offsets(
                    ctx.vram_maps_ptr,
                    ctx.host_maps_ptr,
                    if ctx.has_payload {
                        ctx.vram_offsets_ptr
                    } else {
                        0
                    },
                    if ctx.has_payload {
                        ctx.host_offsets_ptr
                    } else {
                        0
                    },
                    &next_state,
                    copy_stream,
                    &mut any_dma,
                )?;
            }
            if any_nonzero {
                any_dma = true;
                // SAFETY: `hit_counts_ptr` is a valid `int32[total]` GPU buffer.
                unsafe {
                    self.host.copy_slice_to_gpu(
                        i32_slice_as_bytes(&zeros),
                        ctx.hit_counts_ptr,
                        copy_stream,
                        &self.tickets,
                    )?;
                }
            }
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
            rt.stream_synchronize(copy_stream)
        })();

        if let Err(err) = pipe_res {
            self.finish_dma_error(copy_stream, any_dma, vram_mutated);
            return Err(err);
        }

        // 4. Atomic metadata commit after GPU + host slabs and GPU slot maps/offsets are synced.
        let promoted = swaps.len();
        let mut g = self.inner.lock();
        g.hits += add_hits;
        g.misses += add_misses;
        if promoted > 0 {
            g.state = next_state;
            g.evictions += promoted as u64;
            g.promotions += promoted as u64;
        }
        Ok(promoted)
    }

    /// Turn-pause cross-class page rebalance: flips up to `max_pages` uniform physical
    /// VRAM pages from colder size classes to hotter size classes in place, with **zero
    /// GPU reallocation and zero CUDA/HIP Graph recapture**.
    ///
    /// Fast-paths with **0 GPU calls and 0 stream syncs** when no page flip beats
    /// `min_gain_ratio`. Poisons the pool if any DMA or sync fails after VRAM mutation.
    pub fn rebalance(
        &self,
        max_pages: usize,
        min_gain_ratio: f32,
        copy_stream: StreamHandle,
        compute_stream: StreamHandle,
    ) -> Result<usize> {
        if !min_gain_ratio.is_finite() || min_gain_ratio < 1.0 {
            return Err(LoaderError::InvalidArgument(format!(
                "min_gain_ratio must be finite and >= 1.0 (got {min_gain_ratio})"
            )));
        }

        struct RebalancePtrs {
            stride: usize,
            max_slots: usize,
            host_slots: usize,
            n_off: usize,
            slab_ptr: usize,
            host_lease: Arc<MappedHostLease>,
            host_base: usize,
            vram_payload_ptr: usize,
            host_payload_base: usize,
            vram_maps_ptr: usize,
            host_maps_ptr: usize,
            vram_offsets_ptr: usize,
            host_offsets_ptr: usize,
            meta: Arc<ArenaMeta>,
        }

        let (p, mut st, first_move) = {
            let mut g = self.inner.lock();
            ensure_idle(&g, "rebalance", false)?;
            if !g.is_loaded() {
                return Err(LoaderError::State(
                    "SlabPool is not loaded; call load() first".into(),
                ));
            }
            if max_pages == 0
                || !g.has_payload()
                || g.meta.page_bytes == 0
                || g.meta.num_classes < 2
            {
                return Ok(0);
            }
            let Some(hl) = g.host_slab.as_ref().map(Arc::clone) else {
                return Ok(0);
            };
            if g.state.spare_host_page.is_none() {
                return Ok(0);
            }
            let h_base = hl.host_ptr();
            if h_base == 0 {
                return Err(LoaderError::State("mapped host slab is closed".into()));
            }
            // Zero-sync fast path when no cross-class flip beats `min_gain_ratio`.
            let Some(first_move) = pick_rebalance_move(
                &g.state,
                &g.meta,
                &g.ewma,
                &g.last_access_step,
                &g.slot_pinned,
                min_gain_ratio,
            ) else {
                return Ok(0);
            };
            g.mutating = true;
            let ptrs = RebalancePtrs {
                stride: g.record_stride,
                max_slots: g.max_slots,
                host_slots: g.host_slots,
                n_off: g.num_offset_tables,
                slab_ptr: g.slab_ptr,
                host_lease: hl,
                host_base: h_base,
                vram_payload_ptr: g.vram_payload_ptr,
                host_payload_base: h_base + g.host_payload_offset,
                vram_maps_ptr: g.gpu_vram_maps_ptr,
                host_maps_ptr: g.gpu_host_maps_ptr,
                vram_offsets_ptr: g.gpu_vram_offsets_ptr,
                host_offsets_ptr: g.gpu_host_offsets_ptr,
                meta: Arc::clone(&g.meta),
            };
            (ptrs, g.state.clone(), first_move)
        };
        let _mut_guard = MutationGuard { inner: &self.inner };
        let _host_keepalive = p.host_lease;

        let rt = self.tickets.runtime();
        self.tickets.sync_all()?;
        {
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
            rt.stream_synchronize(compute_stream)?;
            rt.stream_synchronize(copy_stream)?;
        }

        let mut any_dma = false;
        let mut vram_mutated = false;
        let mut flipped = 0usize;
        let mut next_move = Some(first_move);

        let reb_res: Result<()> = (|| {
            while flipped < max_pages {
                let Some(mv) = next_move.take().or_else(|| {
                    let g = self.inner.lock();
                    pick_rebalance_move(
                        &st,
                        &p.meta,
                        &g.ewma,
                        &g.last_access_step,
                        &g.slot_pinned,
                        min_gain_ratio,
                    )
                }) else {
                    break;
                };

                let donor_vp = &st.vram_pages[mv.donor_vp_idx];
                let (donor_cid, vpage_off) = (donor_vp.class_id, donor_vp.offset);
                let donor_vsids = donor_vp.slots.clone();
                let (d, r) = (donor_vsids.len(), mv.receiver_flats.len());
                let (donor_cb, receiver_cb) = (
                    p.meta.class_chunks[donor_cid],
                    p.meta.class_chunks[mv.receiver_cid],
                );
                let spare_off = st.spare_host_page.ok_or_else(|| {
                    LoaderError::State("rebalance: missing spare_host_page".into())
                })?;

                let mut free_host = st.free_host_slots(p.host_slots);
                if free_host.len() < d {
                    return Err(LoaderError::State(
                        "rebalance: insufficient host slots".into(),
                    ));
                }
                let donor_hsids: Vec<usize> = (0..d).map(|_| free_host.pop().unwrap()).collect();
                let donor_flats: Vec<usize> = donor_vsids
                    .iter()
                    .map(|&s| {
                        st.slot_item[s].ok_or_else(|| {
                            LoaderError::State("rebalance: empty VramPage slot".into())
                        })
                    })
                    .collect::<Result<_>>()?;

                // Step A: D2H donor's `d` items into `spare_off` (VRAM still untouched).
                {
                    let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
                    for (j, (&vsid, (&d_flat, &hsid))) in donor_vsids
                        .iter()
                        .zip(donor_flats.iter().zip(&donor_hsids))
                        .enumerate()
                    {
                        any_dma = true;
                        // SAFETY: Streams are quiesced, `_host_keepalive` pins `host_base`,
                        // `hsid` is unused, and `spare_off + j * donor_cb` is disjoint & in-bounds.
                        unsafe {
                            rt.memcpy_d2h_async(
                                (p.host_base + hsid * p.stride) as *mut u8,
                                p.slab_ptr + vsid * p.stride,
                                p.stride,
                                copy_stream,
                            )?;
                            rt.memcpy_d2h_async(
                                (p.host_payload_base + spare_off + j * donor_cb) as *mut u8,
                                p.vram_payload_ptr + st.vram_slot_chunk_offset[vsid],
                                p.meta.item_payload_bytes[d_flat],
                                copy_stream,
                            )?;
                        }
                    }
                }

                // Assign `r` VRAM meta-slots (reuse `donor_vsids`, plus free VRAM headroom if `r > d`).
                let mut free_vram = st.free_vram_slots(p.max_slots);
                if r > d && free_vram.len() < r - d {
                    return Err(LoaderError::State(
                        "rebalance: insufficient VRAM slots".into(),
                    ));
                }
                let (rec_vsids, freed_vsids) = if r <= d {
                    (donor_vsids[..r].to_vec(), donor_vsids[r..].to_vec())
                } else {
                    let mut v = donor_vsids;
                    v.extend((0..r - d).map(|_| free_vram.pop().unwrap()));
                    (v, Vec::new())
                };
                let rec_old_hsids: Vec<usize> = mv
                    .receiver_flats
                    .iter()
                    .map(|&f| {
                        let hs = st.host_slot_map[f];
                        (hs >= 0).then_some(hs as usize).ok_or_else(|| {
                            LoaderError::State("rebalance: receiver not on host".into())
                        })
                    })
                    .collect::<Result<_>>()?;

                // Step B: H2D receiver's `r` items into `vpage_off` + sync `copy_stream`.
                {
                    let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
                    vram_mutated = true;
                    for (j, ((&r_flat, &old_hsid), &vsid)) in mv
                        .receiver_flats
                        .iter()
                        .zip(&rec_old_hsids)
                        .zip(&rec_vsids)
                        .enumerate()
                    {
                        any_dma = true;
                        // SAFETY: FIFO `copy_stream` orders H2D strictly after Step A's D2H;
                        // `_host_keepalive` pins `host_base`.
                        unsafe {
                            rt.memcpy_h2d_async(
                                p.slab_ptr + vsid * p.stride,
                                (p.host_base + old_hsid * p.stride) as *const u8,
                                p.stride,
                                copy_stream,
                            )?;
                            rt.memcpy_h2d_async(
                                p.vram_payload_ptr + vpage_off + j * receiver_cb,
                                (p.host_payload_base + st.host_slot_chunk_offset[old_hsid])
                                    as *const u8,
                                p.meta.item_payload_bytes[r_flat],
                                copy_stream,
                            )?;
                        }
                    }
                    rt.stream_synchronize(copy_stream)?;
                }

                // Step C: Update placement maps/offsets, swap page ownership, evacuate 1 receiver HostPage.
                for (j, (&d_flat, &hsid)) in donor_flats.iter().zip(&donor_hsids).enumerate() {
                    st.set_host(
                        d_flat,
                        hsid,
                        spare_off + j * donor_cb,
                        &p.meta,
                        p.host_slots,
                        p.n_off,
                    );
                }
                for &vsid in &freed_vsids {
                    st.clear_vram(vsid, p.max_slots, p.n_off);
                }
                for (j, ((&r_flat, &old_hsid), &vsid)) in mv
                    .receiver_flats
                    .iter()
                    .zip(&rec_old_hsids)
                    .zip(&rec_vsids)
                    .enumerate()
                {
                    st.set_vram(
                        r_flat,
                        vsid,
                        vpage_off + j * receiver_cb,
                        &p.meta,
                        p.max_slots,
                        p.n_off,
                    );
                    st.clear_host(old_hsid, p.host_slots, p.n_off);
                }
                st.host_pages.push(HostPage {
                    offset: spare_off,
                    class_id: donor_cid,
                });
                st.vram_pages[mv.donor_vp_idx] = VramPage {
                    offset: vpage_off,
                    class_id: mv.receiver_cid,
                    slots: rec_vsids,
                };
                st.spare_host_page = Some(st.evacuate_host_page(
                    mv.receiver_cid,
                    &p.meta,
                    p.host_slots,
                    p.n_off,
                    p.host_payload_base,
                )?);
                flipped += 1;
            }

            if flipped > 0 {
                self.upload_maps_and_offsets(
                    p.vram_maps_ptr,
                    p.host_maps_ptr,
                    p.vram_offsets_ptr,
                    p.host_offsets_ptr,
                    &st,
                    copy_stream,
                    &mut any_dma,
                )?;
                let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
                rt.stream_synchronize(copy_stream)?;
            }
            Ok(())
        })();

        if let Err(err) = reb_res {
            self.finish_dma_error(copy_stream, any_dma, vram_mutated);
            return Err(err);
        }

        if flipped > 0 {
            let mut g = self.inner.lock();
            g.state = st;
            g.rebalances += flipped as u64;
        }
        Ok(flipped)
    }

    fn finish_dma_error(&self, copy_stream: StreamHandle, any_dma: bool, vram_mutated: bool) {
        if any_dma {
            let rt = self.tickets.runtime();
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id()).ok();
            let _ = rt.stream_synchronize(copy_stream);
        }
        if vram_mutated {
            self.inner.lock().poisoned = true;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_maps_and_offsets(
        &self,
        vram_maps_ptr: usize,
        host_maps_ptr: usize,
        vram_offsets_ptr: usize,
        host_offsets_ptr: usize,
        st: &PlacementState,
        copy_stream: StreamHandle,
        any_dma: &mut bool,
    ) -> Result<u64> {
        let mut last_ticket = 0u64;
        for (ptr, bytes) in [
            (vram_maps_ptr, i32_slice_as_bytes(&st.vram_slot_map)),
            (host_maps_ptr, i32_slice_as_bytes(&st.host_slot_map)),
            (vram_offsets_ptr, i64_slice_as_bytes(&st.vram_slot_offsets)),
            (host_offsets_ptr, i64_slice_as_bytes(&st.host_slot_offsets)),
        ] {
            if ptr != 0 && !bytes.is_empty() {
                *any_dma = true;
                // SAFETY: Caller-owned GPU map/offset buffers sized to match planned slice lengths.
                last_ticket = last_ticket.max(unsafe {
                    self.host
                        .copy_slice_to_gpu(bytes, ptr, copy_stream, &self.tickets)?
                });
            }
        }
        Ok(last_ticket)
    }

    /// Pure-CPU marginal EWMA gain per MiB of adding one marginal VRAM unit to this pool
    /// (`0.0` if unloaded, untracked non-hybrid `AllVram`/`ZeroVram`, or no cold items exist).
    #[must_use]
    pub fn marginal_gain_per_mb(&self) -> f64 {
        let g = self.inner.lock();
        if !g.is_loaded() || g.gpu_hit_counts_ptr == 0 {
            return 0.0;
        }
        if g.has_payload() && g.meta.page_bytes > 0 {
            return top_cold_by_class(
                &g.state.host_slot_map,
                &g.meta,
                &g.ewma,
                &g.last_access_step,
            )
            .into_iter()
            .enumerate()
            .filter(|(_, (_, top))| !top.is_empty())
            .map(|(c, (gain, _))| gain / page_unit_mb(&g, c))
            .fold(0.0f64, f64::max);
        }
        let unit_mb = g.record_stride as f64 / BYTES_PER_MB;
        g.state
            .host_slot_map
            .iter()
            .enumerate()
            .filter(|&(_, &hs)| hs >= 0)
            .map(|(flat, _)| g.ewma[flat] as f64 / unit_mb)
            .fold(0.0f64, f64::max)
    }

    /// Pure-CPU marginal EWMA loss per MiB of reclaiming one marginal unpinned VRAM unit
    /// from this pool (`f64::INFINITY` if unloaded, untracked non-hybrid `AllVram`/`ZeroVram`,
    /// or all VRAM units are pinned).
    #[must_use]
    pub fn marginal_loss_per_mb(&self) -> f64 {
        let g = self.inner.lock();
        if !g.is_loaded() || g.gpu_hit_counts_ptr == 0 {
            return f64::INFINITY;
        }
        if g.has_payload() && g.meta.page_bytes > 0 {
            return g
                .state
                .vram_pages
                .iter()
                .filter_map(|vp| {
                    page_ewma(vp, &g.state.slot_item, &g.slot_pinned, &g.ewma)
                        .map(|loss| loss / page_unit_mb(&g, vp.class_id))
                })
                .fold(f64::INFINITY, f64::min);
        }
        let unit_mb = g.record_stride as f64 / BYTES_PER_MB;
        g.state
            .slot_item
            .iter()
            .enumerate()
            .filter(|&(vsid, _)| !g.slot_pinned[vsid])
            .filter_map(|(_, slot)| *slot)
            .map(|flat| g.ewma[flat] as f64 / unit_mb)
            .fold(f64::INFINITY, f64::min)
    }

    /// Partition `active_item_ids` into immediately executable VRAM hits and
    /// remaining non-VRAM items (prefill `waves()` entry point).
    ///
    /// When `pairs` is non-empty, acquires a session lock that the caller must
    /// release via [`SlabPool::end_session`] after launching the hit wave.
    pub fn acquire_vram_hits(
        &self,
        group_id: u32,
        active_item_ids: &[u32],
    ) -> Result<SlabWaveResult> {
        let mut g = self.inner.lock();
        ensure_ready(&g)?;
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        let off = gr.offset;
        let num_e = gr.num_items;

        let mut pairs = Vec::new();
        let mut remaining = Vec::new();
        let mut seen = HashSet::new();
        for &eid in active_item_ids {
            if (eid as usize) >= num_e || !seen.insert(eid) {
                continue;
            }
            let sid = g.state.vram_slot_map[off + eid as usize];
            if sid >= 0 {
                pairs.push((eid, sid as u32));
            } else {
                remaining.push(eid);
            }
        }
        if !pairs.is_empty() {
            g.active_sessions = g
                .active_sessions
                .checked_add(1)
                .ok_or_else(|| LoaderError::Capacity("active_sessions overflow".into()))?;
        }
        Ok(SlabWaveResult { pairs, remaining })
    }

    /// Stage non-VRAM items into the prefill scratch slab (direct pinned-host
    /// DMA from `host_slab` with 0 disk reads; never evicts decode VRAM).
    pub fn stage_scratch(
        &self,
        group_id: u32,
        item_ids: &[u32],
        copy_stream: StreamHandle,
        compute_stream: StreamHandle,
    ) -> Result<SlabWaveResult> {
        struct StagedItem {
            eid: u32,
            ss: usize,
            host_sid: usize,
            payload_bytes: usize,
            host_payload_off: usize,
            sub_offsets: Vec<usize>,
            prev_reader: u64,
        }

        struct ScratchCtx {
            staged: Vec<StagedItem>,
            remaining: Vec<u32>,
            scratch_ptr: usize,
            scratch_slots: usize,
            stride: usize,
            scratch_payload_ptr: usize,
            max_chunk_bytes: usize,
            host_payload_offset: usize,
            gpu_scratch_offsets_ptr: usize,
            num_offset_tables: usize,
            host_lease: Arc<MappedHostLease>,
        }

        let sctx = {
            let mut g = self.inner.lock();
            ensure_ready(&g)?;
            if g.scratch_slots == 0 || g.scratch_ptr == 0 {
                return Err(LoaderError::Capacity(
                    "prefill scratch waves require scratch_slots > 0".into(),
                ));
            }
            let host_lease = g.host_slab.as_ref().map(Arc::clone).ok_or_else(|| {
                LoaderError::State("stage_scratch requires a loaded mapped host slab".into())
            })?;
            let gr = g.groups.get(&group_id).ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown group_id {group_id}"))
            })?;
            let (off, num_e) = (gr.offset, gr.num_items);
            let has_payload = g.has_payload();
            let n_off = g.num_offset_tables;

            let mut staged = Vec::new();
            let mut remaining = Vec::new();
            let mut seen = HashSet::new();
            let mut valid_eids = Vec::new();
            for &eid in item_ids {
                if (eid as usize) >= num_e || !seen.insert(eid) {
                    continue;
                }
                if g.state.host_slot_map[off + eid as usize] < 0 {
                    return Err(LoaderError::State(format!(
                        "item ({group_id}, {eid}) is not mapped in host_slab"
                    )));
                }
                valid_eids.push(eid);
            }
            for eid in valid_eids {
                let Some(ss) = (0..g.scratch_slots).find(|&s| !g.scratch_active[s]) else {
                    remaining.push(eid);
                    continue;
                };
                g.scratch_active[ss] = true;
                let flat = off + eid as usize;
                let host_sid = g.state.host_slot_map[flat] as usize;
                let (pbytes, hpoff, subs) = if has_payload {
                    (
                        g.item_payload_bytes[flat],
                        g.state.host_slot_chunk_offset[host_sid],
                        g.item_sub_offsets[flat * n_off..(flat + 1) * n_off].to_vec(),
                    )
                } else {
                    (0, 0, Vec::new())
                };
                staged.push(StagedItem {
                    eid,
                    ss,
                    host_sid,
                    payload_bytes: pbytes,
                    host_payload_off: hpoff,
                    sub_offsets: subs,
                    prev_reader: g.scratch_reader_ticket[ss],
                });
            }
            if !staged.is_empty() {
                g.scratch_waves += 1;
            }
            ScratchCtx {
                staged,
                remaining,
                scratch_ptr: g.scratch_ptr,
                scratch_slots: g.scratch_slots,
                stride: g.record_stride,
                scratch_payload_ptr: g.scratch_payload_ptr,
                max_chunk_bytes: g.meta.max_chunk_bytes,
                host_payload_offset: g.host_payload_offset,
                gpu_scratch_offsets_ptr: g.gpu_scratch_offsets_ptr,
                num_offset_tables: n_off,
                host_lease,
            }
        };

        let mut any_dma = false;
        let copy_res: Result<()> = (|| {
            let host_base = sctx.host_lease.host_ptr();
            let rt = self.tickets.runtime();
            let mut max_t = 0u64;
            for item in &sctx.staged {
                self.tickets.wait_on_stream(copy_stream, item.prev_reader)?;
                {
                    let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
                    any_dma = true;
                    // SAFETY: `host_lease` pins `host_base`, `scratch_active[ss]` blocks concurrent
                    // `promote()`/`unload()`, and both meta & payload slices fit within allocated bounds.
                    unsafe {
                        rt.memcpy_h2d_async(
                            sctx.scratch_ptr + item.ss * sctx.stride,
                            (host_base + item.host_sid * sctx.stride) as *const u8,
                            sctx.stride,
                            copy_stream,
                        )?;
                        if sctx.num_offset_tables > 0 {
                            rt.memcpy_h2d_async(
                                sctx.scratch_payload_ptr + item.ss * sctx.max_chunk_bytes,
                                (host_base + sctx.host_payload_offset + item.host_payload_off)
                                    as *const u8,
                                item.payload_bytes,
                                copy_stream,
                            )?;
                        }
                    }
                }
                max_t = max_t.max(self.tickets.stamp(copy_stream)?);
                // Write per-slot `i64` offsets ONLY for `item.ss` (after waiting on `prev_reader`),
                // keeping concurrent in-flight waves on other scratch slots strictly race-free.
                if sctx.num_offset_tables > 0 {
                    let base = item.ss * sctx.max_chunk_bytes;
                    for (p, &sub) in item.sub_offsets.iter().enumerate() {
                        let off_val = (base + sub) as i64;
                        let off_ptr = sctx.gpu_scratch_offsets_ptr
                            + (p * sctx.scratch_slots + item.ss) * std::mem::size_of::<i64>();
                        // SAFETY: `off_ptr` points to `[p, item.ss]` inside caller's `int64` buffer.
                        let to = unsafe {
                            self.host.copy_slice_to_gpu(
                                &off_val.to_ne_bytes(),
                                off_ptr,
                                copy_stream,
                                &self.tickets,
                            )?
                        };
                        max_t = max_t.max(to);
                    }
                }
            }
            if max_t != 0 {
                self.tickets.wait_on_stream(compute_stream, max_t)?;
            }
            Ok(())
        })();

        if let Err(err) = copy_res {
            if any_dma {
                let rt = self.tickets.runtime();
                let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id()).ok();
                let _ = rt.stream_synchronize(copy_stream);
            }
            let mut g = self.inner.lock();
            for item in &sctx.staged {
                if item.ss < g.scratch_active.len() {
                    g.scratch_active[item.ss] = false;
                }
            }
            return Err(err);
        }

        Ok(SlabWaveResult {
            pairs: sctx
                .staged
                .into_iter()
                .map(|item| (item.eid, item.ss as u32))
                .collect(),
            remaining: sctx.remaining,
        })
    }

    /// Release scratch slots after compute enqueue, stamping 1 completion ticket.
    ///
    /// Always clears `scratch_active`; if stamping fails, poisons the pool until
    /// `unload()` drains the device so scratch slots cannot be overwritten early.
    pub fn release_scratch(&self, slot_ids: &[u32], compute_stream: StreamHandle) -> Result<u64> {
        if slot_ids.is_empty() {
            return Ok(0);
        }
        let stamp_res = self.tickets.stamp(compute_stream);
        let ticket = stamp_res.as_ref().copied().unwrap_or(0);
        let mut g = self.inner.lock();
        for &sid in slot_ids {
            let s = sid as usize;
            if s < g.scratch_slots {
                if ticket != 0 {
                    g.scratch_reader_ticket[s] = ticket;
                }
                g.scratch_active[s] = false;
            }
        }
        if stamp_res.is_err() {
            g.poisoned = true;
        }
        stamp_res
    }

    /// Lock specific VRAM-resident experts so `promote()` never evicts them.
    pub fn pin_items(&self, group_id: u32, item_ids: &[u32]) -> Result<usize> {
        self.set_pin_state(group_id, item_ids, true)
    }

    /// Unlock previously pinned VRAM-resident experts.
    pub fn unpin_items(&self, group_id: u32, item_ids: &[u32]) -> Result<usize> {
        self.set_pin_state(group_id, item_ids, false)
    }

    fn set_pin_state(&self, group_id: u32, item_ids: &[u32], pinned: bool) -> Result<usize> {
        let mut g = self.inner.lock();
        if g.mutating || g.poisoned {
            return Err(LoaderError::State(
                "cannot pin/unpin experts while SlabPool is mutating or poisoned".into(),
            ));
        }
        if !pinned && g.active_sessions > 0 {
            return Err(LoaderError::State(
                "cannot unpin experts while a session or wave is active".into(),
            ));
        }
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        let off = gr.offset;
        let num_e = gr.num_items;
        let sids: Vec<usize> = item_ids
            .iter()
            .filter_map(|&eid| {
                if (eid as usize) >= num_e {
                    return None;
                }
                let s = g.state.vram_slot_map[off + eid as usize];
                (s >= 0).then_some(s as usize)
            })
            .collect();
        let count = sids.len();
        for sid in sids {
            g.slot_pinned[sid] = pinned;
        }
        Ok(count)
    }

    /// Inspect a group's current host-side `item_id -> vram_slot_id` table.
    pub fn vram_slot_map(&self, group_id: u32) -> Result<Vec<i32>> {
        let g = self.inner.lock();
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        Ok(g.state.vram_slot_map[gr.offset..gr.offset + gr.num_items].to_vec())
    }

    /// Inspect a group's current host-side `item_id -> mapped_host_slot_id` table.
    pub fn host_slot_map(&self, group_id: u32) -> Result<Vec<i32>> {
        let g = self.inner.lock();
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        Ok(g.state.host_slot_map[gr.offset..gr.offset + gr.num_items].to_vec())
    }

    /// Returns `true` when no `views()` session, scratch wave, or mutation is active.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        is_pool_idle(&self.inner.lock())
    }

    #[must_use]
    pub fn stats(&self) -> SlabPoolStats {
        let g = self.inner.lock();
        SlabPoolStats {
            max_slots: g.max_slots,
            host_slots: g.host_slots,
            scratch_slots: g.scratch_slots,
            resident_slots: g.state.slot_item.iter().filter(|k| k.is_some()).count(),
            pinned_slots: g.slot_pinned.iter().filter(|&&p| p).count(),
            active_sessions: g.active_sessions,
            poisoned: g.poisoned,
            hits: g.hits,
            misses: g.misses,
            evictions: g.evictions,
            promotions: g.promotions,
            rebalances: g.rebalances,
            scratch_waves: g.scratch_waves,
            vram_payload_bytes: g.vram_payload_bytes,
            host_payload_bytes: g.host_payload_bytes,
            page_bytes: g.meta.page_bytes,
            num_size_classes: g.meta.num_classes,
        }
    }
}

impl Drop for SlabPool {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        if inner.is_loaded() || inner.poisoned {
            let _ = self.tickets.sync_all();
            if inner.poisoned {
                let rt = self.tickets.runtime();
                if let Ok(dev) = self.tickets.device_id().map_or_else(|| rt.get_device(), Ok) {
                    let _ = rt.device_synchronize(dev);
                }
            }
        }
    }
}

fn ensure_ready(g: &PoolInner) -> Result<()> {
    if g.poisoned {
        return Err(LoaderError::State(
            "SlabPool is poisoned after a failed GPU operation; call unload() and reload".into(),
        ));
    }
    if g.mutating {
        return Err(LoaderError::State(
            "SlabPool is currently mutating; retry after load/promote finishes".into(),
        ));
    }
    if !g.is_loaded() {
        return Err(LoaderError::State(
            "SlabPool is not loaded; call load() first".into(),
        ));
    }
    Ok(())
}

#[inline]
fn is_pool_idle(g: &PoolInner) -> bool {
    g.active_sessions == 0 && !g.mutating && !g.scratch_active.iter().any(|&a| a)
}

fn ensure_idle(g: &PoolInner, op: &str, allow_poisoned: bool) -> Result<()> {
    if !allow_poisoned && g.poisoned {
        return Err(LoaderError::State(
            "SlabPool is poisoned after a failed GPU operation; call unload() and reload".into(),
        ));
    }
    if !is_pool_idle(g) {
        return Err(LoaderError::State(format!(
            "cannot {op} SlabPool while session, wave, or promote is active"
        )));
    }
    Ok(())
}

#[inline]
fn i32_slice_as_bytes(s: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding or invalid bit patterns; `&[u8]` shares `s`'s lifetime.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[inline]
fn i64_slice_as_bytes(s: &[i64]) -> &[u8] {
    // SAFETY: `i64` has no padding or invalid bit patterns; `&[u8]` shares `s`'s lifetime.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[inline]
fn page_unit_mb(g: &PoolInner, cid: usize) -> f64 {
    let off_b = g.num_offset_tables * std::mem::size_of::<i64>();
    let bytes = g.meta.page_bytes + g.meta.class_cpp[cid] * (g.record_stride + off_b);
    bytes as f64 / BYTES_PER_MB
}

fn page_ewma(
    vp: &VramPage,
    slot_item: &[Option<usize>],
    slot_pinned: &[bool],
    ewma: &[f32],
) -> Option<f64> {
    if vp.slots.is_empty() || vp.slots.iter().any(|&s| slot_pinned[s]) {
        return None;
    }
    Some(
        vp.slots
            .iter()
            .filter_map(|&s| slot_item[s])
            .map(|f| ewma[f] as f64)
            .sum(),
    )
}

fn top_cold_by_class(
    host_slot_map: &[i32],
    meta: &ArenaMeta,
    ewma: &[f32],
    last_access_step: &[u64],
) -> Vec<(f64, Vec<usize>)> {
    let mut by_class: Vec<Vec<usize>> = vec![Vec::new(); meta.num_classes];
    for (flat, &hs) in host_slot_map.iter().enumerate() {
        if hs >= 0 {
            by_class[meta.item_class[flat]].push(flat);
        }
    }
    by_class
        .into_iter()
        .enumerate()
        .map(|(c, mut cold)| {
            cold.sort_by(|&a, &b| {
                ewma[b]
                    .total_cmp(&ewma[a])
                    .then_with(|| last_access_step[b].cmp(&last_access_step[a]))
                    .then_with(|| a.cmp(&b))
            });
            cold.truncate(meta.class_cpp[c]);
            let gain: f64 = cold.iter().map(|&f| ewma[f] as f64).sum();
            (gain, cold)
        })
        .collect()
}

fn pick_ewma_victim(
    g: &PoolInner,
    target_class: usize,
    excluded_vram: &HashSet<usize>,
) -> Option<(usize, usize)> {
    g.state
        .slot_item
        .iter()
        .enumerate()
        .filter(|&(vsid, _)| !g.slot_pinned[vsid] && !excluded_vram.contains(&vsid))
        .filter_map(|(vsid, slot)| {
            let f = (*slot)?;
            (g.meta.item_class[f] == target_class).then_some((vsid, f))
        })
        .min_by(|&(s1, f1), &(s2, f2)| {
            g.ewma[f1]
                .total_cmp(&g.ewma[f2])
                .then_with(|| g.last_access_step[f1].cmp(&g.last_access_step[f2]))
                .then_with(|| s1.cmp(&s2))
        })
}

struct RebalanceMove {
    donor_vp_idx: usize,
    receiver_cid: usize,
    receiver_flats: Vec<usize>,
}

fn pick_rebalance_move(
    st: &PlacementState,
    meta: &ArenaMeta,
    ewma: &[f32],
    last_access_step: &[u64],
    slot_pinned: &[bool],
    min_gain_ratio: f32,
) -> Option<RebalanceMove> {
    let ratio = min_gain_ratio as f64;
    let mut class_top = top_cold_by_class(&st.host_slot_map, meta, ewma, last_access_step);
    let mut best: Option<(f64, usize, usize)> = None;
    for (vp_idx, vp) in st.vram_pages.iter().enumerate() {
        let Some(loss) = page_ewma(vp, &st.slot_item, slot_pinned, ewma) else {
            continue;
        };
        let threshold = ratio * loss;
        for (rc, (gain, top)) in class_top.iter().enumerate() {
            if rc == vp.class_id || top.is_empty() || *gain <= 0.0 || *gain <= threshold {
                continue;
            }
            let score = *gain - threshold;
            if best.is_none_or(|(best_score, _, _)| score > best_score) {
                best = Some((score, vp_idx, rc));
            }
        }
    }
    let (_, donor_vp_idx, receiver_cid) = best?;
    Some(RebalanceMove {
        donor_vp_idx,
        receiver_cid,
        receiver_flats: std::mem::take(&mut class_top[receiver_cid].1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_ffi::FakeGpuRuntime;
    use crate::host_store::{HostStoreConfig, WeightBacking};

    fn make_store(gpu: &Arc<FakeGpuRuntime>) -> Arc<HostStore> {
        Arc::new(
            HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: 64 * 1024,
                    max_private_bytes: 0,
                    slab_bytes: 64 * 1024,
                    bounce_slots: 2,
                    bounce_slot_bytes: 4096,
                    enable_direct_io: false,
                },
            )
            .unwrap(),
        )
    }

    #[test]
    fn full_vram_and_hybrid_promote_pipelined_spare_slot_and_scratch() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 64).unwrap());
        let store = make_store(&gpu);

        let stride = 64usize;
        let wids: Vec<WeightId> = (0u8..6)
            .map(|i| store.register_weight(WeightBacking::Memory(Arc::new(vec![20 + i; stride]))))
            .collect();
        let pool = SlabPool::new(store.clone(), ring, stride).unwrap();
        pool.register_group(0, wids).unwrap();

        let copy = StreamHandle(2);
        let comp = StreamHandle(1);

        // 1. Full-VRAM mode (`host_slots == 0`, zero host slab or hit counts).
        let p_full = pool.plan(Some(6), None, 0).unwrap();
        let mut full_slab = vec![0u8; p_full.vram_slots * stride];
        let mut full_vmap = vec![-1i32; 6];
        pool.load(SlabLoadArgs {
            plan_id: p_full.plan_id,
            slab_ptr: full_slab.as_mut_ptr() as usize,
            gpu_vram_maps_ptr: full_vmap.as_mut_ptr() as usize,
            copy_stream: copy,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(full_vmap, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(pool.promote(4, copy, comp).unwrap(), 0);
        pool.begin_session().unwrap();
        assert!(pool.unload(&[comp, copy]).is_err());
        pool.end_session(comp).unwrap();
        pool.unload(&[comp, copy]).unwrap();

        // 2. Hybrid mode: 2 VRAM slots + (4 cold + 1 spare = 5) mapped host slots.
        let p_hyb = pool.plan(Some(2), None, 2).unwrap();
        let mut vram_slab = vec![0u8; p_hyb.vram_slots * stride];
        let mut scratch_slab = vec![0u8; p_hyb.scratch_slots * stride];
        let mut gpu_vmap = vec![-1i32; 6];
        let mut gpu_hmap = vec![-1i32; 6];
        let mut gpu_counts = vec![0i32; 6];

        let host_slab = pool
            .load(SlabLoadArgs {
                plan_id: p_hyb.plan_id,
                slab_ptr: vram_slab.as_mut_ptr() as usize,
                scratch_ptr: scratch_slab.as_mut_ptr() as usize,
                gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
                copy_stream: copy,
                ..Default::default()
            })
            .unwrap()
            .expect("hybrid load returns mapped host_slab");
        assert_eq!(store.stats().tier2a_entries, 0);
        assert_eq!(gpu_vmap, vec![0, 1, -1, -1, -1, -1]);
        assert_eq!(gpu_hmap, vec![-1, -1, 0, 1, 2, 3]);

        // Swap 2 experts in one pipelined promote() via the rotating spare slot!
        gpu_counts[4] = 9;
        gpu_counts[5] = 8;
        let syncs_before = gpu.stats().stream_syncs;
        let promoted = pool.promote(2, copy, comp).unwrap();
        assert_eq!(promoted, 2);
        // Only 4 stream syncs total: compute + copy quiesce, 1 D2H counts, 1 final pipeline sync!
        assert_eq!(gpu.stats().stream_syncs - syncs_before, 4);
        assert_eq!(gpu_counts, vec![0; 6]);
        assert!(gpu_vmap[4] >= 0 && gpu_vmap[5] >= 0);
        assert!(gpu_hmap[0] >= 0 && gpu_hmap[1] >= 0);
        for eid in 0..6usize {
            if gpu_vmap[eid] >= 0 {
                let s = gpu_vmap[eid] as usize;
                assert_eq!(
                    &vram_slab[s * stride..(s + 1) * stride],
                    &[20 + eid as u8; 64]
                );
            } else {
                let h = gpu_hmap[eid] as usize;
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        (host_slab.host_ptr() + h * stride) as *const u8,
                        stride,
                    )
                };
                assert_eq!(bytes, &[20 + eid as u8; 64]);
            }
        }

        // Prefill scratch streams directly from host_slab with 0 disk reads!
        let hits = pool.acquire_vram_hits(0, &[0, 4, 1]).unwrap();
        assert_eq!(hits.pairs.len(), 1);
        assert_eq!(hits.remaining, vec![0, 1]);
        pool.end_session(comp).unwrap();

        let reads_before = store.stats().disk_reads;
        let sc = pool.stage_scratch(0, &hits.remaining, copy, comp).unwrap();
        assert_eq!(store.stats().disk_reads, reads_before);
        assert_eq!(sc.pairs.len(), 2);
        for &(eid, ss) in &sc.pairs {
            assert_eq!(
                &scratch_slab[ss as usize * stride..(ss as usize + 1) * stride],
                &[20 + eid as u8; 64]
            );
        }
        pool.release_scratch(&sc.pairs.iter().map(|&(_, s)| s).collect::<Vec<_>>(), comp)
            .unwrap();

        pool.unload(&[comp, copy]).unwrap();
        drop(host_slab);
        assert_eq!(gpu.stats().live_mapped_allocs, 0);
    }

    #[test]
    fn failed_promotion_map_upload_poisons_pool_until_unload() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 64).unwrap());
        let store = make_store(&gpu);

        let stride = 64usize;
        let wids: Vec<WeightId> = (0u8..4)
            .map(|i| store.register_weight(WeightBacking::Memory(Arc::new(vec![30 + i; stride]))))
            .collect();
        let pool = SlabPool::new(store, ring, stride).unwrap();
        pool.register_group(0, wids).unwrap();

        let mut vram_slab = vec![0u8; 2 * stride];
        let mut gpu_vmap = vec![-1i32; 4];
        let mut gpu_hmap = vec![-1i32; 4];
        let mut gpu_counts = vec![0i32; 4];
        let copy = StreamHandle(2);
        let comp = StreamHandle(1);

        let p1 = pool.plan(Some(2), None, 0).unwrap();
        pool.load(SlabLoadArgs {
            plan_id: p1.plan_id,
            slab_ptr: vram_slab.as_mut_ptr() as usize,
            gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
            gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
            gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
            copy_stream: copy,
            ..Default::default()
        })
        .unwrap();

        // Fail the 2nd H2D inside promote(): 1st H2D swaps expert into VRAM, 2nd H2D fails on
        // uploading `gpu_vram_maps_ptr`! Pool MUST become poisoned until unload().
        gpu_counts[0] = 5;
        gpu_counts[3] = 8;
        gpu.set_fail_h2d_on_call(2);
        assert!(pool.promote(1, copy, comp).is_err());
        assert!(pool.stats().poisoned);
        assert!(matches!(pool.begin_session(), Err(LoaderError::State(_))));
        assert!(matches!(
            pool.promote(1, copy, comp),
            Err(LoaderError::State(_))
        ));
        assert!(matches!(
            pool.acquire_vram_hits(0, &[0]),
            Err(LoaderError::State(_))
        ));

        // Unload clears poisoned state and allows clean reload.
        pool.unload(&[comp, copy]).unwrap();
        assert!(!pool.stats().poisoned);
        let p2 = pool.plan(Some(2), None, 0).unwrap();
        pool.load(SlabLoadArgs {
            plan_id: p2.plan_id,
            slab_ptr: vram_slab.as_mut_ptr() as usize,
            gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
            gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
            gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
            copy_stream: copy,
            ..Default::default()
        })
        .unwrap();
        pool.begin_session().unwrap();
        pool.end_session(comp).unwrap();
        pool.unload(&[comp, copy]).unwrap();
    }

    #[test]
    fn drop_without_unload_drains_pending_tickets_before_releasing_host_slab() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        let store = make_store(&gpu);

        let stride = 64usize;
        let wids: Vec<WeightId> = (0u8..4)
            .map(|i| store.register_weight(WeightBacking::Memory(Arc::new(vec![40 + i; stride]))))
            .collect();
        let mut vram_slab = vec![0u8; 2 * stride];
        let mut scratch_slab = vec![0u8; stride];
        let mut gpu_vmap = vec![-1i32; 4];
        let mut gpu_hmap = vec![-1i32; 4];
        let mut gpu_counts = vec![0i32; 4];
        let copy = StreamHandle(2);
        let comp = StreamHandle(1);

        {
            let pool = SlabPool::new(store, ring, stride).unwrap();
            pool.register_group(0, wids).unwrap();
            let p = pool.plan(Some(2), None, 1).unwrap();
            let _host_slab = pool
                .load(SlabLoadArgs {
                    plan_id: p.plan_id,
                    slab_ptr: vram_slab.as_mut_ptr() as usize,
                    scratch_ptr: scratch_slab.as_mut_ptr() as usize,
                    gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
                    gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
                    gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
                    copy_stream: copy,
                    ..Default::default()
                })
                .unwrap();
            gpu.set_auto_ready(false);
            let sc = pool.stage_scratch(0, &[2], copy, comp).unwrap();
            pool.release_scratch(&[sc.pairs[0].1], comp).unwrap();
            assert_eq!(gpu.stats().live_mapped_allocs, 1);
            // Drop `pool` WITHOUT calling `unload()`!
        }
        assert!(gpu.stats().event_syncs >= 1);
        assert_eq!(gpu.stats().live_mapped_allocs, 0);
    }

    #[test]
    fn failed_session_or_scratch_stamp_poisons_and_unload_device_syncs() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 16).unwrap());
        let store = make_store(&gpu);

        let stride = 64usize;
        let wids: Vec<WeightId> = (0u8..4)
            .map(|i| store.register_weight(WeightBacking::Memory(Arc::new(vec![50 + i; stride]))))
            .collect();
        let pool = SlabPool::new(store, ring, stride).unwrap();
        pool.register_group(0, wids).unwrap();

        let mut vram_slab = vec![0u8; 2 * stride];
        let mut scratch_slab = vec![0u8; stride];
        let mut gpu_vmap = vec![-1i32; 4];
        let mut gpu_hmap = vec![-1i32; 4];
        let mut gpu_counts = vec![0i32; 4];
        let copy = StreamHandle(2);
        let stream_a = StreamHandle(10);
        let stream_b = StreamHandle(11);

        let mut load_once = || {
            let p = pool.plan(Some(2), None, 1).unwrap();
            pool.load(SlabLoadArgs {
                plan_id: p.plan_id,
                slab_ptr: vram_slab.as_mut_ptr() as usize,
                scratch_ptr: scratch_slab.as_mut_ptr() as usize,
                gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
                copy_stream: copy,
                ..Default::default()
            })
            .unwrap();
        };

        // 1. Failed `end_session()` stamp on stream_a releases session lock & poisons pool.
        load_once();
        pool.begin_session().unwrap();
        gpu.set_fail_event_record(true);
        assert!(pool.end_session(stream_a).is_err());
        gpu.set_fail_event_record(false);
        assert_eq!(pool.stats().active_sessions, 0);
        assert!(pool.stats().poisoned);
        assert!(matches!(
            pool.promote(1, copy, stream_b),
            Err(LoaderError::State(_))
        ));
        assert!(matches!(pool.begin_session(), Err(LoaderError::State(_))));

        // Unload on poisoned pool requires device_synchronize; failure keeps state intact!
        gpu.set_fail_device_sync(true);
        assert!(pool.unload(&[stream_b, copy]).is_err());
        assert!(pool.stats().poisoned && pool.stats().max_slots == 2);
        gpu.set_fail_device_sync(false);

        let dev_syncs_before = gpu.stats().device_syncs;
        pool.unload(&[stream_b, copy]).unwrap();
        assert_eq!(gpu.stats().device_syncs, dev_syncs_before + 1);
        assert!(!pool.stats().poisoned && pool.stats().max_slots == 0);

        // 2. Failed `release_scratch()` stamp clears scratch_active & poisons until unload().
        load_once();
        let sc = pool.stage_scratch(0, &[2], copy, stream_a).unwrap();
        gpu.set_fail_event_record(true);
        assert!(pool.release_scratch(&[sc.pairs[0].1], stream_a).is_err());
        gpu.set_fail_event_record(false);
        assert!(pool.stats().poisoned);
        assert!(matches!(
            pool.stage_scratch(0, &[3], copy, stream_b),
            Err(LoaderError::State(_))
        ));
        let dev_syncs_before = gpu.stats().device_syncs;
        pool.unload(&[stream_b, copy]).unwrap();
        assert_eq!(gpu.stats().device_syncs, dev_syncs_before + 1);
        assert!(!pool.stats().poisoned);
    }

    #[test]
    fn split_arena_all_zero_hybrid_same_class_promote_scratch_and_poison() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 64).unwrap());
        let store = make_store(&gpu);
        let meta_stride = 64usize;

        // 8 items across 2 classes (4x 128B, 4x 256B) with unique per-item sub-offsets.
        let sizes = [128usize, 128, 128, 128, 256, 256, 256, 256];
        let subs: Vec<Vec<usize>> = [64, 80, 96, 112, 128, 160, 192, 224]
            .into_iter()
            .map(|s1| vec![0, s1])
            .collect();
        let payloads: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(i, &sz)| {
                (0..sz)
                    .map(|j| ((i as u8 + 1) * 29).wrapping_add(j as u8))
                    .collect()
            })
            .collect();
        let meta_wids: Vec<_> = (0u8..8)
            .map(|i| {
                store.register_weight(WeightBacking::Memory(Arc::new(vec![60 + i; meta_stride])))
            })
            .collect();
        let pay_wids: Vec<_> = payloads
            .iter()
            .map(|b| store.register_weight(WeightBacking::Memory(Arc::new(b.clone()))))
            .collect();

        let pool = SlabPool::new_with_offsets(store.clone(), ring, meta_stride, 2).unwrap();
        pool.register_group_split(0, meta_wids, Some(pay_wids), Some(subs.clone()))
            .unwrap();

        let (copy, comp) = (StreamHandle(2), StreamHandle(1));

        // 1. All-VRAM 0%-waste + stale plan_id rejection.
        let p_all = pool.plan(None, None, 0).unwrap();
        assert_eq!(p_all.vram_payload_bytes, sizes.iter().sum::<usize>());
        let mut v_meta = vec![0u8; p_all.vram_slots * meta_stride];
        let mut v_pay = vec![0u8; p_all.vram_payload_bytes];
        let mut vmap = vec![-1i32; 8];
        let mut voff = vec![0i64; 2 * p_all.vram_slots];
        assert!(
            pool.load(SlabLoadArgs {
                plan_id: p_all.plan_id + 99,
                slab_ptr: v_meta.as_mut_ptr() as usize,
                gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
                copy_stream: copy,
                vram_payload_ptr: v_pay.as_mut_ptr() as usize,
                gpu_vram_offsets_ptr: voff.as_mut_ptr() as usize,
                ..Default::default()
            })
            .is_err()
        );
        let p_all = pool.plan(None, None, 0).unwrap();
        pool.load(SlabLoadArgs {
            plan_id: p_all.plan_id,
            slab_ptr: v_meta.as_mut_ptr() as usize,
            gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
            copy_stream: copy,
            vram_payload_ptr: v_pay.as_mut_ptr() as usize,
            gpu_vram_offsets_ptr: voff.as_mut_ptr() as usize,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(pool.stats().vram_payload_bytes, 1536);
        assert_eq!(pool.marginal_gain_per_mb(), 0.0);
        assert!(pool.marginal_loss_per_mb().is_infinite());
        assert_eq!(
            &v_pay[voff[7] as usize..voff[7] as usize + sizes[7]],
            &payloads[7][..]
        );
        pool.unload(&[comp, copy]).unwrap();

        // 2. Zero-VRAM tight-packed host.
        let p_zero = pool.plan(Some(0), None, 0).unwrap();
        assert_eq!(p_zero.host_payload_bytes, 1536);
        let mut hmap = vec![-1i32; 8];
        let mut hoff = vec![0i64; 2 * p_zero.host_slots];
        let h_zero = pool
            .load(SlabLoadArgs {
                plan_id: p_zero.plan_id,
                gpu_host_maps_ptr: hmap.as_mut_ptr() as usize,
                copy_stream: copy,
                gpu_host_offsets_ptr: hoff.as_mut_ptr() as usize,
                ..Default::default()
            })
            .unwrap()
            .expect("zero-vram load returns mapped host_slab");
        let off7 = hoff[7] as usize;
        let got7 = unsafe {
            std::slice::from_raw_parts(
                (h_zero.host_ptr() + p_zero.host_payload_offset + off7) as *const u8,
                sizes[7],
            )
        };
        assert_eq!(got7, &payloads[7][..]);
        assert_eq!(pool.marginal_gain_per_mb(), 0.0);
        assert!(pool.marginal_loss_per_mb().is_infinite());
        pool.unload(&[comp, copy]).unwrap();

        // 3. HybridPaged: multi-class same-class promote, pinned skipping, sub-offsets, scratch, poison.
        let p = pool.plan(Some(3), None, 2).unwrap();
        assert!(
            p.is_hybrid && p.initial_vram_items == 3 && p.vram_slots == 4 && p.host_slots == 10
        );
        let mut v_meta = vec![0u8; p.vram_slots * meta_stride];
        let mut v_pay = vec![0u8; p.vram_payload_bytes];
        let mut sc_meta = vec![0u8; p.scratch_slots * meta_stride];
        let mut sc_pay = vec![0u8; p.scratch_payload_bytes];
        let mut vmap = vec![-1i32; 8];
        let mut hmap = vec![-1i32; 8];
        let mut counts = vec![0i32; 8];
        let mut voff = vec![0i64; 2 * p.vram_slots];
        let mut hoff = vec![0i64; 2 * p.host_slots];
        let mut scoff = vec![0i64; 2 * p.scratch_slots];

        let host_slab = pool
            .load(SlabLoadArgs {
                plan_id: p.plan_id,
                slab_ptr: v_meta.as_mut_ptr() as usize,
                scratch_ptr: sc_meta.as_mut_ptr() as usize,
                gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: hmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: counts.as_mut_ptr() as usize,
                copy_stream: copy,
                vram_payload_ptr: v_pay.as_mut_ptr() as usize,
                scratch_payload_ptr: sc_pay.as_mut_ptr() as usize,
                gpu_vram_offsets_ptr: voff.as_mut_ptr() as usize,
                gpu_host_offsets_ptr: hoff.as_mut_ptr() as usize,
                gpu_scratch_offsets_ptr: scoff.as_mut_ptr() as usize,
            })
            .unwrap()
            .expect("hybrid split-arena load returns mapped host_slab");

        let check_all = |vm: &[i32], hm: &[i32], vo: &[i64], ho: &[i64], vm_b: &[u8], vp: &[u8]| {
            for i in 0..8usize {
                if vm[i] >= 0 {
                    let s = vm[i] as usize;
                    assert_eq!(
                        &vm_b[s * meta_stride..(s + 1) * meta_stride],
                        &[60 + i as u8; 64]
                    );
                    let o0 = vo[s] as usize;
                    assert_eq!(vo[p.vram_slots + s] as usize - o0, subs[i][1]);
                    assert_eq!(&vp[o0..o0 + sizes[i]], &payloads[i][..]);
                } else {
                    let h = hm[i] as usize;
                    let o0 = ho[h] as usize;
                    assert_eq!(ho[p.host_slots + h] as usize - o0, subs[i][1]);
                    let hp = unsafe {
                        std::slice::from_raw_parts(
                            (host_slab.host_ptr() + p.host_payload_offset + o0) as *const u8,
                            sizes[i],
                        )
                    };
                    assert_eq!(hp, &payloads[i][..]);
                }
            }
        };
        check_all(&vmap, &hmap, &voff, &hoff, &v_meta, &v_pay);

        // Pin large item 4 -> large candidate 5 skipped while small candidates 2 & 3 promote!
        assert_eq!(pool.pin_items(0, &[4]).unwrap(), 1);
        counts[5] = 20;
        counts[2] = 10;
        counts[3] = 9;
        assert_eq!(pool.promote(3, copy, comp).unwrap(), 2);
        assert!(vmap[4] >= 0 && hmap[5] >= 0 && vmap[2] >= 0 && vmap[3] >= 0);
        check_all(&vmap, &hmap, &voff, &hoff, &v_meta, &v_pay);

        // Unpin item 4 -> large candidate 7 swaps into VRAM.
        assert_eq!(pool.unpin_items(0, &[4]).unwrap(), 1);
        counts[7] = 15;
        assert_eq!(pool.promote(1, copy, comp).unwrap(), 1);
        assert!(vmap[7] >= 0 && hmap[4] >= 0);
        check_all(&vmap, &hmap, &voff, &hoff, &v_meta, &v_pay);

        // Scratch waves stage mixed-class cold items directly from host_slab (0 disk reads).
        let reads_before = store.stats().disk_reads;
        let sc = pool.stage_scratch(0, &[0, 4], copy, comp).unwrap();
        assert_eq!(store.stats().disk_reads, reads_before);
        for &(eid, ss) in &sc.pairs {
            let (i, s) = (eid as usize, ss as usize);
            let o0 = scoff[s] as usize;
            assert_eq!(scoff[p.scratch_slots + s] as usize - o0, subs[i][1]);
            assert_eq!(&sc_pay[o0..o0 + sizes[i]], &payloads[i][..]);
        }
        pool.release_scratch(&sc.pairs.iter().map(|&(_, s)| s).collect::<Vec<_>>(), comp)
            .unwrap();

        // Failed offset upload during split-arena promote poisons pool until unload().
        counts[0] = 12;
        gpu.set_fail_h2d_on_call(3);
        assert!(pool.promote(1, copy, comp).is_err());
        assert!(pool.stats().poisoned);
        pool.unload(&[comp, copy]).unwrap();
        assert!(!pool.stats().poisoned && pool.stats().vram_payload_bytes == 0);
    }

    #[test]
    fn ewma_scan_resistance_and_shift() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 64).unwrap());
        let store = make_store(&gpu);
        let stride = 64usize;
        let wids: Vec<WeightId> = (0u8..5)
            .map(|i| store.register_weight(WeightBacking::Memory(Arc::new(vec![70 + i; stride]))))
            .collect();
        let pool = SlabPool::new(store, ring, stride).unwrap();
        pool.register_group(0, wids).unwrap();

        let p = pool.plan(Some(2), None, 0).unwrap();
        let mut vram_slab = vec![0u8; p.vram_slots * stride];
        let mut vmap = vec![-1i32; 5];
        let mut hmap = vec![-1i32; 5];
        let mut counts = vec![0i32; 5];
        let (copy, comp) = (StreamHandle(2), StreamHandle(1));
        pool.load(SlabLoadArgs {
            plan_id: p.plan_id,
            slab_ptr: vram_slab.as_mut_ptr() as usize,
            gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
            gpu_host_maps_ptr: hmap.as_mut_ptr() as usize,
            gpu_hit_counts_ptr: counts.as_mut_ptr() as usize,
            copy_stream: copy,
            ..Default::default()
        })
        .unwrap();

        // Warm resident items 0 & 1 so EWMA protects them against one-hit cold scans.
        counts[0] = 6;
        counts[1] = 6;
        assert_eq!(pool.promote(2, copy, comp).unwrap(), 0);

        // One-hit cold scan on 2, 3, 4 must NOT evict warmed resident 0 or 1.
        counts[2] = 1;
        counts[3] = 1;
        counts[4] = 1;
        assert_eq!(pool.promote(2, copy, comp).unwrap(), 0);
        assert!(vmap[0] >= 0 && vmap[1] >= 0);

        // Repeated heat on cold item 4 overtakes decayed resident EWMA and promotes!
        for _ in 0..3 {
            counts[4] = 4;
            let _ = pool.promote(1, copy, comp).unwrap();
        }
        assert!(vmap[4] >= 0 && hmap[4] == -1);
        let gain_before = pool.marginal_gain_per_mb();
        let loss_before = pool.marginal_loss_per_mb();
        assert!(gain_before > 0.0 && loss_before.is_finite() && loss_before > 0.0);

        // Zero-hit promote() steps still decay EWMA by 0.9^n with 0 extra GPU H2D calls!
        let h2d_before = gpu.stats().h2d_calls;
        assert_eq!(pool.promote(1, copy, comp).unwrap(), 0);
        assert_eq!(pool.promote(1, copy, comp).unwrap(), 0);
        assert_eq!(gpu.stats().h2d_calls, h2d_before);
        assert!((pool.marginal_gain_per_mb() / gain_before - 0.81).abs() < 1e-4);
        assert!((pool.marginal_loss_per_mb() / loss_before - 0.81).abs() < 1e-4);

        // Pinning all resident slots makes marginal_loss_per_mb() == inf.
        let v_ids: Vec<u32> = (0..5u32).filter(|&i| vmap[i as usize] >= 0).collect();
        assert_eq!(pool.pin_items(0, &v_ids).unwrap(), 2);
        assert!(pool.marginal_loss_per_mb().is_infinite());
        pool.unload(&[comp, copy]).unwrap();
    }

    #[test]
    fn rebalance_flips_bidirectional_with_promote_rotation_partial_pages_pins_and_poison() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 64).unwrap());
        let store = make_store(&gpu);
        let meta_stride = 64usize;

        // Non-multiple partial-page stress:
        // Class 0: 5 items x 128B (cpp=3 on 384B page -> pages: 3, 2)
        // Class 1: 4 items x 384B (cpp=1 on 384B page -> pages: 1, 1, 1, 1)
        let sizes = [128usize, 128, 128, 128, 128, 384, 384, 384, 384];
        let n = sizes.len();
        let subs: Vec<Vec<usize>> = sizes
            .iter()
            .enumerate()
            .map(|(i, &sz)| vec![0, (sz / 2) - (i % 2) * 16])
            .collect();
        let payloads: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(i, &sz)| {
                (0..sz)
                    .map(|j| (i as u8 + 3).wrapping_mul(37).wrapping_add(j as u8))
                    .collect()
            })
            .collect();
        let meta_wids: Vec<_> = (0..n as u8)
            .map(|i| {
                store.register_weight(WeightBacking::Memory(Arc::new(vec![80 + i; meta_stride])))
            })
            .collect();
        let pay_wids: Vec<_> = payloads
            .iter()
            .map(|b| store.register_weight(WeightBacking::Memory(Arc::new(b.clone()))))
            .collect();

        let pool = SlabPool::new_with_offsets(store, ring, meta_stride, 2).unwrap();
        pool.register_group_split(0, meta_wids, Some(pay_wids), Some(subs.clone()))
            .unwrap();
        let (copy, comp) = (StreamHandle(2), StreamHandle(1));

        // Plan 2 VRAM pages (apportions 1 small page = 3 items + 1 large page = 1 item -> 4 initial).
        let p = pool.plan(Some(4), None, 1).unwrap();
        assert!(p.is_hybrid && p.initial_vram_items == 4 && p.vram_slots == 5);
        let mut v_meta = vec![0u8; p.vram_slots * meta_stride];
        let mut v_pay = vec![0u8; p.vram_payload_bytes];
        let mut sc_meta = vec![0u8; p.scratch_slots * meta_stride];
        let mut sc_pay = vec![0u8; p.scratch_payload_bytes];
        let mut vmap = vec![-1i32; n];
        let mut hmap = vec![-1i32; n];
        let mut counts = vec![0i32; n];
        let mut voff = vec![0i64; 2 * p.vram_slots];
        let mut hoff = vec![0i64; 2 * p.host_slots];
        let mut scoff = vec![0i64; 2 * p.scratch_slots];

        let host_slab = pool
            .load(SlabLoadArgs {
                plan_id: p.plan_id,
                slab_ptr: v_meta.as_mut_ptr() as usize,
                scratch_ptr: sc_meta.as_mut_ptr() as usize,
                gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: hmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: counts.as_mut_ptr() as usize,
                copy_stream: copy,
                vram_payload_ptr: v_pay.as_mut_ptr() as usize,
                scratch_payload_ptr: sc_pay.as_mut_ptr() as usize,
                gpu_vram_offsets_ptr: voff.as_mut_ptr() as usize,
                gpu_host_offsets_ptr: hoff.as_mut_ptr() as usize,
                gpu_scratch_offsets_ptr: scoff.as_mut_ptr() as usize,
            })
            .unwrap()
            .expect("rebalance load returns mapped host_slab");

        let verify_all = |vm: &[i32], hm: &[i32], vo: &[i64], ho: &[i64], vmb: &[u8], vp: &[u8]| {
            for i in 0..n {
                assert_ne!(
                    vm[i] >= 0,
                    hm[i] >= 0,
                    "item {i} must live in exactly 1 tier"
                );
                if vm[i] >= 0 {
                    let s = vm[i] as usize;
                    assert_eq!(
                        &vmb[s * meta_stride..(s + 1) * meta_stride],
                        &[80 + i as u8; 64]
                    );
                    let o0 = vo[s] as usize;
                    assert_eq!(vo[p.vram_slots + s] as usize - o0, subs[i][1]);
                    assert_eq!(&vp[o0..o0 + sizes[i]], &payloads[i][..]);
                } else {
                    let h = hm[i] as usize;
                    let hm_bytes = unsafe {
                        std::slice::from_raw_parts(
                            (host_slab.host_ptr() + h * meta_stride) as *const u8,
                            meta_stride,
                        )
                    };
                    assert_eq!(hm_bytes, &[80 + i as u8; 64]);
                    let o0 = ho[h] as usize;
                    assert_eq!(ho[p.host_slots + h] as usize - o0, subs[i][1]);
                    let hp = unsafe {
                        std::slice::from_raw_parts(
                            (host_slab.host_ptr() + p.host_payload_offset + o0) as *const u8,
                            sizes[i],
                        )
                    };
                    assert_eq!(hp, &payloads[i][..]);
                }
            }
        };
        verify_all(&vmap, &hmap, &voff, &hoff, &v_meta, &v_pay);

        // Invalid min_gain_ratio rejected.
        assert!(pool.rebalance(4, 0.9, copy, comp).is_err());
        assert!(pool.rebalance(4, f32::NAN, copy, comp).is_err());

        // Zero-heat rebalance is a zero-sync no-op!
        let syncs_before = gpu.stats().stream_syncs;
        assert_eq!(pool.rebalance(4, 1.25, copy, comp).unwrap(), 0);
        assert_eq!(gpu.stats().stream_syncs, syncs_before);

        // First run a same-class promote() on class 0 so spare_host_slot[0] rotates onto a HostPage!
        counts[0] = 10;
        counts[1] = 10;
        counts[2] = 10;
        counts[3] = 20;
        counts[4] = 20;
        assert_eq!(pool.promote(1, copy, comp).unwrap(), 1);
        verify_all(&vmap, &hmap, &voff, &hoff, &v_meta, &v_pay);

        // Pin large item 5 -> donor page is pinned, so rebalance must NOT flip it!
        assert_eq!(pool.pin_items(0, &[5]).unwrap(), 1);
        assert_eq!(pool.rebalance(4, 1.25, copy, comp).unwrap(), 0);
        assert_eq!(pool.unpin_items(0, &[5]).unwrap(), 1);

        // Unpinned: class 0's 2 cold items (partial page!) beat class 1's 0-heat VRAM page!
        assert!(pool.marginal_gain_per_mb() > pool.marginal_loss_per_mb());
        assert_eq!(pool.rebalance(4, 1.25, copy, comp).unwrap(), 1);
        assert_eq!(pool.stats().resident_slots, 5); // Grew from 4 -> 5 in place!
        assert_eq!(pool.stats().rebalances, 1);
        assert!(vmap[..5].iter().all(|&s| s >= 0));
        assert!(hmap[5..9].iter().all(|&s| s >= 0));
        verify_all(&vmap, &hmap, &voff, &hoff, &v_meta, &v_pay);

        // Now flip BOTH pages back to large class 1 (5 VRAM items -> 2 VRAM items, testing
        // partial-page + full-page eviction and multi-page rebalance in one call!).
        for _ in 0..5 {
            counts[5] = 40;
            counts[6] = 40;
            counts[7] = 35;
            counts[8] = 30;
            let _ = pool.promote(0, copy, comp).unwrap();
        }
        // Hysteresis check: absurdly high ratio blocks flip.
        assert_eq!(pool.rebalance(4, 1000.0, copy, comp).unwrap(), 0);

        let flipped_back = pool.rebalance(2, 1.25, copy, comp).unwrap();
        assert_eq!(flipped_back, 2);
        assert_eq!(pool.stats().resident_slots, 2); // Shrank from 5 -> 2 in place!
        assert_eq!(pool.stats().rebalances, 3);
        assert!(vmap[5] >= 0 && vmap[6] >= 0);
        verify_all(&vmap, &hmap, &voff, &hoff, &v_meta, &v_pay);

        // Flip 1 page back to class 0 again (proving repeated Host-page evacuation stability
        // even after partial-page splits and spare-slot rotations!).
        for _ in 0..6 {
            counts[0] = 80;
            counts[1] = 80;
            counts[2] = 80;
            let _ = pool.promote(0, copy, comp).unwrap();
        }
        assert_eq!(pool.rebalance(1, 1.25, copy, comp).unwrap(), 1);
        assert_eq!(pool.stats().resident_slots, 4);
        verify_all(&vmap, &hmap, &voff, &hoff, &v_meta, &v_pay);

        // Mid-rebalance H2D failure after VRAM mutation poisons pool until unload().
        for _ in 0..6 {
            counts[7] = 600;
            counts[8] = 600;
            let _ = pool.promote(0, copy, comp).unwrap();
        }
        gpu.set_fail_h2d_on_call(2);
        assert!(pool.rebalance(1, 1.25, copy, comp).is_err());
        assert!(pool.stats().poisoned);
        assert!(matches!(
            pool.rebalance(1, 1.25, copy, comp),
            Err(LoaderError::State(_))
        ));
        pool.unload(&[comp, copy]).unwrap();
        assert!(!pool.stats().poisoned);
        assert_eq!(pool.marginal_gain_per_mb(), 0.0);
        assert!(pool.marginal_loss_per_mb().is_infinite());
    }

    #[test]
    fn slab_pool_parallel_coalesced_load_40_shards_amortizes_h2d_and_recovers_on_error() {
        use crate::host_store::{PackedField, PackedFieldSource};
        use crate::safetensors::{FileFingerprint, SliceLayout};
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let num_layers = 40usize; // > 32 handle LRU cap
        let experts_per_layer = 32usize; // 1,280 variable-row experts, 8 fields each = 10,240 FileSlices
        let meta_stride = 192usize; // 3 fixed 64B-aligned metadata fields (e.g. scales + row_offsets)

        let mut shard_paths = Vec::with_capacity(num_layers);
        let mut shard_fps = Vec::with_capacity(num_layers);
        let mut shard_bytes = Vec::with_capacity(num_layers);

        // Build 40 realistic shard files with variable-sized payloads across 3 size classes.
        let payload_lens = [516usize, 772, 1028]; // intentionally non-64B multiples (4B aligned!)
        let mut meta_expected = Vec::with_capacity(num_layers * experts_per_layer);
        let mut pay_expected = Vec::with_capacity(num_layers * experts_per_layer);

        for l in 0..num_layers {
            let p = dir.path().join(format!("layer_{l:02}.bin"));
            let mut blob = Vec::new();
            for e in 0..experts_per_layer {
                let flat = l * experts_per_layer + e;
                // 5 fixed metadata slices (32B each -> 160B, packed at 0, 32, 64, 96, 128)
                for f in 0..5usize {
                    let b = ((flat.wrapping_mul(13) ^ f.wrapping_mul(37)) & 0xFF) as u8;
                    blob.extend(std::iter::repeat_n(b, 32));
                }
                // 3 variable payload slices summing to payload_lens[class]
                let plen = payload_lens[(l + e) % payload_lens.len()];
                let s0 = 128usize;
                let s1 = 192usize;
                let s2 = plen - s0 - s1;
                for (k, slen) in [s0, s1, s2].into_iter().enumerate() {
                    for j in 0..slen {
                        blob.push(((flat + k * 7 + j * 19) & 0xFF) as u8);
                    }
                }
            }
            std::fs::File::create(&p).unwrap().write_all(&blob).unwrap();
            shard_fps.push(Arc::new(FileFingerprint::from_path(&p).unwrap()));
            shard_paths.push(p);
            shard_bytes.push(blob);
        }

        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = Arc::new(
            HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: 32 * 1024 * 1024,
                    max_private_bytes: 0,
                    slab_bytes: 16 * 1024 * 1024,
                    bounce_slots: 4,
                    bounce_slot_bytes: 2 * 1024 * 1024,
                    enable_direct_io: true,
                },
            )
            .unwrap(),
        );
        let ring = Arc::new(TicketRing::new(gpu.clone(), 128).unwrap());
        let pool = SlabPool::new_with_offsets(store.clone(), ring, meta_stride, 3).unwrap();

        for l in 0..num_layers {
            let fp = &shard_fps[l];
            let blob = &shard_bytes[l];
            let mut cursor = 0usize;
            let mut m_wids = Vec::with_capacity(experts_per_layer);
            let mut p_wids = Vec::with_capacity(experts_per_layer);
            let mut subs = Vec::with_capacity(experts_per_layer);

            for e in 0..experts_per_layer {
                let mut m_fields = Vec::with_capacity(5);
                let mut exp_m = vec![0u8; meta_stride];
                for f in 0..5usize {
                    let rec_off = f * 32;
                    m_fields.push(PackedField {
                        record_offset: rec_off,
                        nbytes: 32,
                        source: PackedFieldSource::File {
                            fp: Arc::clone(fp),
                            layout: SliceLayout::Contiguous {
                                offset: cursor as u64,
                            },
                            nbytes: 32,
                        },
                    });
                    exp_m[rec_off..rec_off + 32].copy_from_slice(&blob[cursor..cursor + 32]);
                    cursor += 32;
                }
                meta_expected.push(exp_m);
                m_wids.push(store.register_weight(WeightBacking::PackedRecord {
                    record_stride: meta_stride,
                    fields: m_fields,
                }));

                let plen = payload_lens[(l + e) % payload_lens.len()];
                let s0 = 128usize;
                let s1 = 192usize;
                let s2 = plen - s0 - s1;
                let sub = [0usize, s0, s0 + s1];
                let mut p_fields = Vec::with_capacity(3);
                let mut exp_p = vec![0u8; plen];
                for (&sub_off, slen) in sub.iter().zip([s0, s1, s2]) {
                    p_fields.push(PackedField {
                        record_offset: sub_off,
                        nbytes: slen,
                        source: PackedFieldSource::File {
                            fp: Arc::clone(fp),
                            layout: SliceLayout::Contiguous {
                                offset: cursor as u64,
                            },
                            nbytes: slen,
                        },
                    });
                    exp_p[sub_off..sub_off + slen].copy_from_slice(&blob[cursor..cursor + slen]);
                    cursor += slen;
                }
                pay_expected.push(exp_p);
                p_wids.push(store.register_weight(WeightBacking::PackedRecord {
                    record_stride: plen,
                    fields: p_fields,
                }));
                subs.push(sub.to_vec());
            }
            pool.register_group_split(l as u32, m_wids, Some(p_wids), Some(subs))
                .unwrap();
        }

        let copy = StreamHandle(2);
        let comp = StreamHandle(1);
        let total = num_layers * experts_per_layer;

        // 1. AllVram: 1,280 variable-row experts (2,560 records) must amortize H2D & tickets!
        let p_all = pool.plan(None, None, 0).unwrap();
        let mut v_meta = vec![0xAAu8; p_all.vram_slots * meta_stride];
        let mut v_pay = vec![0xAAu8; p_all.vram_payload_bytes];
        let mut vmap = vec![-1i32; total];
        let mut voff = vec![0i64; 3 * p_all.vram_slots];
        let h2d_before = gpu.stats().h2d_calls;
        let ev_before = gpu.stats().events_recorded;
        let h_all = pool
            .load(SlabLoadArgs {
                plan_id: p_all.plan_id,
                slab_ptr: v_meta.as_mut_ptr() as usize,
                scratch_ptr: 0,
                gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: 0,
                gpu_hit_counts_ptr: 0,
                copy_stream: copy,
                vram_payload_ptr: v_pay.as_mut_ptr() as usize,
                scratch_payload_ptr: 0,
                gpu_vram_offsets_ptr: voff.as_mut_ptr() as usize,
                gpu_host_offsets_ptr: 0,
                gpu_scratch_offsets_ptr: 0,
            })
            .unwrap();
        assert!(h_all.is_none());
        let h2d_all = gpu.stats().h2d_calls - h2d_before;
        let ev_all = gpu.stats().events_recorded - ev_before;
        // 1,280 experts (~245 KiB meta + ~1 MiB payload) -> <= 10 H2D calls total (vs 2,562 sequential)!
        assert!(
            h2d_all <= 10,
            "expected <= 10 coalesced H2D calls, got {h2d_all}"
        );
        assert!(ev_all <= 10, "expected <= 10 ticket stamps, got {ev_all}");
        for flat in 0..total {
            let sid = vmap[flat] as usize;
            assert_eq!(
                &v_meta[sid * meta_stride..(sid + 1) * meta_stride],
                &meta_expected[flat][..]
            );
            let o0 = voff[sid] as usize;
            assert_eq!(
                &v_pay[o0..o0 + pay_expected[flat].len()],
                &pay_expected[flat][..]
            );
        }
        pool.unload(&[comp, copy]).unwrap();

        // 2. HybridPaged (50/50 VRAM + mapped host): verifies both bulk GPU + bulk mapped-host load!
        let p_hyb = pool.plan(Some(total / 2), None, 0).unwrap();
        assert!(p_hyb.is_hybrid && p_hyb.host_slots > 0);
        let mut hv_meta = vec![0xBBu8; p_hyb.vram_slots * meta_stride];
        let mut hv_pay = vec![0xBBu8; p_hyb.vram_payload_bytes];
        let mut hvmap = vec![-1i32; total];
        let mut hhmap = vec![-1i32; total];
        let mut hcnt = vec![0i32; total];
        let mut hvoff = vec![0i64; 3 * p_hyb.vram_slots];
        let mut hhoff = vec![0i64; 3 * p_hyb.host_slots];
        let h2d_before = gpu.stats().h2d_calls;
        let host_slab = pool
            .load(SlabLoadArgs {
                plan_id: p_hyb.plan_id,
                slab_ptr: hv_meta.as_mut_ptr() as usize,
                scratch_ptr: 0,
                gpu_vram_maps_ptr: hvmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: hhmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: hcnt.as_mut_ptr() as usize,
                copy_stream: copy,
                vram_payload_ptr: hv_pay.as_mut_ptr() as usize,
                scratch_payload_ptr: 0,
                gpu_vram_offsets_ptr: hvoff.as_mut_ptr() as usize,
                gpu_host_offsets_ptr: hhoff.as_mut_ptr() as usize,
                gpu_scratch_offsets_ptr: 0,
            })
            .unwrap()
            .expect("hybrid load returns mapped host_slab");
        let h2d_hyb = gpu.stats().h2d_calls - h2d_before;
        assert!(
            h2d_hyb <= 20,
            "expected <= 20 hybrid H2D calls, got {h2d_hyb}"
        );
        for flat in 0..total {
            if hvmap[flat] >= 0 {
                let sid = hvmap[flat] as usize;
                assert_eq!(
                    &hv_meta[sid * meta_stride..(sid + 1) * meta_stride],
                    &meta_expected[flat][..]
                );
                let o0 = hvoff[sid] as usize;
                assert_eq!(
                    &hv_pay[o0..o0 + pay_expected[flat].len()],
                    &pay_expected[flat][..]
                );
            } else {
                let hsid = hhmap[flat] as usize;
                let hm = unsafe {
                    std::slice::from_raw_parts(
                        (host_slab.host_ptr() + hsid * meta_stride) as *const u8,
                        meta_stride,
                    )
                };
                assert_eq!(hm, &meta_expected[flat][..]);
                let o0 = hhoff[hsid] as usize;
                let hp = unsafe {
                    std::slice::from_raw_parts(
                        (host_slab.host_ptr() + p_hyb.host_payload_offset + o0) as *const u8,
                        pay_expected[flat].len(),
                    )
                };
                assert_eq!(hp, &pay_expected[flat][..]);
            }
        }
        pool.unload(&[comp, copy]).unwrap();
        drop(host_slab);
        assert_eq!(gpu.stats().live_mapped_allocs, 0);

        // 3. Mid-load failure atomicity: truncate the last shard (mapped-host tier) after VRAM DMAs
        // have launched -> must return CheckpointError, sync copy_stream, leave pool cleanly
        // unloaded/unpoisoned, and release all MappedHostBuffer leases!
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&shard_paths[num_layers - 1])
            .unwrap();
        f.set_len(64).unwrap();
        drop(f);

        let p_fail = pool.plan(Some(total / 2), None, 0).unwrap();
        let reg_before_fail = gpu.stats().registered_regions;
        let syncs_before = gpu.stats().stream_syncs;
        let err = pool
            .load(SlabLoadArgs {
                plan_id: p_fail.plan_id,
                slab_ptr: hv_meta.as_mut_ptr() as usize,
                scratch_ptr: 0,
                gpu_vram_maps_ptr: hvmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: hhmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: hcnt.as_mut_ptr() as usize,
                copy_stream: copy,
                vram_payload_ptr: hv_pay.as_mut_ptr() as usize,
                scratch_payload_ptr: 0,
                gpu_vram_offsets_ptr: hvoff.as_mut_ptr() as usize,
                gpu_host_offsets_ptr: hhoff.as_mut_ptr() as usize,
                gpu_scratch_offsets_ptr: 0,
            })
            .unwrap_err();
        assert!(matches!(err, LoaderError::Checkpoint(_)));
        assert!(gpu.stats().stream_syncs > syncs_before);
        assert_eq!(pool.stats().max_slots, 0);
        assert_eq!(pool.stats().host_slots, 0);
        assert!(!pool.stats().poisoned);
        assert_eq!(gpu.stats().live_mapped_allocs, 0);
        assert_eq!(gpu.stats().registered_regions, reg_before_fail);
    }

    #[test]
    fn failed_host_register_during_load_syncs_vram_dma_and_leaks_nothing() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 32).unwrap());
        let store = make_store(&gpu);
        let stride = 64usize;
        let wids: Vec<WeightId> = (0u8..4)
            .map(|i| store.register_weight(WeightBacking::Memory(Arc::new(vec![90 + i; stride]))))
            .collect();
        let pool = SlabPool::new(store.clone(), ring, stride).unwrap();
        pool.register_group(0, wids).unwrap();

        let p = pool.plan(Some(2), None, 0).unwrap();
        let mut vram_slab = vec![0u8; p.vram_slots * stride];
        let mut vmap = vec![-1i32; 4];
        let mut hmap = vec![-1i32; 4];
        let mut counts = vec![0i32; 4];
        let (copy, comp) = (StreamHandle(2), StreamHandle(1));

        // Inject HostRegister(Mapped) failure after VRAM H2D DMAs were enqueued.
        gpu.set_fail_host_register(true);
        let syncs_before = gpu.stats().stream_syncs;
        let err = pool
            .load(SlabLoadArgs {
                plan_id: p.plan_id,
                slab_ptr: vram_slab.as_mut_ptr() as usize,
                gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: hmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: counts.as_mut_ptr() as usize,
                copy_stream: copy,
                ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(err, LoaderError::Gpu(_)));
        assert!(gpu.stats().stream_syncs > syncs_before);
        assert_eq!(pool.stats().max_slots, 0);
        assert_eq!(pool.stats().host_slots, 0);
        assert!(!pool.stats().poisoned);
        assert_eq!(gpu.stats().live_mapped_allocs, 0);
        assert_eq!(gpu.stats().registered_regions, 0);

        // Recover cleanly once HostRegister succeeds again.
        gpu.set_fail_host_register(false);
        let p2 = pool.plan(Some(2), None, 0).unwrap();
        let host_slab = pool
            .load(SlabLoadArgs {
                plan_id: p2.plan_id,
                slab_ptr: vram_slab.as_mut_ptr() as usize,
                gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: hmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: counts.as_mut_ptr() as usize,
                copy_stream: copy,
                ..Default::default()
            })
            .unwrap()
            .expect("recovered load returns host_slab");
        assert_eq!(gpu.stats().live_mapped_allocs, 1);
        pool.unload(&[comp, copy]).unwrap();
        drop(host_slab);
        store.clear_idle().unwrap();
        assert_eq!(gpu.stats().live_mapped_allocs, 0);
        assert_eq!(gpu.stats().registered_regions, 0);
    }

    #[test]
    fn slab_pool_load_coordinates_host_store_pinned_budget_and_rolls_back_on_error() {
        let page = crate::host_memory::os_page_size().max(4096);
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

        // Fill HostStore Tier 2a to 100% of max_pinned_bytes (4 slabs).
        let dense_wids: Vec<WeightId> = (0u8..4)
            .map(|i| store.register_weight(WeightBacking::Memory(Arc::new(vec![i + 1; slab]))))
            .collect();
        let mut dense_dst = vec![0u8; slab];
        for &w in &dense_wids {
            unsafe {
                store
                    .transfer_to_gpu(
                        w,
                        dense_dst.as_mut_ptr() as usize,
                        StreamHandle(1),
                        &ring,
                        true,
                    )
                    .unwrap();
            }
        }
        assert_eq!(store.stats().pinned_reserved_bytes, 4 * slab);
        assert_eq!(store.stats().mapped_pinned_bytes, 0);

        // Build a SlabPool whose hybrid plan needs `2 * slab` mapped host RAM (4 host slots x `page`).
        let stride = page;
        let expert_wids: Vec<WeightId> = (0u8..5)
            .map(|i| store.register_weight(WeightBacking::Memory(Arc::new(vec![0xA0 + i; stride]))))
            .collect();
        let pool = SlabPool::new(store.clone(), ring.clone(), stride).unwrap();
        pool.register_group(0, expert_wids).unwrap();

        let p = pool.plan(Some(2), None, 0).unwrap();
        assert_eq!(p.host_slots, 4); // 3 cold + 1 spare
        assert_eq!(p.total_mapped_host_bytes, 2 * slab);
        let mut vram_slab = vec![0u8; p.vram_slots * stride];
        let mut vmap = vec![-1i32; 5];
        let mut hmap = vec![-1i32; 5];
        let mut counts = vec![0i32; 5];
        let (copy, comp) = (StreamHandle(2), StreamHandle(1));

        // Failed HostRegister during load must roll back mapped_pinned_bytes to 0.
        gpu.set_fail_host_register(true);
        let err = pool
            .load(SlabLoadArgs {
                plan_id: p.plan_id,
                slab_ptr: vram_slab.as_mut_ptr() as usize,
                gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: hmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: counts.as_mut_ptr() as usize,
                copy_stream: copy,
                ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(err, LoaderError::Gpu(_)));
        assert_eq!(store.stats().mapped_pinned_bytes, 0);
        gpu.set_fail_host_register(false);

        // Refill Tier 2a back to `4 * slab`, then perform a successful hybrid load.
        for &w in &dense_wids {
            for _ in 0..2 {
                unsafe {
                    store
                        .transfer_to_gpu(
                            w,
                            dense_dst.as_mut_ptr() as usize,
                            StreamHandle(1),
                            &ring,
                            true,
                        )
                        .unwrap();
                }
            }
        }
        assert_eq!(store.stats().pinned_reserved_bytes, 4 * slab);

        let p2 = pool.plan(Some(2), None, 0).unwrap();
        let host_slab = pool
            .load(SlabLoadArgs {
                plan_id: p2.plan_id,
                slab_ptr: vram_slab.as_mut_ptr() as usize,
                gpu_vram_maps_ptr: vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: hmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: counts.as_mut_ptr() as usize,
                copy_stream: copy,
                ..Default::default()
            })
            .unwrap()
            .expect("hybrid load returns host_slab");

        let st = store.stats();
        assert_eq!(st.mapped_pinned_bytes, 2 * slab);
        assert_eq!(st.pinned_reserved_bytes, 2 * slab);
        assert!(st.pinned_reserved_bytes + st.mapped_pinned_bytes <= st.max_pinned_bytes);

        // Unload while caller still holds `host_slab`: reservation remains accounted until dropped!
        pool.unload(&[comp, copy]).unwrap();
        assert_eq!(store.stats().mapped_pinned_bytes, 2 * slab);
        drop(host_slab);
        assert_eq!(store.stats().mapped_pinned_bytes, 0);
    }
}
