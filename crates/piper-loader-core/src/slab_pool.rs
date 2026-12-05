use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::arena::{
    ArenaBudgetParams, ArenaMode, ArenaPlan, SlabLayoutSummary, plan_fixed_stride, plan_variable,
};
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, MappedHostBuffer, MappedHostLease, StreamHandle};
use crate::host_store::{HostStore, WeightId};
use crate::policy::{EvictionPolicy, ItemKey, PolicyKind, make_policy};
use crate::ticket_ring::TicketRing;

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
    pub scratch_waves: u64,
    pub vram_payload_bytes: usize,
    pub host_payload_bytes: usize,
    pub page_bytes: usize,
    pub num_size_classes: usize,
}

/// Arguments for loading VRAM, optional scratch, optional mapped-host slabs,
/// and optional split variable-byte payload arenas for a planned `plan_id`.
#[derive(Default)]
pub struct SlabLoadArgs {
    pub plan_id: u64,
    pub slab_ptr: usize,
    pub scratch_ptr: usize,
    pub host_slab: Option<Arc<MappedHostBuffer>>,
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

    // Split variable-byte arena buffers & sizing (all 0 / empty in fixed-stride mode).
    vram_payload_ptr: usize,
    vram_payload_bytes: usize,
    scratch_payload_ptr: usize,
    host_payload_offset: usize,
    host_payload_bytes: usize,
    gpu_vram_offsets_ptr: usize,
    gpu_host_offsets_ptr: usize,
    gpu_scratch_offsets_ptr: usize,
    page_bytes: usize,
    max_chunk_bytes: usize,
    num_classes: usize,
    next_plan_id: u64,
    pending_plan: Option<(u64, ArenaPlan)>,

    // Per-class spare host slot for zero-memcpy pipelined `promote()` swaps (len = `num_classes`).
    spare_host_slot: Vec<Option<usize>>,

    // Flat contiguous GPU metadata buffers of length `total_items` (`int32`).
    gpu_vram_maps_ptr: usize,
    gpu_host_maps_ptr: usize,
    gpu_hit_counts_ptr: usize,

    // Flat host mirrors of GPU `vram_slot_map` and `host_slot_map` (length = `total_items`).
    vram_slot_map: Vec<i32>,
    host_slot_map: Vec<i32>,

    // Per-registered-item variable payload metadata (empty in fixed-stride mode).
    item_payload_bytes: Vec<usize>,
    /// Flat per-item relative sub-offsets of length `total_items * num_offset_tables`.
    item_sub_offsets: Vec<usize>,
    /// Per-item size class (length = `total_items`; all `0` in fixed-stride mode).
    item_class: Vec<usize>,

    // Per-VRAM-slot state (length = `max_slots`).
    slot_key: Vec<Option<ItemKey>>,
    slot_pinned: Vec<bool>,
    slot_class: Vec<Option<usize>>,
    vram_slot_chunk_offset: Vec<usize>,
    /// Host mirror of flat `int64[num_offset_tables * max_slots]` GPU VRAM offset tables.
    vram_slot_offsets: Vec<i64>,
    clock_hand: usize,

    // Per-Host-slot arena state (empty in fixed-stride mode).
    host_slot_chunk_offset: Vec<usize>,
    /// Host mirror of flat `int64[num_offset_tables * host_slots]` GPU Host offset tables.
    host_slot_offsets: Vec<i64>,

    // Separate prefill scratch slab state (never touches decode VRAM or policy).
    scratch_reader_ticket: Vec<u64>,
    scratch_active: Vec<bool>,

    groups: HashMap<u32, GroupInfo>,
    group_order: Vec<u32>,
    total_items: usize,

    policy_kind: PolicyKind,
    policy: Box<dyn EvictionPolicy>,

    active_sessions: u32,
    mutating: bool,
    poisoned: bool,
    hits: u64,
    misses: u64,
    evictions: u64,
    promotions: u64,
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
///   Reads GPU `hit_counts` in 1 coalesced D2H, feeds the Rust eviction policy
///   (`s3_fifo`, `w_tinylfu`, `lru`), pipelines D2H/H2D swaps through 1 spare
///   mapped-host slot with **0 CPU memcpys**, and updates both GPU slot maps in
///   place without recapturing graphs. Poisons the pool if any post-mutation
///   DMA fails so stale GPU maps can never execute silently.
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
        policy: PolicyKind,
    ) -> Result<Self> {
        Self::new_with_offsets(host, tickets, record_stride, 0, policy)
    }

    pub fn new_with_offsets(
        host: Arc<HostStore>,
        tickets: Arc<TicketRing>,
        record_stride: usize,
        num_offset_tables: usize,
        policy: PolicyKind,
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
                page_bytes: 0,
                max_chunk_bytes: 0,
                num_classes: 0,
                next_plan_id: 1,
                pending_plan: None,
                spare_host_slot: Vec::new(),
                gpu_vram_maps_ptr: 0,
                gpu_host_maps_ptr: 0,
                gpu_hit_counts_ptr: 0,
                vram_slot_map: Vec::new(),
                host_slot_map: Vec::new(),
                item_payload_bytes: Vec::new(),
                item_sub_offsets: Vec::new(),
                item_class: Vec::new(),
                slot_key: Vec::new(),
                slot_pinned: Vec::new(),
                slot_class: Vec::new(),
                vram_slot_chunk_offset: Vec::new(),
                vram_slot_offsets: Vec::new(),
                clock_hand: 0,
                host_slot_chunk_offset: Vec::new(),
                host_slot_offsets: Vec::new(),
                scratch_reader_ticket: Vec::new(),
                scratch_active: Vec::new(),
                groups: HashMap::new(),
                group_order: Vec::new(),
                total_items: 0,
                policy_kind: policy,
                policy: make_policy(policy, 1),
                active_sessions: 0,
                mutating: false,
                poisoned: false,
                hits: 0,
                misses: 0,
                evictions: 0,
                promotions: 0,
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
        g.vram_slot_map.resize(new_total, -1);
        g.host_slot_map.resize(new_total, -1);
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

    /// Attach VRAM, optional scratch, optional GPU-mapped pinned host slabs, and optional
    /// split payload arenas for the plan staged by [`SlabPool::plan`], populating every item
    /// exclusively into one tier (`1.0x` placement, zero Tier 2a duplication).
    pub fn load(&self, args: SlabLoadArgs) -> Result<()> {
        let SlabLoadArgs {
            plan_id,
            slab_ptr,
            scratch_ptr,
            host_slab,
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
            gid: u32,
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
                || (plan.host_slots > 0) != host_slab.is_some()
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
            if let Some(ref hb) = host_slab
                && (hb.is_closed() || hb.size() < plan.total_mapped_host_bytes)
            {
                return Err(LoaderError::InvalidArgument(format!(
                    "host_slab must be open and at least {}B (got {}B, closed={})",
                    plan.total_mapped_host_bytes,
                    hb.size(),
                    hb.is_closed()
                )));
            }
            let ordered_groups = g
                .group_order
                .iter()
                .map(|&gid| {
                    let gr = &g.groups[&gid];
                    OrderedGroup {
                        gid,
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
        let host_lease = match host_slab {
            Some(ref hb) => Some(Arc::new(hb.lease(None)?)),
            None => None,
        };
        let host_base = host_lease.as_ref().map_or(0, |hl| hl.host_ptr());
        let n_off = setup.num_offset_tables;
        let has_payload = n_off > 0;

        let mut slot_key: Vec<Option<ItemKey>> = vec![None; max_slots];
        let mut new_vram_map = vec![-1i32; setup.total];
        let mut new_host_map = vec![-1i32; setup.total];
        let mut new_vram_offsets = vec![0i64; n_off * max_slots];
        let mut new_host_offsets = vec![0i64; n_off * host_slots];
        let mut last_ticket = 0u64;
        let mut any_dma = false;

        let res: Result<()> = (|| {
            for og in &setup.ordered_groups {
                for (eid, &wid) in og.weights.iter().enumerate() {
                    let flat = og.offset + eid;
                    let key = ItemKey {
                        group: og.gid,
                        item: eid as u32,
                    };
                    match plan.initial_item_slot[flat] {
                        Ok(sid) => {
                            let dst = slab_ptr + sid * setup.stride;
                            any_dma = true;
                            // SAFETY: `slab_ptr` holds `max_slots * stride` bytes on the bound
                            // device; we sync `copy_stream` before returning on success or error.
                            let t = unsafe {
                                self.host.transfer_to_gpu(
                                    wid,
                                    dst,
                                    copy_stream,
                                    &self.tickets,
                                    false,
                                )?
                            };
                            last_ticket = last_ticket.max(t);
                            if has_payload {
                                let pwid = og.payload_weights.as_ref().unwrap()[eid];
                                let chunk_off = plan.vram_slot_chunk_offset[sid];
                                // SAFETY: `chunk_off + payload_bytes <= vram_payload_bytes` by plan.
                                let tp = unsafe {
                                    self.host.transfer_to_gpu(
                                        pwid,
                                        vram_payload_ptr + chunk_off,
                                        copy_stream,
                                        &self.tickets,
                                        false,
                                    )?
                                };
                                last_ticket = last_ticket.max(tp);
                                for p in 0..n_off {
                                    let sub = setup.item_sub_offsets[flat * n_off + p];
                                    new_vram_offsets[p * max_slots + sid] =
                                        (chunk_off + sub) as i64;
                                }
                            }
                            slot_key[sid] = Some(key);
                            new_vram_map[flat] = sid as i32;
                        }
                        Err(hsid) => {
                            // SAFETY: `host_lease` pins `host_base`, `mutating == true` blocks
                            // concurrent access, and `(hsid + 1) * stride <= host_lease.size()`.
                            let dst_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (host_base + hsid * setup.stride) as *mut u8,
                                    setup.stride,
                                )
                            };
                            self.host.populate_weight_into(wid, dst_slice)?;
                            if has_payload {
                                let pwid = og.payload_weights.as_ref().unwrap()[eid];
                                let pbytes = setup.item_payload_bytes[flat];
                                let chunk_off = plan.host_slot_chunk_offset[hsid];
                                // SAFETY: `host_payload_offset + chunk_off + pbytes <= host_lease.size()`.
                                let pdst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (host_base + plan.host_payload_offset + chunk_off)
                                            as *mut u8,
                                        pbytes,
                                    )
                                };
                                self.host.populate_weight_into(pwid, pdst)?;
                                for p in 0..n_off {
                                    let sub = setup.item_sub_offsets[flat * n_off + p];
                                    new_host_offsets[p * host_slots + hsid] =
                                        (chunk_off + sub) as i64;
                                }
                            }
                            new_host_map[flat] = hsid as i32;
                        }
                    }
                }
            }
            for (ptr, bytes) in [
                (gpu_vram_maps_ptr, i32_slice_as_bytes(&new_vram_map)),
                (gpu_host_maps_ptr, i32_slice_as_bytes(&new_host_map)),
                (gpu_vram_offsets_ptr, i64_slice_as_bytes(&new_vram_offsets)),
                (gpu_host_offsets_ptr, i64_slice_as_bytes(&new_host_offsets)),
            ] {
                if ptr != 0 && !bytes.is_empty() {
                    any_dma = true;
                    // SAFETY: Caller-owned GPU buffer sized to match the planned slot/map count.
                    last_ticket = last_ticket.max(unsafe {
                        self.host
                            .copy_slice_to_gpu(bytes, ptr, copy_stream, &self.tickets)?
                    });
                }
            }
            if last_ticket != 0 {
                self.tickets.sync_host(last_ticket)?;
            }
            Ok(())
        })();

        if let Err(err) = res {
            if any_dma {
                let rt = self.tickets.runtime();
                let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id()).ok();
                let _ = rt.stream_synchronize(copy_stream);
            }
            return Err(err);
        }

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
        g.page_bytes = plan.page_bytes;
        g.max_chunk_bytes = plan.max_chunk_bytes;
        g.num_classes = plan.num_classes;
        g.spare_host_slot = plan.spare_host_slot_per_class;
        g.gpu_vram_maps_ptr = gpu_vram_maps_ptr;
        g.gpu_host_maps_ptr = gpu_host_maps_ptr;
        g.gpu_hit_counts_ptr = gpu_hit_counts_ptr;
        g.vram_slot_map = new_vram_map;
        g.host_slot_map = new_host_map;
        g.item_class = plan.item_class;
        g.slot_key = slot_key;
        g.slot_pinned = vec![false; max_slots];
        g.slot_class = plan.vram_slot_class;
        g.vram_slot_chunk_offset = plan.vram_slot_chunk_offset;
        g.vram_slot_offsets = new_vram_offsets;
        g.host_slot_chunk_offset = plan.host_slot_chunk_offset;
        g.host_slot_offsets = new_host_offsets;
        g.clock_hand = 0;
        g.scratch_reader_ticket = vec![0; scratch_slots];
        g.scratch_active = vec![false; scratch_slots];
        g.policy = make_policy(g.policy_kind, max_slots.max(1));
        Ok(())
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

        let mut g = self.inner.lock();
        g.slab_ptr = 0;
        g.max_slots = 0;
        g.scratch_ptr = 0;
        g.scratch_slots = 0;
        g.host_slab = None;
        g.host_slots = 0;
        g.vram_payload_ptr = 0;
        g.vram_payload_bytes = 0;
        g.scratch_payload_ptr = 0;
        g.host_payload_offset = 0;
        g.host_payload_bytes = 0;
        g.gpu_vram_offsets_ptr = 0;
        g.gpu_host_offsets_ptr = 0;
        g.gpu_scratch_offsets_ptr = 0;
        g.page_bytes = 0;
        g.max_chunk_bytes = 0;
        g.num_classes = 0;
        g.spare_host_slot.clear();
        g.gpu_vram_maps_ptr = 0;
        g.gpu_host_maps_ptr = 0;
        g.gpu_hit_counts_ptr = 0;
        g.vram_slot_map.fill(-1);
        g.host_slot_map.fill(-1);
        g.item_class.clear();
        g.slot_key.clear();
        g.slot_pinned.clear();
        g.slot_class.clear();
        g.vram_slot_chunk_offset.clear();
        g.vram_slot_offsets.clear();
        g.host_slot_chunk_offset.clear();
        g.host_slot_offsets.clear();
        g.clock_hand = 0;
        g.scratch_reader_ticket.clear();
        g.scratch_active.clear();
        g.poisoned = false;
        g.policy.reset();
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
    /// replays accesses through the Rust eviction policy, pipelines D2H/H2D
    /// swaps through the spare mapped-host slot (0 CPU memcpys, 1 final sync),
    /// and uploads updated flat GPU slot maps + zeroes `hit_counts`.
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
                || !g.spare_host_slot.iter().any(Option::is_some)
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

        // 2. Round-robin sorted policy replay + same-class swap plan (pure CPU).
        struct PlannedSwap {
            cand_key: ItemKey,
            cand_hsid: usize,
            victim_key: ItemKey,
            victim_vsid: usize,
            victim_dest_hsid: usize,
            vram_payload_off: usize,
            cand_payload_off: usize,
            dest_payload_off: usize,
            victim_payload_bytes: usize,
            cand_payload_bytes: usize,
        }

        let (
            swaps,
            new_vram_map,
            new_host_map,
            new_vram_offsets,
            new_host_offsets,
            new_spares,
            any_nonzero,
            add_hits,
            add_misses,
        ) = {
            let mut g = self.inner.lock();
            let mut accesses: Vec<(ItemKey, bool, u32)> = Vec::new();
            let mut cold_candidates: Vec<(ItemKey, usize, i32)> = Vec::new();
            let mut any_nz = false;
            let mut add_hits = 0u64;
            let mut add_misses = 0u64;

            for &gid in &g.group_order {
                let gr = &g.groups[&gid];
                let off = gr.offset;
                for eid in 0..gr.num_items {
                    let flat = off + eid;
                    let cnt = host_counts[flat];
                    if cnt <= 0 {
                        continue;
                    }
                    any_nz = true;
                    let key = ItemKey {
                        group: gid,
                        item: eid as u32,
                    };
                    let in_vram = g.vram_slot_map[flat] >= 0;
                    accesses.push((key, in_vram, (cnt as u32).min(16)));
                    if in_vram {
                        add_hits += cnt as u64;
                    } else {
                        add_misses += cnt as u64;
                        if g.host_slot_map[flat] >= 0 {
                            cold_candidates.push((key, flat, cnt));
                        }
                    }
                }
            }

            accesses.sort_by_key(|&(k, in_vram, reps)| (reps, in_vram, k.group, k.item));
            let max_reps = accesses.last().map_or(0, |&(_, _, r)| r);
            for round in 0..max_reps {
                for &(key, in_vram, reps) in &accesses {
                    if reps > round {
                        g.policy.on_access(key, in_vram);
                    }
                }
            }

            let mut swaps = Vec::new();
            let mut spares = g.spare_host_slot.clone();
            let mut next_vmap = g.vram_slot_map.clone();
            let mut next_hmap = g.host_slot_map.clone();
            let mut next_voff = g.vram_slot_offsets.clone();
            let mut next_hoff = g.host_slot_offsets.clone();
            let n_off = g.num_offset_tables;
            let max_s = g.max_slots;
            let host_s = g.host_slots;

            if ctx.can_swap && !cold_candidates.is_empty() {
                cold_candidates.sort_by(|a, b| {
                    b.2.cmp(&a.2)
                        .then_with(|| a.0.group.cmp(&b.0.group))
                        .then_with(|| a.0.item.cmp(&b.0.item))
                });
                let mut excluded_vram: HashSet<usize> = HashSet::new();
                for (cand_key, cand_flat, _) in cold_candidates {
                    if swaps.len() >= max_promotions {
                        break;
                    }
                    let cand_hsid = next_hmap[cand_flat];
                    if cand_hsid < 0 {
                        continue;
                    }
                    let cid = g.item_class[cand_flat];
                    let Some(victim_dest_hsid) = spares[cid] else {
                        continue;
                    };
                    let Some((victim_vsid, victim_key)) =
                        pick_promotion_victim(&mut g, cid, &excluded_vram)
                    else {
                        continue;
                    };
                    if !g.policy.should_admit(cand_key, victim_key) {
                        continue;
                    }
                    let victim_flat = g.groups[&victim_key.group].offset + victim_key.item as usize;
                    let cand_hsid = cand_hsid as usize;
                    excluded_vram.insert(victim_vsid);
                    spares[cid] = Some(cand_hsid);

                    next_vmap[cand_flat] = victim_vsid as i32;
                    next_hmap[cand_flat] = -1;
                    next_vmap[victim_flat] = -1;
                    next_hmap[victim_flat] = victim_dest_hsid as i32;

                    let (v_poff, c_poff, d_poff, v_pbytes, c_pbytes) = if ctx.has_payload {
                        let vo = g.vram_slot_chunk_offset[victim_vsid];
                        let co = g.host_slot_chunk_offset[cand_hsid];
                        let doff = g.host_slot_chunk_offset[victim_dest_hsid];
                        for p in 0..n_off {
                            let csub = g.item_sub_offsets[cand_flat * n_off + p];
                            let vsub = g.item_sub_offsets[victim_flat * n_off + p];
                            next_voff[p * max_s + victim_vsid] = (vo + csub) as i64;
                            next_hoff[p * host_s + victim_dest_hsid] = (doff + vsub) as i64;
                        }
                        (
                            vo,
                            co,
                            doff,
                            g.item_payload_bytes[victim_flat],
                            g.item_payload_bytes[cand_flat],
                        )
                    } else {
                        (0, 0, 0, 0, 0)
                    };

                    swaps.push(PlannedSwap {
                        cand_key,
                        cand_hsid,
                        victim_key,
                        victim_vsid,
                        victim_dest_hsid,
                        vram_payload_off: v_poff,
                        cand_payload_off: c_poff,
                        dest_payload_off: d_poff,
                        victim_payload_bytes: v_pbytes,
                        cand_payload_bytes: c_pbytes,
                    });
                }
            }
            (
                swaps, next_vmap, next_hmap, next_voff, next_hoff, spares, any_nz, add_hits,
                add_misses,
            )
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
                for (ptr, bytes) in [
                    (ctx.vram_maps_ptr, i32_slice_as_bytes(&new_vram_map)),
                    (ctx.host_maps_ptr, i32_slice_as_bytes(&new_host_map)),
                    (
                        if ctx.has_payload {
                            ctx.vram_offsets_ptr
                        } else {
                            0
                        },
                        i64_slice_as_bytes(&new_vram_offsets),
                    ),
                    (
                        if ctx.has_payload {
                            ctx.host_offsets_ptr
                        } else {
                            0
                        },
                        i64_slice_as_bytes(&new_host_offsets),
                    ),
                ] {
                    if ptr != 0 && !bytes.is_empty() {
                        any_dma = true;
                        // SAFETY: Caller-owned GPU map/offset buffers sized to match slice lengths.
                        unsafe {
                            self.host
                                .copy_slice_to_gpu(bytes, ptr, copy_stream, &self.tickets)?;
                        }
                    }
                }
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
            if any_dma {
                let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id()).ok();
                let _ = rt.stream_synchronize(copy_stream);
            }
            if vram_mutated {
                self.inner.lock().poisoned = true;
            }
            return Err(err);
        }

        // 4. Atomic metadata commit after GPU + host slabs and GPU slot maps/offsets are synced.
        let promoted = swaps.len();
        let mut g = self.inner.lock();
        g.hits += add_hits;
        g.misses += add_misses;
        if promoted > 0 {
            for sw in &swaps {
                g.slot_key[sw.victim_vsid] = Some(sw.cand_key);
                g.policy.on_evict(sw.victim_key);
            }
            g.vram_slot_map = new_vram_map;
            g.host_slot_map = new_host_map;
            if ctx.has_payload {
                g.vram_slot_offsets = new_vram_offsets;
                g.host_slot_offsets = new_host_offsets;
            }
            g.spare_host_slot = new_spares;
            g.evictions += promoted as u64;
            g.promotions += promoted as u64;
        }
        Ok(promoted)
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
            let sid = g.vram_slot_map[off + eid as usize];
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
                if g.host_slot_map[off + eid as usize] < 0 {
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
                let host_sid = g.host_slot_map[flat] as usize;
                let (pbytes, hpoff, subs) = if has_payload {
                    (
                        g.item_payload_bytes[flat],
                        g.host_slot_chunk_offset[host_sid],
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
                max_chunk_bytes: g.max_chunk_bytes,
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
                let s = g.vram_slot_map[off + eid as usize];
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
        Ok(g.vram_slot_map[gr.offset..gr.offset + gr.num_items].to_vec())
    }

    /// Inspect a group's current host-side `item_id -> mapped_host_slot_id` table.
    pub fn host_slot_map(&self, group_id: u32) -> Result<Vec<i32>> {
        let g = self.inner.lock();
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        Ok(g.host_slot_map[gr.offset..gr.offset + gr.num_items].to_vec())
    }

    #[must_use]
    pub fn stats(&self) -> SlabPoolStats {
        let g = self.inner.lock();
        SlabPoolStats {
            max_slots: g.max_slots,
            host_slots: g.host_slots,
            scratch_slots: g.scratch_slots,
            resident_slots: g.slot_key.iter().filter(|k| k.is_some()).count(),
            pinned_slots: g.slot_pinned.iter().filter(|&&p| p).count(),
            active_sessions: g.active_sessions,
            poisoned: g.poisoned,
            hits: g.hits,
            misses: g.misses,
            evictions: g.evictions,
            promotions: g.promotions,
            scratch_waves: g.scratch_waves,
            vram_payload_bytes: g.vram_payload_bytes,
            host_payload_bytes: g.host_payload_bytes,
            page_bytes: g.page_bytes,
            num_size_classes: g.num_classes,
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

fn ensure_idle(g: &PoolInner, op: &str, allow_poisoned: bool) -> Result<()> {
    if !allow_poisoned && g.poisoned {
        return Err(LoaderError::State(
            "SlabPool is poisoned after a failed GPU operation; call unload() and reload".into(),
        ));
    }
    if g.active_sessions > 0 || g.mutating || g.scratch_active.iter().any(|&a| a) {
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

const PROMOTE_VICTIM_SAMPLE: usize = 64;

fn pick_promotion_victim(
    g: &mut PoolInner,
    target_class: usize,
    excluded_vram: &HashSet<usize>,
) -> Option<(usize, ItemKey)> {
    let n = g.max_slots;
    if n == 0 {
        return None;
    }
    let mut sample: Vec<(usize, ItemKey)> = Vec::with_capacity(n.min(PROMOTE_VICTIM_SAMPLE));
    let mut visited = 0usize;
    while visited < n && sample.len() < PROMOTE_VICTIM_SAMPLE {
        let s = g.clock_hand;
        g.clock_hand = if s + 1 == n { 0 } else { s + 1 };
        visited += 1;
        if g.slot_class[s] != Some(target_class) || g.slot_pinned[s] || excluded_vram.contains(&s) {
            continue;
        }
        if let Some(k) = g.slot_key[s] {
            sample.push((s, k));
        }
    }
    let sid = g.policy.pick_victim(&sample)?;
    g.slot_key[sid].map(|k| (sid, k))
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
        let pool = SlabPool::new(store.clone(), ring, stride, PolicyKind::S3Fifo).unwrap();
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
        let host_slab =
            Arc::new(MappedHostBuffer::alloc(gpu.clone(), p_hyb.total_mapped_host_bytes).unwrap());
        let mut gpu_vmap = vec![-1i32; 6];
        let mut gpu_hmap = vec![-1i32; 6];
        let mut gpu_counts = vec![0i32; 6];

        pool.load(SlabLoadArgs {
            plan_id: p_hyb.plan_id,
            slab_ptr: vram_slab.as_mut_ptr() as usize,
            scratch_ptr: scratch_slab.as_mut_ptr() as usize,
            host_slab: Some(Arc::clone(&host_slab)),
            gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
            gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
            gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
            copy_stream: copy,
            ..Default::default()
        })
        .unwrap();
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
        let pool = SlabPool::new(store, ring, stride, PolicyKind::Lru).unwrap();
        pool.register_group(0, wids).unwrap();

        let mut vram_slab = vec![0u8; 2 * stride];
        let host_slab = Arc::new(MappedHostBuffer::alloc(gpu.clone(), 3 * stride).unwrap());
        let mut gpu_vmap = vec![-1i32; 4];
        let mut gpu_hmap = vec![-1i32; 4];
        let mut gpu_counts = vec![0i32; 4];
        let copy = StreamHandle(2);
        let comp = StreamHandle(1);

        let p1 = pool.plan(Some(2), None, 0).unwrap();
        pool.load(SlabLoadArgs {
            plan_id: p1.plan_id,
            slab_ptr: vram_slab.as_mut_ptr() as usize,
            host_slab: Some(Arc::clone(&host_slab)),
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
            host_slab: Some(Arc::clone(&host_slab)),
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
            let pool = SlabPool::new(store, ring, stride, PolicyKind::S3Fifo).unwrap();
            pool.register_group(0, wids).unwrap();
            let p = pool.plan(Some(2), None, 1).unwrap();
            let host_slab =
                Arc::new(MappedHostBuffer::alloc(gpu.clone(), p.total_mapped_host_bytes).unwrap());
            pool.load(SlabLoadArgs {
                plan_id: p.plan_id,
                slab_ptr: vram_slab.as_mut_ptr() as usize,
                scratch_ptr: scratch_slab.as_mut_ptr() as usize,
                host_slab: Some(host_slab),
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
        let pool = SlabPool::new(store, ring, stride, PolicyKind::S3Fifo).unwrap();
        pool.register_group(0, wids).unwrap();

        let mut vram_slab = vec![0u8; 2 * stride];
        let mut scratch_slab = vec![0u8; stride];
        let host_slab = Arc::new(MappedHostBuffer::alloc(gpu.clone(), 3 * stride).unwrap());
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
                host_slab: Some(Arc::clone(&host_slab)),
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

        let pool = SlabPool::new_with_offsets(store.clone(), ring, meta_stride, 2, PolicyKind::Lru)
            .unwrap();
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
        assert_eq!(
            &v_pay[voff[7] as usize..voff[7] as usize + sizes[7]],
            &payloads[7][..]
        );
        pool.unload(&[comp, copy]).unwrap();

        // 2. Zero-VRAM tight-packed host.
        let p_zero = pool.plan(Some(0), None, 0).unwrap();
        assert_eq!(p_zero.host_payload_bytes, 1536);
        let h_zero =
            Arc::new(MappedHostBuffer::alloc(gpu.clone(), p_zero.total_mapped_host_bytes).unwrap());
        let mut hmap = vec![-1i32; 8];
        let mut hoff = vec![0i64; 2 * p_zero.host_slots];
        pool.load(SlabLoadArgs {
            plan_id: p_zero.plan_id,
            host_slab: Some(Arc::clone(&h_zero)),
            gpu_host_maps_ptr: hmap.as_mut_ptr() as usize,
            copy_stream: copy,
            gpu_host_offsets_ptr: hoff.as_mut_ptr() as usize,
            ..Default::default()
        })
        .unwrap();
        let off7 = hoff[7] as usize;
        let got7 = unsafe {
            std::slice::from_raw_parts(
                (h_zero.host_ptr() + p_zero.host_payload_offset + off7) as *const u8,
                sizes[7],
            )
        };
        assert_eq!(got7, &payloads[7][..]);
        pool.unload(&[comp, copy]).unwrap();

        // 3. HybridPaged: multi-class same-class promote, pinned skipping, sub-offsets, scratch, poison.
        let p = pool.plan(Some(3), None, 2).unwrap();
        assert!(p.is_hybrid && p.vram_slots == 3 && p.host_slots == 7);
        let mut v_meta = vec![0u8; p.vram_slots * meta_stride];
        let mut v_pay = vec![0u8; p.vram_payload_bytes];
        let mut sc_meta = vec![0u8; p.scratch_slots * meta_stride];
        let mut sc_pay = vec![0u8; p.scratch_payload_bytes];
        let host_slab =
            Arc::new(MappedHostBuffer::alloc(gpu.clone(), p.total_mapped_host_bytes).unwrap());
        let mut vmap = vec![-1i32; 8];
        let mut hmap = vec![-1i32; 8];
        let mut counts = vec![0i32; 8];
        let mut voff = vec![0i64; 2 * p.vram_slots];
        let mut hoff = vec![0i64; 2 * p.host_slots];
        let mut scoff = vec![0i64; 2 * p.scratch_slots];

        pool.load(SlabLoadArgs {
            plan_id: p.plan_id,
            slab_ptr: v_meta.as_mut_ptr() as usize,
            scratch_ptr: sc_meta.as_mut_ptr() as usize,
            host_slab: Some(Arc::clone(&host_slab)),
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
        .unwrap();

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
}
