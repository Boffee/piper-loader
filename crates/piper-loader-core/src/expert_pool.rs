use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, MappedHostBuffer, MappedHostLease, StreamHandle};
use crate::host_store::{HostStore, WeightId};
use crate::policy::{ExpertKey, ExpertPolicy, PolicyKind, make_policy};
use crate::ticket_ring::TicketRing;

/// Result of partitioning VRAM hits or staging a prefill scratch wave.
#[derive(Debug, Clone)]
pub struct ExpertWaveResult {
    /// `(expert_id, slot_id)` pairs ready to execute on `compute_stream`.
    pub pairs: Vec<(u32, u32)>,
    /// Remaining experts not included in this wave.
    pub remaining: Vec<u32>,
}

/// Snapshot of `ExpertPool` placement and execution counters.
#[derive(Debug, Clone, Default)]
pub struct ExpertPoolStats {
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
}

/// Arguments for loading VRAM, optional scratch, and optional mapped-host slabs.
pub struct ExpertLoadArgs {
    pub slab_ptr: usize,
    pub max_slots: usize,
    pub scratch_ptr: usize,
    pub scratch_slots: usize,
    pub host_slab: Option<Arc<MappedHostBuffer>>,
    pub host_slots: usize,
    pub gpu_vram_maps_ptr: usize,
    pub gpu_host_maps_ptr: usize,
    pub gpu_hit_counts_ptr: usize,
    pub copy_stream: StreamHandle,
}

struct GroupInfo {
    offset: usize,
    num_experts: usize,
    weights: Vec<WeightId>,
}

struct PoolInner {
    record_stride: usize,
    slab_ptr: usize,
    max_slots: usize,
    scratch_ptr: usize,
    scratch_slots: usize,

    // Exclusive GPU-mapped pinned host slab (`1.0x` placement + 1 spare slot when hybrid).
    host_slab: Option<Arc<MappedHostLease>>,
    host_slots: usize,
    spare_host_slot: Option<usize>,

    // Flat contiguous GPU metadata buffers of length `total_experts` (`int32`).
    gpu_vram_maps_ptr: usize,
    gpu_host_maps_ptr: usize,
    gpu_hit_counts_ptr: usize,

    // Flat host mirrors of GPU `vram_slot_map` and `host_slot_map` (length = `total_experts`).
    vram_slot_map: Vec<i32>,
    host_slot_map: Vec<i32>,

    // Per-VRAM-slot state (length = `max_slots`).
    slot_key: Vec<Option<ExpertKey>>,
    slot_pinned: Vec<bool>,
    clock_hand: usize,

    // Separate prefill scratch slab state (never touches decode VRAM or policy).
    scratch_reader_ticket: Vec<u64>,
    scratch_active: Vec<bool>,

    groups: HashMap<u32, GroupInfo>,
    group_order: Vec<u32>,
    total_experts: usize,

    policy_kind: PolicyKind,
    policy: Box<dyn ExpertPolicy>,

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
}

struct MutationGuard<'a> {
    inner: &'a Mutex<PoolInner>,
}

impl Drop for MutationGuard<'_> {
    fn drop(&mut self) {
        self.inner.lock().mutating = false;
    }
}

/// Exclusive VRAM + GPU-mapped pinned host MoE expert pool.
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
///   Streams non-VRAM experts directly from pinned `host_slab` into a tiny VRAM
///   scratch slab with 0 disk reads and 0 decode-VRAM eviction.
pub struct ExpertPool {
    host: Arc<HostStore>,
    tickets: Arc<TicketRing>,
    inner: Mutex<PoolInner>,
}

impl ExpertPool {
    pub fn new(
        host: Arc<HostStore>,
        tickets: Arc<TicketRing>,
        record_stride: usize,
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
                slab_ptr: 0,
                max_slots: 0,
                scratch_ptr: 0,
                scratch_slots: 0,
                host_slab: None,
                host_slots: 0,
                spare_host_slot: None,
                gpu_vram_maps_ptr: 0,
                gpu_host_maps_ptr: 0,
                gpu_hit_counts_ptr: 0,
                vram_slot_map: Vec::new(),
                host_slot_map: Vec::new(),
                slot_key: Vec::new(),
                slot_pinned: Vec::new(),
                clock_hand: 0,
                scratch_reader_ticket: Vec::new(),
                scratch_active: Vec::new(),
                groups: HashMap::new(),
                group_order: Vec::new(),
                total_experts: 0,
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

    /// Register one MoE layer's 1-DMA packed expert records while unloaded.
    pub fn register_group(&self, group_id: u32, expert_weights: Vec<WeightId>) -> Result<()> {
        if expert_weights.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "expert_weights must be non-empty".into(),
            ));
        }
        let mut g = self.inner.lock();
        if g.is_loaded() || g.mutating || g.poisoned {
            return Err(LoaderError::State(
                "cannot register_group while ExpertPool is loaded; call unload() first".into(),
            ));
        }
        if g.groups.contains_key(&group_id) {
            return Err(LoaderError::InvalidArgument(format!(
                "group_id {group_id} already registered"
            )));
        }
        for &wid in &expert_weights {
            let nbytes = self.host.weight_nbytes(wid)?;
            if nbytes > g.record_stride {
                return Err(LoaderError::InvalidArgument(format!(
                    "expert weight {nbytes}B exceeds record_stride {}B",
                    g.record_stride
                )));
            }
        }
        let num_experts = expert_weights.len();
        let offset = g.total_experts;
        let new_total = offset.checked_add(num_experts).ok_or_else(|| {
            LoaderError::InvalidArgument("total registered experts overflow".into())
        })?;
        g.groups.insert(
            group_id,
            GroupInfo {
                offset,
                num_experts,
                weights: expert_weights,
            },
        );
        g.group_order.push(group_id);
        g.total_experts = new_total;
        g.vram_slot_map.resize(new_total, -1);
        g.host_slot_map.resize(new_total, -1);
        Ok(())
    }

    /// Attach VRAM, optional scratch, and optional GPU-mapped pinned host slabs
    /// and populate every registered expert directly into exactly one tier
    /// (`1.0x` placement, zero Tier 2a duplication).
    ///
    /// - Full VRAM (`max_slots >= total_experts`): `host_slots == 0`,
    ///   `gpu_host_maps_ptr == 0`, `gpu_hit_counts_ptr == 0`.
    /// - 0-VRAM (`max_slots == 0`): `host_slots == total_experts`,
    ///   `gpu_vram_maps_ptr == 0`, `gpu_hit_counts_ptr == 0`.
    /// - Hybrid (`0 < max_slots < total_experts`): `host_slots == (total_experts - max_slots) + 1`
    ///   (1 spare slot enables zero-memcpy pipelined `promote()` swaps).
    pub fn load(&self, args: ExpertLoadArgs) -> Result<()> {
        let ExpertLoadArgs {
            slab_ptr,
            max_slots,
            scratch_ptr,
            scratch_slots,
            host_slab,
            host_slots,
            gpu_vram_maps_ptr,
            gpu_host_maps_ptr,
            gpu_hit_counts_ptr,
            copy_stream,
        } = args;

        if (max_slots > 0) != (slab_ptr != 0) {
            return Err(LoaderError::InvalidArgument(
                "max_slots and slab_ptr must either both be zero or both non-zero".into(),
            ));
        }
        if (scratch_slots > 0) != (scratch_ptr != 0) {
            return Err(LoaderError::InvalidArgument(
                "scratch_slots and scratch_ptr must either both be zero or both non-zero".into(),
            ));
        }
        if (host_slots > 0) != host_slab.is_some() {
            return Err(LoaderError::InvalidArgument(
                "host_slots and host_slab must either both be empty or both provided".into(),
            ));
        }

        let (stride, total, spare_slot, ordered_groups) = {
            let mut g = self.inner.lock();
            if g.is_loaded() || g.mutating || g.poisoned {
                return Err(LoaderError::State(
                    "ExpertPool is already loaded or poisoned; call unload() first".into(),
                ));
            }
            if g.total_experts == 0 {
                return Err(LoaderError::InvalidArgument(
                    "load requires at least one registered group".into(),
                ));
            }
            let total = g.total_experts;
            let cold = total.saturating_sub(max_slots);
            let is_hybrid = max_slots > 0 && cold > 0;
            let expected_host_slots = if is_hybrid { cold + 1 } else { cold };
            if host_slots != expected_host_slots {
                return Err(LoaderError::InvalidArgument(format!(
                    "load expects host_slots={expected_host_slots} for total_experts={total}, max_slots={max_slots}; got {host_slots}"
                )));
            }
            if (max_slots > 0) != (gpu_vram_maps_ptr != 0) {
                return Err(LoaderError::InvalidArgument(
                    "gpu_vram_maps_ptr must be non-null iff max_slots > 0".into(),
                ));
            }
            if (host_slots > 0) != (gpu_host_maps_ptr != 0) {
                return Err(LoaderError::InvalidArgument(
                    "gpu_host_maps_ptr must be non-null iff host_slots > 0".into(),
                ));
            }
            if is_hybrid != (gpu_hit_counts_ptr != 0) {
                return Err(LoaderError::InvalidArgument(
                    "gpu_hit_counts_ptr must be non-null iff both max_slots > 0 and host_slots > 0"
                        .into(),
                ));
            }
            if let Some(ref hb) = host_slab {
                let required = host_slots.checked_mul(g.record_stride).ok_or_else(|| {
                    LoaderError::InvalidArgument("host_slots * record_stride overflow".into())
                })?;
                if hb.is_closed() || hb.size() < required {
                    return Err(LoaderError::InvalidArgument(format!(
                        "host_slab must be open and at least {required}B (got {}B, closed={})",
                        hb.size(),
                        hb.is_closed()
                    )));
                }
            }
            let ordered: Vec<(u32, usize, Vec<WeightId>)> = g
                .group_order
                .iter()
                .map(|&gid| {
                    let gr = &g.groups[&gid];
                    (gid, gr.offset, gr.weights.clone())
                })
                .collect();
            let spare = is_hybrid.then_some(cold);
            g.mutating = true;
            (g.record_stride, total, spare, ordered)
        };
        let _mut_guard = MutationGuard { inner: &self.inner };

        let host_lease = match host_slab {
            Some(ref hb) => Some(Arc::new(hb.lease(None)?)),
            None => None,
        };
        let host_base = host_lease.as_ref().map_or(0, |hl| hl.host_ptr());

        let mut slot_key: Vec<Option<ExpertKey>> = vec![None; max_slots];
        let mut new_vram_map = vec![-1i32; total];
        let mut new_host_map = vec![-1i32; total];

        let mut next_vram = 0usize;
        let mut next_host = 0usize;
        let mut last_ticket = 0u64;
        let mut any_dma = false;

        let res: Result<()> = (|| {
            for (gid, offset, weights) in &ordered_groups {
                for (eid, &wid) in weights.iter().enumerate() {
                    let flat = offset + eid;
                    let key = ExpertKey {
                        group: *gid,
                        expert: eid as u32,
                    };
                    if next_vram < max_slots {
                        let sid = next_vram;
                        next_vram += 1;
                        let dst = slab_ptr + sid * stride;
                        any_dma = true;
                        // SAFETY: `slab_ptr` holds `max_slots * stride` bytes on the ring's
                        // bound device, and we sync `copy_stream` before returning on success/error.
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
                        slot_key[sid] = Some(key);
                        new_vram_map[flat] = sid as i32;
                    } else {
                        let hsid = next_host;
                        next_host += 1;
                        // SAFETY: `host_lease` pins the buffer against concurrent `close()`/`zero()`,
                        // `mutating == true` blocks concurrent pool access, and
                        // `(hsid + 1) * stride <= host_lease.size()`.
                        let dst_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                (host_base + hsid * stride) as *mut u8,
                                stride,
                            )
                        };
                        self.host.populate_weight_into(wid, dst_slice)?;
                        new_host_map[flat] = hsid as i32;
                    }
                }
            }
            if gpu_vram_maps_ptr != 0 {
                any_dma = true;
                // SAFETY: `gpu_vram_maps_ptr` is a caller-owned `int32[total]` GPU buffer.
                last_ticket = last_ticket.max(unsafe {
                    self.host.copy_slice_to_gpu(
                        i32_slice_as_bytes(&new_vram_map),
                        gpu_vram_maps_ptr,
                        copy_stream,
                        &self.tickets,
                    )?
                });
            }
            if gpu_host_maps_ptr != 0 {
                any_dma = true;
                // SAFETY: `gpu_host_maps_ptr` is a caller-owned `int32[total]` GPU buffer.
                last_ticket = last_ticket.max(unsafe {
                    self.host.copy_slice_to_gpu(
                        i32_slice_as_bytes(&new_host_map),
                        gpu_host_maps_ptr,
                        copy_stream,
                        &self.tickets,
                    )?
                });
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
        g.spare_host_slot = spare_slot;
        g.gpu_vram_maps_ptr = gpu_vram_maps_ptr;
        g.gpu_host_maps_ptr = gpu_host_maps_ptr;
        g.gpu_hit_counts_ptr = gpu_hit_counts_ptr;
        g.vram_slot_map = new_vram_map;
        g.host_slot_map = new_host_map;
        g.slot_key = slot_key;
        g.slot_pinned = vec![false; max_slots];
        g.clock_hand = 0;
        g.scratch_reader_ticket = vec![0; scratch_slots];
        g.scratch_active = vec![false; scratch_slots];
        g.policy = make_policy(g.policy_kind, max_slots.max(1));
        Ok(())
    }

    /// Release all GPU slabs, mapped host lease, and poisoned state at a step
    /// boundary while keeping registered expert records intact.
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
        g.spare_host_slot = None;
        g.gpu_vram_maps_ptr = 0;
        g.gpu_host_maps_ptr = 0;
        g.gpu_hit_counts_ptr = 0;
        g.vram_slot_map.fill(-1);
        g.host_slot_map.fill(-1);
        g.slot_key.clear();
        g.slot_pinned.clear();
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
        let (
            stride,
            total,
            slab_ptr,
            host_lease,
            host_base,
            spare_init,
            vram_maps_ptr,
            host_maps_ptr,
            hit_counts_ptr,
            can_swap,
        ) = {
            let mut g = self.inner.lock();
            ensure_idle(&g, "promote", false)?;
            if !g.is_loaded() {
                return Err(LoaderError::State(
                    "ExpertPool is not loaded; call load() first".into(),
                ));
            }
            let (Some(hl), Some(spare)) = (g.host_slab.as_ref().map(Arc::clone), g.spare_host_slot)
            else {
                return Ok(0);
            };
            if g.max_slots == 0 || g.gpu_hit_counts_ptr == 0 {
                return Ok(0);
            }
            let h_base = hl.host_ptr();
            if h_base == 0 {
                return Err(LoaderError::State("mapped host slab is closed".into()));
            }
            g.mutating = true;
            (
                g.record_stride,
                g.total_experts,
                g.slab_ptr,
                hl,
                h_base,
                spare,
                g.gpu_vram_maps_ptr,
                g.gpu_host_maps_ptr,
                g.gpu_hit_counts_ptr,
                max_promotions > 0,
            )
        };
        let _mut_guard = MutationGuard { inner: &self.inner };
        let _host_keepalive = host_lease;

        let rt = self.tickets.runtime();
        self.tickets.sync_all()?;
        {
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
            rt.stream_synchronize(compute_stream)?;
            rt.stream_synchronize(copy_stream)?;
        }

        // 1. Single coalesced D2H read of flat `int32[total]` hit_counts.
        let mut host_counts = vec![0i32; total];
        {
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
            let d2h_res: Result<()> = (|| {
                // SAFETY: Streams/tickets were synchronized above, `hit_counts_ptr` is a valid
                // `int32[total]` GPU buffer, and we sync `copy_stream` before `host_counts` drops.
                unsafe {
                    rt.memcpy_d2h_async(
                        host_counts.as_mut_ptr().cast::<u8>(),
                        hit_counts_ptr,
                        total * std::mem::size_of::<i32>(),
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

        // 2. Round-robin sorted policy replay + swap plan (pure CPU).
        struct PlannedSwap {
            cand_key: ExpertKey,
            cand_hsid: usize,
            victim_key: ExpertKey,
            victim_vsid: usize,
            victim_dest_hsid: usize,
        }

        let (swaps, new_vram_map, new_host_map, new_spare, any_nonzero, add_hits, add_misses) = {
            let mut g = self.inner.lock();
            let mut accesses: Vec<(ExpertKey, bool, u32)> = Vec::new();
            let mut cold_candidates: Vec<(ExpertKey, usize, i32)> = Vec::new();
            let mut any_nz = false;
            let mut add_hits = 0u64;
            let mut add_misses = 0u64;

            for &gid in &g.group_order {
                let gr = &g.groups[&gid];
                let off = gr.offset;
                for eid in 0..gr.num_experts {
                    let flat = off + eid;
                    let cnt = host_counts[flat];
                    if cnt <= 0 {
                        continue;
                    }
                    any_nz = true;
                    let key = ExpertKey {
                        group: gid,
                        expert: eid as u32,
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

            accesses.sort_by_key(|&(k, in_vram, reps)| (reps, in_vram, k.group, k.expert));
            let max_reps = accesses.last().map_or(0, |&(_, _, r)| r);
            for round in 0..max_reps {
                for &(key, in_vram, reps) in &accesses {
                    if reps > round {
                        g.policy.on_access(key, in_vram);
                    }
                }
            }

            let mut swaps = Vec::new();
            let mut spare = spare_init;
            let mut next_vmap = g.vram_slot_map.clone();
            let mut next_hmap = g.host_slot_map.clone();

            if can_swap && !cold_candidates.is_empty() {
                cold_candidates.sort_by(|a, b| {
                    b.2.cmp(&a.2)
                        .then_with(|| a.0.group.cmp(&b.0.group))
                        .then_with(|| a.0.expert.cmp(&b.0.expert))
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
                    let Some((victim_vsid, victim_key)) =
                        pick_promotion_victim(&mut g, &excluded_vram)
                    else {
                        break;
                    };
                    if !g.policy.should_admit(cand_key, victim_key) {
                        continue;
                    }
                    let victim_flat =
                        g.groups[&victim_key.group].offset + victim_key.expert as usize;
                    let cand_hsid = cand_hsid as usize;
                    excluded_vram.insert(victim_vsid);
                    let victim_dest_hsid = spare;
                    spare = cand_hsid;

                    next_vmap[cand_flat] = victim_vsid as i32;
                    next_hmap[cand_flat] = -1;
                    next_vmap[victim_flat] = -1;
                    next_hmap[victim_flat] = victim_dest_hsid as i32;

                    swaps.push(PlannedSwap {
                        cand_key,
                        cand_hsid,
                        victim_key,
                        victim_vsid,
                        victim_dest_hsid,
                    });
                }
            }
            (
                swaps, next_vmap, next_hmap, spare, any_nz, add_hits, add_misses,
            )
        };

        if swaps.is_empty() && !any_nonzero {
            return Ok(0);
        }

        // 3. Single async pipeline on `copy_stream`: D2H victim -> spare, H2D cand -> VRAM,
        // upload flat GPU slot maps, zero flat `hit_counts`, and sync ONCE.
        let mut any_dma = false;
        let mut vram_mutated = false;
        let zeros = if any_nonzero {
            vec![0i32; total]
        } else {
            Vec::new()
        };

        let pipe_res: Result<()> = (|| {
            {
                let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
                for sw in &swaps {
                    let vram_addr = slab_ptr + sw.victim_vsid * stride;
                    let dest_addr = host_base + sw.victim_dest_hsid * stride;
                    let cand_addr = host_base + sw.cand_hsid * stride;
                    any_dma = true;
                    // SAFETY: Streams are quiesced, `_host_keepalive` pins `host_base`,
                    // `victim_dest_hsid` is free on `copy_stream` (ordered strictly after any
                    // prior swap's H2D reading that slot), and `stride` fits within both slabs.
                    unsafe {
                        rt.memcpy_d2h_async(dest_addr as *mut u8, vram_addr, stride, copy_stream)?;
                    }
                    vram_mutated = true;
                    // SAFETY: Same FIFO `copy_stream` guarantees D2H above finishes reading
                    // `vram_addr` before H2D overwrites it from pinned `cand_addr`.
                    unsafe {
                        rt.memcpy_h2d_async(
                            vram_addr,
                            cand_addr as *const u8,
                            stride,
                            copy_stream,
                        )?;
                    }
                }
            }

            if !swaps.is_empty() {
                any_dma = true;
                // SAFETY: `vram_maps_ptr` and `host_maps_ptr` are valid `int32[total]` GPU buffers.
                unsafe {
                    self.host.copy_slice_to_gpu(
                        i32_slice_as_bytes(&new_vram_map),
                        vram_maps_ptr,
                        copy_stream,
                        &self.tickets,
                    )?;
                    self.host.copy_slice_to_gpu(
                        i32_slice_as_bytes(&new_host_map),
                        host_maps_ptr,
                        copy_stream,
                        &self.tickets,
                    )?;
                }
            }
            if any_nonzero {
                any_dma = true;
                // SAFETY: `hit_counts_ptr` is a valid `int32[total]` GPU buffer.
                unsafe {
                    self.host.copy_slice_to_gpu(
                        i32_slice_as_bytes(&zeros),
                        hit_counts_ptr,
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

        // 4. Atomic metadata commit after GPU + host slabs and GPU slot maps are fully synced.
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
            g.spare_host_slot = Some(new_spare);
            g.evictions += promoted as u64;
            g.promotions += promoted as u64;
        }
        Ok(promoted)
    }

    /// Partition `active_expert_ids` into immediately executable VRAM hits and
    /// remaining non-VRAM experts (prefill `waves()` entry point).
    ///
    /// When `pairs` is non-empty, acquires a session lock that the caller must
    /// release via [`ExpertPool::end_session`] after launching the hit wave.
    pub fn acquire_vram_hits(
        &self,
        group_id: u32,
        active_expert_ids: &[u32],
    ) -> Result<ExpertWaveResult> {
        let mut g = self.inner.lock();
        ensure_ready(&g)?;
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        let off = gr.offset;
        let num_e = gr.num_experts;

        let mut pairs = Vec::new();
        let mut remaining = Vec::new();
        let mut seen = HashSet::new();
        for &eid in active_expert_ids {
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
        Ok(ExpertWaveResult { pairs, remaining })
    }

    /// Stage non-VRAM experts into the prefill scratch slab (direct pinned-host
    /// DMA from `host_slab` with 0 disk reads; never evicts decode VRAM).
    pub fn stage_scratch(
        &self,
        group_id: u32,
        expert_ids: &[u32],
        copy_stream: StreamHandle,
        compute_stream: StreamHandle,
    ) -> Result<ExpertWaveResult> {
        let (staged, remaining, scratch_ptr, stride, host_lease) = {
            let mut g = self.inner.lock();
            ensure_ready(&g)?;
            if g.scratch_slots == 0 || g.scratch_ptr == 0 {
                return Err(LoaderError::Capacity(
                    "prefill scratch waves require scratch_slots > 0".into(),
                ));
            }
            let gr = g.groups.get(&group_id).ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown group_id {group_id}"))
            })?;
            let off = gr.offset;
            let num_e = gr.num_experts;
            let weights = gr.weights.clone();

            let mut staged: Vec<(u32, usize, WeightId, Option<usize>, u64)> = Vec::new();
            let mut remaining = Vec::new();
            let mut seen = HashSet::new();
            for &eid in expert_ids {
                if (eid as usize) >= num_e || !seen.insert(eid) {
                    continue;
                }
                let Some(ss) = (0..g.scratch_slots).find(|&s| !g.scratch_active[s]) else {
                    remaining.push(eid);
                    continue;
                };
                g.scratch_active[ss] = true;
                let prev_reader = g.scratch_reader_ticket[ss];
                let hsid = g.host_slot_map[off + eid as usize];
                let mapped_sid = (hsid >= 0).then_some(hsid as usize);
                staged.push((eid, ss, weights[eid as usize], mapped_sid, prev_reader));
            }
            if !staged.is_empty() {
                g.scratch_waves += 1;
            }
            (
                staged,
                remaining,
                g.scratch_ptr,
                g.record_stride,
                g.host_slab.clone(),
            )
        };

        let mut any_dma = false;
        let copy_res: Result<()> = (|| {
            let mut max_t = 0u64;
            for &(_eid, ss, wid, mapped_sid, prev_reader) in &staged {
                self.tickets.wait_on_stream(copy_stream, prev_reader)?;
                let dst = scratch_ptr + ss * stride;
                let t = if let (Some(h_sid), Some(hl)) = (mapped_sid, host_lease.as_ref()) {
                    let host_base = hl.host_ptr();
                    let rt = self.tickets.runtime();
                    let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
                    any_dma = true;
                    // SAFETY: `hl` pins `host_base` against `close()`/`zero()`, `scratch_active[ss]`
                    // blocks concurrent `promote()`/`unload()`, and `(h_sid + 1) * stride <= hl.size()`.
                    unsafe {
                        rt.memcpy_h2d_async(
                            dst,
                            (host_base + h_sid * stride) as *const u8,
                            stride,
                            copy_stream,
                        )?;
                    }
                    self.tickets.stamp(copy_stream)?
                } else {
                    any_dma = true;
                    // SAFETY: `dst` is a valid scratch slot buffer on the ring's bound device.
                    unsafe {
                        self.host
                            .transfer_to_gpu(wid, dst, copy_stream, &self.tickets, false)?
                    }
                };
                max_t = max_t.max(t);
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
            for &(_, ss, _, _, _) in &staged {
                if ss < g.scratch_active.len() {
                    g.scratch_active[ss] = false;
                }
            }
            return Err(err);
        }

        Ok(ExpertWaveResult {
            pairs: staged
                .into_iter()
                .map(|(eid, ss, _, _, _)| (eid, ss as u32))
                .collect(),
            remaining,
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
    pub fn pin_experts(&self, group_id: u32, expert_ids: &[u32]) -> Result<usize> {
        self.set_pin_state(group_id, expert_ids, true)
    }

    /// Unlock previously pinned VRAM-resident experts.
    pub fn unpin_experts(&self, group_id: u32, expert_ids: &[u32]) -> Result<usize> {
        self.set_pin_state(group_id, expert_ids, false)
    }

    fn set_pin_state(&self, group_id: u32, expert_ids: &[u32], pinned: bool) -> Result<usize> {
        let mut g = self.inner.lock();
        if g.mutating || g.poisoned {
            return Err(LoaderError::State(
                "cannot pin/unpin experts while ExpertPool is mutating or poisoned".into(),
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
        let num_e = gr.num_experts;
        let sids: Vec<usize> = expert_ids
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

    /// Inspect a group's current host-side `expert_id -> vram_slot_id` table.
    pub fn vram_slot_map(&self, group_id: u32) -> Result<Vec<i32>> {
        let g = self.inner.lock();
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        Ok(g.vram_slot_map[gr.offset..gr.offset + gr.num_experts].to_vec())
    }

    /// Inspect a group's current host-side `expert_id -> mapped_host_slot_id` table.
    pub fn host_slot_map(&self, group_id: u32) -> Result<Vec<i32>> {
        let g = self.inner.lock();
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        Ok(g.host_slot_map[gr.offset..gr.offset + gr.num_experts].to_vec())
    }

    #[must_use]
    pub fn stats(&self) -> ExpertPoolStats {
        let g = self.inner.lock();
        ExpertPoolStats {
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
        }
    }
}

impl Drop for ExpertPool {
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
            "ExpertPool is poisoned after a failed GPU operation; call unload() and reload".into(),
        ));
    }
    if g.mutating {
        return Err(LoaderError::State(
            "ExpertPool is currently mutating; retry after load/promote finishes".into(),
        ));
    }
    if !g.is_loaded() {
        return Err(LoaderError::State(
            "ExpertPool is not loaded; call load() first".into(),
        ));
    }
    Ok(())
}

fn ensure_idle(g: &PoolInner, op: &str, allow_poisoned: bool) -> Result<()> {
    if !allow_poisoned && g.poisoned {
        return Err(LoaderError::State(
            "ExpertPool is poisoned after a failed GPU operation; call unload() and reload".into(),
        ));
    }
    if g.active_sessions > 0 || g.mutating || g.scratch_active.iter().any(|&a| a) {
        return Err(LoaderError::State(format!(
            "cannot {op} ExpertPool while session, wave, or promote is active"
        )));
    }
    Ok(())
}

#[inline]
fn i32_slice_as_bytes(s: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding or invalid bit patterns; `&[u8]` shares `s`'s lifetime.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

const PROMOTE_VICTIM_SAMPLE: usize = 64;

fn pick_promotion_victim(
    g: &mut PoolInner,
    excluded_vram: &HashSet<usize>,
) -> Option<(usize, ExpertKey)> {
    let n = g.max_slots;
    if n == 0 {
        return None;
    }
    let mut sample: Vec<(usize, ExpertKey)> = Vec::with_capacity(n.min(PROMOTE_VICTIM_SAMPLE));
    let mut visited = 0usize;
    while visited < n && sample.len() < PROMOTE_VICTIM_SAMPLE {
        let s = g.clock_hand;
        g.clock_hand = if s + 1 == n { 0 } else { s + 1 };
        visited += 1;
        if g.slot_pinned[s] || excluded_vram.contains(&s) {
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
        let pool = ExpertPool::new(store.clone(), ring, stride, PolicyKind::S3Fifo).unwrap();
        pool.register_group(0, wids).unwrap();

        let copy = StreamHandle(2);
        let comp = StreamHandle(1);

        // 1. Full-VRAM mode (`host_slots == 0`, zero host slab or hit counts).
        let mut full_slab = vec![0u8; 6 * stride];
        let mut full_vmap = vec![-1i32; 6];
        pool.load(ExpertLoadArgs {
            slab_ptr: full_slab.as_mut_ptr() as usize,
            max_slots: 6,
            scratch_ptr: 0,
            scratch_slots: 0,
            host_slab: None,
            host_slots: 0,
            gpu_vram_maps_ptr: full_vmap.as_mut_ptr() as usize,
            gpu_host_maps_ptr: 0,
            gpu_hit_counts_ptr: 0,
            copy_stream: copy,
        })
        .unwrap();
        assert_eq!(full_vmap, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(pool.promote(4, copy, comp).unwrap(), 0);
        pool.begin_session().unwrap();
        assert!(pool.unload(&[comp, copy]).is_err());
        pool.end_session(comp).unwrap();
        pool.unload(&[comp, copy]).unwrap();

        // 2. Hybrid mode: 2 VRAM slots + (4 cold + 1 spare = 5) mapped host slots.
        let mut vram_slab = vec![0u8; 2 * stride];
        let mut scratch_slab = vec![0u8; 2 * stride];
        let host_slab = Arc::new(MappedHostBuffer::alloc(gpu.clone(), 5 * stride).unwrap());
        let mut gpu_vmap = vec![-1i32; 6];
        let mut gpu_hmap = vec![-1i32; 6];
        let mut gpu_counts = vec![0i32; 6];

        pool.load(ExpertLoadArgs {
            slab_ptr: vram_slab.as_mut_ptr() as usize,
            max_slots: 2,
            scratch_ptr: scratch_slab.as_mut_ptr() as usize,
            scratch_slots: 2,
            host_slab: Some(Arc::clone(&host_slab)),
            host_slots: 5,
            gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
            gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
            gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
            copy_stream: copy,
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
        let pool = ExpertPool::new(store, ring, stride, PolicyKind::Lru).unwrap();
        pool.register_group(0, wids).unwrap();

        let mut vram_slab = vec![0u8; 2 * stride];
        let host_slab = Arc::new(MappedHostBuffer::alloc(gpu.clone(), 3 * stride).unwrap());
        let mut gpu_vmap = vec![-1i32; 4];
        let mut gpu_hmap = vec![-1i32; 4];
        let mut gpu_counts = vec![0i32; 4];
        let copy = StreamHandle(2);
        let comp = StreamHandle(1);

        pool.load(ExpertLoadArgs {
            slab_ptr: vram_slab.as_mut_ptr() as usize,
            max_slots: 2,
            scratch_ptr: 0,
            scratch_slots: 0,
            host_slab: Some(Arc::clone(&host_slab)),
            host_slots: 3,
            gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
            gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
            gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
            copy_stream: copy,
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
        pool.load(ExpertLoadArgs {
            slab_ptr: vram_slab.as_mut_ptr() as usize,
            max_slots: 2,
            scratch_ptr: 0,
            scratch_slots: 0,
            host_slab: Some(Arc::clone(&host_slab)),
            host_slots: 3,
            gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
            gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
            gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
            copy_stream: copy,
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
            let pool = ExpertPool::new(store, ring, stride, PolicyKind::S3Fifo).unwrap();
            pool.register_group(0, wids).unwrap();
            let host_slab = Arc::new(MappedHostBuffer::alloc(gpu.clone(), 3 * stride).unwrap());
            pool.load(ExpertLoadArgs {
                slab_ptr: vram_slab.as_mut_ptr() as usize,
                max_slots: 2,
                scratch_ptr: scratch_slab.as_mut_ptr() as usize,
                scratch_slots: 1,
                host_slab: Some(host_slab),
                host_slots: 3,
                gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
                gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
                gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
                copy_stream: copy,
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
        let pool = ExpertPool::new(store, ring, stride, PolicyKind::S3Fifo).unwrap();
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

        let mut load_args = || ExpertLoadArgs {
            slab_ptr: vram_slab.as_mut_ptr() as usize,
            max_slots: 2,
            scratch_ptr: scratch_slab.as_mut_ptr() as usize,
            scratch_slots: 1,
            host_slab: Some(Arc::clone(&host_slab)),
            host_slots: 3,
            gpu_vram_maps_ptr: gpu_vmap.as_mut_ptr() as usize,
            gpu_host_maps_ptr: gpu_hmap.as_mut_ptr() as usize,
            gpu_hit_counts_ptr: gpu_counts.as_mut_ptr() as usize,
            copy_stream: copy,
        };

        // 1. Failed `end_session()` stamp on stream_a releases session lock & poisons pool.
        pool.load(load_args()).unwrap();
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
        pool.load(load_args()).unwrap();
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
}
