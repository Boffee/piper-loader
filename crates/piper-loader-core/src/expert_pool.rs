use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, StreamHandle};
use crate::host_store::{HostStore, WeightId};
use crate::policy::{ExpertKey, ExpertPolicy, PolicyKind, make_policy};
use crate::ticket_ring::TicketRing;

/// Result of planning/staging a single MoE wave or miss batch.
#[derive(Debug, Clone)]
pub struct ExpertWaveResult {
    /// `(expert_id, slot_id)` pairs ready to execute on `compute_stream`.
    pub pairs: Vec<(u32, u32)>,
    /// Whether `slot_id` refers to the separate prefill scratch slab rather than the main slab.
    pub in_scratch: bool,
    /// `true` when every expert in the group is already resident (O(1) fast path).
    pub all_resident_fast_path: bool,
    /// Remaining misses that did not fit in this batch (call again after releasing wave).
    pub remaining_misses: Vec<u32>,
}

/// Snapshot of `ExpertPool` cache and execution counters.
#[derive(Debug, Clone, Default)]
pub struct ExpertPoolStats {
    pub max_slots: usize,
    pub scratch_slots: usize,
    pub resident_slots: usize,
    pub pinned_slots: usize,
    pub resident_locked: bool,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub fast_path_waves: u64,
    pub scratch_waves: u64,
}

struct GroupState {
    num_experts: usize,
    weights: Vec<WeightId>,
    /// Host mirror of `expert_id -> slot_id` (`-1` when not resident in main slab).
    host_slot_map: Vec<i32>,
    /// Number of experts in this group currently resident in main slab.
    resident_count: usize,
    /// Optional live GPU `int32[num_experts]` buffer updated whenever slot bindings change.
    gpu_slot_map_ptr: usize,
}

struct PoolInner {
    record_stride: usize,
    slab_ptr: usize,
    max_slots: usize,
    scratch_ptr: usize,
    scratch_slots: usize,

    // Flat per-slot arrays (no per-slot locks or Python objects!).
    slot_key: Vec<Option<ExpertKey>>,
    slot_ready_ticket: Vec<u64>,
    slot_reader_ticket: Vec<u64>,
    slot_active_readers: Vec<u32>,
    slot_pinned: Vec<bool>,
    free_slots: Vec<usize>,
    clock_hand: usize,

    // Separate prefill scratch slab state (never evicts main slab or pollutes policy!).
    scratch_reader_ticket: Vec<u64>,
    scratch_active: Vec<bool>,

    groups: HashMap<u32, GroupState>,
    policy_kind: PolicyKind,
    policy: Box<dyn ExpertPolicy>,

    resident_locked: bool,
    resident_lock_count: u32,
    hits: u64,
    misses: u64,
    evictions: u64,
    fast_path_waves: u64,
    scratch_waves: u64,
}

/// 1-DMA packed MoE expert slab pool supporting:
/// - **Full-VRAM mode (`begin_resident_session` / `end_resident_session`):**
///   Preloads all experts once, host-syncs once, and yields static GPU slab &
///   `expert_to_slot` maps with **0 per-layer calls** and **0 CUDA events**
///   inside CUDA/HIP Graph capture & replay (500+ TPS).
/// - **Zero-stall 50/50 partial-offload mode (`stage_misses`):**
///   Maintains live GPU `int32[num_experts]` `expert_to_slot` tables so GPU
///   kernels launch resident hits immediately without CPU sync and send only
///   compact missed expert IDs to Rust.
/// - **Simple wave mode (`acquire_hits` + `stage_misses`):**
///   Classic hit-first wave execution with pluggable Rust eviction (`s3_fifo`,
///   `w_tinylfu`, `lru`), 1-wave prefill scratch (`bypass=True`), engine-side
///   `prefetch()` and `pin()`/`unpin()`, and step-boundary `unload()` / `load()`.
pub struct ExpertPool {
    host: Arc<HostStore>,
    tickets: Arc<TicketRing>,
    inner: Mutex<PoolInner>,
}

/// Configuration for constructing an `ExpertPool`.
#[derive(Debug, Clone, Copy)]
pub struct ExpertPoolConfig {
    pub record_stride: usize,
    pub slab_ptr: usize,
    pub max_slots: usize,
    pub scratch_ptr: usize,
    pub scratch_slots: usize,
    pub policy: PolicyKind,
}

impl ExpertPool {
    pub fn new(
        host: Arc<HostStore>,
        tickets: Arc<TicketRing>,
        cfg: ExpertPoolConfig,
    ) -> Result<Self> {
        let ExpertPoolConfig {
            record_stride,
            slab_ptr,
            max_slots,
            scratch_ptr,
            scratch_slots,
            policy,
        } = cfg;
        if record_stride == 0 {
            return Err(LoaderError::InvalidArgument(
                "record_stride must be > 0".into(),
            ));
        }
        if max_slots == 0 {
            if slab_ptr != 0 || scratch_slots != 0 || scratch_ptr != 0 {
                return Err(LoaderError::InvalidArgument(
                    "unloaded ExpertPool (max_slots == 0) requires slab_ptr == 0 and scratch_slots == 0".into(),
                ));
            }
        } else if slab_ptr == 0 || (scratch_slots > 0) != (scratch_ptr != 0) {
            return Err(LoaderError::InvalidArgument(
                "loaded ExpertPool requires non-null slab_ptr and matching scratch_slots/scratch_ptr".into(),
            ));
        }
        Ok(Self {
            host,
            tickets,
            inner: Mutex::new(PoolInner {
                record_stride,
                slab_ptr,
                max_slots,
                scratch_ptr,
                scratch_slots,
                slot_key: vec![None; max_slots],
                slot_ready_ticket: vec![0; max_slots],
                slot_reader_ticket: vec![0; max_slots],
                slot_active_readers: vec![0; max_slots],
                slot_pinned: vec![false; max_slots],
                free_slots: (0..max_slots).rev().collect(),
                clock_hand: 0,
                scratch_reader_ticket: vec![0; scratch_slots],
                scratch_active: vec![false; scratch_slots],
                groups: HashMap::new(),
                policy_kind: policy,
                policy: make_policy(policy, max_slots),
                resident_locked: false,
                resident_lock_count: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
                fast_path_waves: 0,
                scratch_waves: 0,
            }),
        })
    }

    /// Register one MoE layer's expert packed records and optional live GPU
    /// `int32[num_experts]` `expert_to_slot` tensor pointer (initialized to `-1`).
    pub fn register_group(
        &self,
        group_id: u32,
        expert_weights: Vec<WeightId>,
        gpu_slot_map_ptr: usize,
    ) -> Result<()> {
        if expert_weights.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "expert_weights must be non-empty".into(),
            ));
        }
        let mut g = self.inner.lock();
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
        g.groups.insert(
            group_id,
            GroupState {
                num_experts,
                weights: expert_weights,
                host_slot_map: vec![-1; num_experts],
                resident_count: 0,
                gpu_slot_map_ptr,
            },
        );
        Ok(())
    }

    /// Check whether every expert in `groups` (or all registered groups when empty)
    /// is currently resident in the main slab.
    #[must_use]
    pub fn is_all_resident(&self, group_ids: &[u32]) -> bool {
        let g = self.inner.lock();
        if g.max_slots == 0 || g.groups.is_empty() {
            return false;
        }
        if group_ids.is_empty() {
            return g
                .groups
                .values()
                .all(|gr| gr.resident_count == gr.num_experts);
        }
        group_ids.iter().all(|gid| {
            g.groups
                .get(gid)
                .is_some_and(|gr| gr.resident_count == gr.num_experts)
        })
    }

    /// Enter a full-VRAM zero-overhead resident session (CUDA/HIP Graph safe).
    ///
    /// Preloads all missing experts across `group_ids` (or all groups if empty),
    /// syncs live GPU `expert_to_slot` maps, host-synchronizes once so all slots
    /// have `ready_ticket == 0`, and locks the pool against eviction/unload until
    /// `end_resident_session()` is called.
    pub fn begin_resident_session(
        &self,
        group_ids: &[u32],
        copy_stream: StreamHandle,
        cache_in_ram: bool,
    ) -> Result<()> {
        let (target_groups, to_stage, maps_to_upload) = {
            let mut g = self.inner.lock();
            if g.max_slots == 0 || g.slab_ptr == 0 {
                return Err(LoaderError::State(
                    "ExpertPool is not loaded; call load() first".into(),
                ));
            }
            let target_groups: Vec<u32> = if group_ids.is_empty() {
                let mut ids: Vec<u32> = g.groups.keys().copied().collect();
                ids.sort_unstable();
                ids
            } else {
                group_ids.to_vec()
            };
            if target_groups.is_empty() {
                return Err(LoaderError::InvalidArgument(
                    "begin_resident_session requires at least one registered group".into(),
                ));
            }
            let mut total_needed = 0usize;
            for &gid in &target_groups {
                let gr = g.groups.get(&gid).ok_or_else(|| {
                    LoaderError::InvalidArgument(format!("unknown group_id {gid}"))
                })?;
                total_needed += gr.num_experts;
            }
            if total_needed > g.max_slots {
                return Err(LoaderError::Capacity(format!(
                    "selected groups require {total_needed} slots, exceeding max_slots={}",
                    g.max_slots
                )));
            }

            let target_set: HashSet<u32> = target_groups.iter().copied().collect();
            let mut to_stage: Vec<(ExpertKey, usize, WeightId, u64)> = Vec::new();
            for &gid in &target_groups {
                let num_e = g.groups[&gid].num_experts;
                for eid in 0..num_e {
                    if g.groups[&gid].host_slot_map[eid] >= 0 {
                        continue;
                    }
                    // Claim empty slot first, otherwise evict an idle slot outside `target_set`.
                    let slot_id = pick_slot_for_preload(&mut g, &target_set).ok_or_else(|| {
                        LoaderError::Capacity(format!(
                            "no idle slot available to preload group {gid} expert {eid}"
                        ))
                    })?;
                    unbind_slot(&mut g, slot_id);
                    let prev_reader = g.slot_reader_ticket[slot_id];
                    let wid = g.groups[&gid].weights[eid];
                    let key = ExpertKey {
                        group: gid,
                        expert: eid as u32,
                    };
                    bind_slot(&mut g, slot_id, key);
                    g.slot_pinned[slot_id] = true;
                    to_stage.push((key, slot_id, wid, prev_reader));
                }
            }
            // Pin already-resident slots of target groups as well.
            for &gid in &target_groups {
                let slots: Vec<usize> = g.groups[&gid]
                    .host_slot_map
                    .iter()
                    .filter_map(|&s| if s >= 0 { Some(s as usize) } else { None })
                    .collect();
                for s in slots {
                    g.slot_pinned[s] = true;
                }
            }
            g.resident_locked = true;
            g.resident_lock_count += 1;

            let maps: Vec<(usize, Vec<i32>)> = target_groups
                .iter()
                .filter_map(|&gid| {
                    let gr = &g.groups[&gid];
                    if gr.gpu_slot_map_ptr != 0 {
                        Some((gr.gpu_slot_map_ptr, gr.host_slot_map.clone()))
                    } else {
                        None
                    }
                })
                .collect();
            (target_groups, to_stage, maps)
        };

        let (slab_ptr, stride) = {
            let g = self.inner.lock();
            (g.slab_ptr, g.record_stride)
        };

        let mut last_ticket = 0u64;
        for &(_key, slot_id, wid, prev_reader) in &to_stage {
            self.tickets.wait_on_stream(copy_stream, prev_reader)?;
            let dst = slab_ptr + slot_id * stride;
            let t = unsafe {
                self.host
                    .transfer_to_gpu(wid, dst, copy_stream, &self.tickets, cache_in_ram)?
            };
            if t != 0 {
                last_ticket = t;
            }
        }
        for (gpu_ptr, map) in &maps_to_upload {
            let src = unsafe {
                std::slice::from_raw_parts(
                    map.as_ptr().cast::<u8>(),
                    map.len() * std::mem::size_of::<i32>(),
                )
            };
            last_ticket = last_ticket.max(unsafe {
                self.host
                    .copy_slice_to_gpu(src, *gpu_ptr, copy_stream, &self.tickets)?
            });
        }

        // Single host sync on entry -> CUDA/HIP Graph capture needs 0 waits!
        if last_ticket != 0 {
            self.tickets.sync_host(last_ticket)?;
        }
        let mut g = self.inner.lock();
        for &gid in &target_groups {
            if let Some(gr) = g.groups.get(&gid) {
                let sids: Vec<usize> = gr
                    .host_slot_map
                    .iter()
                    .filter_map(|&s| if s >= 0 { Some(s as usize) } else { None })
                    .collect();
                for sid in sids {
                    g.slot_ready_ticket[sid] = 0;
                }
            }
        }
        Ok(())
    }

    /// Exit a full-VRAM resident session, stamping **one** shared completion
    /// ticket on `compute_stream` across all resident slots.
    pub fn end_resident_session(&self, compute_stream: StreamHandle) -> Result<u64> {
        let ticket = self.tickets.stamp(compute_stream)?;
        let mut g = self.inner.lock();
        g.resident_lock_count = g.resident_lock_count.saturating_sub(1);
        if g.resident_lock_count == 0 {
            g.resident_locked = false;
            for sid in 0..g.max_slots {
                if g.slot_key[sid].is_some() {
                    g.slot_reader_ticket[sid] = ticket;
                    g.slot_pinned[sid] = false;
                }
            }
        }
        Ok(ticket)
    }

    /// Lock specific experts in VRAM (engine-side profiling / hot-set pinning).
    pub fn pin_experts(&self, group_id: u32, expert_ids: &[u32]) -> Result<usize> {
        let mut g = self.inner.lock();
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        let sids: Vec<usize> = expert_ids
            .iter()
            .filter_map(|&eid| {
                gr.host_slot_map
                    .get(eid as usize)
                    .copied()
                    .filter(|&s| s >= 0)
                    .map(|s| s as usize)
            })
            .collect();
        let count = sids.len();
        for sid in sids {
            g.slot_pinned[sid] = true;
        }
        Ok(count)
    }

    /// Unlock previously pinned experts.
    pub fn unpin_experts(&self, group_id: u32, expert_ids: &[u32]) -> Result<usize> {
        let mut g = self.inner.lock();
        if g.resident_locked {
            return Err(LoaderError::State(
                "cannot unpin experts while resident session is active".into(),
            ));
        }
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        let sids: Vec<usize> = expert_ids
            .iter()
            .filter_map(|&eid| {
                gr.host_slot_map
                    .get(eid as usize)
                    .copied()
                    .filter(|&s| s >= 0)
                    .map(|s| s as usize)
            })
            .collect();
        let count = sids.len();
        for sid in sids {
            g.slot_pinned[sid] = false;
        }
        Ok(count)
    }

    /// Inspect a group's current host-side `expert_id -> slot_id` table.
    pub fn host_slot_map(&self, group_id: u32) -> Result<Vec<i32>> {
        let g = self.inner.lock();
        let gr = g
            .groups
            .get(&group_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown group_id {group_id}")))?;
        Ok(gr.host_slot_map.clone())
    }

    /// Partition `active_expert_ids` into immediately executable VRAM hits and
    /// remaining misses (simple wave path).
    ///
    /// If every expert in `group_id` is resident, takes an O(1) fast path without
    /// scanning slots.
    pub fn acquire_hits(
        &self,
        group_id: u32,
        active_expert_ids: &[u32],
        compute_stream: StreamHandle,
        record_stats: bool,
    ) -> Result<ExpertWaveResult> {
        let (result, max_ready) = {
            let mut g = self.inner.lock();
            if g.max_slots == 0 || g.slab_ptr == 0 {
                return Err(LoaderError::State(
                    "ExpertPool is not loaded; call load() first".into(),
                ));
            }
            let gr = g.groups.get(&group_id).ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown group_id {group_id}"))
            })?;
            let num_e = gr.num_experts;

            // O(1) all-resident fast path!
            if gr.resident_count == num_e && !record_stats {
                g.fast_path_waves += 1;
                return Ok(ExpertWaveResult {
                    pairs: Vec::new(),
                    in_scratch: false,
                    all_resident_fast_path: true,
                    remaining_misses: Vec::new(),
                });
            }

            let mut pairs = Vec::new();
            let mut misses = Vec::new();
            let mut seen = HashSet::new();
            let mut max_ready = 0u64;
            let slot_map = gr.host_slot_map.clone();

            for &eid in active_expert_ids {
                if (eid as usize) >= num_e || !seen.insert(eid) {
                    continue;
                }
                let sid = slot_map[eid as usize];
                let key = ExpertKey {
                    group: group_id,
                    expert: eid,
                };
                if sid >= 0 {
                    let s = sid as usize;
                    g.slot_active_readers[s] += 1;
                    max_ready = max_ready.max(g.slot_ready_ticket[s]);
                    g.hits += 1;
                    if record_stats {
                        g.policy.on_access(key, true);
                    }
                    pairs.push((eid, sid as u32));
                } else {
                    g.misses += 1;
                    if record_stats {
                        g.policy.on_access(key, false);
                    }
                    misses.push(eid);
                }
            }

            (
                ExpertWaveResult {
                    pairs,
                    in_scratch: false,
                    all_resident_fast_path: false,
                    remaining_misses: misses,
                },
                max_ready,
            )
        };

        if max_ready != 0 {
            self.tickets.wait_on_stream(compute_stream, max_ready)?;
        }
        Ok(result)
    }

    /// Stage missed experts (either from `acquire_hits` or straight from a GPU
    /// router's compact `miss_ids` buffer!).
    ///
    /// - When `bypass = false`: admits/evicts in the main slab via the pluggable
    ///   `ExpertPolicy`, updates `gpu_slot_map_ptr` live, and stages 1 DMA per expert.
    /// - When `bypass = true` (prefill): stages into the separate scratch slab with
    ///   `cache_in_ram = false` (zero eviction of hot decode VRAM or RAM!).
    pub fn stage_misses(
        &self,
        group_id: u32,
        miss_expert_ids: &[u32],
        copy_stream: StreamHandle,
        compute_stream: StreamHandle,
        bypass: bool,
        record_stats: bool,
    ) -> Result<ExpertWaveResult> {
        if bypass {
            return self.stage_misses_in_scratch(
                group_id,
                miss_expert_ids,
                copy_stream,
                compute_stream,
            );
        }

        let (plan, gpu_map_update, slab_ptr, stride) = {
            let mut g = self.inner.lock();
            if g.max_slots == 0 || g.slab_ptr == 0 {
                return Err(LoaderError::State(
                    "ExpertPool is not loaded; call load() first".into(),
                ));
            }
            if g.resident_locked {
                return Err(LoaderError::State(
                    "cannot stage evicting misses while resident session is active".into(),
                ));
            }
            let num_e = g
                .groups
                .get(&group_id)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument(format!("unknown group_id {group_id}"))
                })?
                .num_experts;

            let mut staged: Vec<(u32, usize, WeightId, u64)> = Vec::new();
            let mut remaining = Vec::new();
            let mut seen = HashSet::new();
            let mut dirty_groups: HashSet<u32> = HashSet::new();

            for &eid in miss_expert_ids {
                if (eid as usize) >= num_e || !seen.insert(eid) {
                    continue;
                }
                // Check if another call/prefetch already loaded it!
                let existing = g.groups[&group_id].host_slot_map[eid as usize];
                if existing >= 0 {
                    let s = existing as usize;
                    g.slot_active_readers[s] += 1;
                    staged.push((eid, s, WeightId(0), 0));
                    continue;
                }

                let key = ExpertKey {
                    group: group_id,
                    expert: eid,
                };
                if record_stats {
                    g.policy.on_access(key, false);
                }

                // Pick free slot or policy victim (skip pinned & active slots).
                let chosen = pick_miss_slot(&mut g, key, staged.is_empty());
                let Some(sid) = chosen else {
                    remaining.push(eid);
                    continue;
                };
                if let Some(old_key) = g.slot_key[sid] {
                    dirty_groups.insert(old_key.group);
                    g.policy.on_evict(old_key);
                    unbind_slot(&mut g, sid);
                    g.evictions += 1;
                }
                let prev_reader = g.slot_reader_ticket[sid];
                let wid = g.groups[&group_id].weights[eid as usize];
                bind_slot(&mut g, sid, key);
                g.slot_active_readers[sid] += 1;
                dirty_groups.insert(group_id);
                staged.push((eid, sid, wid, prev_reader));
            }

            let map_updates: Vec<(usize, Vec<i32>)> = dirty_groups
                .into_iter()
                .filter_map(|gid| {
                    let gr = g.groups.get(&gid)?;
                    if gr.gpu_slot_map_ptr != 0 {
                        Some((gr.gpu_slot_map_ptr, gr.host_slot_map.clone()))
                    } else {
                        None
                    }
                })
                .collect();

            (
                (staged, remaining),
                map_updates,
                g.slab_ptr,
                g.record_stride,
            )
        };

        let (staged, remaining) = plan;
        let mut max_copy_ticket = 0u64;
        for &(_eid, sid, wid, prev_reader) in &staged {
            if wid.0 == 0 {
                continue;
            }
            self.tickets.wait_on_stream(copy_stream, prev_reader)?;
            let dst = slab_ptr + sid * stride;
            let t = unsafe {
                self.host
                    .transfer_to_gpu(wid, dst, copy_stream, &self.tickets, true)?
            };
            max_copy_ticket = max_copy_ticket.max(t);
        }
        for (gpu_ptr, map) in &gpu_map_update {
            let src = unsafe {
                std::slice::from_raw_parts(
                    map.as_ptr().cast::<u8>(),
                    map.len() * std::mem::size_of::<i32>(),
                )
            };
            max_copy_ticket = max_copy_ticket.max(unsafe {
                self.host
                    .copy_slice_to_gpu(src, *gpu_ptr, copy_stream, &self.tickets)?
            });
        }

        if max_copy_ticket != 0 {
            {
                let mut g = self.inner.lock();
                for &(_eid, sid, wid, _) in &staged {
                    if wid.0 != 0 {
                        g.slot_ready_ticket[sid] = max_copy_ticket;
                    }
                }
            }
            self.tickets
                .wait_on_stream(compute_stream, max_copy_ticket)?;
        }

        Ok(ExpertWaveResult {
            pairs: staged
                .into_iter()
                .map(|(eid, sid, _, _)| (eid, sid as u32))
                .collect(),
            in_scratch: false,
            all_resident_fast_path: false,
            remaining_misses: remaining,
        })
    }

    fn stage_misses_in_scratch(
        &self,
        group_id: u32,
        miss_expert_ids: &[u32],
        copy_stream: StreamHandle,
        compute_stream: StreamHandle,
    ) -> Result<ExpertWaveResult> {
        let (staged, remaining, scratch_ptr, stride) = {
            let mut g = self.inner.lock();
            if g.max_slots == 0 || g.slab_ptr == 0 {
                return Err(LoaderError::State(
                    "ExpertPool is not loaded; call load() first".into(),
                ));
            }
            if g.scratch_slots == 0 || g.scratch_ptr == 0 {
                return Err(LoaderError::Capacity(
                    "bypass=True requires scratch_slots > 0".into(),
                ));
            }
            let gr = g.groups.get(&group_id).ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown group_id {group_id}"))
            })?;
            let num_e = gr.num_experts;
            let weights = gr.weights.clone();

            let mut staged: Vec<(u32, usize, WeightId, u64)> = Vec::new();
            let mut remaining = Vec::new();
            let mut seen = HashSet::new();

            for &eid in miss_expert_ids {
                if (eid as usize) >= num_e || !seen.insert(eid) {
                    continue;
                }
                let free_scratch = (0..g.scratch_slots).find(|&s| !g.scratch_active[s]);
                let Some(ss) = free_scratch else {
                    remaining.push(eid);
                    continue;
                };
                g.scratch_active[ss] = true;
                let prev_reader = g.scratch_reader_ticket[ss];
                staged.push((eid, ss, weights[eid as usize], prev_reader));
            }
            if !staged.is_empty() {
                g.scratch_waves += 1;
            }
            (staged, remaining, g.scratch_ptr, g.record_stride)
        };

        let mut max_t = 0u64;
        for &(_eid, ss, wid, prev_reader) in &staged {
            self.tickets.wait_on_stream(copy_stream, prev_reader)?;
            let dst = scratch_ptr + ss * stride;
            // Prefill scratch streams with cache_in_ram=false so NVMe sweeps don't wipe RAM!
            let t = unsafe {
                self.host
                    .transfer_to_gpu(wid, dst, copy_stream, &self.tickets, false)?
            };
            max_t = max_t.max(t);
        }
        if max_t != 0 {
            self.tickets.wait_on_stream(compute_stream, max_t)?;
        }

        Ok(ExpertWaveResult {
            pairs: staged
                .into_iter()
                .map(|(eid, ss, _, _)| (eid, ss as u32))
                .collect(),
            in_scratch: true,
            all_resident_fast_path: false,
            remaining_misses: remaining,
        })
    }

    /// Release all slots belonging to a completed wave, stamping **1** shared
    /// deli-ticket on `compute_stream`.
    pub fn release_wave(
        &self,
        slot_ids: &[u32],
        in_scratch: bool,
        compute_stream: StreamHandle,
    ) -> Result<u64> {
        if slot_ids.is_empty() {
            return Ok(0);
        }
        let ticket = self.tickets.stamp(compute_stream)?;
        let mut g = self.inner.lock();
        if in_scratch {
            for &sid in slot_ids {
                let s = sid as usize;
                if s < g.scratch_slots {
                    g.scratch_reader_ticket[s] = ticket;
                    g.scratch_active[s] = false;
                }
            }
        } else {
            for &sid in slot_ids {
                let s = sid as usize;
                if s < g.max_slots {
                    g.slot_reader_ticket[s] = ticket;
                    g.slot_active_readers[s] = g.slot_active_readers[s].saturating_sub(1);
                }
            }
        }
        Ok(ticket)
    }

    /// Engine-side asynchronous speculative prefetch of predicted experts into
    /// empty or colder idle slots (never displaces pinned or active slots).
    pub fn prefetch(
        &self,
        group_id: u32,
        expert_ids: &[u32],
        copy_stream: StreamHandle,
    ) -> Result<usize> {
        let (staged, gpu_map_updates, slab_ptr, stride) = {
            let mut g = self.inner.lock();
            if g.max_slots == 0 || g.slab_ptr == 0 {
                return Err(LoaderError::State(
                    "ExpertPool is not loaded; call load() first".into(),
                ));
            }
            if g.resident_locked {
                return Ok(0);
            }
            let num_e = g
                .groups
                .get(&group_id)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument(format!("unknown group_id {group_id}"))
                })?
                .num_experts;
            let mut staged: Vec<(usize, WeightId, u64)> = Vec::new();
            let mut dirty: HashSet<u32> = HashSet::new();
            let mut seen = HashSet::new();

            for &eid in expert_ids {
                if (eid as usize) >= num_e || !seen.insert(eid) {
                    continue;
                }
                if g.groups[&group_id].host_slot_map[eid as usize] >= 0 {
                    continue;
                }
                let key = ExpertKey {
                    group: group_id,
                    expert: eid,
                };
                // Only take free slot or strictly admitted victim (never force-evict hot residents).
                let Some(sid) = pick_miss_slot(&mut g, key, false) else {
                    continue;
                };
                if let Some(old_key) = g.slot_key[sid] {
                    dirty.insert(old_key.group);
                    g.policy.on_evict(old_key);
                    unbind_slot(&mut g, sid);
                    g.evictions += 1;
                }
                let prev_reader = g.slot_reader_ticket[sid];
                let wid = g.groups[&group_id].weights[eid as usize];
                bind_slot(&mut g, sid, key);
                g.policy.on_access(key, false);
                // Protect slots staged earlier in this same prefetch batch from self-eviction.
                g.slot_active_readers[sid] += 1;
                dirty.insert(group_id);
                staged.push((sid, wid, prev_reader));
            }
            for &(sid, _, _) in &staged {
                g.slot_active_readers[sid] = g.slot_active_readers[sid].saturating_sub(1);
            }
            let maps: Vec<(usize, Vec<i32>)> = dirty
                .into_iter()
                .filter_map(|gid| {
                    let gr = g.groups.get(&gid)?;
                    if gr.gpu_slot_map_ptr != 0 {
                        Some((gr.gpu_slot_map_ptr, gr.host_slot_map.clone()))
                    } else {
                        None
                    }
                })
                .collect();
            (staged, maps, g.slab_ptr, g.record_stride)
        };

        let mut last_t = 0u64;
        for &(sid, wid, prev_reader) in &staged {
            self.tickets.wait_on_stream(copy_stream, prev_reader)?;
            let dst = slab_ptr + sid * stride;
            let t = unsafe {
                self.host
                    .transfer_to_gpu(wid, dst, copy_stream, &self.tickets, true)?
            };
            last_t = last_t.max(t);
        }
        for (gpu_ptr, map) in &gpu_map_updates {
            let src = unsafe {
                std::slice::from_raw_parts(
                    map.as_ptr().cast::<u8>(),
                    map.len() * std::mem::size_of::<i32>(),
                )
            };
            last_t = last_t.max(unsafe {
                self.host
                    .copy_slice_to_gpu(src, *gpu_ptr, copy_stream, &self.tickets)?
            });
        }
        if last_t != 0 {
            let mut g = self.inner.lock();
            for &(sid, _, _) in &staged {
                g.slot_ready_ticket[sid] = last_t;
            }
        }
        Ok(staged.len())
    }

    /// Release all GPU slab/scratch bindings and slot-map pointers at a step
    /// boundary while keeping registered expert records warm in `HostStore`.
    ///
    /// Synchronizes all tracked `TicketRing` events plus any caller-supplied
    /// `quiesce_streams` (e.g. compute and copy streams) before clearing device
    /// pointers, so a synchronization error leaves pool state consistent.
    pub fn unload(&self, quiesce_streams: &[StreamHandle]) -> Result<()> {
        {
            let g = self.inner.lock();
            ensure_idle(&g)?;
            if g.max_slots == 0 && g.scratch_slots == 0 {
                return Ok(());
            }
        }
        self.tickets.sync_all()?;
        if !quiesce_streams.is_empty() {
            let rt = self.tickets.runtime();
            let _dev = DeviceGuard::enter_optional(rt.as_ref(), self.tickets.device_id())?;
            for &stream in quiesce_streams {
                rt.stream_synchronize(stream)?;
            }
        }
        let mut g = self.inner.lock();
        ensure_idle(&g)?;
        g.slab_ptr = 0;
        g.max_slots = 0;
        g.scratch_ptr = 0;
        g.scratch_slots = 0;
        g.slot_key.clear();
        g.slot_ready_ticket.clear();
        g.slot_reader_ticket.clear();
        g.slot_active_readers.clear();
        g.slot_pinned.clear();
        g.free_slots.clear();
        g.clock_hand = 0;
        g.scratch_reader_ticket.clear();
        g.scratch_active.clear();
        for gr in g.groups.values_mut() {
            gr.host_slot_map.fill(-1);
            gr.resident_count = 0;
            gr.gpu_slot_map_ptr = 0;
        }
        g.policy.reset();
        Ok(())
    }

    /// Attach freshly allocated GPU slab, optional scratch slab, and `-1`-filled
    /// per-group `gpu_slot_maps` pointers onto an unloaded `ExpertPool`.
    pub fn load(
        &self,
        slab_ptr: usize,
        max_slots: usize,
        scratch_ptr: usize,
        scratch_slots: usize,
        gpu_slot_maps: &[(u32, usize)],
    ) -> Result<()> {
        if max_slots == 0 || slab_ptr == 0 {
            return Err(LoaderError::InvalidArgument(
                "load requires max_slots > 0 with non-null slab_ptr".into(),
            ));
        }
        if (scratch_slots > 0) != (scratch_ptr != 0) {
            return Err(LoaderError::InvalidArgument(
                "scratch_slots and scratch_ptr must either both be zero or both non-zero".into(),
            ));
        }
        let mut g = self.inner.lock();
        if g.max_slots != 0 || g.slab_ptr != 0 {
            return Err(LoaderError::State(
                "ExpertPool is already loaded; call unload() first".into(),
            ));
        }
        for &(gid, _) in gpu_slot_maps {
            if !g.groups.contains_key(&gid) {
                return Err(LoaderError::InvalidArgument(format!(
                    "unknown group_id {gid} in gpu_slot_maps"
                )));
            }
        }
        for gr in g.groups.values_mut() {
            gr.host_slot_map.fill(-1);
            gr.resident_count = 0;
            gr.gpu_slot_map_ptr = 0;
        }
        for &(gid, ptr) in gpu_slot_maps {
            if let Some(gr) = g.groups.get_mut(&gid) {
                gr.gpu_slot_map_ptr = ptr;
            }
        }
        g.slab_ptr = slab_ptr;
        g.max_slots = max_slots;
        g.scratch_ptr = scratch_ptr;
        g.scratch_slots = scratch_slots;
        g.slot_key = vec![None; max_slots];
        g.slot_ready_ticket = vec![0; max_slots];
        g.slot_reader_ticket = vec![0; max_slots];
        g.slot_active_readers = vec![0; max_slots];
        g.slot_pinned = vec![false; max_slots];
        g.free_slots = (0..max_slots).rev().collect();
        g.clock_hand = 0;
        g.scratch_reader_ticket = vec![0; scratch_slots];
        g.scratch_active = vec![false; scratch_slots];
        g.policy = make_policy(g.policy_kind, max_slots);
        Ok(())
    }

    #[must_use]
    pub fn stats(&self) -> ExpertPoolStats {
        let g = self.inner.lock();
        ExpertPoolStats {
            max_slots: g.max_slots,
            scratch_slots: g.scratch_slots,
            resident_slots: g.slot_key.iter().filter(|k| k.is_some()).count(),
            pinned_slots: g.slot_pinned.iter().filter(|&&p| p).count(),
            resident_locked: g.resident_locked,
            hits: g.hits,
            misses: g.misses,
            evictions: g.evictions,
            fast_path_waves: g.fast_path_waves,
            scratch_waves: g.scratch_waves,
        }
    }
}

fn ensure_idle(g: &PoolInner) -> Result<()> {
    if g.resident_locked
        || g.slot_active_readers.iter().any(|&c| c > 0)
        || g.scratch_active.iter().any(|&a| a)
    {
        return Err(LoaderError::State(
            "cannot unload ExpertPool while resident session or wave is active".into(),
        ));
    }
    Ok(())
}

fn bind_slot(g: &mut PoolInner, slot_id: usize, key: ExpertKey) {
    g.slot_key[slot_id] = Some(key);
    if let Some(gr) = g.groups.get_mut(&key.group) {
        if gr.host_slot_map[key.expert as usize] < 0 {
            gr.resident_count += 1;
        }
        gr.host_slot_map[key.expert as usize] = slot_id as i32;
    }
}

fn unbind_slot(g: &mut PoolInner, slot_id: usize) {
    if let Some(old_key) = g.slot_key[slot_id].take()
        && let Some(gr) = g.groups.get_mut(&old_key.group)
        && gr.host_slot_map[old_key.expert as usize] == slot_id as i32
    {
        gr.host_slot_map[old_key.expert as usize] = -1;
        gr.resident_count = gr.resident_count.saturating_sub(1);
    }
}

const VICTIM_SAMPLE_SIZE: usize = 16;

fn pop_free_slot(g: &mut PoolInner) -> Option<usize> {
    while let Some(s) = g.free_slots.pop() {
        if g.slot_key[s].is_none() && g.slot_active_readers[s] == 0 && !g.slot_pinned[s] {
            return Some(s);
        }
    }
    None
}

fn pick_slot_for_preload(g: &mut PoolInner, protected_groups: &HashSet<u32>) -> Option<usize> {
    if let Some(empty) = pop_free_slot(g) {
        return Some(empty);
    }
    let mut sample = [(
        0usize,
        ExpertKey {
            group: 0,
            expert: 0,
        },
    ); VICTIM_SAMPLE_SIZE];
    let mut count = 0usize;
    let n = g.max_slots;
    let mut visited = 0usize;
    while visited < n && count < VICTIM_SAMPLE_SIZE {
        let s = g.clock_hand;
        g.clock_hand = if s + 1 == n { 0 } else { s + 1 };
        visited += 1;
        if g.slot_active_readers[s] > 0 || g.slot_pinned[s] {
            continue;
        }
        if let Some(k) = g.slot_key[s]
            && !protected_groups.contains(&k.group)
        {
            sample[count] = (s, k);
            count += 1;
        }
    }
    g.policy.pick_victim(&sample[..count])
}

fn pick_miss_slot(g: &mut PoolInner, candidate: ExpertKey, force_evict: bool) -> Option<usize> {
    if let Some(empty) = pop_free_slot(g) {
        return Some(empty);
    }
    // O(1) bounded clock-hand sampling (16 slots on stack, zero heap allocation).
    let mut sample = [(
        0usize,
        ExpertKey {
            group: 0,
            expert: 0,
        },
    ); VICTIM_SAMPLE_SIZE];
    let mut count = 0usize;
    let n = g.max_slots;
    let mut visited = 0usize;
    while visited < n && count < VICTIM_SAMPLE_SIZE {
        let s = g.clock_hand;
        g.clock_hand = if s + 1 == n { 0 } else { s + 1 };
        visited += 1;
        if g.slot_active_readers[s] > 0 || g.slot_pinned[s] {
            continue;
        }
        if let Some(k) = g.slot_key[s] {
            sample[count] = (s, k);
            count += 1;
        }
    }
    let vic_sid = g.policy.pick_victim(&sample[..count])?;
    let vic_key = g.slot_key[vic_sid]?;
    if force_evict || g.policy.should_admit(candidate, vic_key) {
        Some(vic_sid)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_ffi::FakeGpuRuntime;
    use crate::host_store::{HostStoreConfig, WeightBacking};

    #[test]
    fn full_vram_resident_session_and_unload_reload_lifecycle() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 64).unwrap());
        let host = Arc::new(
            HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: 65536,
                    max_private_bytes: 0,
                    slab_bytes: 65536,
                    bounce_slots: 2,
                    bounce_slot_bytes: 4096,
                    enable_direct_io: false,
                },
            )
            .unwrap(),
        );

        let stride = 64;
        let mut slab = vec![0u8; 4 * stride];
        let mut scratch = vec![0u8; 2 * stride];
        let mut gpu_map0 = vec![-1i32; 4];
        let pool = ExpertPool::new(
            host.clone(),
            ring,
            ExpertPoolConfig {
                record_stride: stride,
                slab_ptr: slab.as_mut_ptr() as usize,
                max_slots: 4,
                scratch_ptr: scratch.as_mut_ptr() as usize,
                scratch_slots: 2,
                policy: PolicyKind::S3Fifo,
            },
        )
        .unwrap();

        let weights: Vec<WeightId> = (0..4u8)
            .map(|i| host.register_weight(WeightBacking::Memory(Arc::new(vec![10 + i; stride]))))
            .collect();
        pool.register_group(0, weights, gpu_map0.as_mut_ptr() as usize)
            .unwrap();

        let copy = StreamHandle(2);
        let comp = StreamHandle(1);

        // Full-VRAM resident session: preloads once, updates live GPU map, 0 events inside!
        pool.begin_resident_session(&[0], copy, false).unwrap();
        assert!(pool.is_all_resident(&[0]));
        assert!(gpu_map0.iter().all(|&s| s >= 0));
        for (eid, &raw_sid) in gpu_map0.iter().enumerate() {
            let sid = raw_sid as usize;
            assert_eq!(
                &slab[sid * stride..(sid + 1) * stride],
                &[10 + eid as u8; 64]
            );
        }
        // Unload rejected while resident session is open (before synchronizing any streams).
        let syncs_before = gpu.stats().stream_syncs;
        assert!(pool.unload(&[comp, copy]).is_err());
        assert_eq!(gpu.stats().stream_syncs, syncs_before);

        let ev_before = gpu.stats().events_recorded;
        pool.end_resident_session(comp).unwrap();
        assert_eq!(gpu.stats().events_recorded - ev_before, 1);

        // Prefill scratch bypass wave leaves main slab untouched.
        let bypass_res = pool
            .stage_misses(0, &[0, 1], copy, comp, true, false)
            .unwrap();
        assert!(bypass_res.in_scratch && bypass_res.pairs.len() == 2);
        let scratch_sids: Vec<u32> = bypass_res.pairs.iter().map(|&(_, s)| s).collect();
        pool.release_wave(&scratch_sids, true, comp).unwrap();

        // Unload quiesces streams & releases GPU slab bindings while keeping HostStore warm.
        pool.unload(&[comp, copy]).unwrap();
        assert_eq!(gpu.stats().stream_syncs, syncs_before + 2);
        assert_eq!(pool.stats().max_slots, 0);
        assert!(!pool.is_all_resident(&[0]));
        assert!(matches!(
            pool.stage_misses(0, &[0], copy, comp, false, false),
            Err(LoaderError::State(_))
        ));
        assert!(matches!(
            pool.stage_misses(0, &[0], copy, comp, true, false),
            Err(LoaderError::State(_))
        ));

        // Reload into a smaller 2-slot slab without re-registering groups!
        let mut small_slab = vec![0u8; 2 * stride];
        let mut reloaded_map = vec![-1i32; 4];
        pool.load(
            small_slab.as_mut_ptr() as usize,
            2,
            0,
            0,
            &[(0, reloaded_map.as_mut_ptr() as usize)],
        )
        .unwrap();
        assert_eq!(pool.stats().max_slots, 2);
        let res = pool
            .stage_misses(0, &[1, 3], copy, comp, false, true)
            .unwrap();
        assert_eq!(res.pairs.len(), 2);
        for &(eid, sid) in &res.pairs {
            assert_eq!(reloaded_map[eid as usize], sid as i32);
            assert_eq!(
                &small_slab[sid as usize * stride..(sid as usize + 1) * stride],
                &[10 + eid as u8; 64]
            );
        }
        pool.release_wave(
            &res.pairs.iter().map(|&(_, s)| s).collect::<Vec<_>>(),
            false,
            comp,
        )
        .unwrap();
    }
}
