//! Pure-Rust unified layout & paged byte-arena planner for `SlabPool`.
//!
//! Zero GPU FFI and zero `unsafe`: plans both fixed-stride pools
//! (`num_offset_tables == 0`) and variable-byte split-arena pools
//! (`num_offset_tables > 0`) through one `ArenaPlan` representation.

use crate::error::{LoaderError, Result};
use crate::host_memory::align_up;

/// Minimum byte alignment for variable-byte payload chunks inside VRAM/Host arenas.
pub const PAYLOAD_ALIGN: usize = 64;

/// Size-class grouping ratio ceiling (`21 / 20 = 1.05x`, <= 5% intra-class waste).
const SIZE_CLASS_MAX_NUM: usize = 21;
const SIZE_CLASS_MAX_DEN: usize = 20;
const MAX_PAGE_MULT: usize = 4;
const MIN_PAGES_FOR_MULTI_CHUNK: usize = 4;

/// Placement mode selected for a `SlabPool::load()` plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArenaMode {
    #[default]
    AllVram,
    ZeroVram,
    HybridPaged,
}

/// Fixed per-pool sizing parameters needed to budget metadata, maps, and scratch.
#[derive(Debug, Clone, Copy)]
pub struct ArenaBudgetParams {
    pub meta_stride: usize,
    pub num_offset_tables: usize,
    pub scratch_slots: usize,
}

impl ArenaBudgetParams {
    #[inline]
    fn offset_bytes_per_slot(&self) -> usize {
        self.num_offset_tables * std::mem::size_of::<i64>()
    }

    #[inline]
    fn scratch_vram_bytes(&self, max_chunk_bytes: usize) -> usize {
        self.scratch_slots * (self.meta_stride + self.offset_bytes_per_slot() + max_chunk_bytes)
    }
}

/// One uniform physical VRAM page (`page_bytes`) owned by a size class, holding its active slots.
#[derive(Debug, Clone)]
pub struct VramPage {
    pub offset: usize,
    pub class_id: usize,
    pub slots: Vec<usize>,
}

/// One uniform physical Host page (`page_bytes`) owned by a size class.
#[derive(Debug, Clone, Copy)]
pub struct HostPage {
    pub offset: usize,
    pub class_id: usize,
}

/// Concrete VRAM + mapped-host layout produced by Rust and kept inside `SlabPool`
/// until consumed by `load()`.
#[derive(Debug, Clone, Default)]
pub struct ArenaPlan {
    pub mode: ArenaMode,
    pub page_bytes: usize,
    pub max_chunk_bytes: usize,
    pub num_classes: usize,
    pub vram_slots: usize,
    pub host_slots: usize,
    pub scratch_slots: usize,
    pub initial_vram_items: usize,
    pub vram_payload_bytes: usize,
    pub host_payload_offset: usize,
    pub host_payload_bytes: usize,
    pub total_vram_bytes: usize,
    pub total_mapped_host_bytes: usize,
    pub class_chunks: Vec<usize>,
    pub class_cpp: Vec<usize>,
    pub class_tail_chunk_offset: Vec<usize>,
    pub item_class: Vec<usize>,
    pub vram_slot_chunk_offset: Vec<usize>,
    pub host_slot_chunk_offset: Vec<usize>,
    pub spare_host_slot_per_class: Vec<Option<usize>>,
    pub initial_item_slot: Vec<std::result::Result<usize, usize>>,
    pub vram_pages: Vec<VramPage>,
    pub host_pages: Vec<HostPage>,
    pub spare_host_page_offset: Option<usize>,
}

/// Lightweight sizing summary returned from `SlabPool::plan()` to Python so callers
/// allocate exact GPU/mapped-host buffers without round-tripping internal vectors.
#[derive(Debug, Clone, Copy)]
pub struct SlabLayoutSummary {
    pub plan_id: u64,
    pub vram_slots: usize,
    pub host_slots: usize,
    pub scratch_slots: usize,
    pub is_hybrid: bool,
    pub initial_vram_items: usize,
    pub vram_payload_bytes: usize,
    pub host_payload_offset: usize,
    pub host_payload_bytes: usize,
    pub scratch_payload_bytes: usize,
    pub total_vram_bytes: usize,
    pub total_mapped_host_bytes: usize,
}

impl ArenaPlan {
    #[must_use]
    pub fn summary(&self, plan_id: u64) -> SlabLayoutSummary {
        SlabLayoutSummary {
            plan_id,
            vram_slots: self.vram_slots,
            host_slots: self.host_slots,
            scratch_slots: self.scratch_slots,
            is_hybrid: self.mode == ArenaMode::HybridPaged,
            initial_vram_items: self.initial_vram_items,
            vram_payload_bytes: self.vram_payload_bytes,
            host_payload_offset: self.host_payload_offset,
            host_payload_bytes: self.host_payload_bytes,
            scratch_payload_bytes: self.scratch_slots * self.max_chunk_bytes,
            total_vram_bytes: self.total_vram_bytes,
            total_mapped_host_bytes: self.total_mapped_host_bytes,
        }
    }
}

/// Partition aligned item payload sizes into tight size classes (`<= 1.05x` within each class).
/// Returns `(class_chunk_bytes, item_class_index)`.
pub fn build_size_classes(payload_sizes: &[usize]) -> Result<(Vec<usize>, Vec<usize>)> {
    if payload_sizes.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "arena planning requires at least one item".into(),
        ));
    }
    let mut aligned = Vec::with_capacity(payload_sizes.len());
    for &raw in payload_sizes {
        if raw == 0 {
            return Err(LoaderError::InvalidArgument(
                "variable payload byte length must be > 0".into(),
            ));
        }
        aligned.push(align_up(raw, PAYLOAD_ALIGN));
    }
    let mut unique = aligned.clone();
    unique.sort_unstable();
    unique.dedup();

    let mut class_chunks = Vec::new();
    let (mut group_lo, mut group_hi) = (unique[0], unique[0]);
    for &sz in &unique[1..] {
        if sz.saturating_mul(SIZE_CLASS_MAX_DEN) <= group_lo.saturating_mul(SIZE_CLASS_MAX_NUM) {
            group_hi = sz;
        } else {
            class_chunks.push(group_hi);
            (group_lo, group_hi) = (sz, sz);
        }
    }
    class_chunks.push(group_hi);

    let item_class = aligned
        .iter()
        .map(|&sz| class_chunks.partition_point(|&cb| cb < sz))
        .collect();
    Ok((class_chunks, item_class))
}

/// Plan a fixed-stride (`num_offset_tables == 0`) `SlabPool` for `max_slots` or `vram_budget`.
pub fn plan_fixed_stride(
    total_items: usize,
    max_slots: Option<usize>,
    vram_budget: Option<usize>,
    params: ArenaBudgetParams,
) -> Result<ArenaPlan> {
    if total_items == 0 {
        return Err(LoaderError::InvalidArgument(
            "SlabPool planning requires at least one registered item".into(),
        ));
    }
    let (stride, sc) = (params.meta_stride, params.scratch_slots);
    let map_bytes = total_items
        .checked_mul(std::mem::size_of::<i32>())
        .ok_or_else(|| LoaderError::InvalidArgument("slot map byte size overflow".into()))?;
    let vram_bytes_for = |slots: usize| -> Result<usize> {
        let map_mult = if slots > 0 && slots < total_items {
            3usize
        } else {
            1usize
        };
        slots
            .checked_add(sc)
            .and_then(|s| s.checked_mul(stride))
            .and_then(|b| {
                map_mult
                    .checked_mul(map_bytes)
                    .and_then(|m| b.checked_add(m))
            })
            .ok_or_else(|| {
                LoaderError::InvalidArgument("fixed-stride VRAM byte size overflow".into())
            })
    };

    let vram_slots = match (max_slots, vram_budget) {
        (Some(k), None) => k,
        (None, Some(budget)) => {
            let full_bytes = vram_bytes_for(total_items)?;
            let slots = if budget >= full_bytes {
                total_items
            } else {
                let fixed_overhead = sc
                    .checked_mul(stride)
                    .and_then(|a| 3usize.checked_mul(map_bytes).and_then(|m| a.checked_add(m)))
                    .ok_or_else(|| {
                        LoaderError::InvalidArgument(
                            "fixed-stride scratch/map overhead overflow".into(),
                        )
                    })?;
                (budget.saturating_sub(fixed_overhead) / stride).min(total_items)
            };
            let min_bytes = vram_bytes_for(slots)?;
            if budget < min_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "vram_budget={budget} cannot fit slot maps/scratch ({min_bytes}B required)"
                )));
            }
            slots
        }
        (None, None) => total_items,
        (Some(_), Some(_)) => {
            return Err(LoaderError::InvalidArgument(
                "specify at most one of max_slots or vram_budget".into(),
            ));
        }
    };

    let total_vram_bytes = vram_bytes_for(vram_slots)?;
    let cold = total_items.saturating_sub(vram_slots);
    let is_hybrid = vram_slots > 0 && cold > 0;
    let host_slots = if is_hybrid { cold + 1 } else { cold };
    let total_mapped_host_bytes = host_slots
        .checked_mul(stride)
        .ok_or_else(|| LoaderError::InvalidArgument("mapped host byte size overflow".into()))?;
    let mode = if cold == 0 {
        ArenaMode::AllVram
    } else if vram_slots == 0 {
        ArenaMode::ZeroVram
    } else {
        ArenaMode::HybridPaged
    };

    Ok(ArenaPlan {
        mode,
        num_classes: 1,
        vram_slots,
        host_slots,
        scratch_slots: sc,
        initial_vram_items: vram_slots.min(total_items),
        total_vram_bytes,
        total_mapped_host_bytes,
        item_class: vec![0; total_items],
        spare_host_slot_per_class: vec![is_hybrid.then_some(cold)],
        initial_item_slot: (0..total_items)
            .map(|i| {
                if i < vram_slots {
                    Ok(i)
                } else {
                    Err(i - vram_slots)
                }
            })
            .collect(),
        ..Default::default()
    })
}

/// Plan a variable-payload (`num_offset_tables > 0`) `SlabPool` for `max_slots` or `vram_budget`.
pub fn plan_variable(
    payload_sizes: &[usize],
    max_slots: Option<usize>,
    vram_budget: Option<usize>,
    params: ArenaBudgetParams,
) -> Result<ArenaPlan> {
    let (class_chunks, item_class) = build_size_classes(payload_sizes)?;
    let total_items = payload_sizes.len();
    let max_chunk = *class_chunks.last().unwrap_or(&PAYLOAD_ALIGN);
    let mut counts = vec![0usize; class_chunks.len()];
    for &c in &item_class {
        counts[c] += 1;
    }

    match (max_slots, vram_budget) {
        (None, None) => plan_packed(payload_sizes, &class_chunks, &item_class, true, params),
        (Some(0), None) => plan_packed(payload_sizes, &class_chunks, &item_class, false, params),
        (Some(k), None) if k >= total_items => {
            plan_packed(payload_sizes, &class_chunks, &item_class, true, params)
        }
        (Some(target_items), None) => {
            let page_bytes = align_up(max_chunk, PAYLOAD_ALIGN);
            let (mut lo, mut hi) = (1usize, max_pages_for(&class_chunks, &counts, page_bytes));
            let mut best_pages = None;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let (vram_items, host_slots, _) =
                    hybrid_totals(&class_chunks, &counts, page_bytes, mid, params);
                if vram_items >= target_items {
                    best_pages = (host_slots > 0).then_some(mid);
                    if mid == 1 {
                        break;
                    }
                    hi = mid - 1;
                } else {
                    lo = mid + 1;
                }
            }
            match best_pages {
                Some(p) => {
                    build_hybrid_plan(&class_chunks, &item_class, &counts, page_bytes, p, params)
                }
                None => plan_packed(payload_sizes, &class_chunks, &item_class, true, params),
            }
        }
        (None, Some(budget)) => {
            let all = plan_packed(payload_sizes, &class_chunks, &item_class, true, params)?;
            if budget >= all.total_vram_bytes {
                return Ok(all);
            }
            let zero = plan_packed(payload_sizes, &class_chunks, &item_class, false, params)?;
            if budget < zero.total_vram_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "vram_budget={budget} cannot fit slot maps/offsets/scratch ({}B required)",
                    zero.total_vram_bytes
                )));
            }
            let fixed =
                params.scratch_vram_bytes(max_chunk) + 3 * total_items * std::mem::size_of::<i32>();
            let avail = budget.saturating_sub(fixed);
            let page_bytes = choose_page_bytes(&class_chunks, &counts, max_chunk, avail);
            let max_pages = max_pages_for(&class_chunks, &counts, page_bytes);
            let (mut lo, mut hi) = (1usize, (avail / page_bytes).min(max_pages));
            let mut best_pages = None;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let (_, host_slots, total_vram) =
                    hybrid_totals(&class_chunks, &counts, page_bytes, mid, params);
                if host_slots > 0 && total_vram <= budget {
                    best_pages = Some(mid);
                    lo = mid + 1;
                } else {
                    hi = mid.saturating_sub(1);
                }
            }
            match best_pages {
                Some(p) => {
                    build_hybrid_plan(&class_chunks, &item_class, &counts, page_bytes, p, params)
                }
                None => Ok(zero),
            }
        }
        (Some(_), Some(_)) => Err(LoaderError::InvalidArgument(
            "specify at most one of max_slots or vram_budget".into(),
        )),
    }
}

/// Tight-packed 0%-waste `AllVram` (`all_vram=true`) or `ZeroVram` (`all_vram=false`) plan.
fn plan_packed(
    payload_sizes: &[usize],
    class_chunks: &[usize],
    item_class: &[usize],
    all_vram: bool,
    params: ArenaBudgetParams,
) -> Result<ArenaPlan> {
    let total = payload_sizes.len();
    let max_chunk_bytes = *class_chunks.last().unwrap_or(&PAYLOAD_ALIGN);
    let mut offsets = Vec::with_capacity(total);
    let mut cursor = 0usize;
    for &raw in payload_sizes {
        offsets.push(cursor);
        cursor = cursor
            .checked_add(align_up(raw, PAYLOAD_ALIGN))
            .ok_or_else(|| LoaderError::InvalidArgument("payload_bytes overflow".into()))?;
    }

    let map_bytes = total * std::mem::size_of::<i32>();
    let off_b = params.offset_bytes_per_slot();
    let mut plan = ArenaPlan {
        mode: if all_vram {
            ArenaMode::AllVram
        } else {
            ArenaMode::ZeroVram
        },
        max_chunk_bytes,
        num_classes: class_chunks.len(),
        class_chunks: class_chunks.to_vec(),
        class_cpp: vec![1; class_chunks.len()],
        item_class: item_class.to_vec(),
        spare_host_slot_per_class: vec![None; class_chunks.len()],
        ..Default::default()
    };
    if all_vram {
        plan.vram_slots = total;
        plan.initial_vram_items = total;
        plan.vram_payload_bytes = cursor;
        plan.total_vram_bytes = total * (params.meta_stride + off_b) + cursor + map_bytes;
        plan.vram_slot_chunk_offset = offsets;
        plan.initial_item_slot = (0..total).map(Ok).collect();
    } else {
        plan.host_slots = total;
        plan.scratch_slots = params.scratch_slots;
        plan.host_payload_offset = align_up(total * params.meta_stride, PAYLOAD_ALIGN);
        plan.host_payload_bytes = cursor;
        plan.total_vram_bytes =
            total * off_b + map_bytes + params.scratch_vram_bytes(max_chunk_bytes);
        plan.total_mapped_host_bytes = plan.host_payload_offset + cursor;
        plan.host_slot_chunk_offset = offsets;
        plan.initial_item_slot = (0..total).map(Err).collect();
    }
    Ok(plan)
}

fn max_pages_for(class_chunks: &[usize], counts: &[usize], page_bytes: usize) -> usize {
    class_chunks
        .iter()
        .zip(counts)
        .map(|(&cb, &cnt)| cnt.div_ceil((page_bytes / cb).max(1)))
        .sum()
}

fn choose_page_bytes(
    class_chunks: &[usize],
    counts: &[usize],
    max_chunk: usize,
    approx_budget: usize,
) -> usize {
    let (mut best_page, mut best_waste) = (align_up(max_chunk, PAYLOAD_ALIGN), u128::MAX);
    for mult in 1..=MAX_PAGE_MULT {
        let cand = align_up(max_chunk.saturating_mul(mult), PAYLOAD_ALIGN);
        if mult > 1 && approx_budget < cand.saturating_mul(MIN_PAGES_FOR_MULTI_CHUNK) {
            break;
        }
        let waste: u128 = class_chunks
            .iter()
            .zip(counts)
            .map(|(&cb, &cnt)| {
                let alloc = (cnt.div_ceil((cand / cb).max(1)) as u128) * (cand as u128);
                alloc.saturating_sub((cnt as u128) * (cb as u128))
            })
            .sum();
        if waste < best_waste {
            (best_page, best_waste) = (cand, waste);
        }
    }
    best_page
}

/// Proportional Hamilton largest-remainder VRAM page apportionment capped per class.
fn apportion_vram_pages(
    class_chunks: &[usize],
    counts: &[usize],
    page_bytes: usize,
    total_pages: usize,
) -> Vec<usize> {
    let k = class_chunks.len();
    let caps: Vec<usize> = (0..k)
        .map(|c| counts[c].div_ceil((page_bytes / class_chunks[c]).max(1)))
        .collect();
    if total_pages >= caps.iter().sum() {
        return caps;
    }
    let weights: Vec<u128> = (0..k)
        .map(|c| counts[c] as u128 * class_chunks[c] as u128)
        .collect();
    let mut pages = vec![0usize; k];
    let mut rem = total_pages;
    while rem > 0 {
        let active: u128 = (0..k)
            .filter(|&c| pages[c] < caps[c])
            .map(|c| weights[c])
            .sum();
        if active == 0 {
            break;
        }
        let mut rems = Vec::with_capacity(k);
        let before = rem;
        for c in 0..k {
            if pages[c] < caps[c] {
                let num = weights[c] * rem as u128;
                let take = ((num / active) as usize).min(caps[c] - pages[c]);
                pages[c] += take;
                rem -= take;
                if pages[c] < caps[c] {
                    rems.push((num % active, c));
                }
            }
        }
        rems.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, c) in rems.into_iter().take(rem) {
            pages[c] += 1;
            rem -= 1;
        }
        if rem == before {
            break;
        }
    }
    pages
}

/// Exact `(min_vram_items, max_vram_items)` achievable across `total_vram_pages` under any
/// cross-class page flip, accounting for at most one partial page (`counts[c] % cpp[c]`)
/// per class so `rebalance()` never needs GPU buffer reallocation.
fn resident_slot_bounds(
    class_chunks: &[usize],
    counts: &[usize],
    page_bytes: usize,
    total_vram_pages: usize,
) -> (usize, usize) {
    let mut page_weights: Vec<(usize, usize)> = Vec::with_capacity(class_chunks.len() * 2);
    for (&cb, &cnt) in class_chunks.iter().zip(counts) {
        if cnt == 0 {
            continue;
        }
        let cpp = (page_bytes / cb).max(1);
        let full = cnt / cpp;
        let rem = cnt % cpp;
        if full > 0 {
            page_weights.push((cpp, full));
        }
        if rem > 0 {
            page_weights.push((rem, 1));
        }
    }
    let pick = |weights: &[(usize, usize)]| -> usize {
        let (mut items, mut rem) = (0usize, total_vram_pages);
        for &(w, n) in weights {
            if rem == 0 {
                break;
            }
            let take = rem.min(n);
            items += take * w;
            rem -= take;
        }
        items
    };
    page_weights.sort_unstable_by_key(|&(w, _)| std::cmp::Reverse(w));
    let max_vram = pick(&page_weights);
    page_weights.reverse();
    let min_vram = pick(&page_weights);
    (min_vram, max_vram)
}

/// Exact `(vram_slots, host_slots)` metadata headroom for a `HybridPaged` layout.
fn hybrid_slot_counts(
    class_chunks: &[usize],
    counts: &[usize],
    page_bytes: usize,
    total_vram_pages: usize,
    vram_items: usize,
    host_items: usize,
) -> (usize, usize) {
    if host_items == 0 {
        return (vram_items, 0);
    }
    let k = class_chunks.len();
    if k == 1 {
        return (vram_items, host_items + 1);
    }
    let total = vram_items + host_items;
    let (min_v, max_v) = resident_slot_bounds(class_chunks, counts, page_bytes, total_vram_pages);
    let max_cpp = class_chunks
        .iter()
        .map(|&cb| (page_bytes / cb).max(1))
        .max()
        .unwrap_or(1);
    (
        max_v.max(vram_items),
        (total - min_v).max(host_items) + k + max_cpp,
    )
}

/// O(#classes) hybrid sizing probe used inside binary search (zero per-item allocations).
fn hybrid_totals(
    class_chunks: &[usize],
    counts: &[usize],
    page_bytes: usize,
    total_vram_pages: usize,
    params: ArenaBudgetParams,
) -> (usize, usize, usize) {
    let k = class_chunks.len();
    let total: usize = counts.iter().sum();
    let max_chunk = *class_chunks.last().unwrap_or(&PAYLOAD_ALIGN);
    let vram_pages = apportion_vram_pages(class_chunks, counts, page_bytes, total_vram_pages);
    let vram_items: usize = (0..k)
        .map(|c| (vram_pages[c] * (page_bytes / class_chunks[c]).max(1)).min(counts[c]))
        .sum();
    let host_items = total - vram_items;
    let (vram_slots, host_slots) = hybrid_slot_counts(
        class_chunks,
        counts,
        page_bytes,
        total_vram_pages,
        vram_items,
        host_items,
    );
    let vram_payload = vram_pages.iter().sum::<usize>().saturating_mul(page_bytes);
    let off_b = params.offset_bytes_per_slot();
    let total_vram = vram_slots
        .saturating_mul(params.meta_stride + off_b)
        .saturating_add(vram_payload)
        .saturating_add(host_slots.saturating_mul(off_b))
        .saturating_add(3 * total * std::mem::size_of::<i32>())
        .saturating_add(params.scratch_vram_bytes(max_chunk));
    (vram_items, host_slots, total_vram)
}

fn build_hybrid_plan(
    class_chunks: &[usize],
    item_class: &[usize],
    counts: &[usize],
    page_bytes: usize,
    total_vram_pages: usize,
    params: ArenaBudgetParams,
) -> Result<ArenaPlan> {
    let total = item_class.len();
    let k = class_chunks.len();
    let max_chunk_bytes = *class_chunks.last().unwrap_or(&PAYLOAD_ALIGN);
    let vram_pages_per_class =
        apportion_vram_pages(class_chunks, counts, page_bytes, total_vram_pages);
    let class_cpp: Vec<usize> = class_chunks
        .iter()
        .map(|&cb| (page_bytes / cb).max(1))
        .collect();

    let mut vram_cap = vec![0usize; k];
    let mut class_vram_free: Vec<Vec<(usize, usize)>> = vec![Vec::new(); k];
    let mut class_host_free: Vec<Vec<usize>> = vec![Vec::new(); k];
    let mut vram_pages: Vec<VramPage> = Vec::new();
    let mut host_pages: Vec<HostPage> = Vec::new();
    let (mut vram_cursor, mut host_cursor) = (0usize, 0usize);
    let (mut vram_items, mut host_items) = (0usize, 0usize);

    for c in 0..k {
        let (cb, cpp) = (class_chunks[c], class_cpp[c]);
        let vi = (vram_pages_per_class[c] * cpp).min(counts[c]);
        let hi = counts[c] - vi;
        vram_cap[c] = vi;
        vram_items += vi;
        host_items += hi;
        for _ in 0..vram_pages_per_class[c] {
            let p_idx = vram_pages.len();
            let p_off = vram_cursor;
            vram_pages.push(VramPage {
                offset: p_off,
                class_id: c,
                slots: Vec::with_capacity(cpp),
            });
            for j in 0..cpp {
                class_vram_free[c].push((p_idx, p_off + j * cb));
            }
            vram_cursor = vram_cursor.checked_add(page_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("vram_payload_bytes overflow".into())
            })?;
        }
        class_vram_free[c].reverse();
        for _ in 0..hi.div_ceil(cpp) {
            let p_off = host_cursor;
            host_pages.push(HostPage {
                offset: p_off,
                class_id: c,
            });
            for j in 0..cpp {
                class_host_free[c].push(p_off + j * cb);
            }
            host_cursor = host_cursor.checked_add(page_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("host_payload_bytes overflow".into())
            })?;
        }
        class_host_free[c].reverse();
    }

    let (vram_slots, host_slots) = hybrid_slot_counts(
        class_chunks,
        counts,
        page_bytes,
        total_vram_pages,
        vram_items,
        host_items,
    );

    let mut class_tail_chunk_offset = Vec::with_capacity(k);
    let mut spare_host_page_offset = None;
    if host_slots > 0 {
        for &cb in class_chunks {
            class_tail_chunk_offset.push(host_cursor);
            host_cursor = host_cursor.checked_add(cb).ok_or_else(|| {
                LoaderError::InvalidArgument("host_payload_bytes overflow".into())
            })?;
        }
        if k > 1 {
            spare_host_page_offset = Some(host_cursor);
            host_cursor = host_cursor.checked_add(page_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("host_payload_bytes overflow".into())
            })?;
        }
    }

    let mut placed_vram = vec![0usize; k];
    let mut vram_slot_chunk_offset = vec![0usize; vram_slots];
    let mut host_slot_chunk_offset = vec![0usize; host_slots];
    let mut initial_item_slot = Vec::with_capacity(total);
    let (mut next_v, mut next_h) = (0usize, 0usize);

    for &c in item_class {
        if placed_vram[c] < vram_cap[c] {
            let (vp_idx, off) = class_vram_free[c].pop().expect("vram quota verified");
            vram_slot_chunk_offset[next_v] = off;
            vram_pages[vp_idx].slots.push(next_v);
            placed_vram[c] += 1;
            initial_item_slot.push(Ok(next_v));
            next_v += 1;
        } else {
            let off = class_host_free[c].pop().expect("host quota verified");
            host_slot_chunk_offset[next_h] = off;
            initial_item_slot.push(Err(next_h));
            next_h += 1;
        }
    }

    let mut spare_host_slot_per_class = vec![None; k];
    for (c, &off) in class_tail_chunk_offset.iter().enumerate() {
        host_slot_chunk_offset[next_h] = off;
        spare_host_slot_per_class[c] = Some(next_h);
        next_h += 1;
    }

    let host_payload_offset = if host_slots == 0 {
        0
    } else {
        align_up(host_slots * params.meta_stride, PAYLOAD_ALIGN)
    };
    let (_, _, total_vram_bytes) =
        hybrid_totals(class_chunks, counts, page_bytes, total_vram_pages, params);

    Ok(ArenaPlan {
        mode: ArenaMode::HybridPaged,
        page_bytes,
        max_chunk_bytes,
        num_classes: k,
        vram_slots,
        host_slots,
        scratch_slots: params.scratch_slots,
        initial_vram_items: vram_items,
        vram_payload_bytes: vram_cursor,
        host_payload_offset,
        host_payload_bytes: host_cursor,
        total_vram_bytes,
        total_mapped_host_bytes: if host_slots == 0 {
            0
        } else {
            host_payload_offset + host_cursor
        },
        class_chunks: class_chunks.to_vec(),
        class_cpp,
        class_tail_chunk_offset,
        item_class: item_class.to_vec(),
        vram_slot_chunk_offset,
        host_slot_chunk_offset,
        spare_host_slot_per_class,
        initial_item_slot,
        vram_pages,
        host_pages,
        spare_host_page_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes_separate_half_bit_steps_and_cap_waste_at_5pct() {
        let trellis: Vec<usize> = [16, 20, 24, 28, 32, 36, 40, 44, 48]
            .into_iter()
            .map(|kb| kb * 1024)
            .collect();
        let (chunks, classes) = build_size_classes(&trellis).unwrap();
        assert_eq!(chunks.len(), 9);
        assert_eq!(classes, (0..9).collect::<Vec<_>>());

        let dense: Vec<usize> = (16..=64).map(|kb| kb * 1024).collect();
        let (d_chunks, d_classes) = build_size_classes(&dense).unwrap();
        assert!(d_chunks.len() < dense.len());
        for (&raw, &cid) in dense.iter().zip(&d_classes) {
            let cb = d_chunks[cid];
            assert!(cb >= raw && cb * 20 <= raw * 21);
        }
    }

    #[test]
    fn packed_all_vram_zero_vram_and_hybrid_budget_invariants() {
        let params = ArenaBudgetParams {
            meta_stride: 256,
            num_offset_tables: 2,
            scratch_slots: 2,
        };
        let mut sizes = Vec::new();
        sizes.extend(std::iter::repeat_n(16 * 1024, 8));
        sizes.extend(std::iter::repeat_n(32 * 1024, 8));
        sizes.extend(std::iter::repeat_n(48 * 1024, 8));
        let exact_sum: usize = sizes.iter().sum();

        let all = plan_variable(&sizes, None, None, params).unwrap();
        assert_eq!(all.mode, ArenaMode::AllVram);
        assert_eq!(all.vram_payload_bytes, exact_sum);
        assert_eq!(all.scratch_slots, 0);

        let zero = plan_variable(&sizes, Some(0), None, params).unwrap();
        assert_eq!(zero.mode, ArenaMode::ZeroVram);
        assert_eq!(zero.host_payload_bytes, exact_sum);
        assert!(plan_variable(&sizes, None, Some(zero.total_vram_bytes - 1), params).is_err());

        let budget = all.total_vram_bytes / 2 + 128 * 1024;
        let hyb = plan_variable(&sizes, None, Some(budget), params).unwrap();
        assert_eq!(hyb.mode, ArenaMode::HybridPaged);
        assert!(hyb.total_vram_bytes <= budget);
        assert_eq!(hyb.num_classes, 3);
        assert!(hyb.initial_vram_items > 0 && hyb.host_slots > 3);
        assert_eq!(hyb.spare_host_slot_per_class.iter().flatten().count(), 3);
        assert!(hyb.spare_host_page_offset.is_some());
        assert!(!hyb.vram_pages.is_empty() && !hyb.host_pages.is_empty());

        // Exact partial-page resident slot bounds: class 0 has 5 items @ cpp=3 (pages: 3, 2),
        // class 1 has 4 items @ cpp=1 (pages: 1, 1, 1, 1). For 5 VRAM pages: max=8, min=6.
        assert_eq!(resident_slot_bounds(&[64, 192], &[5, 4], 192, 5), (6, 8));
        assert_eq!(resident_slot_bounds(&[64, 192], &[5, 4], 192, 2), (2, 5));

        let (mut v_spans, mut h_spans) = (Vec::new(), Vec::new());
        for (i, &slot) in hyb.initial_item_slot.iter().enumerate() {
            match slot {
                Ok(vs) => v_spans.push((hyb.vram_slot_chunk_offset[vs], sizes[i])),
                Err(hs) => h_spans.push((hyb.host_slot_chunk_offset[hs], sizes[i])),
            }
        }
        for (spans, cap) in [
            (&mut v_spans, hyb.vram_payload_bytes),
            (&mut h_spans, hyb.host_payload_bytes),
        ] {
            spans.sort_unstable();
            for w in spans.windows(2) {
                assert!(w[0].0 + w[0].1 <= w[1].0);
            }
            assert!(spans.last().unwrap().0 + spans.last().unwrap().1 <= cap);
        }
    }
}
