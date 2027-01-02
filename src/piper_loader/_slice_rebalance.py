"""Slice tier grouping, VRAM budget planning, proportional pool splitting, and EWMA rebalance solver."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from piper_kernels.cache import slot_directory_storage_specs

from ._slice_layout import SliceLayout, SliceModuleSpan, ValidatedSlice

DEFAULT_TIER_TOLERANCE = 0.15
_REBALANCE_MIN_MISS_REDUCTION = 0.05
_REBALANCE_MIN_TRAFFIC_GAIN = 0.01


def _compute_slot_directory_bytes(
    num_slices: int, num_resident: int, num_scratch: int, *, has_slice_tier: bool = False, num_tiers: int = 1
) -> int:
    specs = slot_directory_storage_specs(
        num_items=num_slices, num_resident=num_resident, num_scratch=num_scratch, policy="ewma"
    )
    base = sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs.tensors.values())
    return base + (num_slices * 4 if has_slice_tier else 0) + (8 * num_tiers if num_tiers > 1 else 0)


@dataclass(frozen=True)
class _TierSpec:
    slice_ids: tuple[int, ...]
    payload_stride_bytes: tuple[int, ...]
    always_resident: bool = False
    resident_payload_bytes: int = 0

    @property
    def num_slices(self) -> int:
        return len(self.slice_ids)

    @property
    def total_payload_bytes(self) -> int:
        return sum(self.payload_stride_bytes)


@dataclass(frozen=True)
class SliceBudgetConfig:
    """Immutable sizing parameters and precomputed residency bounds for a `SliceLoader`."""

    num_slices: int
    layout: SliceLayout
    tiers: tuple[_TierSpec, ...]
    max_active: int
    max_control_slices: int
    mailbox_control_bytes: int
    directory_slot_bytes: int
    full_vram_bytes: int
    base_tier_num_resident: tuple[int, ...]
    min_vram_bytes: int

    @property
    def has_slice_tier(self) -> bool:
        return len(self.tiers) > 1 or any(tier.always_resident for tier in self.tiers)

    @property
    def rebalanceable_tier_indices(self) -> tuple[int, ...]:
        return tuple(
            i
            for i, tier in enumerate(self.tiers)
            if not tier.always_resident and self.base_tier_num_resident[i] < tier.num_slices
        )


def group_tiers(
    validated: Sequence[ValidatedSlice], *, tolerance: float, resident_ids: Sequence[int] = ()
) -> tuple[_TierSpec, ...]:
    resident_set = set(resident_ids)
    exact_map: dict[tuple[int, ...], list[int]] = {}
    for index, entry in enumerate(validated):
        if index not in resident_set:
            exact_map.setdefault(entry.payload_stride_bytes, []).append(index)
    exact = tuple(
        _TierSpec(tuple(exact_map[key]), key)
        for key in sorted(exact_map, key=lambda strides: (sum(strides), strides))
    )
    if tolerance == 0.0 or len(exact) <= 1:
        offloaded_tiers = exact
    else:
        buckets: list[tuple[list[int], list[int], list[int]]] = []
        for tier in exact:
            strides = tier.payload_stride_bytes
            for bucket_ids, low, high in buckets:
                next_low = [min(a, b) for a, b in zip(low, strides, strict=True)]
                next_high = [max(a, b) for a, b in zip(high, strides, strict=True)]
                if all(hi - lo <= lo * tolerance for lo, hi in zip(next_low, next_high, strict=True)):
                    bucket_ids.extend(tier.slice_ids)
                    low[:], high[:] = next_low, next_high
                    break
            else:
                buckets.append((list(tier.slice_ids), list(strides), list(strides)))
        offloaded_tiers = tuple(
            sorted(
                (_TierSpec(tuple(sorted(ids)), tuple(high)) for ids, _, high in buckets),
                key=lambda tier: (tier.total_payload_bytes, tier.payload_stride_bytes, tier.slice_ids),
            )
        )
    if not resident_ids:
        return offloaded_tiers
    resident = tuple(sorted(resident_ids))
    resident_bytes = sum(sum(validated[i].payload_stride_bytes) for i in resident)
    return (*offloaded_tiers, _TierSpec(resident, (), always_resident=True, resident_payload_bytes=resident_bytes))


def compute_scratch_stride_bytes(
    tiers: Sequence[_TierSpec], tier_num_resident: Sequence[int], num_tables: int
) -> tuple[int, ...]:
    return tuple(
        max(
            (
                tier.payload_stride_bytes[t]
                for tier, nr in zip(tiers, tier_num_resident, strict=True)
                if nr < tier.num_slices
            ),
            default=0,
        )
        for t in range(num_tables)
    )


def pack_device_offsets(
    tiers: Sequence[_TierSpec],
    tier_num_resident: Sequence[int],
    table_index: int,
    *,
    slice_payload_stride_bytes: Sequence[tuple[int, ...]],
    num_tail_slots: int,
    tail_stride_bytes: int,
) -> tuple[tuple[int, ...], int]:
    strides: list[int] = []
    for tier, nr in zip(tiers, tier_num_resident, strict=True):
        if nr > 0:
            strides.extend(
                (slice_payload_stride_bytes[s][table_index] for s in tier.slice_ids[:nr])
                if tier.always_resident
                else [tier.payload_stride_bytes[table_index]] * nr
            )
    strides.extend([tail_stride_bytes] * num_tail_slots)
    offsets = list(itertools.accumulate(strides, initial=0))
    return tuple(offsets[:-1]), offsets[-1]


def _compute_offload_vram_bytes(
    num_slices: int,
    layout: SliceLayout,
    tiers: Sequence[_TierSpec],
    tier_num_resident: Sequence[int],
    *,
    max_active: int,
    max_control_slices: int,
    mailbox_control_bytes: int,
) -> int:
    total_resident = sum(tier_num_resident)
    total_slots = total_resident + max_active
    num_tables = layout.num_offset_tables
    has_slice_tier = len(tiers) > 1 or any(tier.always_resident for tier in tiers)
    total = (
        total_slots * layout.record_stride_bytes
        + _compute_slot_directory_bytes(
            num_slices, total_resident, max_active, has_slice_tier=has_slice_tier, num_tiers=len(tiers)
        )
        + 2 * num_slices * 4
        + (2 * max_control_slices + 1) * 4
        + mailbox_control_bytes
    )
    if num_tables:
        scratch_strides = compute_scratch_stride_bytes(tiers, tier_num_resident, num_tables)
        total += sum(
            tier.resident_payload_bytes if tier.always_resident else nr * tier.total_payload_bytes
            for nr, tier in zip(tier_num_resident, tiers, strict=True)
        )
        total += max_active * sum(scratch_strides) + num_tables * (total_slots * 8 + num_slices * 4)
    return total


def compute_offload_vram_bytes(config: SliceBudgetConfig, tier_num_resident: Sequence[int]) -> int:
    return _compute_offload_vram_bytes(
        config.num_slices,
        config.layout,
        config.tiers,
        tier_num_resident,
        max_active=config.max_active,
        max_control_slices=config.max_control_slices,
        mailbox_control_bytes=config.mailbox_control_bytes,
    )


def build_budget_config(
    num_slices: int,
    layout: SliceLayout,
    tiers: tuple[_TierSpec, ...],
    slice_payload_stride_bytes: Sequence[tuple[int, ...]],
    *,
    max_active: int,
    max_control_slices: int,
    mailbox_control_bytes: int,
) -> SliceBudgetConfig:
    full_vram_bytes = (
        num_slices * layout.record_stride_bytes
        + sum(sum(strides) for strides in slice_payload_stride_bytes)
        + layout.num_offset_tables * num_slices * 8
    )

    def _cost(nr: Sequence[int]) -> int:
        return _compute_offload_vram_bytes(
            num_slices,
            layout,
            tiers,
            nr,
            max_active=max_active,
            max_control_slices=max_control_slices,
            mailbox_control_bytes=mailbox_control_bytes,
        )

    resident = [tier.num_slices if tier.always_resident else 0 for tier in tiers]
    if len(tiers) > 1 and layout.num_offset_tables > 0:
        # Auto-keep any giant tier resident when full residency costs <= the scratch overhead it forces.
        while True:
            offloaded = [i for i, t in enumerate(tiers) if not t.always_resident and resident[i] < t.num_slices]
            if len(offloaded) <= 1:
                break
            best_i, best_cost = -1, _cost(resident)
            for i in offloaded:
                cand = list(resident)
                cand[i] = tiers[i].num_slices
                if (cost := _cost(cand)) < best_cost:
                    best_i, best_cost = i, cost
            if best_i < 0:
                break
            resident[best_i] = tiers[best_i].num_slices
    base_resident = tuple(resident)
    min_vram_bytes = (
        full_vram_bytes
        if all(nr >= t.num_slices for nr, t in zip(base_resident, tiers, strict=True))
        else min(_cost(base_resident), full_vram_bytes)
    )
    has_tier = len(tiers) > 1 or any(t.always_resident for t in tiers)
    dir_slot_bytes = _compute_slot_directory_bytes(
        num_slices, 1, max_active, has_slice_tier=has_tier, num_tiers=len(tiers)
    ) - _compute_slot_directory_bytes(
        num_slices, 0, max_active, has_slice_tier=has_tier, num_tiers=len(tiers)
    )
    return SliceBudgetConfig(
        num_slices, layout, tiers, max_active, max_control_slices, mailbox_control_bytes,
        dir_slot_bytes, full_vram_bytes, base_resident, min_vram_bytes,
    )


def compute_tier_slot_vram_bytes(config: SliceBudgetConfig, tier: _TierSpec) -> int:
    """Marginal VRAM bytes for one resident slot in an evictable tier."""
    return (
        config.layout.record_stride_bytes
        + tier.total_payload_bytes
        + 8 * config.layout.num_offset_tables
        + config.directory_slot_bytes
    )


def fit_tier_surplus(
    config: SliceBudgetConfig,
    tier_num_resident: list[int],
    offloaded_indices: Sequence[int],
    budget: int,
    *,
    floor: Sequence[int] | None = None,
) -> None:
    surplus = budget - compute_offload_vram_bytes(config, tier_num_resident)
    if surplus <= 0:
        return
    min_res = config.base_tier_num_resident if floor is None else floor
    slot_bytes = {i: compute_tier_slot_vram_bytes(config, config.tiers[i]) for i in offloaded_indices}
    total_demand = sum((config.tiers[i].num_slices - tier_num_resident[i]) * slot_bytes[i] for i in offloaded_indices)
    if total_demand <= 0:
        return
    for i in offloaded_indices:
        rem = config.tiers[i].num_slices - tier_num_resident[i]
        # Demand-weighted split gives every tier the same initial residency fraction.
        tier_num_resident[i] = min(config.tiers[i].num_slices, tier_num_resident[i] + (surplus * rem) // total_demand)
    while compute_offload_vram_bytes(config, tier_num_resident) > budget:
        shrunk = next((i for i in reversed(offloaded_indices) if tier_num_resident[i] > min_res[i]), -1)
        if shrunk < 0:
            break
        tier_num_resident[shrunk] -= 1
    while True:
        progressed = False
        for i in offloaded_indices:
            if tier_num_resident[i] < config.tiers[i].num_slices:
                tier_num_resident[i] += 1
                if compute_offload_vram_bytes(config, tier_num_resident) <= budget:
                    progressed = True
                else:
                    tier_num_resident[i] -= 1
        if not progressed:
            break


def plan_strided_resident_slices(
    tiers: Sequence[_TierSpec], tier_num_resident: Sequence[int], spans: Sequence[SliceModuleSpan]
) -> list[int]:
    """Distribute each evictable tier's initial VRAM resident slots evenly across layers."""
    result: list[int] = []
    for tier, nr in zip(tiers, tier_num_resident, strict=True):
        if nr <= 0:
            continue
        if tier.always_resident or nr >= tier.num_slices or len(spans) <= 1:
            result.extend(tier.slice_ids[:nr])
            continue
        prefix = prev = 0
        for span in spans:
            bucket = [s for s in tier.slice_ids if span.slice_offset <= s < span.slice_offset + span.num_slices]
            prefix += len(bucket)
            curr = (prefix * nr) // tier.num_slices
            result.extend(bucket[: curr - prev])
            prev = curr
    return result


def plan_tier_num_resident(config: SliceBudgetConfig, budget: int | None) -> tuple[int, ...] | None:
    """Return per-tier resident counts for `budget`, or `None` when all-VRAM fits."""
    if budget is None or budget >= config.full_vram_bytes:
        return None
    if budget < config.min_vram_bytes:
        raise ValueError(
            f"max_vram_bytes ({budget}) is below minimum required ({config.min_vram_bytes}) for "
            f"max_active_slices={config.max_active} scratch slots and SlotDirectory metadata."
        )
    resident = list(config.base_tier_num_resident)
    offloaded_indices = config.rebalanceable_tier_indices
    if not offloaded_indices:
        return None
    fit_tier_surplus(config, resident, offloaded_indices, budget)
    return (
        None
        if all(nr >= t.num_slices for nr, t in zip(resident, config.tiers, strict=True))
        else tuple(resident)
    )


def plan_loader_budgets(
    configs: Sequence[SliceBudgetConfig], total_budget: int
) -> list[tuple[int, ...] | None]:
    """Distribute `total_budget` proportionally across slice pools and return per-pool resident plans."""
    if not configs:
        return []
    allocated = [c.min_vram_bytes for c in configs]
    surplus = max(0, total_budget - sum(allocated))
    while surplus > 0:
        headrooms = [max(0, c.full_vram_bytes - b) for c, b in zip(configs, allocated, strict=True)]
        total_headroom = sum(headrooms)
        if total_headroom == 0:
            break
        given = 0
        for i, headroom in enumerate(headrooms):
            if headroom > 0:
                add = min(headroom, (surplus * headroom) // total_headroom)
                allocated[i] += add
                given += add
        if given == 0:
            for i, headroom in enumerate(headrooms):
                if headroom > 0 and surplus > 0:
                    add = min(headroom, surplus)
                    allocated[i] += add
                    surplus -= add
            break
        surplus -= given
    return [plan_tier_num_resident(c, b) for c, b in zip(configs, allocated, strict=True)]


# --- Mixed-bitrate EWMA rebalance solver ------------------------------------


def _build_candidate_full_subsets(rebalance_indices: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Proper subsets of rebalanceable tiers to saturate (unlocking variable scratch savings)."""
    n = len(rebalance_indices)
    if n <= 4:
        return tuple(c for k in range(n) for c in itertools.combinations(rebalance_indices, k))
    return tuple(
        dict.fromkeys(((), *(rebalance_indices[i:] for i in range(1, n)), *((i,) for i in rebalance_indices)))
    )


def _fit_greedy_tiers(
    allocated: dict[int, int],
    remaining: int,
    free_indices: tuple[int, ...],
    limits: Mapping[int, int],
    values: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
) -> int:
    while True:
        best_i, best_key = -1, (-1.0, -1.0, 0)
        for i in free_indices:
            nr = allocated[i]
            if nr < limits[i] and (cost := slot_vram[i]) <= remaining:
                val = values[i][nr]
                if (cand := (val / cost, val, -cost)) > best_key:
                    best_i, best_key = i, cand
        if best_i < 0:
            return remaining
        allocated[best_i] += 1
        remaining -= slot_vram[best_i]


def _solve_free_tiers(
    free_indices: tuple[int, ...],
    remaining: int,
    limits: Mapping[int, int],
    values: Mapping[int, list[float]],
    prefix_values: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
) -> tuple[dict[int, int], float, int]:
    """Solve linear non-full tiers: exact for K<=2 and Dantzig-seeded greedy for K>=3."""
    if len(free_indices) == 1:
        t = free_indices[0]
        nr = min(limits[t], remaining // slot_vram[t])
        return {t: nr}, prefix_values[t][nr], nr * slot_vram[t]

    if len(free_indices) == 2:
        t0, t1 = free_indices
        c0, c1 = slot_vram[t0], slot_vram[t1]
        hi0, hi1 = min(limits[t0], remaining // c0), min(limits[t1], remaining // c1)
        if hi0 > hi1:
            t0, t1, c0, c1, hi0, hi1 = t1, t0, c1, c0, hi1, hi0
        best_pair, best_key = (0, 0), (-1.0, 0)
        for r0 in range(hi0 + 1):
            u0 = r0 * c0
            r1 = min(hi1, (remaining - u0) // c1)
            key = (prefix_values[t0][r0] + prefix_values[t1][r1], -(u0 + r1 * c1))
            if key > best_key:
                best_pair, best_key = (r0, r1), key
        return {t0: best_pair[0], t1: best_pair[1]}, best_key[0], -best_key[1]

    best_alloc, best_key = dict.fromkeys(free_indices, 0), (-1.0, 0)
    seeds: list[tuple[int, int] | None] = [
        None,
        *((i, min(limits[i], remaining // slot_vram[i])) for i in free_indices),
    ]
    for seed in seeds:
        alloc = dict.fromkeys(free_indices, 0)
        rem = remaining
        if seed is not None:
            t_i, nr = seed
            if nr == 0:
                continue
            alloc[t_i] = nr
            rem -= nr * slot_vram[t_i]
        rem = _fit_greedy_tiers(alloc, rem, free_indices, limits, values, slot_vram)
        key = (sum(prefix_values[i][alloc[i]] for i in free_indices), -(remaining - rem))
        if key > best_key:
            best_alloc, best_key = alloc, key
    return best_alloc, best_key[0], -best_key[1]


def _solve_rebalance_regimes(
    config: SliceBudgetConfig,
    rebalance_indices: tuple[int, ...],
    values: Mapping[int, list[float]],
    prefix_values: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
    budget: int,
) -> list[int]:
    """Enumerate full-tier scratch-shrink regimes and solve each linear remainder."""
    base = config.base_tier_num_resident
    assert all(base[i] == 0 for i in rebalance_indices)
    limits = {
        i: min(config.tiers[i].num_slices - 1, sum(1 for v in values[i] if v > 0.0))
        for i in rebalance_indices
    }
    best_resident, best_key = list(base), (-1.0, 0)  # (saved_bytes, -total_cost)
    for full_subset in _build_candidate_full_subsets(rebalance_indices):
        cand = list(base)
        for i in full_subset:
            cand[i] = config.tiers[i].num_slices
        base_cost = compute_offload_vram_bytes(config, cand)
        if base_cost > budget:
            continue
        free_indices = tuple(i for i in rebalance_indices if i not in full_subset)
        alloc, free_saved, extra = _solve_free_tiers(
            free_indices, budget - base_cost, limits, values, prefix_values, slot_vram
        )
        full_saved = sum(prefix_values[i][config.tiers[i].num_slices] for i in full_subset)
        if (key := (full_saved + free_saved, -(base_cost + extra))) > best_key:
            for i, nr in alloc.items():
                cand[i] = nr
            best_resident, best_key = cand, key
    return best_resident


def plan_tier_rebalance(
    config: SliceBudgetConfig,
    current_tier_num_resident: tuple[int, ...],
    ewma_scores: Sequence[float],
    slice_payload_bytes: Sequence[tuple[int, ...]],
    *,
    budget: int,
    min_miss_reduction: float = _REBALANCE_MIN_MISS_REDUCTION,
    min_traffic_gain: float = _REBALANCE_MIN_TRAFFIC_GAIN,
) -> tuple[tuple[int, ...], list[int]] | None:
    """Plan cross-tier VRAM slot reallocation maximizing saved PCIe miss bytes per VRAM byte."""
    rebalance_indices = config.rebalanceable_tier_indices
    if len(rebalance_indices) < 2 or budget < config.min_vram_bytes:
        return None
    if len(ewma_scores) != config.num_slices:
        raise ValueError(f"ewma_scores length ({len(ewma_scores)}) must match num_slices ({config.num_slices}).")

    raw_scores = [s if math.isfinite(s := float(raw)) and s > 0.0 else 0.0 for raw in ewma_scores]
    max_score = max((raw_scores[s] for i in rebalance_indices for s in config.tiers[i].slice_ids), default=0.0)
    if max_score <= 0.0:
        return None
    scores = [s / max_score for s in raw_scores]

    record_bytes = config.layout.record_stride_bytes
    transfer_bytes = [record_bytes + sum(payload) for payload in slice_payload_bytes]
    slot_vram = {i: compute_tier_slot_vram_bytes(config, config.tiers[i]) for i in rebalance_indices}

    sorted_slices: dict[int, list[int]] = {}
    values: dict[int, list[float]] = {}
    prefix_values: dict[int, list[float]] = {}
    for i in rebalance_indices:
        ordered = sorted(config.tiers[i].slice_ids, key=lambda s: (-scores[s], -transfer_bytes[s], s))
        sorted_slices[i] = ordered
        tier_values = [scores[s] * transfer_bytes[s] for s in ordered]
        values[i] = tier_values
        prefix_values[i] = list(itertools.accumulate(tier_values, initial=0.0))

    total_traffic = sum(prefix_values[i][-1] for i in rebalance_indices)
    current_saved = sum(prefix_values[i][current_tier_num_resident[i]] for i in rebalance_indices)
    current_miss = total_traffic - current_saved
    if total_traffic <= 0.0 or current_miss <= 0.0:
        return None

    resident = _solve_rebalance_regimes(config, rebalance_indices, values, prefix_values, slot_vram, budget)
    fit_tier_surplus(config, resident, rebalance_indices, budget, floor=tuple(resident))

    new_resident = tuple(resident)
    if (
        new_resident == current_tier_num_resident
        or all(nr >= t.num_slices for nr, t in zip(new_resident, config.tiers, strict=True))
        or compute_offload_vram_bytes(config, new_resident) > budget
    ):
        return None

    gain = sum(prefix_values[i][new_resident[i]] for i in rebalance_indices) - current_saved
    if gain <= 0.0 or gain < min_miss_reduction * current_miss or gain < min_traffic_gain * total_traffic:
        return None

    resident_slices: list[int] = []
    for i, (tier, nr) in enumerate(zip(config.tiers, new_resident, strict=True)):
        resident_slices.extend(sorted_slices[i][:nr] if i in sorted_slices else tier.slice_ids[:nr])
    return new_resident, resident_slices
