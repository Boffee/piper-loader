"""Mixed-bitrate EWMA tier rebalance solver for `SliceLoader`."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence

from ._slice_layout import (
    SliceBudgetConfig,
    compute_offload_vram_bytes,
    compute_tier_slot_vram_bytes,
    fit_tier_surplus,
)

_REBALANCE_MIN_MISS_REDUCTION = 0.05
_REBALANCE_MIN_TRAFFIC_GAIN = 0.01


def _build_candidate_full_subsets(rebalance_indices: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Proper subsets of rebalanceable tiers to saturate (unlocking variable scratch savings)."""
    num_tiers = len(rebalance_indices)
    if num_tiers <= 4:
        return tuple(
            combination
            for subset_size in range(num_tiers)
            for combination in itertools.combinations(rebalance_indices, subset_size)
        )
    return tuple(
        dict.fromkeys(
            (
                (),
                *(rebalance_indices[start:] for start in range(1, num_tiers)),
                *((index,) for index in rebalance_indices),
            )
        )
    )


def _solve_greedy_linear(
    allocated: dict[int, int],
    remaining: int,
    free_indices: Sequence[int],
    limits: Mapping[int, int],
    values: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
) -> int:
    while True:
        best_index, best_key = -1, (-1.0, -1.0, 0)
        for index in free_indices:
            resident = allocated[index]
            if resident < limits[index] and (slot_cost := slot_vram[index]) <= remaining:
                value = values[index][resident]
                if (key := (value / slot_cost, value, -slot_cost)) > best_key:
                    best_index, best_key = index, key
        if best_index < 0:
            return remaining
        allocated[best_index] += 1
        remaining -= slot_vram[best_index]


def _solve_two_linear(
    first_tier: int,
    second_tier: int,
    remaining: int,
    limits: Mapping[int, int],
    prefix_values: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
) -> tuple[dict[int, int], float, int]:
    """Exact O(min(high0, high1)) optimum for two strictly-linear non-full tiers."""
    first_cost, second_cost = slot_vram[first_tier], slot_vram[second_tier]
    first_high = min(limits[first_tier], remaining // first_cost)
    second_high = min(limits[second_tier], remaining // second_cost)
    if first_high > second_high:
        first_tier, second_tier = second_tier, first_tier
        first_cost, second_cost = second_cost, first_cost
        first_high, second_high = second_high, first_high
    best_first, best_second, best_key = 0, 0, (-1.0, 0)
    for first_resident in range(first_high + 1):
        used_first = first_resident * first_cost
        second_resident = min(second_high, (remaining - used_first) // second_cost)
        key = (
            prefix_values[first_tier][first_resident]
            + prefix_values[second_tier][second_resident],
            -(used_first + second_resident * second_cost),
        )
        if key > best_key:
            best_first, best_second, best_key = first_resident, second_resident, key
    return {first_tier: best_first, second_tier: best_second}, best_key[0], -best_key[1]


def _solve_multi_linear(
    free_indices: Sequence[int],
    remaining: int,
    limits: Mapping[int, int],
    values: Mapping[int, list[float]],
    prefix_values: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
) -> tuple[dict[int, int], float, int]:
    """Pure-linear greedy plus single-tier Dantzig seeds for 3+ non-full tiers."""
    best_allocated = dict.fromkeys(free_indices, 0)
    best_key = (-1.0, 0)
    seeds: list[tuple[int, int] | None] = [
        None,
        *(
            (tier_index, min(limits[tier_index], remaining // slot_vram[tier_index]))
            for tier_index in free_indices
        ),
    ]
    for seed in seeds:
        allocated = dict.fromkeys(free_indices, 0)
        candidate_remaining = remaining
        if seed is not None:
            tier_index, seed_slots = seed
            if seed_slots == 0:
                continue
            allocated[tier_index] = seed_slots
            candidate_remaining -= seed_slots * slot_vram[tier_index]
        candidate_remaining = _solve_greedy_linear(
            allocated, candidate_remaining, free_indices, limits, values, slot_vram
        )
        key = (
            sum(prefix_values[index][allocated[index]] for index in free_indices),
            -(remaining - candidate_remaining),
        )
        if key > best_key:
            best_allocated, best_key = allocated, key
    return best_allocated, best_key[0], -best_key[1]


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
    assert all(base[index] == 0 for index in rebalance_indices)
    limits = {
        index: min(config.tiers[index].num_slices - 1, sum(1 for value in values[index] if value > 0.0))
        for index in rebalance_indices
    }
    best_resident = list(base)
    best_key = (-1.0, 0)  # (saved_bytes, -total_cost)
    for full_subset in _build_candidate_full_subsets(rebalance_indices):
        candidate = list(base)
        for index in full_subset:
            candidate[index] = config.tiers[index].num_slices
        base_cost = compute_offload_vram_bytes(config, candidate)
        if base_cost > budget:
            continue
        remaining = budget - base_cost
        free_indices = tuple(index for index in rebalance_indices if index not in full_subset)
        if len(free_indices) == 1:
            only = free_indices[0]
            resident_slots = min(limits[only], remaining // slot_vram[only])
            allocated = {only: resident_slots}
            free_saved = prefix_values[only][resident_slots]
            extra = resident_slots * slot_vram[only]
        elif len(free_indices) == 2:
            allocated, free_saved, extra = _solve_two_linear(
                free_indices[0], free_indices[1], remaining, limits, prefix_values, slot_vram
            )
        else:
            allocated, free_saved, extra = _solve_multi_linear(
                free_indices, remaining, limits, values, prefix_values, slot_vram
            )
        full_saved = sum(
            prefix_values[index][config.tiers[index].num_slices] for index in full_subset
        )
        if (key := (full_saved + free_saved, -(base_cost + extra))) > best_key:
            for index, resident_slots in allocated.items():
                candidate[index] = resident_slots
            best_resident, best_key = candidate, key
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
    """Plan cross-tier VRAM slot reallocation maximizing saved PCIe miss bytes per VRAM byte.

    Returns `(new_tier_num_resident, new_resident_slices)` when shifting tier slot counts
    reduces expected cross-tier miss bytes above hysteresis thresholds within `budget`, or
    `None` when the current allocation should stay untouched (zero reallocation).
    """
    rebalance_indices = config.rebalanceable_tier_indices
    if len(rebalance_indices) < 2 or budget < config.min_vram_bytes:
        return None
    if len(ewma_scores) != config.num_slices:
        raise ValueError(
            f"ewma_scores length ({len(ewma_scores)}) must match num_slices ({config.num_slices})."
        )

    raw_scores = [
        score if math.isfinite(score := float(raw)) and score > 0.0 else 0.0
        for raw in ewma_scores
    ]
    max_score = max(
        (raw_scores[slice_id] for index in rebalance_indices for slice_id in config.tiers[index].slice_ids),
        default=0.0,
    )
    if max_score <= 0.0:
        return None
    scores = [score / max_score for score in raw_scores]

    record_bytes = config.layout.record_stride_bytes
    transfer_bytes = [record_bytes + sum(payload) for payload in slice_payload_bytes]
    slot_vram = {
        index: compute_tier_slot_vram_bytes(config, config.tiers[index])
        for index in rebalance_indices
    }

    sorted_slices: dict[int, list[int]] = {}
    values: dict[int, list[float]] = {}
    prefix_values: dict[int, list[float]] = {}
    for index in rebalance_indices:
        ordered = sorted(
            config.tiers[index].slice_ids,
            key=lambda slice_id: (-scores[slice_id], -transfer_bytes[slice_id], slice_id),
        )
        sorted_slices[index] = ordered
        tier_values = [scores[slice_id] * transfer_bytes[slice_id] for slice_id in ordered]
        values[index] = tier_values
        prefix_values[index] = list(itertools.accumulate(tier_values, initial=0.0))

    total_traffic = sum(prefix_values[index][-1] for index in rebalance_indices)
    current_saved = sum(
        prefix_values[index][current_tier_num_resident[index]] for index in rebalance_indices
    )
    current_miss = total_traffic - current_saved
    if total_traffic <= 0.0 or current_miss <= 0.0:
        return None

    resident = _solve_rebalance_regimes(
        config, rebalance_indices, values, prefix_values, slot_vram, budget
    )
    fit_tier_surplus(config, resident, rebalance_indices, budget, floor=tuple(resident))

    new_resident = tuple(resident)
    if (
        new_resident == current_tier_num_resident
        or all(
            num_resident >= tier.num_slices
            for num_resident, tier in zip(new_resident, config.tiers, strict=True)
        )
        or compute_offload_vram_bytes(config, new_resident) > budget
    ):
        return None

    gain = (
        sum(prefix_values[index][new_resident[index]] for index in rebalance_indices)
        - current_saved
    )
    if (
        gain <= 0.0
        or gain < min_miss_reduction * current_miss
        or gain < min_traffic_gain * total_traffic
    ):
        return None

    resident_slices: list[int] = []
    for index, (tier, num_resident) in enumerate(zip(config.tiers, new_resident, strict=True)):
        resident_slices.extend(
            sorted_slices[index][:num_resident]
            if index in sorted_slices
            else tier.slice_ids[:num_resident]
        )
    return new_resident, resident_slices
