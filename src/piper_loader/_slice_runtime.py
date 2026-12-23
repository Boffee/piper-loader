"""Internal offload runtime construction and wave-streaming execution for `SliceLoader`."""

from __future__ import annotations

import contextlib
import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.cache import (
    ExchangePlan,
    SlotDirectory,
    cache_build_wave_map_,
    cache_exchange_slabs_,
    cache_plan_waves_,
)

from ._packing import run_best_effort
from ._slice_layout import (
    SliceBudgetConfig,
    SliceModuleSpan,
    compute_offload_vram_bytes,
    compute_tier_slot_vram_bytes,
    fit_tier_surplus,
)
from ._staging import (
    EntryGuard,
    MailboxHandle,
    compute_mailbox_max_entries,
    enter_device_context,
    get_current_stream_handle,
)
from .host_store import HostStore

_REBALANCE_MIN_MISS_REDUCTION = 0.05
_REBALANCE_MIN_TRAFFIC_GAIN = 0.01


@dataclass(frozen=True)
class WaveStreams:
    copy_stream: torch.cuda.Stream
    plan_ready: torch.cuda.Event
    control_d2h: torch.cuda.Event
    copy_join: torch.cuda.Event
    wave_ready: tuple[torch.cuda.Event, torch.cuda.Event]
    wave_done: tuple[torch.cuda.Event, torch.cuda.Event]

    @classmethod
    def create(cls, device: torch.device) -> WaveStreams:
        def _create_event() -> torch.cuda.Event:
            return torch.cuda.Event(enable_timing=False)

        with torch.cuda.device(device):
            return cls(
                torch.cuda.Stream(device=device),
                _create_event(),
                _create_event(),
                _create_event(),
                (_create_event(), _create_event()),
                (_create_event(), _create_event()),
            )


@dataclass(frozen=True)
class SliceStorageIds:
    fixed_entry_ids: Sequence[int]
    payload_entry_ids: Sequence[Sequence[int]]
    slice_payload_bytes: Sequence[tuple[int, ...]]


@dataclass(frozen=True)
class OffloadRuntime:
    device: torch.device
    device_slabs: tuple[torch.Tensor, ...]
    slot_offsets: tuple[torch.Tensor | None, ...]
    directory: SlotDirectory
    tier_num_resident: tuple[int, ...]
    slice_bytes_gpu: tuple[torch.Tensor | None, ...]
    slab_transfer_bytes: tuple[int, ...]
    fetch_slices_gpu: torch.Tensor
    destination_slots_gpu: torch.Tensor
    num_operations_gpu: torch.Tensor
    num_operations_host: torch.Tensor
    wave_maps: tuple[torch.Tensor, torch.Tensor]
    compute_mailbox: MailboxHandle
    compute_tag: int
    copy_mailbox: MailboxHandle | None
    copy_tag: int

    def drain(self) -> None:
        steps: list[Callable[[], None]] = []
        if self.copy_mailbox is not None:
            steps.append(self.copy_mailbox.drain)
        steps.append(self.compute_mailbox.drain)
        run_best_effort(steps)

    def close(self) -> None:
        close_steps: list[Callable[[], None]] = []
        if self.copy_mailbox is not None:
            close_steps.append(self.copy_mailbox.close)
        close_steps.append(self.compute_mailbox.close)
        run_best_effort(close_steps)

    def stage_slices(
        self,
        mailbox: MailboxHandle,
        tag: int,
        plan: ExchangePlan,
        range_start: int,
        range_end: int,
        destination_slot_base: int,
    ) -> None:
        if range_start >= range_end:
            return
        mailbox.validate_status()
        if mailbox.mailbox is None:
            return
        cache_exchange_slabs_(
            self.device_slabs,
            mailbox.mailbox,
            plan=plan,
            slot_offsets=self.slot_offsets,
            slot_bytes=self.slab_transfer_bytes,
            item_bytes=self.slice_bytes_gpu,
            slot_start=0 if plan.dst_slots is not None else destination_slot_base,
            slice_start=range_start,
            slice_len=range_end - range_start,
            tag=tag,
        )

    def _stage_wave(
        self,
        mailbox: MailboxHandle,
        tag: int,
        plan: ExchangePlan,
        wave: int,
        wave_buffer_index: int,
        *,
        wave_slots: int,
        max_misses: int,
        double_buffer: bool,
    ) -> None:
        cache_build_wave_map_(
            plan,
            self.directory,
            wave,
            out=self.wave_maps[wave_buffer_index],
            double_buffer=double_buffer,
        )
        wave_start = wave * wave_slots
        self.stage_slices(
            mailbox,
            tag,
            plan,
            wave_start,
            min(wave_start + wave_slots, max_misses),
            self.directory.num_resident + (wave_buffer_index * wave_slots if double_buffer else 0),
        )

    def _resolve_num_waves(
        self,
        streams: WaveStreams | None,
        *,
        capturing: bool,
        max_waves: int,
        wave_slots: int,
    ) -> int:
        if capturing or self.device.type == "meta":
            return max_waves
        if streams is not None:
            streams.control_d2h.synchronize()
        actual = int(self.num_operations_host[0].item())
        return 0 if actual <= 0 else min(max_waves, (actual + wave_slots - 1) // wave_slots)

    def _stream_waves_single(
        self,
        streams: WaveStreams | None,
        plan: ExchangePlan,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        capturing: bool,
        wave_slots: int,
        max_misses: int,
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        start, end = span.slice_offset, span.slice_offset + span.num_slices
        max_waves = (max_misses + wave_slots - 1) // wave_slots
        if not capturing and self.device.type == "cuda":
            with torch.inference_mode(False):
                self.num_operations_host.copy_(plan.num_ops, non_blocking=True)
            if streams is not None:
                streams.control_d2h.record(torch.cuda.current_stream(self.device))
        yield views, ids, self.directory.item_to_slot[start:end], False
        num_waves = self._resolve_num_waves(
            streams, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots
        )
        for wave in range(num_waves):
            self._stage_wave(
                self.compute_mailbox,
                self.compute_tag,
                plan,
                wave,
                0,
                wave_slots=wave_slots,
                max_misses=max_misses,
                double_buffer=False,
            )
            yield views, ids, self.wave_maps[0][start:end], True

    def _stream_waves_double(
        self,
        streams: WaveStreams,
        plan: ExchangePlan,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        capturing: bool,
        wave_slots: int,
        max_misses: int,
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        assert self.copy_mailbox is not None
        start, end = span.slice_offset, span.slice_offset + span.num_slices
        max_waves = (max_misses + wave_slots - 1) // wave_slots
        compute_stream, copy_stream = torch.cuda.current_stream(self.device), streams.copy_stream
        streams.plan_ready.record(compute_stream)
        copy_stream.wait_event(streams.plan_ready)
        exception_active = False
        try:
            with torch.cuda.stream(copy_stream):
                if not capturing:
                    with torch.inference_mode(False):
                        self.num_operations_host.copy_(plan.num_ops, non_blocking=True)
                    streams.control_d2h.record(copy_stream)
                self._stage_wave(
                    self.copy_mailbox,
                    self.copy_tag,
                    plan,
                    0,
                    0,
                    wave_slots=wave_slots,
                    max_misses=max_misses,
                    double_buffer=True,
                )
                streams.wave_ready[0].record(copy_stream)

            yield views, ids, self.directory.item_to_slot[start:end], False
            num_waves = self._resolve_num_waves(
                streams, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots
            )
            for wave in range(num_waves):
                wave_buffer_index = wave & 1
                compute_stream.wait_event(streams.wave_ready[wave_buffer_index])
                if wave + 1 < num_waves:
                    next_index = (wave + 1) & 1
                    if wave >= 1:
                        copy_stream.wait_event(streams.wave_done[next_index])
                    with torch.cuda.stream(copy_stream):
                        self._stage_wave(
                            self.copy_mailbox,
                            self.copy_tag,
                            plan,
                            wave + 1,
                            next_index,
                            wave_slots=wave_slots,
                            max_misses=max_misses,
                            double_buffer=True,
                        )
                        streams.wave_ready[next_index].record(copy_stream)
                yield views, ids, self.wave_maps[wave_buffer_index][start:end], True
                streams.wave_done[wave_buffer_index].record(compute_stream)
        except BaseException:
            exception_active = True
            raise
        finally:
            try:
                streams.copy_join.record(copy_stream)
                compute_stream.wait_event(streams.copy_join)
            except BaseException:
                if not exception_active:
                    raise

    def stream_waves(
        self,
        store: HostStore,
        streams: WaveStreams | None,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        decay: float,
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        start, end = span.slice_offset, span.slice_offset + span.num_slices
        plan = cache_plan_waves_(
            ids,
            self.directory,
            item_offset=start,
            item_count=span.num_slices,
            update_stats=True,
            decay=decay,
            out_fetch_items=self.fetch_slices_gpu,
            out_num_ops=self.num_operations_gpu,
        )
        max_misses = min(int(ids.numel()), span.num_offloadable)
        if max_misses == 0:
            yield views, ids, self.directory.item_to_slot[start:end], False
            return

        num_scratch = self.directory.num_scratch
        use_double_buffer = (
            streams is not None
            and self.copy_mailbox is not None
            and num_scratch >= 2
            and num_scratch % 2 == 0
        )
        wave_slots = num_scratch // 2 if use_double_buffer else num_scratch
        with enter_device_context(self.device):
            capturing = store.runtime.is_stream_capturing(get_current_stream_handle(self.device))
        if not use_double_buffer or streams is None or self.copy_mailbox is None:
            yield from self._stream_waves_single(
                streams,
                plan,
                span,
                views,
                ids,
                capturing=capturing,
                wave_slots=wave_slots,
                max_misses=max_misses,
            )
            return
        yield from self._stream_waves_double(
            streams,
            plan,
            span,
            views,
            ids,
            capturing=capturing,
            wave_slots=wave_slots,
            max_misses=max_misses,
        )


@dataclass(frozen=True)
class LoadedSliceState:
    device_slabs: tuple[torch.Tensor, ...]  # (device_fixed, *device_payloads)
    device_offsets: tuple[torch.Tensor, ...]
    device_offsets_host: tuple[tuple[int, ...], ...]
    views: Mapping[str, torch.Tensor]
    offload: OffloadRuntime | None
    vram_bytes: int


def build_offload_runtime(
    store: HostStore,
    device: torch.device,
    guard: EntryGuard,
    config: SliceBudgetConfig,
    storage_ids: SliceStorageIds,
    tier_num_resident: tuple[int, ...],
    scratch_strides: tuple[int, ...],
    directory: SlotDirectory,
    device_slabs: tuple[torch.Tensor, ...],
    device_offsets: Sequence[torch.Tensor],
) -> OffloadRuntime:
    num_tables = config.layout.num_offset_tables
    offloaded_tiers = [
        tier
        for tier, num_resident in zip(config.tiers, tier_num_resident, strict=True)
        if not tier.always_resident and num_resident < tier.num_slices
    ]
    offloaded_slices = {slice_id for tier in offloaded_tiers for slice_id in tier.slice_ids}
    slab_transfer_bytes = (config.layout.record_stride_bytes, *scratch_strides)
    pin_host = device.type == "cuda"
    host_device = "meta" if device.type == "meta" else "cpu"

    with torch.inference_mode(False):
        slice_bytes_gpu: tuple[torch.Tensor | None, ...] = (
            None,
            *(
                torch.tensor(
                    [
                        storage_ids.slice_payload_bytes[slice_id][table_index]
                        if slice_id in offloaded_slices
                        else 0
                        for slice_id in range(config.num_slices)
                    ],
                    dtype=torch.int32,
                    device=device,
                )
                for table_index in range(num_tables)
            ),
        )
        fetch_gpu = torch.empty((config.max_control_slices,), dtype=torch.int32, device=device)
        destination_gpu = torch.empty((config.max_control_slices,), dtype=torch.int32, device=device)
        num_operations_gpu = torch.empty((1,), dtype=torch.int32, device=device)
        wave_maps = (
            torch.empty((config.num_slices,), dtype=torch.int32, device=device),
            torch.empty((config.num_slices,), dtype=torch.int32, device=device),
        )
        num_operations_host = torch.zeros(
            (1,), dtype=torch.int32, device=host_device, pin_memory=pin_host
        )

    num_slabs = len(slab_transfer_bytes)
    compute_mailbox = MailboxHandle(
        store,
        device,
        num_slots=2,
        max_entries=compute_mailbox_max_entries(config.max_active),
        max_slabs=num_slabs,
        max_slab_bytes=slab_transfer_bytes,
        max_bounce_entries=min(config.max_active, compute_mailbox_max_entries(config.max_active)),
        enable_evict=False,
        guard=guard,
    )
    copy_mailbox: MailboxHandle | None = None
    try:
        if config.has_copy_mailbox:
            wave_slots = config.max_active // 2
            copy_max_entries = compute_mailbox_max_entries(wave_slots)
            copy_mailbox = MailboxHandle(
                store,
                device,
                num_slots=2,
                max_entries=copy_max_entries,
                max_slabs=num_slabs,
                max_slab_bytes=slab_transfer_bytes,
                max_bounce_entries=min(wave_slots, copy_max_entries),
                enable_evict=False,
                guard=guard,
            )

        compute_tag = 0
        copy_tag = 0
        first_offloaded = next(tier.slice_ids[0] for tier in offloaded_tiers if tier.slice_ids)
        all_entry_ids = [
            list(storage_ids.fixed_entry_ids),
            *(
                [
                    storage_ids.payload_entry_ids[
                        slice_id if slice_id in offloaded_slices else first_offloaded
                    ][table_index]
                    for slice_id in range(config.num_slices)
                ]
                for table_index in range(num_tables)
            ),
        ]
        keep_alive: list[object] = [
            guard,
            num_operations_host,
            *device_slabs,
            *device_offsets,
            *(tensor for tensor in slice_bytes_gpu if tensor is not None),
            fetch_gpu,
            destination_gpu,
            num_operations_gpu,
            *wave_maps,
            *directory.directory_tensors(),
        ]
        if directory.item_tier is not None:
            keep_alive.append(directory.item_tier)
        if compute_mailbox.stager is not None:
            compute_tag = compute_mailbox.stager.register_indexed_entries(
                all_entry_ids, list(slab_transfer_bytes), keep_alive
            )
        if copy_mailbox is not None and copy_mailbox.stager is not None:
            copy_tag = copy_mailbox.stager.register_indexed_entries(
                all_entry_ids, list(slab_transfer_bytes), keep_alive
            )
    except BaseException:
        if copy_mailbox is not None:
            with contextlib.suppress(BaseException):
                copy_mailbox.close()
        with contextlib.suppress(BaseException):
            compute_mailbox.close()
        raise

    return OffloadRuntime(
        device=device,
        device_slabs=device_slabs,
        slot_offsets=(None, *device_offsets),
        directory=directory,
        tier_num_resident=tier_num_resident,
        slice_bytes_gpu=slice_bytes_gpu,
        slab_transfer_bytes=slab_transfer_bytes,
        fetch_slices_gpu=fetch_gpu,
        destination_slots_gpu=destination_gpu,
        num_operations_gpu=num_operations_gpu,
        num_operations_host=num_operations_host,
        wave_maps=wave_maps,
        compute_mailbox=compute_mailbox,
        compute_tag=compute_tag,
        copy_mailbox=copy_mailbox,
        copy_tag=copy_tag,
    )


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
