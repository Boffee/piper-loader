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
    fit_tier_surplus,
    offload_vram_bytes,
    tier_slot_vram_bytes,
)
from ._staging import EntryGuard, MailboxHandle, current_stream_handle, device_ctx, mailbox_max_items
from .host_store import HostStore

_REBALANCE_MIN_MISS_REDUCTION = 0.05
_REBALANCE_MIN_TRAFFIC_GAIN = 0.01


@dataclass(frozen=True)
class WaveStreams:
    copy_stream: torch.cuda.Stream
    plan_ready: torch.cuda.Event
    ctrl_d2h: torch.cuda.Event
    copy_join: torch.cuda.Event
    wave_ready: tuple[torch.cuda.Event, torch.cuda.Event]
    wave_done: tuple[torch.cuda.Event, torch.cuda.Event]

    @classmethod
    def create(cls, device: torch.device) -> WaveStreams:
        def _ev() -> torch.cuda.Event:
            return torch.cuda.Event(enable_timing=False)

        with torch.cuda.device(device):
            return cls(
                torch.cuda.Stream(device=device),
                _ev(),
                _ev(),
                _ev(),
                (_ev(), _ev()),
                (_ev(), _ev()),
            )


@dataclass(frozen=True)
class SliceStorageIds:
    fixed_entry_ids: Sequence[int]
    payload_entry_ids: Sequence[Sequence[int]]
    item_payload_bytes: Sequence[tuple[int, ...]]


@dataclass(frozen=True)
class OffloadRuntime:
    device: torch.device
    dev_slabs: tuple[torch.Tensor, ...]
    slot_offsets: tuple[torch.Tensor | None, ...]
    directory: SlotDirectory
    tier_num_resident: tuple[int, ...]
    item_bytes_gpu: tuple[torch.Tensor | None, ...]
    slab_transfer_bytes: tuple[int, ...]
    fetch_items_gpu: torch.Tensor
    dst_slots_gpu: torch.Tensor
    num_ops_gpu: torch.Tensor
    num_ops_host: torch.Tensor
    wave_maps: tuple[torch.Tensor, torch.Tensor]
    compute_mb: MailboxHandle
    compute_tag: int
    copy_mb: MailboxHandle | None
    copy_tag: int

    def drain(self) -> None:
        steps: list[Callable[[], None]] = []
        if self.copy_mb is not None:
            steps.append(self.copy_mb.drain)
        steps.append(self.compute_mb.drain)
        run_best_effort(steps)

    def close(self) -> None:
        close_steps: list[Callable[[], None]] = []
        if self.copy_mb is not None:
            close_steps.append(self.copy_mb.close)
        close_steps.append(self.compute_mb.close)
        run_best_effort(close_steps)

    def stage_slices(
        self,
        mb: MailboxHandle,
        tag: int,
        plan: ExchangePlan,
        range_start: int,
        range_end: int,
        dst_slot_base: int,
    ) -> None:
        if range_start >= range_end:
            return
        mb.check_error()
        if mb.mailbox is None:
            return
        cache_exchange_slabs_(
            self.dev_slabs,
            mb.mailbox,
            plan=plan,
            slot_offsets=self.slot_offsets,
            slot_bytes=self.slab_transfer_bytes,
            item_bytes=self.item_bytes_gpu,
            slot_start=0 if plan.dst_slots is not None else dst_slot_base,
            slice_start=range_start,
            slice_len=range_end - range_start,
            tag=tag,
        )

    def _stage_wave(
        self,
        mb: MailboxHandle,
        tag: int,
        plan: ExchangePlan,
        wave: int,
        wave_buf_idx: int,
        *,
        wave_slots: int,
        max_misses: int,
        double_buffer: bool,
    ) -> None:
        cache_build_wave_map_(
            plan, self.directory, wave, out=self.wave_maps[wave_buf_idx], double_buffer=double_buffer
        )
        w_start = wave * wave_slots
        self.stage_slices(
            mb,
            tag,
            plan,
            w_start,
            min(w_start + wave_slots, max_misses),
            self.directory.num_resident + (wave_buf_idx * wave_slots if double_buffer else 0),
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
            streams.ctrl_d2h.synchronize()
        actual = int(self.num_ops_host[0].item())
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
        lo, hi = span.item_offset, span.item_offset + span.item_count
        max_waves = (max_misses + wave_slots - 1) // wave_slots
        if not capturing and self.device.type == "cuda":
            with torch.inference_mode(False):
                self.num_ops_host.copy_(plan.num_ops, non_blocking=True)
            if streams is not None:
                streams.ctrl_d2h.record(torch.cuda.current_stream(self.device))
        yield views, ids, self.directory.item_to_slot[lo:hi], False
        num_waves = self._resolve_num_waves(
            streams, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots
        )
        for w in range(num_waves):
            self._stage_wave(
                self.compute_mb,
                self.compute_tag,
                plan,
                w,
                0,
                wave_slots=wave_slots,
                max_misses=max_misses,
                double_buffer=False,
            )
            yield views, ids, self.wave_maps[0][lo:hi], True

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
        assert self.copy_mb is not None
        lo, hi = span.item_offset, span.item_offset + span.item_count
        max_waves = (max_misses + wave_slots - 1) // wave_slots
        compute_stream, copy_stream = torch.cuda.current_stream(self.device), streams.copy_stream
        streams.plan_ready.record(compute_stream)
        copy_stream.wait_event(streams.plan_ready)
        exc_active = False
        try:
            with torch.cuda.stream(copy_stream):
                if not capturing:
                    with torch.inference_mode(False):
                        self.num_ops_host.copy_(plan.num_ops, non_blocking=True)
                    streams.ctrl_d2h.record(copy_stream)
                self._stage_wave(
                    self.copy_mb,
                    self.copy_tag,
                    plan,
                    0,
                    0,
                    wave_slots=wave_slots,
                    max_misses=max_misses,
                    double_buffer=True,
                )
                streams.wave_ready[0].record(copy_stream)

            yield views, ids, self.directory.item_to_slot[lo:hi], False
            num_waves = self._resolve_num_waves(
                streams, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots
            )
            for w in range(num_waves):
                wave_buf_idx = w & 1
                compute_stream.wait_event(streams.wave_ready[wave_buf_idx])
                if w + 1 < num_waves:
                    next_idx = (w + 1) & 1
                    if w >= 1:
                        copy_stream.wait_event(streams.wave_done[next_idx])
                    with torch.cuda.stream(copy_stream):
                        self._stage_wave(
                            self.copy_mb,
                            self.copy_tag,
                            plan,
                            w + 1,
                            next_idx,
                            wave_slots=wave_slots,
                            max_misses=max_misses,
                            double_buffer=True,
                        )
                        streams.wave_ready[next_idx].record(copy_stream)
                yield views, ids, self.wave_maps[wave_buf_idx][lo:hi], True
                streams.wave_done[wave_buf_idx].record(compute_stream)
        except BaseException:
            exc_active = True
            raise
        finally:
            try:
                streams.copy_join.record(copy_stream)
                compute_stream.wait_event(streams.copy_join)
            except BaseException:
                if not exc_active:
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
        lo, hi = span.item_offset, span.item_offset + span.item_count
        plan = cache_plan_waves_(
            ids,
            self.directory,
            item_offset=lo,
            item_count=span.item_count,
            update_stats=True,
            decay=decay,
            out_fetch_items=self.fetch_items_gpu,
            out_num_ops=self.num_ops_gpu,
        )
        max_misses = min(int(ids.numel()), span.offloadable_count)
        if max_misses == 0:
            yield views, ids, self.directory.item_to_slot[lo:hi], False
            return

        num_scratch = self.directory.num_scratch
        eff_db = (
            streams is not None
            and self.copy_mb is not None
            and num_scratch >= 2
            and num_scratch % 2 == 0
        )
        wave_slots = num_scratch // 2 if eff_db else num_scratch
        with device_ctx(self.device):
            capturing = store.runtime.is_stream_capturing(current_stream_handle(self.device))
        if not eff_db or streams is None or self.copy_mb is None:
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
    dev_slabs: tuple[torch.Tensor, ...]  # (dev_fixed, *dev_payloads)
    dev_offsets: tuple[torch.Tensor, ...]
    dev_offsets_host: tuple[tuple[int, ...], ...]
    views: Mapping[str, torch.Tensor]
    offload: OffloadRuntime | None
    vram_bytes: int


def build_offload_runtime(
    store: HostStore,
    device: torch.device,
    guard: EntryGuard,
    cfg: SliceBudgetConfig,
    storage_ids: SliceStorageIds,
    tier_num_resident: tuple[int, ...],
    scr_stride_bytes: tuple[int, ...],
    directory: SlotDirectory,
    dev_slabs: tuple[torch.Tensor, ...],
    dev_offsets: Sequence[torch.Tensor],
) -> OffloadRuntime:
    num_tables = cfg.layout.num_offset_tables
    off_tiers = [
        t
        for t, nr in zip(cfg.tiers, tier_num_resident, strict=True)
        if not t.always_resident and nr < t.count
    ]
    off_items = {e for t in off_tiers for e in t.item_ids}
    slab_transfer_bytes = (cfg.layout.record_stride_bytes, *scr_stride_bytes)
    pin, host_dev = device.type == "cuda", "meta" if device.type == "meta" else "cpu"

    with torch.inference_mode(False):
        item_bytes_gpu: tuple[torch.Tensor | None, ...] = (
            None,
            *(
                torch.tensor(
                    [storage_ids.item_payload_bytes[e][k] if e in off_items else 0 for e in range(cfg.num_items)],
                    dtype=torch.int32,
                    device=device,
                )
                for k in range(num_tables)
            ),
        )
        fetch_g = torch.empty((cfg.max_ctrl_items,), dtype=torch.int32, device=device)
        dst_g = torch.empty((cfg.max_ctrl_items,), dtype=torch.int32, device=device)
        num_g = torch.empty((1,), dtype=torch.int32, device=device)
        wmaps = (
            torch.empty((cfg.num_items,), dtype=torch.int32, device=device),
            torch.empty((cfg.num_items,), dtype=torch.int32, device=device),
        )
        num_h = torch.zeros((1,), dtype=torch.int32, device=host_dev, pin_memory=pin)

    num_slabs = len(slab_transfer_bytes)
    compute_mb = MailboxHandle(
        store,
        device,
        num_slots=2,
        max_items=mailbox_max_items(cfg.max_active),
        max_slabs=num_slabs,
        max_slab_bytes=slab_transfer_bytes,
        max_bounce_items=min(cfg.max_active, mailbox_max_items(cfg.max_active)),
        enable_evict=False,
        guard=guard,
    )
    copy_mb: MailboxHandle | None = None
    try:
        if cfg.has_copy_mailbox:
            wave_slots = cfg.max_active // 2
            copy_max_items = mailbox_max_items(wave_slots)
            copy_mb = MailboxHandle(
                store,
                device,
                num_slots=2,
                max_items=copy_max_items,
                max_slabs=num_slabs,
                max_slab_bytes=slab_transfer_bytes,
                max_bounce_items=min(wave_slots, copy_max_items),
                enable_evict=False,
                guard=guard,
            )

        compute_tag = 0
        copy_tag = 0
        first_off = next(t.item_ids[0] for t in off_tiers if t.item_ids)
        all_entry_ids = [
            list(storage_ids.fixed_entry_ids),
            *(
                [
                    storage_ids.payload_entry_ids[e if e in off_items else first_off][k]
                    for e in range(cfg.num_items)
                ]
                for k in range(num_tables)
            ),
        ]
        keep_alive: list[object] = [
            guard,
            num_h,
            *dev_slabs,
            *dev_offsets,
            *(t for t in item_bytes_gpu if t is not None),
            fetch_g,
            dst_g,
            num_g,
            *wmaps,
            *directory.directory_tensors(),
        ]
        if directory.item_tier is not None:
            keep_alive.append(directory.item_tier)
        if compute_mb.stager is not None:
            compute_tag = compute_mb.stager.register_indexed_entries(
                all_entry_ids, list(slab_transfer_bytes), keep_alive
            )
        if copy_mb is not None and copy_mb.stager is not None:
            copy_tag = copy_mb.stager.register_indexed_entries(
                all_entry_ids, list(slab_transfer_bytes), keep_alive
            )
    except BaseException:
        if copy_mb is not None:
            with contextlib.suppress(BaseException):
                copy_mb.close()
        with contextlib.suppress(BaseException):
            compute_mb.close()
        raise

    return OffloadRuntime(
        device=device,
        dev_slabs=dev_slabs,
        slot_offsets=(None, *dev_offsets),
        directory=directory,
        tier_num_resident=tier_num_resident,
        item_bytes_gpu=item_bytes_gpu,
        slab_transfer_bytes=slab_transfer_bytes,
        fetch_items_gpu=fetch_g,
        dst_slots_gpu=dst_g,
        num_ops_gpu=num_g,
        num_ops_host=num_h,
        wave_maps=wmaps,
        compute_mb=compute_mb,
        compute_tag=compute_tag,
        copy_mb=copy_mb,
        copy_tag=copy_tag,
    )


def _candidate_full_subsets(rebalance_idxs: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Proper subsets of rebalanceable tiers to saturate (unlocking variable scratch savings)."""
    n = len(rebalance_idxs)
    if n <= 4:
        return tuple(combo for k in range(n) for combo in itertools.combinations(rebalance_idxs, k))
    return tuple(
        dict.fromkeys(
            ((), *(rebalance_idxs[k:] for k in range(1, n)), *((i,) for i in rebalance_idxs))
        )
    )


def _greedy_linear(
    alloc: dict[int, int],
    rem: int,
    free_idxs: Sequence[int],
    limits: Mapping[int, int],
    vals: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
) -> int:
    while True:
        best_i, best_key = -1, (-1.0, -1.0, 0)
        for i in free_idxs:
            r = alloc[i]
            if r < limits[i] and (s := slot_vram[i]) <= rem:
                v = vals[i][r]
                if (key := (v / s, v, -s)) > best_key:
                    best_i, best_key = i, key
        if best_i < 0:
            return rem
        alloc[best_i] += 1
        rem -= slot_vram[best_i]


def _solve_two_linear(
    t0: int,
    t1: int,
    rem: int,
    limits: Mapping[int, int],
    prefix_val: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
) -> tuple[dict[int, int], float, int]:
    """Exact O(min(hi0, hi1)) optimum for two strictly-linear non-full tiers."""
    s0, s1 = slot_vram[t0], slot_vram[t1]
    hi0, hi1 = min(limits[t0], rem // s0), min(limits[t1], rem // s1)
    if hi0 > hi1:
        t0, t1, s0, s1, hi0, hi1 = t1, t0, s1, s0, hi1, hi0
    best_r0, best_r1, best_key = 0, 0, (-1.0, 0)
    for r0 in range(hi0 + 1):
        c0 = r0 * s0
        r1 = min(hi1, (rem - c0) // s1)
        key = (prefix_val[t0][r0] + prefix_val[t1][r1], -(c0 + r1 * s1))
        if key > best_key:
            best_r0, best_r1, best_key = r0, r1, key
    return {t0: best_r0, t1: best_r1}, best_key[0], -best_key[1]


def _solve_multi_linear(
    free_idxs: Sequence[int],
    rem: int,
    limits: Mapping[int, int],
    vals: Mapping[int, list[float]],
    prefix_val: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
) -> tuple[dict[int, int], float, int]:
    """Pure-linear greedy plus single-tier Dantzig seeds for 3+ non-full tiers."""
    best_alloc = dict.fromkeys(free_idxs, 0)
    best_key = (-1.0, 0)
    seeds: list[tuple[int, int] | None] = [
        None,
        *((g, min(limits[g], rem // slot_vram[g])) for g in free_idxs),
    ]
    for seed in seeds:
        alloc = dict.fromkeys(free_idxs, 0)
        cand_rem = rem
        if seed is not None:
            g, n_g = seed
            if n_g == 0:
                continue
            alloc[g] = n_g
            cand_rem -= n_g * slot_vram[g]
        cand_rem = _greedy_linear(alloc, cand_rem, free_idxs, limits, vals, slot_vram)
        key = (sum(prefix_val[i][alloc[i]] for i in free_idxs), -(rem - cand_rem))
        if key > best_key:
            best_alloc, best_key = alloc, key
    return best_alloc, best_key[0], -best_key[1]


def _solve_rebalance_regimes(
    cfg: SliceBudgetConfig,
    rebalance_idxs: tuple[int, ...],
    vals: Mapping[int, list[float]],
    prefix_val: Mapping[int, list[float]],
    slot_vram: Mapping[int, int],
    budget: int,
) -> list[int]:
    """Enumerate full-tier scratch-shrink regimes and solve each linear remainder."""
    base = cfg.base_tier_num_resident
    assert all(base[i] == 0 for i in rebalance_idxs)
    limits = {
        i: min(cfg.tiers[i].count - 1, sum(1 for v in vals[i] if v > 0.0))
        for i in rebalance_idxs
    }
    best_res = list(base)
    best_key = (-1.0, 0)  # (saved_bytes, -total_cost)
    for full_subset in _candidate_full_subsets(rebalance_idxs):
        cand = list(base)
        for i in full_subset:
            cand[i] = cfg.tiers[i].count
        base_cost = offload_vram_bytes(cfg, cand)
        if base_cost > budget:
            continue
        rem = budget - base_cost
        free_idxs = tuple(i for i in rebalance_idxs if i not in full_subset)
        if len(free_idxs) == 1:
            j = free_idxs[0]
            r = min(limits[j], rem // slot_vram[j])
            alloc, free_saved, extra = {j: r}, prefix_val[j][r], r * slot_vram[j]
        elif len(free_idxs) == 2:
            alloc, free_saved, extra = _solve_two_linear(
                free_idxs[0], free_idxs[1], rem, limits, prefix_val, slot_vram
            )
        else:
            alloc, free_saved, extra = _solve_multi_linear(
                free_idxs, rem, limits, vals, prefix_val, slot_vram
            )
        full_saved = sum(prefix_val[i][cfg.tiers[i].count] for i in full_subset)
        if (key := (full_saved + free_saved, -(base_cost + extra))) > best_key:
            for i, r in alloc.items():
                cand[i] = r
            best_res, best_key = cand, key
    return best_res


def plan_tier_rebalance(
    cfg: SliceBudgetConfig,
    cur_tier_num_resident: tuple[int, ...],
    ewma_scores: Sequence[float],
    item_payload_bytes: Sequence[tuple[int, ...]],
    *,
    budget: int,
    min_miss_reduction: float = _REBALANCE_MIN_MISS_REDUCTION,
    min_traffic_gain: float = _REBALANCE_MIN_TRAFFIC_GAIN,
) -> tuple[tuple[int, ...], list[int]] | None:
    """Plan cross-tier VRAM slot reallocation maximizing saved PCIe miss bytes per VRAM byte.

    Returns `(new_tier_num_resident, new_resident_items)` when shifting tier slot counts
    reduces expected cross-tier miss bytes above hysteresis thresholds within `budget`, or
    `None` when the current allocation should stay untouched (zero reallocation).
    """
    rebalance_idxs = cfg.rebalanceable_tier_indices
    if len(rebalance_idxs) < 2 or budget < cfg.min_vram_bytes:
        return None
    if len(ewma_scores) != cfg.num_items:
        raise ValueError(
            f"ewma_scores length ({len(ewma_scores)}) must match num_items ({cfg.num_items})."
        )

    raw_scores = [
        s if math.isfinite(s := float(raw)) and s > 0.0 else 0.0
        for raw in ewma_scores
    ]
    max_score = max(
        (raw_scores[e] for i in rebalance_idxs for e in cfg.tiers[i].item_ids),
        default=0.0,
    )
    if max_score <= 0.0:
        return None
    scores = [s / max_score for s in raw_scores]

    rec_bytes = cfg.layout.record_stride_bytes
    transfer_bytes = [rec_bytes + sum(pb) for pb in item_payload_bytes]
    slot_vram = {i: tier_slot_vram_bytes(cfg, cfg.tiers[i]) for i in rebalance_idxs}

    sorted_items: dict[int, list[int]] = {}
    vals: dict[int, list[float]] = {}
    prefix_val: dict[int, list[float]] = {}
    for i in rebalance_idxs:
        ordered = sorted(
            cfg.tiers[i].item_ids,
            key=lambda e: (-scores[e], -transfer_bytes[e], e),
        )
        sorted_items[i] = ordered
        t_vals = [scores[e] * transfer_bytes[e] for e in ordered]
        vals[i] = t_vals
        prefix_val[i] = list(itertools.accumulate(t_vals, initial=0.0))

    total_traffic = sum(prefix_val[i][-1] for i in rebalance_idxs)
    cur_saved = sum(prefix_val[i][cur_tier_num_resident[i]] for i in rebalance_idxs)
    cur_miss = total_traffic - cur_saved
    if total_traffic <= 0.0 or cur_miss <= 0.0:
        return None

    res = _solve_rebalance_regimes(cfg, rebalance_idxs, vals, prefix_val, slot_vram, budget)
    fit_tier_surplus(cfg, res, rebalance_idxs, budget, floor=tuple(res))

    new_res = tuple(res)
    if (
        new_res == cur_tier_num_resident
        or all(r >= t.count for r, t in zip(new_res, cfg.tiers, strict=True))
        or offload_vram_bytes(cfg, new_res) > budget
    ):
        return None

    gain = sum(prefix_val[i][new_res[i]] for i in rebalance_idxs) - cur_saved
    if (
        gain <= 0.0
        or gain < min_miss_reduction * cur_miss
        or gain < min_traffic_gain * total_traffic
    ):
        return None

    res_items: list[int] = []
    for i, (tier, nr) in enumerate(zip(cfg.tiers, new_res, strict=True)):
        res_items.extend(sorted_items[i][:nr] if i in sorted_items else tier.item_ids[:nr])
    return new_res, res_items
