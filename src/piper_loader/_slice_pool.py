"""Internal GPU-indexed slice pool over `HostStore`, `GraphStager`, and `SlotDirectory`."""

from __future__ import annotations

import contextlib
import itertools
import weakref
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.cache import (
    SlotDirectory,
    WavePlan,
    cache_build_wave_map_,
    cache_plan_fetch_,
    cache_plan_waves_,
    cache_scatter_slabs_,
)

from . import _core
from ._packing import (
    PackedField,
    QuantizedProjectionLayout,
    ValidatedWeightItem,
    WeightRecordSchema,
    allocated_device_bytes,
    make_weight_views,
    require_bool,
    require_finite_float,
    require_nonneg_int,
    require_pos_int,
    slot_directory_dir_bytes,
    sync_if_live_cuda,
    validate_id_tensor,
)
from .host_store import HostStore, TicketRing, current_stream_handle

_DEFAULT_TIER_TOLERANCE = 0.15
_DEFAULT_MAX_PROMOTE = 2
_SLICE_BOUNCE_TARGET_BYTES = 8 * 1024 * 1024
_SLICE_PIPELINE_MIN_BYTES = 256 * 1024

_POOL_ID_COUNTER = itertools.count(1)
_ACTIVE_POOLS: weakref.WeakValueDictionary[int, _SlicePool] = weakref.WeakValueDictionary()


@dataclass(frozen=True, slots=True)
class _TierSpec:
    item_ids: tuple[int, ...]
    payload_strides: tuple[int, ...]
    pinned: bool = False
    pinned_payload_bytes: int = 0

    @property
    def count(self) -> int:
        return len(self.item_ids)

    @property
    def total_payload_bytes(self) -> int:
        return sum(self.payload_strides)


@dataclass(frozen=True, slots=True)
class _SliceModuleSpan:
    item_offset: int
    item_count: int
    offloadable_count: int


@dataclass(slots=True)
class _OffloadRuntime:
    directory: SlotDirectory
    res_counts: tuple[int, ...]
    item_bytes_gpu: tuple[torch.Tensor | None, ...]
    slot_bytes: tuple[int, ...]
    miss_items_gpu: torch.Tensor
    dst_slots_gpu: torch.Tensor
    num_misses_gpu: torch.Tensor
    miss_items_host: torch.Tensor
    num_misses_host: torch.Tensor
    wave_maps: tuple[torch.Tensor, torch.Tensor]
    bounce_slabs: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]
    chunk_slots: int
    group_id: int
    stager: _core.GraphStager | None
    host_stream: int
    copy_stream_obj: torch.cuda.Stream | None
    plan_ready_ev: torch.cuda.Event | None
    ctrl_d2h_ev: torch.cuda.Event | None
    copy_join_ev: torch.cuda.Event | None
    wave_ready_ev: tuple[torch.cuda.Event, torch.cuda.Event] | None
    wave_done_ev: tuple[torch.cuda.Event, torch.cuda.Event] | None


@dataclass(slots=True)
class _LoadedSliceState:
    dev_fixed: torch.Tensor
    dev_payloads: tuple[torch.Tensor, ...]
    dev_offsets: tuple[torch.Tensor, ...]
    dev_slabs: list[torch.Tensor]
    views: Mapping[str, torch.Tensor]
    offload: _OffloadRuntime | None
    vram_bytes: int


def schema_grouping_key(schema: WeightRecordSchema) -> tuple[object, ...]:
    """Build a hashable key identifying slice modules that can share one `_SlicePool`."""
    parts: list[object] = [schema.record_stride, schema.num_offset_tables]
    for entry in schema.entries:
        if isinstance(entry, PackedField):
            parts.append(("plain", entry.name, entry.dtype, entry.shape, entry.offset))
        else:
            assert isinstance(entry, QuantizedProjectionLayout)
            meta_items = tuple(sorted((k, repr(v)) for k, v in entry.metadata.items()))
            fixed = tuple((sn, f.dtype, f.shape, f.offset) for sn, f in entry.fixed_slot_fields)
            parts.append(("quant", entry.name, entry.wrapper_type, meta_items, fixed, entry.variable_slots))
    return tuple(parts)


def _group_tiers(
    validated: Sequence[ValidatedWeightItem],
    *,
    tolerance: float,
    pinned_ids: Sequence[int] = (),
) -> tuple[_TierSpec, ...]:
    pinned_set = set(pinned_ids)
    exact_map: dict[tuple[int, ...], list[int]] = {}
    for i, item in enumerate(validated):
        if i not in pinned_set:
            exact_map.setdefault(item.payload_strides, []).append(i)
    exact = tuple(
        _TierSpec(tuple(exact_map[k]), k)
        for k in sorted(exact_map, key=lambda strides: (sum(strides), strides))
    )
    if tolerance == 0.0 or len(exact) <= 1:
        offload_tiers = exact
    else:
        buckets: list[tuple[list[int], list[int], list[int]]] = []
        for tier in exact:
            lens = tier.payload_strides
            for bids, lo, hi in buckets:
                nlo = [min(a, b) for a, b in zip(lo, lens, strict=True)]
                nhi = [max(a, b) for a, b in zip(hi, lens, strict=True)]
                if all(mx - mn <= mn * tolerance for mn, mx in zip(nlo, nhi, strict=True)):
                    bids.extend(tier.item_ids)
                    lo[:], hi[:] = nlo, nhi
                    break
            else:
                buckets.append((list(tier.item_ids), list(lens), list(lens)))
        merged = (_TierSpec(tuple(sorted(bids)), tuple(hi)) for bids, _, hi in buckets)
        offload_tiers = tuple(
            sorted(merged, key=lambda t: (t.total_payload_bytes, t.payload_strides, t.item_ids))
        )
    if not pinned_ids:
        return offload_tiers
    pinned_tuple = tuple(sorted(pinned_ids))
    pinned_bytes = sum(sum(validated[i].payload_strides) for i in pinned_tuple)
    return (*offload_tiers, _TierSpec(pinned_tuple, (), pinned=True, pinned_payload_bytes=pinned_bytes))


def _scratch_strides(
    tiers: Sequence[_TierSpec], res_counts: Sequence[int], num_tables: int
) -> tuple[int, ...]:
    if not num_tables:
        return ()
    return tuple(
        max(
            (t.payload_strides[k] for t, rc in zip(tiers, res_counts, strict=True) if rc < t.count),
            default=0,
        )
        for k in range(num_tables)
    )


def _pack_dev_offsets(
    tiers: Sequence[_TierSpec],
    res_counts: Sequence[int],
    table_idx: int,
    *,
    item_payload_strides: Sequence[tuple[int, ...]],
    tail_count: int,
    tail_stride: int,
) -> tuple[list[int], int]:
    strides: list[int] = []
    for tier, cnt in zip(tiers, res_counts, strict=True):
        if cnt <= 0:
            continue
        if tier.pinned:
            strides.extend(item_payload_strides[e][table_idx] for e in tier.item_ids[:cnt])
        else:
            strides.extend([tier.payload_strides[table_idx]] * cnt)
    strides.extend([tail_stride] * tail_count)
    offs = list(itertools.accumulate(strides, initial=0))
    return offs[:-1], offs[-1]


def _choose_chunk_slots(max_active: int, max_item_bytes: int) -> int:
    if max_item_bytes <= 0:
        return max(1, max_active)
    fit = max(1, _SLICE_BOUNCE_TARGET_BYTES // max_item_bytes)
    if max_active >= 2 and max_active * max_item_bytes >= _SLICE_PIPELINE_MIN_BYTES:
        half_wave = max(1, (max_active // 2 + 1) // 2) if max_active >= 4 else max(1, max_active // 2)
        return min(fit, max(1, min(half_wave, (max_active + 1) // 2)))
    return min(fit, max_active)


@torch.library.custom_op("piper_loader::stage_slices_fetch_", mutates_args=("dev_slabs",))
def _stage_slices_fetch_op(
    pool_id: int,
    miss_items: torch.Tensor,
    dst_slots: torch.Tensor,
    num_misses: torch.Tensor,
    dev_slabs: list[torch.Tensor],
    copy_len: int,
) -> None:
    del dev_slabs
    pool = _ACTIVE_POOLS.get(pool_id)
    if pool is None:
        raise RuntimeError("Slice pool is no longer active; ModelLoader may have been closed.")
    pool._exec_stage_fetch(miss_items, dst_slots, num_misses, copy_len)


@_stage_slices_fetch_op.register_fake
def _stage_slices_fetch_fake(
    pool_id: int,
    miss_items: torch.Tensor,
    dst_slots: torch.Tensor,
    num_misses: torch.Tensor,
    dev_slabs: list[torch.Tensor],
    copy_len: int,
) -> None:
    del pool_id, miss_items, dst_slots, num_misses, dev_slabs, copy_len


@torch.library.custom_op(
    "piper_loader::stage_slices_wave_", mutates_args=("wave_to_slot", "dev_slabs")
)
def _stage_slices_wave_op(
    pool_id: int,
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    wave_to_slot: torch.Tensor,
    dev_slabs: list[torch.Tensor],
    wave: int,
    double_buffer: bool,
    copy_ctrl_len: int,
) -> None:
    del dev_slabs
    pool = _ACTIVE_POOLS.get(pool_id)
    if pool is None:
        raise RuntimeError("Slice pool is no longer active; ModelLoader may have been closed.")
    pool._exec_stage_wave(
        miss_items,
        num_misses,
        wave_to_slot,
        wave,
        double_buffer=double_buffer,
        copy_ctrl_len=copy_ctrl_len,
    )


@_stage_slices_wave_op.register_fake
def _stage_slices_wave_fake(
    pool_id: int,
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    wave_to_slot: torch.Tensor,
    dev_slabs: list[torch.Tensor],
    wave: int,
    double_buffer: bool,
    copy_ctrl_len: int,
) -> None:
    del pool_id, miss_items, num_misses, wave_to_slot, dev_slabs, wave, double_buffer, copy_ctrl_len


class _SlicePool:
    """Internal cross-layer GPU-indexed slice pool backed by `HostStore` + `SlotDirectory`."""

    def __init__(
        self,
        host: HostStore,
        schema: WeightRecordSchema,
        validated: Sequence[ValidatedWeightItem],
        *,
        device: torch.device,
        tickets: TicketRing,
        max_active: int,
        pinned_ids: Sequence[int] = (),
        max_module_items: int | None = None,
        tier_tolerance: float = _DEFAULT_TIER_TOLERANCE,
    ) -> None:
        self._pool_id = next(_POOL_ID_COUNTER)
        self.host = host
        self.device = device
        self.tickets = tickets
        self.schema = schema
        self.num_items = len(validated)
        self._max_active = min(require_pos_int(max_active, "max_active"), self.num_items)
        self._max_ctrl_items = max(
            self._max_active,
            self.num_items if max_module_items is None else min(max_module_items, self.num_items),
        )
        self._item_payload_strides: tuple[tuple[int, ...], ...] = tuple(
            it.payload_strides for it in validated
        )
        self._item_payload_nbytes: tuple[tuple[int, ...], ...] = tuple(
            tuple(src.nbytes for src in it.payload_sources) for it in validated
        )
        self._tiers = _group_tiers(validated, tolerance=tier_tolerance, pinned_ids=pinned_ids)

        self._fixed_wids: list[int] = []
        self._payload_wids: list[list[int]] = []
        self._state: _LoadedSliceState | None = None
        self._closed = False
        self._in_stream = False
        try:
            for item in validated:
                self._fixed_wids.append(host.register_packed_record(schema.record_stride, item.fixed_fields))
                if schema.num_offset_tables:
                    pwids: list[int] = []
                    self._payload_wids.append(pwids)
                    for psrc in item.payload_sources:
                        pwids.append(host.register(psrc))
            self._full_vram_bytes = (
                self.num_items * schema.record_stride
                + sum(sum(strides) for strides in self._item_payload_strides)
                + schema.num_offset_tables * self.num_items * 8
            )
            self._base_res_counts = self._compute_base_res_counts()
            self._min_vram_bytes = (
                self._full_vram_bytes
                if all(r >= t.count for r, t in zip(self._base_res_counts, self._tiers, strict=True))
                else min(self._offload_vram_bytes(self._base_res_counts), self._full_vram_bytes)
            )
        except BaseException:
            with contextlib.suppress(BaseException):
                self._unregister_all()
            self._closed = True
            raise
        _ACTIVE_POOLS[self._pool_id] = self

    def _has_item_tier(self) -> bool:
        return len(self._tiers) > 1 or any(t.pinned for t in self._tiers)

    def _offload_vram_bytes(self, res_counts: Sequence[int]) -> int:
        total_res = sum(res_counts)
        total_slots = total_res + self._max_active
        num_tables = self.schema.num_offset_tables
        total = total_slots * self.schema.record_stride
        total += slot_directory_dir_bytes(
            self.num_items,
            total_res,
            self._max_active,
            policy="ewma",
            has_item_tier=self._has_item_tier(),
            num_tiers=len(self._tiers),
        )
        # Wave maps (2x num_items int32) + plan scratch buffers (miss_items + dst_slots + num_misses).
        total += 2 * self.num_items * 4 + (2 * self._max_ctrl_items + 1) * 4
        if num_tables:
            scr_strides = _scratch_strides(self._tiers, res_counts, num_tables)
            total += sum(
                t.pinned_payload_bytes if t.pinned else r * t.total_payload_bytes
                for r, t in zip(res_counts, self._tiers, strict=True)
            )
            total += self._max_active * sum(scr_strides)
            total += num_tables * total_slots * 8  # static dev_offsets
            total += num_tables * self.num_items * 4  # static item_bytes
        return total

    def _compute_base_res_counts(self) -> tuple[int, ...]:
        res = [t.count if t.pinned else 0 for t in self._tiers]
        if len(self._tiers) <= 1 or self.schema.num_offset_tables == 0:
            return tuple(res)
        # Auto-pin any giant tier whose full residency costs <= the scratch overhead it would force.
        while True:
            off_idxs = [i for i, t in enumerate(self._tiers) if not t.pinned and res[i] < t.count]
            if len(off_idxs) <= 1:
                break
            cur_cost = self._offload_vram_bytes(res)
            best_i, best_cost = -1, cur_cost
            for i in off_idxs:
                cand = list(res)
                cand[i] = self._tiers[i].count
                cand_cost = self._offload_vram_bytes(cand)
                if cand_cost < best_cost:
                    best_i, best_cost = i, cand_cost
            if best_i < 0:
                break
            res[best_i] = self._tiers[best_i].count
        return tuple(res)

    def _plan_multi_tier_res_counts(
        self, res: list[int], off_idxs: list[int], budget: int
    ) -> tuple[int, ...] | None:
        surplus = budget - self._offload_vram_bytes(res)
        if surplus <= 0:
            return tuple(res)
        total_w = sum(self._tiers[i].count for i in off_idxs)
        for i in off_idxs:
            t = self._tiers[i]
            per_slot = self.schema.record_stride + t.total_payload_bytes + 8 * self.schema.num_offset_tables
            if per_slot > 0:
                add = int((surplus * t.count / total_w) // per_slot)
                res[i] = min(t.count, res[i] + max(0, add))
        while self._offload_vram_bytes(res) > budget:
            shrunk = next((i for i in reversed(off_idxs) if res[i] > self._base_res_counts[i]), -1)
            if shrunk < 0:
                break
            res[shrunk] -= 1
        while True:
            progressed = False
            for i in off_idxs:
                if res[i] < self._tiers[i].count:
                    res[i] += 1
                    if self._offload_vram_bytes(res) <= budget:
                        progressed = True
                    else:
                        res[i] -= 1
            if not progressed:
                break
        if all(r >= t.count for r, t in zip(res, self._tiers, strict=True)):
            return None
        return tuple(res)

    def plan_res_counts(self, budget: int | None) -> tuple[int, ...] | None:
        """Return per-tier resident counts for `budget`, or `None` when all-VRAM fits."""
        if budget is None or budget >= self._full_vram_bytes:
            return None
        if budget < self._min_vram_bytes:
            raise ValueError(
                f"vram_bytes ({budget}) is below minimum required ({self._min_vram_bytes}) for "
                f"max_active={self._max_active} scratch slots and SlotDirectory metadata."
            )
        res = list(self._base_res_counts)
        off_idxs = [i for i, t in enumerate(self._tiers) if not t.pinned and res[i] < t.count]
        if not off_idxs:
            return None
        if len(off_idxs) == 1:
            idx = off_idxs[0]
            lo, hi, best = res[idx], self._tiers[idx].count - 1, res[idx]
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = list(res)
                cand[idx] = mid
                if self._offload_vram_bytes(cand) <= budget:
                    best, lo = mid, mid + 1
                else:
                    hi = mid - 1
            res[idx] = best
            return tuple(res)
        return self._plan_multi_tier_res_counts(res, off_idxs, budget)

    @property
    def full_vram_bytes(self) -> int:
        return self._full_vram_bytes

    @property
    def min_vram_bytes(self) -> int:
        return self._min_vram_bytes

    @property
    def vram_bytes(self) -> int:
        return 0 if self._state is None else self._state.vram_bytes

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and self._state.offload is not None

    @property
    def current_res_counts(self) -> tuple[int, ...] | None:
        if self._state is None or self._state.offload is None:
            return None
        return self._state.offload.res_counts

    def _populate_device(
        self,
        dst: torch.Tensor,
        wids: Sequence[int],
        offsets: Sequence[int],
        *,
        cache_in_ram: bool,
    ) -> None:
        if not wids or self.device.type == "meta" or type(dst) is not torch.Tensor:
            return
        if self.device.type == "cpu":
            self.host.read_cpu_region(wids, dst, offsets)
            return
        ticket = self.host.transfer_region_to_gpu(
            wids,
            dst,
            offsets,
            stream=current_stream_handle(self.device),
            tickets=self.tickets,
            cache_in_ram=cache_in_ram,
        )
        self.tickets.sync_host(ticket)

    def _load_all_vram(self, *, cache_in_ram: bool) -> _LoadedSliceState:
        stride, num_tables = self.schema.record_stride, self.schema.num_offset_tables
        table_plans = [
            list(itertools.accumulate((strides[k] for strides in self._item_payload_strides), initial=0))
            for k in range(num_tables)
        ]
        with torch.inference_mode(False):
            dev_fixed = torch.empty((self.num_items, stride), dtype=torch.uint8, device=self.device)
            dev_payloads = tuple(
                torch.empty((offs[-1],), dtype=torch.uint8, device=self.device) for offs in table_plans
            )
            dev_offsets = tuple(
                torch.tensor(offs[:-1], dtype=torch.int64, device=self.device) for offs in table_plans
            )
            views = make_weight_views(
                dev_fixed, self.schema, payload_arenas=dev_payloads, slot_offsets=dev_offsets
            )
        self._populate_device(
            dev_fixed,
            self._fixed_wids,
            [i * stride for i in range(self.num_items)],
            cache_in_ram=cache_in_ram,
        )
        for k, dev_pay in enumerate(dev_payloads):
            self._populate_device(
                dev_pay,
                [self._payload_wids[e][k] for e in range(self.num_items)],
                table_plans[k][:-1],
                cache_in_ram=cache_in_ram,
            )
        actual_vram = allocated_device_bytes((dev_fixed, *dev_payloads, *dev_offsets))
        return _LoadedSliceState(
            dev_fixed=dev_fixed,
            dev_payloads=dev_payloads,
            dev_offsets=dev_offsets,
            dev_slabs=[dev_fixed, *dev_payloads],
            views=views,
            offload=None,
            vram_bytes=actual_vram,
        )

    def _build_offload_runtime(
        self,
        res_counts: tuple[int, ...],
        *,
        scr_strides: tuple[int, ...],
        directory: SlotDirectory,
        stager: _core.GraphStager | None,
        host_stream: int,
        copy_stream_obj: torch.cuda.Stream | None,
    ) -> _OffloadRuntime:
        stride, num_tables = self.schema.record_stride, self.schema.num_offset_tables
        offloaded_flags = tuple(
            not t.pinned and rc < t.count for t, rc in zip(self._tiers, res_counts, strict=True)
        )
        off_items: set[int] = {
            e
            for t, is_off in zip(self._tiers, offloaded_flags, strict=True)
            if is_off
            for e in t.item_ids
        }
        chunk_slots = _choose_chunk_slots(self._max_active, stride + sum(scr_strides))
        pin = self.device.type == "cuda"
        host_dev = "meta" if self.device.type == "meta" else "cpu"

        with torch.inference_mode(False):
            item_bytes_gpu: list[torch.Tensor | None] = [None]
            for k in range(num_tables):
                b_list = [
                    self._item_payload_nbytes[e][k] if e in off_items else 0
                    for e in range(self.num_items)
                ]
                item_bytes_gpu.append(torch.tensor(b_list, dtype=torch.int32, device=self.device))
            slot_bytes = (stride, *scr_strides)

            miss_items_gpu = torch.empty((self._max_ctrl_items,), dtype=torch.int32, device=self.device)
            dst_slots_gpu = torch.empty((self._max_ctrl_items,), dtype=torch.int32, device=self.device)
            num_misses_gpu = torch.empty((1,), dtype=torch.int32, device=self.device)
            wave_maps = (
                torch.empty((self.num_items,), dtype=torch.int32, device=self.device),
                torch.empty((self.num_items,), dtype=torch.int32, device=self.device),
            )
            miss_items_host = torch.empty(
                (self._max_ctrl_items,), dtype=torch.int32, device=host_dev, pin_memory=pin
            )
            num_misses_host = torch.empty((1,), dtype=torch.int32, device=host_dev, pin_memory=pin)

            b0_list: list[torch.Tensor] = [
                torch.empty((chunk_slots, stride), dtype=torch.uint8, device=host_dev, pin_memory=pin)
            ]
            b1_list: list[torch.Tensor] = [
                torch.empty((chunk_slots, stride), dtype=torch.uint8, device=host_dev, pin_memory=pin)
            ]
            for k in range(num_tables):
                b0_list.append(
                    torch.empty(
                        (chunk_slots, scr_strides[k]), dtype=torch.uint8, device=host_dev, pin_memory=pin
                    )
                )
                b1_list.append(
                    torch.empty(
                        (chunk_slots, scr_strides[k]), dtype=torch.uint8, device=host_dev, pin_memory=pin
                    )
                )

            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    plan_ready_ev: torch.cuda.Event | None = torch.cuda.Event(enable_timing=False)
                    ctrl_d2h_ev: torch.cuda.Event | None = torch.cuda.Event(enable_timing=False)
                    copy_join_ev: torch.cuda.Event | None = torch.cuda.Event(enable_timing=False)
                    wave_ready_ev: tuple[torch.cuda.Event, torch.cuda.Event] | None = (
                        torch.cuda.Event(enable_timing=False),
                        torch.cuda.Event(enable_timing=False),
                    )
                    wave_done_ev: tuple[torch.cuda.Event, torch.cuda.Event] | None = (
                        torch.cuda.Event(enable_timing=False),
                        torch.cuda.Event(enable_timing=False),
                    )
            else:
                plan_ready_ev = ctrl_d2h_ev = copy_join_ev = None
                wave_ready_ev = wave_done_ev = None

        group_id = -1
        if stager is not None and self.device.type != "meta":
            first_off_item = next(
                t.item_ids[0]
                for t, is_off in zip(self._tiers, offloaded_flags, strict=True)
                if is_off and t.item_ids
            )
            table_specs: list[tuple[list[int], int, tuple[int, int], tuple[int, int]]] = [
                (
                    list(self._fixed_wids),
                    stride,
                    (int(b0_list[0].data_ptr()), int(b1_list[0].data_ptr())),
                    (int(b0_list[0].nbytes), int(b1_list[0].nbytes)),
                )
            ]
            for k in range(num_tables):
                fallback_wid = self._payload_wids[first_off_item][k]
                pwids_k = [
                    self._payload_wids[e][k] if e in off_items else fallback_wid
                    for e in range(self.num_items)
                ]
                table_specs.append(
                    (
                        pwids_k,
                        scr_strides[k],
                        (int(b0_list[k + 1].data_ptr()), int(b1_list[k + 1].data_ptr())),
                        (int(b0_list[k + 1].nbytes), int(b1_list[k + 1].nbytes)),
                    )
                )
            keep_alive: list[object] = [miss_items_host, num_misses_host, *b0_list, *b1_list]
            group_id = stager.register_indexed(
                self.num_items,
                int(miss_items_host.data_ptr()),
                int(miss_items_host.numel()),
                int(num_misses_host.data_ptr()),
                table_specs,
                keep_alive,
            )

        return _OffloadRuntime(
            directory=directory,
            res_counts=res_counts,
            item_bytes_gpu=tuple(item_bytes_gpu),
            slot_bytes=slot_bytes,
            miss_items_gpu=miss_items_gpu,
            dst_slots_gpu=dst_slots_gpu,
            num_misses_gpu=num_misses_gpu,
            miss_items_host=miss_items_host,
            num_misses_host=num_misses_host,
            wave_maps=wave_maps,
            bounce_slabs=(tuple(b0_list), tuple(b1_list)),
            chunk_slots=chunk_slots,
            group_id=group_id,
            stager=stager,
            host_stream=host_stream,
            copy_stream_obj=copy_stream_obj,
            plan_ready_ev=plan_ready_ev,
            ctrl_d2h_ev=ctrl_d2h_ev,
            copy_join_ev=copy_join_ev,
            wave_ready_ev=wave_ready_ev,
            wave_done_ev=wave_done_ev,
        )

    def _load_offloaded(
        self,
        res_counts: tuple[int, ...],
        *,
        stager: _core.GraphStager | None,
        host_stream: int,
        copy_stream_obj: torch.cuda.Stream | None,
        cache_in_ram: bool,
    ) -> _LoadedSliceState:
        if self.device.type not in ("cuda", "meta"):
            raise ValueError(
                f"Offloaded offload_slices requires a CUDA/ROCm GPU or meta device; got {self.device}."
            )
        if self.device.type == "cuda" and stager is None:
            raise RuntimeError("Offloaded offload_slices requires GpuRuntime.supports_host_func.")
        stride, num_tables = self.schema.record_stride, self.schema.num_offset_tables
        total_res = sum(res_counts)
        total_slots = total_res + self._max_active
        res_items = [e for t, rc in zip(self._tiers, res_counts, strict=True) for e in t.item_ids[:rc]]
        scr_strides = _scratch_strides(self._tiers, res_counts, num_tables)
        dev_pay_plans = [
            _pack_dev_offsets(
                self._tiers,
                res_counts,
                k,
                item_payload_strides=self._item_payload_strides,
                tail_count=self._max_active,
                tail_stride=scr_strides[k],
            )
            for k in range(num_tables)
        ]

        has_item_tier = self._has_item_tier()
        item_tier_list: list[int] | None = None
        if has_item_tier:
            item_tier_list = [-1] * self.num_items
            for t_idx, (tier, rc) in enumerate(zip(self._tiers, res_counts, strict=True)):
                if not tier.pinned and rc < tier.count:
                    for e in tier.item_ids:
                        item_tier_list[e] = t_idx

        with torch.inference_mode(False):
            dev_fixed = torch.empty((total_slots, stride), dtype=torch.uint8, device=self.device)
            dev_payloads = tuple(
                torch.empty((total_pay,), dtype=torch.uint8, device=self.device)
                for _, total_pay in dev_pay_plans
            )
            dev_offsets = tuple(
                torch.tensor(offs, dtype=torch.int64, device=self.device) for offs, _ in dev_pay_plans
            )
            directory = SlotDirectory.empty(
                num_items=self.num_items,
                num_resident=total_res,
                num_scratch=self._max_active,
                policy="ewma",
                device=self.device,
                initial_resident_items=res_items,
                tier_resident_counts=res_counts if len(self._tiers) > 1 else None,
                item_tier=item_tier_list,
            )
            views = make_weight_views(
                dev_fixed, self.schema, payload_arenas=dev_payloads, slot_offsets=dev_offsets
            )

        self._populate_device(
            dev_fixed,
            [self._fixed_wids[e] for e in res_items],
            [s * stride for s in range(total_res)],
            cache_in_ram=cache_in_ram,
        )
        for k, dev_pay in enumerate(dev_payloads):
            self._populate_device(
                dev_pay,
                [self._payload_wids[e][k] for e in res_items],
                dev_pay_plans[k][0][:total_res],
                cache_in_ram=cache_in_ram,
            )
        if (
            self.device.type == "cuda"
            and not res_items
            and type(dev_fixed) is torch.Tensor
            and torch.cuda.is_available()
        ):
            with torch.cuda.device(self.device):
                torch.cuda.current_stream(self.device).synchronize()

        off_rt = self._build_offload_runtime(
            res_counts,
            scr_strides=scr_strides,
            directory=directory,
            stager=stager,
            host_stream=host_stream,
            copy_stream_obj=copy_stream_obj,
        )
        actual_vram = allocated_device_bytes(
            (
                dev_fixed,
                *dev_payloads,
                *dev_offsets,
                *(t for t in off_rt.item_bytes_gpu if t is not None),
                off_rt.miss_items_gpu,
                off_rt.dst_slots_gpu,
                off_rt.num_misses_gpu,
                *off_rt.wave_maps,
            ),
            directories=(directory,),
        )
        return _LoadedSliceState(
            dev_fixed=dev_fixed,
            dev_payloads=dev_payloads,
            dev_offsets=dev_offsets,
            dev_slabs=[dev_fixed, *dev_payloads],
            views=views,
            offload=off_rt,
            vram_bytes=actual_vram,
        )

    def load(
        self,
        res_counts: tuple[int, ...] | None,
        *,
        stager: _core.GraphStager | None,
        host_stream: int,
        copy_stream_obj: torch.cuda.Stream | None,
        cache_in_ram: bool,
    ) -> None:
        self._state = None
        self._state = (
            self._load_all_vram(cache_in_ram=cache_in_ram)
            if res_counts is None
            else self._load_offloaded(
                res_counts,
                stager=stager,
                host_stream=host_stream,
                copy_stream_obj=copy_stream_obj,
                cache_in_ram=cache_in_ram,
            )
        )

    def unload(self) -> None:
        self._state = None

    def close(self) -> None:
        self._state = None
        if not self._closed:
            self._unregister_all()
            self._closed = True

    def _unregister_all(self) -> None:
        first_err: BaseException | None = None
        wids = list(self._fixed_wids) + [w for row in self._payload_wids for w in row]
        self._fixed_wids.clear()
        self._payload_wids.clear()
        for wid in wids:
            try:
                self.host.unregister(wid)
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def views_for(self, span: _SliceModuleSpan) -> Mapping[str, torch.Tensor]:
        """Return zero-copy views for a module (`[span.item_count, ...]` all-VRAM; `[total_slots, ...]` offloaded)."""
        st = self._state
        assert st is not None
        if st.offload is not None:
            if torch.compiler.is_compiling():
                return make_weight_views(
                    st.dev_fixed, self.schema, payload_arenas=st.dev_payloads, slot_offsets=st.dev_offsets
                )
            return st.views
        lo, hi = span.item_offset, span.item_offset + span.item_count
        if lo == 0 and hi == self.num_items and not torch.compiler.is_compiling():
            return st.views
        return make_weight_views(
            st.dev_fixed[lo:hi],
            self.schema,
            payload_arenas=st.dev_payloads,
            slot_offsets=tuple(off[lo:hi] for off in st.dev_offsets),
        )

    @staticmethod
    def _copy_ctrl_to_host(
        rt: _OffloadRuntime, miss_items: torch.Tensor, num_misses: torch.Tensor, copy_len: int
    ) -> None:
        with torch.inference_mode(False):
            rt.num_misses_host.copy_(num_misses, non_blocking=True)
            rt.miss_items_host[:copy_len].copy_(miss_items[:copy_len], non_blocking=True)

    def _stage_chunks(
        self,
        st: _LoadedSliceState,
        rt: _OffloadRuntime,
        miss_items: torch.Tensor,
        num_misses: torch.Tensor,
        *,
        range_start: int,
        range_end: int,
        dst_slots: torch.Tensor | None,
        dst_slot_base: int = 0,
    ) -> None:
        if range_start >= range_end:
            return
        assert rt.stager is not None
        stream = current_stream_handle(self.device)
        rt.stager.check_error()
        dst_offs: list[torch.Tensor | None] = [None, *st.dev_offsets]
        num_chunks = (range_end - range_start + rt.chunk_slots - 1) // rt.chunk_slots
        for c in range(num_chunks):
            start = range_start + c * rt.chunk_slots
            clen = min(rt.chunk_slots, range_end - start)
            rt.stager.stage_indexed_chunk(stream, rt.host_stream, rt.group_id, c, start, clen)
            cache_scatter_slabs_(
                rt.bounce_slabs[c & 1],
                st.dev_slabs,
                num_items=num_misses,
                dst_offsets=dst_offs,
                slot_bytes=rt.slot_bytes,
                item_ids=miss_items,
                item_bytes=rt.item_bytes_gpu,
                dst_slots=dst_slots,
                dst_slot_start=0 if dst_slots is not None else dst_slot_base + c * rt.chunk_slots,
                slice_start=start,
                slice_len=clen,
            )

    def _exec_stage_fetch(
        self,
        miss_items: torch.Tensor,
        dst_slots: torch.Tensor,
        num_misses: torch.Tensor,
        copy_len: int,
    ) -> None:
        st = self._state
        if st is None or st.offload is None:
            raise RuntimeError("Slice pool is not loaded in offloaded mode.")
        rt = st.offload
        self._copy_ctrl_to_host(rt, miss_items, num_misses, copy_len)
        self._stage_chunks(
            st, rt, miss_items, num_misses, range_start=0, range_end=copy_len, dst_slots=dst_slots
        )

    def _exec_stage_wave(
        self,
        miss_items: torch.Tensor,
        num_misses: torch.Tensor,
        wave_to_slot: torch.Tensor,
        wave: int,
        *,
        double_buffer: bool,
        copy_ctrl_len: int,
    ) -> None:
        st = self._state
        if st is None or st.offload is None:
            raise RuntimeError("Slice pool is not loaded in offloaded mode.")
        rt = st.offload
        if copy_ctrl_len > 0:
            self._copy_ctrl_to_host(rt, miss_items, num_misses, copy_ctrl_len)
        plan = WavePlan(miss_items=miss_items, num_misses=num_misses)
        cache_build_wave_map_(plan, rt.directory, wave, out=wave_to_slot, double_buffer=double_buffer)
        wave_slots = rt.directory.num_scratch // 2 if double_buffer else rt.directory.num_scratch
        buf_offset = (wave & 1) * wave_slots if double_buffer else 0
        wave_start = wave * wave_slots
        self._stage_chunks(
            st,
            rt,
            miss_items,
            num_misses,
            range_start=wave_start,
            range_end=min(wave_start + wave_slots, self._max_ctrl_items),
            dst_slots=None,
            dst_slot_base=rt.directory.num_resident + buf_offset,
        )

    def _stream_waves_compiled(
        self,
        span: _SliceModuleSpan,
        ids: torch.Tensor,
        *,
        decay: float,
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        st = self._state
        assert st is not None
        assert st.offload is not None
        rt = st.offload
        lo, hi = span.item_offset, span.item_offset + span.item_count
        plan = cache_plan_waves_(
            ids,
            rt.directory,
            item_offset=lo,
            item_count=span.item_count,
            update_stats=True,
            decay=decay,
            out_miss_items=rt.miss_items_gpu,
            out_num_misses=rt.num_misses_gpu,
        )
        yield self.views_for(span), ids, rt.directory.item_to_slot[lo:hi], False
        if span.offloadable_count == 0:
            return
        # Compiled waves run synchronously on one stream, so use full single-buffered scratch
        # (halving wave count & MoE launches vs splitting scratch in half).
        wave_slots = rt.directory.num_scratch
        max_waves = (span.offloadable_count + wave_slots - 1) // wave_slots
        wmap = rt.wave_maps[0]
        for w in range(max_waves):
            _stage_slices_wave_op(
                self._pool_id,
                plan.miss_items,
                plan.num_misses,
                wmap,
                st.dev_slabs,
                w,
                False,
                span.item_count if w == 0 else 0,
            )
            yield self.views_for(span), ids, wmap[lo:hi], True

    @staticmethod
    def _resolve_num_waves(
        rt: _OffloadRuntime, *, capturing: bool, max_waves: int, wave_slots: int
    ) -> int:
        if capturing:
            return max_waves
        if rt.ctrl_d2h_ev is not None:
            rt.ctrl_d2h_ev.synchronize()
        actual = int(rt.num_misses_host[0].item())
        return 0 if actual <= 0 else min(max_waves, (actual + wave_slots - 1) // wave_slots)

    def _stream_waves_single_buf(
        self,
        st: _LoadedSliceState,
        rt: _OffloadRuntime,
        plan: WavePlan,
        span: _SliceModuleSpan,
        ids: torch.Tensor,
        *,
        capturing: bool,
        wave_slots: int,
        max_waves: int,
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        lo, hi = span.item_offset, span.item_offset + span.item_count
        self._copy_ctrl_to_host(rt, plan.miss_items, plan.num_misses, span.item_count)
        if not capturing and rt.ctrl_d2h_ev is not None:
            rt.ctrl_d2h_ev.record(torch.cuda.current_stream(self.device))
        yield st.views, ids, rt.directory.item_to_slot[lo:hi], False
        num_waves = self._resolve_num_waves(
            rt, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots
        )
        for w in range(num_waves):
            self._exec_stage_wave(
                plan.miss_items, plan.num_misses, rt.wave_maps[0], w, double_buffer=False, copy_ctrl_len=0
            )
            yield st.views, ids, rt.wave_maps[0][lo:hi], True

    def _stream_waves_pipelined(
        self,
        span: _SliceModuleSpan,
        ids: torch.Tensor,
        *,
        decay: float,
        double_buffer: bool,
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        st = self._state
        assert st is not None
        assert st.offload is not None
        rt = st.offload
        lo, hi = span.item_offset, span.item_offset + span.item_count
        plan = cache_plan_waves_(
            ids,
            rt.directory,
            item_offset=lo,
            item_count=span.item_count,
            update_stats=True,
            decay=decay,
            out_miss_items=rt.miss_items_gpu,
            out_num_misses=rt.num_misses_gpu,
        )
        if span.offloadable_count == 0:
            yield st.views, ids, rt.directory.item_to_slot[lo:hi], False
            return

        eff_db = (
            double_buffer
            and rt.directory.num_scratch >= 2
            and rt.directory.num_scratch % 2 == 0
            and rt.copy_stream_obj is not None
            and rt.plan_ready_ev is not None
            and rt.copy_join_ev is not None
            and rt.wave_ready_ev is not None
            and rt.wave_done_ev is not None
        )
        wave_slots = rt.directory.num_scratch // 2 if eff_db else rt.directory.num_scratch
        max_waves = (span.offloadable_count + wave_slots - 1) // wave_slots
        capturing = self.host.runtime.is_stream_capturing(current_stream_handle(self.device))

        if not eff_db:
            yield from self._stream_waves_single_buf(
                st, rt, plan, span, ids, capturing=capturing, wave_slots=wave_slots, max_waves=max_waves
            )
            return

        assert rt.copy_stream_obj is not None
        assert rt.plan_ready_ev is not None
        assert rt.copy_join_ev is not None
        assert rt.wave_ready_ev is not None
        assert rt.wave_done_ev is not None
        compute_stream = torch.cuda.current_stream(self.device)
        copy_stream = rt.copy_stream_obj
        rt.plan_ready_ev.record(compute_stream)
        copy_stream.wait_event(rt.plan_ready_ev)
        try:
            with torch.cuda.stream(copy_stream):
                self._copy_ctrl_to_host(rt, plan.miss_items, plan.num_misses, span.item_count)
                if not capturing and rt.ctrl_d2h_ev is not None:
                    rt.ctrl_d2h_ev.record(copy_stream)
                self._exec_stage_wave(
                    plan.miss_items, plan.num_misses, rt.wave_maps[0], 0, double_buffer=True, copy_ctrl_len=0
                )
                rt.wave_ready_ev[0].record(copy_stream)

            yield st.views, ids, rt.directory.item_to_slot[lo:hi], False
            num_waves = self._resolve_num_waves(
                rt, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots
            )
            for w in range(num_waves):
                slot_idx = w & 1
                compute_stream.wait_event(rt.wave_ready_ev[slot_idx])
                if w + 1 < num_waves:
                    next_idx = (w + 1) & 1
                    if w >= 1:
                        copy_stream.wait_event(rt.wave_done_ev[next_idx])
                    with torch.cuda.stream(copy_stream):
                        self._exec_stage_wave(
                            plan.miss_items,
                            plan.num_misses,
                            rt.wave_maps[next_idx],
                            w + 1,
                            double_buffer=True,
                            copy_ctrl_len=0,
                        )
                        rt.wave_ready_ev[next_idx].record(copy_stream)
                yield st.views, ids, rt.wave_maps[slot_idx][lo:hi], True
                rt.wave_done_ev[slot_idx].record(compute_stream)
        finally:
            rt.copy_join_ev.record(copy_stream)
            compute_stream.wait_event(rt.copy_join_ev)

    def stream_slices(
        self,
        span: _SliceModuleSpan,
        ids: torch.Tensor,
        *,
        promote: bool = True,
        max_promote: int | None = None,
        double_buffer: bool = True,
        decay: float = 0.99,
        hysteresis: float = 1.05,
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        st = self._state
        assert st is not None
        validate_id_tensor(ids, self.device, "ids")
        require_bool(promote, "promote")
        require_bool(double_buffer, "double_buffer")
        eff_mp = (
            _DEFAULT_MAX_PROMOTE
            if max_promote is None
            else require_nonneg_int(max_promote, "max_promote")
        )
        eff_decay = require_finite_float(decay, "decay", gt=0.0, le=1.0)
        eff_hyst = require_finite_float(hysteresis, "hysteresis", ge=0.0)

        compiling = torch.compiler.is_compiling()
        if not compiling:
            if self._in_stream:
                raise RuntimeError("Cannot nest stream_slices() on the same offload_slices pool.")
            self._in_stream = True
        try:
            if st.offload is None:
                yield self.views_for(span), ids, None, False
                return

            rt = st.offload
            if ids.numel() <= self._max_active:
                plan = cache_plan_fetch_(
                    ids,
                    rt.directory,
                    item_offset=span.item_offset,
                    item_count=span.item_count,
                    promote=promote,
                    max_promote=eff_mp,
                    decay=eff_decay,
                    hysteresis=eff_hyst,
                    out_miss_items=rt.miss_items_gpu,
                    out_dst_slots=rt.dst_slots_gpu,
                    out_num_misses=rt.num_misses_gpu,
                )
                _stage_slices_fetch_op(
                    self._pool_id,
                    plan.miss_items,
                    plan.dst_slots,
                    plan.num_misses,
                    st.dev_slabs,
                    min(self._max_active, span.item_count),
                )
                yield self.views_for(span), plan.slot_ids, None, False
                return

            if compiling:
                yield from self._stream_waves_compiled(span, ids, decay=eff_decay)
            else:
                yield from self._stream_waves_pipelined(
                    span, ids, decay=eff_decay, double_buffer=double_buffer
                )
        finally:
            if not compiling:
                self._in_stream = False

    def _select_rebalance_promotions(
        self, rt: _OffloadRuntime, *, max_swaps: int, hysteresis: float
    ) -> list[tuple[int, int]]:
        directory = rt.directory
        ewma = directory.ewma.detach().cpu().tolist()
        slot_to_item = directory.slot_to_item.detach().cpu().tolist()
        item_to_slot = directory.item_to_slot.detach().cpu().tolist()
        total_res = directory.num_resident

        candidates: list[tuple[float, int, int]] = []
        res_lo = 0
        for tier, rc in zip(self._tiers, rt.res_counts, strict=True):
            res_hi = res_lo + rc
            if not tier.pinned and 0 < rc < tier.count:
                victims = sorted(
                    (float("-inf"), s) if int(slot_to_item[s]) < 0 else (float(ewma[int(slot_to_item[s])]), s)
                    for s in range(res_lo, res_hi)
                )
                non_res = sorted(
                    (
                        (float(ewma[e]), e)
                        for e in tier.item_ids
                        if int(item_to_slot[e]) < 0 or int(item_to_slot[e]) >= total_res
                    ),
                    key=lambda pair: (-pair[0], pair[1]),
                )
                for (c_score, c_item), (v_score, v_slot) in zip(non_res, victims, strict=False):
                    if c_score <= 0.0:
                        break
                    thresh = v_score * hysteresis if hysteresis > 0.0 else v_score
                    if v_score == float("-inf") or c_score > thresh:
                        candidates.append((c_score, c_item, v_slot))
                    else:
                        break
            res_lo = res_hi
        candidates.sort(key=lambda triple: (-triple[0], triple[1]))
        return [(c_item, v_slot) for _, c_item, v_slot in candidates[:max_swaps]]

    def rebalance(
        self,
        *,
        max_swaps: int = 2,
        hysteresis: float = 1.05,
        cache_in_ram: bool = True,
    ) -> int:
        """Step-boundary 1-way EWMA resident promotion via `HostStore` + `commit_resident_()`."""
        st = self._state
        if st is None or st.offload is None or max_swaps <= 0:
            return 0
        rt = st.offload
        directory = rt.directory
        if directory.num_resident <= 0 or self.device.type == "meta":
            return 0
        sync_if_live_cuda(self.device, st.dev_fixed)
        if rt.stager is not None:
            rt.stager.check_error()

        chosen = self._select_rebalance_promotions(rt, max_swaps=max_swaps, hysteresis=hysteresis)
        if not chosen:
            return 0
        promo_items = [c_item for c_item, _ in chosen]
        promo_slots = [v_slot for _, v_slot in chosen]

        stride = self.schema.record_stride
        try:
            self._populate_device(
                st.dev_fixed,
                [self._fixed_wids[e] for e in promo_items],
                [s * stride for s in promo_slots],
                cache_in_ram=cache_in_ram,
            )
            for k, dev_pay in enumerate(st.dev_payloads):
                offs_k = st.dev_offsets[k].detach().cpu().tolist()
                self._populate_device(
                    dev_pay,
                    [self._payload_wids[e][k] for e in promo_items],
                    [int(offs_k[s]) for s in promo_slots],
                    cache_in_ram=cache_in_ram,
                )
            with torch.inference_mode(False):
                directory.commit_resident_(promo_items, promo_slots)
            sync_if_live_cuda(self.device, st.dev_fixed)
        except BaseException:
            # Fail closed so partially overwritten resident slots are never read as old occupants.
            with contextlib.suppress(BaseException), torch.inference_mode(False):
                sync_if_live_cuda(self.device, st.dev_fixed)
                directory.reset_()
            raise
        return len(chosen)

    def reset_scores(self) -> None:
        """Synchronize GPU and zero EWMA scores while keeping current residency intact."""
        st = self._state
        if st is not None and st.offload is not None:
            sync_if_live_cuda(self.device, st.dev_fixed)
            st.offload.directory.reset_scores_()
