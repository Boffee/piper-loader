"""Read-only indexed weight bank backed by full VRAM or GPU-driven `SlotCache` (EWMA)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import torch
from piper_kernels.cache import (
    CacheMode,
    SlotCache,
    TieredSlab,
    WavePlan,
    cache_fetch_,
    cache_plan_waves_,
    cache_rebalance_,
    cache_stage_wave_,
)

from ._packing import (
    ValidatedWeightItem,
    WeightCacheSource,
    WeightRecordSchema,
    alloc_host_slab,
    allocated_device_bytes,
    identity_fetch,
    infer_and_validate_items,
    make_strided_view,
    make_weight_views,
    require_bool,
    require_finite_float,
    require_nonneg_int,
    require_pos_int,
    slot_cache_dir_bytes,
    sync_if_live_cuda,
    validate_id_tensor,
)
from .host_store import HostStore, TicketRing, current_stream_handle, resolve_device, resolve_ticket_ring


@dataclass(frozen=True, slots=True)
class _TierSpec:
    item_ids: tuple[int, ...]
    payload_stride: int

    @property
    def count(self) -> int:
        return len(self.item_ids)


@dataclass(slots=True)
class _LoadedState:
    dev_fixed: torch.Tensor
    dev_payload: torch.Tensor | None
    dev_offsets: torch.Tensor | None
    pay_slot_base: torch.Tensor | None
    slot_map: torch.Tensor
    views: Mapping[str, torch.Tensor]
    host_buffers: tuple[torch.Tensor, ...]
    slot_cache: SlotCache | None
    vram_bytes: int
    host_bytes: int


def _coalesce_tiny_items(
    validated: Sequence[ValidatedWeightItem], tiny_ids: Sequence[int], tolerance: float
) -> list[_TierSpec]:
    buckets: list[tuple[list[int], int, int]] = []  # (ids, min_stride, max_stride)
    for item_id in sorted(tiny_ids, key=lambda i: validated[i].payload_stride):
        stride = validated[item_id].payload_stride
        if buckets and stride - buckets[-1][1] <= buckets[-1][1] * tolerance:
            bids, lo, _ = buckets[-1]
            bids.append(item_id)
            buckets[-1] = (bids, lo, stride)
        else:
            buckets.append(([item_id], stride, stride))
    return [_TierSpec(tuple(sorted(bids)), hi) for bids, _, hi in buckets]


def _group_tiers(
    validated: Sequence[ValidatedWeightItem], *, max_active: int, tolerance: float
) -> tuple[_TierSpec, ...]:
    exact_map: dict[int, list[int]] = {}
    for i, item in enumerate(validated):
        exact_map.setdefault(item.payload_stride, []).append(i)
    exact = tuple(_TierSpec(tuple(exact_map[k]), k) for k in sorted(exact_map))
    if tolerance == 0.0 or len(exact) <= 1:
        return exact
    kept = [t for t in exact if t.count > max_active]
    tiny = [i for t in exact if t.count <= max_active for i in t.item_ids]
    if len(tiny) <= 1:
        return exact
    merged = kept + _coalesce_tiny_items(validated, tiny, tolerance)
    return tuple(sorted(merged, key=lambda t: (t.payload_stride, t.item_ids)))


def _host_count(tier: _TierSpec, res: int, mode: CacheMode) -> int:
    if res >= tier.count:
        return 0
    return tier.count - res if mode == "exclusive" else tier.count


def _pack_tier_offsets(
    tiers: Sequence[_TierSpec], counts: Sequence[int], *, tail_count: int = 0, tail_stride: int = 0
) -> tuple[list[int], int]:
    offs: list[int] = []
    cur = 0
    for tier, cnt in zip(tiers, counts, strict=True):
        for _ in range(cnt):
            offs.append(cur)
            cur += tier.payload_stride
    for _ in range(tail_count):
        offs.append(cur)
        cur += tail_stride
    return offs, cur


class WeightCache:
    """Read-only indexed weight bank backed by full VRAM or GPU-driven `SlotCache` (EWMA).

    Supports dense tensors, `FileSlice`s, `ConvRotInt8Tensor`, and uniform or mixed-bitrate
    `ConvRotTrellisTensor` weights wrapped zero-copy via `QuantizedWeight.from_storage()`.
    Mixed-bitrate experts share one multi-tier `SlotCache` and one shared scratch pool
    partitioned by 1-D total payload size. Callers index `views` with GPU `int32` slot IDs
    returned by `fetch()` (decode) or `plan_waves()`/`stage_wave()`/`iter_waves()` (prefill).
    """

    def __init__(
        self,
        host: HostStore,
        items: Sequence[Mapping[str, WeightCacheSource]],
        *,
        max_active: int = 8,
        device: torch.device | str = "cuda",
        tickets: TicketRing | None = None,
        mode: CacheMode = "exclusive",
        decay: float = 0.99,
        hysteresis: float = 1.05,
        max_promote: int = 2,
        tier_tolerance: float = 0.15,
    ) -> None:
        if mode not in ("exclusive", "inclusive"):
            raise ValueError(f"mode must be 'exclusive' or 'inclusive'; got {mode!r}.")

        self.host = host
        self.device = resolve_device(device)
        self.tickets = resolve_ticket_ring(host, self.device, tickets)
        self._mode: CacheMode = mode
        self._decay = require_finite_float(decay, "decay", gt=0.0, le=1.0)
        self._hysteresis = require_finite_float(hysteresis, "hysteresis", ge=0.0)
        self._max_promote = require_nonneg_int(max_promote, "max_promote")
        self._tier_tolerance = require_finite_float(tier_tolerance, "tier_tolerance", ge=0.0)

        schema, validated = infer_and_validate_items(items)
        self._schema: WeightRecordSchema = schema
        self._items = tuple(validated)
        self._num_items = len(validated)
        self._max_active = min(require_pos_int(max_active, "max_active"), self._num_items)
        self._tiers = _group_tiers(validated, max_active=self._max_active, tolerance=self._tier_tolerance)

        self._fixed_wids: list[int] = []
        self._payload_wids: list[list[int]] = []
        try:
            for item in self._items:
                self._fixed_wids.append(host.register_packed_record(schema.record_stride, item.fixed_fields))
                if schema.num_offset_tables:
                    pwids: list[int] = []
                    self._payload_wids.append(pwids)
                    for psrc in item.payload_sources:
                        pwids.append(host.register(psrc))
        except BaseException:
            self._unregister_all()
            raise

        self._state: _LoadedState | None = None
        self._closed = False
        self._full_vram_bytes = (
            self._num_items * schema.record_stride
            + sum(it.payload_stride for it in self._items)
            + schema.num_offset_tables * self._num_items * 8
            + self._num_items * 4
        )
        self._min_vram_bytes = min(
            self._offload_vram_bytes([0] * len(self._tiers), [t.count for t in self._tiers]),
            self._full_vram_bytes,
        )

    def _offload_vram_bytes(self, res_counts: Sequence[int], host_counts: Sequence[int]) -> int:
        total_res = sum(res_counts)
        total_slots = total_res + self._max_active
        total = total_slots * self._schema.record_stride
        total += slot_cache_dir_bytes(self._num_items, total_res, self._max_active, self._mode, "ewma")
        if self._schema.num_offset_tables:
            max_stride = max(t.payload_stride for t in self._tiers)
            total += sum(r * t.payload_stride for r, t in zip(res_counts, self._tiers, strict=True))
            total += self._max_active * max_stride
            total += (self._schema.num_offset_tables + 1) * total_slots * 8  # dev_offsets + pay_slot_base
            if len(self._tiers) > 1:
                total += sum(host_counts) * 8  # TieredSlab.host_offsets
        return total

    def _plan_offloaded_tiers(self, vram_bytes: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        res = [0] * len(self._tiers)
        host = [t.count for t in self._tiers]
        while True:
            progressed = False
            for i, tier in enumerate(self._tiers):
                if res[i] >= tier.count:
                    continue
                new_r = res[i] + 1
                new_h = _host_count(tier, new_r, self._mode)
                if sum(host) - host[i] + new_h <= 0:
                    continue
                old_r, old_h = res[i], host[i]
                res[i], host[i] = new_r, new_h
                if self._offload_vram_bytes(res, host) <= vram_bytes:
                    progressed = True
                else:
                    res[i], host[i] = old_r, old_h
            if not progressed:
                break
        return tuple(res), tuple(host)

    def _unregister_all(self) -> None:
        for wid in self._fixed_wids:
            self.host.unregister(wid)
        for pwids in self._payload_wids:
            for pwid in pwids:
                self.host.unregister(pwid)
        self._fixed_wids.clear()
        self._payload_wids.clear()

    def _require_loaded(self, op: str) -> _LoadedState:
        if self._state is None:
            raise RuntimeError(f"WeightCache is not loaded; call load() before {op}().")
        return self._state

    @property
    def is_loaded(self) -> bool:
        return self._state is not None

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and self._state.slot_cache is not None

    @property
    def num_items(self) -> int:
        return self._num_items

    @property
    def max_active(self) -> int:
        return self._max_active

    @property
    def num_tiers(self) -> int:
        return len(self._tiers)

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
    def host_bytes(self) -> int:
        return 0 if self._state is None else self._state.host_bytes

    @property
    def view_names(self) -> tuple[str, ...]:
        return self._schema.view_names

    @property
    def slot_map(self) -> torch.Tensor:
        return self._require_loaded("slot_map").slot_map

    @property
    def views(self) -> Mapping[str, torch.Tensor]:
        st = self._require_loaded("views")
        if torch.compiler.is_compiling():
            return make_weight_views(
                st.dev_fixed, self._schema, payload_arena=st.dev_payload, slot_offsets=st.dev_offsets
            )
        return st.views

    def _sync_sub_offsets(self, st: _LoadedState) -> None:
        field = self._schema.sub_offsets_field
        if field is None or st.dev_offsets is None or st.pay_slot_base is None:
            return
        sub_offs = make_strided_view(st.dev_fixed, field)
        st.dev_offsets.copy_(st.pay_slot_base.unsqueeze(0) + sub_offs.transpose(0, 1))

    def _populate_device(
        self, dst: torch.Tensor, wids: Sequence[int], offsets: Sequence[int]
    ) -> None:
        if not wids or self.device.type == "meta" or type(dst) is not torch.Tensor:
            return
        if self.device.type == "cpu":
            self.host.populate_tensor(wids, dst, offsets)
            return
        ticket = self.host.populate_gpu_tensor(
            wids, dst, offsets, stream=current_stream_handle(self.device), tickets=self.tickets
        )
        self.tickets.sync_host(ticket)

    def _payload_writes(
        self, item_ids: Sequence[int], base_offsets: Sequence[int]
    ) -> tuple[list[int], list[int]]:
        wids = [w for e in item_ids for w in self._payload_wids[e]]
        offs = [
            base + sub
            for base, e in zip(base_offsets, item_ids, strict=True)
            for sub in self._items[e].sub_offsets
        ]
        return wids, offs

    def _load_all_vram(self) -> _LoadedState:
        stride, num_tables = self._schema.record_stride, self._schema.num_offset_tables
        base_offs: list[int] = []
        total_pay = 0
        for item in self._items:
            base_offs.append(total_pay)
            total_pay += item.payload_stride

        with torch.inference_mode(False):
            dev_fixed = torch.empty((self._num_items, stride), dtype=torch.uint8, device=self.device)
            dev_pay = (
                torch.empty((total_pay,), dtype=torch.uint8, device=self.device) if num_tables else None
            )
            dev_offs: torch.Tensor | None = None
            if num_tables:
                h_offs = torch.tensor(
                    [
                        [base + item.sub_offsets[t] for base, item in zip(base_offs, self._items, strict=True)]
                        for t in range(num_tables)
                    ],
                    dtype=torch.int64,
                )
                dev_offs = h_offs.to(self.device)
            slot_map = torch.arange(self._num_items, dtype=torch.int32, device=self.device)
            views = make_weight_views(dev_fixed, self._schema, payload_arena=dev_pay, slot_offsets=dev_offs)

        self._populate_device(dev_fixed, self._fixed_wids, [i * stride for i in range(self._num_items)])
        if dev_pay is not None:
            self._populate_device(dev_pay, *self._payload_writes(range(self._num_items), base_offs))
        actual_vram = allocated_device_bytes((dev_fixed, dev_pay, dev_offs, slot_map))
        return _LoadedState(dev_fixed, dev_pay, dev_offs, None, slot_map, views, (), None, actual_vram, 0)

    def _load_offloaded(
        self, res_counts: tuple[int, ...], host_counts: tuple[int, ...]
    ) -> _LoadedState:
        stride, num_tables = self._schema.record_stride, self._schema.num_offset_tables
        total_res, total_host = sum(res_counts), sum(host_counts)
        total_slots = total_res + self._max_active
        multi_tier = len(self._tiers) > 1
        res_items = [e for t, rc in zip(self._tiers, res_counts, strict=True) for e in t.item_ids[:rc]]
        host_items = [
            e
            for t, rc, hc in zip(self._tiers, res_counts, host_counts, strict=True)
            if hc > 0
            for e in (t.item_ids[rc:] if self._mode == "exclusive" else t.item_ids)
        ]

        max_stride = max(t.payload_stride for t in self._tiers) if num_tables else 0
        dev_pay_offs_l, total_dev_pay = (
            _pack_tier_offsets(
                self._tiers, res_counts, tail_count=self._max_active, tail_stride=max_stride
            )
            if num_tables
            else ([], 0)
        )
        h_pay_offs_l, total_host_pay = (
            _pack_tier_offsets(self._tiers, host_counts) if num_tables else ([], 0)
        )

        with torch.inference_mode(False):
            dev_fixed = torch.empty((total_slots, stride), dtype=torch.uint8, device=self.device)
            if self._schema.sub_offsets_field is not None:
                make_strided_view(dev_fixed, self._schema.sub_offsets_field).zero_()
            h_fixed = alloc_host_slab((total_host, stride), self.device)
            host_bufs: list[torch.Tensor] = [h_fixed]
            slabs: list[TieredSlab] = [TieredSlab(host=h_fixed, device=dev_fixed)]

            dev_pay: torch.Tensor | None = None
            h_pay: torch.Tensor | None = None
            dev_offs: torch.Tensor | None = None
            pay_slot_base: torch.Tensor | None = None
            if num_tables:
                dev_pay = torch.empty((total_dev_pay,), dtype=torch.uint8, device=self.device)
                pay_slot_base = torch.tensor(dev_pay_offs_l, dtype=torch.int64, device=self.device)
                if self._schema.sub_offsets_field is None:
                    const_subs = torch.tensor(self._items[0].sub_offsets, dtype=torch.int64, device=self.device)
                    dev_offs = (pay_slot_base.unsqueeze(0) + const_subs.unsqueeze(1)).contiguous()
                else:
                    dev_offs = torch.zeros((num_tables, total_slots), dtype=torch.int64, device=self.device)
                if multi_tier:
                    h_pay = alloc_host_slab((total_host_pay,), self.device)
                    h_pay_offs = torch.tensor(h_pay_offs_l, dtype=torch.int64, device=self.device)
                    pay_slab = TieredSlab(
                        host=h_pay,
                        device=dev_pay,
                        host_offsets=h_pay_offs,
                        device_offsets=pay_slot_base,
                        tier_slot_bytes=tuple(t.payload_stride for t in self._tiers),
                    )
                else:
                    h_pay = alloc_host_slab((total_host, max_stride), self.device)
                    pay_slab = TieredSlab(
                        host=h_pay, device=dev_pay, device_offsets=pay_slot_base, slot_bytes=max_stride
                    )
                slabs.append(pay_slab)
                host_bufs.append(h_pay)

            sc = SlotCache.empty(
                slabs=tuple(slabs),
                num_items=self._num_items,
                num_resident=total_res,
                num_scratch=self._max_active,
                mode=self._mode,
                policy="ewma",
                initial_resident_items=res_items,
                initial_host_items=host_items,
                tier_resident_counts=res_counts if multi_tier else None,
                tier_host_counts=host_counts if multi_tier else None,
            )
            views = make_weight_views(dev_fixed, self._schema, payload_arena=dev_pay, slot_offsets=dev_offs)

        self._populate_device(
            dev_fixed, [self._fixed_wids[e] for e in res_items], [s * stride for s in range(total_res)]
        )
        if dev_pay is not None:
            self._populate_device(dev_pay, *self._payload_writes(res_items, dev_pay_offs_l[:total_res]))
        if self.device.type != "meta" and type(h_fixed) is torch.Tensor:
            self.host.populate_tensor(
                [self._fixed_wids[e] for e in host_items], h_fixed, [h * stride for h in range(total_host)]
            )
            if h_pay is not None:
                host_pw, host_po = self._payload_writes(host_items, h_pay_offs_l)
                self.host.populate_tensor(host_pw, h_pay, host_po)

        actual_vram = allocated_device_bytes((dev_fixed, dev_pay, dev_offs, pay_slot_base), (sc,))
        st = _LoadedState(
            dev_fixed,
            dev_pay,
            dev_offs,
            pay_slot_base,
            sc.item_to_slot,
            views,
            tuple(host_bufs),
            sc,
            actual_vram,
            sum(int(t.nbytes) for t in host_bufs),
        )
        self._sync_sub_offsets(st)
        return st

    def load(self, *, vram_bytes: int | None = None) -> Self:
        """Allocate and populate VRAM (and pinned host RAM if `vram_bytes` requires offloading)."""
        if self._closed:
            raise RuntimeError("WeightCache is closed; cannot call load().")
        budget = None if vram_bytes is None else require_nonneg_int(vram_bytes, "vram_bytes")
        plan: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        if budget is not None and budget < self._full_vram_bytes:
            if budget < self._min_vram_bytes:
                raise ValueError(
                    f"vram_bytes ({budget}) is below minimum required ({self._min_vram_bytes}) for "
                    f"max_active={self._max_active} scratch slots and directory metadata."
                )
            if self.device.type not in ("cuda", "meta"):
                raise ValueError(
                    f"Offloaded WeightCache requires a CUDA/ROCm GPU or meta device; got {self.device}."
                )
            plan = self._plan_offloaded_tiers(budget)
        if self._state is not None:
            self.unload()
        self._state = self._load_all_vram() if plan is None else self._load_offloaded(*plan)
        return self

    def fetch(
        self,
        ids: torch.Tensor,
        *,
        promote: bool = True,
        max_promote: int | None = None,
        decay: float | None = None,
        hysteresis: float | None = None,
    ) -> torch.Tensor:
        """Ensure `ids` live in `views` and return GPU `int32` slot IDs (no-op if all-VRAM)."""
        st = self._require_loaded("fetch")
        validate_id_tensor(ids, self.device, "ids")
        require_bool(promote, "promote")
        mp = self._max_promote if max_promote is None else require_nonneg_int(max_promote, "max_promote")
        dc = self._decay if decay is None else require_finite_float(decay, "decay", gt=0.0, le=1.0)
        hy = self._hysteresis if hysteresis is None else require_finite_float(hysteresis, "hysteresis", ge=0.0)
        if st.slot_cache is None:
            return identity_fetch(ids, self._num_items)
        out = cache_fetch_(ids, st.slot_cache, promote=promote, max_promote=mp, decay=dc, hysteresis=hy)
        self._sync_sub_offsets(st)
        return out

    def plan_waves(
        self,
        ids: torch.Tensor,
        *,
        update_stats: bool = True,
        decay: float | None = None,
    ) -> WavePlan | None:
        """Plan active offloaded misses on GPU for prefill wave streaming (`None` if all-VRAM)."""
        st = self._require_loaded("plan_waves")
        validate_id_tensor(ids, self.device, "ids")
        require_bool(update_stats, "update_stats")
        dc = self._decay if decay is None else require_finite_float(decay, "decay", gt=0.0, le=1.0)
        if st.slot_cache is None:
            return None
        return cache_plan_waves_(ids, st.slot_cache, update_stats=update_stats, decay=dc)

    def stage_wave(
        self,
        plan: WavePlan,
        wave: int,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage one wave of `plan` 1-way into scratch and return a wave-only `slot_map`."""
        st = self._require_loaded("stage_wave")
        if st.slot_cache is None:
            raise RuntimeError("WeightCache is all-VRAM; stage_wave() requires an offloaded cache.")
        wave_map = cache_stage_wave_(plan, st.slot_cache, wave, out=out)
        self._sync_sub_offsets(st)
        return wave_map

    def iter_waves(
        self,
        ids: torch.Tensor,
        *,
        update_stats: bool = True,
        decay: float | None = None,
        wave_buf: torch.Tensor | None = None,
    ) -> Iterator[tuple[torch.Tensor, bool]]:
        """Yield ``(slot_map, accumulate)`` pairs for Wave 0 (resident) + Waves 1..W (offloaded).

        Syncs once after Wave 0 to read ``num_misses``; use ``plan_waves()`` + ``stage_wave()``
        for zero-sync ``torch.compile`` or CUDA/HIP Graph capture.
        """
        st = self._require_loaded("iter_waves")
        plan = self.plan_waves(ids, update_stats=update_stats, decay=decay)
        yield st.slot_map, False
        if plan is None or st.slot_cache is None:
            return
        num_misses = int(plan.num_misses.item())
        if num_misses <= 0:
            return
        buf = torch.empty_like(st.slot_map) if wave_buf is None else wave_buf
        num_scratch = st.slot_cache.num_scratch
        num_waves = (num_misses + num_scratch - 1) // num_scratch
        for w in range(num_waves):
            yield self.stage_wave(plan, w, out=buf), True

    def rebalance(self, *, max_swaps: int = 2, hysteresis: float | None = None) -> None:
        """Optional step/turn-boundary EWMA resident/host swap pass (no-op if all-VRAM)."""
        st = self._require_loaded("rebalance")
        swaps = require_nonneg_int(max_swaps, "max_swaps")
        hy = self._hysteresis if hysteresis is None else require_finite_float(hysteresis, "hysteresis", ge=0.0)
        if st.slot_cache is None:
            return
        cache_rebalance_(st.slot_cache, max_swaps=swaps, hysteresis=hy)
        self._sync_sub_offsets(st)

    def clear_scratch(self) -> None:
        """Clear transient scratch mappings while preserving resident slots and EWMA scores."""
        st = self._require_loaded("clear_scratch")
        if st.slot_cache is not None:
            st.slot_cache.clear_scratch_()

    def reset_scores(self) -> None:
        """Zero EWMA hotness scores between sessions while keeping current residency."""
        st = self._require_loaded("reset_scores")
        if st.slot_cache is not None:
            st.slot_cache.reset_scores_()

    def unload(self) -> None:
        """Synchronize GPU (if live) and release all GPU and pinned-host buffers."""
        if self._state is None:
            return
        sync_if_live_cuda(self.device, self._state.dev_fixed)
        self._state = None

    def close(self) -> None:
        """Unload GPU/host buffers and unregister backing records from `HostStore`."""
        self.unload()
        if not self._closed:
            self._unregister_all()
            self._closed = True

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("WeightCache has been closed.")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.close()
