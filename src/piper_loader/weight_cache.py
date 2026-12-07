"""Read-only indexed weight bank backed by full VRAM or GPU-driven `SlotCache` (EWMA)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

import torch
from piper_kernels.cache import CacheMode, SlotCache, TieredSlab, cache_fetch_, cache_rebalance_

from ._packing import (
    ValidatedWeightItem,
    WeightCacheSource,
    WeightRecordSchema,
    alloc_host_slab,
    allocated_device_bytes,
    identity_fetch,
    infer_and_validate_items,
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
    sub_offsets: tuple[int, ...]

    @property
    def count(self) -> int:
        return len(self.item_ids)

    def slot_bytes(self, record_stride: int) -> int:
        return record_stride + self.payload_stride


@dataclass(frozen=True, slots=True)
class _TierPlan:
    spec: _TierSpec
    slot_base: int
    pay_base: int
    num_resident: int
    num_scratch: int
    num_host: int

    @property
    def num_dev_slots(self) -> int:
        return self.num_resident + self.num_scratch


@dataclass(slots=True)
class _LoadedState:
    dev_fixed: torch.Tensor
    dev_payload: torch.Tensor | None
    dev_offsets: torch.Tensor | None
    slot_map: torch.Tensor
    views: Mapping[str, torch.Tensor]
    host_buffers: tuple[torch.Tensor, ...]
    tier_caches: tuple[SlotCache, ...]
    vram_bytes: int
    host_bytes: int


def _tier_spec(item_ids: Sequence[int], max_lens: Sequence[int]) -> _TierSpec:
    offs = tuple(itertools.accumulate(max_lens, initial=0))
    return _TierSpec(tuple(item_ids), offs[-1], offs[:-1])


def _coalesce_tiny_items(
    validated: Sequence[ValidatedWeightItem], tiny_ids: Sequence[int], tolerance: float
) -> list[_TierSpec]:
    buckets: list[tuple[list[int], list[int], list[int]]] = []  # (ids, mins, maxs)
    for item_id in sorted(tiny_ids, key=lambda i: (validated[i].payload_stride, validated[i].aligned_var_lens)):
        lens = validated[item_id].aligned_var_lens
        for bids, lo, hi in buckets:
            nlo = [min(a, b) for a, b in zip(lo, lens, strict=True)]
            nhi = [max(a, b) for a, b in zip(hi, lens, strict=True)]
            if all(mx - mn <= mn * tolerance for mn, mx in zip(nlo, nhi, strict=True)):
                bids.append(item_id)
                lo[:], hi[:] = nlo, nhi
                break
        else:
            buckets.append(([item_id], list(lens), list(lens)))
    return [_tier_spec(sorted(bids), hi) for bids, _, hi in buckets]


def _group_tiers(
    validated: Sequence[ValidatedWeightItem], *, max_active: int, tolerance: float
) -> tuple[_TierSpec, ...]:
    exact_map: dict[tuple[int, ...], list[int]] = {}
    for i, item in enumerate(validated):
        exact_map.setdefault(item.aligned_var_lens, []).append(i)
    exact = tuple(_tier_spec(exact_map[k], k) for k in sorted(exact_map))
    if tolerance == 0.0 or len(exact) <= 1:
        return exact
    kept = [t for t in exact if t.count > max_active]
    tiny = [i for t in exact if t.count <= max_active for i in t.item_ids]
    if len(tiny) <= max_active:
        return exact
    merged = kept + _coalesce_tiny_items(validated, tiny, tolerance)
    return tuple(sorted(merged, key=lambda t: (t.payload_stride, t.sub_offsets, t.item_ids)))


def _tiers_vram_bytes(
    tiers: Sequence[_TierSpec],
    counts: Sequence[Sequence[int]],
    *,
    num_items: int,
    record_stride: int,
    num_tables: int,
    mode: CacheMode,
) -> int:
    shared_map = num_items * 4
    total = shared_map
    total_dev_slots = 0
    multi_tier = len(tiers) > 1
    for tier, (r, s, h) in zip(tiers, counts, strict=True):
        dev_slots = r + s
        total_dev_slots += dev_slots
        total += dev_slots * tier.slot_bytes(record_stride)
        if h > 0:
            total += slot_cache_dir_bytes(num_items, r, s, mode, "ewma") - shared_map
            if multi_tier:
                total += dev_slots * 8  # fixed TieredSlab.device_offsets
            if num_tables:
                total += dev_slots * 8  # payload TieredSlab.device_offsets
    return total + num_tables * total_dev_slots * 8


def _min_tier_counts(tiers: Sequence[_TierSpec], max_active: int) -> list[list[int]]:
    return [
        [t.count, 0, 0] if t.count <= max_active else [0, max_active, t.count]
        for t in tiers
    ]


def _plan_offloaded_tiers(
    tiers: Sequence[_TierSpec],
    *,
    num_items: int,
    max_active: int,
    record_stride: int,
    num_tables: int,
    mode: CacheMode,
    vram_bytes: int,
) -> tuple[list[_TierPlan], int]:
    counts = _min_tier_counts(tiers, max_active)
    vram_fn = lambda: _tiers_vram_bytes(  # noqa: E731
        tiers, counts, num_items=num_items, record_stride=record_stride, num_tables=num_tables, mode=mode
    )
    min_vram = vram_fn()
    if vram_bytes < min_vram:
        raise ValueError(
            f"vram_bytes ({vram_bytes}) is below minimum required ({min_vram}) for "
            f"max_active={max_active} scratch slots and directory metadata."
        )
    while True:
        progressed = False
        for tier, st in zip(tiers, counts, strict=True):
            if st[2] == 0:
                continue
            saved = tuple(st)
            new_r = st[0] + 1
            st[:] = (
                [tier.count, 0, 0]
                if new_r + st[1] >= tier.count
                else [new_r, st[1], tier.count - new_r if mode == "exclusive" else tier.count]
            )
            if vram_fn() <= vram_bytes:
                progressed = True
            else:
                st[:] = list(saved)
        if not progressed:
            break

    plans: list[_TierPlan] = []
    slot_cur = pay_cur = 0
    for tier, (r, s, h) in zip(tiers, counts, strict=True):
        plans.append(_TierPlan(tier, slot_cur, pay_cur, r, s, h))
        slot_cur += r + s
        pay_cur += (r + s) * tier.payload_stride
    return plans, vram_fn()


class WeightCache:
    """Read-only indexed weight bank backed by full VRAM or GPU-driven `SlotCache` (EWMA).

    Supports dense tensors, `FileSlice`s, `ConvRotInt8Tensor`, and uniform or mixed-bitrate
    `ConvRotTrellisTensor` weights wrapped zero-copy via `QuantizedWeight.from_storage()`.
    Callers always index `views` with the `int32` GPU slot IDs returned by `fetch(ids)` with
    zero `if offloaded:` branching.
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
            _tiers_vram_bytes(
                self._tiers,
                _min_tier_counts(self._tiers, self._max_active),
                num_items=self._num_items,
                record_stride=schema.record_stride,
                num_tables=schema.num_offset_tables,
                mode=mode,
            ),
            self._full_vram_bytes,
        )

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
    def is_offloaded(self) -> bool:
        return self._state is not None and bool(self._state.tier_caches)

    @property
    def num_items(self) -> int:
        return self._num_items

    @property
    def max_active(self) -> int:
        return self._max_active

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
            stride = self._schema.record_stride
            dev_2d = (
                st.dev_fixed
                if st.dev_fixed.ndim == 2
                else st.dev_fixed.view(int(st.dev_fixed.shape[0]) // stride, stride)
            )
            return make_weight_views(
                dev_2d, self._schema, payload_arena=st.dev_payload, slot_offsets=st.dev_offsets
            )
        return st.views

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

    def _load_all_vram(self) -> _LoadedState:
        stride, num_tables = self._schema.record_stride, self._schema.num_offset_tables
        total_pay = sum(it.payload_stride for it in self._items)
        with torch.inference_mode(False):
            dev_fixed = torch.empty((self._num_items, stride), dtype=torch.uint8, device=self.device)
            dev_pay = (
                torch.empty((total_pay,), dtype=torch.uint8, device=self.device) if num_tables else None
            )
            dev_offs: torch.Tensor | None = None
            pay_wids: list[int] = []
            pay_offs: list[int] = []
            if num_tables:
                h_offs = torch.empty((num_tables, self._num_items), dtype=torch.int64)
                cur = 0
                for i, item in enumerate(self._items):
                    for t, (pwid, sub) in enumerate(zip(self._payload_wids[i], item.sub_offsets, strict=True)):
                        off = cur + sub
                        h_offs[t, i] = off
                        pay_wids.append(pwid)
                        pay_offs.append(off)
                    cur += item.payload_stride
                dev_offs = h_offs.to(self.device)
            slot_map = torch.arange(self._num_items, dtype=torch.int32, device=self.device)
            views = make_weight_views(dev_fixed, self._schema, payload_arena=dev_pay, slot_offsets=dev_offs)

        self._populate_device(dev_fixed, self._fixed_wids, [i * stride for i in range(self._num_items)])
        if dev_pay is not None:
            self._populate_device(dev_pay, pay_wids, pay_offs)
        actual_vram = allocated_device_bytes((dev_fixed, dev_pay, dev_offs, slot_map))
        return _LoadedState(dev_fixed, dev_pay, dev_offs, slot_map, views, (), (), actual_vram, 0)

    def _build_offloaded_tier(
        self,
        p: _TierPlan,
        dev_fixed_base: torch.Tensor,
        multi_tier: bool,
        dev_pay: torch.Tensor | None,
        shared_map: torch.Tensor,
        res_items: Sequence[int],
        host_items: Sequence[int],
    ) -> tuple[SlotCache, list[torch.Tensor]]:
        stride = self._schema.record_stride
        host_bufs: list[torch.Tensor] = []
        with torch.inference_mode(False):
            h_fixed = alloc_host_slab((p.num_host, stride), self.device)
            host_bufs.append(h_fixed)
            fixed_slab = (
                TieredSlab(
                    host=h_fixed,
                    device=dev_fixed_base,
                    device_offsets=torch.arange(
                        p.slot_base, p.slot_base + p.num_dev_slots, dtype=torch.int64, device=self.device
                    )
                    * stride,
                    slot_bytes=stride,
                )
                if multi_tier
                else TieredSlab(host=h_fixed, device=dev_fixed_base)
            )
            slabs = [fixed_slab]
            h_pay: torch.Tensor | None = None
            if dev_pay is not None:
                ps = p.spec.payload_stride
                h_pay = alloc_host_slab((p.num_host, ps), self.device)
                host_bufs.append(h_pay)
                slabs.append(
                    TieredSlab(
                        host=h_pay,
                        device=dev_pay,
                        device_offsets=p.pay_base
                        + torch.arange(p.num_dev_slots, dtype=torch.int64, device=self.device) * ps,
                        slot_bytes=ps,
                    )
                )
            sc = SlotCache.empty(
                slabs=tuple(slabs),
                num_items=self._num_items,
                num_resident=p.num_resident,
                num_scratch=p.num_scratch,
                mode=self._mode,
                policy="ewma",
                slot_base=p.slot_base,
                item_to_slot=shared_map,
                initial_resident_items=res_items,
                initial_host_items=host_items,
            )

        if self.device.type != "meta" and type(h_fixed) is torch.Tensor:
            self.host.populate_tensor(
                [self._fixed_wids[i] for i in host_items], h_fixed, [s * stride for s in range(len(host_items))]
            )
            if h_pay is not None:
                ps = p.spec.payload_stride
                self.host.populate_tensor(
                    [w for eid in host_items for w in self._payload_wids[eid]],
                    h_pay,
                    [s * ps + sub for s in range(len(host_items)) for sub in p.spec.sub_offsets],
                )
        return sc, host_bufs

    def _load_offloaded(self, plans: Sequence[_TierPlan]) -> _LoadedState:
        stride, num_tables = self._schema.record_stride, self._schema.num_offset_tables
        total_slots = sum(p.num_dev_slots for p in plans)
        total_pay = sum(p.num_dev_slots * p.spec.payload_stride for p in plans)
        multi_tier = len(plans) > 1

        with torch.inference_mode(False):
            dev_fixed_base = torch.empty(
                (total_slots * stride,) if multi_tier else (total_slots, stride),
                dtype=torch.uint8,
                device=self.device,
            )
            dev_2d = dev_fixed_base.view(total_slots, stride) if multi_tier else dev_fixed_base
            dev_pay = torch.empty((total_pay,), dtype=torch.uint8, device=self.device) if num_tables else None
            dev_offs: torch.Tensor | None = None
            if num_tables:
                h_offs = torch.empty((num_tables, total_slots), dtype=torch.int64)
                for p in plans:
                    for ls in range(p.num_dev_slots):
                        base = p.pay_base + ls * p.spec.payload_stride
                        for tbl, sub in enumerate(p.spec.sub_offsets):
                            h_offs[tbl, p.slot_base + ls] = base + sub
                dev_offs = h_offs.to(self.device)
            shared_map = torch.full((self._num_items,), -1, dtype=torch.int32, device=self.device)
            views = make_weight_views(dev_2d, self._schema, payload_arena=dev_pay, slot_offsets=dev_offs)

        res_fw, res_fo, res_pw, res_po = [], [], [], []
        host_bufs: list[torch.Tensor] = []
        tier_caches: list[SlotCache] = []
        for p in plans:
            res_items = p.spec.item_ids[: p.num_resident]
            for ls, eid in enumerate(res_items):
                res_fw.append(self._fixed_wids[eid])
                res_fo.append((p.slot_base + ls) * stride)
                if num_tables:
                    base = p.pay_base + ls * p.spec.payload_stride
                    for pwid, sub in zip(self._payload_wids[eid], p.spec.sub_offsets, strict=True):
                        res_pw.append(pwid)
                        res_po.append(base + sub)
            if p.num_host == 0:
                if res_items and self.device.type != "meta":
                    shared_map.index_copy_(
                        0,
                        torch.tensor(res_items, dtype=torch.int64, device=self.device),
                        torch.arange(p.slot_base, p.slot_base + len(res_items), dtype=torch.int32, device=self.device),
                    )
                continue
            host_items = p.spec.item_ids[p.num_resident :] if self._mode == "exclusive" else p.spec.item_ids
            sc, hbufs = self._build_offloaded_tier(
                p, dev_fixed_base, multi_tier, dev_pay, shared_map, res_items, host_items
            )
            tier_caches.append(sc)
            host_bufs.extend(hbufs)

        self._populate_device(dev_fixed_base, res_fw, res_fo)
        if dev_pay is not None:
            self._populate_device(dev_pay, res_pw, res_po)
        tc_tuple = tuple(tier_caches)
        actual_vram = allocated_device_bytes((dev_fixed_base, dev_pay, dev_offs, shared_map), tc_tuple)
        return _LoadedState(
            dev_fixed_base,
            dev_pay,
            dev_offs,
            shared_map,
            views,
            tuple(host_bufs),
            tc_tuple,
            actual_vram,
            sum(int(t.nbytes) for t in host_bufs),
        )

    def load(self, *, vram_bytes: int | None = None) -> Self:
        """Allocate and populate VRAM (and pinned host RAM if `vram_bytes` requires offloading)."""
        if self._closed:
            raise RuntimeError("WeightCache is closed; cannot call load().")
        budget = None if vram_bytes is None else require_nonneg_int(vram_bytes, "vram_bytes")
        plans: list[_TierPlan] | None = None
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
            plans, _ = _plan_offloaded_tiers(
                self._tiers,
                num_items=self._num_items,
                max_active=self._max_active,
                record_stride=self._schema.record_stride,
                num_tables=self._schema.num_offset_tables,
                mode=self._mode,
                vram_bytes=budget,
            )
        if self._state is not None:
            self.unload()
        self._state = self._load_all_vram() if plans is None else self._load_offloaded(plans)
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
        if not st.tier_caches:
            return identity_fetch(ids, self._num_items)
        out: torch.Tensor | None = None
        for tc in st.tier_caches:
            out = cache_fetch_(ids, tc, promote=promote, max_promote=mp, decay=dc, hysteresis=hy)
        assert out is not None
        return out

    def rebalance(self, *, max_swaps: int = 2, hysteresis: float | None = None) -> None:
        """Optional step/turn-boundary EWMA resident/host swap pass (no-op if all-VRAM)."""
        st = self._require_loaded("rebalance")
        swaps = require_nonneg_int(max_swaps, "max_swaps")
        hy = self._hysteresis if hysteresis is None else require_finite_float(hysteresis, "hysteresis", ge=0.0)
        if not st.tier_caches:
            return
        for tc in st.tier_caches:
            cache_rebalance_(tc, max_swaps=swaps, hysteresis=hy)

    def reset_scores(self) -> None:
        """Zero EWMA hotness scores between sessions while keeping current residency."""
        for tc in self._require_loaded("reset_scores").tier_caches:
            tc.reset_scores_()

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
