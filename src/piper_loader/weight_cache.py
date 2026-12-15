"""Read-only indexed weight bank backed by full VRAM or GPU-driven `SlotCache` (EWMA)."""

from __future__ import annotations

import itertools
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
from .checkpoint import CheckpointValue
from .host_store import HostStore, TicketRing, current_stream_handle, resolve_device, resolve_ticket_ring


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


@dataclass(slots=True)
class _LoadedState:
    dev_fixed: torch.Tensor
    dev_payloads: tuple[torch.Tensor, ...]
    dev_offsets: tuple[torch.Tensor, ...]
    slot_map: torch.Tensor
    views: Mapping[str, torch.Tensor]
    host_buffers: tuple[torch.Tensor, ...]
    slot_cache: SlotCache | None
    vram_bytes: int
    host_bytes: int


def _validate_pinned_items(pinned_items: Sequence[int] | None, num_items: int) -> tuple[int, ...]:
    if pinned_items is None:
        return ()
    if isinstance(pinned_items, (str, bytes)) or not isinstance(pinned_items, Sequence):
        raise TypeError(f"pinned_items must be a sequence of ints or None; got {type(pinned_items).__name__}.")
    seen: set[int] = set()
    for raw in pinned_items:
        idx = require_nonneg_int(raw, "pinned_items entry")
        if idx >= num_items:
            raise ValueError(f"pinned_items entry ({idx}) out of range [0, {num_items}).")
        if idx in seen:
            raise ValueError(f"Duplicate pinned_items entry: {idx}.")
        seen.add(idx)
    return tuple(sorted(seen))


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
        buckets: list[tuple[list[int], list[int], list[int]]] = []  # (ids, mins, maxs)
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
        offload_tiers = tuple(sorted(merged, key=lambda t: (t.total_payload_bytes, t.payload_strides, t.item_ids)))
    if not pinned_ids:
        return offload_tiers
    pinned_tuple = tuple(sorted(pinned_ids))
    pinned_bytes = sum(sum(validated[i].payload_strides) for i in pinned_tuple)
    # Place the single 0%-padded pinned tier last so host-tier lookup hits offloadable tiers first.
    return (*offload_tiers, _TierSpec(pinned_tuple, (), pinned=True, pinned_payload_bytes=pinned_bytes))


def _host_count(tier: _TierSpec, res: int, mode: CacheMode) -> int:
    if res >= tier.count:
        return 0
    return tier.count - res if mode == "exclusive" else tier.count


def _scratch_strides(
    tiers: Sequence[_TierSpec], host_counts: Sequence[int], num_tables: int
) -> tuple[int, ...]:
    if not num_tables:
        return ()
    return tuple(
        max((t.payload_strides[k] for t, hc in zip(tiers, host_counts, strict=True) if hc > 0), default=0)
        for k in range(num_tables)
    )


def _pack_tier_offsets(
    tiers: Sequence[_TierSpec],
    counts: Sequence[int],
    table_idx: int,
    *,
    item_payload_strides: Sequence[tuple[int, ...]] = (),
    tail_count: int = 0,
    tail_stride: int = 0,
) -> tuple[list[int], int]:
    strides: list[int] = []
    for tier, cnt in zip(tiers, counts, strict=True):
        if cnt <= 0:
            continue
        if tier.pinned:
            strides.extend(item_payload_strides[e][table_idx] for e in tier.item_ids[:cnt])
        else:
            strides.extend([tier.payload_strides[table_idx]] * cnt)
    strides.extend([tail_stride] * tail_count)
    offs = list(itertools.accumulate(strides, initial=0))
    return offs[:-1], offs[-1]


class WeightCache:
    """Read-only indexed weight bank backed by full VRAM or GPU-driven `SlotCache` (EWMA).

    Supports dense tensors, `FileSlice`s, `ConvRotInt8Tensor`, and uniform or mixed-bitrate
    `ConvRotTrellisTensor` weights wrapped zero-copy via `QuantizedWeight.from_storage()`.
    Mixed-bitrate experts share one multi-tier `SlotCache` with one `TieredSlab` per variable
    payload table (static `slot_offsets`, zero per-step offset syncs) and one shared scratch
    pool sized strictly from offloaded (`host_count > 0`) tiers. Optional `pinned_items` pack
    at 0% padding in a dedicated resident-only tier excluded from host RAM, scratch sizing,
    and eviction. Callers index `views` with GPU `int32` slot IDs returned by `fetch()` (decode)
    or `plan_waves()`/`stage_wave()`/`iter_waves()` (wave streaming for prefill or ping-pong
    overlapped decode/MTP).
    """

    def __init__(  # noqa: PLR0913 - mirrors SlotCache policy/budget configuration kwargs
        self,
        host: HostStore,
        items: Sequence[Mapping[str, CheckpointValue]],
        *,
        max_active: int = 8,
        device: torch.device | str = "cuda",
        tickets: TicketRing | None = None,
        mode: CacheMode = "exclusive",
        decay: float = 0.99,
        hysteresis: float = 1.05,
        max_promote: int = 2,
        tier_tolerance: float = 0.15,
        pinned_items: Sequence[int] | None = None,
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
        self._num_items = len(validated)
        self._item_payload_strides: tuple[tuple[int, ...], ...] = tuple(
            it.payload_strides for it in validated
        )
        self._max_active = min(require_pos_int(max_active, "max_active"), self._num_items)
        pinned_ids = _validate_pinned_items(pinned_items, self._num_items)
        self._tiers = _group_tiers(validated, tolerance=self._tier_tolerance, pinned_ids=pinned_ids)

        self._fixed_wids: list[int] = []
        self._payload_wids: list[list[int]] = []
        try:
            for item in validated:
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
            + sum(sum(strides) for strides in self._item_payload_strides)
            + schema.num_offset_tables * self._num_items * 8
            + self._num_items * 4
        )
        self._base_plan = self._compute_base_offload_plan()
        self._min_vram_bytes = (
            self._full_vram_bytes
            if sum(self._base_plan[1]) <= 0
            else min(self._offload_vram_bytes(*self._base_plan), self._full_vram_bytes)
        )

    def _offload_vram_bytes(self, res_counts: Sequence[int], host_counts: Sequence[int]) -> int:
        total_res = sum(res_counts)
        total_slots = total_res + self._max_active
        num_tables = self._schema.num_offset_tables
        total = total_slots * self._schema.record_stride
        total += slot_cache_dir_bytes(self._num_items, total_res, self._max_active, self._mode, "ewma")
        if num_tables:
            scr_strides = _scratch_strides(self._tiers, host_counts, num_tables)
            total += sum(
                t.pinned_payload_bytes if t.pinned else r * t.total_payload_bytes
                for r, t in zip(res_counts, self._tiers, strict=True)
            )
            total += self._max_active * sum(scr_strides)
            total += num_tables * total_slots * 8  # static per-table dev_offsets
            if len(self._tiers) > 1:
                total += num_tables * sum(host_counts) * 8  # per-table TieredSlab.host_offsets
        return total

    def _try_tier_update(
        self, res: list[int], host: list[int], idx: int, new_r: int, new_h: int, limit: int
    ) -> bool:
        if sum(host) - host[idx] + new_h <= 0:
            return False
        old_r, old_h = res[idx], host[idx]
        res[idx], host[idx] = new_r, new_h
        if self._offload_vram_bytes(res, host) <= limit:
            return True
        res[idx], host[idx] = old_r, old_h
        return False

    def _compute_base_offload_plan(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Find the lowest-VRAM offloaded baseline, pinning small oversized tiers when that shrinks scratch."""
        res = [t.count if t.pinned else 0 for t in self._tiers]
        host = [0 if t.pinned else t.count for t in self._tiers]
        if not self._schema.num_offset_tables or sum(host) <= 0 or len(self._tiers) <= 1:
            return tuple(res), tuple(host)
        best_vram = self._offload_vram_bytes(res, host)
        while True:
            best: tuple[int, int] | None = None
            for i, tier in enumerate(self._tiers):
                if host[i] == 0 or sum(host) - host[i] <= 0:
                    continue
                cand = self._offload_vram_bytes(
                    [*res[:i], tier.count, *res[i + 1 :]], [*host[:i], 0, *host[i + 1 :]]
                )
                if cand < (best_vram if best is None else best[0]):
                    best = (cand, i)
            if best is None:
                break
            best_vram, idx = best
            res[idx], host[idx] = self._tiers[idx].count, 0
        return tuple(res), tuple(host)

    def _plan_offloaded_tiers(self, vram_bytes: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        base_res, base_host = self._base_plan
        offloadable = [i for i, hc in enumerate(base_host) if hc > 0]
        total_offloadable = sum(self._tiers[i].count for i in offloadable)

        def _scaled(num: int) -> tuple[list[int], list[int]]:
            cand_res, cand_host = list(base_res), list(base_host)
            for i in offloadable:
                tier = self._tiers[i]
                r = (num * tier.count) // total_offloadable
                cand_res[i] = r
                cand_host[i] = _host_count(tier, r, self._mode)
            return cand_res, cand_host

        res, host = list(base_res), list(base_host)
        if total_offloadable > 1:
            # While num < total_offloadable, every offloadable tier keeps host_count > 0, so scratch
            # strides stay constant and VRAM is monotonically non-decreasing in num.
            lo, hi = 0, total_offloadable - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self._offload_vram_bytes(*_scaled(mid)) <= vram_bytes:
                    lo = mid
                else:
                    hi = mid - 1
            res, host = _scaled(lo)

        while True:
            candidates = sorted(
                (i for i, t in enumerate(self._tiers) if res[i] < t.count),
                key=lambda i: ((res[i] + 0.5) / self._tiers[i].count, -self._tiers[i].count, i),
            )
            progressed = False
            for i in candidates:
                tier = self._tiers[i]
                new_r = res[i] + 1
                new_h = _host_count(tier, new_r, self._mode)
                # Try +1 first; if that exceeds budget while hc > 0, try pinning the whole tier (hc -> 0).
                if self._try_tier_update(res, host, i, new_r, new_h, vram_bytes) or (
                    new_h > 0 and self._try_tier_update(res, host, i, tier.count, 0, vram_bytes)
                ):
                    progressed = True
                    break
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
                st.dev_fixed, self._schema, payload_arenas=st.dev_payloads, slot_offsets=st.dev_offsets
            )
        return st.views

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

    def _load_all_vram(self, *, cache_in_ram: bool) -> _LoadedState:
        stride, num_tables = self._schema.record_stride, self._schema.num_offset_tables
        table_plans = [
            list(itertools.accumulate((strides[k] for strides in self._item_payload_strides), initial=0))
            for k in range(num_tables)
        ]

        with torch.inference_mode(False):
            dev_fixed = torch.empty((self._num_items, stride), dtype=torch.uint8, device=self.device)
            dev_payloads = tuple(
                torch.empty((offs[-1],), dtype=torch.uint8, device=self.device) for offs in table_plans
            )
            dev_offsets = tuple(
                torch.tensor(offs[:-1], dtype=torch.int64, device=self.device) for offs in table_plans
            )
            slot_map = torch.arange(self._num_items, dtype=torch.int32, device=self.device)
            views = make_weight_views(
                dev_fixed, self._schema, payload_arenas=dev_payloads, slot_offsets=dev_offsets
            )

        self._populate_device(
            dev_fixed,
            self._fixed_wids,
            [i * stride for i in range(self._num_items)],
            cache_in_ram=cache_in_ram,
        )
        for k, dev_pay in enumerate(dev_payloads):
            self._populate_device(
                dev_pay,
                [self._payload_wids[e][k] for e in range(self._num_items)],
                table_plans[k][:-1],
                cache_in_ram=cache_in_ram,
            )
        actual_vram = allocated_device_bytes((dev_fixed, *dev_payloads, *dev_offsets, slot_map))
        return _LoadedState(dev_fixed, dev_payloads, dev_offsets, slot_map, views, (), None, actual_vram, 0)

    def _load_offloaded(
        self, res_counts: tuple[int, ...], host_counts: tuple[int, ...], *, cache_in_ram: bool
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

        scr_strides = _scratch_strides(self._tiers, host_counts, num_tables)
        dev_pay_plans = [
            _pack_tier_offsets(
                self._tiers,
                res_counts,
                k,
                item_payload_strides=self._item_payload_strides,
                tail_count=self._max_active,
                tail_stride=scr_strides[k],
            )
            for k in range(num_tables)
        ]
        host_pay_plans = [_pack_tier_offsets(self._tiers, host_counts, k) for k in range(num_tables)]

        with torch.inference_mode(False):
            dev_fixed = torch.empty((total_slots, stride), dtype=torch.uint8, device=self.device)
            h_fixed = alloc_host_slab((total_host, stride), self.device)
            host_bufs: list[torch.Tensor] = [h_fixed]
            slabs: list[TieredSlab] = [TieredSlab(host=h_fixed, device=dev_fixed)]

            dev_payloads_l: list[torch.Tensor] = []
            dev_offsets_l: list[torch.Tensor] = []
            for k in range(num_tables):
                dev_offs_k, total_dev_pay = dev_pay_plans[k]
                h_offs_k, total_host_pay = host_pay_plans[k]
                dev_pay = torch.empty((total_dev_pay,), dtype=torch.uint8, device=self.device)
                dev_off = torch.tensor(dev_offs_k, dtype=torch.int64, device=self.device)
                if multi_tier:
                    # Resident-only tiers (hc == 0) never enter host RAM or scratch; clamp their
                    # transfer byte size to scr_strides[k] so TieredSlab.resolved_slot_bytes
                    # matches the offloaded scratch stride without oversized copy tiles.
                    tier_bytes = tuple(
                        t.payload_strides[k] if hc > 0 else scr_strides[k]
                        for t, hc in zip(self._tiers, host_counts, strict=True)
                    )
                    h_pay = alloc_host_slab((total_host_pay,), self.device)
                    h_pay_offs = torch.tensor(h_offs_k, dtype=torch.int64, device=self.device)
                    pay_slab = TieredSlab(
                        host=h_pay,
                        device=dev_pay,
                        host_offsets=h_pay_offs,
                        device_offsets=dev_off,
                        tier_slot_bytes=tier_bytes,
                    )
                else:
                    h_pay = alloc_host_slab((total_host, scr_strides[k]), self.device)
                    pay_slab = TieredSlab(
                        host=h_pay, device=dev_pay, device_offsets=dev_off, slot_bytes=scr_strides[k]
                    )
                dev_payloads_l.append(dev_pay)
                dev_offsets_l.append(dev_off)
                slabs.append(pay_slab)
                host_bufs.append(h_pay)

            dev_payloads = tuple(dev_payloads_l)
            dev_offsets = tuple(dev_offsets_l)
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
            views = make_weight_views(
                dev_fixed, self._schema, payload_arenas=dev_payloads, slot_offsets=dev_offsets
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
        if self.device.type != "meta" and type(h_fixed) is torch.Tensor:
            self.host.read_cpu_region(
                [self._fixed_wids[e] for e in host_items], h_fixed, [h * stride for h in range(total_host)]
            )
            for k, h_pay in enumerate(host_bufs[1:]):
                self.host.read_cpu_region(
                    [self._payload_wids[e][k] for e in host_items], h_pay, host_pay_plans[k][0]
                )

        if (
            self.device.type == "cuda"
            and not res_items
            and type(dev_fixed) is torch.Tensor
            and torch.cuda.is_available()
        ):
            with torch.cuda.device(self.device):
                torch.cuda.current_stream(self.device).synchronize()
        actual_vram = allocated_device_bytes((dev_fixed, *dev_payloads, *dev_offsets), (sc,))
        return _LoadedState(
            dev_fixed,
            dev_payloads,
            dev_offsets,
            sc.item_to_slot,
            views,
            tuple(host_bufs),
            sc,
            actual_vram,
            sum(int(t.nbytes) for t in host_bufs),
        )

    def load(self, *, vram_bytes: int | None = None, cache_in_ram: bool = True) -> Self:
        """Allocate and populate VRAM (and pinned host RAM if `vram_bytes` requires offloading).

        When `cache_in_ram=True`, GPU-resident weights populated via `HostStore` are cached in
        `HostStore` pinned/pageable RAM so `unload()`/`load()` reloads without re-reading from disk
        and shares RAM LRU eviction with `ModelLoader`. Applies only to GPU transfers (`device`
        on CUDA/ROCm), not CPU caches or offloaded host slabs.
        """
        if self._closed:
            raise RuntimeError("WeightCache is closed; cannot call load().")
        require_bool(cache_in_ram, "cache_in_ram")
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
        self._state = (
            self._load_all_vram(cache_in_ram=cache_in_ram)
            if plan is None
            else self._load_offloaded(*plan, cache_in_ram=cache_in_ram)
        )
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
        mp = self._max_promote if max_promote is None else max_promote
        dc = self._decay if decay is None else decay
        hy = self._hysteresis if hysteresis is None else hysteresis
        if st.slot_cache is not None:
            return cache_fetch_(ids, st.slot_cache, promote=promote, max_promote=mp, decay=dc, hysteresis=hy)
        validate_id_tensor(ids, self.device, "ids")
        require_bool(promote, "promote")
        require_nonneg_int(mp, "max_promote")
        require_finite_float(dc, "decay", gt=0.0, le=1.0)
        require_finite_float(hy, "hysteresis", ge=0.0)
        return identity_fetch(ids, self._num_items)

    def plan_waves(
        self,
        ids: torch.Tensor,
        *,
        update_stats: bool = True,
        decay: float | None = None,
    ) -> WavePlan | None:
        """Plan active offloaded misses on GPU for wave streaming (`None` if all-VRAM)."""
        st = self._require_loaded("plan_waves")
        dc = self._decay if decay is None else decay
        if st.slot_cache is not None:
            return cache_plan_waves_(ids, st.slot_cache, update_stats=update_stats, decay=dc)
        validate_id_tensor(ids, self.device, "ids")
        require_bool(update_stats, "update_stats")
        require_finite_float(dc, "decay", gt=0.0, le=1.0)
        return None

    def stage_wave(
        self,
        plan: WavePlan,
        wave: int,
        *,
        out: torch.Tensor | None = None,
        double_buffer: bool = False,
    ) -> torch.Tensor:
        """Stage one wave of `plan` 1-way into transient scratch and return a wave-only `slot_map`.

        Pass ``double_buffer=True`` (requires even ``max_active >= 2``) to alternate ping-pong
        scratch halves ``[0..H)`` and ``[H..2H)`` (``H = max_active // 2``) so compute on wave
        ``w - 1`` overlaps with staging wave ``w`` on a separate copy stream using two alternating
        ``out`` buffers (``wave_maps[w & 1]``). Because wave scratch is transient and never writes
        new entries into ``slot_map``, calling ``clear_scratch()`` once when transitioning from
        ``fetch()`` lets Wave 0 (compute stream) overlap safely with staging wave ``0`` (copy
        stream), waiting on the prior compute wave before reusing the same half on wave ``w + 2``.
        Waves past ``plan.num_misses`` are zero-copy GPU no-ops (all ``-1``) for sync-free
        fixed-wave CUDA/HIP Graphs.
        """
        st = self._require_loaded("stage_wave")
        if st.slot_cache is None:
            raise RuntimeError("WeightCache is all-VRAM; stage_wave() requires an offloaded cache.")
        return cache_stage_wave_(plan, st.slot_cache, wave, out=out, double_buffer=double_buffer)

    def iter_waves(
        self,
        ids: torch.Tensor,
        *,
        update_stats: bool = True,
        decay: float | None = None,
        wave_buf: torch.Tensor | None = None,
        double_buffer: bool = False,
    ) -> Iterator[tuple[torch.Tensor, bool]]:
        """Yield ``(slot_map, accumulate)`` pairs for Wave 0 (resident) + Waves 1..W (offloaded).

        Syncs once after Wave 0 to read ``num_misses``. Pass ``double_buffer=True`` (requires even
        ``max_active >= 2`` when offloaded) to stage ``max_active // 2`` misses per wave across
        alternating scratch halves. For zero-sync ``torch.compile``, CUDA/HIP Graph capture, or
        2-stream compute/H2D overlap, use ``plan_waves()`` + ``stage_wave(..., double_buffer=True)``
        directly.
        """
        st = self._require_loaded("iter_waves")
        require_bool(double_buffer, "double_buffer")
        if double_buffer and st.slot_cache is not None:
            num_scratch = st.slot_cache.num_scratch
            if num_scratch < 2 or num_scratch % 2 != 0:
                raise ValueError(
                    f"iter_waves() with double_buffer=True requires even max_active >= 2; got {num_scratch}."
                )
        plan = self.plan_waves(ids, update_stats=update_stats, decay=decay)
        yield st.slot_map, False
        if plan is None or st.slot_cache is None:
            return
        num_misses = int(plan.num_misses.item())
        if num_misses <= 0:
            return
        bufs: tuple[torch.Tensor, ...] = (
            (wave_buf,)
            if wave_buf is not None
            else (
                (torch.empty_like(st.slot_map), torch.empty_like(st.slot_map))
                if double_buffer
                else (torch.empty_like(st.slot_map),)
            )
        )
        wave_slots = st.slot_cache.num_scratch // 2 if double_buffer else st.slot_cache.num_scratch
        num_waves = (num_misses + wave_slots - 1) // wave_slots
        for w in range(num_waves):
            yield self.stage_wave(plan, w, out=bufs[w % len(bufs)], double_buffer=double_buffer), True

    def rebalance(self, *, max_swaps: int = 2, hysteresis: float | None = None) -> None:
        """Optional step/turn-boundary EWMA resident/host swap pass (no-op if all-VRAM)."""
        st = self._require_loaded("rebalance")
        hy = self._hysteresis if hysteresis is None else hysteresis
        if st.slot_cache is not None:
            cache_rebalance_(st.slot_cache, max_swaps=max_swaps, hysteresis=hy)
            return
        require_nonneg_int(max_swaps, "max_swaps")
        require_finite_float(hy, "hysteresis", ge=0.0)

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
