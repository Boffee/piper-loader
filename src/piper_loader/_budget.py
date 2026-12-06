"""Internal slab-pool auto-bucketing and dense-first single-budget coordination for `ModelLoader`."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from .checkpoint import FileSlice, QuantizedSpec, SafetensorsIndex
from .host_store import HostStore, TicketRing
from .slab_pool import (
    FieldSpec,
    SlabFieldSource,
    SlabPool,
    SlabViews,
    SlabWave,
    SlotSchema,
    _QuantizedProjectionLayout,
)


@dataclass(frozen=True, slots=True)
class RebalanceResult:
    """Summary of one turn-pause :meth:`ModelLoader.rebalance` pass."""

    pages_flipped: int
    pools_reloaded: bool


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0; got {value}.")
    return value


def _require_ratio(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float; got {type(value).__name__}.")
    ratio = float(value)
    if not math.isfinite(ratio) or ratio < 1.0:
        raise ValueError(f"{name} must be finite and >= 1.0; got {value!r}.")
    return ratio


def _schema_compat_key(schema: SlotSchema) -> tuple[object, ...]:
    """Structural key grouping schemas that can safely share one :class:`SlabPool`.

    Mixed-bpw quantized layers with variable storage slots (e.g. 2.0/4.0/6.0-bpw
    Trellis with identical matrix shapes) yield the exact same key and share one
    paged-arena `SlabPool` automatically.
    """
    entries_key: list[object] = []
    for entry in schema._entries:
        if isinstance(entry, FieldSpec):
            entries_key.append(
                ("plain", entry.name, entry.dtype, entry.shape, entry.variable_bytes, entry.nbytes)
            )
        else:
            assert isinstance(entry, _QuantizedProjectionLayout)
            fixed = tuple((sn, fs.dtype, fs.shape, fs.nbytes) for sn, fs in entry.fixed_slot_fields)
            meta = tuple(sorted((k, repr(v)) for k, v in entry.metadata.items()))
            entries_key.append(("quant", entry.name, entry.wrapper_type, fixed, entry.variable_slots, meta))
    return (schema.record_stride, schema.num_offset_tables, tuple(entries_key))


def _resolve_slab_source(
    val: object,
    weights: Mapping[str, Any] | SafetensorsIndex,
    excluded_keys: set[str],
    *,
    label: str,
) -> SlabFieldSource:
    if isinstance(val, str):
        if val not in weights:
            raise KeyError(f"{label} references missing checkpoint key {val!r}.")
        excluded_keys.add(val)
        val = weights[val]
    if val is None:
        raise ValueError(f"{label} cannot be None; slab pools require concrete weights.")
    if isinstance(val, (FileSlice, QuantizedSpec, torch.Tensor)):
        return val
    raise TypeError(
        f"{label} expected FileSlice, Tensor, QuantizedSpec, QuantizedWeight, or key str; "
        f"got {type(val).__name__}."
    )


def _validate_slab_paths(slab_paths: Sequence[str]) -> list[str]:
    norm_paths: list[str] = []
    seen_paths: set[str] = set()
    for raw in slab_paths:
        if not isinstance(raw, str) or not raw or raw.endswith("."):
            raise ValueError(
                f"slab_paths entries must be non-empty key prefixes without trailing '.'; got {raw!r}."
            )
        if raw in seen_paths:
            raise ValueError(f"Duplicate slab_paths entry {raw!r}.")
        seen_paths.add(raw)
        norm_paths.append(raw)
    for a in norm_paths:
        for b in norm_paths:
            if a != b and b.startswith(a + "."):
                raise ValueError(f"Overlapping slab_paths prefixes: {a!r} and {b!r}.")
    return norm_paths


def _extract_path_groups(
    slab_paths: Sequence[str],
    weights: Mapping[str, Any] | SafetensorsIndex,
    excluded_keys: set[str],
) -> list[tuple[Hashable, list[dict[str, SlabFieldSource]]]]:
    if not slab_paths:
        return []
    norm_paths = _validate_slab_paths(slab_paths)

    # Single O(K) pass over checkpoint keys matching `<prefix>.<expert_idx>.<proj_name>`.
    by_prefix: dict[str, dict[int, dict[str, SlabFieldSource]]] = {p: {} for p in norm_paths}
    prefix_dots = tuple((p, p + ".") for p in norm_paths)
    for key in weights:
        for p, pdot in prefix_dots:
            if not key.startswith(pdot):
                continue
            rest = key[len(pdot) :]
            idx_str, sep, proj = rest.partition(".")
            if not sep or not proj or not idx_str.isascii() or not idx_str.isdigit():
                raise ValueError(
                    f"Key {key!r} under slab path {p!r} must match '<prefix>.<expert_idx>.<proj>'."
                )
            eid = int(idx_str)
            src = _resolve_slab_source(key, weights, excluded_keys, label=f"slab_paths[{p!r}][{eid}][{proj!r}]")
            by_prefix[p].setdefault(eid, {})[proj] = src
            break

    groups: list[tuple[Hashable, list[dict[str, SlabFieldSource]]]] = []
    for p in norm_paths:
        experts_map = by_prefix[p]
        if not experts_map:
            raise ValueError(f"slab_paths prefix {p!r} matched no keys in weights.")
        expected = list(range(len(experts_map)))
        actual = sorted(experts_map)
        if actual != expected:
            raise ValueError(
                f"slab_paths prefix {p!r} must have contiguous expert indices 0..{len(experts_map) - 1}; got {actual}."
            )
        groups.append((p, [experts_map[i] for i in expected]))
    return groups


def _extract_explicit_groups(
    slab_groups: Mapping[Hashable, Sequence[Mapping[str, SlabFieldSource | str]]] | None,
    weights: Mapping[str, Any] | SafetensorsIndex,
    excluded_keys: set[str],
    seen_group_ids: set[Hashable],
) -> list[tuple[Hashable, list[dict[str, SlabFieldSource]]]]:
    if not slab_groups:
        return []
    groups: list[tuple[Hashable, list[dict[str, SlabFieldSource]]]] = []
    for gid, items in slab_groups.items():
        if gid in seen_group_ids:
            raise ValueError(f"Duplicate slab group id {gid!r} across slab_paths and slab_groups.")
        seen_group_ids.add(gid)
        if not items:
            raise ValueError(f"Slab group {gid!r} must contain at least one item.")
        resolved: list[dict[str, SlabFieldSource]] = []
        for idx, imap in enumerate(items):
            if not imap:
                raise ValueError(f"Slab group {gid!r} item {idx} mapping must be non-empty.")
            resolved.append(
                {
                    proj: _resolve_slab_source(
                        val, weights, excluded_keys, label=f"slab_groups[{gid!r}][{idx}][{proj!r}]"
                    )
                    for proj, val in imap.items()
                }
            )
        groups.append((gid, resolved))
    return groups


def distribute_pool_budgets(
    rem_budget: int,
    floors: Sequence[int],
    fulls: Sequence[int],
) -> list[int | None]:
    """Water-fill `rem_budget` across pools proportionally to `(full - floor)`.

    Returns `None` for any pool that reaches its `AllVram` footprint (`full`).
    """
    n = len(floors)
    if n == 0:
        return []
    if rem_budget >= sum(fulls):
        return [None] * n
    extra = max(0, rem_budget - sum(floors))
    needs = [max(0, f - fl) for fl, f in zip(floors, fulls, strict=True)]
    alloc = [0] * n
    active = [i for i in range(n) if needs[i] > 0]
    while extra > 0 and active:
        total_need = sum(needs[i] - alloc[i] for i in active)
        if total_need <= 0:
            break
        if extra >= total_need:
            for i in active:
                alloc[i] = needs[i]
            extra -= total_need
            break
        progressed = 0
        next_active: list[int] = []
        for i in active:
            rem_i = needs[i] - alloc[i]
            share = min(rem_i, (extra * rem_i) // total_need)
            alloc[i] += share
            progressed += share
            if alloc[i] < needs[i]:
                next_active.append(i)
        extra -= progressed
        if progressed == 0:
            # Distribute leftover single bytes deterministically without exceeding `needs`.
            for i in next_active:
                if extra == 0:
                    break
                alloc[i] += 1
                extra -= 1
            break
        active = next_active
    return [
        None if floors[i] + alloc[i] >= fulls[i] else floors[i] + alloc[i]
        for i in range(n)
    ]


class _SlabManager:
    """Owns auto-bucketed `SlabPool`s and single-budget / rebalance coordination for `ModelLoader`."""

    def __init__(
        self,
        *,
        host: HostStore,
        device: torch.device,
        tickets: TicketRing,
        weights: Mapping[str, Any] | SafetensorsIndex,
        slab_paths: Sequence[str],
        slab_groups: Mapping[Hashable, Sequence[Mapping[str, SlabFieldSource | str]]] | None,
        scratch_slots: int,
    ) -> None:
        self._scratch_slots = _require_nonneg_int(scratch_slots, "slab_scratch_slots")
        excluded: set[str] = set()
        groups = _extract_path_groups(slab_paths, weights, excluded)
        seen_ids: set[Hashable] = {gid for gid, _ in groups}
        groups.extend(_extract_explicit_groups(slab_groups, weights, excluded, seen_ids))
        self.excluded_keys: frozenset[str] = frozenset(excluded)

        pools: list[SlabPool] = []
        by_schema_key: dict[tuple[object, ...], SlabPool] = {}
        group_to_pool: dict[Hashable, SlabPool] = {}
        for gid, items in groups:
            schema = SlotSchema.from_items(items)
            skey = _schema_compat_key(schema)
            pool = by_schema_key.get(skey)
            if pool is None:
                pool = SlabPool(host, schema, device=device, tickets=tickets)
                by_schema_key[skey] = pool
                pools.append(pool)
            pool.register_group(gid, items)
            group_to_pool[gid] = pool

        self.pools: tuple[SlabPool, ...] = tuple(pools)
        self.group_to_pool: Mapping[Hashable, SlabPool] = MappingProxyType(group_to_pool)
        self._floors: tuple[int, ...] = tuple(
            p.min_vram_bytes(scratch_slots=self._scratch_slots) for p in self.pools
        )
        self._fulls: tuple[int, ...] = tuple(
            p.full_vram_bytes(scratch_slots=self._scratch_slots) for p in self.pools
        )
        # Tracks each pool's current target mode (`None`=AllVram, `0`=ZeroVram, `int`=budget).
        self._last_targets: list[int | None] = [None] * len(self.pools)
        self._pool_budget: int | None = None
        self._wave_lock = threading.Lock()
        self._active_wave_contexts = 0

    @property
    def has_pools(self) -> bool:
        return bool(self.pools)

    @property
    def min_vram_bytes(self) -> int:
        return sum(self._floors)

    @property
    def full_vram_bytes(self) -> int:
        return sum(self._fulls)

    @property
    def vram_bytes(self) -> int:
        return sum(p.vram_bytes for p in self.pools)

    def require_idle(self, op: str) -> None:
        with self._wave_lock:
            active_waves = self._active_wave_contexts > 0
        if active_waves or any(not p.is_idle for p in self.pools):
            raise RuntimeError(
                f"Cannot call ModelLoader.{op}() while a slab views(), wave, or mutation is active."
            )

    def target_budgets(self, pool_budget: int | None) -> list[int | None]:
        if not self.pools:
            return []
        if pool_budget is None:
            return [None] * len(self.pools)
        if pool_budget == 0:
            return [
                None if full <= floor else 0
                for floor, full in zip(self._floors, self._fulls, strict=True)
            ]
        return distribute_pool_budgets(pool_budget, self._floors, self._fulls)

    def load_all(self, pool_budget: int | None) -> None:
        if not self.pools:
            return
        self._pool_budget = pool_budget
        targets = self.target_budgets(pool_budget)
        self.unload_all()
        carry = 0
        for i, (pool, target) in enumerate(zip(self.pools, targets, strict=True)):
            if target is None:
                pool.load(max_slots=None, scratch_slots=self._scratch_slots)
            elif target == 0:
                pool.load(max_slots=0, scratch_slots=self._scratch_slots)
            else:
                eff = min(self._fulls[i], target + carry)
                if eff >= self._fulls[i]:
                    pool.load(max_slots=None, scratch_slots=self._scratch_slots)
                    carry = max(0, (target + carry) - pool.vram_bytes)
                else:
                    pool.load(vram_budget=eff, scratch_slots=self._scratch_slots)
                    carry = max(0, eff - pool.vram_bytes)
            self._last_targets[i] = target

    def resize_if_needed(self, pool_budget: int | None) -> None:
        if not self.pools:
            return
        targets = self.target_budgets(pool_budget)
        if all(p.is_loaded for p in self.pools) and targets == self._last_targets:
            self._pool_budget = pool_budget
            return
        self.load_all(pool_budget)

    def unload_all(self) -> None:
        for p in self.pools:
            if p.is_loaded or bool(p.stats()["poisoned"]):
                p.unload()

    def promote(self, *, max_promotions: int) -> int:
        return sum(p.promote(max_promotions=max_promotions) for p in self.pools)

    @contextlib.contextmanager
    def views(self, groups: Sequence[Hashable] | None = None) -> Iterator[Mapping[Hashable, SlabViews]]:
        if not self.pools:
            yield MappingProxyType({})
            return
        if groups is None:
            target_groups = list(self.group_to_pool.keys())
        else:
            target_groups = list(dict.fromkeys(groups))
            for g in target_groups:
                if g not in self.group_to_pool:
                    raise KeyError(g)
        by_pool: dict[int, tuple[SlabPool, list[Hashable]]] = {}
        for g in target_groups:
            p = self.group_to_pool[g]
            by_pool.setdefault(id(p), (p, []))[1].append(g)

        with contextlib.ExitStack() as stack:
            out: dict[Hashable, SlabViews] = {}
            for p, p_groups in by_pool.values():
                sv = stack.enter_context(p.views(p_groups))
                for g in p_groups:
                    out[g] = sv
            yield MappingProxyType(out)

    @contextlib.contextmanager
    def waves(
        self, group_id: Hashable, item_ids: Sequence[int] | torch.Tensor
    ) -> Iterator[Iterator[SlabWave]]:
        pool = self.group_to_pool[group_id]
        with self._wave_lock:
            self._active_wave_contexts += 1
        try:
            with pool.waves(group_id, item_ids) as ws:
                yield ws
        finally:
            with self._wave_lock:
                self._active_wave_contexts -= 1

    def rebalance(
        self,
        *,
        max_pages: int = 4,
        min_gain_ratio: float = 1.25,
        cross_pool_min_gain_ratio: float = 1.5,
        cross_pool_step_bytes: int | None = None,
        allow_cross_pool: bool = True,
    ) -> RebalanceResult:
        pages = _require_nonneg_int(max_pages, "max_pages")
        ratio = _require_ratio(min_gain_ratio, "min_gain_ratio")
        xp_ratio = _require_ratio(cross_pool_min_gain_ratio, "cross_pool_min_gain_ratio")
        if cross_pool_step_bytes is not None:
            step_b = _require_nonneg_int(cross_pool_step_bytes, "cross_pool_step_bytes")
            if step_b == 0:
                raise ValueError("cross_pool_step_bytes must be > 0 or None.")
        else:
            step_b = None

        pages_flipped = sum(p.rebalance(max_pages=pages, min_gain_ratio=ratio) for p in self.pools)
        if not allow_cross_pool or len(self.pools) < 2:
            return RebalanceResult(pages_flipped=pages_flipped, pools_reloaded=False)

        reloaded = self._try_cross_pool_shift(xp_ratio, step_b)
        return RebalanceResult(pages_flipped=pages_flipped, pools_reloaded=reloaded)

    def _try_cross_pool_shift(self, xp_ratio: float, step_bytes: int | None) -> bool:
        # Never reload a pool with active `pin()`s (unload clears pins).
        gains = [
            (p.marginal_gain_per_mb(), i)
            for i, p in enumerate(self.pools)
            if not p.is_all_vram
            and self._fulls[i] > p.vram_bytes
            and int(p.stats()["pinned_slots"]) == 0
        ]
        gains = [(g, i) for g, i in gains if g > 0.0]
        if not gains:
            return False
        best_gain, r_idx = max(gains, key=lambda x: (x[0], -x[1]))

        losses = [
            (p.marginal_loss_per_mb(), i)
            for i, p in enumerate(self.pools)
            if i != r_idx
            and p.vram_bytes > self._floors[i]
            and int(p.stats()["pinned_slots"]) == 0
        ]
        losses = [(lo, i) for lo, i in losses if math.isfinite(lo)]
        if not losses:
            return False
        best_loss, d_idx = min(losses, key=lambda x: (x[0], x[1]))
        if best_gain <= xp_ratio * best_loss:
            return False

        donor, receiver = self.pools[d_idx], self.pools[r_idx]
        donor_surplus = donor.vram_bytes - self._floors[d_idx]
        slack = 0 if self._pool_budget is None else max(0, self._pool_budget - self.vram_bytes)
        receiver_need = self._fulls[r_idx] - receiver.vram_bytes
        if donor_surplus <= 0 or receiver_need <= 0:
            return False

        d_unit = max(
            int(donor.stats()["page_bytes"])
            + 4 * (donor.record_stride + donor.schema.extra_vram_bytes_per_slot),
            donor.record_stride,
        )
        r_unit = max(
            int(receiver.stats()["page_bytes"])
            + 4 * (receiver.record_stride + receiver.schema.extra_vram_bytes_per_slot),
            receiver.record_stride,
        )
        raw_delta = max(d_unit, r_unit, donor_surplus // 4) if step_bytes is None else step_bytes
        take_from_donor = min(donor_surplus, raw_delta, receiver_need)
        add_to_receiver = min(receiver_need, take_from_donor + slack)
        new_d_budget = donor.vram_bytes - take_from_donor
        new_r_budget = receiver.vram_bytes + add_to_receiver

        # Verify receiver actually gains VRAM capacity before triggering a reload.
        if new_r_budget < self._fulls[r_idx]:
            r_plan = receiver._raw.plan(None, new_r_budget, self._scratch_slots)
            grew = (
                int(r_plan["vram_payload_bytes"]) > int(receiver.stats()["vram_payload_bytes"])
                if receiver.schema.has_variable_arena
                else int(r_plan["vram_slots"]) > receiver.max_slots
            )
            if not grew:
                return False

        # Unload both first -> zero 2x VRAM spike.
        donor.unload()
        receiver.unload()
        try:
            if new_d_budget <= self._floors[d_idx]:
                donor.load(max_slots=0, scratch_slots=self._scratch_slots)
                self._last_targets[d_idx] = 0
            else:
                donor.load(vram_budget=new_d_budget, scratch_slots=self._scratch_slots)
                self._last_targets[d_idx] = new_d_budget
            if new_r_budget >= self._fulls[r_idx]:
                receiver.load(max_slots=None, scratch_slots=self._scratch_slots)
                self._last_targets[r_idx] = None
            else:
                receiver.load(vram_budget=new_r_budget, scratch_slots=self._scratch_slots)
                self._last_targets[r_idx] = new_r_budget
        except BaseException:
            donor.unload()
            receiver.unload()
            raise
        return True
