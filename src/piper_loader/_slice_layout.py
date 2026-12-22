"""Slice layout inference, quantized column alignment, tier grouping, and VRAM budget math."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch
from piper_kernels.cache import slot_directory_storage_specs
from piper_kernels.weights import QuantizedWeight

from ._packing import (
    FIELD_ALIGN,
    PackedField,
    ParamTarget,
    align_up,
    make_strided_view,
    require_nonneg_int,
)
from .checkpoint import (
    CheckpointValue,
    FileTensor,
    QuantizedWeightSpec,
    WeightSource,
    _read_bounded_cpu_slot,
)

DEFAULT_TIER_TOLERANCE = 0.15

SliceTarget = tuple[str, tuple[ParamTarget, ...], tuple[int, ...], torch.dtype]
SliceEntry = tuple[str, str, tuple[str, ...], tuple[ParamTarget, ...], torch.Tensor, CheckpointValue | None]


def _slot_directory_dir_bytes(
    num_items: int,
    num_resident: int,
    num_scratch: int,
    *,
    has_item_tier: bool = False,
    num_tiers: int = 1,
) -> int:
    specs = slot_directory_storage_specs(
        num_items=num_items, num_resident=num_resident, num_scratch=num_scratch, policy="ewma"
    )
    base = sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs.tensors.values())
    tier_bytes = (num_items * 4 if has_item_tier else 0) + (8 * num_tiers if num_tiers > 1 else 0)
    return base + tier_bytes


@dataclass(frozen=True)
class _QuantizedProjectionLayout:
    """Packed metadata + optional variable-byte arena layout for one `QuantizedWeight` field."""

    name: str
    weight_type: type[QuantizedWeight]
    metadata: Mapping[str, object]
    fixed_slot_fields: tuple[tuple[str, PackedField], ...]
    variable_slots: tuple[tuple[str, str, int], ...]  # (payload_slot, offset_slot, table_idx)


@dataclass(frozen=True)
class SliceLayout:
    """Inferred packed layout across plain and `QuantizedWeight` fields for an `offload_slices` loader."""

    entries: tuple[PackedField | _QuantizedProjectionLayout, ...]
    record_stride_bytes: int
    num_offset_tables: int


@dataclass(frozen=True)
class ValidatedSliceItem:
    """Validated packed fixed fields and per-table variable payload fields for one item."""

    fixed_fields: tuple[tuple[int, WeightSource], ...]
    payload_sources: tuple[WeightSource, ...]
    payload_stride_bytes: tuple[int, ...]


@dataclass(frozen=True)
class _TierSpec:
    item_ids: tuple[int, ...]
    payload_stride_bytes: tuple[int, ...]
    always_resident: bool = False
    resident_payload_bytes: int = 0

    @property
    def count(self) -> int:
        return len(self.item_ids)

    @property
    def total_payload_bytes(self) -> int:
        return sum(self.payload_stride_bytes)


@dataclass(frozen=True)
class SliceModuleSpan:
    item_offset: int
    item_count: int
    offloadable_count: int
    aliases: tuple[tuple[str, str], ...] = ()  # (alias_rel_name, canonical_rel_name)


@dataclass(frozen=True)
class SliceBudgetConfig:
    """Immutable sizing parameters and precomputed residency bounds for a `SliceLoader`."""

    num_items: int
    layout: SliceLayout
    tiers: tuple[_TierSpec, ...]
    max_active: int
    max_ctrl_items: int
    mailbox_ctrl_bytes: int
    dir_slot_bytes: int
    full_vram_bytes: int
    base_tier_num_resident: tuple[int, ...]
    min_vram_bytes: int

    @property
    def has_item_tier(self) -> bool:
        return len(self.tiers) > 1 or any(t.always_resident for t in self.tiers)

    @property
    def has_copy_mailbox(self) -> bool:
        return self.max_active >= 2 and self.max_active % 2 == 0

    @property
    def rebalanceable_tier_indices(self) -> tuple[int, ...]:
        return tuple(
            i
            for i, t in enumerate(self.tiers)
            if not t.always_resident and self.base_tier_num_resident[i] < t.count
        )


def _require_plain(value: object, label: str) -> WeightSource:
    if isinstance(value, FileTensor) or (
        isinstance(value, torch.Tensor) and not isinstance(value, QuantizedWeight)
    ):
        return value
    raise TypeError(f"{label} expected Tensor or FileTensor; got {type(value).__name__}.")


def _normalize_quantized(value: object, label: str) -> QuantizedWeightSpec:
    if isinstance(value, QuantizedWeight):
        return QuantizedWeightSpec.from_weight(value)
    if not isinstance(value, QuantizedWeightSpec):
        raise TypeError(f"{label} expected QuantizedWeightSpec or QuantizedWeight; got {type(value).__name__}.")
    if value.needs_transcode:
        raise ValueError(
            f"{label} specifies active_type={value.resolved_active_type.__name__} != "
            f"weight_type={value.weight_type.__name__}; offload_slices wraps weights zero-copy."
        )
    return value


def _infer_plain_field(name: str, sources: Sequence[WeightSource], offset: int) -> PackedField:
    dt0, sh0 = sources[0].dtype, tuple(sources[0].shape)
    max_len = sh0[0] if len(sh0) == 1 else 0
    same = True
    for idx, src in enumerate(sources[1:], start=1):
        dt, sh = src.dtype, tuple(src.shape)
        if dt is not dt0:
            raise ValueError(f"Item {idx} field {name!r} dtype {dt} != item 0 dtype {dt0}.")
        if sh != sh0:
            same = False
            if dt0 is not torch.uint8 or len(sh0) != 1 or len(sh) != 1 or sh[0] <= 0:
                raise ValueError(
                    f"Field {name!r} has inconsistent shapes (first={sh0}, dtype={dt0}); "
                    "only 1-D uint8 fields may vary in byte length."
                )
            max_len = max(max_len, sh[0])
    shape = sh0 if same else (max_len,)
    if any(d <= 0 for d in shape):
        raise ValueError(f"Field {name!r} shape dims must be > 0; got {shape}.")
    return PackedField(name, dt0, shape, math.prod(shape) * dt0.itemsize, offset)


def _wrap_quantized_slab(
    slab_u8: torch.Tensor,
    proj: _QuantizedProjectionLayout,
    *,
    payload_arenas: Sequence[torch.Tensor] = (),
    slot_offsets: Sequence[torch.Tensor] = (),
) -> QuantizedWeight:
    tensors: dict[str, torch.Tensor] = {
        sn: make_strided_view(slab_u8, fspec) for sn, fspec in proj.fixed_slot_fields
    }
    if proj.variable_slots:
        if not payload_arenas or not slot_offsets:
            raise ValueError(f"Projection {proj.name!r} requires payload_arenas and slot_offsets.")
        for payload_slot, offset_slot, table_idx in proj.variable_slots:
            tensors[payload_slot] = payload_arenas[table_idx]
            tensors[offset_slot] = slot_offsets[table_idx]
    return proj.weight_type.from_storage(tensors, proj.metadata)


def make_weight_views(
    slab_u8: torch.Tensor,
    layout: SliceLayout,
    *,
    payload_arenas: Sequence[torch.Tensor] = (),
    slot_offsets: Sequence[torch.Tensor] = (),
) -> Mapping[str, torch.Tensor]:
    return MappingProxyType(
        {
            e.name: (
                make_strided_view(slab_u8, e)
                if isinstance(e, PackedField)
                else _wrap_quantized_slab(
                    slab_u8, e, payload_arenas=payload_arenas, slot_offsets=slot_offsets
                )
            )
            for e in layout.entries
        }
    )


def _validate_quantized_column_items(
    name: str,
    wtype: type[QuantizedWeight],
    meta: dict[str, object],
    specs: Sequence[QuantizedWeightSpec],
    fixed_fields: Sequence[tuple[str, PackedField]],
    var_slots: Sequence[tuple[str, str, int]],
) -> None:
    cpu_names = tuple(wtype.cpu_validated_slots)
    if not (var_slots or cpu_names):
        return
    with torch.inference_mode(False):
        fixed_meta = {
            sn: torch.empty(fs.shape, dtype=fs.dtype, device="meta") for sn, fs in fixed_fields
        }
    shells: dict[tuple[int, ...], QuantizedWeight] = {}
    for sp in specs:
        vlens = tuple(sp.storage[ps].nbytes for ps, _, _ in var_slots)
        shell = shells.get(vlens)
        if shell is None:
            with torch.inference_mode(False):
                mt = dict(fixed_meta)
                for (ps, _, _), vl in zip(var_slots, vlens, strict=True):
                    mt[ps] = torch.empty((vl,), dtype=torch.uint8, device="meta")
                shell = wtype.from_storage(mt, meta)
            shells[vlens] = shell
        if cpu_names:
            cpu_slots = {
                sn: _read_bounded_cpu_slot(
                    sp.storage[sn], f"{name}.{sn}", require_frozen_cpu=True
                )
                for sn in cpu_names
                if sn in sp.storage
            }
            if cpu_slots:
                shell.validate_cpu_slots(cpu_slots)


def _align_quantized_column(name: str, specs: Sequence[QuantizedWeightSpec]) -> list[QuantizedWeightSpec]:
    """Validate format/metadata parity and auto-align mixed storage layouts (e.g. uniform + variable-row)."""
    wtype, meta = specs[0].weight_type, dict(specs[0].metadata)
    if not (isinstance(wtype, type) and issubclass(wtype, QuantizedWeight)) or not specs[0].storage:
        raise TypeError(f"Projection {name!r} must use a QuantizedWeight subclass with non-empty storage.")
    for idx, sp in enumerate(specs[1:], start=1):
        if sp.weight_type is not wtype or sp.metadata != meta:
            raise ValueError(f"Item {idx} projection {name!r} is incompatible with item 0.")

    var_map = dict(wtype.variable_storage_slots)
    target = next(
        (
            sp
            for sp in specs
            if any(sn in var_map and len(sp.storage[sn].shape) == 1 for sn in sp.storage)
        ),
        specs[0],
    )
    target_keys = target.storage.keys()
    aligned_list: list[QuantizedWeightSpec] = []
    for idx, sp in enumerate(specs):
        aligned = sp
        if aligned.storage.keys() != target_keys:
            try:
                aligned = aligned.align_storage_layout(target)
            except (NotImplementedError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Item {idx} projection {name!r} storage layout is incompatible with item 0: {exc}"
                ) from exc
            if aligned.storage.keys() != target_keys:
                raise ValueError(f"Item {idx} projection {name!r} is incompatible with item 0.")
        aligned_list.append(aligned)
    return aligned_list


def _process_quantized_column(
    name: str,
    specs: Sequence[QuantizedWeightSpec],
    offset: int,
    num_tables: int,
    item_fixed: list[list[tuple[int, WeightSource]]],
    item_vars: list[list[WeightSource]],
) -> tuple[_QuantizedProjectionLayout, int, int]:
    aligned = _align_quantized_column(name, specs)
    wtype, meta, slot_keys = aligned[0].weight_type, dict(aligned[0].metadata), tuple(aligned[0].storage)

    var_map = dict(wtype.variable_storage_slots)
    fixed_fields: list[tuple[str, PackedField]] = []
    var_slots: list[tuple[str, str, int]] = []
    for sn in slot_keys:
        col = [sp.storage[sn] for sp in aligned]
        if sn in var_map and len(col[0].shape) == 1:
            for i, s in enumerate(col):
                dt, sh = s.dtype, tuple(s.shape)
                if dt is not torch.uint8 or len(sh) != 1 or sh[0] <= 0:
                    raise ValueError(f"Item {i} variable slot {name}.{sn!r} must be non-empty 1-D uint8.")
            var_slots.append((sn, var_map[sn], num_tables))
            num_tables += 1
            for i, s in enumerate(col):
                item_vars[i].append(s)
        else:
            fspec = _infer_plain_field(f"{name}.{sn}", col, offset)
            fixed_fields.append((sn, fspec))
            offset = align_up(offset + fspec.field_bytes)
            for i, s in enumerate(col):
                item_fixed[i].append((fspec.offset, s))

    _validate_quantized_column_items(name, wtype, meta, aligned, fixed_fields, var_slots)
    layout = _QuantizedProjectionLayout(
        name, wtype, MappingProxyType(meta), tuple(fixed_fields), tuple(var_slots)
    )
    return layout, offset, num_tables


def _infer_and_validate_items(
    items: Sequence[Mapping[str, CheckpointValue]],
) -> tuple[SliceLayout, list[ValidatedSliceItem]]:
    """Single-pass packed layout inference, `meta`/CPU slot validation, and item normalization."""
    if not items:
        raise ValueError("items must contain at least one item mapping.")
    first_keys = tuple(items[0].keys())
    if not first_keys:
        raise ValueError("Item mappings must contain at least one field.")
    for idx, item in enumerate(items[1:], start=1):
        if item.keys() != items[0].keys():
            raise ValueError(f"Item {idx} field keys {sorted(item)} != item 0 keys {sorted(first_keys)}.")

    n = len(items)
    item_fixed: list[list[tuple[int, WeightSource]]] = [[] for _ in range(n)]
    item_vars: list[list[WeightSource]] = [[] for _ in range(n)]
    entries: list[PackedField | _QuantizedProjectionLayout] = []
    offset = 0
    num_tables = 0

    for name in first_keys:
        if not isinstance(name, str) or not name:
            raise ValueError(f"Field name must be a non-empty str; got {name!r}.")
        if isinstance(items[0][name], (QuantizedWeightSpec, QuantizedWeight)):
            specs = [_normalize_quantized(it[name], f"Item {i} field {name!r}") for i, it in enumerate(items)]
            proj, offset, num_tables = _process_quantized_column(
                name, specs, offset, num_tables, item_fixed, item_vars
            )
            entries.append(proj)
        else:
            plains = [_require_plain(it[name], f"Item {i} field {name!r}") for i, it in enumerate(items)]
            fspec = _infer_plain_field(name, plains, offset)
            offset = align_up(offset + fspec.field_bytes)
            for i, s in enumerate(plains):
                item_fixed[i].append((fspec.offset, s))
            entries.append(fspec)

    stride_bytes = max(FIELD_ALIGN, align_up(offset))
    layout = SliceLayout(tuple(entries), stride_bytes, num_tables)
    with torch.inference_mode(False):
        make_weight_views(
            torch.empty((2, stride_bytes), dtype=torch.uint8, device="meta"),
            layout,
            payload_arenas=tuple(
                torch.empty((256,), dtype=torch.uint8, device="meta") for _ in range(num_tables)
            ),
            slot_offsets=tuple(
                torch.empty((2,), dtype=torch.int64, device="meta") for _ in range(num_tables)
            ),
        )

    validated = [
        ValidatedSliceItem(
            tuple(fixed_raw),
            tuple(vars_raw),
            tuple(align_up(psrc.nbytes) for psrc in vars_raw),
        )
        for fixed_raw, vars_raw in zip(item_fixed, item_vars, strict=True)
    ]
    return layout, validated


def validate_resident_slices(resident_slices: Sequence[int]) -> tuple[int, ...]:
    if isinstance(resident_slices, (str, bytes)) or not isinstance(resident_slices, Sequence):
        raise TypeError(f"resident_slices must be a sequence of ints; got {type(resident_slices).__name__}.")
    seen: set[int] = set()
    for raw in resident_slices:
        idx = require_nonneg_int(raw, "resident_slices entry")
        if idx in seen:
            raise ValueError(f"Duplicate resident_slices entry: {idx}.")
        seen.add(idx)
    return tuple(sorted(seen))


def _unbind_slice_source(full_name: str, src: CheckpointValue | None) -> tuple[CheckpointValue, ...]:
    if src is None:
        raise ValueError(f"offload_slices parameter {full_name!r} cannot be None (meta-only).")
    if isinstance(src, (FileTensor, QuantizedWeightSpec)):
        return src.unbind(dim=0)
    if isinstance(src, QuantizedWeight):
        return QuantizedWeightSpec.from_weight(src).unbind(dim=0)
    if src.ndim < 1 or src.shape[0] < 1:
        raise ValueError(
            f"offload_slices parameter {full_name!r} must have non-empty dim 0; got shape {tuple(src.shape)}."
        )
    return src.unbind(dim=0)


def layout_grouping_key(layout: SliceLayout) -> tuple[object, ...]:
    parts: list[object] = [layout.record_stride_bytes, layout.num_offset_tables]
    for e in layout.entries:
        if isinstance(e, PackedField):
            parts.append(("plain", e.name, e.dtype, e.shape, e.offset))
        else:
            assert isinstance(e, _QuantizedProjectionLayout)
            meta = tuple(sorted((k, repr(v)) for k, v in e.metadata.items()))
            fixed = tuple((sn, f.dtype, f.shape, f.offset) for sn, f in e.fixed_slot_fields)
            parts.append(("quant", e.name, e.weight_type, meta, fixed, e.variable_slots))
    return tuple(parts)


def group_tiers(
    validated: Sequence[ValidatedSliceItem], *, tolerance: float, resident_ids: Sequence[int] = ()
) -> tuple[_TierSpec, ...]:
    resident_set = set(resident_ids)
    exact_map: dict[tuple[int, ...], list[int]] = {}
    for i, item in enumerate(validated):
        if i not in resident_set:
            exact_map.setdefault(item.payload_stride_bytes, []).append(i)
    exact = tuple(
        _TierSpec(tuple(exact_map[k]), k)
        for k in sorted(exact_map, key=lambda s: (sum(s), s))
    )
    if tolerance == 0.0 or len(exact) <= 1:
        off_tiers = exact
    else:
        buckets: list[tuple[list[int], list[int], list[int]]] = []
        for tier in exact:
            lens = tier.payload_stride_bytes
            for bids, lo, hi in buckets:
                nlo = [min(a, b) for a, b in zip(lo, lens, strict=True)]
                nhi = [max(a, b) for a, b in zip(hi, lens, strict=True)]
                if all(mx - mn <= mn * tolerance for mn, mx in zip(nlo, nhi, strict=True)):
                    bids.extend(tier.item_ids)
                    lo[:], hi[:] = nlo, nhi
                    break
            else:
                buckets.append((list(tier.item_ids), list(lens), list(lens)))
        off_tiers = tuple(
            sorted(
                (_TierSpec(tuple(sorted(bids)), tuple(hi)) for bids, _, hi in buckets),
                key=lambda t: (t.total_payload_bytes, t.payload_stride_bytes, t.item_ids),
            )
        )
    if not resident_ids:
        return off_tiers
    resident = tuple(sorted(resident_ids))
    resident_bytes = sum(sum(validated[i].payload_stride_bytes) for i in resident)
    return (
        *off_tiers,
        _TierSpec(resident, (), always_resident=True, resident_payload_bytes=resident_bytes),
    )


def scratch_stride_bytes(
    tiers: Sequence[_TierSpec], tier_num_resident: Sequence[int], num_tables: int
) -> tuple[int, ...]:
    return tuple(
        max(
            (
                t.payload_stride_bytes[k]
                for t, nr in zip(tiers, tier_num_resident, strict=True)
                if nr < t.count
            ),
            default=0,
        )
        for k in range(num_tables)
    )


def pack_dev_offsets(
    tiers: Sequence[_TierSpec],
    tier_num_resident: Sequence[int],
    table_idx: int,
    *,
    item_payload_stride_bytes: Sequence[tuple[int, ...]],
    tail_count: int,
    tail_stride_bytes: int,
) -> tuple[tuple[int, ...], int]:
    strides: list[int] = []
    for tier, cnt in zip(tiers, tier_num_resident, strict=True):
        if cnt > 0:
            strides.extend(
                (item_payload_stride_bytes[e][table_idx] for e in tier.item_ids[:cnt])
                if tier.always_resident
                else [tier.payload_stride_bytes[table_idx]] * cnt
            )
    strides.extend([tail_stride_bytes] * tail_count)
    offs = list(itertools.accumulate(strides, initial=0))
    return tuple(offs[:-1]), offs[-1]


def validate_slice_module(
    sl_path: str,
    entries: Sequence[SliceEntry],
    resident_slices: tuple[int, ...],
    param_names: set[str],
) -> tuple[SliceLayout, list[ValidatedSliceItem], tuple[SliceTarget, ...], tuple[tuple[str, str], ...]]:
    if not entries:
        raise ValueError(f"offload_slices module {sl_path!r} must have at least 1 bound weight in weights.")
    per_field: list[tuple[str, tuple[CheckpointValue, ...]]] = []
    rel_targets: list[SliceTarget] = []
    aliases: list[tuple[str, str]] = []
    num_slices: int | None = None
    for full_name, rel_name, alias_rels, targets, tensor, src in entries:
        unbound = _unbind_slice_source(full_name, src)
        if num_slices is None:
            num_slices = len(unbound)
        elif len(unbound) != num_slices:
            raise ValueError(
                f"offload_slices module {sl_path!r} weight {full_name!r} has "
                f"{len(unbound)} slices != expected {num_slices}."
            )
        per_field.append((rel_name, unbound))
        rel_targets.append((rel_name, targets, tuple(tensor.shape), tensor.dtype))
        aliases.extend((alias_rel, rel_name) for alias_rel in alias_rels)
        param_names.add(full_name)
    assert num_slices is not None
    for idx in resident_slices:
        if idx >= num_slices:
            raise ValueError(
                f"resident_slices entry ({idx}) out of range [0, {num_slices}) for offload_slices module {sl_path!r}."
            )
    layout, mod_validated = _infer_and_validate_items(
        [{rel: slices[i] for rel, slices in per_field} for i in range(num_slices)]
    )
    return layout, mod_validated, tuple(rel_targets), tuple(aliases)


def _compute_offload_vram_bytes(
    num_items: int,
    layout: SliceLayout,
    tiers: Sequence[_TierSpec],
    tier_num_resident: Sequence[int],
    *,
    max_active: int,
    max_ctrl_items: int,
    mailbox_ctrl_bytes: int,
) -> int:
    total_res = sum(tier_num_resident)
    total_slots = total_res + max_active
    num_tables = layout.num_offset_tables
    has_item_tier = len(tiers) > 1 or any(t.always_resident for t in tiers)
    total = total_slots * layout.record_stride_bytes + _slot_directory_dir_bytes(
        num_items,
        total_res,
        max_active,
        has_item_tier=has_item_tier,
        num_tiers=len(tiers),
    )
    total += 2 * num_items * 4 + (2 * max_ctrl_items + 1) * 4
    total += mailbox_ctrl_bytes
    if num_tables:
        scr_strides = scratch_stride_bytes(tiers, tier_num_resident, num_tables)
        total += sum(
            t.resident_payload_bytes if t.always_resident else r * t.total_payload_bytes
            for r, t in zip(tier_num_resident, tiers, strict=True)
        )
        total += max_active * sum(scr_strides) + num_tables * (total_slots * 8 + num_items * 4)
    return total


def offload_vram_bytes(cfg: SliceBudgetConfig, tier_num_resident: Sequence[int]) -> int:
    return _compute_offload_vram_bytes(
        cfg.num_items,
        cfg.layout,
        cfg.tiers,
        tier_num_resident,
        max_active=cfg.max_active,
        max_ctrl_items=cfg.max_ctrl_items,
        mailbox_ctrl_bytes=cfg.mailbox_ctrl_bytes,
    )


def build_budget_config(
    num_items: int,
    layout: SliceLayout,
    tiers: tuple[_TierSpec, ...],
    item_payload_stride_bytes: Sequence[tuple[int, ...]],
    *,
    max_active: int,
    max_ctrl_items: int,
    mailbox_ctrl_bytes: int,
) -> SliceBudgetConfig:
    full_vram_bytes = (
        num_items * layout.record_stride_bytes
        + sum(sum(s) for s in item_payload_stride_bytes)
        + layout.num_offset_tables * num_items * 8
    )

    def _cost(nr: Sequence[int]) -> int:
        return _compute_offload_vram_bytes(
            num_items,
            layout,
            tiers,
            nr,
            max_active=max_active,
            max_ctrl_items=max_ctrl_items,
            mailbox_ctrl_bytes=mailbox_ctrl_bytes,
        )

    res = [t.count if t.always_resident else 0 for t in tiers]
    if len(tiers) > 1 and layout.num_offset_tables > 0:
        # Auto-keep any giant tier resident when full residency costs <= the scratch overhead it forces.
        while True:
            off_idxs = [i for i, t in enumerate(tiers) if not t.always_resident and res[i] < t.count]
            if len(off_idxs) <= 1:
                break
            best_i, best_cost = -1, _cost(res)
            for i in off_idxs:
                cand = list(res)
                cand[i] = tiers[i].count
                if (cost := _cost(cand)) < best_cost:
                    best_i, best_cost = i, cost
            if best_i < 0:
                break
            res[best_i] = tiers[best_i].count
    base_res = tuple(res)
    min_vram_bytes = (
        full_vram_bytes
        if all(r >= t.count for r, t in zip(base_res, tiers, strict=True))
        else min(_cost(base_res), full_vram_bytes)
    )
    has_item_tier = len(tiers) > 1 or any(t.always_resident for t in tiers)
    dir_slot_bytes = _slot_directory_dir_bytes(
        num_items, 1, max_active, has_item_tier=has_item_tier, num_tiers=len(tiers)
    ) - _slot_directory_dir_bytes(
        num_items, 0, max_active, has_item_tier=has_item_tier, num_tiers=len(tiers)
    )
    return SliceBudgetConfig(
        num_items=num_items,
        layout=layout,
        tiers=tiers,
        max_active=max_active,
        max_ctrl_items=max_ctrl_items,
        mailbox_ctrl_bytes=mailbox_ctrl_bytes,
        dir_slot_bytes=dir_slot_bytes,
        full_vram_bytes=full_vram_bytes,
        base_tier_num_resident=base_res,
        min_vram_bytes=min_vram_bytes,
    )


def tier_slot_vram_bytes(cfg: SliceBudgetConfig, tier: _TierSpec) -> int:
    """Marginal VRAM bytes for one resident slot in an evictable tier."""
    return (
        cfg.layout.record_stride_bytes
        + tier.total_payload_bytes
        + 8 * cfg.layout.num_offset_tables
        + cfg.dir_slot_bytes
    )


def fit_tier_surplus(
    cfg: SliceBudgetConfig,
    res: list[int],
    off_idxs: Sequence[int],
    budget: int,
    *,
    floor: Sequence[int] | None = None,
) -> None:
    surplus = budget - offload_vram_bytes(cfg, res)
    if surplus <= 0:
        return
    min_res = cfg.base_tier_num_resident if floor is None else floor
    slot_bytes = {i: tier_slot_vram_bytes(cfg, cfg.tiers[i]) for i in off_idxs}
    total_demand = sum((cfg.tiers[i].count - res[i]) * slot_bytes[i] for i in off_idxs)
    if total_demand <= 0:
        return
    for i in off_idxs:
        t = cfg.tiers[i]
        rem = t.count - res[i]
        # Demand-weighted split gives every tier the same initial residency fraction
        # instead of starving higher-bitrate tiers.
        res[i] = min(t.count, res[i] + (surplus * rem) // total_demand)
    while offload_vram_bytes(cfg, res) > budget:
        shrunk = next((i for i in reversed(off_idxs) if res[i] > min_res[i]), -1)
        if shrunk < 0:
            break
        res[shrunk] -= 1
    while True:
        progressed = False
        for i in off_idxs:
            if res[i] < cfg.tiers[i].count:
                res[i] += 1
                if offload_vram_bytes(cfg, res) <= budget:
                    progressed = True
                else:
                    res[i] -= 1
        if not progressed:
            break


def plan_tier_num_resident(cfg: SliceBudgetConfig, budget: int | None) -> tuple[int, ...] | None:
    """Return per-tier resident counts for `budget`, or `None` when all-VRAM fits."""
    if budget is None or budget >= cfg.full_vram_bytes:
        return None
    if budget < cfg.min_vram_bytes:
        raise ValueError(
            f"max_vram_bytes ({budget}) is below minimum required ({cfg.min_vram_bytes}) for "
            f"max_active_slices={cfg.max_active} scratch slots and SlotDirectory metadata."
        )
    res = list(cfg.base_tier_num_resident)
    off_idxs = cfg.rebalanceable_tier_indices
    if not off_idxs:
        return None
    fit_tier_surplus(cfg, res, off_idxs, budget)
    return None if all(r >= t.count for r, t in zip(res, cfg.tiers, strict=True)) else tuple(res)
