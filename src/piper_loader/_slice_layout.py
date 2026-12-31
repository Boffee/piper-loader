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
    FIELD_ALIGNMENT,
    PackedField,
    ParameterTarget,
    align_up,
    build_strided_view,
    require_nonnegative_int,
)
from .checkpoint import (
    CheckpointValue,
    FileTensor,
    QuantizedWeightSpec,
    WeightSource,
    _read_limited_cpu_slot,
)

DEFAULT_TIER_TOLERANCE = 0.15

SliceTarget = tuple[str, tuple[ParameterTarget, ...], tuple[int, ...], torch.dtype]
SliceEntry = tuple[str, str, tuple[str, ...], tuple[ParameterTarget, ...], torch.Tensor, CheckpointValue | None]


def _compute_slot_directory_bytes(
    num_slices: int,
    num_resident: int,
    num_scratch: int,
    *,
    has_slice_tier: bool = False,
    num_tiers: int = 1,
) -> int:
    specs = slot_directory_storage_specs(
        num_items=num_slices, num_resident=num_resident, num_scratch=num_scratch, policy="ewma"
    )
    base = sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs.tensors.values())
    tier_bytes = (num_slices * 4 if has_slice_tier else 0) + (8 * num_tiers if num_tiers > 1 else 0)
    return base + tier_bytes


@dataclass(frozen=True)
class _QuantizedProjectionLayout:
    """Packed metadata + optional variable-byte arena layout for one `QuantizedWeight` field."""

    name: str
    weight_type: type[QuantizedWeight]
    metadata: Mapping[str, object]
    fixed_slot_fields: tuple[tuple[str, PackedField], ...]
    variable_slots: tuple[tuple[str, str, int], ...]  # (payload_slot, offset_slot, table_index)


@dataclass(frozen=True)
class SliceLayout:
    """Inferred packed layout across plain and `QuantizedWeight` fields for an `offload_slices` loader."""

    entries: tuple[PackedField | _QuantizedProjectionLayout, ...]
    record_stride_bytes: int
    num_offset_tables: int


@dataclass(frozen=True)
class ValidatedSlice:
    """Validated packed fixed fields and per-table variable payload fields for one slice."""

    fixed_fields: tuple[tuple[int, WeightSource], ...]
    payload_sources: tuple[WeightSource, ...]
    payload_stride_bytes: tuple[int, ...]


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
class SliceModuleSpan:
    slice_offset: int
    num_slices: int
    num_offloadable: int
    aliases: tuple[tuple[str, str], ...] = ()  # (alias_relative_name, canonical_relative_name)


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
            index
            for index, tier in enumerate(self.tiers)
            if not tier.always_resident and self.base_tier_num_resident[index] < tier.num_slices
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
        raise TypeError(
            f"{label} expected QuantizedWeightSpec or QuantizedWeight; got {type(value).__name__}."
        )
    if value.needs_transcode:
        raise ValueError(
            f"{label} specifies active_type={value.resolved_active_type.__name__} != "
            f"weight_type={value.weight_type.__name__}; offload_slices wraps weights zero-copy."
        )
    return value


def _infer_plain_field(name: str, sources: Sequence[WeightSource], offset: int) -> PackedField:
    first_dtype, first_shape = sources[0].dtype, tuple(sources[0].shape)
    max_length = first_shape[0] if len(first_shape) == 1 else 0
    same = True
    for index, source in enumerate(sources[1:], start=1):
        dtype, shape = source.dtype, tuple(source.shape)
        if dtype is not first_dtype:
            raise ValueError(
                f"Item {index} field {name!r} dtype {dtype} != item 0 dtype {first_dtype}."
            )
        if shape != first_shape:
            same = False
            if first_dtype is not torch.uint8 or len(first_shape) != 1 or len(shape) != 1 or shape[0] <= 0:
                raise ValueError(
                    f"Field {name!r} has inconsistent shapes (first={first_shape}, dtype={first_dtype}); "
                    "only 1-D uint8 fields may vary in byte length."
                )
            max_length = max(max_length, shape[0])
    shape = first_shape if same else (max_length,)
    if any(dim <= 0 for dim in shape):
        raise ValueError(f"Field {name!r} shape dims must be > 0; got {shape}.")
    return PackedField(name, first_dtype, shape, math.prod(shape) * first_dtype.itemsize, offset)


def _wrap_quantized_slab(
    byte_slab: torch.Tensor,
    projection: _QuantizedProjectionLayout,
    *,
    payload_arenas: Sequence[torch.Tensor] = (),
    slot_offsets: Sequence[torch.Tensor] = (),
) -> QuantizedWeight:
    tensors: dict[str, torch.Tensor] = {
        slot_name: build_strided_view(byte_slab, field_spec)
        for slot_name, field_spec in projection.fixed_slot_fields
    }
    if projection.variable_slots:
        if not payload_arenas or not slot_offsets:
            raise ValueError(f"Projection {projection.name!r} requires payload_arenas and slot_offsets.")
        for payload_slot, offset_slot, table_index in projection.variable_slots:
            tensors[payload_slot] = payload_arenas[table_index]
            tensors[offset_slot] = slot_offsets[table_index]
    return projection.weight_type.from_storage(tensors, projection.metadata)


def build_weight_views(
    byte_slab: torch.Tensor,
    layout: SliceLayout,
    *,
    payload_arenas: Sequence[torch.Tensor] = (),
    slot_offsets: Sequence[torch.Tensor] = (),
) -> Mapping[str, torch.Tensor]:
    return MappingProxyType(
        {
            entry.name: (
                build_strided_view(byte_slab, entry)
                if isinstance(entry, PackedField)
                else _wrap_quantized_slab(
                    byte_slab, entry, payload_arenas=payload_arenas, slot_offsets=slot_offsets
                )
            )
            for entry in layout.entries
        }
    )


def _validate_quantized_column_slices(
    name: str,
    weight_type: type[QuantizedWeight],
    metadata: dict[str, object],
    specs: Sequence[QuantizedWeightSpec],
    fixed_fields: Sequence[tuple[str, PackedField]],
    variable_slots: Sequence[tuple[str, str, int]],
) -> None:
    cpu_names = tuple(weight_type.cpu_validated_slots)
    if not (variable_slots or cpu_names):
        return
    with torch.inference_mode(False):
        fixed_meta = {
            slot_name: torch.empty(field_spec.shape, dtype=field_spec.dtype, device="meta")
            for slot_name, field_spec in fixed_fields
        }
    shells: dict[tuple[int, ...], QuantizedWeight] = {}
    for spec in specs:
        variable_lengths = tuple(spec.storage[payload_slot].nbytes for payload_slot, _, _ in variable_slots)
        shell = shells.get(variable_lengths)
        if shell is None:
            with torch.inference_mode(False):
                meta_tensors = dict(fixed_meta)
                for (payload_slot, _, _), length in zip(variable_slots, variable_lengths, strict=True):
                    meta_tensors[payload_slot] = torch.empty((length,), dtype=torch.uint8, device="meta")
                shell = weight_type.from_storage(meta_tensors, metadata)
            shells[variable_lengths] = shell
        if cpu_names:
            cpu_slots = {
                slot_name: _read_limited_cpu_slot(
                    spec.storage[slot_name], f"{name}.{slot_name}", require_frozen_cpu=True
                )
                for slot_name in cpu_names
                if slot_name in spec.storage
            }
            if cpu_slots:
                shell.validate_cpu_slots(cpu_slots)


def _align_quantized_column(
    name: str, specs: Sequence[QuantizedWeightSpec]
) -> list[QuantizedWeightSpec]:
    """Validate format/metadata parity and auto-align mixed storage layouts."""
    weight_type, metadata = specs[0].weight_type, dict(specs[0].metadata)
    if not (isinstance(weight_type, type) and issubclass(weight_type, QuantizedWeight)) or not specs[0].storage:
        raise TypeError(
            f"Projection {name!r} must use a QuantizedWeight subclass with non-empty storage."
        )
    for index, spec in enumerate(specs[1:], start=1):
        if spec.weight_type is not weight_type or spec.metadata != metadata:
            raise ValueError(f"Item {index} projection {name!r} is incompatible with item 0.")

    variable_map = dict(weight_type.variable_storage_slots)
    target = next(
        (spec for spec in specs if any(sn in variable_map and len(spec.storage[sn].shape) == 1 for sn in spec.storage)),
        specs[0],
    )
    target_keys = target.storage.keys()
    aligned_list: list[QuantizedWeightSpec] = []
    for index, spec in enumerate(specs):
        aligned = spec
        if aligned.storage.keys() != target_keys:
            try:
                aligned = aligned.align_storage_layout(target)
            except (NotImplementedError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Item {index} projection {name!r} storage layout is incompatible with item 0: {error}"
                ) from error
            if aligned.storage.keys() != target_keys:
                raise ValueError(f"Item {index} projection {name!r} is incompatible with item 0.")
        aligned_list.append(aligned)
    return aligned_list


def _process_quantized_column(
    name: str,
    specs: Sequence[QuantizedWeightSpec],
    offset: int,
    num_tables: int,
    slice_fixed: list[list[tuple[int, WeightSource]]],
    slice_variables: list[list[WeightSource]],
) -> tuple[_QuantizedProjectionLayout, int, int]:
    aligned = _align_quantized_column(name, specs)
    weight_type = aligned[0].weight_type
    metadata = dict(aligned[0].metadata)
    slot_keys = tuple(aligned[0].storage)

    variable_map = dict(weight_type.variable_storage_slots)
    fixed_fields: list[tuple[str, PackedField]] = []
    variable_slots: list[tuple[str, str, int]] = []
    for slot_name in slot_keys:
        column = [spec.storage[slot_name] for spec in aligned]
        if slot_name in variable_map and len(column[0].shape) == 1:
            for index, source in enumerate(column):
                dtype, shape = source.dtype, tuple(source.shape)
                if dtype is not torch.uint8 or len(shape) != 1 or shape[0] <= 0:
                    raise ValueError(
                        f"Item {index} variable slot {name}.{slot_name!r} must be non-empty 1-D uint8."
                    )
            variable_slots.append((slot_name, variable_map[slot_name], num_tables))
            num_tables += 1
            for index, source in enumerate(column):
                slice_variables[index].append(source)
        else:
            field_spec = _infer_plain_field(f"{name}.{slot_name}", column, offset)
            fixed_fields.append((slot_name, field_spec))
            offset = align_up(offset + field_spec.field_bytes)
            for index, source in enumerate(column):
                slice_fixed[index].append((field_spec.offset, source))

    _validate_quantized_column_slices(name, weight_type, metadata, aligned, fixed_fields, variable_slots)
    layout = _QuantizedProjectionLayout(
        name, weight_type, MappingProxyType(metadata), tuple(fixed_fields), tuple(variable_slots)
    )
    return layout, offset, num_tables


def _infer_and_validate_slices(
    slices: Sequence[Mapping[str, CheckpointValue]],
) -> tuple[SliceLayout, list[ValidatedSlice]]:
    """Single-pass packed layout inference, `meta`/CPU slot validation, and slice normalization."""
    if not slices:
        raise ValueError("slices must contain at least one slice mapping.")
    first_keys = tuple(slices[0].keys())
    if not first_keys:
        raise ValueError("Slice mappings must contain at least one field.")
    for index, entry in enumerate(slices[1:], start=1):
        if entry.keys() != slices[0].keys():
            raise ValueError(
                f"Item {index} field keys {sorted(entry)} != item 0 keys {sorted(first_keys)}."
            )

    num_slices = len(slices)
    slice_fixed: list[list[tuple[int, WeightSource]]] = [[] for _ in range(num_slices)]
    slice_variables: list[list[WeightSource]] = [[] for _ in range(num_slices)]
    entries: list[PackedField | _QuantizedProjectionLayout] = []
    offset = 0
    num_tables = 0

    for name in first_keys:
        if not isinstance(name, str) or not name:
            raise ValueError(f"Field name must be a non-empty str; got {name!r}.")
        if isinstance(slices[0][name], (QuantizedWeightSpec, QuantizedWeight)):
            specs = [
                _normalize_quantized(entry[name], f"Item {index} field {name!r}")
                for index, entry in enumerate(slices)
            ]
            projection, offset, num_tables = _process_quantized_column(
                name, specs, offset, num_tables, slice_fixed, slice_variables
            )
            entries.append(projection)
        else:
            plains = [_require_plain(entry[name], f"Item {index} field {name!r}") for index, entry in enumerate(slices)]
            field_spec = _infer_plain_field(name, plains, offset)
            offset = align_up(offset + field_spec.field_bytes)
            for index, source in enumerate(plains):
                slice_fixed[index].append((field_spec.offset, source))
            entries.append(field_spec)

    stride_bytes = max(FIELD_ALIGNMENT, align_up(offset))
    layout = SliceLayout(tuple(entries), stride_bytes, num_tables)
    with torch.inference_mode(False):
        build_weight_views(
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
        ValidatedSlice(
            tuple(fixed_raw),
            tuple(variables_raw),
            tuple(align_up(payload_source.nbytes) for payload_source in variables_raw),
        )
        for fixed_raw, variables_raw in zip(slice_fixed, slice_variables, strict=True)
    ]
    return layout, validated


def validate_resident_slices(resident_slices: Sequence[int]) -> tuple[int, ...]:
    if isinstance(resident_slices, (str, bytes)) or not isinstance(resident_slices, Sequence):
        raise TypeError(
            f"resident_slices must be a sequence of ints; got {type(resident_slices).__name__}."
        )
    seen: set[int] = set()
    for raw in resident_slices:
        index = require_nonnegative_int(raw, "resident_slices entry")
        if index in seen:
            raise ValueError(f"Duplicate resident_slices entry: {index}.")
        seen.add(index)
    return tuple(sorted(seen))


def _unbind_slice_source(
    full_name: str, source: CheckpointValue | None
) -> tuple[CheckpointValue, ...]:
    if source is None:
        raise ValueError(f"offload_slices parameter {full_name!r} cannot be None (meta-only).")
    if isinstance(source, (FileTensor, QuantizedWeightSpec)):
        return source.unbind(dim=0)
    if isinstance(source, QuantizedWeight):
        return QuantizedWeightSpec.from_weight(source).unbind(dim=0)
    if source.ndim < 1 or source.shape[0] < 1:
        raise ValueError(
            f"offload_slices parameter {full_name!r} must have non-empty dim 0; "
            f"got shape {tuple(source.shape)}."
        )
    return source.unbind(dim=0)


def build_layout_grouping_key(layout: SliceLayout) -> tuple[object, ...]:
    parts: list[object] = [layout.record_stride_bytes, layout.num_offset_tables]
    for entry in layout.entries:
        if isinstance(entry, PackedField):
            parts.append(("plain", entry.name, entry.dtype, entry.shape, entry.offset))
        else:
            assert isinstance(entry, _QuantizedProjectionLayout)
            metadata = tuple(sorted((key, repr(value)) for key, value in entry.metadata.items()))
            fixed = tuple(
                (slot_name, field.dtype, field.shape, field.offset)
                for slot_name, field in entry.fixed_slot_fields
            )
            parts.append(
                ("quantized", entry.name, entry.weight_type, metadata, fixed, entry.variable_slots)
            )
    return tuple(parts)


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
                if all(
                    max_val - min_val <= min_val * tolerance
                    for min_val, max_val in zip(next_low, next_high, strict=True)
                ):
                    bucket_ids.extend(tier.slice_ids)
                    low[:], high[:] = next_low, next_high
                    break
            else:
                buckets.append((list(tier.slice_ids), list(strides), list(strides)))
        offloaded_tiers = tuple(
            sorted(
                (_TierSpec(tuple(sorted(bucket_ids)), tuple(high)) for bucket_ids, _, high in buckets),
                key=lambda tier: (tier.total_payload_bytes, tier.payload_stride_bytes, tier.slice_ids),
            )
        )
    if not resident_ids:
        return offloaded_tiers
    resident = tuple(sorted(resident_ids))
    resident_bytes = sum(sum(validated[index].payload_stride_bytes) for index in resident)
    return (
        *offloaded_tiers,
        _TierSpec(resident, (), always_resident=True, resident_payload_bytes=resident_bytes),
    )


def compute_scratch_stride_bytes(
    tiers: Sequence[_TierSpec], tier_num_resident: Sequence[int], num_tables: int
) -> tuple[int, ...]:
    return tuple(
        max(
            (
                tier.payload_stride_bytes[table_index]
                for tier, num_resident in zip(tiers, tier_num_resident, strict=True)
                if num_resident < tier.num_slices
            ),
            default=0,
        )
        for table_index in range(num_tables)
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
    for tier, num_resident in zip(tiers, tier_num_resident, strict=True):
        if num_resident > 0:
            strides.extend(
                (slice_payload_stride_bytes[slice_id][table_index] for slice_id in tier.slice_ids[:num_resident])
                if tier.always_resident
                else [tier.payload_stride_bytes[table_index]] * num_resident
            )
    strides.extend([tail_stride_bytes] * num_tail_slots)
    offsets = list(itertools.accumulate(strides, initial=0))
    return tuple(offsets[:-1]), offsets[-1]


def validate_slice_module(
    slice_path: str,
    entries: Sequence[SliceEntry],
    resident_slices: tuple[int, ...],
    parameter_names: set[str],
) -> tuple[SliceLayout, list[ValidatedSlice], tuple[SliceTarget, ...], tuple[tuple[str, str], ...]]:
    if not entries:
        raise ValueError(
            f"offload_slices module {slice_path!r} must have at least 1 bound weight in weights."
        )
    per_field: list[tuple[str, tuple[CheckpointValue, ...]]] = []
    relative_targets: list[SliceTarget] = []
    aliases: list[tuple[str, str]] = []
    num_slices: int | None = None
    for full_name, relative_name, alias_names, targets, tensor, source in entries:
        unbound = _unbind_slice_source(full_name, source)
        if num_slices is None:
            num_slices = len(unbound)
        elif len(unbound) != num_slices:
            raise ValueError(
                f"offload_slices module {slice_path!r} weight {full_name!r} has "
                f"{len(unbound)} slices != expected {num_slices}."
            )
        per_field.append((relative_name, unbound))
        relative_targets.append((relative_name, targets, tuple(tensor.shape), tensor.dtype))
        aliases.extend((alias_name, relative_name) for alias_name in alias_names)
        parameter_names.add(full_name)
    assert num_slices is not None
    for index in resident_slices:
        if index >= num_slices:
            raise ValueError(
                f"resident_slices entry ({index}) out of range [0, {num_slices}) "
                f"for offload_slices module {slice_path!r}."
            )
    layout, module_validated = _infer_and_validate_slices(
        [{relative: slices[index] for relative, slices in per_field} for index in range(num_slices)]
    )
    return layout, module_validated, tuple(relative_targets), tuple(aliases)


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
    total = total_slots * layout.record_stride_bytes + _compute_slot_directory_bytes(
        num_slices,
        total_resident,
        max_active,
        has_slice_tier=has_slice_tier,
        num_tiers=len(tiers),
    )
    total += 2 * num_slices * 4 + (2 * max_control_slices + 1) * 4
    total += mailbox_control_bytes
    if num_tables:
        scratch_strides = compute_scratch_stride_bytes(tiers, tier_num_resident, num_tables)
        total += sum(
            tier.resident_payload_bytes if tier.always_resident else num_resident * tier.total_payload_bytes
            for num_resident, tier in zip(tier_num_resident, tiers, strict=True)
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

    def _cost(num_resident_by_tier: Sequence[int]) -> int:
        return _compute_offload_vram_bytes(
            num_slices,
            layout,
            tiers,
            num_resident_by_tier,
            max_active=max_active,
            max_control_slices=max_control_slices,
            mailbox_control_bytes=mailbox_control_bytes,
        )

    resident = [tier.num_slices if tier.always_resident else 0 for tier in tiers]
    if len(tiers) > 1 and layout.num_offset_tables > 0:
        # Auto-keep any giant tier resident when full residency costs <= the scratch overhead it forces.
        while True:
            offloaded_indices = [
                index
                for index, tier in enumerate(tiers)
                if not tier.always_resident and resident[index] < tier.num_slices
            ]
            if len(offloaded_indices) <= 1:
                break
            best_index, best_cost = -1, _cost(resident)
            for index in offloaded_indices:
                candidate = list(resident)
                candidate[index] = tiers[index].num_slices
                if (cost := _cost(candidate)) < best_cost:
                    best_index, best_cost = index, cost
            if best_index < 0:
                break
            resident[best_index] = tiers[best_index].num_slices
    base_resident = tuple(resident)
    min_vram_bytes = (
        full_vram_bytes
        if all(nr >= tier.num_slices for nr, tier in zip(base_resident, tiers, strict=True))
        else min(_cost(base_resident), full_vram_bytes)
    )
    has_slice_tier = len(tiers) > 1 or any(tier.always_resident for tier in tiers)
    directory_slot_bytes = _compute_slot_directory_bytes(
        num_slices, 1, max_active, has_slice_tier=has_slice_tier, num_tiers=len(tiers)
    ) - _compute_slot_directory_bytes(
        num_slices, 0, max_active, has_slice_tier=has_slice_tier, num_tiers=len(tiers)
    )
    return SliceBudgetConfig(
        num_slices=num_slices,
        layout=layout,
        tiers=tiers,
        max_active=max_active,
        max_control_slices=max_control_slices,
        mailbox_control_bytes=mailbox_control_bytes,
        directory_slot_bytes=directory_slot_bytes,
        full_vram_bytes=full_vram_bytes,
        base_tier_num_resident=base_resident,
        min_vram_bytes=min_vram_bytes,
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
    min_resident = config.base_tier_num_resident if floor is None else floor
    slot_bytes = {
        index: compute_tier_slot_vram_bytes(config, config.tiers[index])
        for index in offloaded_indices
    }
    total_demand = sum(
        (config.tiers[index].num_slices - tier_num_resident[index]) * slot_bytes[index]
        for index in offloaded_indices
    )
    if total_demand <= 0:
        return
    for index in offloaded_indices:
        tier = config.tiers[index]
        remaining = tier.num_slices - tier_num_resident[index]
        # Demand-weighted split gives every tier the same initial residency fraction
        # instead of starving higher-bitrate tiers.
        tier_num_resident[index] = min(
            tier.num_slices, tier_num_resident[index] + (surplus * remaining) // total_demand
        )
    while compute_offload_vram_bytes(config, tier_num_resident) > budget:
        shrunk = next(
            (index for index in reversed(offloaded_indices) if tier_num_resident[index] > min_resident[index]),
            -1,
        )
        if shrunk < 0:
            break
        tier_num_resident[shrunk] -= 1
    while True:
        progressed = False
        for index in offloaded_indices:
            if tier_num_resident[index] < config.tiers[index].num_slices:
                tier_num_resident[index] += 1
                if compute_offload_vram_bytes(config, tier_num_resident) <= budget:
                    progressed = True
                else:
                    tier_num_resident[index] -= 1
        if not progressed:
            break


def plan_strided_resident_slices(
    tiers: Sequence[_TierSpec],
    tier_num_resident: Sequence[int],
    spans: Sequence[SliceModuleSpan],
) -> list[int]:
    """Distribute each evictable tier's initial VRAM resident slots evenly across layers."""
    result: list[int] = []
    for tier, num_resident in zip(tiers, tier_num_resident, strict=True):
        if num_resident <= 0:
            continue
        if tier.always_resident or num_resident >= tier.num_slices or len(spans) <= 1:
            result.extend(tier.slice_ids[:num_resident])
            continue
        prefix = prev = 0
        for span in spans:
            bucket = [s for s in tier.slice_ids if span.slice_offset <= s < span.slice_offset + span.num_slices]
            prefix += len(bucket)
            curr = (prefix * num_resident) // tier.num_slices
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
        if all(nr >= tier.num_slices for nr, tier in zip(resident, config.tiers, strict=True))
        else tuple(resident)
    )
