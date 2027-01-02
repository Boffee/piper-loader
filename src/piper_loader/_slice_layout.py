"""Pure slice layout inference, quantized column alignment, and zero-copy view construction."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch
from piper_kernels.weights import QuantizedWeight

from ._packing import (
    FIELD_ALIGNMENT,
    PackedField,
    ParameterTarget,
    align_up,
    build_strided_view,
    require_nonnegative_int,
)
from ._quantized import build_quantized_metadata_key, resolve_active_type
from .checkpoint import (
    CheckpointValue,
    FileTensor,
    QuantizedWeightSpec,
    WeightSource,
    _read_limited_cpu_field,
)

SliceTarget = tuple[str, tuple[ParameterTarget, ...], tuple[int, ...], torch.dtype]


@dataclass(frozen=True)
class BoundSliceWeight:
    """Immutable descriptor for one weight column bound to an `offload_slices` module."""

    full_name: str
    relative_name: str
    alias_names: tuple[str, ...]
    targets: tuple[ParameterTarget, ...]
    current_tensor: torch.Tensor
    source: CheckpointValue | None


@dataclass(frozen=True)
class _QuantizedProjectionLayout:
    """Packed metadata + optional variable-byte slab layout for one `QuantizedWeight` field."""

    name: str
    weight_type: type[QuantizedWeight]
    metadata: Mapping[str, object]
    fixed_fields: tuple[tuple[str, PackedField], ...]
    variable_fields: tuple[tuple[str, str, int], ...]  # (payload_field, offset_field, table_index)


@dataclass(frozen=True)
class SliceLayout:
    """Inferred packed layout across plain and `QuantizedWeight` fields for an `offload_slices` loader."""

    fields: tuple[PackedField | _QuantizedProjectionLayout, ...]
    record_stride_bytes: int
    num_offset_tables: int


@dataclass(frozen=True)
class ValidatedSlice:
    """Validated packed fixed fields and per-table variable payload fields for one slice."""

    fixed_fields: tuple[tuple[int, WeightSource], ...]
    payload_sources: tuple[WeightSource, ...]
    payload_stride_bytes: tuple[int, ...]


@dataclass(frozen=True)
class SliceModuleSpan:
    slice_offset: int
    num_slices: int
    num_offloadable: int
    aliases: tuple[tuple[str, str], ...] = ()  # (alias_relative_name, canonical_relative_name)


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
    active_type = resolve_active_type(value)
    if active_type is not value.weight_type:
        raise ValueError(
            f"{label} specifies active_type={active_type.__name__} != "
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
            if (
                first_dtype is not torch.uint8
                or len(first_shape) != 1
                or len(shape) != 1
                or shape[0] <= 0
            ):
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
    byte_buffer: torch.Tensor,
    projection: _QuantizedProjectionLayout,
    *,
    payload_slabs: Sequence[torch.Tensor] = (),
    slot_offsets: Sequence[torch.Tensor] = (),
) -> QuantizedWeight:
    tensors: dict[str, torch.Tensor] = {
        field_name: build_strided_view(byte_buffer, field_spec)
        for field_name, field_spec in projection.fixed_fields
    }
    if projection.variable_fields:
        if not payload_slabs or not slot_offsets:
            raise ValueError(
                f"Projection {projection.name!r} requires payload_slabs and slot_offsets."
            )
        for payload_field, offset_field, table_index in projection.variable_fields:
            tensors[payload_field] = payload_slabs[table_index]
            tensors[offset_field] = slot_offsets[table_index]
    return projection.weight_type.from_storage(tensors, projection.metadata)


def build_weight_views(
    byte_buffer: torch.Tensor,
    layout: SliceLayout,
    *,
    payload_slabs: Sequence[torch.Tensor] = (),
    slot_offsets: Sequence[torch.Tensor] = (),
) -> Mapping[str, torch.Tensor]:
    return MappingProxyType(
        {
            field_spec.name: (
                build_strided_view(byte_buffer, field_spec)
                if isinstance(field_spec, PackedField)
                else _wrap_quantized_slab(
                    byte_buffer, field_spec, payload_slabs=payload_slabs, slot_offsets=slot_offsets
                )
            )
            for field_spec in layout.fields
        }
    )


def _validate_quantized_column_slices(
    name: str,
    weight_type: type[QuantizedWeight],
    metadata: dict[str, object],
    specs: Sequence[QuantizedWeightSpec],
    fixed_fields: Sequence[tuple[str, PackedField]],
    variable_fields: Sequence[tuple[str, str, int]],
) -> None:
    cpu_names = tuple(weight_type.cpu_validated_slots)
    if not (variable_fields or cpu_names):
        return
    with torch.inference_mode(False):
        fixed_meta = {
            field_name: torch.empty(field_spec.shape, dtype=field_spec.dtype, device="meta")
            for field_name, field_spec in fixed_fields
        }
    shells: dict[tuple[int, ...], QuantizedWeight] = {}
    for spec in specs:
        variable_lengths = tuple(
            spec.storage[payload_field].nbytes for payload_field, _, _ in variable_fields
        )
        shell = shells.get(variable_lengths)
        if shell is None:
            with torch.inference_mode(False):
                meta_tensors = dict(fixed_meta)
                for (payload_field, _, _), length in zip(
                    variable_fields, variable_lengths, strict=True
                ):
                    meta_tensors[payload_field] = torch.empty(
                        (length,), dtype=torch.uint8, device="meta"
                    )
                shell = weight_type.from_storage(meta_tensors, metadata)
            shells[variable_lengths] = shell
        if cpu_names:
            cpu_fields = {
                field_name: _read_limited_cpu_field(
                    spec.storage[field_name], f"{name}.{field_name}", require_frozen_cpu=True
                )
                for field_name in cpu_names
                if field_name in spec.storage
            }
            if cpu_fields:
                shell.validate_cpu_slots(cpu_fields)


def _align_quantized_column(
    name: str, specs: Sequence[QuantizedWeightSpec]
) -> list[QuantizedWeightSpec]:
    """Validate format/metadata parity and auto-align mixed storage layouts."""
    weight_type, metadata = specs[0].weight_type, dict(specs[0].metadata)
    if (
        not (isinstance(weight_type, type) and issubclass(weight_type, QuantizedWeight))
        or not specs[0].storage
    ):
        raise TypeError(
            f"Projection {name!r} must use a QuantizedWeight subclass with non-empty storage."
        )
    for index, spec in enumerate(specs[1:], start=1):
        if spec.weight_type is not weight_type or spec.metadata != metadata:
            raise ValueError(f"Item {index} projection {name!r} is incompatible with item 0.")

    variable_map = dict(weight_type.variable_storage_slots)
    target = next(
        (
            spec
            for spec in specs
            if any(sn in variable_map and len(spec.storage[sn].shape) == 1 for sn in spec.storage)
        ),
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
    field_keys = tuple(aligned[0].storage)

    variable_map = dict(weight_type.variable_storage_slots)
    fixed_fields: list[tuple[str, PackedField]] = []
    variable_fields: list[tuple[str, str, int]] = []
    for field_name in field_keys:
        column = [spec.storage[field_name] for spec in aligned]
        if field_name in variable_map and len(column[0].shape) == 1:
            for index, source in enumerate(column):
                dtype, shape = source.dtype, tuple(source.shape)
                if dtype is not torch.uint8 or len(shape) != 1 or shape[0] <= 0:
                    raise ValueError(
                        f"Item {index} variable field {name}.{field_name!r} must be non-empty 1-D uint8."
                    )
            variable_fields.append((field_name, variable_map[field_name], num_tables))
            num_tables += 1
            for index, source in enumerate(column):
                slice_variables[index].append(source)
        else:
            field_spec = _infer_plain_field(f"{name}.{field_name}", column, offset)
            fixed_fields.append((field_name, field_spec))
            offset = align_up(offset + field_spec.field_bytes)
            for index, source in enumerate(column):
                slice_fixed[index].append((field_spec.offset, source))

    _validate_quantized_column_slices(
        name, weight_type, metadata, aligned, fixed_fields, variable_fields
    )
    layout = _QuantizedProjectionLayout(
        name, weight_type, MappingProxyType(metadata), tuple(fixed_fields), tuple(variable_fields)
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
    for index, slice_map in enumerate(slices[1:], start=1):
        if slice_map.keys() != slices[0].keys():
            raise ValueError(
                f"Item {index} field keys {sorted(slice_map)} != item 0 keys {sorted(first_keys)}."
            )

    num_slices = len(slices)
    slice_fixed: list[list[tuple[int, WeightSource]]] = [[] for _ in range(num_slices)]
    slice_variables: list[list[WeightSource]] = [[] for _ in range(num_slices)]
    fields: list[PackedField | _QuantizedProjectionLayout] = []
    offset = 0
    num_tables = 0

    for name in first_keys:
        if not isinstance(name, str) or not name:
            raise ValueError(f"Field name must be a non-empty str; got {name!r}.")
        if isinstance(slices[0][name], (QuantizedWeightSpec, QuantizedWeight)):
            specs = [
                _normalize_quantized(slice_map[name], f"Item {index} field {name!r}")
                for index, slice_map in enumerate(slices)
            ]
            projection, offset, num_tables = _process_quantized_column(
                name, specs, offset, num_tables, slice_fixed, slice_variables
            )
            fields.append(projection)
        else:
            plains = [
                _require_plain(slice_map[name], f"Item {index} field {name!r}")
                for index, slice_map in enumerate(slices)
            ]
            field_spec = _infer_plain_field(name, plains, offset)
            offset = align_up(offset + field_spec.field_bytes)
            for index, source in enumerate(plains):
                slice_fixed[index].append((field_spec.offset, source))
            fields.append(field_spec)

    stride_bytes = max(FIELD_ALIGNMENT, align_up(offset))
    layout = SliceLayout(tuple(fields), stride_bytes, num_tables)
    with torch.inference_mode(False):
        build_weight_views(
            torch.empty((2, stride_bytes), dtype=torch.uint8, device="meta"),
            layout,
            payload_slabs=tuple(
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
    for field_spec in layout.fields:
        if isinstance(field_spec, PackedField):
            parts.append(("plain", field_spec.name, field_spec.dtype, field_spec.shape, field_spec.offset))
        else:
            assert isinstance(field_spec, _QuantizedProjectionLayout)
            metadata = build_quantized_metadata_key(field_spec.metadata)
            fixed = tuple(
                (field_name, field.dtype, field.shape, field.offset)
                for field_name, field in field_spec.fixed_fields
            )
            parts.append(
                (
                    "quantized",
                    field_spec.name,
                    field_spec.weight_type,
                    metadata,
                    fixed,
                    field_spec.variable_fields,
                )
            )
    return tuple(parts)


def validate_slice_module(
    slice_path: str,
    bound_weights: Sequence[BoundSliceWeight],
    resident_slices: tuple[int, ...],
    parameter_names: set[str],
) -> tuple[SliceLayout, list[ValidatedSlice], tuple[SliceTarget, ...], tuple[tuple[str, str], ...]]:
    if not bound_weights:
        raise ValueError(
            f"offload_slices module {slice_path!r} must have at least 1 bound weight in weights."
        )
    per_field: list[tuple[str, tuple[CheckpointValue, ...]]] = []
    relative_targets: list[SliceTarget] = []
    aliases: list[tuple[str, str]] = []
    num_slices: int | None = None
    for bound in bound_weights:
        unbound = _unbind_slice_source(bound.full_name, bound.source)
        if num_slices is None:
            num_slices = len(unbound)
        elif len(unbound) != num_slices:
            raise ValueError(
                f"offload_slices module {slice_path!r} weight {bound.full_name!r} has "
                f"{len(unbound)} slices != expected {num_slices}."
            )
        per_field.append((bound.relative_name, unbound))
        relative_targets.append(
            (
                bound.relative_name,
                bound.targets,
                tuple(bound.current_tensor.shape),
                bound.current_tensor.dtype,
            )
        )
        aliases.extend((alias_name, bound.relative_name) for alias_name in bound.alias_names)
        parameter_names.add(bound.full_name)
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
