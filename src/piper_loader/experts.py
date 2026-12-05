"""1-DMA packed MoE `ExpertPool`: unified full-VRAM & mapped-host CUDA/HIP Graphs + prefill scratch."""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch
from piper_kernels.weights import QuantizedWeight

from . import _core
from .checkpoint import MAX_CPU_VALIDATED_SLOT_BYTES, FileSlice, QuantizedSpec, WeightSource
from .host_store import (
    HostStore,
    TicketRing,
    current_stream_handle,
    resolve_device,
    resolve_ticket_ring,
)

_FIELD_ALIGN = 64

SlotFieldSpec = int | tuple[torch.dtype, Sequence[int]]
ExpertProjectionSource = WeightSource | QuantizedSpec | QuantizedWeight


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    return value


def _source_meta(src: WeightSource) -> tuple[torch.dtype, tuple[int, ...]]:
    if isinstance(src, FileSlice):
        return src.dtype, src.shape
    return src.dtype, tuple(int(d) for d in src.shape)


def _is_plain_source(value: object) -> bool:
    return isinstance(value, FileSlice) or (
        isinstance(value, torch.Tensor) and not isinstance(value, QuantizedWeight)
    )


def _normalize_quantized_source(
    value: QuantizedSpec | QuantizedWeight,
    *,
    label: str,
) -> QuantizedSpec:
    if isinstance(value, QuantizedWeight):
        storage_map, metadata = value.as_storage()
        return QuantizedSpec(
            wrapper_type=type(value),
            storage=storage_map,
            metadata=dict(metadata),
        )
    if value.active_type is not None and value.active_type is not value.wrapper_type:
        raise ValueError(
            f"{label} specifies active_type={value.active_type.__name__} != "
            f"wrapper_type={value.wrapper_type.__name__}; ExpertPool slabs wrap weights "
            "directly via from_slab() without transcoding."
        )
    return value


def _build_field_spec(name: str, desc: SlotFieldSpec, offset: int) -> FieldSpec:
    if isinstance(desc, int):
        if isinstance(desc, bool) or desc <= 0:
            raise ValueError(f"Field {name!r} max_bytes must be a positive int.")
        return FieldSpec(
            name=name,
            dtype=torch.uint8,
            shape=(desc,),
            variable_bytes=True,
            nbytes=desc,
            record_offset=offset,
        )
    dtype, raw_shape = desc
    shape = tuple(int(d) for d in raw_shape)
    elems = 1
    for d in shape:
        if d <= 0:
            raise ValueError(f"Field {name!r} shape dims must be > 0; got {shape}.")
        elems *= d
    return FieldSpec(
        name=name,
        dtype=dtype,
        shape=shape,
        variable_bytes=False,
        nbytes=elems * dtype.itemsize,
        record_offset=offset,
    )


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One packed storage field inside a 1-DMA expert record."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    variable_bytes: bool
    nbytes: int
    record_offset: int


@dataclass(frozen=True, slots=True)
class QuantizedFieldSpec:
    """Format-agnostic descriptor for one quantized projection inside a :class:`SlotSchema`."""

    wrapper_type: type[QuantizedWeight]
    slots: Mapping[str, SlotFieldSpec]
    metadata: Mapping[str, Any]


SlotEntrySpec = SlotFieldSpec | QuantizedFieldSpec


@dataclass(frozen=True, slots=True)
class _QuantizedProjectionLayout:
    name: str
    wrapper_type: type[QuantizedWeight]
    raw_metadata: Mapping[str, Any]
    canonical_metadata: Mapping[str, Any]
    slot_fields: tuple[tuple[str, FieldSpec], ...]
    field_offsets: Mapping[str, int]
    slot_shapes: Mapping[str, tuple[int, ...]]
    has_variable_bytes: bool
    cpu_validated_slots: tuple[str, ...]


def _probe_quantized_projection(
    wrapper_type: type[QuantizedWeight],
    record_stride: int,
    field_offsets: Mapping[str, int],
    slot_shapes: Mapping[str, tuple[int, ...]],
    metadata: Mapping[str, Any],
) -> tuple[Mapping[str, Any], int, int]:
    """Validate `from_slab` on zero-VRAM `meta` slabs and measure auxiliary per-slot VRAM bytes."""
    with torch.inference_mode(False):
        slab1 = torch.empty((1, record_stride), dtype=torch.uint8, device="meta")
        slab2 = torch.empty((2, record_stride), dtype=torch.uint8, device="meta")
        w1 = wrapper_type.from_slab(slab1, field_offsets, slot_shapes, dict(metadata))
        w2 = wrapper_type.from_slab(slab2, field_offsets, slot_shapes, dict(metadata))
    s1, canonical_meta = w1.as_storage()
    s2, _ = w2.as_storage()
    extra1 = sum(int(t.numel() * t.element_size()) for k, t in s1.items() if k not in field_offsets)
    extra2 = sum(int(t.numel() * t.element_size()) for k, t in s2.items() if k not in field_offsets)
    per_slot = max(0, extra2 - extra1)
    base = max(0, extra1 - per_slot)
    return MappingProxyType(dict(canonical_meta)), per_slot, base


def _infer_plain_field_desc(
    proj_name: str,
    sources: Sequence[WeightSource],
) -> SlotFieldSpec:
    first_dtype, first_shape = _source_meta(sources[0])
    all_shapes: list[tuple[int, ...]] = [first_shape]
    for idx, src in enumerate(sources[1:], start=1):
        dt, sh = _source_meta(src)
        if dt is not first_dtype:
            raise ValueError(
                f"Expert {idx} field {proj_name!r} dtype {dt} != expert 0 dtype {first_dtype}."
            )
        all_shapes.append(sh)
    if all(sh == first_shape for sh in all_shapes):
        return (first_dtype, first_shape)
    if first_dtype is torch.uint8 and all(len(sh) == 1 and sh[0] > 0 for sh in all_shapes):
        return max(sh[0] for sh in all_shapes)
    raise ValueError(
        f"Field {proj_name!r} has inconsistent shapes across experts (first={first_shape}, "
        f"dtype={first_dtype}); only 1-D uint8 fields may vary in byte length."
    )


def _upgrade_slab_wide_variable_slots(
    wrapper_type: type[QuantizedWeight],
    slots: dict[str, SlotFieldSpec],
    metadata: Mapping[str, Any],
) -> None:
    """Mark 1-D uint8 slots as `variable_bytes` when `from_slab` flattens them across the slab."""
    candidates = [
        name
        for name, desc in slots.items()
        if isinstance(desc, tuple) and desc[0] is torch.uint8 and len(desc[1]) == 1
    ]
    if not candidates:
        return
    offset = 0
    trial_offsets: dict[str, int] = {}
    trial_shapes: dict[str, tuple[int, ...]] = {}
    for name, desc in slots.items():
        fspec = _build_field_spec(name, desc, offset)
        trial_offsets[name] = fspec.record_offset
        trial_shapes[name] = fspec.shape
        offset = _align_up(offset + fspec.nbytes, _FIELD_ALIGN)
    trial_stride = max(_FIELD_ALIGN, offset)
    with torch.inference_mode(False):
        slab2 = torch.empty((2, trial_stride), dtype=torch.uint8, device="meta")
        w2 = wrapper_type.from_slab(slab2, trial_offsets, trial_shapes, dict(metadata))
    s2, _ = w2.as_storage()
    for name in candidates:
        t = s2.get(name)
        if t is not None and t.dtype is torch.uint8 and t.ndim == 1 and int(t.numel()) == 2 * trial_stride:
            desc = slots[name]
            assert isinstance(desc, tuple)
            slots[name] = int(desc[1][0])


def _infer_quantized_field_spec(
    proj_name: str,
    specs: Sequence[QuantizedSpec],
) -> QuantizedFieldSpec:
    first = specs[0]
    wrapper_type = first.wrapper_type
    if not (isinstance(wrapper_type, type) and issubclass(wrapper_type, QuantizedWeight)):
        raise TypeError(
            f"Projection {proj_name!r} wrapper_type must be a QuantizedWeight subclass; "
            f"got {wrapper_type!r}."
        )
    slot_names = tuple(first.storage.keys())
    if not slot_names:
        raise ValueError(f"Projection {proj_name!r} storage mapping must be non-empty.")
    slot_name_set = set(slot_names)
    first_meta = dict(first.metadata)
    for idx, spec in enumerate(specs[1:], start=1):
        if spec.wrapper_type is not wrapper_type:
            raise ValueError(
                f"Expert {idx} projection {proj_name!r} wrapper_type {spec.wrapper_type.__name__} "
                f"!= expert 0 wrapper_type {wrapper_type.__name__}."
            )
        if set(spec.storage.keys()) != slot_name_set:
            raise ValueError(
                f"Expert {idx} projection {proj_name!r} storage slots {sorted(spec.storage.keys())} "
                f"!= expert 0 slots {sorted(slot_name_set)}."
            )
        if dict(spec.metadata) != first_meta:
            raise ValueError(
                f"Expert {idx} projection {proj_name!r} metadata {dict(spec.metadata)!r} "
                f"!= expert 0 metadata {first_meta!r}."
            )
    slots: dict[str, SlotFieldSpec] = {}
    for sname in slot_names:
        slot_sources = [spec.storage[sname] for spec in specs]
        slots[sname] = _infer_plain_field_desc(f"{proj_name}.{sname}", slot_sources)
    _upgrade_slab_wide_variable_slots(wrapper_type, slots, first_meta)
    return QuantizedFieldSpec(wrapper_type=wrapper_type, slots=slots, metadata=first_meta)


def _layout_quantized_slots(
    name: str,
    desc: QuantizedFieldSpec,
    offset: int,
    seen_flat: set[str],
    flat_specs: list[FieldSpec],
) -> tuple[tuple[tuple[str, FieldSpec], ...], int]:
    if not (isinstance(desc.wrapper_type, type) and issubclass(desc.wrapper_type, QuantizedWeight)):
        raise TypeError(
            f"Field {name!r} wrapper_type must be a QuantizedWeight subclass; "
            f"got {desc.wrapper_type!r}."
        )
    if not desc.slots:
        raise ValueError(f"Quantized field {name!r} requires at least one storage slot.")
    slot_fields: list[tuple[str, FieldSpec]] = []
    for slot_name, slot_desc in desc.slots.items():
        flat_name = f"{name}.{slot_name}"
        if flat_name in seen_flat:
            raise ValueError(f"Duplicate packed field name {flat_name!r} in SlotSchema.")
        seen_flat.add(flat_name)
        fspec = _build_field_spec(flat_name, slot_desc, offset)
        flat_specs.append(fspec)
        slot_fields.append((slot_name, fspec))
        offset = _align_up(offset + fspec.nbytes, _FIELD_ALIGN)
    return tuple(slot_fields), offset


class SlotSchema:
    """Contiguous 1-DMA packed record layout for an :class:`ExpertPool`.

    Accepts plain tensor descriptors (`(torch.dtype, shape)` or `int` `max_bytes`
    for variable-byte `uint8` drawers) and format-agnostic :class:`QuantizedFieldSpec`
    descriptors backed by `piper_kernels.weights.QuantizedWeight.from_slab()`.
    All fields are laid out at 64-byte-aligned offsets inside a single
    `record_stride` byte record so every expert miss stages in **1 single GPU DMA**.
    """

    def __init__(self, fields: Mapping[str, SlotEntrySpec]) -> None:
        if not fields:
            raise ValueError("SlotSchema requires at least one field.")
        flat_specs: list[FieldSpec] = []
        seen_flat: set[str] = set()
        pending_entries: list[
            FieldSpec | tuple[str, QuantizedFieldSpec, tuple[tuple[str, FieldSpec], ...]]
        ] = []
        offset = 0

        for name, desc in fields.items():
            if isinstance(desc, QuantizedFieldSpec):
                slot_fields_t, offset = _layout_quantized_slots(
                    name, desc, offset, seen_flat, flat_specs
                )
                pending_entries.append((name, desc, slot_fields_t))
            else:
                if name in seen_flat:
                    raise ValueError(f"Duplicate packed field name {name!r} in SlotSchema.")
                seen_flat.add(name)
                fspec = _build_field_spec(name, desc, offset)
                flat_specs.append(fspec)
                pending_entries.append(fspec)
                offset = _align_up(offset + fspec.nbytes, _FIELD_ALIGN)

        record_stride = max(_FIELD_ALIGN, offset)
        entries: list[FieldSpec | _QuantizedProjectionLayout] = []
        extra_per_slot = 0
        extra_base = 0
        for item in pending_entries:
            if isinstance(item, FieldSpec):
                entries.append(item)
                continue
            name, qdesc, slot_fields_t = item
            field_offsets = MappingProxyType({sn: fs.record_offset for sn, fs in slot_fields_t})
            slot_shapes = MappingProxyType({sn: fs.shape for sn, fs in slot_fields_t})
            raw_meta = MappingProxyType(dict(qdesc.metadata))
            canon_meta, per_slot, base = _probe_quantized_projection(
                qdesc.wrapper_type,
                record_stride,
                field_offsets,
                slot_shapes,
                raw_meta,
            )
            extra_per_slot += per_slot
            extra_base += base
            entries.append(
                _QuantizedProjectionLayout(
                    name=name,
                    wrapper_type=qdesc.wrapper_type,
                    raw_metadata=raw_meta,
                    canonical_metadata=canon_meta,
                    slot_fields=slot_fields_t,
                    field_offsets=field_offsets,
                    slot_shapes=slot_shapes,
                    has_variable_bytes=any(fs.variable_bytes for _, fs in slot_fields_t),
                    cpu_validated_slots=tuple(getattr(qdesc.wrapper_type, "cpu_validated_slots", ())),
                )
            )

        self.fields: tuple[FieldSpec, ...] = tuple(flat_specs)
        self.field_by_name: Mapping[str, FieldSpec] = MappingProxyType({f.name: f for f in flat_specs})
        self.view_names: tuple[str, ...] = tuple(e.name for e in entries)
        self.record_stride: int = record_stride
        self.extra_vram_bytes_per_slot: int = extra_per_slot
        self.extra_vram_base_bytes: int = extra_base
        self._entries: tuple[FieldSpec | _QuantizedProjectionLayout, ...] = tuple(entries)

    @classmethod
    def from_experts(
        cls,
        experts: Iterable[Mapping[str, ExpertProjectionSource]],
    ) -> SlotSchema:
        """Infer a 64B-aligned 1-DMA :class:`SlotSchema` from dense or quantized expert dicts."""
        expert_list = list(experts)
        if not expert_list:
            raise ValueError("SlotSchema.from_experts() requires at least one expert.")
        proj_names = tuple(expert_list[0].keys())
        if not proj_names:
            raise ValueError("SlotSchema.from_experts() requires non-empty expert mappings.")
        proj_name_set = set(proj_names)
        for idx, emap in enumerate(expert_list[1:], start=1):
            if set(emap.keys()) != proj_name_set:
                raise ValueError(
                    f"Expert {idx} keys {sorted(emap.keys())} != expert 0 keys {sorted(proj_name_set)}."
                )

        inferred: dict[str, SlotEntrySpec] = {}
        for proj_name in proj_names:
            first_val = expert_list[0][proj_name]
            if _is_plain_source(first_val):
                plain_sources: list[WeightSource] = []
                for idx, emap in enumerate(expert_list):
                    val = emap[proj_name]
                    if not _is_plain_source(val):
                        raise TypeError(
                            f"Expert {idx} field {proj_name!r} expected Tensor or FileSlice; "
                            f"got {type(val).__name__}."
                        )
                    assert isinstance(val, (FileSlice, torch.Tensor))
                    plain_sources.append(val)
                inferred[proj_name] = _infer_plain_field_desc(proj_name, plain_sources)
            elif isinstance(first_val, (QuantizedSpec, QuantizedWeight)):
                q_specs: list[QuantizedSpec] = []
                for idx, emap in enumerate(expert_list):
                    val = emap[proj_name]
                    if not isinstance(val, (QuantizedSpec, QuantizedWeight)):
                        raise TypeError(
                            f"Expert {idx} projection {proj_name!r} expected QuantizedSpec or "
                            f"QuantizedWeight; got {type(val).__name__}."
                        )
                    q_specs.append(
                        _normalize_quantized_source(val, label=f"Expert {idx} projection {proj_name!r}")
                    )
                inferred[proj_name] = _infer_quantized_field_spec(proj_name, q_specs)
            else:
                raise TypeError(
                    f"Expert 0 field {proj_name!r} must be a Tensor, FileSlice, QuantizedSpec, "
                    f"or QuantizedWeight; got {type(first_val).__name__}."
                )
        return cls(inferred)


def _read_bounded_cpu_slot(src: WeightSource, name: str) -> torch.Tensor:
    if src.nbytes > MAX_CPU_VALIDATED_SLOT_BYTES:
        raise ValueError(
            f"Expert metadata field {name!r} byte size ({src.nbytes}) exceeds "
            f"max_bytes limit ({MAX_CPU_VALIDATED_SLOT_BYTES})."
        )
    if isinstance(src, FileSlice):
        return src.read_cpu(max_bytes=MAX_CPU_VALIDATED_SLOT_BYTES)
    if src.device.type != "cpu":
        raise ValueError(f"Host tensor {name!r} must live on CPU; got {src.device}.")
    if src.requires_grad:
        raise ValueError(f"Host tensor {name!r} must be frozen (requires_grad=False).")
    return src.detach().contiguous()


def _make_plain_strided_view(slab_u8: torch.Tensor, f: FieldSpec) -> torch.Tensor:
    num_slots, stride_bytes = int(slab_u8.shape[0]), int(slab_u8.shape[1])
    elem_bytes = f.dtype.itemsize
    if f.record_offset % elem_bytes != 0 or stride_bytes % elem_bytes != 0:
        raise ValueError(
            f"Field {f.name!r} alignment incompatible with dtype {f.dtype} ({elem_bytes}B)."
        )
    typed_flat = slab_u8.view(-1).view(f.dtype)
    start_elem = f.record_offset // elem_bytes
    slot_stride_elem = stride_bytes // elem_bytes
    inner_strides: list[int] = [1] * len(f.shape)
    acc = 1
    for i in range(len(f.shape) - 1, -1, -1):
        inner_strides[i] = acc
        acc *= f.shape[i]
    return torch.as_strided(
        typed_flat,
        size=(num_slots, *f.shape),
        stride=(slot_stride_elem, *inner_strides),
        storage_offset=start_elem,
    )


def _make_slab_views(slab_u8: torch.Tensor, schema: SlotSchema) -> Mapping[str, torch.Tensor]:
    """Build zero-copy per-projection views over a `[num_slots, record_stride]` uint8 slab."""
    views: dict[str, torch.Tensor] = {}
    for entry in schema._entries:
        if isinstance(entry, FieldSpec):
            views[entry.name] = _make_plain_strided_view(slab_u8, entry)
        else:
            views[entry.name] = entry.wrapper_type.from_slab(
                slab_u8,
                entry.field_offsets,
                entry.slot_shapes,
                dict(entry.raw_metadata),
            )
    return MappingProxyType(views)


def _validate_plain_field(
    idx: int,
    spec: FieldSpec,
    val: object,
) -> tuple[int, WeightSource]:
    if not _is_plain_source(val):
        raise TypeError(
            f"Expert {idx} field {spec.name!r} expected Tensor or FileSlice; got {type(val).__name__}."
        )
    assert isinstance(val, (FileSlice, torch.Tensor))
    nbytes = val.nbytes
    if spec.variable_bytes:
        if nbytes == 0 or nbytes > spec.nbytes:
            raise ValueError(
                f"Expert {idx} field {spec.name!r} nbytes={nbytes} outside [1, {spec.nbytes}]."
            )
    elif nbytes != spec.nbytes:
        raise ValueError(f"Expert {idx} field {spec.name!r} nbytes={nbytes} != {spec.nbytes}.")
    return (spec.record_offset, val)


def _validate_quantized_slots(
    idx: int,
    proj: _QuantizedProjectionLayout,
    spec: QuantizedSpec,
) -> tuple[list[tuple[int, WeightSource]], dict[str, tuple[torch.dtype, tuple[int, ...]]]]:
    packed: list[tuple[int, WeightSource]] = []
    meta_shapes: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {}
    for slot_name, fspec in proj.slot_fields:
        src = spec.storage[slot_name]
        if not _is_plain_source(src):
            raise TypeError(
                f"Expert {idx} slot {fspec.name!r} expected Tensor or FileSlice; "
                f"got {type(src).__name__}."
            )
        dt, sh = _source_meta(src)
        if dt is not fspec.dtype:
            raise ValueError(f"Expert {idx} slot {fspec.name!r} dtype {dt} != {fspec.dtype}.")
        if fspec.variable_bytes:
            if len(sh) != 1 or src.nbytes == 0 or src.nbytes > fspec.nbytes:
                raise ValueError(
                    f"Expert {idx} slot {fspec.name!r} shape={sh} nbytes={src.nbytes} "
                    f"outside 1-D [1, {fspec.nbytes}]."
                )
        elif sh != fspec.shape:
            raise ValueError(f"Expert {idx} slot {fspec.name!r} shape {sh} != {fspec.shape}.")
        meta_shapes[slot_name] = (dt, sh)
        packed.append((fspec.record_offset, src))
    return packed, meta_shapes


def _validate_quantized_projection(
    idx: int,
    proj: _QuantizedProjectionLayout,
    val: object,
) -> tuple[list[tuple[int, WeightSource]], dict[str, torch.Tensor]]:
    if not isinstance(val, (QuantizedSpec, QuantizedWeight)):
        raise TypeError(
            f"Expert {idx} projection {proj.name!r} expected QuantizedSpec or QuantizedWeight; "
            f"got {type(val).__name__}."
        )
    spec = _normalize_quantized_source(val, label=f"Expert {idx} projection {proj.name!r}")
    if spec.wrapper_type is not proj.wrapper_type:
        raise ValueError(
            f"Expert {idx} projection {proj.name!r} wrapper_type {spec.wrapper_type.__name__} "
            f"!= schema wrapper_type {proj.wrapper_type.__name__}."
        )
    expected_slots = set(proj.field_offsets.keys())
    if set(spec.storage.keys()) != expected_slots:
        raise ValueError(
            f"Expert {idx} projection {proj.name!r} storage slots {sorted(spec.storage.keys())} "
            f"!= schema slots {sorted(expected_slots)}."
        )

    packed, meta_shapes = _validate_quantized_slots(idx, proj, spec)
    raw_meta = dict(spec.metadata)
    meta_matches = raw_meta == dict(proj.raw_metadata) or raw_meta == dict(proj.canonical_metadata)
    cpu_slots = {
        slot_name: _read_bounded_cpu_slot(spec.storage[slot_name], f"{proj.name}.{slot_name}")
        for slot_name in proj.cpu_validated_slots
        if slot_name in spec.storage
    }

    if not meta_matches or proj.has_variable_bytes or cpu_slots:
        with torch.inference_mode(False):
            meta_tensors = {
                sn: torch.empty(sh, dtype=dt, device="meta")
                for sn, (dt, sh) in meta_shapes.items()
            }
            shell_2d = proj.wrapper_type.from_storage(meta_tensors, raw_meta)
        if not meta_matches:
            _, canon_meta = shell_2d.as_storage()
            if dict(canon_meta) != dict(proj.canonical_metadata):
                raise ValueError(
                    f"Expert {idx} projection {proj.name!r} metadata {raw_meta!r} "
                    f"!= schema metadata {dict(proj.raw_metadata)!r}."
                )
        if cpu_slots:
            shell_2d.validate_cpu_slots(cpu_slots)
    return packed, cpu_slots


@dataclass(frozen=True, slots=True)
class ExpertViews:
    """Stable VRAM and/or GPU-mapped pinned host views & slot maps (CUDA/HIP Graph safe)."""

    vram_views: Mapping[str, torch.Tensor] | None
    host_views: Mapping[str, torch.Tensor] | None
    vram_slot_maps: Mapping[Hashable, torch.Tensor]
    host_slot_maps: Mapping[Hashable, torch.Tensor]
    hit_counts: Mapping[Hashable, torch.Tensor]
    vram_slab: torch.Tensor | None
    host_slab: torch.Tensor | None
    record_stride: int


@dataclass(frozen=True, slots=True)
class ExpertWave:
    """One ready wave of VRAM-resident or prefill-scratch experts."""

    index: int
    group_id: Hashable
    expert_ids: tuple[int, ...]
    slot_ids: tuple[int, ...]
    expert_to_slot: torch.Tensor
    views: Mapping[str, torch.Tensor]
    is_hit_wave: bool
    in_scratch: bool


class ExpertPool:
    """Exclusive VRAM + GPU-mapped pinned host MoE expert pool with prefill scratch streaming."""

    def __init__(
        self,
        host: HostStore,
        schema: SlotSchema,
        *,
        device: torch.device | str = "cuda",
        policy: str = "s3_fifo",
        tickets: TicketRing | None = None,
    ) -> None:
        self.host = host
        self.schema = schema
        self.device = resolve_device(device)
        self.tickets = resolve_ticket_ring(host, self.device, tickets)
        if self.device.type == "cuda":
            with self._device_ctx():
                self._copy_stream_obj: Any = torch.cuda.Stream(device=self.device)
        else:
            self._copy_stream_obj = None

        self._vram_slab: torch.Tensor | None = None
        self._scratch: torch.Tensor | None = None
        self._host_slab: torch.Tensor | None = None
        self._vram_views: Mapping[str, torch.Tensor] | None = None
        self._scratch_views: Mapping[str, torch.Tensor] | None = None
        self._host_views: Mapping[str, torch.Tensor] | None = None
        self._vram_maps_buf: torch.Tensor | None = None
        self._host_maps_buf: torch.Tensor | None = None
        self._hit_counts_buf: torch.Tensor | None = None
        self._vram_slot_maps: dict[Hashable, torch.Tensor] = {}
        self._host_slot_maps: dict[Hashable, torch.Tensor] = {}
        self._hit_counts: dict[Hashable, torch.Tensor] = {}

        self._group_id_to_int: dict[Hashable, int] = {}
        self._group_slices: dict[Hashable, tuple[int, int]] = {}
        self._total_experts: int = 0

        self._raw = _core.ExpertPool(
            host._raw,
            self.tickets._raw,
            schema.record_stride,
            policy,
        )

    def _device_ctx(self) -> contextlib.AbstractContextManager[Any]:
        return (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )

    @property
    def is_loaded(self) -> bool:
        return self._vram_slab is not None or self._host_slab is not None

    @property
    def is_all_vram(self) -> bool:
        return self._vram_slab is not None and self._host_slab is None

    @property
    def max_slots(self) -> int:
        return 0 if self._vram_slab is None else int(self._vram_slab.shape[0])

    @property
    def host_slots(self) -> int:
        return 0 if self._host_slab is None else int(self._host_slab.shape[0])

    @property
    def scratch_slots(self) -> int:
        return 0 if self._scratch is None else int(self._scratch.shape[0])

    @property
    def total_registered_experts(self) -> int:
        return self._total_experts

    @property
    def slot_map_bytes(self) -> int:
        return self._total_experts * 4

    def _vram_bytes_for(self, target_slots: int, scratch_slots: int) -> int:
        cold = max(0, self._total_experts - target_slots)
        is_hybrid = target_slots > 0 and cold > 0
        host_slots = cold + 1 if is_hybrid else cold
        map_mult = 3 if is_hybrid else 1
        active_slabs = int(target_slots > 0) + int(scratch_slots > 0) + int(host_slots > 0)
        return (
            (target_slots + scratch_slots) * self.schema.record_stride
            + map_mult * self.slot_map_bytes
            + (target_slots + scratch_slots + host_slots) * self.schema.extra_vram_bytes_per_slot
            + active_slabs * self.schema.extra_vram_base_bytes
        )

    @property
    def vram_bytes(self) -> int:
        if not self.is_loaded:
            return 0
        return self._vram_bytes_for(self.max_slots, self.scratch_slots)

    @property
    def mapped_host_bytes(self) -> int:
        return self.host_slots * self.schema.record_stride

    @property
    def vram_views(self) -> Mapping[str, torch.Tensor] | None:
        return self._vram_views

    @property
    def host_views(self) -> Mapping[str, torch.Tensor] | None:
        return self._host_views

    @property
    def scratch_views(self) -> Mapping[str, torch.Tensor] | None:
        return self._scratch_views

    @property
    def vram_slab(self) -> torch.Tensor | None:
        return self._vram_slab

    @property
    def host_slab(self) -> torch.Tensor | None:
        return self._host_slab

    @property
    def record_stride(self) -> int:
        return self.schema.record_stride

    @property
    def vram_slot_maps(self) -> Mapping[Hashable, torch.Tensor]:
        """Live device `int32[num_experts]` tables for VRAM slots (empty in 0-VRAM mode)."""
        return MappingProxyType(self._vram_slot_maps)

    @property
    def host_slot_maps(self) -> Mapping[Hashable, torch.Tensor]:
        """Live complementary device `int32[num_experts]` tables for mapped-host slots."""
        return MappingProxyType(self._host_slot_maps)

    @property
    def hit_counts(self) -> Mapping[Hashable, torch.Tensor]:
        """Live device `int32[num_experts]` hit counters consumed and zeroed by `promote()`."""
        return MappingProxyType(self._hit_counts)

    def _copy_stream_handle(self) -> int:
        return int(self._copy_stream_obj.cuda_stream) if self._copy_stream_obj is not None else 2

    def _compute_stream_handle(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def _slice_flat(self, buf: torch.Tensor | None) -> dict[Hashable, torch.Tensor]:
        if buf is None:
            return {}
        return {name: buf[off : off + cnt] for name, (off, cnt) in self._group_slices.items()}

    def slots_for_budget(
        self,
        vram_budget: int,
        *,
        scratch_slots: int = 0,
        cap_to_registered: bool = True,
    ) -> int:
        """Compute how many main VRAM slab slots fit in `vram_budget`."""
        budget = _require_int(vram_budget, "vram_budget")
        sc = _require_int(scratch_slots, "scratch_slots")
        if budget < 0:
            raise ValueError(f"vram_budget must be >= 0; got {budget}.")
        if sc < 0:
            raise ValueError(f"scratch_slots must be >= 0; got {sc}.")
        stride = self.schema.record_stride
        off = self.schema.extra_vram_bytes_per_slot
        base = self.schema.extra_vram_base_bytes
        slot_unit = stride + off
        total = self._total_experts
        if total > 0 and budget >= self._vram_bytes_for(total, sc):
            if cap_to_registered:
                return total
            full_slabs = 1 + int(sc > 0)
            return (budget - sc * slot_unit - self.slot_map_bytes - full_slabs * base) // slot_unit
        if total == 0:
            full_slabs = 1 + int(sc > 0)
            avail = budget - sc * slot_unit - full_slabs * base
            return 0 if avail <= 0 else avail // slot_unit
        hybrid_slabs = 2 + int(sc > 0)
        avail = (
            budget
            - sc * slot_unit
            - 3 * self.slot_map_bytes
            - (total + 1) * off
            - hybrid_slabs * base
        )
        if avail <= 0:
            return 0
        return min(total - 1, avail // stride)

    def _resolve_target_slots(
        self,
        *,
        max_slots: int | None,
        vram_budget: int | None,
        sc: int,
    ) -> int:
        total = self._total_experts
        if total <= 0:
            raise ValueError("ExpertPool.load() requires at least one registered group.")
        if max_slots is not None:
            target = _require_int(max_slots, "max_slots")
            if target < 0:
                raise ValueError(f"max_slots must be >= 0; got {target}.")
            return target
        if vram_budget is not None:
            budget = _require_int(vram_budget, "vram_budget")
            target = self.slots_for_budget(budget, scratch_slots=sc)
            min_bytes = self._vram_bytes_for(target, sc)
            if budget < min_bytes:
                raise ValueError(
                    f"vram_budget={budget} cannot fit slot maps/scratch ({min_bytes}B required)."
                )
            return target
        return total

    def load(
        self,
        *,
        max_slots: int | None = None,
        vram_budget: int | None = None,
        scratch_slots: int = 0,
    ) -> int:
        """Allocate VRAM, optional scratch, and automatic mapped-host fallback slabs.

        Unloads any existing slabs first (zero 2x peak VRAM spike). Experts that
        fit in VRAM are loaded directly into the VRAM slab; any remaining experts
        are placed exclusively in a single GPU-mapped pinned host slab (`1.0x`
        placement + 1 spare slot for zero-memcpy `promote()` swaps).

        Returns the number of allocated main VRAM slab slots (`0` in 0-VRAM mode).
        """
        if max_slots is not None and vram_budget is not None:
            raise ValueError("Specify at most one of max_slots or vram_budget.")
        sc = _require_int(scratch_slots, "scratch_slots")
        if sc < 0:
            raise ValueError(f"scratch_slots must be >= 0; got {sc}.")

        target_slots = self._resolve_target_slots(
            max_slots=max_slots, vram_budget=vram_budget, sc=sc
        )
        cold = max(0, self._total_experts - target_slots)
        is_hybrid = target_slots > 0 and cold > 0
        host_slots = cold + 1 if is_hybrid else cold

        if host_slots > 0:
            if self.device.type == "cpu" and self.host.runtime.backend != "fake":
                raise ValueError("Mapped host fallback on device='cpu' requires GpuRuntime.fake().")
            if self.device.type == "cuda" and self.host.runtime.backend == "fake":
                raise ValueError("Mapped host fallback on CUDA/HIP requires a real GpuRuntime.")

        if self.is_loaded or bool(self._raw.stats()["poisoned"]):
            self.unload()

        stride = self.schema.record_stride
        dev_idx = 0 if self.device.type != "cuda" else int(self.device.index or 0)
        host_buf = (
            self.host.runtime.alloc_mapped_host(host_slots * stride) if host_slots > 0 else None
        )

        with torch.inference_mode(False), self._device_ctx():
            new_slab = (
                torch.empty((target_slots, stride), dtype=torch.uint8, device=self.device)
                if target_slots > 0
                else None
            )
            new_scratch = (
                torch.empty((sc, stride), dtype=torch.uint8, device=self.device) if sc > 0 else None
            )
            new_host_slab = (
                torch.from_dlpack(host_buf.as_dlpack(dev_idx)).view(host_slots, stride)
                if host_buf is not None
                else None
            )
            new_vram_views = None if new_slab is None else _make_slab_views(new_slab, self.schema)
            new_scratch_views = (
                None if new_scratch is None else _make_slab_views(new_scratch, self.schema)
            )
            new_host_views = (
                None if new_host_slab is None else _make_slab_views(new_host_slab, self.schema)
            )
            new_vram_maps_buf = (
                torch.full((self._total_experts,), -1, dtype=torch.int32, device=self.device)
                if target_slots > 0
                else None
            )
            new_host_maps_buf = (
                torch.full((self._total_experts,), -1, dtype=torch.int32, device=self.device)
                if host_slots > 0
                else None
            )
            new_hit_counts_buf = (
                torch.zeros((self._total_experts,), dtype=torch.int32, device=self.device)
                if is_hybrid
                else None
            )
            if self._copy_stream_obj is not None:
                self._copy_stream_obj.wait_stream(torch.cuda.current_stream(self.device))
                if new_scratch is not None:
                    new_scratch.record_stream(self._copy_stream_obj)

        self._raw.load(
            0 if new_slab is None else int(new_slab.data_ptr()),
            target_slots,
            0 if new_scratch is None else int(new_scratch.data_ptr()),
            sc,
            host_buf,
            host_slots,
            0 if new_vram_maps_buf is None else int(new_vram_maps_buf.data_ptr()),
            0 if new_host_maps_buf is None else int(new_host_maps_buf.data_ptr()),
            0 if new_hit_counts_buf is None else int(new_hit_counts_buf.data_ptr()),
            self._copy_stream_handle(),
        )
        self._vram_slab = new_slab
        self._scratch = new_scratch
        self._host_slab = new_host_slab
        self._vram_views = new_vram_views
        self._scratch_views = new_scratch_views
        self._host_views = new_host_views
        self._vram_maps_buf = new_vram_maps_buf
        self._host_maps_buf = new_host_maps_buf
        self._hit_counts_buf = new_hit_counts_buf
        self._vram_slot_maps = self._slice_flat(new_vram_maps_buf)
        self._host_slot_maps = self._slice_flat(new_host_maps_buf)
        self._hit_counts = self._slice_flat(new_hit_counts_buf)
        return target_slots

    def unload(self) -> None:
        """Free GPU slabs, mapped host slab, and poisoned state while keeping groups registered."""
        if not self.is_loaded and not bool(self._raw.stats()["poisoned"]):
            return
        self._raw.unload([self._compute_stream_handle(), self._copy_stream_handle()])
        self._vram_slab = None
        self._scratch = None
        self._host_slab = None
        self._vram_views = None
        self._scratch_views = None
        self._host_views = None
        self._vram_maps_buf = None
        self._host_maps_buf = None
        self._hit_counts_buf = None
        self._vram_slot_maps.clear()
        self._host_slot_maps.clear()
        self._hit_counts.clear()

    def _validate_group_experts(
        self,
        experts: Sequence[Mapping[str, ExpertProjectionSource]],
    ) -> list[list[tuple[int, WeightSource]]]:
        validated_records: list[list[tuple[int, WeightSource]]] = []
        proj_cpu_slots: dict[str, dict[str, list[torch.Tensor]]] = {}
        proj_by_name: dict[str, _QuantizedProjectionLayout] = {}

        for idx, expert_map in enumerate(experts):
            record_fields: list[tuple[int, WeightSource]] = []
            for entry in self.schema._entries:
                if entry.name not in expert_map:
                    raise ValueError(f"Expert {idx} missing schema field {entry.name!r}.")
                val = expert_map[entry.name]
                if isinstance(entry, FieldSpec):
                    record_fields.append(_validate_plain_field(idx, entry, val))
                else:
                    packed, cpu_slots = _validate_quantized_projection(idx, entry, val)
                    record_fields.extend(packed)
                    if cpu_slots:
                        proj_by_name[entry.name] = entry
                        per_slot = proj_cpu_slots.setdefault(entry.name, {})
                        for sname, tensor in cpu_slots.items():
                            per_slot.setdefault(sname, []).append(tensor)
            validated_records.append(record_fields)

        num_experts = len(experts)
        for proj_name, slot_lists in proj_cpu_slots.items():
            proj = proj_by_name[proj_name]
            with torch.inference_mode(False):
                meta_slab = torch.empty(
                    (num_experts, self.schema.record_stride), dtype=torch.uint8, device="meta"
                )
                shell_3d = proj.wrapper_type.from_slab(
                    meta_slab, proj.field_offsets, proj.slot_shapes, dict(proj.raw_metadata)
                )
            stacked_cpu = {sn: torch.stack(ts, dim=0) for sn, ts in slot_lists.items()}
            shell_3d.validate_cpu_slots(stacked_cpu)

        return validated_records

    def register_group(
        self,
        group_id: Hashable,
        experts: Sequence[Mapping[str, ExpertProjectionSource]],
    ) -> None:
        """Register one MoE layer's experts as 1-DMA packed records while unloaded."""
        if self.is_loaded:
            raise RuntimeError(
                "cannot register_group while ExpertPool is loaded; call unload() first."
            )
        if group_id in self._group_id_to_int:
            raise ValueError(f"Expert group {group_id!r} already registered.")
        if not experts:
            raise ValueError("experts must be non-empty.")

        gid = len(self._group_id_to_int)
        validated_fields = self._validate_group_experts(experts)

        weight_ids: list[int] = []
        try:
            for fields in validated_fields:
                weight_ids.append(
                    self.host.register_packed_record(self.schema.record_stride, fields)
                )
            self._raw.register_group(gid, weight_ids)
        except BaseException:
            for wid in weight_ids:
                with contextlib.suppress(Exception):
                    self.host.unregister(wid)
            raise
        self._group_id_to_int[group_id] = gid
        self._group_slices[group_id] = (self._total_experts, len(experts))
        self._total_experts += len(experts)

    def _resolve_names(self, groups: Iterable[Hashable] | None) -> list[Hashable]:
        if groups is None:
            return list(self._group_id_to_int.keys())
        names = list(dict.fromkeys(groups))
        for g in names:
            if g not in self._group_id_to_int:
                raise KeyError(g)
        return names

    @contextlib.contextmanager
    def views(self, groups: Iterable[Hashable] | None = None) -> Iterator[ExpertViews]:
        """Borrow graph-safe VRAM and/or mapped-host views & complementary slot maps.

        Performs zero GPU allocations, zero syncs, and zero per-layer Rust calls
        during forward. Between graph replays, call :meth:`promote` to swap hot
        mapped-host experts into VRAM in place without recapturing graphs.
        """
        names = self._resolve_names(groups)
        comp_s = self._compute_stream_handle()
        self._raw.begin_session()
        try:
            yield ExpertViews(
                vram_views=self._vram_views,
                host_views=self._host_views,
                vram_slot_maps=MappingProxyType(
                    {g: self._vram_slot_maps[g] for g in names if g in self._vram_slot_maps}
                ),
                host_slot_maps=MappingProxyType(
                    {g: self._host_slot_maps[g] for g in names if g in self._host_slot_maps}
                ),
                hit_counts=MappingProxyType(
                    {g: self._hit_counts[g] for g in names if g in self._hit_counts}
                ),
                vram_slab=self._vram_slab,
                host_slab=self._host_slab,
                record_stride=self.schema.record_stride,
            )
        finally:
            self._raw.end_session(comp_s)

    def promote(self, *, max_promotions: int = 8) -> int:
        """Step-boundary adaptive promotion: consume GPU `hit_counts` and swap hot host experts into VRAM."""
        limit = _require_int(max_promotions, "max_promotions")
        if limit < 0:
            raise ValueError(f"max_promotions must be >= 0; got {limit}.")
        return self._raw.promote(limit, self._copy_stream_handle(), self._compute_stream_handle())

    @contextlib.contextmanager
    def waves(
        self,
        group_id: Hashable,
        expert_ids: Sequence[int] | torch.Tensor,
    ) -> Iterator[Iterator[ExpertWave]]:
        """Prefill wave iterator: executes VRAM hits first, then streams misses via scratch."""
        gid = self._group_id_to_int[group_id]
        comp_s = self._compute_stream_handle()
        copy_s = self._copy_stream_handle()

        def _gen() -> Generator[ExpertWave]:
            ids = _normalize_expert_ids(expert_ids)
            if not ids:
                return
            hit_pairs, remaining = self._raw.acquire_vram_hits(gid, ids)
            wave_idx = 0
            if hit_pairs:
                assert self._vram_views is not None
                hit_sids = tuple(s for _, s in hit_pairs)
                try:
                    wave_map = (
                        self._vram_slot_maps[group_id]
                        if not remaining
                        else self._build_wave_map(group_id, hit_pairs)
                    )
                    yield ExpertWave(
                        index=wave_idx,
                        group_id=group_id,
                        expert_ids=tuple(e for e, _ in hit_pairs),
                        slot_ids=hit_sids,
                        expert_to_slot=wave_map,
                        views=self._vram_views,
                        is_hit_wave=True,
                        in_scratch=False,
                    )
                finally:
                    self._raw.end_session(comp_s)
                wave_idx += 1

            while remaining:
                pairs, remaining = self._raw.stage_scratch(gid, remaining, copy_s, comp_s)
                if not pairs:
                    raise RuntimeError(
                        f"No available scratch slots for group {group_id!r} experts {remaining}."
                    )
                assert self._scratch_views is not None
                sids = tuple(s for _, s in pairs)
                try:
                    yield ExpertWave(
                        index=wave_idx,
                        group_id=group_id,
                        expert_ids=tuple(e for e, _ in pairs),
                        slot_ids=sids,
                        expert_to_slot=self._build_wave_map(group_id, pairs),
                        views=self._scratch_views,
                        is_hit_wave=False,
                        in_scratch=True,
                    )
                finally:
                    self._raw.release_scratch(list(sids), comp_s)
                wave_idx += 1

        gen = _gen()
        try:
            yield gen
        finally:
            gen.close()

    def _build_wave_map(self, group_id: Hashable, pairs: Sequence[tuple[int, int]]) -> torch.Tensor:
        _, num_e = self._group_slices[group_id]
        mapping = [-1] * num_e
        for eid, sid in pairs:
            mapping[eid] = sid
        with self._device_ctx():
            return torch.tensor(mapping, dtype=torch.int32, device=self.device)

    def pin(self, group_id: Hashable, expert_ids: Sequence[int]) -> int:
        gid = self._group_id_to_int[group_id]
        return self._raw.pin_experts(gid, [int(e) for e in expert_ids])

    def unpin(self, group_id: Hashable, expert_ids: Sequence[int]) -> int:
        gid = self._group_id_to_int[group_id]
        return self._raw.unpin_experts(gid, [int(e) for e in expert_ids])

    def stats(self) -> dict[str, Any]:
        return self._raw.stats()


def _normalize_expert_ids(expert_ids: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(expert_ids, torch.Tensor):
        if expert_ids.numel() == 0:
            return []
        raw = expert_ids.detach().reshape(-1).to("cpu").tolist()
        return [int(x) for x in raw if int(x) >= 0]
    return [int(x) for x in expert_ids if int(x) >= 0]
