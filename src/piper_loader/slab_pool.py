"""1-DMA packed GPU `SlabPool`: unified full-VRAM & mapped-host CUDA/HIP Graphs + prefill scratch."""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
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
_OFFSET_ELEM_BYTES = 8  # int64 byte-offset per slot for variable-byte storage slots

SlotFieldSpec = int | tuple[torch.dtype, Sequence[int]]
SlabFieldSource = WeightSource | QuantizedSpec | QuantizedWeight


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


def _require_plain_source(value: object, *, label: str) -> WeightSource:
    if isinstance(value, FileSlice) or (
        isinstance(value, torch.Tensor) and not isinstance(value, QuantizedWeight)
    ):
        return value
    raise TypeError(f"{label} expected Tensor or FileSlice; got {type(value).__name__}.")


def _normalize_quantized_source(value: object, *, label: str) -> QuantizedSpec:
    if isinstance(value, QuantizedWeight):
        storage_map, metadata = value.as_storage()
        return QuantizedSpec(wrapper_type=type(value), storage=storage_map, metadata=dict(metadata))
    if not isinstance(value, QuantizedSpec):
        raise TypeError(
            f"{label} expected QuantizedSpec or QuantizedWeight; got {type(value).__name__}."
        )
    if value.active_type is not None and value.active_type is not value.wrapper_type:
        raise ValueError(
            f"{label} specifies active_type={value.active_type.__name__} != "
            f"wrapper_type={value.wrapper_type.__name__}; SlabPool slabs wrap weights "
            "directly via from_storage() without transcoding."
        )
    return value


def _build_field_spec(name: str, desc: SlotFieldSpec, offset: int) -> FieldSpec:
    if isinstance(desc, int):
        if isinstance(desc, bool) or desc <= 0:
            raise ValueError(f"Field {name!r} max_bytes must be a positive int.")
        return FieldSpec(name, torch.uint8, (desc,), True, desc, offset)
    dtype, raw_shape = desc
    shape = tuple(int(d) for d in raw_shape)
    elems = 1
    for d in shape:
        if d <= 0:
            raise ValueError(f"Field {name!r} shape dims must be > 0; got {shape}.")
        elems *= d
    return FieldSpec(name, dtype, shape, False, elems * dtype.itemsize, offset)


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One packed storage field inside a 1-DMA slab record."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    variable_bytes: bool
    nbytes: int
    record_offset: int


@dataclass(frozen=True, slots=True)
class _QuantizedFieldSpec:
    wrapper_type: type[QuantizedWeight]
    slots: Mapping[str, SlotFieldSpec]
    metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _QuantizedProjectionLayout:
    name: str
    wrapper_type: type[QuantizedWeight]
    metadata: Mapping[str, Any]
    fixed_slot_fields: tuple[tuple[str, FieldSpec], ...]
    variable_slots: tuple[tuple[str, str, int], ...]  # (payload_slot, offset_slot, table_idx)
    slot_names: frozenset[str]
    fixed_meta_slots: Mapping[str, torch.Tensor]
    cpu_validated_slots: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ValidatedItemRecord:
    meta_fields: list[tuple[int, WeightSource]]
    payload_fields: list[tuple[int, WeightSource]] | None
    payload_nbytes: int
    sub_offsets: list[int]


def _make_plain_strided_view(slab_u8: torch.Tensor, f: FieldSpec) -> torch.Tensor:
    num_slots, stride_bytes = int(slab_u8.shape[0]), int(slab_u8.shape[1])
    elem_bytes = f.dtype.itemsize
    if f.record_offset % elem_bytes != 0 or stride_bytes % elem_bytes != 0:
        raise ValueError(
            f"Field {f.name!r} alignment incompatible with dtype {f.dtype} ({elem_bytes}B)."
        )
    inner_strides: list[int] = [1] * len(f.shape)
    acc = 1
    for i in range(len(f.shape) - 1, -1, -1):
        inner_strides[i] = acc
        acc *= f.shape[i]
    flat = slab_u8.reshape(-1).view(f.dtype)
    base_offset = flat.storage_offset()
    offset = base_offset + (f.record_offset // elem_bytes) if num_slots > 0 and acc > 0 else base_offset
    return torch.as_strided(
        flat,
        size=(num_slots, *f.shape),
        stride=(stride_bytes // elem_bytes, *inner_strides),
        storage_offset=offset,
    )


def _wrap_quantized_slab(
    slab_u8: torch.Tensor,
    proj: _QuantizedProjectionLayout,
    *,
    payload_arena: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
) -> QuantizedWeight:
    """Wrap a 2-D `[num_slots, record_stride]` uint8 slab (+ optional payload arena) zero-copy."""
    tensors: dict[str, torch.Tensor] = {
        sn: _make_plain_strided_view(slab_u8, fspec) for sn, fspec in proj.fixed_slot_fields
    }
    if proj.variable_slots:
        if payload_arena is None or slot_offsets is None:
            raise ValueError(
                f"Projection {proj.name!r} requires payload_arena and slot_offsets."
            )
        for payload_slot, offset_slot, table_idx in proj.variable_slots:
            tensors[payload_slot] = payload_arena
            tensors[offset_slot] = slot_offsets[table_idx]
    return proj.wrapper_type.from_storage(tensors, proj.metadata)


def _validate_variable_slot_desc(flat_name: str, desc: SlotFieldSpec) -> None:
    if isinstance(desc, int):
        if isinstance(desc, bool) or desc <= 0:
            raise ValueError(f"Variable slot {flat_name!r} byte length must be > 0.")
        return
    dtype, raw_shape = desc
    shape = tuple(int(d) for d in raw_shape)
    if dtype is not torch.uint8 or len(shape) != 1 or shape[0] <= 0:
        raise ValueError(
            f"Variable storage slot {flat_name!r} must be 1-D uint8 with positive length; "
            f"got dtype={dtype}, shape={shape}."
        )


def _build_quantized_projection_layout(
    name: str,
    qdesc: _QuantizedFieldSpec,
    record_stride: int,
    fixed_slot_fields: Sequence[tuple[str, FieldSpec]],
    variable_slots: Sequence[tuple[str, str, int]],
    total_offset_tables: int,
) -> _QuantizedProjectionLayout:
    """Build and `meta`-validate a quantized projection's slab layout via `from_storage`."""
    wtype = qdesc.wrapper_type
    fixed_tuple = tuple(fixed_slot_fields)
    var_tuple = tuple(variable_slots)
    slot_names = frozenset(
        [sn for sn, _ in fixed_tuple] + [payload_slot for payload_slot, _, _ in var_tuple]
    )
    meta = MappingProxyType(dict(qdesc.metadata))
    with torch.inference_mode(False):
        fixed_meta = MappingProxyType(
            {
                sn: torch.empty(fs.shape, dtype=fs.dtype, device="meta")
                for sn, fs in fixed_tuple
            }
        )
        layout = _QuantizedProjectionLayout(
            name=name,
            wrapper_type=wtype,
            metadata=meta,
            fixed_slot_fields=fixed_tuple,
            variable_slots=var_tuple,
            slot_names=slot_names,
            fixed_meta_slots=fixed_meta,
            cpu_validated_slots=tuple(wtype.cpu_validated_slots),
        )
        _wrap_quantized_slab(
            torch.empty((2, record_stride), dtype=torch.uint8, device="meta"),
            layout,
            payload_arena=(
                torch.empty((256,), dtype=torch.uint8, device="meta") if var_tuple else None
            ),
            slot_offsets=(
                torch.empty((total_offset_tables, 2), dtype=torch.int64, device="meta")
                if var_tuple
                else None
            ),
        )
    return layout


def _infer_plain_desc(proj_name: str, sources: Sequence[WeightSource]) -> SlotFieldSpec:
    first_dt, first_sh = _source_meta(sources[0])
    max_len = first_sh[0] if len(first_sh) == 1 else 0
    same_shape = True
    for idx, src in enumerate(sources[1:], start=1):
        dt, sh = _source_meta(src)
        if dt is not first_dt:
            raise ValueError(
                f"Item {idx} field {proj_name!r} dtype {dt} != item 0 dtype {first_dt}."
            )
        if sh != first_sh:
            same_shape = False
            if first_dt is not torch.uint8 or len(first_sh) != 1 or len(sh) != 1 or sh[0] <= 0:
                raise ValueError(
                    f"Field {proj_name!r} has inconsistent shapes across items (first={first_sh}, "
                    f"dtype={first_dt}); only 1-D uint8 fields may vary in byte length."
                )
            max_len = max(max_len, sh[0])
    if same_shape:
        return (first_dt, first_sh)
    if max_len <= 0:
        raise ValueError(f"Field {proj_name!r} max_bytes must be a positive int.")
    return max_len


def _infer_quantized_desc(proj_name: str, specs: Sequence[QuantizedSpec]) -> _QuantizedFieldSpec:
    first = specs[0]
    wtype = first.wrapper_type
    if not (isinstance(wtype, type) and issubclass(wtype, QuantizedWeight)):
        raise TypeError(
            f"Projection {proj_name!r} wrapper_type must be a QuantizedWeight subclass; got {wtype!r}."
        )
    slot_names = tuple(first.storage.keys())
    if not slot_names:
        raise ValueError(f"Projection {proj_name!r} storage mapping must be non-empty.")
    first_keys = first.storage.keys()
    for idx, spec in enumerate(specs[1:], start=1):
        if spec.wrapper_type is not wtype:
            raise ValueError(
                f"Item {idx} projection {proj_name!r} wrapper_type {spec.wrapper_type.__name__} "
                f"!= item 0 wrapper_type {wtype.__name__}."
            )
        if spec.storage.keys() != first_keys:
            raise ValueError(
                f"Item {idx} projection {proj_name!r} storage slots {sorted(spec.storage.keys())} "
                f"!= item 0 slots {sorted(first_keys)}."
            )
        if spec.metadata != first.metadata:
            raise ValueError(
                f"Item {idx} projection {proj_name!r} metadata {dict(spec.metadata)!r} "
                f"!= item 0 metadata {dict(first.metadata)!r}."
            )
    slots = {
        sn: _infer_plain_desc(f"{proj_name}.{sn}", [spec.storage[sn] for spec in specs])
        for sn in slot_names
    }
    return _QuantizedFieldSpec(wrapper_type=wtype, slots=slots, metadata=dict(first.metadata))


def _collect_quantized_slots(
    name: str,
    desc: _QuantizedFieldSpec,
    offset: int,
    seen_flat: set[str],
    variable_slots_all: list[tuple[str, str, str]],
) -> tuple[
    list[tuple[str, FieldSpec]],
    list[tuple[str, str, int]],
    list[FieldSpec],
    int,
]:
    var_pairs = tuple(desc.wrapper_type.variable_storage_slots)
    var_pair_map = dict(var_pairs)
    for payload_slot, _ in var_pairs:
        if payload_slot not in desc.slots:
            raise ValueError(
                f"Projection {name!r} missing declared variable storage slot {payload_slot!r}."
            )
    fixed_slot_fields: list[tuple[str, FieldSpec]] = []
    proj_var_slots: list[tuple[str, str, int]] = []
    proj_var_fspecs: list[FieldSpec] = []
    for sn, sdesc in desc.slots.items():
        flat_name = f"{name}.{sn}"
        if flat_name in seen_flat:
            raise ValueError(f"Duplicate packed field name {flat_name!r} in SlotSchema.")
        seen_flat.add(flat_name)
        if sn in var_pair_map:
            _validate_variable_slot_desc(flat_name, sdesc)
            table_idx = len(variable_slots_all)
            offset_slot = var_pair_map[sn]
            variable_slots_all.append((name, sn, offset_slot))
            proj_var_slots.append((sn, offset_slot, table_idx))
            proj_var_fspecs.append(FieldSpec(flat_name, torch.uint8, (0,), True, 0, 0))
        else:
            fspec = _build_field_spec(flat_name, sdesc, offset)
            fixed_slot_fields.append((sn, fspec))
            offset = _align_up(offset + fspec.nbytes, _FIELD_ALIGN)
    return fixed_slot_fields, proj_var_slots, proj_var_fspecs, offset


class SlotSchema:
    """Packed fixed-metadata (+ optional split variable-byte arena) layout for a :class:`SlabPool`.

    Construct directly from plain tensor descriptors (`(torch.dtype, shape)` or
    `int` `max_bytes` for fixed-stride drawers), or call :meth:`from_items` to
    infer a 64B-aligned layout across dense and `piper-kernels` `QuantizedWeight`
    / :class:`QuantizedSpec` items. Quantized formats declaring
    `variable_storage_slots` automatically route variable-byte payloads into the
    paged size-class arena with zero upfront `max_bytes` ceiling.
    """

    fields: tuple[FieldSpec, ...]
    field_by_name: Mapping[str, FieldSpec]
    view_names: tuple[str, ...]
    record_stride: int
    _variable_slots: tuple[tuple[str, str, str], ...]
    _entries: tuple[FieldSpec | _QuantizedProjectionLayout, ...]

    def __init__(self, fields: Mapping[str, SlotFieldSpec]) -> None:
        self._init_entries(fields)

    @property
    def num_offset_tables(self) -> int:
        return len(self._variable_slots)

    @property
    def has_variable_arena(self) -> bool:
        return len(self._variable_slots) > 0

    @property
    def extra_vram_bytes_per_slot(self) -> int:
        return len(self._variable_slots) * _OFFSET_ELEM_BYTES

    def _init_entries(self, fields: Mapping[str, SlotFieldSpec | _QuantizedFieldSpec]) -> None:
        if not fields:
            raise ValueError("SlotSchema requires at least one field.")
        seen_flat: set[str] = set()
        pending: list[
            FieldSpec
            | tuple[
                str,
                _QuantizedFieldSpec,
                list[tuple[str, FieldSpec]],
                list[tuple[str, str, int]],
                list[FieldSpec],
            ]
        ] = []
        variable_slots_all: list[tuple[str, str, str]] = []
        offset = 0

        for name, desc in fields.items():
            if isinstance(desc, _QuantizedFieldSpec):
                fixed_slots, var_slots, var_fspecs, offset = _collect_quantized_slots(
                    name, desc, offset, seen_flat, variable_slots_all
                )
                pending.append((name, desc, fixed_slots, var_slots, var_fspecs))
            else:
                if name in seen_flat:
                    raise ValueError(f"Duplicate packed field name {name!r} in SlotSchema.")
                seen_flat.add(name)
                fspec = _build_field_spec(name, desc, offset)
                pending.append(fspec)
                offset = _align_up(offset + fspec.nbytes, _FIELD_ALIGN)

        record_stride = max(_FIELD_ALIGN, offset)
        total_tables = len(variable_slots_all)
        entries: list[FieldSpec | _QuantizedProjectionLayout] = []
        flat_specs: list[FieldSpec] = []
        for item in pending:
            if isinstance(item, FieldSpec):
                entries.append(item)
                flat_specs.append(item)
                continue
            name, qdesc, fixed_slot_fields, proj_var_slots, proj_var_fspecs = item
            layout = _build_quantized_projection_layout(
                name, qdesc, record_stride, fixed_slot_fields, proj_var_slots, total_tables
            )
            flat_specs.extend(fs for _, fs in layout.fixed_slot_fields)
            flat_specs.extend(proj_var_fspecs)
            entries.append(layout)

        self.fields = tuple(flat_specs)
        self.field_by_name = MappingProxyType({f.name: f for f in flat_specs})
        self.view_names = tuple(e.name for e in entries)
        self.record_stride = record_stride
        self._variable_slots = tuple(variable_slots_all)
        self._entries = tuple(entries)

    @classmethod
    def from_items(
        cls,
        items: Iterable[Mapping[str, SlabFieldSource]],
    ) -> SlotSchema:
        """Infer a 64B-aligned 1-DMA :class:`SlotSchema` from dense or quantized item dicts."""
        item_list = list(items)
        if not item_list:
            raise ValueError("SlotSchema.from_items() requires at least one item.")
        proj_names = tuple(item_list[0].keys())
        if not proj_names:
            raise ValueError("SlotSchema.from_items() requires non-empty item mappings.")
        first_keys = item_list[0].keys()
        for idx, imap in enumerate(item_list[1:], start=1):
            if imap.keys() != first_keys:
                raise ValueError(
                    f"Item {idx} keys {sorted(imap.keys())} != item 0 keys {sorted(first_keys)}."
                )

        inferred: dict[str, SlotFieldSpec | _QuantizedFieldSpec] = {}
        for proj_name in proj_names:
            first_val = item_list[0][proj_name]
            if isinstance(first_val, (QuantizedSpec, QuantizedWeight)):
                q_specs = [
                    _normalize_quantized_source(
                        imap[proj_name], label=f"Item {idx} projection {proj_name!r}"
                    )
                    for idx, imap in enumerate(item_list)
                ]
                inferred[proj_name] = _infer_quantized_desc(proj_name, q_specs)
            elif isinstance(first_val, (FileSlice, torch.Tensor)):
                plain_sources = [
                    _require_plain_source(imap[proj_name], label=f"Item {idx} field {proj_name!r}")
                    for idx, imap in enumerate(item_list)
                ]
                inferred[proj_name] = _infer_plain_desc(proj_name, plain_sources)
            else:
                raise TypeError(
                    f"Item 0 field {proj_name!r} must be a Tensor, FileSlice, QuantizedSpec, "
                    f"or QuantizedWeight; got {type(first_val).__name__}."
                )
        schema = cls.__new__(cls)
        schema._init_entries(inferred)
        return schema


def _read_bounded_cpu_slot(src: WeightSource, name: str) -> torch.Tensor:
    if src.nbytes > MAX_CPU_VALIDATED_SLOT_BYTES:
        raise ValueError(
            f"Slab metadata field {name!r} byte size ({src.nbytes}) exceeds "
            f"max_bytes limit ({MAX_CPU_VALIDATED_SLOT_BYTES})."
        )
    if isinstance(src, FileSlice):
        return src.read_cpu(max_bytes=MAX_CPU_VALIDATED_SLOT_BYTES)
    if src.device.type != "cpu":
        raise ValueError(f"Host tensor {name!r} must live on CPU; got {src.device}.")
    if src.requires_grad:
        raise ValueError(f"Host tensor {name!r} must be frozen (requires_grad=False).")
    return src.detach().contiguous()


def _make_slab_views(
    slab_u8: torch.Tensor,
    schema: SlotSchema,
    *,
    payload_arena: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
) -> Mapping[str, torch.Tensor]:
    """Build zero-copy per-projection views over a `[num_slots, record_stride]` uint8 slab."""
    views: dict[str, torch.Tensor] = {}
    for entry in schema._entries:
        if isinstance(entry, FieldSpec):
            views[entry.name] = _make_plain_strided_view(slab_u8, entry)
        else:
            views[entry.name] = _wrap_quantized_slab(
                slab_u8, entry, payload_arena=payload_arena, slot_offsets=slot_offsets
            )
    return MappingProxyType(views)


def _validate_plain_field(idx: int, spec: FieldSpec, val: object) -> tuple[int, WeightSource]:
    src = _require_plain_source(val, label=f"Item {idx} field {spec.name!r}")
    nbytes = src.nbytes
    if spec.variable_bytes:
        if nbytes == 0 or nbytes > spec.nbytes:
            raise ValueError(
                f"Item {idx} field {spec.name!r} nbytes={nbytes} outside [1, {spec.nbytes}]."
            )
    elif nbytes != spec.nbytes:
        raise ValueError(f"Item {idx} field {spec.name!r} nbytes={nbytes} != {spec.nbytes}.")
    return (spec.record_offset, src)


def _validate_quantized_fixed_slot(
    idx: int,
    fspec: FieldSpec,
    val: object,
) -> WeightSource:
    src = _require_plain_source(val, label=f"Item {idx} slot {fspec.name!r}")
    dt, sh = _source_meta(src)
    if dt is not fspec.dtype:
        raise ValueError(f"Item {idx} slot {fspec.name!r} dtype {dt} != {fspec.dtype}.")
    if sh != fspec.shape:
        raise ValueError(f"Item {idx} slot {fspec.name!r} shape {sh} != {fspec.shape}.")
    return src


def _validate_quantized_variable_slot(
    idx: int,
    flat_name: str,
    val: object,
) -> tuple[WeightSource, int]:
    src = _require_plain_source(val, label=f"Item {idx} slot {flat_name!r}")
    dt, sh = _source_meta(src)
    if dt is not torch.uint8:
        raise ValueError(f"Item {idx} slot {flat_name!r} dtype {dt} != {torch.uint8}.")
    if len(sh) != 1 or src.nbytes == 0:
        raise ValueError(
            f"Item {idx} slot {flat_name!r} must be non-empty 1-D uint8; got shape={sh}."
        )
    return src, sh[0]


def _validate_quantized_projection(
    idx: int,
    proj: _QuantizedProjectionLayout,
    val: object,
    shell_cache: dict[tuple[str, tuple[tuple[str, int], ...]], QuantizedWeight],
) -> tuple[list[tuple[int, WeightSource]], list[tuple[int, WeightSource]], dict[str, torch.Tensor]]:
    spec = _normalize_quantized_source(val, label=f"Item {idx} projection {proj.name!r}")
    if spec.wrapper_type is not proj.wrapper_type:
        raise ValueError(
            f"Item {idx} projection {proj.name!r} wrapper_type {spec.wrapper_type.__name__} "
            f"!= schema wrapper_type {proj.wrapper_type.__name__}."
        )
    if spec.storage.keys() != proj.slot_names:
        raise ValueError(
            f"Item {idx} projection {proj.name!r} storage slots {sorted(spec.storage.keys())} "
            f"!= schema slots {sorted(proj.slot_names)}."
        )
    if spec.metadata != proj.metadata:
        raise ValueError(
            f"Item {idx} projection {proj.name!r} metadata {dict(spec.metadata)!r} "
            f"!= schema metadata {dict(proj.metadata)!r}."
        )

    packed_fixed: list[tuple[int, WeightSource]] = []
    for sn, fspec in proj.fixed_slot_fields:
        src = _validate_quantized_fixed_slot(idx, fspec, spec.storage[sn])
        packed_fixed.append((fspec.record_offset, src))

    var_sources: list[tuple[int, WeightSource]] = []
    var_lens: list[tuple[str, int]] = []
    for payload_slot, _, table_idx in proj.variable_slots:
        src, vlen = _validate_quantized_variable_slot(
            idx, f"{proj.name}.{payload_slot}", spec.storage[payload_slot]
        )
        var_sources.append((table_idx, src))
        var_lens.append((payload_slot, vlen))

    cpu_slots = {
        sn: _read_bounded_cpu_slot(spec.storage[sn], f"{proj.name}.{sn}")
        for sn in proj.cpu_validated_slots
        if sn in spec.storage
    }
    if proj.variable_slots or cpu_slots:
        cache_key = (proj.name, tuple(var_lens))
        shell_2d = shell_cache.get(cache_key)
        if shell_2d is None:
            with torch.inference_mode(False):
                meta_tensors = dict(proj.fixed_meta_slots)
                for sn, vlen in var_lens:
                    meta_tensors[sn] = torch.empty((vlen,), dtype=torch.uint8, device="meta")
                shell_2d = proj.wrapper_type.from_storage(meta_tensors, proj.metadata)
            shell_cache[cache_key] = shell_2d
        if cpu_slots:
            shell_2d.validate_cpu_slots(cpu_slots)
    return packed_fixed, var_sources, cpu_slots


@dataclass(frozen=True, slots=True)
class _LoadedBuffers:
    vram_slab: torch.Tensor | None
    scratch: torch.Tensor | None
    host_slab: torch.Tensor | None
    vram_payload: torch.Tensor | None
    scratch_payload: torch.Tensor | None
    host_payload: torch.Tensor | None
    vram_offsets: torch.Tensor | None
    host_offsets: torch.Tensor | None
    scratch_offsets: torch.Tensor | None
    vram_views: Mapping[str, torch.Tensor] | None
    scratch_views: Mapping[str, torch.Tensor] | None
    host_views: Mapping[str, torch.Tensor] | None
    vram_maps: torch.Tensor | None
    host_maps: torch.Tensor | None
    hit_counts: torch.Tensor | None
    vram_bytes: int
    mapped_host_bytes: int


@dataclass(frozen=True, slots=True)
class SlabViews:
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
class SlabWave:
    """One ready wave of VRAM-resident or prefill-scratch items."""

    index: int
    group_id: Hashable
    item_ids: tuple[int, ...]
    slot_ids: tuple[int, ...]
    item_to_slot: torch.Tensor
    views: Mapping[str, torch.Tensor]
    is_hit_wave: bool
    in_scratch: bool


class SlabPool:
    """Exclusive VRAM + GPU-mapped pinned host slab pool with prefill scratch streaming."""

    def __init__(
        self,
        host: HostStore,
        schema: SlotSchema,
        *,
        device: torch.device | str = "cuda",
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

        self._bufs: _LoadedBuffers | None = None
        self._vram_slot_maps: dict[Hashable, torch.Tensor] = {}
        self._host_slot_maps: dict[Hashable, torch.Tensor] = {}
        self._hit_counts: dict[Hashable, torch.Tensor] = {}

        self._group_id_to_int: dict[Hashable, int] = {}
        self._group_slices: dict[Hashable, tuple[int, int]] = {}
        self._total_items: int = 0

        self._raw = _core.SlabPool(
            host._raw,
            self.tickets._raw,
            schema.record_stride,
            schema.num_offset_tables,
        )

    def _device_ctx(self) -> contextlib.AbstractContextManager[Any]:
        return (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )

    @property
    def is_loaded(self) -> bool:
        return self._bufs is not None

    @property
    def is_all_vram(self) -> bool:
        return self._bufs is not None and self._bufs.vram_slab is not None and self._bufs.host_slab is None

    @property
    def is_idle(self) -> bool:
        """Return `True` when no `views()` session, scratch wave, or mutation is active."""
        return bool(self._raw.is_idle())

    @property
    def max_slots(self) -> int:
        return 0 if self._bufs is None or self._bufs.vram_slab is None else int(self._bufs.vram_slab.shape[0])

    @property
    def host_slots(self) -> int:
        return 0 if self._bufs is None or self._bufs.host_slab is None else int(self._bufs.host_slab.shape[0])

    @property
    def scratch_slots(self) -> int:
        return 0 if self._bufs is None or self._bufs.scratch is None else int(self._bufs.scratch.shape[0])

    @property
    def total_registered_items(self) -> int:
        return self._total_items

    @property
    def slot_map_bytes(self) -> int:
        return self._total_items * 4

    @property
    def vram_bytes(self) -> int:
        return 0 if self._bufs is None else self._bufs.vram_bytes

    @property
    def mapped_host_bytes(self) -> int:
        return 0 if self._bufs is None else self._bufs.mapped_host_bytes

    @property
    def vram_views(self) -> Mapping[str, torch.Tensor] | None:
        return None if self._bufs is None else self._bufs.vram_views

    @property
    def host_views(self) -> Mapping[str, torch.Tensor] | None:
        return None if self._bufs is None else self._bufs.host_views

    @property
    def scratch_views(self) -> Mapping[str, torch.Tensor] | None:
        return None if self._bufs is None else self._bufs.scratch_views

    @property
    def vram_slab(self) -> torch.Tensor | None:
        return None if self._bufs is None else self._bufs.vram_slab

    @property
    def host_slab(self) -> torch.Tensor | None:
        return None if self._bufs is None else self._bufs.host_slab

    @property
    def record_stride(self) -> int:
        return self.schema.record_stride

    @property
    def vram_slot_maps(self) -> Mapping[Hashable, torch.Tensor]:
        """Live device `int32[num_items]` tables for VRAM slots (empty in 0-VRAM mode)."""
        return MappingProxyType(self._vram_slot_maps)

    @property
    def host_slot_maps(self) -> Mapping[Hashable, torch.Tensor]:
        """Live complementary device `int32[num_items]` tables for mapped-host slots."""
        return MappingProxyType(self._host_slot_maps)

    @property
    def hit_counts(self) -> Mapping[Hashable, torch.Tensor]:
        """Live device `int32[num_items]` hit counters consumed and zeroed by `promote()`."""
        return MappingProxyType(self._hit_counts)

    def _copy_stream_handle(self) -> int:
        return int(self._copy_stream_obj.cuda_stream) if self._copy_stream_obj is not None else 2

    def _compute_stream_handle(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def _slice_flat(self, buf: torch.Tensor | None) -> dict[Hashable, torch.Tensor]:
        if buf is None:
            return {}
        return {name: buf[off : off + cnt] for name, (off, cnt) in self._group_slices.items()}

    def min_vram_bytes(self, *, scratch_slots: int = 0) -> int:
        """Exact minimum loadable VRAM footprint in bytes (`min(ZeroVram, AllVram)`); pure CPU."""
        sc = _require_int(scratch_slots, "scratch_slots")
        if sc < 0:
            raise ValueError(f"scratch_slots must be >= 0; got {sc}.")
        zero = int(self._raw.plan(0, None, sc)["total_vram_bytes"])
        full = int(self._raw.plan(None, None, sc)["total_vram_bytes"])
        return min(zero, full)

    def full_vram_bytes(self, *, scratch_slots: int = 0) -> int:
        """Exact All-VRAM footprint in bytes for all registered items; pure CPU."""
        sc = _require_int(scratch_slots, "scratch_slots")
        if sc < 0:
            raise ValueError(f"scratch_slots must be >= 0; got {sc}.")
        return int(self._raw.plan(None, None, sc)["total_vram_bytes"])

    def slots_for_budget(
        self,
        vram_budget: int,
        *,
        scratch_slots: int = 0,
        cap_to_registered: bool = True,
    ) -> int:
        """Compute how many initial VRAM-resident items fit in `vram_budget`."""
        budget = _require_int(vram_budget, "vram_budget")
        sc = _require_int(scratch_slots, "scratch_slots")
        if budget < 0:
            raise ValueError(f"vram_budget must be >= 0; got {budget}.")
        if sc < 0:
            raise ValueError(f"scratch_slots must be >= 0; got {sc}.")
        if self._total_items == 0:
            if self.schema.has_variable_arena:
                raise ValueError(
                    "slots_for_budget() requires at least one registered group for "
                    "variable-payload schemas."
                )
            avail = budget - sc * self.schema.record_stride
            return 0 if avail <= 0 else avail // self.schema.record_stride
        try:
            layout = self._raw.plan(None, budget, sc)
        except ValueError:
            return 0
        if (
            not cap_to_registered
            and not self.schema.has_variable_arena
            and layout["host_slots"] == 0
        ):
            stride = self.schema.record_stride
            return (budget - sc * stride - self.slot_map_bytes) // stride
        return int(layout["initial_vram_items"])

    def _alloc_vram_buffers(self, layout: Mapping[str, Any]) -> _LoadedBuffers:
        stride = self.schema.record_stride
        num_off = self.schema.num_offset_tables
        dev = self.device
        v_slots, h_slots, sc_slots = (
            int(layout["vram_slots"]),
            int(layout["host_slots"]),
            int(layout["scratch_slots"]),
        )
        v_pbytes, sc_pbytes = (
            int(layout["vram_payload_bytes"]),
            int(layout["scratch_payload_bytes"]),
        )

        def _empty_u8(shape: tuple[int, ...], active: bool) -> torch.Tensor | None:
            return torch.empty(shape, dtype=torch.uint8, device=dev) if active else None

        def _zeros_i64(slots: int) -> torch.Tensor | None:
            return (
                torch.zeros((num_off, slots), dtype=torch.int64, device=dev)
                if num_off > 0 and slots > 0
                else None
            )

        with torch.inference_mode(False), self._device_ctx():
            v_slab = _empty_u8((v_slots, stride), v_slots > 0)
            v_pay = _empty_u8((v_pbytes,), v_pbytes > 0)
            sc_slab = _empty_u8((sc_slots, stride), sc_slots > 0)
            sc_pay = _empty_u8((sc_pbytes,), sc_pbytes > 0)
            v_off, h_off, sc_off = _zeros_i64(v_slots), _zeros_i64(h_slots), _zeros_i64(sc_slots)
            v_maps = (
                torch.full((self._total_items,), -1, dtype=torch.int32, device=dev)
                if v_slots > 0
                else None
            )
            h_maps = (
                torch.full((self._total_items,), -1, dtype=torch.int32, device=dev)
                if h_slots > 0
                else None
            )
            h_cnts = (
                torch.zeros((self._total_items,), dtype=torch.int32, device=dev)
                if layout["is_hybrid"]
                else None
            )
            v_views = (
                None
                if v_slab is None
                else _make_slab_views(v_slab, self.schema, payload_arena=v_pay, slot_offsets=v_off)
            )
            sc_views = (
                None
                if sc_slab is None
                else _make_slab_views(
                    sc_slab, self.schema, payload_arena=sc_pay, slot_offsets=sc_off
                )
            )
            if self._copy_stream_obj is not None:
                self._copy_stream_obj.wait_stream(torch.cuda.current_stream(dev))
                for buf in (sc_slab, sc_pay, sc_off):
                    if buf is not None:
                        buf.record_stream(self._copy_stream_obj)

        return _LoadedBuffers(
            vram_slab=v_slab,
            scratch=sc_slab,
            host_slab=None,
            vram_payload=v_pay,
            scratch_payload=sc_pay,
            host_payload=None,
            vram_offsets=v_off,
            host_offsets=h_off,
            scratch_offsets=sc_off,
            vram_views=v_views,
            scratch_views=sc_views,
            host_views=None,
            vram_maps=v_maps,
            host_maps=h_maps,
            hit_counts=h_cnts,
            vram_bytes=int(layout["total_vram_bytes"]),
            mapped_host_bytes=int(layout["total_mapped_host_bytes"]),
        )

    def _raw_needs_unload(self) -> bool:
        st = self._raw.stats()
        return bool(
            st["poisoned"]
            or st["max_slots"] > 0
            or st["host_slots"] > 0
            or st["scratch_slots"] > 0
        )

    def _attach_host_views(
        self,
        layout: Mapping[str, Any],
        b: _LoadedBuffers,
        host_buf: _core.MappedHostBuffer,
    ) -> _LoadedBuffers:
        stride = self.schema.record_stride
        dev_idx = 0 if self.device.type != "cuda" else int(self.device.index or 0)
        h_slots = int(layout["host_slots"])
        h_pbytes = int(layout["host_payload_bytes"])
        host_raw: torch.Tensor | None = None
        h_slab: torch.Tensor | None = None
        h_pay: torch.Tensor | None = None
        try:
            with torch.inference_mode(False), self._device_ctx():
                host_raw = torch.from_dlpack(host_buf.as_dlpack(dev_idx))
                h_slab = host_raw[: h_slots * stride].view(h_slots, stride)
                if h_pbytes > 0:
                    hp_off = int(layout["host_payload_offset"])
                    h_pay = host_raw[hp_off : hp_off + h_pbytes]
                h_views = _make_slab_views(
                    h_slab, self.schema, payload_arena=h_pay, slot_offsets=b.host_offsets
                )
        except BaseException:
            # Release any partial DLPack views before unwinding so traceback frames do not
            # keep multi-GiB mapped host leases pinned during rollback.
            host_raw = h_slab = h_pay = None
            raise
        return replace(b, host_slab=h_slab, host_payload=h_pay, host_views=h_views)

    def load(
        self,
        *,
        max_slots: int | None = None,
        vram_budget: int | None = None,
        scratch_slots: int = 0,
    ) -> int:
        """Allocate VRAM, optional scratch, and automatic mapped-host fallback slabs.

        Unloads any existing slabs first (zero 2x peak VRAM spike). Items that
        fit in VRAM are loaded directly into VRAM; any remaining items are
        placed exclusively in a single GPU-mapped pinned host buffer (`1.0x`
        placement + per-class spare slots for zero-memcpy `promote()` swaps).

        Returns the number of initial VRAM-resident items (`0` in 0-VRAM mode).
        """
        if max_slots is not None and vram_budget is not None:
            raise ValueError("Specify at most one of max_slots or vram_budget.")
        sc = _require_int(scratch_slots, "scratch_slots")
        req_slots = None if max_slots is None else _require_int(max_slots, "max_slots")
        req_budget = None if vram_budget is None else _require_int(vram_budget, "vram_budget")
        if sc < 0 or (req_slots is not None and req_slots < 0) or (req_budget is not None and req_budget < 0):
            raise ValueError("max_slots, vram_budget, and scratch_slots must be >= 0.")

        layout = self._raw.plan(req_slots, req_budget, sc)
        if int(layout["host_slots"]) > 0:
            if self.device.type == "cpu" and self.host.runtime.backend != "fake":
                raise ValueError("Mapped host fallback on device='cpu' requires GpuRuntime.fake().")
            if self.device.type == "cuda" and self.host.runtime.backend == "fake":
                raise ValueError("Mapped host fallback on CUDA/HIP requires a real GpuRuntime.")

        if self.is_loaded or self._raw_needs_unload():
            self.unload()

        b = self._alloc_vram_buffers(layout)
        ptr = lambda t: 0 if t is None else int(t.data_ptr())  # noqa: E731
        host_buf = self._raw.load(
            int(layout["plan_id"]),
            ptr(b.vram_slab),
            ptr(b.scratch),
            ptr(b.vram_maps),
            ptr(b.host_maps),
            ptr(b.hit_counts),
            self._copy_stream_handle(),
            ptr(b.vram_payload),
            ptr(b.scratch_payload),
            ptr(b.vram_offsets),
            ptr(b.host_offsets),
            ptr(b.scratch_offsets),
        )
        try:
            if (int(layout["host_slots"]) > 0) != (host_buf is not None):
                raise RuntimeError("Rust SlabPool.load() returned unexpected host_slab presence.")
            if host_buf is not None:
                b = self._attach_host_views(layout, b, host_buf)
            vram_slot_maps = self._slice_flat(b.vram_maps)
            host_slot_maps = self._slice_flat(b.host_maps)
            hit_counts = self._slice_flat(b.hit_counts)
        except BaseException:
            # `compute_stream` never saw `b`/`host_buf`; only quiesce `copy_stream` on rollback
            # and eagerly close `host_buf` once leases hit 0 so traceback frames don't pin RAM.
            self._raw.unload([self._copy_stream_handle()])
            if host_buf is not None and host_buf.lease_count == 0:
                host_buf.close()
            raise
        self._bufs = b
        self._vram_slot_maps = vram_slot_maps
        self._host_slot_maps = host_slot_maps
        self._hit_counts = hit_counts
        return int(layout["initial_vram_items"])

    def unload(self) -> None:
        """Free GPU slabs, mapped host slab, and poisoned state while keeping groups registered."""
        if not self.is_loaded and not self._raw_needs_unload():
            return
        self._raw.unload([self._compute_stream_handle(), self._copy_stream_handle()])
        self._bufs = None
        self._vram_slot_maps.clear()
        self._host_slot_maps.clear()
        self._hit_counts.clear()

    def _validate_group_items(
        self,
        items: Sequence[Mapping[str, SlabFieldSource]],
    ) -> list[_ValidatedItemRecord]:
        validated_records: list[_ValidatedItemRecord] = []
        proj_cpu_slots: dict[str, dict[str, list[torch.Tensor]]] = {}
        proj_by_name: dict[str, _QuantizedProjectionLayout] = {}
        shell_cache: dict[tuple[str, tuple[tuple[str, int], ...]], QuantizedWeight] = {}
        num_off = self.schema.num_offset_tables

        for idx, item_map in enumerate(items):
            meta_fields: list[tuple[int, WeightSource]] = []
            var_by_table: list[WeightSource | None] = [None] * num_off
            for entry in self.schema._entries:
                if entry.name not in item_map:
                    raise ValueError(f"Item {idx} missing schema field {entry.name!r}.")
                val = item_map[entry.name]
                if isinstance(entry, FieldSpec):
                    meta_fields.append(_validate_plain_field(idx, entry, val))
                else:
                    packed_fixed, var_sources, cpu_slots = _validate_quantized_projection(
                        idx, entry, val, shell_cache
                    )
                    meta_fields.extend(packed_fixed)
                    for table_idx, src in var_sources:
                        var_by_table[table_idx] = src
                    if cpu_slots:
                        proj_by_name[entry.name] = entry
                        per_slot = proj_cpu_slots.setdefault(entry.name, {})
                        for sn, tensor in cpu_slots.items():
                            per_slot.setdefault(sn, []).append(tensor)
            validated_records.append(self._pack_item_record(meta_fields, var_by_table))

        self._validate_stacked_cpu_slots(validated_records, proj_cpu_slots, proj_by_name)
        return validated_records

    @staticmethod
    def _pack_item_record(
        meta_fields: list[tuple[int, WeightSource]],
        var_by_table: Sequence[WeightSource | None],
    ) -> _ValidatedItemRecord:
        if not var_by_table:
            return _ValidatedItemRecord(
                meta_fields=meta_fields,
                payload_fields=None,
                payload_nbytes=0,
                sub_offsets=[],
            )
        payload_fields: list[tuple[int, WeightSource]] = []
        sub_offsets: list[int] = []
        cursor = 0
        for src in var_by_table:
            assert src is not None
            sub_off = _align_up(cursor, _FIELD_ALIGN)
            payload_fields.append((sub_off, src))
            sub_offsets.append(sub_off)
            cursor = sub_off + src.nbytes
        return _ValidatedItemRecord(
            meta_fields=meta_fields,
            payload_fields=payload_fields,
            payload_nbytes=_align_up(cursor, 4),
            sub_offsets=sub_offsets,
        )

    def _validate_stacked_cpu_slots(
        self,
        records: Sequence[_ValidatedItemRecord],
        proj_cpu_slots: Mapping[str, Mapping[str, list[torch.Tensor]]],
        proj_by_name: Mapping[str, _QuantizedProjectionLayout],
    ) -> None:
        if not proj_cpu_slots:
            return
        num_items = len(records)
        num_off = self.schema.num_offset_tables
        item_bases: list[int] = []
        group_payload_bytes = 0
        if num_off > 0:
            for rec in records:
                item_bases.append(group_payload_bytes)
                group_payload_bytes += _align_up(rec.payload_nbytes, _FIELD_ALIGN)
        for proj_name, slot_lists in proj_cpu_slots.items():
            proj = proj_by_name[proj_name]
            with torch.inference_mode(False):
                meta_slab = torch.empty(
                    (num_items, self.schema.record_stride), dtype=torch.uint8, device="meta"
                )
                meta_payload = (
                    torch.empty((group_payload_bytes,), dtype=torch.uint8, device="meta")
                    if proj.variable_slots
                    else None
                )
                meta_offsets = (
                    torch.empty((num_off, num_items), dtype=torch.int64, device="meta")
                    if proj.variable_slots
                    else None
                )
                shell_3d = _wrap_quantized_slab(
                    meta_slab, proj, payload_arena=meta_payload, slot_offsets=meta_offsets
                )
            cpu_payload = {sn: torch.stack(ts, dim=0) for sn, ts in slot_lists.items()}
            for _, offset_slot, table_idx in proj.variable_slots:
                cpu_payload[offset_slot] = torch.tensor(
                    [item_bases[i] + records[i].sub_offsets[table_idx] for i in range(num_items)],
                    dtype=torch.int64,
                )
            shell_3d.validate_cpu_slots(cpu_payload)

    def register_group(
        self,
        group_id: Hashable,
        items: Sequence[Mapping[str, SlabFieldSource]],
    ) -> None:
        """Register one group's items as packed records while unloaded."""
        if self.is_loaded:
            raise RuntimeError(
                "cannot register_group while SlabPool is loaded; call unload() first."
            )
        if group_id in self._group_id_to_int:
            raise ValueError(f"Slab group {group_id!r} already registered.")
        if not items:
            raise ValueError("items must be non-empty.")

        gid = len(self._group_id_to_int)
        validated_records = self._validate_group_items(items)

        meta_wids: list[int] = []
        payload_wids: list[int] = []
        try:
            for rec in validated_records:
                meta_wids.append(
                    self.host.register_packed_record(self.schema.record_stride, rec.meta_fields)
                )
                if rec.payload_fields is not None:
                    payload_wids.append(
                        self.host.register_packed_record(rec.payload_nbytes, rec.payload_fields)
                    )
            if self.schema.has_variable_arena:
                self._raw.register_group(
                    gid,
                    meta_wids,
                    payload_wids,
                    [rec.sub_offsets for rec in validated_records],
                )
            else:
                self._raw.register_group(gid, meta_wids)
        except BaseException:
            for wid in (*meta_wids, *payload_wids):
                with contextlib.suppress(Exception):
                    self.host.unregister(wid)
            raise
        self._group_id_to_int[group_id] = gid
        self._group_slices[group_id] = (self._total_items, len(items))
        self._total_items += len(items)

    def _resolve_names(self, groups: Iterable[Hashable] | None) -> list[Hashable]:
        if groups is None:
            return list(self._group_id_to_int.keys())
        names = list(dict.fromkeys(groups))
        for g in names:
            if g not in self._group_id_to_int:
                raise KeyError(g)
        return names

    @contextlib.contextmanager
    def views(self, groups: Iterable[Hashable] | None = None) -> Iterator[SlabViews]:
        """Borrow graph-safe VRAM and/or mapped-host views & complementary slot maps.

        Performs zero GPU allocations, zero syncs, and zero per-layer Rust calls
        during forward. Between graph replays, call :meth:`promote` to swap hot
        mapped-host items into VRAM in place without recapturing graphs.
        """
        names = self._resolve_names(groups)
        comp_s = self._compute_stream_handle()
        self._raw.begin_session()
        try:
            yield SlabViews(
                vram_views=self.vram_views,
                host_views=self.host_views,
                vram_slot_maps=MappingProxyType(
                    {g: self._vram_slot_maps[g] for g in names if g in self._vram_slot_maps}
                ),
                host_slot_maps=MappingProxyType(
                    {g: self._host_slot_maps[g] for g in names if g in self._host_slot_maps}
                ),
                hit_counts=MappingProxyType(
                    {g: self._hit_counts[g] for g in names if g in self._hit_counts}
                ),
                vram_slab=self.vram_slab,
                host_slab=self.host_slab,
                record_stride=self.schema.record_stride,
            )
        finally:
            self._raw.end_session(comp_s)

    def promote(self, *, max_promotions: int = 8) -> int:
        """Step-boundary adaptive promotion: fold GPU `hit_counts` into EWMA and swap hot items."""
        limit = _require_int(max_promotions, "max_promotions")
        if limit < 0:
            raise ValueError(f"max_promotions must be >= 0; got {limit}.")
        return self._raw.promote(limit, self._copy_stream_handle(), self._compute_stream_handle())

    def rebalance(self, *, max_pages: int = 4, min_gain_ratio: float = 1.25) -> int:
        """Turn-pause cross-class page rebalance with zero GPU reallocation or graph recapture."""
        pages = _require_int(max_pages, "max_pages")
        if pages < 0:
            raise ValueError(f"max_pages must be >= 0; got {pages}.")
        if isinstance(min_gain_ratio, bool) or not isinstance(min_gain_ratio, (int, float)):
            raise TypeError(
                f"min_gain_ratio must be a float; got {type(min_gain_ratio).__name__}."
            )
        return self._raw.rebalance(
            pages,
            float(min_gain_ratio),
            self._copy_stream_handle(),
            self._compute_stream_handle(),
        )

    def marginal_gain_per_mb(self) -> float:
        """Pure-CPU marginal EWMA gain per MiB of adding one VRAM unit (`0.0` if non-hybrid/unloaded)."""
        return float(self._raw.marginal_gain_per_mb())

    def marginal_loss_per_mb(self) -> float:
        """Pure-CPU marginal EWMA loss per MiB of reclaiming one VRAM unit (`inf` if untracked/pinned)."""
        return float(self._raw.marginal_loss_per_mb())

    @contextlib.contextmanager
    def waves(
        self,
        group_id: Hashable,
        item_ids: Sequence[int] | torch.Tensor,
    ) -> Iterator[Iterator[SlabWave]]:
        """Prefill wave iterator: executes VRAM hits first, then streams misses via scratch."""
        gid = self._group_id_to_int[group_id]
        comp_s = self._compute_stream_handle()
        copy_s = self._copy_stream_handle()

        def _gen() -> Generator[SlabWave]:
            ids = _normalize_item_ids(item_ids)
            if not ids:
                return
            hit_pairs, remaining = self._raw.acquire_vram_hits(gid, ids)
            wave_idx = 0
            if hit_pairs:
                v_views = self.vram_views
                assert v_views is not None
                hit_sids = tuple(s for _, s in hit_pairs)
                try:
                    wave_map = (
                        self._vram_slot_maps[group_id]
                        if not remaining
                        else self._build_wave_map(group_id, hit_pairs)
                    )
                    yield SlabWave(
                        index=wave_idx,
                        group_id=group_id,
                        item_ids=tuple(e for e, _ in hit_pairs),
                        slot_ids=hit_sids,
                        item_to_slot=wave_map,
                        views=v_views,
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
                        f"No available scratch slots for group {group_id!r} items {remaining}."
                    )
                sc_views = self.scratch_views
                assert sc_views is not None
                sids = tuple(s for _, s in pairs)
                try:
                    yield SlabWave(
                        index=wave_idx,
                        group_id=group_id,
                        item_ids=tuple(e for e, _ in pairs),
                        slot_ids=sids,
                        item_to_slot=self._build_wave_map(group_id, pairs),
                        views=sc_views,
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
        _, num_items = self._group_slices[group_id]
        mapping = [-1] * num_items
        for iid, sid in pairs:
            mapping[iid] = sid
        with self._device_ctx():
            return torch.tensor(mapping, dtype=torch.int32, device=self.device)

    def pin(self, group_id: Hashable, item_ids: Sequence[int]) -> int:
        gid = self._group_id_to_int[group_id]
        return self._raw.pin_items(gid, [int(i) for i in item_ids])

    def unpin(self, group_id: Hashable, item_ids: Sequence[int]) -> int:
        gid = self._group_id_to_int[group_id]
        return self._raw.unpin_items(gid, [int(i) for i in item_ids])

    def stats(self) -> dict[str, Any]:
        return self._raw.stats()


def _normalize_item_ids(item_ids: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(item_ids, torch.Tensor):
        if item_ids.numel() == 0:
            return []
        raw = item_ids.detach().reshape(-1).to("cpu").tolist()
        return [int(x) for x in raw if int(x) >= 0]
    return [int(x) for x in item_ids if int(x) >= 0]
