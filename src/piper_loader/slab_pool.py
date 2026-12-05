"""1-DMA packed GPU `SlabPool`: unified full-VRAM & mapped-host CUDA/HIP Graphs + prefill scratch."""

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
    slot_fields: tuple[tuple[str, FieldSpec], ...]
    slot_names: frozenset[str]
    fixed_meta_slots: Mapping[str, torch.Tensor]
    has_variable_bytes: bool
    cpu_validated_slots: tuple[str, ...]
    variable_storage_slots: tuple[tuple[str, str], ...]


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
) -> QuantizedWeight:
    """Wrap a 2-D `[num_slots, record_stride]` uint8 slab zero-copy via `from_storage`."""
    num_slots, record_stride = int(slab_u8.shape[0]), int(slab_u8.shape[1])
    var_map = dict(proj.variable_storage_slots)
    tensors: dict[str, torch.Tensor] = {}
    for sn, fspec in proj.slot_fields:
        if sn in var_map:
            tensors[sn] = slab_u8.reshape(-1)
            tensors[var_map[sn]] = (
                torch.arange(num_slots, device=slab_u8.device, dtype=torch.int64) * record_stride
                + fspec.record_offset
            )
        else:
            tensors[sn] = _make_plain_strided_view(slab_u8, fspec)
    return proj.wrapper_type.from_storage(tensors, proj.metadata)


def _build_quantized_projection_layout(
    name: str,
    qdesc: _QuantizedFieldSpec,
    record_stride: int,
    slot_fields: Sequence[tuple[str, FieldSpec]],
) -> tuple[_QuantizedProjectionLayout, int]:
    """Build and `meta`-validate a quantized projection's slab layout via `from_storage`."""
    wtype = qdesc.wrapper_type
    var_pairs = tuple(wtype.variable_storage_slots)
    var_payloads = {payload for payload, _ in var_pairs}
    upgraded: list[tuple[str, FieldSpec]] = []
    for sn, fs in slot_fields:
        out_spec = (
            FieldSpec(fs.name, fs.dtype, fs.shape, True, fs.nbytes, fs.record_offset)
            if sn in var_payloads and not fs.variable_bytes
            else fs
        )
        upgraded.append((sn, out_spec))
    upgraded_tuple = tuple(upgraded)
    meta = MappingProxyType(dict(qdesc.metadata))
    with torch.inference_mode(False):
        fixed_meta = MappingProxyType(
            {
                sn: torch.empty(fs.shape, dtype=fs.dtype, device="meta")
                for sn, fs in upgraded_tuple
                if not fs.variable_bytes
            }
        )
        layout = _QuantizedProjectionLayout(
            name=name,
            wrapper_type=wtype,
            metadata=meta,
            slot_fields=upgraded_tuple,
            slot_names=frozenset(sn for sn, _ in upgraded_tuple),
            fixed_meta_slots=fixed_meta,
            has_variable_bytes=any(fs.variable_bytes for _, fs in upgraded_tuple),
            cpu_validated_slots=tuple(wtype.cpu_validated_slots),
            variable_storage_slots=var_pairs,
        )
        _wrap_quantized_slab(
            torch.empty((2, record_stride), dtype=torch.uint8, device="meta"),
            layout,
        )
    return layout, len(var_pairs) * _OFFSET_ELEM_BYTES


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


class SlotSchema:
    """Contiguous 1-DMA packed record layout for a :class:`SlabPool`.

    Construct directly from plain tensor descriptors (`(torch.dtype, shape)` or
    `int` `max_bytes` for variable-byte `uint8` drawers), or call
    :meth:`from_items` to infer a 64B-aligned layout across dense and
    `piper-kernels` `QuantizedWeight` / :class:`QuantizedSpec` items.
    """

    fields: tuple[FieldSpec, ...]
    field_by_name: Mapping[str, FieldSpec]
    view_names: tuple[str, ...]
    record_stride: int
    extra_vram_bytes_per_slot: int
    _entries: tuple[FieldSpec | _QuantizedProjectionLayout, ...]

    def __init__(self, fields: Mapping[str, SlotFieldSpec]) -> None:
        self._init_entries(fields)

    def _init_entries(self, fields: Mapping[str, SlotFieldSpec | _QuantizedFieldSpec]) -> None:
        if not fields:
            raise ValueError("SlotSchema requires at least one field.")
        seen_flat: set[str] = set()
        pending: list[FieldSpec | tuple[str, _QuantizedFieldSpec, list[tuple[str, FieldSpec]]]] = []
        offset = 0

        for name, desc in fields.items():
            if isinstance(desc, _QuantizedFieldSpec):
                slot_fields: list[tuple[str, FieldSpec]] = []
                for sn, sdesc in desc.slots.items():
                    flat_name = f"{name}.{sn}"
                    if flat_name in seen_flat:
                        raise ValueError(f"Duplicate packed field name {flat_name!r} in SlotSchema.")
                    seen_flat.add(flat_name)
                    fspec = _build_field_spec(flat_name, sdesc, offset)
                    slot_fields.append((sn, fspec))
                    offset = _align_up(offset + fspec.nbytes, _FIELD_ALIGN)
                pending.append((name, desc, slot_fields))
            else:
                if name in seen_flat:
                    raise ValueError(f"Duplicate packed field name {name!r} in SlotSchema.")
                seen_flat.add(name)
                fspec = _build_field_spec(name, desc, offset)
                pending.append(fspec)
                offset = _align_up(offset + fspec.nbytes, _FIELD_ALIGN)

        record_stride = max(_FIELD_ALIGN, offset)
        entries: list[FieldSpec | _QuantizedProjectionLayout] = []
        flat_specs: list[FieldSpec] = []
        extra_per_slot = 0
        for item in pending:
            if isinstance(item, FieldSpec):
                entries.append(item)
                flat_specs.append(item)
                continue
            name, qdesc, slot_fields = item
            layout, per_slot = _build_quantized_projection_layout(
                name, qdesc, record_stride, slot_fields
            )
            extra_per_slot += per_slot
            flat_specs.extend(fs for _, fs in layout.slot_fields)
            entries.append(layout)

        self.fields = tuple(flat_specs)
        self.field_by_name = MappingProxyType({f.name: f for f in flat_specs})
        self.view_names = tuple(e.name for e in entries)
        self.record_stride = record_stride
        self.extra_vram_bytes_per_slot = extra_per_slot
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


def _make_slab_views(slab_u8: torch.Tensor, schema: SlotSchema) -> Mapping[str, torch.Tensor]:
    """Build zero-copy per-projection views over a `[num_slots, record_stride]` uint8 slab."""
    views: dict[str, torch.Tensor] = {}
    for entry in schema._entries:
        if isinstance(entry, FieldSpec):
            views[entry.name] = _make_plain_strided_view(slab_u8, entry)
        else:
            views[entry.name] = _wrap_quantized_slab(slab_u8, entry)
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


def _validate_quantized_slot(
    idx: int,
    fspec: FieldSpec,
    val: object,
) -> tuple[WeightSource, int | None]:
    src = _require_plain_source(val, label=f"Item {idx} slot {fspec.name!r}")
    dt, sh = _source_meta(src)
    if dt is not fspec.dtype:
        raise ValueError(f"Item {idx} slot {fspec.name!r} dtype {dt} != {fspec.dtype}.")
    if fspec.variable_bytes:
        if len(sh) != 1 or src.nbytes == 0 or src.nbytes > fspec.nbytes:
            raise ValueError(
                f"Item {idx} slot {fspec.name!r} shape={sh} nbytes={src.nbytes} "
                f"outside 1-D [1, {fspec.nbytes}]."
            )
        return src, sh[0]
    if sh != fspec.shape:
        raise ValueError(f"Item {idx} slot {fspec.name!r} shape {sh} != {fspec.shape}.")
    return src, None


def _validate_quantized_projection(
    idx: int,
    proj: _QuantizedProjectionLayout,
    val: object,
    shell_cache: dict[tuple[str, tuple[tuple[str, int], ...]], QuantizedWeight],
) -> tuple[list[tuple[int, WeightSource]], dict[str, torch.Tensor]]:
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

    packed: list[tuple[int, WeightSource]] = []
    var_lens: list[tuple[str, int]] = []
    for sn, fspec in proj.slot_fields:
        src, vlen = _validate_quantized_slot(idx, fspec, spec.storage[sn])
        if vlen is not None:
            var_lens.append((sn, vlen))
        packed.append((fspec.record_offset, src))

    cpu_slots = {
        sn: _read_bounded_cpu_slot(spec.storage[sn], f"{proj.name}.{sn}")
        for sn in proj.cpu_validated_slots
        if sn in spec.storage
    }
    if proj.has_variable_bytes or cpu_slots:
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
    return packed, cpu_slots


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
        self._total_items: int = 0

        self._raw = _core.SlabPool(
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
    def total_registered_items(self) -> int:
        return self._total_items

    @property
    def slot_map_bytes(self) -> int:
        return self._total_items * 4

    def _vram_bytes_for(self, target_slots: int, scratch_slots: int) -> int:
        cold = max(0, self._total_items - target_slots)
        is_hybrid = target_slots > 0 and cold > 0
        host_slots = cold + 1 if is_hybrid else cold
        map_mult = 3 if is_hybrid else 1
        return (
            (target_slots + scratch_slots) * self.schema.record_stride
            + map_mult * self.slot_map_bytes
            + (target_slots + scratch_slots + host_slots) * self.schema.extra_vram_bytes_per_slot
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
        slot_unit = stride + off
        total = self._total_items
        if total > 0 and budget >= self._vram_bytes_for(total, sc):
            if cap_to_registered:
                return total
            return (budget - sc * slot_unit - self.slot_map_bytes) // slot_unit
        if total == 0:
            avail = budget - sc * slot_unit
            return 0 if avail <= 0 else avail // slot_unit
        avail = budget - sc * slot_unit - 3 * self.slot_map_bytes - (total + 1) * off
        if avail <= 0:
            return 0
        return avail // stride

    def _resolve_target_slots(
        self,
        *,
        max_slots: int | None,
        vram_budget: int | None,
        sc: int,
    ) -> int:
        total = self._total_items
        if total <= 0:
            raise ValueError("SlabPool.load() requires at least one registered group.")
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

        Unloads any existing slabs first (zero 2x peak VRAM spike). Items that
        fit in VRAM are loaded directly into the VRAM slab; any remaining items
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
        cold = max(0, self._total_items - target_slots)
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
                torch.full((self._total_items,), -1, dtype=torch.int32, device=self.device)
                if target_slots > 0
                else None
            )
            new_host_maps_buf = (
                torch.full((self._total_items,), -1, dtype=torch.int32, device=self.device)
                if host_slots > 0
                else None
            )
            new_hit_counts_buf = (
                torch.zeros((self._total_items,), dtype=torch.int32, device=self.device)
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

    def _validate_group_items(
        self,
        items: Sequence[Mapping[str, SlabFieldSource]],
    ) -> list[list[tuple[int, WeightSource]]]:
        validated_records: list[list[tuple[int, WeightSource]]] = []
        proj_cpu_slots: dict[str, dict[str, list[torch.Tensor]]] = {}
        proj_by_name: dict[str, _QuantizedProjectionLayout] = {}
        shell_cache: dict[tuple[str, tuple[tuple[str, int], ...]], QuantizedWeight] = {}

        for idx, item_map in enumerate(items):
            record_fields: list[tuple[int, WeightSource]] = []
            for entry in self.schema._entries:
                if entry.name not in item_map:
                    raise ValueError(f"Item {idx} missing schema field {entry.name!r}.")
                val = item_map[entry.name]
                if isinstance(entry, FieldSpec):
                    record_fields.append(_validate_plain_field(idx, entry, val))
                else:
                    packed, cpu_slots = _validate_quantized_projection(idx, entry, val, shell_cache)
                    record_fields.extend(packed)
                    if cpu_slots:
                        proj_by_name[entry.name] = entry
                        per_slot = proj_cpu_slots.setdefault(entry.name, {})
                        for sn, tensor in cpu_slots.items():
                            per_slot.setdefault(sn, []).append(tensor)
            validated_records.append(record_fields)

        num_items = len(items)
        for proj_name, slot_lists in proj_cpu_slots.items():
            proj = proj_by_name[proj_name]
            with torch.inference_mode(False):
                meta_slab = torch.empty(
                    (num_items, self.schema.record_stride), dtype=torch.uint8, device="meta"
                )
                shell_3d = _wrap_quantized_slab(meta_slab, proj)
            cpu_payload = {sn: torch.stack(ts, dim=0) for sn, ts in slot_lists.items()}
            slot_offsets_by_name = {sn: fs.record_offset for sn, fs in proj.slot_fields}
            for payload_slot, offset_slot in proj.variable_storage_slots:
                cpu_payload[offset_slot] = (
                    torch.arange(num_items, dtype=torch.int64) * self.schema.record_stride
                    + slot_offsets_by_name[payload_slot]
                )
            shell_3d.validate_cpu_slots(cpu_payload)

        return validated_records

    def register_group(
        self,
        group_id: Hashable,
        items: Sequence[Mapping[str, SlabFieldSource]],
    ) -> None:
        """Register one group's items as 1-DMA packed records while unloaded."""
        if self.is_loaded:
            raise RuntimeError(
                "cannot register_group while SlabPool is loaded; call unload() first."
            )
        if group_id in self._group_id_to_int:
            raise ValueError(f"Slab group {group_id!r} already registered.")
        if not items:
            raise ValueError("items must be non-empty.")

        gid = len(self._group_id_to_int)
        validated_fields = self._validate_group_items(items)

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
        """Step-boundary adaptive promotion: consume GPU `hit_counts` and swap hot host items into VRAM."""
        limit = _require_int(max_promotions, "max_promotions")
        if limit < 0:
            raise ValueError(f"max_promotions must be >= 0; got {limit}.")
        return self._raw.promote(limit, self._copy_stream_handle(), self._compute_stream_handle())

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
                assert self._vram_views is not None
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
                        f"No available scratch slots for group {group_id!r} items {remaining}."
                    )
                assert self._scratch_views is not None
                sids = tuple(s for _, s in pairs)
                try:
                    yield SlabWave(
                        index=wave_idx,
                        group_id=group_id,
                        item_ids=tuple(e for e, _ in pairs),
                        slot_ids=sids,
                        item_to_slot=self._build_wave_map(group_id, pairs),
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
