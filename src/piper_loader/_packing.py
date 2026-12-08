"""Packed 64B-aligned byte-slab layouts, zero-copy views, and shared cache budget helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

import torch
from piper_kernels.cache import CacheMode, CachePolicy, SlotCache, slot_cache_storage_specs
from piper_kernels.weights import QuantizedWeight

from .checkpoint import MAX_CPU_VALIDATED_SLOT_BYTES, FileSlice, QuantizedSpec, WeightSource

FIELD_ALIGN = 64
WeightCacheSource = WeightSource | QuantizedSpec | QuantizedWeight


class _Budgetable(Protocol):
    @property
    def min_vram_bytes(self) -> int: ...
    @property
    def full_vram_bytes(self) -> int: ...


def align_up(n: int, align: int = FIELD_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0; got {value}.")
    return value


def require_pos_int(value: object, name: str) -> int:
    val = require_nonneg_int(value, name)
    if val < 1:
        raise ValueError(f"{name} must be >= 1; got {val}.")
    return val


def require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {type(value).__name__}.")
    return value


def require_finite_float(
    value: object,
    name: str,
    *,
    gt: float | None = None,
    ge: float | None = None,
    le: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number; got {type(value).__name__}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if gt is not None and not (val > gt):
        raise ValueError(f"{name} must be > {gt}; got {value!r}.")
    if ge is not None and not (val >= ge):
        raise ValueError(f"{name} must be >= {ge}; got {value!r}.")
    if le is not None and not (val <= le):
        raise ValueError(f"{name} must be <= {le}; got {value!r}.")
    return val


def allocated_device_bytes(
    tensors: Iterable[torch.Tensor | None],
    caches: Iterable[SlotCache] = (),
) -> int:
    """Sum exact byte sizes of unique device-side tensors owned by a cache."""
    seen: set[int] = set()
    total = 0

    def _add(t: torch.Tensor | None) -> None:
        nonlocal total
        if t is not None and id(t) not in seen:
            seen.add(id(t))
            total += int(t.nbytes)

    for tensor in tensors:
        _add(tensor)
    for cache in caches:
        for dt in cache.directory_tensors():
            _add(dt)
        for slab in cache.slabs:
            _add(slab.device)
            _add(slab.device_offsets)
            _add(slab.host_offsets)
    return total


def slot_cache_dir_bytes(
    num_items: int, num_resident: int, num_scratch: int, mode: CacheMode, policy: CachePolicy
) -> int:
    specs = slot_cache_storage_specs(
        num_items=num_items,
        num_resident=num_resident,
        num_scratch=num_scratch,
        mode=mode,
        policy=policy,
    )
    return sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs.tensors.values())


def alloc_host_slab(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    if device.type == "meta":
        return torch.empty(shape, dtype=torch.uint8, device="meta")
    return torch.empty(shape, dtype=torch.uint8, pin_memory=True)


def validate_id_tensor(ids: torch.Tensor, device: torch.device, name: str) -> None:
    if ids.device != device:
        raise ValueError(f"{name} must be on {device}; got {ids.device}.")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must have dtype int32 or int64; got {ids.dtype}.")


def identity_fetch(ids: torch.Tensor, num_items: int) -> torch.Tensor:
    return torch.where((ids >= 0) & (ids < num_items), ids, -1).to(torch.int32)


def sync_if_live_cuda(device: torch.device, probe: torch.Tensor | None) -> None:
    if (
        device.type == "cuda"
        and probe is not None
        and type(probe) is torch.Tensor
        and torch.cuda.is_available()
    ):
        torch.cuda.synchronize(device)


def _extract_budget_bound(target: _Budgetable | tuple[int, int]) -> tuple[int, int]:
    if isinstance(target, tuple):
        if len(target) != 2:
            raise ValueError(f"Budget bound tuple must be (min_bytes, full_bytes); got len={len(target)}.")
        mn, full = require_nonneg_int(target[0], "min_bytes"), require_nonneg_int(target[1], "full_bytes")
    else:
        mn, full = target.min_vram_bytes, target.full_vram_bytes
    if mn > full:
        raise ValueError(f"min_vram_bytes ({mn}) exceeds full_vram_bytes ({full}).")
    return mn, full


def split_vram_budget(
    targets: Sequence[_Budgetable | tuple[int, int]],
    vram_bytes: int | None,
) -> list[int | None]:
    """Split `vram_bytes` proportionally across caches (`WeightCache`, `PageCache`, or `(min, full)` pairs).

    Returns one per-target `vram_bytes` budget (`None` when a target fits completely in VRAM).
    Pass `vram_bytes=None` for all-VRAM, or `vram_bytes=0` for minimum offloaded budgets.
    """
    if not targets:
        return []
    bounds = [_extract_budget_bound(t) for t in targets]
    if vram_bytes is None:
        return [None] * len(bounds)
    budget = require_nonneg_int(vram_bytes, "vram_bytes")
    total_min = sum(mn for mn, _ in bounds)
    total_full = sum(full for _, full in bounds)
    if budget >= total_full:
        return [None] * len(bounds)
    if budget == 0:
        return [None if mn >= full else mn for mn, full in bounds]
    if budget < total_min:
        raise ValueError(f"vram_bytes ({budget}) is below combined min_vram_bytes ({total_min}).")

    slack = budget - total_min
    total_want = max(1, total_full - total_min)
    alloc = [mn + min(full - mn, (slack * (full - mn)) // total_want) for mn, full in bounds]
    rem = budget - sum(alloc)
    for i, (_, full) in enumerate(bounds):
        if rem <= 0:
            break
        take = min(rem, full - alloc[i])
        alloc[i] += take
        rem -= take
    return [None if a >= full else a for a, (_, full) in zip(alloc, bounds, strict=True)]


@dataclass(frozen=True, slots=True)
class PackedField:
    """One fixed-size tensor field inside a packed `[num_slots, record_stride]` uint8 slab."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    nbytes: int
    offset: int


@dataclass(frozen=True, slots=True)
class PackedLayout:
    """Contiguous 64B-aligned byte layout for fixed-size multi-field records/pages."""

    fields: tuple[PackedField, ...]
    field_by_name: Mapping[str, PackedField]
    record_stride: int

    @classmethod
    def from_item_specs(
        cls, specs: Mapping[str, tuple[tuple[int, ...], torch.dtype]]
    ) -> PackedLayout:
        if not specs:
            raise ValueError("specs must contain at least one field.")
        fields: list[PackedField] = []
        offset = 0
        for name, (raw_shape, dtype) in specs.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Field name must be a non-empty str; got {name!r}.")
            if not isinstance(dtype, torch.dtype):
                raise TypeError(f"Field {name!r} dtype must be a torch.dtype; got {dtype!r}.")
            shape = tuple(require_pos_int(d, f"Field {name!r} dim") for d in raw_shape)
            nbytes = math.prod(shape) * dtype.itemsize
            fields.append(PackedField(name, dtype, shape, nbytes, offset))
            offset = align_up(offset + nbytes)
        stride = max(FIELD_ALIGN, align_up(offset))
        return cls(tuple(fields), MappingProxyType({f.name: f for f in fields}), stride)

    def make_views(self, slab_u8: torch.Tensor) -> Mapping[str, torch.Tensor]:
        return MappingProxyType({f.name: make_strided_view(slab_u8, f) for f in self.fields})


def make_strided_view(slab_u8: torch.Tensor, field: PackedField) -> torch.Tensor:
    """Build a zero-copy `[num_slots, *field.shape]` view inside a 2-D uint8 slab (compile-safe)."""
    num_slots, stride_bytes = int(slab_u8.shape[0]), int(slab_u8.shape[1])
    elem_bytes = field.dtype.itemsize
    if field.offset % elem_bytes != 0 or stride_bytes % elem_bytes != 0:
        raise ValueError(
            f"Field {field.name!r} alignment incompatible with dtype {field.dtype} ({elem_bytes}B)."
        )
    return slab_u8[:, field.offset : field.offset + field.nbytes].view(field.dtype).view(
        num_slots, *field.shape
    )


@dataclass(frozen=True, slots=True)
class QuantizedProjectionLayout:
    """Packed metadata + optional variable-byte arena layout for one `QuantizedWeight` field."""

    name: str
    wrapper_type: type[QuantizedWeight]
    metadata: Mapping[str, Any]
    fixed_slot_fields: tuple[tuple[str, PackedField], ...]
    variable_slots: tuple[tuple[str, str, int], ...]  # (payload_slot, offset_slot, table_idx)


@dataclass(frozen=True, slots=True)
class WeightRecordSchema:
    """Inferred packed layout across plain and `QuantizedWeight` fields for a `WeightCache`."""

    entries: tuple[PackedField | QuantizedProjectionLayout, ...]
    record_stride: int
    num_offset_tables: int
    view_names: tuple[str, ...]
    sub_offsets_field: PackedField | None = None


@dataclass(frozen=True, slots=True)
class ValidatedWeightItem:
    """Validated packed fixed fields and optional variable payload fields for one item."""

    fixed_fields: tuple[tuple[int, WeightSource], ...]
    payload_sources: tuple[WeightSource, ...]
    sub_offsets: tuple[int, ...]
    payload_stride: int


def _source_meta(src: WeightSource) -> tuple[torch.dtype, tuple[int, ...]]:
    return (src.dtype, src.shape) if isinstance(src, FileSlice) else (src.dtype, tuple(int(d) for d in src.shape))


def _require_plain(value: object, label: str) -> WeightSource:
    if isinstance(value, FileSlice) or (
        isinstance(value, torch.Tensor) and not isinstance(value, QuantizedWeight)
    ):
        return value
    raise TypeError(f"{label} expected Tensor or FileSlice; got {type(value).__name__}.")


def _normalize_quantized(value: object, label: str) -> QuantizedSpec:
    if isinstance(value, QuantizedWeight):
        storage_map, metadata = value.as_storage()
        return QuantizedSpec(wrapper_type=type(value), storage=storage_map, metadata=dict(metadata))
    if not isinstance(value, QuantizedSpec):
        raise TypeError(f"{label} expected QuantizedSpec or QuantizedWeight; got {type(value).__name__}.")
    if value.active_type is not None and value.active_type is not value.wrapper_type:
        raise ValueError(
            f"{label} specifies active_type={value.active_type.__name__} != "
            f"wrapper_type={value.wrapper_type.__name__}; WeightCache wraps weights zero-copy."
        )
    return value


def _infer_plain_field(name: str, sources: Sequence[WeightSource], offset: int) -> PackedField:
    dt0, sh0 = _source_meta(sources[0])
    max_len = sh0[0] if len(sh0) == 1 else 0
    same = True
    for idx, src in enumerate(sources[1:], start=1):
        dt, sh = _source_meta(src)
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
    if not shape or any(d <= 0 for d in shape):
        raise ValueError(f"Field {name!r} shape dims must be > 0; got {shape}.")
    return PackedField(name, dt0, shape, math.prod(shape) * dt0.itemsize, offset)


def _read_bounded_cpu(src: WeightSource, name: str) -> torch.Tensor:
    if src.nbytes > MAX_CPU_VALIDATED_SLOT_BYTES:
        raise ValueError(
            f"Metadata field {name!r} byte size ({src.nbytes}) exceeds max_bytes limit "
            f"({MAX_CPU_VALIDATED_SLOT_BYTES})."
        )
    if isinstance(src, FileSlice):
        return src.read_cpu(max_bytes=MAX_CPU_VALIDATED_SLOT_BYTES)
    if src.device.type != "cpu" or src.requires_grad:
        raise ValueError(f"Host tensor {name!r} must be a frozen CPU tensor.")
    return src.detach().contiguous()


def wrap_quantized_slab(
    slab_u8: torch.Tensor,
    proj: QuantizedProjectionLayout,
    *,
    payload_arena: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
) -> QuantizedWeight:
    tensors: dict[str, torch.Tensor] = {
        sn: make_strided_view(slab_u8, fspec) for sn, fspec in proj.fixed_slot_fields
    }
    if proj.variable_slots:
        if payload_arena is None or slot_offsets is None:
            raise ValueError(f"Projection {proj.name!r} requires payload_arena and slot_offsets.")
        for payload_slot, offset_slot, table_idx in proj.variable_slots:
            tensors[payload_slot] = payload_arena
            tensors[offset_slot] = slot_offsets[table_idx]
    return proj.wrapper_type.from_storage(tensors, proj.metadata)


def make_weight_views(
    slab_u8: torch.Tensor,
    schema: WeightRecordSchema,
    *,
    payload_arena: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
) -> Mapping[str, torch.Tensor]:
    return MappingProxyType(
        {
            e.name: (
                make_strided_view(slab_u8, e)
                if isinstance(e, PackedField)
                else wrap_quantized_slab(
                    slab_u8, e, payload_arena=payload_arena, slot_offsets=slot_offsets
                )
            )
            for e in schema.entries
        }
    )


def _validate_quantized_column_items(
    name: str,
    wtype: type[QuantizedWeight],
    meta: dict[str, Any],
    specs: Sequence[QuantizedSpec],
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
                sn: _read_bounded_cpu(sp.storage[sn], f"{name}.{sn}")
                for sn in cpu_names
                if sn in sp.storage
            }
            if cpu_slots:
                shell.validate_cpu_slots(cpu_slots)


def _process_quantized_column(
    name: str,
    specs: Sequence[QuantizedSpec],
    offset: int,
    num_tables: int,
    item_fixed: list[list[tuple[int, WeightSource]]],
    item_vars: list[list[WeightSource]],
) -> tuple[QuantizedProjectionLayout, int, int]:
    wtype, meta, slot_keys = specs[0].wrapper_type, dict(specs[0].metadata), tuple(specs[0].storage)
    if not (isinstance(wtype, type) and issubclass(wtype, QuantizedWeight)) or not slot_keys:
        raise TypeError(f"Projection {name!r} must use a QuantizedWeight subclass with non-empty storage.")
    for idx, sp in enumerate(specs[1:], start=1):
        if sp.wrapper_type is not wtype or sp.storage.keys() != specs[0].storage.keys() or sp.metadata != meta:
            raise ValueError(f"Item {idx} projection {name!r} is incompatible with item 0.")

    var_map = dict(wtype.variable_storage_slots)
    fixed_fields: list[tuple[str, PackedField]] = []
    var_slots: list[tuple[str, str, int]] = []
    for sn in slot_keys:
        col = [sp.storage[sn] for sp in specs]
        if sn in var_map:
            for i, s in enumerate(col):
                dt, sh = _source_meta(s)
                if dt is not torch.uint8 or len(sh) != 1 or sh[0] <= 0:
                    raise ValueError(f"Item {i} variable slot {name}.{sn!r} must be non-empty 1-D uint8.")
            var_slots.append((sn, var_map[sn], num_tables))
            num_tables += 1
            for i, s in enumerate(col):
                item_vars[i].append(s)
        else:
            fspec = _infer_plain_field(f"{name}.{sn}", col, offset)
            fixed_fields.append((sn, fspec))
            offset = align_up(offset + fspec.nbytes)
            for i, s in enumerate(col):
                item_fixed[i].append((fspec.offset, s))

    _validate_quantized_column_items(name, wtype, meta, specs, fixed_fields, var_slots)
    layout = QuantizedProjectionLayout(
        name, wtype, MappingProxyType(meta), tuple(fixed_fields), tuple(var_slots)
    )
    return layout, offset, num_tables


def _compute_payload_layouts(
    item_vars: Sequence[Sequence[WeightSource]],
) -> tuple[list[tuple[int, ...]], list[int]]:
    item_subs: list[tuple[int, ...]] = []
    item_strides: list[int] = []
    for vars_raw in item_vars:
        sub_offs: list[int] = []
        cursor = 0
        for psrc in vars_raw:
            sub_offs.append(cursor)
            cursor += align_up(psrc.nbytes)
        item_subs.append(tuple(sub_offs))
        item_strides.append(cursor)
    return item_subs, item_strides


def _build_validated_items(
    item_fixed: Sequence[Sequence[tuple[int, WeightSource]]],
    item_vars: Sequence[Sequence[WeightSource]],
    item_subs: Sequence[tuple[int, ...]],
    item_strides: Sequence[int],
    sub_offsets_field: PackedField | None,
) -> list[ValidatedWeightItem]:
    validated: list[ValidatedWeightItem] = []
    for fixed_raw, vars_raw, sub_offs, stride in zip(
        item_fixed, item_vars, item_subs, item_strides, strict=True
    ):
        fixed_fields = list(fixed_raw)
        if sub_offsets_field is not None:
            fixed_fields.append((sub_offsets_field.offset, torch.tensor(sub_offs, dtype=torch.int64)))
        validated.append(ValidatedWeightItem(tuple(fixed_fields), tuple(vars_raw), sub_offs, stride))
    return validated


def infer_and_validate_items(
    items: Sequence[Mapping[str, WeightCacheSource]],
) -> tuple[WeightRecordSchema, list[ValidatedWeightItem]]:
    """Single-pass packed schema inference, `meta`/CPU slot validation, and item normalization."""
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
    entries: list[PackedField | QuantizedProjectionLayout] = []
    offset = 0
    num_tables = 0

    for name in first_keys:
        if not isinstance(name, str) or not name:
            raise ValueError(f"Field name must be a non-empty str; got {name!r}.")
        if isinstance(items[0][name], (QuantizedSpec, QuantizedWeight)):
            specs = [_normalize_quantized(it[name], f"Item {i} field {name!r}") for i, it in enumerate(items)]
            proj, offset, num_tables = _process_quantized_column(
                name, specs, offset, num_tables, item_fixed, item_vars
            )
            entries.append(proj)
        else:
            plains = [_require_plain(it[name], f"Item {i} field {name!r}") for i, it in enumerate(items)]
            fspec = _infer_plain_field(name, plains, offset)
            offset = align_up(offset + fspec.nbytes)
            for i, s in enumerate(plains):
                item_fixed[i].append((fspec.offset, s))
            entries.append(fspec)

    item_subs, item_strides = _compute_payload_layouts(item_vars)
    sub_offsets_field: PackedField | None = None
    if num_tables > 1 and any(s != item_subs[0] for s in item_subs[1:]):
        sub_nbytes = num_tables * 8
        sub_offsets_field = PackedField("_sub_offsets", torch.int64, (num_tables,), sub_nbytes, offset)
        offset = align_up(offset + sub_nbytes)

    stride = max(FIELD_ALIGN, align_up(offset))
    schema = WeightRecordSchema(
        tuple(entries), stride, num_tables, tuple(e.name for e in entries), sub_offsets_field
    )
    with torch.inference_mode(False):
        make_weight_views(
            torch.empty((2, stride), dtype=torch.uint8, device="meta"),
            schema,
            payload_arena=torch.empty((256,), dtype=torch.uint8, device="meta") if num_tables else None,
            slot_offsets=torch.empty((num_tables, 2), dtype=torch.int64, device="meta") if num_tables else None,
        )

    return schema, _build_validated_items(item_fixed, item_vars, item_subs, item_strides, sub_offsets_field)
