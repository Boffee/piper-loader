"""Internal GPU-indexed slice pool over `WeightStore`, `GraphStager`, and `SlotDirectory`."""

from __future__ import annotations

import contextlib
import itertools
import math
import threading
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch
from piper_kernels.cache import (
    SlotDirectory,
    WavePlan,
    cache_build_wave_map_,
    cache_plan_fetch_,
    cache_plan_waves_,
    cache_scatter_slabs_,
    slot_directory_storage_specs,
)
from piper_kernels.weights import QuantizedWeight
from torch import nn

from . import _core
from ._packing import (
    FIELD_ALIGN,
    PackedField,
    ParamTarget,
    align_up,
    allocated_device_bytes,
    make_strided_view,
    require_nonneg_int,
    require_pos_int,
    run_best_effort,
    set_targets,
    sync_if_live_cuda,
)
from .checkpoint import (
    CheckpointValue,
    FileSlice,
    QuantizedSpec,
    WeightSource,
    _read_bounded_cpu_slot,
)
from .weight_store import WeightStore, _current_stream_handle, _device_ctx, _unregister_wids

_DEFAULT_TIER_TOLERANCE = 0.15
_DEFAULT_MAX_PROMOTE = 2
_DEFAULT_DECAY = 0.99
_DEFAULT_HYSTERESIS = 1.05
_SLICE_BOUNCE_TARGET_BYTES = 8 * 1024 * 1024
_SLICE_PIPELINE_MIN_BYTES = 256 * 1024

_POOL_ID_COUNTER = itertools.count(1)
_ACTIVE_POOLS: weakref.WeakValueDictionary[int, _SliceLoader] = weakref.WeakValueDictionary()

_SliceTarget = tuple[str, tuple[ParamTarget, ...], tuple[int, ...], torch.dtype]
_SliceEntry = tuple[str, str, tuple[str, ...], tuple[ParamTarget, ...], torch.Tensor, CheckpointValue | None]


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


@dataclass(frozen=True, slots=True)
class _QuantizedProjectionLayout:
    """Packed metadata + optional variable-byte arena layout for one `QuantizedWeight` field."""

    name: str
    wrapper_type: type[QuantizedWeight]
    metadata: Mapping[str, object]
    fixed_slot_fields: tuple[tuple[str, PackedField], ...]
    variable_slots: tuple[tuple[str, str, int], ...]  # (payload_slot, offset_slot, table_idx)


@dataclass(frozen=True, slots=True)
class _SliceLayout:
    """Inferred packed layout across plain and `QuantizedWeight` fields for an `offload_slices` pool."""

    entries: tuple[PackedField | _QuantizedProjectionLayout, ...]
    record_stride: int
    num_offset_tables: int


@dataclass(frozen=True, slots=True)
class _ValidatedSliceItem:
    """Validated packed fixed fields and per-table variable payload fields for one item."""

    fixed_fields: tuple[tuple[int, WeightSource], ...]
    payload_sources: tuple[WeightSource, ...]
    payload_strides: tuple[int, ...]


def _require_plain(value: object, label: str) -> WeightSource:
    if isinstance(value, FileSlice) or (
        isinstance(value, torch.Tensor) and not isinstance(value, QuantizedWeight)
    ):
        return value
    raise TypeError(f"{label} expected Tensor or FileSlice; got {type(value).__name__}.")


def _normalize_quantized(value: object, label: str) -> QuantizedSpec:
    if isinstance(value, QuantizedWeight):
        return QuantizedSpec.from_weight(value)
    if not isinstance(value, QuantizedSpec):
        raise TypeError(f"{label} expected QuantizedSpec or QuantizedWeight; got {type(value).__name__}.")
    if value.needs_transcode:
        raise ValueError(
            f"{label} specifies active_type={value.resolved_active_type.__name__} != "
            f"wrapper_type={value.wrapper_type.__name__}; offload_slices wraps weights zero-copy."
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
    return proj.wrapper_type.from_storage(tensors, proj.metadata)


def _make_weight_views(
    slab_u8: torch.Tensor,
    schema: _SliceLayout,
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
            for e in schema.entries
        }
    )


def _validate_quantized_column_items(
    name: str,
    wtype: type[QuantizedWeight],
    meta: dict[str, object],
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
                sn: _read_bounded_cpu_slot(
                    sp.storage[sn], f"{name}.{sn}", require_frozen_cpu=True
                )
                for sn in cpu_names
                if sn in sp.storage
            }
            if cpu_slots:
                shell.validate_cpu_slots(cpu_slots)


def _align_quantized_column(name: str, specs: Sequence[QuantizedSpec]) -> list[QuantizedSpec]:
    """Validate format/metadata parity and auto-align mixed storage layouts (e.g. uniform + variable-row)."""
    wtype, meta = specs[0].wrapper_type, dict(specs[0].metadata)
    if not (isinstance(wtype, type) and issubclass(wtype, QuantizedWeight)) or not specs[0].storage:
        raise TypeError(f"Projection {name!r} must use a QuantizedWeight subclass with non-empty storage.")
    for idx, sp in enumerate(specs[1:], start=1):
        if sp.wrapper_type is not wtype or sp.metadata != meta:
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
    aligned_list: list[QuantizedSpec] = []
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
    specs: Sequence[QuantizedSpec],
    offset: int,
    num_tables: int,
    item_fixed: list[list[tuple[int, WeightSource]]],
    item_vars: list[list[WeightSource]],
) -> tuple[_QuantizedProjectionLayout, int, int]:
    aligned = _align_quantized_column(name, specs)
    wtype, meta, slot_keys = aligned[0].wrapper_type, dict(aligned[0].metadata), tuple(aligned[0].storage)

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
            offset = align_up(offset + fspec.nbytes)
            for i, s in enumerate(col):
                item_fixed[i].append((fspec.offset, s))

    _validate_quantized_column_items(name, wtype, meta, aligned, fixed_fields, var_slots)
    layout = _QuantizedProjectionLayout(
        name, wtype, MappingProxyType(meta), tuple(fixed_fields), tuple(var_slots)
    )
    return layout, offset, num_tables


def _infer_and_validate_items(
    items: Sequence[Mapping[str, CheckpointValue]],
) -> tuple[_SliceLayout, list[_ValidatedSliceItem]]:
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
    entries: list[PackedField | _QuantizedProjectionLayout] = []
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

    stride = max(FIELD_ALIGN, align_up(offset))
    schema = _SliceLayout(tuple(entries), stride, num_tables)
    with torch.inference_mode(False):
        _make_weight_views(
            torch.empty((2, stride), dtype=torch.uint8, device="meta"),
            schema,
            payload_arenas=tuple(
                torch.empty((256,), dtype=torch.uint8, device="meta") for _ in range(num_tables)
            ),
            slot_offsets=tuple(
                torch.empty((2,), dtype=torch.int64, device="meta") for _ in range(num_tables)
            ),
        )

    validated = [
        _ValidatedSliceItem(
            tuple(fixed_raw),
            tuple(vars_raw),
            tuple(align_up(psrc.nbytes) for psrc in vars_raw),
        )
        for fixed_raw, vars_raw in zip(item_fixed, item_vars, strict=True)
    ]
    return schema, validated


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


@dataclass(frozen=True, slots=True)
class _SliceModuleSpan:
    item_offset: int
    item_count: int
    offloadable_count: int
    aliases: tuple[tuple[str, str], ...] = ()  # (alias_rel_name, canonical_rel_name)


@dataclass(slots=True)
class _SliceBinding:
    pool: _SliceLoader
    span: _SliceModuleSpan
    rel_targets: tuple[_SliceTarget, ...]


@dataclass(frozen=True, slots=True)
class _WaveStreams:
    copy_stream: torch.cuda.Stream
    host_stream: torch.cuda.Stream
    plan_ready: torch.cuda.Event
    ctrl_d2h: torch.cuda.Event
    copy_join: torch.cuda.Event
    wave_ready: tuple[torch.cuda.Event, torch.cuda.Event]
    wave_done: tuple[torch.cuda.Event, torch.cuda.Event]

    @classmethod
    def create(cls, device: torch.device) -> _WaveStreams:
        def _ev() -> torch.cuda.Event:
            return torch.cuda.Event(enable_timing=False)

        with torch.cuda.device(device):
            return cls(
                torch.cuda.Stream(device=device),
                torch.cuda.Stream(device=device),
                _ev(),
                _ev(),
                _ev(),
                (_ev(), _ev()),
                (_ev(), _ev()),
            )


@dataclass(slots=True)
class _OffloadRuntime:
    directory: SlotDirectory
    res_counts: tuple[int, ...]
    item_bytes_gpu: tuple[torch.Tensor | None, ...]
    slot_bytes: tuple[int, ...]
    miss_items_gpu: torch.Tensor
    dst_slots_gpu: torch.Tensor
    num_misses_gpu: torch.Tensor
    miss_items_host: torch.Tensor
    num_misses_host: torch.Tensor
    wave_maps: tuple[torch.Tensor, torch.Tensor]
    bounce_slabs: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]
    chunk_slots: int
    group_id: int
    stager: _core.GraphStager | None


@dataclass(slots=True)
class _LoadedSliceState:
    dev_slabs: list[torch.Tensor]  # [dev_fixed, *dev_payloads]
    dev_offsets: tuple[torch.Tensor, ...]
    dev_offsets_host: tuple[tuple[int, ...], ...]
    views: Mapping[str, torch.Tensor]
    offload: _OffloadRuntime | None
    vram_bytes: int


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
    if isinstance(src, (FileSlice, QuantizedSpec)):
        return src.unbind(dim=0)
    if isinstance(src, QuantizedWeight):
        return QuantizedSpec.from_weight(src).unbind(dim=0)
    if src.ndim < 1 or src.shape[0] < 1:
        raise ValueError(
            f"offload_slices parameter {full_name!r} must have non-empty dim 0; got shape {tuple(src.shape)}."
        )
    return src.unbind(dim=0)


def _schema_grouping_key(schema: _SliceLayout) -> tuple[object, ...]:
    parts: list[object] = [schema.record_stride, schema.num_offset_tables]
    for e in schema.entries:
        if isinstance(e, PackedField):
            parts.append(("plain", e.name, e.dtype, e.shape, e.offset))
        else:
            assert isinstance(e, _QuantizedProjectionLayout)
            meta = tuple(sorted((k, repr(v)) for k, v in e.metadata.items()))
            fixed = tuple((sn, f.dtype, f.shape, f.offset) for sn, f in e.fixed_slot_fields)
            parts.append(("quant", e.name, e.wrapper_type, meta, fixed, e.variable_slots))
    return tuple(parts)


def _group_tiers(
    validated: Sequence[_ValidatedSliceItem], *, tolerance: float, pinned_ids: Sequence[int] = ()
) -> tuple[_TierSpec, ...]:
    pinned_set = set(pinned_ids)
    exact_map: dict[tuple[int, ...], list[int]] = {}
    for i, item in enumerate(validated):
        if i not in pinned_set:
            exact_map.setdefault(item.payload_strides, []).append(i)
    exact = tuple(
        _TierSpec(tuple(exact_map[k]), k)
        for k in sorted(exact_map, key=lambda s: (sum(s), s))
    )
    if tolerance == 0.0 or len(exact) <= 1:
        off_tiers = exact
    else:
        buckets: list[tuple[list[int], list[int], list[int]]] = []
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
        off_tiers = tuple(
            sorted(
                (_TierSpec(tuple(sorted(bids)), tuple(hi)) for bids, _, hi in buckets),
                key=lambda t: (t.total_payload_bytes, t.payload_strides, t.item_ids),
            )
        )
    if not pinned_ids:
        return off_tiers
    pinned = tuple(sorted(pinned_ids))
    pinned_bytes = sum(sum(validated[i].payload_strides) for i in pinned)
    return (*off_tiers, _TierSpec(pinned, (), pinned=True, pinned_payload_bytes=pinned_bytes))


def _scratch_strides(tiers: Sequence[_TierSpec], res_counts: Sequence[int], num_tables: int) -> tuple[int, ...]:
    return tuple(
        max((t.payload_strides[k] for t, rc in zip(tiers, res_counts, strict=True) if rc < t.count), default=0)
        for k in range(num_tables)
    )


def _pack_dev_offsets(
    tiers: Sequence[_TierSpec],
    res_counts: Sequence[int],
    table_idx: int,
    *,
    item_payload_strides: Sequence[tuple[int, ...]],
    tail_count: int,
    tail_stride: int,
) -> tuple[tuple[int, ...], int]:
    strides: list[int] = []
    for tier, cnt in zip(tiers, res_counts, strict=True):
        if cnt > 0:
            strides.extend(
                (item_payload_strides[e][table_idx] for e in tier.item_ids[:cnt])
                if tier.pinned
                else [tier.payload_strides[table_idx]] * cnt
            )
    strides.extend([tail_stride] * tail_count)
    offs = list(itertools.accumulate(strides, initial=0))
    return tuple(offs[:-1]), offs[-1]


def _choose_chunk_slots(max_active: int, max_item_bytes: int) -> int:
    if max_item_bytes <= 0:
        return max(1, max_active)
    fit = max(1, _SLICE_BOUNCE_TARGET_BYTES // max_item_bytes)
    if max_active >= 2 and max_active * max_item_bytes >= _SLICE_PIPELINE_MIN_BYTES:
        return min(fit, max(1, (max_active + 2) // 4))
    return min(fit, max_active)


@torch.library.custom_op("piper_loader::stage_slices_", mutates_args=("dev_slabs",))
def _stage_slices_op(
    pool_id: int,
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    dst_slots: torch.Tensor | None,
    dev_slabs: list[torch.Tensor],
    range_start: int,
    range_end: int,
    dst_slot_base: int,
    copy_ctrl_len: int,
) -> None:
    del dev_slabs
    pool = _ACTIVE_POOLS.get(pool_id)
    if pool is None:
        raise RuntimeError("Slice pool is no longer active; ModelLoader may have been closed.")
    pool._stage_slices(
        miss_items, num_misses, dst_slots, range_start, range_end, dst_slot_base, copy_ctrl_len
    )


@_stage_slices_op.register_fake
def _stage_slices_fake(
    pool_id: int,
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    dst_slots: torch.Tensor | None,
    dev_slabs: list[torch.Tensor],
    range_start: int,
    range_end: int,
    dst_slot_base: int,
    copy_ctrl_len: int,
) -> None:
    del pool_id, miss_items, num_misses, dst_slots, dev_slabs
    del range_start, range_end, dst_slot_base, copy_ctrl_len


class _SliceLoader:
    """Self-contained cross-layer GPU-indexed slice pool over `WeightStore` + `SlotDirectory`."""

    def __init__(
        self,
        store: WeightStore,
        schema: _SliceLayout,
        validated: Sequence[_ValidatedSliceItem],
        *,
        device: torch.device,
        max_active: int,
        num_modules: int,
        pinned_ids: Sequence[int] = (),
        max_module_items: int | None = None,
        tier_tolerance: float = _DEFAULT_TIER_TOLERANCE,
    ) -> None:
        self._pool_id = next(_POOL_ID_COUNTER)
        self.store, self.device, self.schema = store, device, schema
        self.num_items = len(validated)
        self._decay = _DEFAULT_DECAY ** (1.0 / require_pos_int(num_modules, "num_modules"))
        self._max_active = min(require_pos_int(max_active, "max_active"), self.num_items)
        self._max_ctrl_items = max(
            self._max_active,
            self.num_items if max_module_items is None else min(max_module_items, self.num_items),
        )
        self._item_payload_strides = tuple(it.payload_strides for it in validated)
        self._item_payload_nbytes = tuple(tuple(s.nbytes for s in it.payload_sources) for it in validated)
        self._tiers = _group_tiers(validated, tolerance=tier_tolerance, pinned_ids=pinned_ids)
        self._fixed_wids: list[int] = []
        self._payload_wids: list[list[int]] = []
        self._streams: _WaveStreams | None = None
        self._state: _LoadedSliceState | None = None
        self._stream_lock = threading.Lock()
        self._closed = self._in_stream = False
        try:
            for item in validated:
                self._fixed_wids.append(store._register_packed_record(schema.record_stride, item.fixed_fields))
                if schema.num_offset_tables:
                    pwids: list[int] = []
                    self._payload_wids.append(pwids)
                    for psrc in item.payload_sources:
                        pwids.append(store._register(psrc))
            self._full_vram_bytes = (
                self.num_items * schema.record_stride
                + sum(sum(s) for s in self._item_payload_strides)
                + schema.num_offset_tables * self.num_items * 8
            )
            self._base_res_counts = self._compute_base_res_counts()
            self._min_vram_bytes = (
                self._full_vram_bytes
                if all(r >= t.count for r, t in zip(self._base_res_counts, self._tiers, strict=True))
                else min(self._offload_vram_bytes(self._base_res_counts), self._full_vram_bytes)
            )
        except BaseException:
            with contextlib.suppress(BaseException):
                self._unregister_all()
            self._closed = True
            raise
        _ACTIVE_POOLS[self._pool_id] = self

    def _has_item_tier(self) -> bool:
        return len(self._tiers) > 1 or any(t.pinned for t in self._tiers)

    def _offload_vram_bytes(self, res_counts: Sequence[int]) -> int:
        total_res = sum(res_counts)
        total_slots = total_res + self._max_active
        num_tables = self.schema.num_offset_tables
        total = total_slots * self.schema.record_stride + _slot_directory_dir_bytes(
            self.num_items,
            total_res,
            self._max_active,
            has_item_tier=self._has_item_tier(),
            num_tiers=len(self._tiers),
        )
        total += 2 * self.num_items * 4 + (2 * self._max_ctrl_items + 1) * 4
        if num_tables:
            scr_strides = _scratch_strides(self._tiers, res_counts, num_tables)
            total += sum(
                t.pinned_payload_bytes if t.pinned else r * t.total_payload_bytes
                for r, t in zip(res_counts, self._tiers, strict=True)
            )
            total += self._max_active * sum(scr_strides) + num_tables * (total_slots * 8 + self.num_items * 4)
        return total

    def _compute_base_res_counts(self) -> tuple[int, ...]:
        res = [t.count if t.pinned else 0 for t in self._tiers]
        if len(self._tiers) <= 1 or self.schema.num_offset_tables == 0:
            return tuple(res)
        # Auto-pin any giant tier whose full residency costs <= the scratch overhead it forces.
        while True:
            off_idxs = [i for i, t in enumerate(self._tiers) if not t.pinned and res[i] < t.count]
            if len(off_idxs) <= 1:
                break
            best_i, best_cost = -1, self._offload_vram_bytes(res)
            for i in off_idxs:
                cand = list(res)
                cand[i] = self._tiers[i].count
                if (cost := self._offload_vram_bytes(cand)) < best_cost:
                    best_i, best_cost = i, cost
            if best_i < 0:
                break
            res[best_i] = self._tiers[best_i].count
        return tuple(res)

    def _fit_tier_surplus(self, res: list[int], off_idxs: list[int], budget: int) -> None:
        surplus = budget - self._offload_vram_bytes(res)
        if surplus <= 0:
            return
        total_w = sum(self._tiers[i].count for i in off_idxs)
        for i in off_idxs:
            t = self._tiers[i]
            per_slot = self.schema.record_stride + t.total_payload_bytes + 8 * self.schema.num_offset_tables + 4
            res[i] = min(t.count, res[i] + max(0, int((surplus * t.count / total_w) // per_slot)))
        while self._offload_vram_bytes(res) > budget:
            shrunk = next((i for i in reversed(off_idxs) if res[i] > self._base_res_counts[i]), -1)
            if shrunk < 0:
                break
            res[shrunk] -= 1
        while True:
            progressed = False
            for i in off_idxs:
                if res[i] < self._tiers[i].count:
                    res[i] += 1
                    if self._offload_vram_bytes(res) <= budget:
                        progressed = True
                    else:
                        res[i] -= 1
            if not progressed:
                break

    def plan_res_counts(self, budget: int | None) -> tuple[int, ...] | None:
        """Return per-tier resident counts for `budget`, or `None` when all-VRAM fits."""
        if budget is None or budget >= self._full_vram_bytes:
            return None
        if budget < self._min_vram_bytes:
            raise ValueError(
                f"vram_bytes ({budget}) is below minimum required ({self._min_vram_bytes}) for "
                f"max_active_slices={self._max_active} scratch slots and SlotDirectory metadata."
            )
        res = list(self._base_res_counts)
        off_idxs = [i for i, t in enumerate(self._tiers) if not t.pinned and res[i] < t.count]
        if not off_idxs:
            return None
        self._fit_tier_surplus(res, off_idxs, budget)
        return None if all(r >= t.count for r, t in zip(res, self._tiers, strict=True)) else tuple(res)

    @property
    def full_vram_bytes(self) -> int:
        return self._full_vram_bytes

    @property
    def min_vram_bytes(self) -> int:
        return self._min_vram_bytes

    def vram_for(self, plan: Sequence[int] | None) -> int:
        return self._full_vram_bytes if plan is None else self._offload_vram_bytes(plan)

    @property
    def vram_bytes(self) -> int:
        return 0 if self._state is None else self._state.vram_bytes

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and self._state.offload is not None

    @property
    def has_active_stream(self) -> bool:
        with self._stream_lock:
            return self._in_stream

    def validate_offload_device(self) -> None:
        if self.device.type not in ("cuda", "meta"):
            raise ValueError(
                f"Offloaded offload_slices requires a CUDA/ROCm GPU or meta device; got {self.device}."
            )
        if self.device.type == "cuda" and not self.store.runtime.supports_host_func:
            raise RuntimeError(
                "Offloaded offload_slices requires GpuRuntime.supports_host_func."
            )

    @property
    def current_res_counts(self) -> tuple[int, ...] | None:
        return None if self._state is None or self._state.offload is None else self._state.offload.res_counts

    def _populate_slots(
        self,
        dev_slabs: Sequence[torch.Tensor],
        dev_offsets_host: Sequence[Sequence[int]],
        item_ids: Sequence[int],
        slot_indices: Sequence[int],
    ) -> None:
        if not item_ids or self.device.type == "meta" or type(dev_slabs[0]) is not torch.Tensor:
            return
        stride = self.schema.record_stride
        transfers: list[tuple[torch.Tensor, list[int], list[int]]] = [
            (dev_slabs[0], [self._fixed_wids[e] for e in item_ids], [s * stride for s in slot_indices]),
            *(
                (
                    dev_pay,
                    [self._payload_wids[e][k] for e in item_ids],
                    [dev_offsets_host[k][s] for s in slot_indices],
                )
                for k, dev_pay in enumerate(dev_slabs[1:])
            ),
        ]
        cooled: list[int] = []
        try:
            for dst, wids, offsets in transfers:
                if self.device.type == "cpu":
                    self.store._read_cpu_region(wids, dst, offsets)
                else:
                    ticket = self.store._transfer_region_to_gpu(
                        wids, dst, offsets, stream=_current_stream_handle(self.device)
                    )
                    self.store._sync_ticket(ticket, device=self.device)
                    cooled.extend(wids)
        finally:
            if cooled:
                self.store._cool_weights(cooled)

    def _alloc_slabs(
        self, num_slots: int, pay_plans: Sequence[tuple[tuple[int, ...], int]]
    ) -> tuple[list[torch.Tensor], tuple[torch.Tensor, ...], tuple[tuple[int, ...], ...], Mapping[str, torch.Tensor]]:
        dev_offsets_host = tuple(offs for offs, _ in pay_plans)
        with torch.inference_mode(False):
            # Zero-init CPU slabs so Rust `&mut [u8]` never observes uninitialized bytes
            # (including inter-field alignment gaps) when `_read_cpu_region` runs.
            alloc = torch.zeros if self.device.type == "cpu" else torch.empty
            dev_fixed = alloc((num_slots, self.schema.record_stride), dtype=torch.uint8, device=self.device)
            dev_payloads = tuple(
                alloc((total_pay,), dtype=torch.uint8, device=self.device) for _, total_pay in pay_plans
            )
            dev_offsets = tuple(
                torch.tensor(offs, dtype=torch.int64, device=self.device) for offs in dev_offsets_host
            )
            views = _make_weight_views(
                dev_fixed, self.schema, payload_arenas=dev_payloads, slot_offsets=dev_offsets
            )
        return [dev_fixed, *dev_payloads], dev_offsets, dev_offsets_host, views

    def _load_all_vram(self) -> _LoadedSliceState:
        pay_plans = [
            (tuple(offs[:-1]), offs[-1])
            for k in range(self.schema.num_offset_tables)
            for offs in (list(itertools.accumulate((s[k] for s in self._item_payload_strides), initial=0)),)
        ]
        dev_slabs, dev_offsets, dev_offsets_host, views = self._alloc_slabs(self.num_items, pay_plans)
        all_ids = range(self.num_items)
        self._populate_slots(dev_slabs, dev_offsets_host, all_ids, all_ids)
        return _LoadedSliceState(
            dev_slabs, dev_offsets, dev_offsets_host, views, None,
            allocated_device_bytes((*dev_slabs, *dev_offsets)),
        )

    def _build_offload_runtime(
        self,
        res_counts: tuple[int, ...],
        scr_strides: tuple[int, ...],
        directory: SlotDirectory,
        stager: _core.GraphStager | None,
    ) -> _OffloadRuntime:
        num_tables = self.schema.num_offset_tables
        off_tiers = [t for t, rc in zip(self._tiers, res_counts, strict=True) if not t.pinned and rc < t.count]
        off_items = {e for t in off_tiers for e in t.item_ids}
        slot_bytes = (self.schema.record_stride, *scr_strides)
        chunk_slots = _choose_chunk_slots(self._max_active, sum(slot_bytes))
        pin, host_dev = self.device.type == "cuda", "meta" if self.device.type == "meta" else "cpu"

        with torch.inference_mode(False):
            item_bytes_gpu: tuple[torch.Tensor | None, ...] = (
                None,
                *(
                    torch.tensor(
                        [self._item_payload_nbytes[e][k] if e in off_items else 0 for e in range(self.num_items)],
                        dtype=torch.int32, device=self.device,
                    )
                    for k in range(num_tables)
                ),
            )
            miss_g = torch.empty((self._max_ctrl_items,), dtype=torch.int32, device=self.device)
            dst_g = torch.empty((self._max_ctrl_items,), dtype=torch.int32, device=self.device)
            num_g = torch.empty((1,), dtype=torch.int32, device=self.device)
            wmaps = (
                torch.empty((self.num_items,), dtype=torch.int32, device=self.device),
                torch.empty((self.num_items,), dtype=torch.int32, device=self.device),
            )
            miss_h = torch.empty((self._max_ctrl_items,), dtype=torch.int32, device=host_dev, pin_memory=pin)
            num_h = torch.empty((1,), dtype=torch.int32, device=host_dev, pin_memory=pin)
            b0, b1 = (
                tuple(
                    torch.empty((chunk_slots, sb), dtype=torch.uint8, device=host_dev, pin_memory=pin)
                    for sb in slot_bytes
                )
                for _ in range(2)
            )

        group_id = -1
        if stager is not None and self.device.type != "meta":
            first_off = next(t.item_ids[0] for t in off_tiers if t.item_ids)
            all_wids = [
                list(self._fixed_wids),
                *(
                    [
                        self._payload_wids[e if e in off_items else first_off][k]
                        for e in range(self.num_items)
                    ]
                    for k in range(num_tables)
                ),
            ]
            table_specs = [
                (wids, sb, (int(s0.data_ptr()), int(s1.data_ptr())), (int(s0.nbytes), int(s1.nbytes)))
                for wids, sb, s0, s1 in zip(all_wids, slot_bytes, b0, b1, strict=True)
            ]
            group_id = stager.register_indexed(
                self.num_items, int(miss_h.data_ptr()), int(miss_h.numel()), int(num_h.data_ptr()),
                table_specs, [miss_h, num_h, *b0, *b1],
            )
        return _OffloadRuntime(
            directory, res_counts, item_bytes_gpu, slot_bytes, miss_g, dst_g, num_g,
            miss_h, num_h, wmaps, (b0, b1), chunk_slots, group_id, stager,
        )

    def _load_offloaded(self, res_counts: tuple[int, ...]) -> _LoadedSliceState:
        self.validate_offload_device()
        stager: _core.GraphStager | None = None
        if self.device.type == "cuda":
            if self._streams is None:
                self._streams = _WaveStreams.create(self.device)
            dev_id = int(self.device.index) if self.device.index is not None else 0
            stager = _core.GraphStager(self.store._raw, dev_id)

        try:
            num_tables = self.schema.num_offset_tables
            total_res = sum(res_counts)
            res_items = [e for t, rc in zip(self._tiers, res_counts, strict=True) for e in t.item_ids[:rc]]
            scr_strides = _scratch_strides(self._tiers, res_counts, num_tables)
            pay_plans = [
                _pack_dev_offsets(
                    self._tiers, res_counts, k,
                    item_payload_strides=self._item_payload_strides,
                    tail_count=self._max_active, tail_stride=scr_strides[k],
                )
                for k in range(num_tables)
            ]
            item_tier: list[int] | None = None
            if self._has_item_tier():
                item_tier = [-1] * self.num_items
                for t_idx, (tier, rc) in enumerate(zip(self._tiers, res_counts, strict=True)):
                    if not tier.pinned and rc < tier.count:
                        for e in tier.item_ids:
                            item_tier[e] = t_idx

            dev_slabs, dev_offsets, dev_offsets_host, views = self._alloc_slabs(
                total_res + self._max_active, pay_plans
            )
            with torch.inference_mode(False):
                directory = SlotDirectory.empty(
                    num_items=self.num_items, num_resident=total_res, num_scratch=self._max_active,
                    policy="ewma", device=self.device, initial_resident_items=res_items,
                    tier_resident_counts=res_counts if len(self._tiers) > 1 else None,
                    item_tier=item_tier,
                )
            self._populate_slots(dev_slabs, dev_offsets_host, res_items, range(total_res))
            rt = self._build_offload_runtime(res_counts, scr_strides, directory, stager)
            if not res_items or num_tables > 0:
                sync_if_live_cuda(self.device, dev_slabs[0])
            vram = allocated_device_bytes(
                (
                    *dev_slabs, *dev_offsets, *(t for t in rt.item_bytes_gpu if t is not None),
                    rt.miss_items_gpu, rt.dst_slots_gpu, rt.num_misses_gpu, *rt.wave_maps,
                    *directory.directory_tensors(), directory.item_tier,
                )
            )
            return _LoadedSliceState(dev_slabs, dev_offsets, dev_offsets_host, views, rt, vram)
        except BaseException:
            if stager is not None:
                with contextlib.suppress(BaseException):
                    stager.close()
            raise

    def load(self, res_counts: tuple[int, ...] | None) -> None:
        self.unload()
        self._state = (
            self._load_all_vram()
            if res_counts is None
            else self._load_offloaded(res_counts)
        )

    def all_weight_ids(self) -> list[int]:
        return list(self._fixed_wids) + [w for row in self._payload_wids for w in row]

    def sync_streams(self) -> None:
        if self._streams is not None:
            with _device_ctx(self.device):
                self._streams.copy_stream.synchronize()
                self._streams.host_stream.synchronize()

    def unload(self) -> None:
        st = self._state
        if st is not None and st.offload is not None and st.offload.stager is not None:
            st.offload.stager.close()
        self._state = None
        if not self._closed and self.device.type != "meta":
            self.store._cool_weights(self.all_weight_ids())

    def close(self) -> None:
        steps = [self.unload]
        if not self._closed:
            self._closed = True
            steps.append(self._unregister_all)
        run_best_effort(steps)

    def gc_close(self) -> None:
        """Py_FinalizeEx-safe best-effort close without module-global lookups."""
        st = getattr(self, "_state", None)
        if st is not None:
            offload = getattr(st, "offload", None)
            stager = getattr(offload, "stager", None) if offload is not None else None
            if stager is not None:
                try:
                    stager.close()
                except Exception:
                    return
            self._state = None
        if not getattr(self, "_closed", True):
            self._closed = True
            host = getattr(self, "store", None)
            fixed = getattr(self, "_fixed_wids", None)
            payloads = getattr(self, "_payload_wids", None)
            wids: list[int] = []
            if fixed:
                wids.extend(fixed)
                fixed.clear()
            if payloads:
                for row in payloads:
                    wids.extend(row)
                payloads.clear()
            if host is not None:
                for wid in wids:
                    try:  # noqa: SIM105
                        host._unregister(wid)
                    except Exception:
                        pass

    def _unregister_all(self) -> None:
        wids = list(self._fixed_wids) + [w for row in self._payload_wids for w in row]
        self._fixed_wids.clear()
        self._payload_wids.clear()
        _unregister_wids(self.store, wids)

    def views_for(self, span: _SliceModuleSpan) -> Mapping[str, torch.Tensor]:
        """Return zero-copy views for a module (`[span.item_count, ...]` all-VRAM; `[total_slots, ...]` offloaded)."""
        st = self._state
        assert st is not None
        compiling = torch.compiler.is_compiling()
        if st.offload is not None:
            base = (
                _make_weight_views(
                    st.dev_slabs[0], self.schema, payload_arenas=st.dev_slabs[1:], slot_offsets=st.dev_offsets
                )
                if compiling
                else st.views
            )
        else:
            lo, hi = span.item_offset, span.item_offset + span.item_count
            base = (
                st.views
                if lo == 0 and hi == self.num_items and not compiling
                else _make_weight_views(
                    st.dev_slabs[0][lo:hi],
                    self.schema,
                    payload_arenas=st.dev_slabs[1:],
                    slot_offsets=tuple(off[lo:hi] for off in st.dev_offsets),
                )
            )
        if not span.aliases:
            return base
        return MappingProxyType({**base, **{alias: base[canon] for alias, canon in span.aliases}})

    @staticmethod
    def _copy_ctrl_to_host(
        rt: _OffloadRuntime, miss_items: torch.Tensor, num_misses: torch.Tensor, copy_len: int
    ) -> None:
        with torch.inference_mode(False):
            rt.num_misses_host.copy_(num_misses, non_blocking=True)
            rt.miss_items_host[:copy_len].copy_(miss_items[:copy_len], non_blocking=True)

    def _stage_slices(
        self,
        miss_items: torch.Tensor,
        num_misses: torch.Tensor,
        dst_slots: torch.Tensor | None,
        range_start: int,
        range_end: int,
        dst_slot_base: int,
        copy_ctrl_len: int,
    ) -> None:
        st = self._state
        if st is None or st.offload is None:
            raise RuntimeError("Slice pool is not loaded in offloaded mode.")
        rt = st.offload
        if rt.stager is None:
            return
        rt.stager.check_error()
        if copy_ctrl_len > 0:
            self._copy_ctrl_to_host(rt, miss_items, num_misses, copy_ctrl_len)
        if range_start >= range_end:
            return
        assert self._streams is not None
        stream = _current_stream_handle(self.device)
        host_stream = int(self._streams.host_stream.cuda_stream)
        dst_offs: list[torch.Tensor | None] = [None, *st.dev_offsets]
        for c, start in enumerate(range(range_start, range_end, rt.chunk_slots)):
            clen = min(rt.chunk_slots, range_end - start)
            rt.stager.stage_indexed_chunk(stream, host_stream, rt.group_id, c, start, clen)
            cache_scatter_slabs_(
                rt.bounce_slabs[c & 1], st.dev_slabs,
                num_items=num_misses, dst_offsets=dst_offs, slot_bytes=rt.slot_bytes,
                item_ids=miss_items, item_bytes=rt.item_bytes_gpu, dst_slots=dst_slots,
                dst_slot_start=0 if dst_slots is not None else dst_slot_base + c * rt.chunk_slots,
                slice_start=start, slice_len=clen,
            )

    def _stage_wave(
        self,
        st: _LoadedSliceState,
        rt: _OffloadRuntime,
        plan: WavePlan,
        wave: int,
        slot_idx: int,
        *,
        wave_slots: int,
        max_misses: int,
        double_buffer: bool,
        copy_ctrl_len: int = 0,
    ) -> None:
        cache_build_wave_map_(plan, rt.directory, wave, out=rt.wave_maps[slot_idx], double_buffer=double_buffer)
        w_start = wave * wave_slots
        _stage_slices_op(
            self._pool_id, plan.miss_items, plan.num_misses, None, st.dev_slabs,
            w_start, min(w_start + wave_slots, max_misses),
            rt.directory.num_resident + (slot_idx * wave_slots if double_buffer else 0),
            copy_ctrl_len,
        )

    def _resolve_num_waves(self, rt: _OffloadRuntime, *, capturing: bool, max_waves: int, wave_slots: int) -> int:
        if capturing or self.device.type == "meta":
            return max_waves
        if self._streams is not None:
            self._streams.ctrl_d2h.synchronize()
        actual = int(rt.num_misses_host[0].item())
        return 0 if actual <= 0 else min(max_waves, (actual + wave_slots - 1) // wave_slots)

    def _stream_waves_single(
        self,
        st: _LoadedSliceState,
        rt: _OffloadRuntime,
        plan: WavePlan,
        span: _SliceModuleSpan,
        ids: torch.Tensor,
        *,
        compiling: bool,
        capturing: bool,
        wave_slots: int,
        max_misses: int,
        max_waves: int,
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        lo, hi = span.item_offset, span.item_offset + span.item_count
        if not compiling:
            self._copy_ctrl_to_host(rt, plan.miss_items, plan.num_misses, max_misses)
            if not capturing and self._streams is not None:
                self._streams.ctrl_d2h.record(torch.cuda.current_stream(self.device))
        yield self.views_for(span), ids, rt.directory.item_to_slot[lo:hi], False
        num_waves = (
            max_waves
            if compiling
            else self._resolve_num_waves(rt, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots)
        )
        for w in range(num_waves):
            self._stage_wave(
                st, rt, plan, w, 0, wave_slots=wave_slots, max_misses=max_misses,
                double_buffer=False, copy_ctrl_len=max_misses if (compiling and w == 0) else 0,
            )
            yield self.views_for(span), ids, rt.wave_maps[0][lo:hi], True

    def _stream_waves(
        self,
        st: _LoadedSliceState,
        rt: _OffloadRuntime,
        span: _SliceModuleSpan,
        ids: torch.Tensor,
        *,
        compiling: bool,
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        lo, hi = span.item_offset, span.item_offset + span.item_count
        plan = cache_plan_waves_(
            ids, rt.directory, item_offset=lo, item_count=span.item_count,
            update_stats=True, decay=self._decay,
            out_miss_items=rt.miss_items_gpu, out_num_misses=rt.num_misses_gpu,
        )
        max_misses = min(int(ids.numel()), span.offloadable_count)
        if max_misses == 0:
            yield self.views_for(span), ids, rt.directory.item_to_slot[lo:hi], False
            return

        streams = self._streams
        n_scr = rt.directory.num_scratch
        eff_db = not compiling and streams is not None and n_scr >= 2 and n_scr % 2 == 0
        wave_slots = n_scr // 2 if eff_db else n_scr
        max_waves = (max_misses + wave_slots - 1) // wave_slots
        capturing = False if compiling else self.store.runtime.is_stream_capturing(_current_stream_handle(self.device))
        if not eff_db or streams is None:
            yield from self._stream_waves_single(
                st, rt, plan, span, ids, compiling=compiling, capturing=capturing,
                wave_slots=wave_slots, max_misses=max_misses, max_waves=max_waves,
            )
            return

        views = self.views_for(span)
        compute_stream, copy_stream = torch.cuda.current_stream(self.device), streams.copy_stream
        streams.plan_ready.record(compute_stream)
        copy_stream.wait_event(streams.plan_ready)
        exc_active = False
        try:
            with torch.cuda.stream(copy_stream):
                self._copy_ctrl_to_host(rt, plan.miss_items, plan.num_misses, max_misses)
                if not capturing:
                    streams.ctrl_d2h.record(copy_stream)
                self._stage_wave(st, rt, plan, 0, 0, wave_slots=wave_slots, max_misses=max_misses, double_buffer=True)
                streams.wave_ready[0].record(copy_stream)

            yield views, ids, rt.directory.item_to_slot[lo:hi], False
            num_waves = self._resolve_num_waves(rt, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots)
            for w in range(num_waves):
                slot_idx = w & 1
                compute_stream.wait_event(streams.wave_ready[slot_idx])
                if w + 1 < num_waves:
                    next_idx = (w + 1) & 1
                    if w >= 1:
                        copy_stream.wait_event(streams.wave_done[next_idx])
                    with torch.cuda.stream(copy_stream):
                        self._stage_wave(
                            st, rt, plan, w + 1, next_idx,
                            wave_slots=wave_slots, max_misses=max_misses, double_buffer=True,
                        )
                        streams.wave_ready[next_idx].record(copy_stream)
                yield views, ids, rt.wave_maps[slot_idx][lo:hi], True
                streams.wave_done[slot_idx].record(compute_stream)
        except BaseException:
            exc_active = True
            raise
        finally:
            try:
                streams.copy_join.record(copy_stream)
                compute_stream.wait_event(streams.copy_join)
            except BaseException:
                if not exc_active:
                    raise

    def stream_slices(
        self, span: _SliceModuleSpan, ids: torch.Tensor, *, promote: bool = True
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        st = self._state
        assert st is not None
        compiling = torch.compiler.is_compiling()
        if not compiling:
            with self._stream_lock:
                if self._in_stream:
                    raise RuntimeError("Cannot nest stream_slices() on the same offload_slices pool.")
                self._in_stream = True
        try:
            if st.offload is None:
                yield self.views_for(span), ids, None, False
                return
            rt = st.offload
            if ids.numel() <= self._max_active:
                plan = cache_plan_fetch_(
                    ids, rt.directory, item_offset=span.item_offset, item_count=span.item_count,
                    promote=promote, max_promote=_DEFAULT_MAX_PROMOTE, decay=self._decay,
                    hysteresis=_DEFAULT_HYSTERESIS, out_miss_items=rt.miss_items_gpu,
                    out_dst_slots=rt.dst_slots_gpu, out_num_misses=rt.num_misses_gpu,
                )
                max_misses = min(int(ids.numel()), span.offloadable_count)
                if max_misses > 0:
                    _stage_slices_op(
                        self._pool_id, plan.miss_items, plan.num_misses, plan.dst_slots,
                        st.dev_slabs, 0, max_misses, 0, max_misses,
                    )
                yield self.views_for(span), plan.slot_ids, None, False
                return
            yield from self._stream_waves(st, rt, span, ids, compiling=compiling)
        finally:
            if not compiling:
                with self._stream_lock:
                    self._in_stream = False

    def _select_rebalance_promotions(
        self, rt: _OffloadRuntime, *, max_promotions: int, hysteresis: float
    ) -> list[tuple[int, int]]:
        directory = rt.directory
        ewma = directory.ewma.detach().cpu().tolist()
        slot_to_item = directory.slot_to_item.detach().cpu().tolist()
        item_to_slot = directory.item_to_slot.detach().cpu().tolist()
        total_res = directory.num_resident
        candidates: list[tuple[float, int, int]] = []
        res_lo = 0
        for tier, rc in zip(self._tiers, rt.res_counts, strict=True):
            res_hi = res_lo + rc
            if not tier.pinned and 0 < rc < tier.count:
                victims = sorted(
                    (float("-inf"), s) if int(slot_to_item[s]) < 0 else (float(ewma[int(slot_to_item[s])]), s)
                    for s in range(res_lo, res_hi)
                )
                non_res = sorted(
                    ((float(ewma[e]), e) for e in tier.item_ids if not 0 <= int(item_to_slot[e]) < total_res),
                    key=lambda pair: (-pair[0], pair[1]),
                )
                for (c_score, c_item), (v_score, v_slot) in zip(non_res, victims, strict=False):
                    if c_score <= 0.0:
                        break
                    if v_score == float("-inf") or c_score > v_score * hysteresis:
                        candidates.append((c_score, c_item, v_slot))
                    else:
                        break
            res_lo = res_hi
        candidates.sort(key=lambda t: (-t[0], t[1]))
        return [(c_item, v_slot) for _, c_item, v_slot in candidates[:max_promotions]]

    def rebalance(
        self,
        *,
        max_promotions: int = _DEFAULT_MAX_PROMOTE,
        hysteresis: float = _DEFAULT_HYSTERESIS,
    ) -> int:
        """Step-boundary 1-way EWMA resident promotion via `WeightStore` + `commit_resident_()`."""
        st = self._state
        if st is None or st.offload is None or max_promotions <= 0:
            return 0
        rt = st.offload
        if rt.directory.num_resident <= 0 or self.device.type == "meta":
            return 0
        sync_if_live_cuda(self.device, st.dev_slabs[0])
        if rt.stager is not None:
            rt.stager.check_error()
        chosen = self._select_rebalance_promotions(rt, max_promotions=max_promotions, hysteresis=hysteresis)
        if not chosen:
            return 0
        promo_items = [c_item for c_item, _ in chosen]
        promo_slots = [v_slot for _, v_slot in chosen]
        try:
            self._populate_slots(st.dev_slabs, st.dev_offsets_host, promo_items, promo_slots)
            with torch.inference_mode(False):
                rt.directory.commit_resident_(promo_items, promo_slots)
            sync_if_live_cuda(self.device, st.dev_slabs[0])
        except BaseException:
            # Fail closed on evictable tiers while restoring untouched pinned/auto-pinned tiers.
            with contextlib.suppress(BaseException), torch.inference_mode(False):
                sync_if_live_cuda(self.device, st.dev_slabs[0])
                rt.directory.reset_()
                locked_items: list[int] = []
                locked_slots: list[int] = []
                slot_lo = 0
                for tier, rc in zip(self._tiers, rt.res_counts, strict=True):
                    if rc > 0 and (tier.pinned or rc >= tier.count):
                        locked_items.extend(tier.item_ids[:rc])
                        locked_slots.extend(range(slot_lo, slot_lo + rc))
                    slot_lo += rc
                if locked_items:
                    rt.directory.commit_resident_(locked_items, locked_slots)
                    sync_if_live_cuda(self.device, st.dev_slabs[0])
            raise
        return len(chosen)

    def reset_scores(self) -> None:
        """Synchronize GPU and zero EWMA scores while keeping current residency intact."""
        st = self._state
        if st is not None and st.offload is not None:
            sync_if_live_cuda(self.device, st.dev_slabs[0])
            st.offload.directory.reset_scores_()


def _validate_slice_module(
    sl_path: str,
    entries: Sequence[_SliceEntry],
    resident_slices: tuple[int, ...],
    param_names: set[str],
) -> tuple[_SliceLayout, list[_ValidatedSliceItem], tuple[_SliceTarget, ...], tuple[tuple[str, str], ...]]:
    if not entries:
        raise ValueError(f"offload_slices module {sl_path!r} must have at least 1 bound weight in weights.")
    per_field: list[tuple[str, tuple[CheckpointValue, ...]]] = []
    rel_targets: list[_SliceTarget] = []
    aliases: list[tuple[str, str]] = []
    slice_count: int | None = None
    for full_name, rel_name, alias_rels, targets, tensor, src in entries:
        unbound = _unbind_slice_source(full_name, src)
        if slice_count is None:
            slice_count = len(unbound)
        elif len(unbound) != slice_count:
            raise ValueError(
                f"offload_slices module {sl_path!r} weight {full_name!r} has "
                f"{len(unbound)} slices != expected {slice_count}."
            )
        per_field.append((rel_name, unbound))
        rel_targets.append((rel_name, targets, tuple(tensor.shape), tensor.dtype))
        aliases.extend((alias_rel, rel_name) for alias_rel in alias_rels)
        param_names.add(full_name)
    assert slice_count is not None
    for idx in resident_slices:
        if idx >= slice_count:
            raise ValueError(
                f"resident_slices entry ({idx}) out of range [0, {slice_count}) for offload_slices module {sl_path!r}."
            )
    schema, mod_validated = _infer_and_validate_items(
        [{rel: slices[i] for rel, slices in per_field} for i in range(slice_count)]
    )
    return schema, mod_validated, tuple(rel_targets), tuple(aliases)


def build_slice_loaders(
    store: WeightStore,
    device: torch.device,
    expanded_slices: Sequence[tuple[nn.Module, str]],
    slice_entries: Sequence[Sequence[_SliceEntry]],
    *,
    max_active: int,
    resident_slices: tuple[int, ...],
) -> tuple[list[_SliceLoader], dict[int, _SliceBinding], set[str]]:
    """Validate, unbind, group by schema, and construct `_SliceLoader`s + module bindings."""
    if not expanded_slices:
        return [], {}, set()
    param_names: set[str] = set()
    grouped: dict[
        tuple[object, ...],
        tuple[
            _SliceLayout,
            list[tuple[nn.Module, list[_ValidatedSliceItem], tuple[_SliceTarget, ...], tuple[tuple[str, str], ...]]],
        ],
    ] = {}
    for (sl_mod, sl_path), entries in zip(expanded_slices, slice_entries, strict=True):
        schema, mod_validated, rel_targets, aliases = _validate_slice_module(
            sl_path, entries, resident_slices, param_names
        )
        grouped.setdefault(_schema_grouping_key(schema), (schema, []))[1].append(
            (sl_mod, mod_validated, rel_targets, aliases)
        )

    pools: list[_SliceLoader] = []
    bindings: dict[int, _SliceBinding] = {}
    try:
        for group_schema, mod_group in grouped.values():
            pool_validated: list[_ValidatedSliceItem] = []
            pool_pinned: list[int] = []
            mod_records: list[tuple[nn.Module, _SliceModuleSpan, tuple[_SliceTarget, ...]]] = []
            max_mod_items = 0
            for sl_mod, mod_validated, mod_rel_targets, aliases in mod_group:
                offset, count = len(pool_validated), len(mod_validated)
                max_mod_items = max(max_mod_items, count)
                pool_validated.extend(mod_validated)
                pool_pinned.extend(offset + p for p in resident_slices)
                span = _SliceModuleSpan(offset, count, count - len(resident_slices), aliases)
                mod_records.append((sl_mod, span, mod_rel_targets))
            pool = _SliceLoader(
                store, group_schema, pool_validated, device=device,
                max_active=max_active, pinned_ids=pool_pinned, max_module_items=max_mod_items,
                num_modules=len(mod_group),
            )
            pools.append(pool)
            for sl_mod, span, mod_rel_targets in mod_records:
                bindings[id(sl_mod)] = _SliceBinding(pool, span, mod_rel_targets)
    except BaseException:
        for pool in pools:
            with contextlib.suppress(BaseException):
                pool.close()
        raise
    return pools, bindings, param_names


def install_slice_views(
    bindings: Iterable[_SliceBinding], pool_ids: set[int]
) -> None:
    """Install loaded slice views onto every module belonging to `pool_ids`."""
    with torch.inference_mode(False):
        for binding in bindings:
            if id(binding.pool) not in pool_ids:
                continue
            views = binding.pool.views_for(binding.span)
            for rel_name, targets, _, _ in binding.rel_targets:
                set_targets(targets, views[rel_name])


def restore_slice_meta(
    bindings: Iterable[_SliceBinding], pool_ids: set[int] | None = None
) -> None:
    """Restore zero-VRAM `meta` placeholders for slice bindings matching `pool_ids`."""
    with torch.inference_mode(False):
        for binding in bindings:
            if pool_ids is not None and id(binding.pool) not in pool_ids:
                continue
            for _, targets, shape, dtype in binding.rel_targets:
                set_targets(targets, torch.empty(shape, dtype=dtype, device="meta"))


def plan_loader_budgets(pools: Sequence[_SliceLoader], total_budget: int) -> list[tuple[int, ...] | None]:
    """Distribute `total_budget` proportionally across slice pools and return per-pool resident plans."""
    if not pools:
        return []
    alloc = [p.min_vram_bytes for p in pools]
    surplus = max(0, total_budget - sum(alloc))
    while surplus > 0:
        headrooms = [max(0, p.full_vram_bytes - b) for p, b in zip(pools, alloc, strict=True)]
        total_hr = sum(headrooms)
        if total_hr == 0:
            break
        given = 0
        for i, hr in enumerate(headrooms):
            if hr > 0:
                add = min(hr, (surplus * hr) // total_hr)
                alloc[i] += add
                given += add
        if given == 0:
            for i, hr in enumerate(headrooms):
                if hr > 0 and surplus > 0:
                    add = min(hr, surplus)
                    alloc[i] += add
                    surplus -= add
            break
        surplus -= given
    return [p.plan_res_counts(b) for p, b in zip(pools, alloc, strict=True)]
