"""Module-first `ModelLoader` with hybrid residency, `vram_bytes`, `unload`, and `stream`/`use`."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType, TracebackType
from typing import Self

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from . import _core
from ._packing import (
    ValidatedWeightItem,
    WeightRecordSchema,
    infer_and_validate_items,
    require_bool,
    require_finite_float,
    require_nonneg_int,
    require_pos_int,
)
from ._slice_pool import _SliceModuleSpan, _SlicePool, schema_grouping_key
from .adapters import (
    Adapter,
    AdapterPlan,
    AdapterStrength,
    StageBatchFn,
    apply_terms_in_place,
    build_adapter_plan,
    prepare_adapter_plan,
    release_adapter_plan,
)
from .checkpoint import CheckpointValue, FileSlice, QuantizedSpec, SafetensorsIndex
from .host_store import (
    HostStore,
    TicketRing,
    current_stream_handle,
    resolve_device,
    resolve_ticket_ring,
)
from .quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    register_quantized,
    transcode_staged_on_stream,
    validate_cpu_slots_if_required,
)
from .row_table import RowTable

WeightMapping = Mapping[str, CheckpointValue | None] | SafetensorsIndex
_ParamTarget = tuple[nn.Module, str, bool]  # (parent_module, leaf_name, is_param)

_DEFAULT_STREAMING_SLOTS_PER_LAYOUT = 2
_GRAPH_BOUNCE_MAX_BYTES = 4 * 1024 * 1024
_GRAPH_BOUNCE_MIN_BYTES = 4096


@dataclass(frozen=True, slots=True)
class ModelLoaderStats:
    """Streaming slot counters for :class:`ModelLoader`."""

    hits: int
    misses: int
    prefetches: int
    evictions: int


@dataclass(slots=True)
class _BoundWeight:
    full_name: str
    rel_name: str
    targets: tuple[_ParamTarget, ...]
    shape: tuple[int, ...]
    dtype: torch.dtype
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    gpu_bytes: int
    weight_ids: tuple[int, ...]
    owned_mem_wids: tuple[int, ...] = ()
    quantized: RegisteredQuantized | None = None
    is_meta: bool = False


@dataclass(slots=True)
class _Unit:
    unit_id: int
    module: nn.Module
    layout_key: tuple[object, ...]
    weights: tuple[_BoundWeight, ...]
    flat_weight_ids: tuple[int, ...]
    gpu_bytes: int


@dataclass(slots=True)
class _Slot:
    raw_by_weight: list[tuple[torch.Tensor, ...]]
    raw_ptrs: tuple[int, ...]
    active_tensors: list[torch.Tensor]
    resident: tuple[int, int] | None = None
    in_use: bool = False
    last_use: int = 0
    has_reader: bool = False
    ready_event: torch.cuda.Event | None = None
    reader_event: torch.cuda.Event | None = None


@dataclass(slots=True)
class _TableBinding:
    module: nn.Module
    param_name: str
    targets: tuple[_ParamTarget, ...]
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    table: RowTable


@dataclass(slots=True)
class _SliceBinding:
    pool: _SlicePool
    span: _SliceModuleSpan
    rel_targets: tuple[tuple[str, tuple[_ParamTarget, ...], tuple[int, ...], torch.dtype], ...]


_OwnerKey = tuple[str, int]  # ("res", 0) | ("blk", idx) | ("slice", idx) | ("tbl", idx)


def _validate_pinned_slices(pinned_slices: Sequence[int]) -> tuple[int, ...]:
    if isinstance(pinned_slices, (str, bytes)) or not isinstance(pinned_slices, Sequence):
        raise TypeError(
            f"pinned_slices must be a sequence of ints; got {type(pinned_slices).__name__}."
        )
    seen: set[int] = set()
    for raw in pinned_slices:
        idx = require_nonneg_int(raw, "pinned_slices entry")
        if idx in seen:
            raise ValueError(f"Duplicate pinned_slices entry: {idx}.")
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


def _unwrap_module(mod: nn.Module) -> nn.Module:
    cur = mod
    while isinstance(orig := getattr(cur, "_orig_mod", None), nn.Module):
        cur = orig
    return cur


def _iter_unwrapped_modules(root: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    seen: set[int] = set()
    for raw_path, mod in root.named_modules():
        if isinstance(getattr(mod, "_orig_mod", None), nn.Module) or id(mod) in seen:
            continue
        seen.add(id(mod))
        path = (
            ".".join(seg for seg in raw_path.split(".") if seg != "_orig_mod")
            if "_orig_mod" in raw_path
            else raw_path
        )
        yield path, mod


def _validate_vram_bytes(vram_bytes: int | None) -> int | None:
    if vram_bytes is None:
        return None
    if isinstance(vram_bytes, bool) or not isinstance(vram_bytes, int):
        raise TypeError(f"vram_bytes must be an int >= 0 or None; got {vram_bytes!r}.")
    if vram_bytes < 0:
        raise ValueError(f"vram_bytes must be >= 0 or None; got {vram_bytes}.")
    return vram_bytes


def _validate_streaming_slots(slots: object) -> int:
    if isinstance(slots, bool) or not isinstance(slots, int):
        raise TypeError(
            f"streaming_slots_per_layout must be an int; got {type(slots).__name__}."
        )
    if slots < 1:
        raise ValueError(f"streaming_slots_per_layout must be >= 1; got {slots}.")
    return slots


def _set_targets(targets: Sequence[_ParamTarget], value: torch.Tensor) -> None:
    param_val: nn.Parameter | None = None
    for parent, leaf, is_param in targets:
        if is_param:
            if param_val is None:
                param_val = (
                    value
                    if isinstance(value, nn.Parameter)
                    else nn.Parameter(value, requires_grad=False)
                )
            parent._parameters[leaf] = param_val
        else:
            parent._buffers[leaf] = value


def _restore_unit_meta(unit: _Unit) -> None:
    with torch.inference_mode(False):
        for w in unit.weights:
            _set_targets(
                w.targets,
                torch.empty(w.placeholder_shape, dtype=w.placeholder_dtype, device="meta"),
            )


def _layout_key(weights: Sequence[_BoundWeight]) -> tuple[object, ...]:
    parts: list[object] = []
    for w in weights:
        q = w.quantized
        q_key = (
            None
            if q is None
            else (
                q.spec.wrapper_type,
                q.resolved_active_type,
                q.slot_names,
                q.slot_shapes,
                q.slot_dtypes,
                tuple(sorted((k, repr(v)) for k, v in q.spec.metadata.items())),
            )
        )
        parts.append((w.rel_name, w.shape, w.dtype, w.is_meta, q_key))
    return tuple(parts)


def _streaming_bytes(units: Sequence[_Unit], slots_per_layout: int) -> int:
    by_layout: dict[tuple[object, ...], list[_Unit]] = {}
    for u in units:
        by_layout.setdefault(u.layout_key, []).append(u)
    return sum(min(slots_per_layout, len(grp)) * grp[0].gpu_bytes for grp in by_layout.values())


def _allocate_slot(unit: _Unit, device: torch.device, *, create_events: bool = False) -> _Slot:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    raw_ptrs: list[int] = []
    active_tensors: list[torch.Tensor] = []
    with torch.inference_mode(False):
        for w in unit.weights:
            if w.quantized is not None:
                raw_map, active = allocate_quantized_buffers(w.quantized, device)
                raws = tuple(raw_map[name] for name in w.quantized.slot_names)
                raw_by_weight.append(raws)
                raw_ptrs.extend(int(t.data_ptr()) for t in raws)
                active_tensors.append(active)
            elif w.is_meta:
                raw_by_weight.append(())
                active_tensors.append(torch.empty(w.shape, dtype=w.dtype, device="meta"))
            else:
                buf = torch.empty(w.shape, dtype=w.dtype, device=device)
                raw_by_weight.append((buf,))
                raw_ptrs.append(int(buf.data_ptr()))
                active_tensors.append(buf)
    ready_ev: torch.cuda.Event | None = None
    reader_ev: torch.cuda.Event | None = None
    if create_events and device.type == "cuda":
        with torch.cuda.device(device):
            ready_ev = torch.cuda.Event(enable_timing=False)
            reader_ev = torch.cuda.Event(enable_timing=False)
    return _Slot(
        raw_by_weight=raw_by_weight,
        raw_ptrs=tuple(raw_ptrs),
        active_tensors=active_tensors,
        ready_event=ready_ev,
        reader_event=reader_ev,
    )


def _bind_weight(
    host: HostStore,
    *,
    full_name: str,
    rel_name: str,
    targets: tuple[_ParamTarget, ...],
    cur_tensor: torch.Tensor,
    src: CheckpointValue | None,
) -> _BoundWeight:
    ph_shape, ph_dtype = tuple(cur_tensor.shape), cur_tensor.dtype
    if src is None:
        return _BoundWeight(
            full_name, rel_name, targets, ph_shape, ph_dtype, ph_shape, ph_dtype, 0, (), is_meta=True
        )
    if isinstance(src, (QuantizedSpec, QuantizedWeight)):
        if isinstance(src, QuantizedSpec):
            reg, sh, dt = register_quantized(host, src), ph_shape, torch.uint8
        else:
            reg, sh, dt = (
                register_quantized(host, QuantizedSpec.from_weight(src)),
                tuple(src.shape),
                src.dtype,
            )
        return _BoundWeight(
            full_name,
            rel_name,
            targets,
            sh,
            dt,
            ph_shape,
            ph_dtype,
            reg.gpu_bytes,
            reg.slot_weight_ids,
            owned_mem_wids=reg.owned_mem_weight_ids,
            quantized=reg,
        )
    sh, dt, nb = (
        (src.shape, src.dtype, src.nbytes)
        if isinstance(src, FileSlice)
        else (tuple(src.shape), src.dtype, src.nbytes)
    )
    if isinstance(src, FileSlice):
        wid = host.register_cached(src)
        owned: tuple[int, ...] = ()
    else:
        wid = host.register(src)
        owned = (wid,)
    return _BoundWeight(
        full_name, rel_name, targets, sh, dt, ph_shape, ph_dtype, nb, (wid,), owned_mem_wids=owned
    )


def _expand_module_groups(
    entries: Sequence[nn.Module],
    mod_to_path: Mapping[int, str],
    *,
    label: str,
) -> tuple[list[tuple[nn.Module, str]], dict[int, int]]:
    expanded: list[tuple[nn.Module, str]] = []
    owner_map: dict[int, int] = {}
    seen_roots: set[int] = set()
    for entry in entries:
        raw = _unwrap_module(entry)
        if id(raw) not in mod_to_path:
            raise ValueError(
                f"{label} entry {type(raw).__name__} is not a registered submodule of model."
            )
        if id(raw) in seen_roots:
            raise ValueError(
                f"Duplicate {label} entry for submodule {mod_to_path[id(raw)]!r}."
            )
        seen_roots.add(id(raw))
        for child in raw if isinstance(raw, nn.ModuleList) else (raw,):
            blk = _unwrap_module(child)
            blk_path = mod_to_path.get(id(blk))
            if blk_path is None:
                raise ValueError(
                    f"{label} block {type(blk).__name__} is not a registered submodule of model."
                )
            blk_idx = len(expanded)
            for _, sub in _iter_unwrapped_modules(blk):
                if (prev := owner_map.get(id(sub))) is not None:
                    raise ValueError(
                        f"Overlapping {label} subtrees: {blk_path!r} overlaps with "
                        f"{expanded[prev][1]!r}."
                    )
                owner_map[id(sub)] = blk_idx
            expanded.append((blk, blk_path))
    return expanded, owner_map


def _sources_equivalent(a: CheckpointValue | None, b: CheckpointValue | None) -> bool:
    if a is b:
        return True
    if isinstance(a, FileSlice) and isinstance(b, FileSlice):
        return (
            a._identity_key() == b._identity_key()
            and a.shape == b.shape
            and a.dtype == b.dtype
        )
    if isinstance(a, QuantizedSpec) and isinstance(b, QuantizedSpec):
        return (
            a.wrapper_type is b.wrapper_type
            and a.active_type is b.active_type
            and dict(a.metadata) == dict(b.metadata)
            and set(a.storage) == set(b.storage)
            and all(_sources_equivalent(a.storage[k], b.storage[k]) for k in a.storage)
        )
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and type(a) is type(b):
        if isinstance(a, QuantizedWeight) and isinstance(b, QuantizedWeight):
            sa, ma = a.as_storage()
            sb, mb = b.as_storage()
            return (
                dict(ma) == dict(mb)
                and set(sa) == set(sb)
                and all(_sources_equivalent(sa[k], sb[k]) for k in sa)
            )
        return (
            a.device == b.device
            and a.device.type != "meta"
            and a.dtype == b.dtype
            and tuple(a.shape) == tuple(b.shape)
            and tuple(a.stride()) == tuple(b.stride())
            and (a.numel() == 0 or int(a.data_ptr()) == int(b.data_ptr()))
        )
    return False


def _collect_tied_targets(
    primary: tuple[nn.Module, str, bool, str, _OwnerKey],
    siblings: Sequence[tuple[nn.Module, str, bool, str, _OwnerKey]],
    src: CheckpointValue | None,
    weights: WeightMapping,
    consumed: set[tuple[int, str, bool]],
    aliases: dict[str, str],
) -> tuple[_ParamTarget, ...]:
    mod, leaf, is_param, full_name, owner = primary
    ref_key = (id(mod), leaf, is_param)
    targets: list[_ParamTarget] = [(mod, leaf, is_param)]
    for s_mod, s_leaf, s_param, s_name, s_owner in siblings:
        sib_key = (id(s_mod), s_leaf, s_param)
        if sib_key == ref_key:
            continue
        if s_owner != owner:
            raise ValueError(
                f"Tied parameter/buffer {full_name!r} and {s_name!r} "
                "cannot cross an offload boundary."
            )
        if s_name in weights and not _sources_equivalent(src, weights[s_name]):
            raise ValueError(
                f"Tied parameter/buffer {full_name!r} and {s_name!r} received distinct "
                "weight sources; untie them on the model before binding if distinct "
                "weights are intended."
            )
        targets.append((s_mod, s_leaf, s_param))
        consumed.add(sib_key)
        aliases[s_name] = full_name
    return tuple(targets)


def _pick_idle_slot(
    pool: Sequence[_Slot], *, exclude: frozenset[int] | set[int] = frozenset()
) -> _Slot | None:
    best_lru: _Slot | None = None
    for s in pool:
        if s.in_use or id(s) in exclude:
            continue
        if s.resident is None:
            return s
        if best_lru is None or s.last_use < best_lru.last_use:
            best_lru = s
    return best_lru


class ModelLoader:
    """Module-first weight loader with hybrid VRAM residency, `vram_bytes`, and `unload()`.

    Walks `model.named_modules()` once at construction to bind only keys present
    in `weights` (plus `{key: None}` for adapter-materialized `meta` slots) with
    zero hidden `nn.Module` hooks or `ContextVar` state:

    - Parameters/buffers outside `offload`, `offload_slices`, and `offload_tables`
      stay resident while loaded.
    - Offloaded blocks pin in order up to `vram_bytes` and stream only the
      overflow through reusable per-layout ping-pong GPU slots via :func:`stream`
      and :func:`use` (including CUDA/HIP Graph capture via `GraphStager`).
    - Modules in `offload_slices` auto-group by schema into GPU-indexed EWMA
      slice pools (auto-excluded from enclosing `offload` blocks) backed by
      `HostStore` + `GraphStager` + `SlotDirectory`, accessed via :func:`stream_slices`.
    - Modules in `offload_tables` bind 0-VRAM disk-backed :class:`RowTable`s
      (auto-excluded from enclosing `offload` blocks) retrieved via :meth:`table`.
    - `load(vram_bytes=None)` pins every non-table weight onto `device` with zero
      per-block forward overhead (100% CUDA/HIP Graph safe).
    - `unload()` frees all GPU weight buffers, releases idle table staging/VRAM,
      and restores `meta` placeholders while keeping registered records warm in
      `HostStore` RAM.
    - Each `ModelLoader` owns one `nn.Module` instance; for single-process
      multi-GPU execution, create one `ModelLoader` per GPU replica sharing one
      :class:`HostStore`.
    """

    def _init_cuda_streams(self) -> None:
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._copy_stream_obj: torch.cuda.Stream | None = torch.cuda.Stream(device=self.device)
                self._host_stream_obj: torch.cuda.Stream | None = torch.cuda.Stream(device=self.device)
                self._capture_fork_event: torch.cuda.Event | None = torch.cuda.Event(
                    enable_timing=False
                )
        else:
            self._copy_stream_obj = None
            self._host_stream_obj = None
            self._capture_fork_event = None
        self._slice_copy_stream_obj: torch.cuda.Stream | None = None
        self._slice_host_stream_obj: torch.cuda.Stream | None = None

    def __init__(  # noqa: PLR0913 - unified ModelLoader front-door configuration
        self,
        model: nn.Module,
        weights: WeightMapping,
        *,
        host: HostStore,
        device: torch.device | str = "cuda",
        offload: Sequence[nn.Module] = (),
        offload_slices: Sequence[nn.Module] = (),
        offload_tables: Sequence[nn.Module] = (),
        max_active: int = 8,
        pinned_slices: Sequence[int] = (),
        tickets: TicketRing | None = None,
        streaming_slots_per_layout: int = _DEFAULT_STREAMING_SLOTS_PER_LAYOUT,
    ) -> None:
        self._streaming_slots_per_layout = _validate_streaming_slots(streaming_slots_per_layout)
        resolved_max_active = require_pos_int(max_active, "max_active")
        resolved_pinned = _validate_pinned_slices(pinned_slices)
        self.model = _unwrap_module(model)
        self.host = host
        self.device = resolve_device(device)
        self.tickets = resolve_ticket_ring(host, self.device, tickets)
        self._init_cuda_streams()

        self._resident_unit: _Unit | None = None
        self._offload_units: list[_Unit] = []
        self._slice_pools: list[_SlicePool] = []
        self._slices_by_mod_id: dict[int, _SliceBinding] = {}
        self._slice_param_names: set[str] = set()
        self._tables_by_mod_id: dict[int, _TableBinding] = {}
        self._table_param_names: set[str] = set()
        self._known_model_mods: frozenset[int] = frozenset()
        self._known_params: set[str] = set()
        self._param_aliases: dict[str, str] = {}
        self._owned_mem_wids: list[int] = []

        self._resident_slots: dict[int, tuple[_Unit, _Slot]] = {}
        self._slots_by_layout: dict[tuple[object, ...], list[_Slot]] = {}
        self._streamed_by_mod_id: dict[int, _Unit] = {}
        self._pinned_count = 0

        self._graph_stager: _core.GraphStager | None = None
        self._graph_bounce: tuple[torch.Tensor, torch.Tensor] | None = None
        self._slice_stager: _core.GraphStager | None = None
        self._graph_captured = self._was_capturing = False
        self._adapter_plan = AdapterPlan(epoch=0, per_param={})
        self._dirty_resident_params: set[str] = set()
        self._loaded = self._closed = False
        self._slot_lock = threading.Lock()
        self._active_stream_depth = self._active_slice_depth = self._stream_scope_depth = self._stream_seq = 0
        self._stats: dict[str, int] = {"hits": 0, "misses": 0, "prefetches": 0, "evictions": 0}

        try:
            self._bind_model(
                weights,
                offload,
                offload_slices,
                offload_tables,
                max_active=resolved_max_active,
                pinned_slices=resolved_pinned,
            )
            if self._slice_pools and self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    self._slice_copy_stream_obj = torch.cuda.Stream(device=self.device)
                    self._slice_host_stream_obj = torch.cuda.Stream(device=self.device)
        except BaseException:
            for cleanup in (
                self._close_slice_pools_best_effort,
                self._close_tables_best_effort,
                self._unregister_owned_mem,
            ):
                with contextlib.suppress(BaseException):
                    cleanup()
            self._closed = True
            raise

    @staticmethod
    def _collect_model_attrs(
        named_mods: Sequence[tuple[str, nn.Module]],
        owner_map: Mapping[int, int],
        slice_owner_map: Mapping[int, int],
        table_owner_map: Mapping[int, int],
    ) -> tuple[
        list[tuple[nn.Module, str, bool, str, _OwnerKey, torch.Tensor]],
        dict[int, list[tuple[nn.Module, str, bool, str, _OwnerKey]]],
    ]:
        attrs: list[tuple[nn.Module, str, bool, str, _OwnerKey, torch.Tensor]] = []
        by_tid: dict[int, list[tuple[nn.Module, str, bool, str, _OwnerKey]]] = {}
        for mod_path, mod in named_mods:
            mid = id(mod)
            if (tbl_idx := table_owner_map.get(mid)) is not None:
                owner: _OwnerKey = ("tbl", tbl_idx)
            elif (sl_idx := slice_owner_map.get(mid)) is not None:
                owner = ("slice", sl_idx)
            elif (blk_idx := owner_map.get(mid)) is not None:
                owner = ("blk", blk_idx)
            else:
                owner = ("res", 0)
            for is_param, mapping in ((True, mod._parameters), (False, mod._buffers)):
                for leaf, tensor in mapping.items():
                    if tensor is None:
                        continue
                    full_name = f"{mod_path}.{leaf}" if mod_path else leaf
                    attrs.append((mod, leaf, is_param, full_name, owner, tensor))
                    by_tid.setdefault(id(tensor), []).append((mod, leaf, is_param, full_name, owner))
        return attrs, by_tid

    @staticmethod
    def _validate_offload_overlaps(
        expanded: Sequence[tuple[nn.Module, str]],
        expanded_slices: Sequence[tuple[nn.Module, str]],
        slice_owner_map: Mapping[int, int],
        expanded_tables: Sequence[tuple[nn.Module, str]],
        table_owner_map: Mapping[int, int],
    ) -> None:
        for blk, blk_path in expanded:
            if (tbl_idx := table_owner_map.get(id(blk))) is not None:
                raise ValueError(
                    f"Offload block {blk_path!r} cannot be contained in offload_tables entry "
                    f"{expanded_tables[tbl_idx][1]!r}."
                )
            if (sl_idx := slice_owner_map.get(id(blk))) is not None:
                raise ValueError(
                    f"Offload block {blk_path!r} cannot be contained in offload_slices entry "
                    f"{expanded_slices[sl_idx][1]!r}."
                )
        for sl_mod, sl_path in expanded_slices:
            if (tbl_idx := table_owner_map.get(id(sl_mod))) is not None:
                raise ValueError(
                    f"offload_slices entry {sl_path!r} overlaps with offload_tables entry "
                    f"{expanded_tables[tbl_idx][1]!r}."
                )
        for tbl_mod, tbl_path in expanded_tables:
            if (sl_idx := slice_owner_map.get(id(tbl_mod))) is not None:
                raise ValueError(
                    f"offload_tables entry {tbl_path!r} overlaps with offload_slices entry "
                    f"{expanded_slices[sl_idx][1]!r}."
                )

    def _bind_model(
        self,
        weights: WeightMapping,
        offload: Sequence[nn.Module],
        offload_slices: Sequence[nn.Module],
        offload_tables: Sequence[nn.Module],
        *,
        max_active: int,
        pinned_slices: tuple[int, ...],
    ) -> None:
        named_mods = list(_iter_unwrapped_modules(self.model))
        mod_to_path = {id(mod): path for path, mod in named_mods}
        self._known_model_mods = frozenset(mod_to_path)
        expanded, owner_map = _expand_module_groups(offload, mod_to_path, label="offload")
        expanded_slices, slice_owner_map = _expand_module_groups(
            offload_slices, mod_to_path, label="offload_slices"
        )
        expanded_tables, table_owner_map = _expand_module_groups(
            offload_tables, mod_to_path, label="offload_tables"
        )
        if pinned_slices and not expanded_slices:
            raise ValueError("pinned_slices requires offload_slices to be non-empty.")
        self._validate_offload_overlaps(
            expanded, expanded_slices, slice_owner_map, expanded_tables, table_owner_map
        )

        attrs, by_tid = self._collect_model_attrs(
            named_mods, owner_map, slice_owner_map, table_owner_map
        )
        resident_weights: list[_BoundWeight] = []
        block_weights: list[list[_BoundWeight]] = [[] for _ in expanded]
        slice_entries: list[
            list[tuple[str, str, tuple[_ParamTarget, ...], torch.Tensor, CheckpointValue | None]]
        ] = [[] for _ in expanded_slices]
        table_entries: list[
            list[tuple[str, tuple[_ParamTarget, ...], torch.Tensor, CheckpointValue | None]]
        ] = [[] for _ in expanded_tables]
        consumed: set[tuple[int, str, bool]] = set()

        for mod, leaf, is_param, full_name, owner, tensor in attrs:
            if (id(mod), leaf, is_param) in consumed or full_name not in weights:
                continue
            src = weights[full_name]
            targets = _collect_tied_targets(
                (mod, leaf, is_param, full_name, owner),
                by_tid[id(tensor)],
                src,
                weights,
                consumed,
                self._param_aliases,
            )
            kind, idx = owner
            if kind == "tbl":
                table_entries[idx].append((full_name, targets, tensor, src))
                continue
            if kind == "slice":
                prefix = expanded_slices[idx][1] + "." if expanded_slices[idx][1] else ""
                slice_entries[idx].append((full_name, full_name.removeprefix(prefix), targets, tensor, src))
                continue
            self._known_params.add(full_name)
            prefix = "" if kind == "res" else expanded[idx][1] + "."
            bound = _bind_weight(
                self.host,
                full_name=full_name,
                rel_name=full_name.removeprefix(prefix),
                targets=targets,
                cur_tensor=tensor,
                src=src,
            )
            self._owned_mem_wids.extend(bound.owned_mem_wids)
            (resident_weights if kind == "res" else block_weights[idx]).append(bound)

        self._bind_slices(expanded_slices, slice_entries, max_active=max_active, pinned_slices=pinned_slices)
        self._bind_tables(expanded_tables, table_entries)
        next_uid = 0
        if resident_weights:
            self._resident_unit = self._make_unit(next_uid, self.model, resident_weights)
            next_uid += 1
        for (blk, _), wlist in zip(expanded, block_weights, strict=True):
            if wlist:
                self._offload_units.append(self._make_unit(next_uid, blk, wlist))
                next_uid += 1

    def _bind_slices(
        self,
        expanded_slices: Sequence[tuple[nn.Module, str]],
        slice_entries: Sequence[
            Sequence[tuple[str, str, tuple[_ParamTarget, ...], torch.Tensor, CheckpointValue | None]]
        ],
        *,
        max_active: int,
        pinned_slices: tuple[int, ...],
    ) -> None:
        if not expanded_slices:
            return
        grouped: dict[
            tuple[object, ...],
            tuple[
                WeightRecordSchema,
                list[
                    tuple[
                        nn.Module,
                        list[ValidatedWeightItem],
                        tuple[tuple[str, tuple[_ParamTarget, ...], tuple[int, ...], torch.dtype], ...],
                    ]
                ],
            ],
        ] = {}
        for (sl_mod, sl_path), entries in zip(expanded_slices, slice_entries, strict=True):
            if not entries:
                raise ValueError(
                    f"offload_slices module {sl_path!r} must have at least 1 bound weight in weights."
                )
            per_field_slices: list[tuple[str, tuple[CheckpointValue, ...]]] = []
            rel_targets: list[tuple[str, tuple[_ParamTarget, ...], tuple[int, ...], torch.dtype]] = []
            slice_count: int | None = None
            for full_name, rel_name, targets, tensor, src in entries:
                unbound = _unbind_slice_source(full_name, src)
                if slice_count is None:
                    slice_count = len(unbound)
                elif len(unbound) != slice_count:
                    raise ValueError(
                        f"offload_slices module {sl_path!r} weight {full_name!r} has "
                        f"{len(unbound)} slices != expected {slice_count}."
                    )
                per_field_slices.append((rel_name, unbound))
                rel_targets.append((rel_name, targets, tuple(tensor.shape), tensor.dtype))
                self._slice_param_names.add(full_name)
            assert slice_count is not None
            for idx in pinned_slices:
                if idx >= slice_count:
                    raise ValueError(
                        f"pinned_slices entry ({idx}) out of range [0, {slice_count}) for "
                        f"offload_slices module {sl_path!r}."
                    )
            mod_items: list[dict[str, CheckpointValue]] = [
                {rel: slices[i] for rel, slices in per_field_slices}
                for i in range(slice_count)
            ]
            schema, mod_validated = infer_and_validate_items(mod_items)
            gkey = schema_grouping_key(schema)
            if gkey not in grouped:
                grouped[gkey] = (schema, [])
            grouped[gkey][1].append((sl_mod, mod_validated, tuple(rel_targets)))

        for group_schema, mod_group in grouped.values():
            pool_validated: list[ValidatedWeightItem] = []
            pool_pinned: list[int] = []
            mod_records: list[
                tuple[
                    nn.Module,
                    _SliceModuleSpan,
                    tuple[tuple[str, tuple[_ParamTarget, ...], tuple[int, ...], torch.dtype], ...],
                ]
            ] = []
            max_mod_items = 0
            for sl_mod, mod_validated, mod_rel_targets in mod_group:
                offset = len(pool_validated)
                count = len(mod_validated)
                max_mod_items = max(max_mod_items, count)
                pool_validated.extend(mod_validated)
                pool_pinned.extend(offset + p for p in pinned_slices)
                span = _SliceModuleSpan(
                    item_offset=offset,
                    item_count=count,
                    offloadable_count=count - len(pinned_slices),
                )
                mod_records.append((sl_mod, span, mod_rel_targets))
            pool = _SlicePool(
                self.host,
                group_schema,
                pool_validated,
                device=self.device,
                tickets=self.tickets,
                max_active=max_active,
                pinned_ids=pool_pinned,
                max_module_items=max_mod_items,
            )
            self._slice_pools.append(pool)
            for sl_mod, span, mod_rel_targets in mod_records:
                self._slices_by_mod_id[id(sl_mod)] = _SliceBinding(
                    pool=pool,
                    span=span,
                    rel_targets=mod_rel_targets,
                )

    def _bind_tables(
        self,
        expanded_tables: Sequence[tuple[nn.Module, str]],
        table_entries: Sequence[
            Sequence[tuple[str, tuple[_ParamTarget, ...], torch.Tensor, CheckpointValue | None]]
        ],
    ) -> None:
        for (tbl_mod, tbl_path), entries in zip(expanded_tables, table_entries, strict=True):
            if len(entries) != 1:
                raise ValueError(
                    f"offload_tables module {tbl_path!r} must have exactly 1 bound weight in "
                    f"weights; found {len(entries)}."
                )
            full_name, targets, tensor, src = entries[0]
            if not isinstance(src, (FileSlice, QuantizedSpec)):
                raise ValueError(
                    f"offload_tables module {tbl_path!r} weight {full_name!r} must be a "
                    f"disk-backed FileSlice or QuantizedSpec; got {type(src).__name__}."
                )
            row_table = RowTable(src, host=self.host, device=self.device, tickets=self.tickets)
            self._tables_by_mod_id[id(tbl_mod)] = _TableBinding(
                module=tbl_mod,
                param_name=full_name,
                targets=targets,
                placeholder_shape=tuple(tensor.shape),
                placeholder_dtype=tensor.dtype,
                table=row_table,
            )
            self._table_param_names.add(full_name)

    @staticmethod
    def _make_unit(uid: int, module: nn.Module, weights: Sequence[_BoundWeight]) -> _Unit:
        return _Unit(
            unit_id=uid,
            module=module,
            layout_key=_layout_key(weights),
            weights=tuple(weights),
            flat_weight_ids=tuple(wid for w in weights for wid in w.weight_ids),
            gpu_bytes=sum(w.gpu_bytes for w in weights),
        )

    # --- Pre-load sizing and status properties ------------------------------

    @property
    def resident_bytes(self) -> int:
        return 0 if self._resident_unit is None else self._resident_unit.gpu_bytes

    def _vram_for(self, pinned_count: int) -> int:
        return (
            self.resident_bytes
            + sum(u.gpu_bytes for u in self._offload_units[:pinned_count])
            + _streaming_bytes(self._offload_units[pinned_count:], self._streaming_slots_per_layout)
        )

    @property
    def full_vram_bytes(self) -> int:
        return (
            self.resident_bytes
            + sum(u.gpu_bytes for u in self._offload_units)
            + sum(p.full_vram_bytes for p in self._slice_pools)
        )

    @property
    def min_vram_bytes(self) -> int:
        return self._vram_for(0) + sum(p.min_vram_bytes for p in self._slice_pools)

    @property
    def vram_bytes(self) -> int:
        table_vram = sum(b.table.vram_bytes for b in self._tables_by_mod_id.values())
        if not self._loaded:
            return table_vram
        return (
            self._vram_for(self._pinned_count)
            + sum(p.vram_bytes for p in self._slice_pools)
            + table_vram
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_offloaded(self) -> bool:
        return bool(self._streamed_by_mod_id) or any(p.is_offloaded for p in self._slice_pools)

    @property
    def pinned_block_count(self) -> int:
        return self._pinned_count

    @property
    def streamed_block_count(self) -> int:
        return len(self._streamed_by_mod_id)

    @property
    def adapter_epoch(self) -> int:
        return self._adapter_plan.epoch

    @property
    def bound_names(self) -> frozenset[str]:
        return frozenset(self._known_params | self._slice_param_names | self._table_param_names)

    def table(self, module: nn.Module) -> RowTable:
        """Return the :class:`RowTable` backing a module registered in `offload_tables`."""
        self._require_open("table")
        raw = _unwrap_module(module)
        binding = self._tables_by_mod_id.get(id(raw))
        if binding is None:
            raise ValueError(
                f"Module {type(raw).__name__} is not registered in offload_tables."
            )
        return binding.table

    # --- Device, stream, and slot helpers -----------------------------------

    def _device_ctx(self) -> contextlib.AbstractContextManager[object]:
        return (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )

    def _copy_stream(self) -> int:
        return int(self._copy_stream_obj.cuda_stream) if self._copy_stream_obj is not None else 2

    def _host_stream(self) -> int:
        return int(self._host_stream_obj.cuda_stream) if self._host_stream_obj is not None else 3

    def _slice_host_stream(self) -> int:
        return (
            int(self._slice_host_stream_obj.cuda_stream)
            if self._slice_host_stream_obj is not None
            else 4
        )

    def _compute_stream(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def _sync_compute_stream(self) -> None:
        if self.device.type == "cuda":
            with self._device_ctx():
                torch.cuda.current_stream(self.device).synchronize()

    def _require_idle(self, op: str) -> None:
        with self._slot_lock:
            block_active = self._active_stream_depth > 0 or any(
                s.in_use for pool in self._slots_by_layout.values() for s in pool
            )
            slice_active = self._active_slice_depth > 0
        if block_active:
            raise RuntimeError(f"Cannot call ModelLoader.{op}() while a streamed block is active.")
        if slice_active:
            raise RuntimeError(f"Cannot call ModelLoader.{op}() while stream_slices() is active.")

    def _distribute_slice_budgets(self, total_budget: int) -> list[tuple[int, ...] | None]:
        pools = self._slice_pools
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
                if hr <= 0:
                    continue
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

    def _plan_vram_budget(
        self, vram_bytes: int | None
    ) -> tuple[int, list[tuple[int, ...] | None]]:
        n = len(self._offload_units)
        if vram_bytes is None or vram_bytes >= self.full_vram_bytes:
            return n, [None] * len(self._slice_pools)
        min_bytes = self.min_vram_bytes
        if vram_bytes < min_bytes:
            raise ValueError(
                f"vram_bytes ({vram_bytes}) is below minimum required ({min_bytes}) for "
                f"resident weights, offload_slices, and "
                f"streaming_slots_per_layout={self._streaming_slots_per_layout}."
            )
        slices_min = sum(p.min_vram_bytes for p in self._slice_pools)
        block_budget = vram_bytes - slices_min
        k = 0
        pinned_bytes = self.resident_bytes + sum(u.gpu_bytes for u in self._offload_units)
        if pinned_bytes <= block_budget:
            k = n
        else:
            for cand in range(n - 1, -1, -1):
                pinned_bytes -= self._offload_units[cand].gpu_bytes
                if (
                    pinned_bytes
                    + _streaming_bytes(self._offload_units[cand:], self._streaming_slots_per_layout)
                    <= block_budget
                ):
                    k = cand
                    break
        slice_budget = vram_bytes - self._vram_for(k)
        pool_plans = self._distribute_slice_budgets(slice_budget)
        if any(plan is not None for plan in pool_plans):
            if self.device.type not in ("cuda", "meta"):
                raise ValueError(
                    f"Offloaded offload_slices requires a CUDA/ROCm GPU or meta device; got {self.device}."
                )
            if self.device.type == "cuda" and not self.host.runtime.supports_host_func:
                raise RuntimeError(
                    "Offloaded offload_slices requires GpuRuntime.supports_host_func."
                )
        return k, pool_plans

    def _apply_weight_post_copy(
        self,
        w: _BoundWeight,
        idx: int,
        slot: _Slot,
        plan: AdapterPlan,
        stream: int,
        *,
        stage_fn: StageBatchFn | None = None,
    ) -> None:
        active = slot.active_tensors[idx]
        if w.quantized is not None:
            raw_map = dict(zip(w.quantized.slot_names, slot.raw_by_weight[idx], strict=True))
            transcode_staged_on_stream(
                w.quantized, raw_map, active, host=self.host, validate_cpu=False
            )
        terms = plan.per_param.get(w.full_name)
        if terms:
            target = (
                torch.empty(w.shape, dtype=w.dtype, device="meta") if w.is_meta else active
            )
            slot.active_tensors[idx] = apply_terms_in_place(
                target,
                terms,
                is_meta_target=w.is_meta,
                host=self.host,
                tickets=self.tickets,
                stream=stream,
                device=self.device,
                stage_fn=stage_fn,
            )
        elif w.is_meta and active.device.type != "meta":
            slot.active_tensors[idx] = torch.empty(w.shape, dtype=w.dtype, device="meta")

    def _run_post_copy_ops(
        self,
        unit: _Unit,
        slot: _Slot,
        stream: int,
        *,
        plan: AdapterPlan | None = None,
        stage_fn: StageBatchFn | None = None,
    ) -> None:
        eff_plan = self._adapter_plan if plan is None else plan
        stream_ctx: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(self._copy_stream_obj)
            if self._copy_stream_obj is not None and stream == int(self._copy_stream_obj.cuda_stream)
            else contextlib.nullcontext()
        )
        with torch.inference_mode(False), self._device_ctx(), stream_ctx:
            for idx, w in enumerate(unit.weights):
                self._apply_weight_post_copy(w, idx, slot, eff_plan, stream, stage_fn=stage_fn)

    @staticmethod
    def _install_slot(unit: _Unit, slot: _Slot) -> None:
        for w, tensor in zip(unit.weights, slot.active_tensors, strict=True):
            _set_targets(w.targets, tensor)

    def _load_resident_units(
        self,
        units: Sequence[_Unit],
        *,
        plan: AdapterPlan,
        preallocated: Mapping[int, _Slot] | None = None,
        cache_in_ram: bool,
    ) -> None:
        if not units:
            return
        with torch.inference_mode(False), self._device_ctx():
            stream = self._compute_stream()
            wids: list[int] = []
            ptrs: list[int] = []
            allocated: list[tuple[_Unit, _Slot]] = []
            for unit in units:
                slot = (
                    preallocated[unit.unit_id]
                    if preallocated is not None and unit.unit_id in preallocated
                    else _allocate_slot(unit, self.device)
                )
                allocated.append((unit, slot))
                wids.extend(unit.flat_weight_ids)
                ptrs.extend(slot.raw_ptrs)

            if self.device.type != "meta":
                ticket = self.host.transfer_batch_to_gpu(
                    wids, ptrs, stream=stream, tickets=self.tickets, cache_in_ram=cache_in_ram
                )
                if ticket != 0:
                    self.tickets.sync_host(ticket)
            for unit, slot in allocated:
                if self.device.type != "meta":
                    self._run_post_copy_ops(unit, slot, stream, plan=plan)
                self._install_slot(unit, slot)
                self._resident_slots[unit.unit_id] = (unit, slot)
            self._sync_compute_stream()

    def _setup_graph_stager(self, overflow: Sequence[_Unit]) -> None:
        if not overflow or self.device.type == "meta" or not self.host.runtime.supports_host_func:
            return
        max_bytes = max((u.gpu_bytes for u in overflow), default=0)
        slot_bytes = max(_GRAPH_BOUNCE_MIN_BYTES, min(_GRAPH_BOUNCE_MAX_BYTES, max_bytes))
        pin = self.device.type == "cuda"
        dev_id = (
            int(self.device.index)
            if self.device.type == "cuda" and self.device.index is not None
            else 0
        )
        with torch.inference_mode(False):
            b0 = torch.empty((slot_bytes,), dtype=torch.uint8, pin_memory=pin)
            b1 = torch.empty((slot_bytes,), dtype=torch.uint8, pin_memory=pin)
        self._graph_stager = _core.GraphStager(self.host._raw, dev_id)
        self._graph_bounce = (b0, b1)

    def _invalidate_idle_slots(self, *, clear_readers: bool = False) -> None:
        with self._slot_lock:
            for pool in self._slots_by_layout.values():
                for s in pool:
                    if not s.in_use:
                        s.resident = None
                        if clear_readers:
                            s.has_reader = False

    def _close_graph_stager(self) -> None:
        stager = self._graph_stager
        self._graph_stager = None
        self._graph_bounce = None
        try:
            if stager is not None:
                stager.close()
        finally:
            self._invalidate_idle_slots(clear_readers=True)
            with self._slot_lock:
                self._graph_captured = False
                self._was_capturing = False

    def _graph_stage_batch(
        self,
        wids: Sequence[int],
        ptrs: Sequence[int],
        stream: int,
    ) -> None:
        if not wids:
            return
        stager = self._graph_stager
        bounce = self._graph_bounce
        if stager is None or bounce is None:
            raise RuntimeError(
                "CUDA/HIP Graph capture of offloaded ModelLoader requires "
                "GpuRuntime.supports_host_func."
            )
        b0, b1 = bounce
        stager.stage_batch(
            stream,
            self._host_stream(),
            list(wids),
            list(ptrs),
            (int(b0.data_ptr()), int(b1.data_ptr())),
            (int(b0.nbytes), int(b1.nbytes)),
            [b0, b1],
        )

    def _setup_overflow_slots(self, overflow: Sequence[_Unit]) -> None:
        for unit in overflow:
            _restore_unit_meta(unit)
        self._slots_by_layout.clear()
        if not overflow:
            return
        by_layout: dict[tuple[object, ...], list[_Unit]] = {}
        for unit in overflow:
            by_layout.setdefault(unit.layout_key, []).append(unit)
        with self._device_ctx():
            for key, grp in by_layout.items():
                count = min(self._streaming_slots_per_layout, len(grp))
                self._slots_by_layout[key] = [
                    _allocate_slot(grp[0], self.device, create_events=True) for _ in range(count)
                ]
        self._setup_graph_stager(overflow)

    def _close_slice_stager(self) -> None:
        stager = self._slice_stager
        self._slice_stager = None
        if stager is not None:
            stager.close()

    def _load_slice_pools(
        self,
        pool_plans: Sequence[tuple[int, ...] | None],
        *,
        cache_in_ram: bool,
    ) -> None:
        if not self._slice_pools:
            return
        any_offloaded = any(plan is not None for plan in pool_plans)
        if any_offloaded and self.device.type == "cuda":
            if not self.host.runtime.supports_host_func:
                raise RuntimeError(
                    "Offloaded offload_slices requires GpuRuntime.supports_host_func."
                )
            dev_id = int(self.device.index) if self.device.index is not None else 0
            self._slice_stager = _core.GraphStager(self.host._raw, dev_id)
        for pool, plan in zip(self._slice_pools, pool_plans, strict=True):
            pool.load(
                plan,
                stager=self._slice_stager,
                host_stream=self._slice_host_stream(),
                copy_stream_obj=self._slice_copy_stream_obj,
                cache_in_ram=cache_in_ram,
            )
        with torch.inference_mode(False):
            for binding in self._slices_by_mod_id.values():
                views = binding.pool.views_for(binding.span)
                for rel_name, targets, _, _ in binding.rel_targets:
                    _set_targets(targets, views[rel_name])

    def _restore_slices_meta(self) -> None:
        if not self._slices_by_mod_id:
            return
        with torch.inference_mode(False):
            for binding in self._slices_by_mod_id.values():
                for _, targets, shape, dtype in binding.rel_targets:
                    _set_targets(targets, torch.empty(shape, dtype=dtype, device="meta"))

    def _restore_tables_meta(self) -> None:
        if not self._tables_by_mod_id:
            return
        with torch.inference_mode(False):
            for binding in self._tables_by_mod_id.values():
                _set_targets(
                    binding.targets,
                    torch.empty(
                        binding.placeholder_shape,
                        dtype=binding.placeholder_dtype,
                        device="meta",
                    ),
                )

    def _quiesce_gpu(self, *, close_slice_stager: bool = True) -> None:
        # Close GraphStagers first (device-synchronizes & drains Host-Node callbacks),
        # then sync streams and tickets before freeing streaming slots.
        self._close_graph_stager()
        if close_slice_stager:
            self._close_slice_stager()
        with self._device_ctx():
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
                for stream_obj in (
                    self._copy_stream_obj,
                    self._host_stream_obj,
                    self._slice_copy_stream_obj,
                    self._slice_host_stream_obj,
                ):
                    if stream_obj is not None:
                        stream_obj.synchronize()
            self.tickets.sync_all()
        self._slots_by_layout.clear()

    def _cleanup_gpu_state(self) -> None:
        self._quiesce_gpu()
        self._resident_slots.clear()
        self._streamed_by_mod_id.clear()
        self._dirty_resident_params.clear()
        self._pinned_count = 0
        for pool in self._slice_pools:
            pool.unload()
        if self._resident_unit is not None:
            _restore_unit_meta(self._resident_unit)
        for unit in self._offload_units:
            _restore_unit_meta(unit)
        self._restore_slices_meta()
        self._restore_tables_meta()
        self._loaded = False
        first_err: BaseException | None = None
        for binding in self._tables_by_mod_id.values():
            if not binding.table.is_closed:
                try:
                    binding.table.clear_idle()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err

    def _require_open(self, op: str) -> None:
        if self._closed:
            raise RuntimeError(f"ModelLoader is closed; cannot call {op}().")

    def _close_slice_pools_best_effort(self) -> None:
        first_err: BaseException | None = None
        for pool in self._slice_pools:
            try:
                pool.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _close_tables_best_effort(self) -> None:
        first_err: BaseException | None = None
        for binding in self._tables_by_mod_id.values():
            try:
                binding.table.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _unregister_owned_mem(self) -> None:
        first_err: BaseException | None = None
        wids = list(self._owned_mem_wids)
        self._owned_mem_wids.clear()
        for wid in wids:
            try:
                self.host.unregister(wid)
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _release_current_adapter_plan(self) -> None:
        plan = self._adapter_plan
        self._adapter_plan = AdapterPlan(epoch=0, per_param={})
        release_adapter_plan(plan, self.host)

    def _prepare_target_plan(
        self,
        adapters: Sequence[Adapter] | None,
        strengths: Sequence[AdapterStrength] | None,
    ) -> tuple[AdapterPlan, bool]:
        old_plan = self._adapter_plan
        if adapters is None:
            return old_plan, False
        unsupported: dict[str, str] = {
            **dict.fromkeys(self._table_param_names, "offload_tables"),
            **dict.fromkeys(self._slice_param_names, "offload_slices"),
        }
        raw_plan = build_adapter_plan(
            adapters,
            strengths,
            known_params=frozenset(self._known_params),
            aliases=self._param_aliases,
            unsupported_params=unsupported or None,
        )
        if raw_plan.epoch == old_plan.epoch:
            return old_plan, False
        return prepare_adapter_plan(raw_plan, self.host), True

    def _validate_units_cpu_slots(self, units: Sequence[_Unit]) -> None:
        for unit in units:
            for w in unit.weights:
                if w.quantized is not None:
                    validate_cpu_slots_if_required(self.host, w.quantized)

    # --- Public lifecycle API -----------------------------------------------

    def load(
        self,
        *,
        vram_bytes: int | None = None,
        adapters: Sequence[Adapter] | None = None,
        strengths: Sequence[AdapterStrength] | None = None,
        cache_in_ram: bool = True,
    ) -> Self:
        """Load bound weights onto `self.device` according to `vram_bytes`."""
        self._require_open("load")
        budget = _validate_vram_bytes(vram_bytes)
        if adapters is None and strengths is not None:
            raise ValueError("strengths requires adapters to be provided.")
        self._require_idle("load")

        old_plan = self._adapter_plan
        k, pool_plans = self._plan_vram_budget(budget)
        target_plan, new_plan_created = self._prepare_target_plan(adapters, strengths)

        overflow = self._offload_units[k:]
        to_load = (
            [self._resident_unit] if self._resident_unit is not None else []
        ) + self._offload_units[:k]

        try:
            if self._loaded:
                self._cleanup_gpu_state()
            self._validate_units_cpu_slots((*to_load, *overflow))
            if to_load:
                self._load_resident_units(to_load, plan=target_plan, cache_in_ram=cache_in_ram)
            elif overflow:
                self._sync_compute_stream()
            self._setup_overflow_slots(overflow)
            self._load_slice_pools(pool_plans, cache_in_ram=cache_in_ram)
            self._restore_tables_meta()
        except BaseException:
            if new_plan_created:
                with contextlib.suppress(BaseException):
                    release_adapter_plan(target_plan, self.host)
            with contextlib.suppress(BaseException):
                self._cleanup_gpu_state()
            raise

        self._adapter_plan = target_plan
        if new_plan_created:
            release_adapter_plan(old_plan, self.host)
        self._dirty_resident_params.clear()
        self._pinned_count = k
        self._streamed_by_mod_id = {id(u.module): u for u in overflow}
        self._loaded = True
        return self

    def set_vram_bytes(self, vram_bytes: int | None, *, cache_in_ram: bool = True) -> None:
        """Adjust VRAM cap at a step boundary, keeping already-pinned blocks intact."""
        self._require_open("set_vram_bytes")
        budget = _validate_vram_bytes(vram_bytes)
        self._require_idle("set_vram_bytes")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() first.")

        old_k = self._pinned_count
        new_k, new_pool_plans = self._plan_vram_budget(budget)
        slices_same = all(
            p.current_res_counts == np
            for p, np in zip(self._slice_pools, new_pool_plans, strict=True)
        )
        if new_k == old_k and slices_same:
            return

        prealloc: dict[int, _Slot] = {}
        if new_k > old_k and slices_same:
            with self._device_ctx():
                for unit in self._offload_units[old_k:new_k]:
                    prealloc[unit.unit_id] = _allocate_slot(unit, self.device)

        new_overflow = self._offload_units[new_k:]
        try:
            self._quiesce_gpu(close_slice_stager=not slices_same)
            if not slices_same:
                # Free old slice VRAM before allocating new blocks or slice pools (no 2x peak OOM).
                for pool in self._slice_pools:
                    pool.unload()
                self._restore_slices_meta()
            if new_k < old_k:
                for unit in self._offload_units[new_k:old_k]:
                    self._resident_slots.pop(unit.unit_id, None)
            elif new_k > old_k:
                self._load_resident_units(
                    self._offload_units[old_k:new_k],
                    plan=self._adapter_plan,
                    preallocated=prealloc or None,
                    cache_in_ram=cache_in_ram,
                )
            self._setup_overflow_slots(new_overflow)
            if not slices_same:
                self._load_slice_pools(new_pool_plans, cache_in_ram=cache_in_ram)
        except BaseException:
            with contextlib.suppress(BaseException):
                self._cleanup_gpu_state()
            raise

        self._pinned_count = new_k
        self._streamed_by_mod_id = {id(u.module): u for u in new_overflow}

    def rebalance(
        self,
        *,
        max_swaps: int = 2,
        hysteresis: float = 1.05,
        cache_in_ram: bool = True,
    ) -> None:
        """Step-boundary 1-way EWMA resident promotion across offloaded `offload_slices` pools."""
        self._require_open("rebalance")
        self._require_idle("rebalance")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before rebalance().")
        rem = require_nonneg_int(max_swaps, "max_swaps")
        eff_hyst = require_finite_float(hysteresis, "hysteresis", ge=0.0)
        require_bool(cache_in_ram, "cache_in_ram")
        for pool in self._slice_pools:
            if rem <= 0:
                break
            rem -= pool.rebalance(max_swaps=rem, hysteresis=eff_hyst, cache_in_ram=cache_in_ram)

    def reset_scores(self) -> None:
        """Zero EWMA hotness scores across `offload_slices` pools while keeping residency intact."""
        self._require_open("reset_scores")
        self._require_idle("reset_scores")
        for pool in self._slice_pools:
            pool.reset_scores()

    def unload(self) -> None:
        """Free all GPU weight buffers, release idle table staging/VRAM, and restore `meta`."""
        if self._closed:
            return
        self._require_idle("unload")
        if self._loaded:
            self._cleanup_gpu_state()
        else:
            for binding in self._tables_by_mod_id.values():
                if not binding.table.is_closed:
                    binding.table.clear_idle()

    def close(self) -> None:
        """Unload GPU buffers, close `offload_tables`, and unregister private CPU weight IDs."""
        self._require_idle("close")
        first_err: BaseException | None = None
        if self._loaded:
            try:
                self._cleanup_gpu_state()
            except BaseException as exc:
                first_err = exc
        if not self._closed:
            for cleanup in (
                self._close_graph_stager,
                self._close_slice_stager,
                self._close_slice_pools_best_effort,
                self._close_tables_best_effort,
                self._release_current_adapter_plan,
                self._unregister_owned_mem,
            ):
                try:
                    cleanup()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
            self._closed = True
        if first_err is not None:
            raise first_err

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        # Avoid module-global lookups (`contextlib`) that may be None during Py_FinalizeEx.
        closables = [
            *(getattr(self, a, None) for a in ("_graph_stager", "_slice_stager")),
            *list(getattr(self, "_slice_pools", ())),
            *(b.table for b in list(getattr(self, "_tables_by_mod_id", {}).values())),
        ]
        self._graph_stager = None
        self._slice_stager = None
        tickets = getattr(self, "tickets", None)
        if getattr(self, "_loaded", False) and tickets is not None:
            try:  # noqa: SIM105
                tickets.sync_all()
            except Exception:
                pass
        for obj in closables:
            if obj is not None:
                try:  # noqa: SIM105
                    obj.close()
                except Exception:
                    pass
        host = getattr(self, "host", None)
        if host is None:
            return
        plan = getattr(self, "_adapter_plan", None)
        owned = getattr(self, "_owned_mem_wids", None)
        wids = list(getattr(plan, "owned_mem_wids", ())) + (list(owned) if owned else [])
        if owned:
            owned.clear()
        for wid in wids:
            try:  # noqa: SIM105
                host.unregister(wid)
            except Exception:
                pass

    def __enter__(self) -> Self:
        self._require_open("__enter__")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.unload()

    def _collect_dirty_resident_units(
        self, dirty_params: frozenset[str] | set[str]
    ) -> tuple[list[int], list[int], list[tuple[_Unit, _Slot, list[int]]]]:
        wids: list[int] = []
        ptrs: list[int] = []
        dirty_units: list[tuple[_Unit, _Slot, list[int]]] = []
        for unit, slot in self._resident_slots.values():
            dirty_idxs: list[int] = []
            for idx, w in enumerate(unit.weights):
                if w.full_name not in dirty_params:
                    continue
                dirty_idxs.append(idx)
                for wid, buf in zip(w.weight_ids, slot.raw_by_weight[idx], strict=True):
                    wids.append(wid)
                    ptrs.append(int(buf.data_ptr()))
            if dirty_idxs:
                dirty_units.append((unit, slot, dirty_idxs))
        return wids, ptrs, dirty_units

    def _refresh_resident_adapters(
        self,
        new_plan: AdapterPlan,
        dirty_params: frozenset[str] | set[str],
        *,
        cache_in_ram: bool,
    ) -> None:
        wids, ptrs, dirty_units = self._collect_dirty_resident_units(dirty_params)
        # Mark touched params dirty before mutating so a mid-merge error recovers cleanly.
        self._dirty_resident_params.update(dirty_params)
        with torch.inference_mode(False), self._device_ctx():
            stream = self._compute_stream()
            if wids:
                ticket = self.host.transfer_batch_to_gpu(
                    wids, ptrs, stream=stream, tickets=self.tickets, cache_in_ram=cache_in_ram
                )
                if ticket != 0:
                    self.tickets.sync_host(ticket)
            for unit, slot, dirty_idxs in dirty_units:
                for idx in dirty_idxs:
                    w = unit.weights[idx]
                    self._apply_weight_post_copy(w, idx, slot, new_plan, stream)
                    _set_targets(w.targets, slot.active_tensors[idx])
            self._sync_compute_stream()

    def set_adapters(
        self,
        adapters: Sequence[Adapter] = (),
        strengths: Sequence[AdapterStrength] | None = None,
        *,
        cache_in_ram: bool = True,
    ) -> None:
        """Hot-swap active adapters across resident and streamed weights at a step boundary."""
        self._require_open("set_adapters")
        self._require_idle("set_adapters")
        old_plan = self._adapter_plan
        new_plan, new_plan_created = self._prepare_target_plan(adapters, strengths)
        if not new_plan_created and not self._dirty_resident_params:
            return
        had_stager = self._loaded and self._graph_stager is not None
        try:
            if had_stager:
                self._close_graph_stager()
            if self._loaded and self._resident_slots:
                dirty_params = (
                    old_plan.affected_params | new_plan.affected_params | self._dirty_resident_params
                )
                self._refresh_resident_adapters(new_plan, dirty_params, cache_in_ram=cache_in_ram)
            self._adapter_plan = new_plan
            self._dirty_resident_params.clear()
            if new_plan_created:
                release_adapter_plan(old_plan, self.host)
        except BaseException:
            if new_plan_created and self._adapter_plan is not new_plan:
                with contextlib.suppress(BaseException):
                    release_adapter_plan(new_plan, self.host)
            raise
        finally:
            if had_stager and self._loaded and self._graph_stager is None:
                self._setup_graph_stager(list(self._streamed_by_mod_id.values()))

    # --- Streaming primitives backing `use()` and `stream()` ----------------

    def _resolve_streamed_unit(self, module: nn.Module) -> _Unit | None:
        raw = _unwrap_module(module)
        if (unit := self._streamed_by_mod_id.get(id(raw))) is not None:
            return unit
        if id(raw) not in self._known_model_mods:
            raise ValueError(
                f"Module {type(raw).__name__} does not belong to this ModelLoader's model."
            )
        return None

    def _begin_capture_if_needed(self, copy_s: int) -> None:
        new_capture = (
            not self.host.runtime.is_stream_capturing(copy_s)
            if self._copy_stream_obj is not None
            else not self._was_capturing
        )
        if not new_capture:
            return
        self._invalidate_idle_slots(clear_readers=True)
        with self._slot_lock:
            self._graph_captured = True
            self._was_capturing = True
        if self._copy_stream_obj is not None and self._capture_fork_event is not None:
            self._capture_fork_event.record(torch.cuda.current_stream(self.device))
            self._copy_stream_obj.wait_event(self._capture_fork_event)

    def _enter_stream_scope(self) -> None:
        with self._slot_lock:
            outermost = self._stream_scope_depth == 0
            self._stream_scope_depth += 1
        if not outermost:
            return
        with self._device_ctx():
            capturing = self.host.runtime.is_stream_capturing(self._compute_stream())
        if capturing:
            if self._copy_stream_obj is None:
                self._was_capturing = False
        elif self._graph_captured:
            self._invalidate_idle_slots(clear_readers=True)

    def _exit_stream_scope(self, *, exc_active: bool) -> None:
        with self._slot_lock:
            self._stream_scope_depth -= 1
            outermost = self._stream_scope_depth == 0
        if not outermost:
            return
        copy_capturing = False
        if self._copy_stream_obj is not None:
            with self._device_ctx():
                copy_capturing = self.host.runtime.is_stream_capturing(self._copy_stream())
                if copy_capturing:
                    # Join any unconsumed lookahead prefetch (e.g. early `break`) back onto `comp_s`.
                    comp_obj = torch.cuda.current_stream(self.device)
                    with self._slot_lock:
                        pending = [
                            s
                            for pool in self._slots_by_layout.values()
                            for s in pool
                            if not s.in_use and s.resident is not None and s.ready_event is not None
                        ]
                    for s in pending:
                        assert s.ready_event is not None
                        if exc_active:
                            with contextlib.suppress(BaseException):
                                comp_obj.wait_event(s.ready_event)
                        else:
                            comp_obj.wait_event(s.ready_event)
        if self._graph_captured:
            # Keep `has_reader` intact while still inside an active capture so sequential
            # `stream()` loops sharing a layout still wait for prior readers on `comp_s`.
            self._invalidate_idle_slots(clear_readers=not copy_capturing)

    def _claim_slot_for_enter(self, unit: _Unit, key: tuple[int, int]) -> tuple[_Slot, bool]:
        """Atomically claim a cache hit or reserve an idle slot for staging."""
        with self._slot_lock:
            pool = self._slots_by_layout[unit.layout_key]
            hit = next((s for s in pool if not s.in_use and s.resident == key), None)
            if hit is not None:
                hit.in_use = True
                self._stream_seq += 1
                hit.last_use = self._stream_seq
                self._stats["hits"] += 1
                return hit, True
            chosen = _pick_idle_slot(pool)
            if chosen is None:
                raise RuntimeError(
                    f"No idle GPU streaming slot available for block {unit.unit_id}."
                )
            chosen.in_use = True
            self._stats["misses"] += 1
            if chosen.resident is not None:
                self._stats["evictions"] += 1
            chosen.resident = None
            return chosen, False

    def _claim_slot_for_prefetch(
        self, unit: _Unit, key: tuple[int, int], *, protected: set[int]
    ) -> _Slot | None:
        """Atomically reserve an idle slot for best-effort prefetch, or return `None`."""
        with self._slot_lock:
            pool = self._slots_by_layout[unit.layout_key]
            for s in pool:
                if s.resident == key:
                    protected.add(id(s))
                    return None
            slot = _pick_idle_slot(pool, exclude=protected)
            if slot is None:
                return None
            slot.in_use = True
            if slot.resident is not None:
                self._stats["evictions"] += 1
            self._stats["prefetches"] += 1
            slot.resident = None
            protected.add(id(slot))
            return slot

    def _stage_slot(
        self,
        slot: _Slot,
        unit: _Unit,
        key: tuple[int, int],
        copy_s: int,
        *,
        wait_compute: bool,
        cache_in_ram: bool,
        mark_in_use: bool,
        capturing: bool,
    ) -> None:
        # `slot` is exclusively reserved (`in_use=True`, `resident=None`) by `_claim_slot_*`.
        try:
            if self._copy_stream_obj is not None:
                if slot.has_reader and slot.reader_event is not None:
                    self._copy_stream_obj.wait_event(slot.reader_event)
                if not capturing and self._graph_captured and self._capture_fork_event is not None:
                    self._capture_fork_event.record(torch.cuda.current_stream(self.device))
                    self._copy_stream_obj.wait_event(self._capture_fork_event)
            if capturing:
                self._graph_stage_batch(unit.flat_weight_ids, slot.raw_ptrs, copy_s)
                self._run_post_copy_ops(unit, slot, copy_s, stage_fn=self._graph_stage_batch)
            else:
                self.host.transfer_batch_to_gpu(
                    unit.flat_weight_ids,
                    slot.raw_ptrs,
                    stream=copy_s,
                    tickets=self.tickets,
                    cache_in_ram=cache_in_ram,
                )
                self._run_post_copy_ops(unit, slot, copy_s)
            if self._copy_stream_obj is not None and slot.ready_event is not None:
                slot.ready_event.record(self._copy_stream_obj)
                if wait_compute:
                    torch.cuda.current_stream(self.device).wait_event(slot.ready_event)
        except BaseException:
            with self._slot_lock:
                slot.resident = None
                slot.in_use = False
            raise
        with self._slot_lock:
            self._stream_seq += 1
            slot.last_use = self._stream_seq
            slot.resident = key
            slot.in_use = mark_in_use

    def _release_slot(self, slot: _Slot, *, suppress_errors: bool = False) -> None:
        recorded = False
        try:
            with self._device_ctx():
                if self._copy_stream_obj is not None and slot.reader_event is not None:
                    slot.reader_event.record(torch.cuda.current_stream(self.device))
                    recorded = True
        except BaseException:
            if not suppress_errors:
                raise
        finally:
            with self._slot_lock:
                if recorded:
                    slot.has_reader = True
                slot.in_use = False

    def _prefetch_units(
        self,
        next_units: Sequence[_Unit],
        *,
        cache_in_ram: bool,
        capturing: bool = False,
    ) -> None:
        if not next_units:
            return
        epoch = self._adapter_plan.epoch
        protected: set[int] = set()
        with self._device_ctx():
            copy_s = self._copy_stream()
            for next_unit in next_units:
                key = (next_unit.unit_id, epoch)
                slot = self._claim_slot_for_prefetch(next_unit, key, protected=protected)
                if slot is None:
                    continue
                self._stage_slot(
                    slot,
                    next_unit,
                    key,
                    copy_s,
                    wait_compute=False,
                    cache_in_ram=cache_in_ram,
                    mark_in_use=False,
                    capturing=capturing,
                )

    def _resolve_prefetch_units(
        self,
        prefetch_mods: tuple[nn.Module, ...],
        *,
        skip_unit_id: int | None = None,
    ) -> tuple[_Unit, ...]:
        if not prefetch_mods:
            return ()
        units: list[_Unit] = []
        seen: set[int] = set()
        if skip_unit_id is not None:
            seen.add(skip_unit_id)
        for mod in prefetch_mods:
            p_unit = self._resolve_streamed_unit(mod)
            if p_unit is not None and p_unit.unit_id not in seen:
                seen.add(p_unit.unit_id)
                units.append(p_unit)
        return tuple(units)

    def _prepare_enter(
        self,
        unit: _Unit | None,
        prefetch_units: tuple[_Unit, ...],
        *,
        copy_s: int,
        capturing: bool,
        allow_capture_prefetch: bool,
    ) -> tuple[_Unit, ...]:
        if self._graph_stager is not None:
            self._graph_stager.check_error()
        if not capturing:
            self._was_capturing = False
            if self._graph_captured and self._stream_scope_depth == 0:
                self._invalidate_idle_slots(clear_readers=True)
                return ()
            return prefetch_units
        eff_prefetch = prefetch_units if allow_capture_prefetch else ()
        if unit is None and not eff_prefetch:
            return ()
        if self._graph_stager is None or self._graph_bounce is None:
            raise RuntimeError(
                "CUDA/HIP Graph capture of offloaded ModelLoader requires "
                "GpuRuntime.supports_host_func."
            )
        self._begin_capture_if_needed(copy_s)
        return eff_prefetch

    @contextlib.contextmanager
    def _enter_module(
        self,
        module: nn.Module,
        *,
        prefetch_mods: tuple[nn.Module, ...] = (),
        cache_in_ram: bool = True,
        allow_capture_prefetch: bool = False,
    ) -> Iterator[None]:
        self._require_open("use")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
        if not self._streamed_by_mod_id:
            yield
            return

        unit = self._resolve_streamed_unit(module)
        raw_prefetch = self._resolve_prefetch_units(
            prefetch_mods, skip_unit_id=None if unit is None else unit.unit_id
        )
        with self._device_ctx():
            comp_s = self._compute_stream()
            copy_s = self._copy_stream()
            capturing = self.host.runtime.is_stream_capturing(comp_s)
            prefetch_units = self._prepare_enter(
                unit,
                raw_prefetch,
                copy_s=copy_s,
                capturing=capturing,
                allow_capture_prefetch=allow_capture_prefetch,
            )
            if unit is None:
                self._prefetch_units(prefetch_units, cache_in_ram=cache_in_ram, capturing=capturing)
                yield
                return

            key = (unit.unit_id, self._adapter_plan.epoch)
            slot, is_hit = self._claim_slot_for_enter(unit, key)
            if is_hit:
                try:
                    if self._copy_stream_obj is not None and slot.ready_event is not None:
                        torch.cuda.current_stream(self.device).wait_event(slot.ready_event)
                except BaseException:
                    with self._slot_lock:
                        slot.in_use = False
                    raise
            else:
                self._stage_slot(
                    slot,
                    unit,
                    key,
                    copy_s,
                    wait_compute=True,
                    cache_in_ram=cache_in_ram,
                    mark_in_use=True,
                    capturing=capturing,
                )
            try:
                self._install_slot(unit, slot)
                self._prefetch_units(prefetch_units, cache_in_ram=cache_in_ram, capturing=capturing)
            except BaseException:
                self._release_slot(slot, suppress_errors=True)
                raise

        with self._slot_lock:
            self._active_stream_depth += 1
        exc_active = False
        try:
            yield
        except BaseException:
            exc_active = True
            raise
        finally:
            with self._slot_lock:
                self._active_stream_depth -= 1
            self._release_slot(slot, suppress_errors=exc_active)

    @property
    def stats(self) -> ModelLoaderStats:
        with self._slot_lock:
            return ModelLoaderStats(**self._stats)


def _normalize_prefetch(
    prefetch: nn.Module | Sequence[nn.Module] | None,
) -> tuple[nn.Module, ...]:
    if prefetch is None:
        return ()
    if isinstance(prefetch, nn.ModuleList):
        raise TypeError(
            "use(..., prefetch=...) does not accept nn.ModuleList directly; pass a "
            "list/tuple of modules (e.g. [blocks[0], other]) or use stream(..., next=blocks)."
        )
    if isinstance(prefetch, nn.Module):
        return (prefetch,)
    if isinstance(prefetch, Sequence) and not isinstance(prefetch, (str, bytes)):
        out: list[nn.Module] = []
        for idx, item in enumerate(prefetch):
            if isinstance(item, nn.ModuleList) or not isinstance(item, nn.Module):
                raise TypeError(
                    f"use(..., prefetch=...) item {idx} must be an nn.Module (not nn.ModuleList); "
                    f"got {type(item).__name__}."
                )
            out.append(item)
        return tuple(out)
    raise TypeError(
        "use(..., prefetch=...) requires an nn.Module or Sequence[nn.Module] "
        f"(got {type(prefetch).__name__}); one-shot iterators are not allowed."
    )


def _resolve_next_target(
    nxt: nn.Module | nn.ModuleList | Sequence[nn.Module] | None,
) -> nn.Module | None:
    if nxt is None:
        return None
    if isinstance(nxt, nn.ModuleList):
        return nxt[0] if len(nxt) > 0 else None
    if isinstance(nxt, nn.Module):
        return nxt
    if isinstance(nxt, Sequence) and not isinstance(nxt, (str, bytes)):
        if len(nxt) == 0:
            return None
        first = nxt[0]
        if isinstance(first, nn.ModuleList) or not isinstance(first, nn.Module):
            raise TypeError(
                "stream(..., next=...) first item must be an nn.Module (not nn.ModuleList); "
                f"got {type(first).__name__}."
            )
        return first
    raise TypeError(
        "stream(..., next=...) requires an nn.Module, nn.ModuleList, or Sequence[nn.Module] "
        f"(got {type(nxt).__name__}); one-shot iterators are not allowed."
    )


@contextlib.contextmanager
def use(
    module: nn.Module,
    loader: ModelLoader | None,
    *,
    prefetch: nn.Module | Sequence[nn.Module] | None = None,
    cache_in_ram: bool = True,
) -> Iterator[None]:
    """Ensure `module` is staged on device for the duration of the `with` block.

    `prefetch` may be a single `nn.Module` or an explicit sequence (e.g. `list`/`tuple`)
    of modules to best-effort prefetch in order without evicting earlier targets in the
    same call. `nn.ModuleList` is rejected to avoid ambiguity with `stream(..., next=...)`.
    """
    prefetch_mods = _normalize_prefetch(prefetch)
    if loader is None:
        yield
        return
    with loader._enter_module(module, prefetch_mods=prefetch_mods, cache_in_ram=cache_in_ram):
        yield


def stream[T: nn.Module](
    blocks: Iterable[T],
    loader: ModelLoader | None,
    *,
    next: nn.Module | nn.ModuleList | Sequence[nn.Module] | None = None,  # noqa: A002
    cache_in_ram: bool = True,
) -> Iterator[T]:
    """Yield `blocks` in order, staging non-resident blocks and prefetching the next."""
    tail_prefetch = _resolve_next_target(next)
    if loader is None:
        yield from blocks
        return
    loader._require_open("stream")
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    if not loader._streamed_by_mod_id:
        yield from blocks
        return

    mod_list = list(blocks)
    last = len(mod_list) - 1
    loader._enter_stream_scope()
    exc_active = False
    try:
        for i, blk in enumerate(mod_list):
            has_internal_next = i < last
            prefetch_mod: nn.Module | None = mod_list[i + 1] if has_internal_next else tail_prefetch
            prefetch_mods = (prefetch_mod,) if prefetch_mod is not None else ()
            with loader._enter_module(
                blk,
                prefetch_mods=prefetch_mods,
                cache_in_ram=cache_in_ram,
                allow_capture_prefetch=has_internal_next,
            ):
                yield blk
    except BaseException:
        exc_active = True
        raise
    finally:
        loader._exit_stream_scope(exc_active=exc_active)


def _module_slice_views(module: nn.Module) -> Mapping[str, torch.Tensor]:
    raw = _unwrap_module(module)
    views: dict[str, torch.Tensor] = {}
    for mod_path, sub in _iter_unwrapped_modules(raw):
        for mapping in (sub._parameters, sub._buffers):
            for leaf, tensor in mapping.items():
                if tensor is None:
                    continue
                rel = f"{mod_path}.{leaf}" if mod_path else leaf
                views[rel] = tensor
    return MappingProxyType(views)


def stream_slices(
    module: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
    *,
    promote: bool = True,
    max_promote: int | None = None,
    double_buffer: bool = True,
    decay: float = 0.99,
    hysteresis: float = 1.05,
) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
    """Yield `(views, ids, slot_map, accumulate)` passes for an `offload_slices` module.

    - `loader is None`: yields 1 pass over `module`'s live parameters/buffers with `slot_map=None`.
    - All-VRAM resident: yields 1 pass with `(views, ids, None, False)`.
    - Offloaded & `ids.numel() <= max_active` (decode): 1 pass via `cache_plan_fetch_` +
      `GraphStager` + `cache_scatter_slabs_`, yielding `(views, slot_ids, None, False)`.
    - Offloaded & `ids.numel() > max_active` (prefill / large batch): `cache_plan_waves_` +
      Pass 0 resident followed by transient waves (double-buffered when even `max_active >= 2`),
      CUDA/HIP Graph and `torch.compile(fullgraph=True)` safe.
    """
    if loader is None:
        yield _module_slice_views(module), ids, None, False
        return
    loader._require_open("stream_slices")
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    raw = _unwrap_module(module)
    binding = loader._slices_by_mod_id.get(id(raw))
    if binding is None:
        raise ValueError(f"Module {type(raw).__name__} is not registered in offload_slices.")
    if torch.compiler.is_compiling():
        yield from binding.pool.stream_slices(
            binding.span,
            ids,
            promote=promote,
            max_promote=max_promote,
            double_buffer=double_buffer,
            decay=decay,
            hysteresis=hysteresis,
        )
        return
    with loader._slot_lock:
        loader._active_slice_depth += 1
    try:
        yield from binding.pool.stream_slices(
            binding.span,
            ids,
            promote=promote,
            max_promote=max_promote,
            double_buffer=double_buffer,
            decay=decay,
            hysteresis=hysteresis,
        )
    finally:
        with loader._slot_lock:
            loader._active_slice_depth -= 1
