"""Module-first `ModelLoader` coordinating blocks, slice pools, and disk-backed tables."""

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

from ._block_pool import (
    _BlockPool,
    _BoundWeight,
    _ParamTarget,
    _Slot,
    bind_weight,
    set_targets,
    unwrap_module,
)
from ._packing import (
    require_bool,
    require_finite_float,
    require_nonneg_int,
    require_pos_int,
    validate_id_tensor,
)
from ._slice_pool import (
    _SliceBinding,
    _SliceEntry,
    _SlicePool,
    build_slice_pools,
    plan_pool_budgets,
    validate_pinned_slices,
)
from .adapters import (
    Adapter,
    AdapterPlan,
    AdapterStrength,
    build_adapter_plan,
    prepare_adapter_plan,
    release_adapter_plan,
)
from .checkpoint import CheckpointValue, FileSlice, QuantizedSpec, SafetensorsIndex
from .host_store import HostStore, TicketRing, resolve_device, resolve_ticket_ring
from .row_table import RowTable

WeightMapping = Mapping[str, CheckpointValue | None] | SafetensorsIndex
_OwnerKey = tuple[str, int]  # ("res", 0) | ("blk", idx) | ("slice", idx) | ("tbl", idx)

_DEFAULT_STREAMING_SLOTS_PER_LAYOUT = 2


@dataclass(frozen=True, slots=True)
class ModelLoaderStats:
    """Streaming slot counters for :class:`ModelLoader`."""

    hits: int
    misses: int
    prefetches: int
    evictions: int


@dataclass(slots=True)
class _TableBinding:
    module: nn.Module
    param_name: str
    targets: tuple[_ParamTarget, ...]
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    table: RowTable


def _close_all_best_effort(objs: Iterable[_SlicePool | RowTable]) -> None:
    first_err: BaseException | None = None
    for obj in objs:
        try:
            obj.close()
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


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
        raw = unwrap_module(entry)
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
            blk = unwrap_module(child)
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


def _table_disk_bytes(src: FileSlice | QuantizedSpec) -> int:
    if isinstance(src, FileSlice):
        return src.nbytes
    return sum(s.nbytes for s in src.storage.values() if isinstance(s, FileSlice))


def _plan_table_cache_budgets(weights: Sequence[int], total_bytes: int) -> list[int]:
    n = len(weights)
    if n == 0 or total_bytes == 0:
        return [0] * n
    if n == 1:
        return [total_bytes]
    total_w = sum(weights)
    if total_w <= 0:
        return [0] * n
    alloc = [(total_bytes * w) // total_w for w in weights]
    rem = total_bytes - sum(alloc)
    if rem > 0:
        for i in sorted(range(n), key=lambda idx: (-weights[idx], idx))[:rem]:
            alloc[i] += 1
    return alloc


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
      (auto-excluded from enclosing `offload` blocks) retrieved via :meth:`table`,
      with optional total S3-FIFO host RAM row cache budget `table_cache_bytes`
      distributed proportionally by table disk size and cleared on `unload()`.
    - `load(vram_bytes=None)` pins every non-table weight onto `device` with zero
      per-block forward overhead (100% CUDA/HIP Graph safe).
    - `unload()` frees all GPU weight buffers, releases idle table staging/VRAM,
      and restores `meta` placeholders while keeping registered records warm in
      `HostStore` RAM.
    - Each `ModelLoader` owns one `nn.Module` instance; for single-process
      multi-GPU execution, create one `ModelLoader` per GPU replica sharing one
      :class:`HostStore`.
    """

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
        table_cache_bytes: int = 0,
        tickets: TicketRing | None = None,
        streaming_slots_per_layout: int = _DEFAULT_STREAMING_SLOTS_PER_LAYOUT,
    ) -> None:
        self._streaming_slots_per_layout = require_pos_int(
            streaming_slots_per_layout, "streaming_slots_per_layout"
        )
        resolved_max_active, resolved_pinned, resolved_table_cache = (
            require_pos_int(max_active, "max_active"),
            validate_pinned_slices(pinned_slices),
            require_nonneg_int(table_cache_bytes, "table_cache_bytes"),
        )
        self.model = unwrap_module(model)
        self.host = host
        self.device = resolve_device(device)
        self.tickets = resolve_ticket_ring(host, self.device, tickets)

        self._blocks = _BlockPool(
            host,
            self.device,
            self.tickets,
            streaming_slots_per_layout=self._streaming_slots_per_layout,
        )
        self._slice_pools: list[_SlicePool] = []
        self._slices_by_mod_id: dict[int, _SliceBinding] = {}
        self._slice_param_names: set[str] = set()
        self._tables_by_mod_id: dict[int, _TableBinding] = {}
        self._table_param_names: set[str] = set()
        self._known_params: set[str] = set()
        self._param_aliases: dict[str, str] = {}

        self._adapter_plan = AdapterPlan(epoch=0, per_param={})
        self._loaded = self._closed = False
        self._slice_lock = threading.Lock()
        self._active_slice_depth = 0

        try:
            self._bind_model(
                weights,
                offload,
                offload_slices,
                offload_tables,
                max_active=resolved_max_active,
                pinned_slices=resolved_pinned,
                table_cache_bytes=resolved_table_cache,
            )
        except BaseException:
            with contextlib.suppress(BaseException):
                _close_all_best_effort(self._slice_pools)
            with contextlib.suppress(BaseException):
                _close_all_best_effort(b.table for b in self._tables_by_mod_id.values())
            with contextlib.suppress(BaseException):
                self._blocks.unregister_owned_mem()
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
        table_cache_bytes: int,
    ) -> None:
        named_mods = list(_iter_unwrapped_modules(self.model))
        mod_to_path = {id(mod): path for path, mod in named_mods}
        expanded, owner_map = _expand_module_groups(offload, mod_to_path, label="offload")
        expanded_slices, slice_owner_map = _expand_module_groups(
            offload_slices, mod_to_path, label="offload_slices"
        )
        expanded_tables, table_owner_map = _expand_module_groups(
            offload_tables, mod_to_path, label="offload_tables"
        )
        if pinned_slices and not expanded_slices:
            raise ValueError("pinned_slices requires offload_slices to be non-empty.")
        if table_cache_bytes and not expanded_tables:
            raise ValueError("table_cache_bytes requires offload_tables to be non-empty.")
        self._validate_offload_overlaps(
            expanded, expanded_slices, slice_owner_map, expanded_tables, table_owner_map
        )

        attrs, by_tid = self._collect_model_attrs(
            named_mods, owner_map, slice_owner_map, table_owner_map
        )
        resident_weights: list[_BoundWeight] = []
        block_weights: list[list[_BoundWeight]] = [[] for _ in expanded]
        slice_entries: list[list[_SliceEntry]] = [[] for _ in expanded_slices]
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
                alias_rels = tuple(
                    (f"{mod_to_path[id(t_mod)]}.{t_leaf}" if mod_to_path[id(t_mod)] else t_leaf).removeprefix(prefix)
                    for t_mod, t_leaf, _ in targets[1:]
                )
                slice_entries[idx].append(
                    (full_name, full_name.removeprefix(prefix), alias_rels, targets, tensor, src)
                )
                continue
            self._known_params.add(full_name)
            prefix = "" if kind == "res" else expanded[idx][1] + "."
            bound = bind_weight(
                self.host,
                full_name=full_name,
                rel_name=full_name.removeprefix(prefix),
                targets=targets,
                cur_tensor=tensor,
                src=src,
            )
            self._blocks.track_owned_mem(bound.owned_mem_wids)
            (resident_weights if kind == "res" else block_weights[idx]).append(bound)

        self._slice_pools, self._slices_by_mod_id, self._slice_param_names = build_slice_pools(
            self.host,
            self.device,
            self.tickets,
            expanded_slices,
            slice_entries,
            max_active=max_active,
            pinned_slices=pinned_slices,
        )
        self._bind_tables(expanded_tables, table_entries, table_cache_bytes=table_cache_bytes)
        self._blocks.configure_units(
            self.model,
            resident_weights,
            [(blk, wlist) for (blk, _), wlist in zip(expanded, block_weights, strict=True)],
            known_model_mods=frozenset(mod_to_path),
        )

    def _bind_tables(
        self,
        expanded_tables: Sequence[tuple[nn.Module, str]],
        table_entries: Sequence[
            Sequence[tuple[str, tuple[_ParamTarget, ...], torch.Tensor, CheckpointValue | None]]
        ],
        *,
        table_cache_bytes: int,
    ) -> None:
        validated: list[
            tuple[nn.Module, str, tuple[_ParamTarget, ...], torch.Tensor, FileSlice | QuantizedSpec]
        ] = []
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
            validated.append((tbl_mod, full_name, targets, tensor, src))

        budgets = _plan_table_cache_budgets(
            [_table_disk_bytes(src) for _, _, _, _, src in validated], table_cache_bytes
        )
        for (tbl_mod, full_name, targets, tensor, src), cache_bytes in zip(
            validated, budgets, strict=True
        ):
            row_table = RowTable(
                src,
                host=self.host,
                device=self.device,
                cache_bytes=cache_bytes,
                tickets=self.tickets,
            )
            self._tables_by_mod_id[id(tbl_mod)] = _TableBinding(
                module=tbl_mod,
                param_name=full_name,
                targets=targets,
                placeholder_shape=tuple(tensor.shape),
                placeholder_dtype=tensor.dtype,
                table=row_table,
            )
            self._table_param_names.add(full_name)

    # --- Pre-load sizing and status properties ------------------------------

    @property
    def resident_bytes(self) -> int:
        return self._blocks.resident_bytes

    @property
    def full_vram_bytes(self) -> int:
        return self._blocks.full_vram_bytes + sum(p.full_vram_bytes for p in self._slice_pools)

    @property
    def min_vram_bytes(self) -> int:
        return self._blocks.min_vram_bytes + sum(p.min_vram_bytes for p in self._slice_pools)

    @property
    def vram_bytes(self) -> int:
        table_vram = sum(b.table.vram_bytes for b in self._tables_by_mod_id.values())
        if not self._loaded:
            return table_vram
        return (
            self._blocks.current_vram_bytes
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
        return self._blocks.is_offloaded or any(p.is_offloaded for p in self._slice_pools)

    @property
    def pinned_block_count(self) -> int:
        return self._blocks.pinned_block_count

    @property
    def streamed_block_count(self) -> int:
        return self._blocks.streamed_block_count

    @property
    def adapter_epoch(self) -> int:
        return self._adapter_plan.epoch

    @property
    def bound_names(self) -> frozenset[str]:
        return frozenset(self._known_params | self._slice_param_names | self._table_param_names)

    @property
    def stats(self) -> ModelLoaderStats:
        return ModelLoaderStats(**self._blocks.snapshot_stats())

    def table(self, module: nn.Module) -> RowTable:
        """Return the :class:`RowTable` backing a module registered in `offload_tables`."""
        self._require_open("table")
        raw = unwrap_module(module)
        binding = self._tables_by_mod_id.get(id(raw))
        if binding is None:
            raise ValueError(
                f"Module {type(raw).__name__} is not registered in offload_tables."
            )
        return binding.table

    # --- Internal coordination helpers --------------------------------------

    def _require_open(self, op: str) -> None:
        if self._closed:
            raise RuntimeError(f"ModelLoader is closed; cannot call {op}().")

    def _require_idle(self, op: str) -> None:
        if self._blocks.has_active_stream():
            raise RuntimeError(f"Cannot call ModelLoader.{op}() while a streamed block is active.")
        with self._slice_lock:
            slice_active = self._active_slice_depth > 0
        if slice_active:
            raise RuntimeError(f"Cannot call ModelLoader.{op}() while stream_slices() is active.")

    def _plan_vram_budget(
        self, vram_bytes: int | None
    ) -> tuple[int, list[tuple[int, ...] | None]]:
        if vram_bytes is None or vram_bytes >= self.full_vram_bytes:
            return self._blocks.num_offload_units, [None] * len(self._slice_pools)
        min_bytes = self.min_vram_bytes
        if vram_bytes < min_bytes:
            raise ValueError(
                f"vram_bytes ({vram_bytes}) is below minimum required ({min_bytes}) for "
                f"resident weights, offload_slices, and "
                f"streaming_slots_per_layout={self._streaming_slots_per_layout}."
            )
        slices_min = sum(p.min_vram_bytes for p in self._slice_pools)
        k = self._blocks.plan_pinned_count(vram_bytes - slices_min)
        pool_plans = plan_pool_budgets(self._slice_pools, vram_bytes - self._blocks.vram_for(k))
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

    def _load_slice_pools(
        self,
        pool_plans: Sequence[tuple[int, ...] | None],
        *,
        cache_in_ram: bool,
        pool_indices: Sequence[int] | None = None,
    ) -> None:
        if not self._slice_pools:
            return
        idxs = range(len(self._slice_pools)) if pool_indices is None else pool_indices
        loaded_pools: set[int] = set()
        for i in idxs:
            pool = self._slice_pools[i]
            pool.load(pool_plans[i], cache_in_ram=cache_in_ram)
            loaded_pools.add(id(pool))
        with torch.inference_mode(False):
            for binding in self._slices_by_mod_id.values():
                if id(binding.pool) not in loaded_pools:
                    continue
                views = binding.pool.views_for(binding.span)
                for rel_name, targets, _, _ in binding.rel_targets:
                    set_targets(targets, views[rel_name])

    def _restore_slices_meta(self, pool_ids: set[int] | None = None) -> None:
        if not self._slices_by_mod_id:
            return
        with torch.inference_mode(False):
            for binding in self._slices_by_mod_id.values():
                if pool_ids is not None and id(binding.pool) not in pool_ids:
                    continue
                for _, targets, shape, dtype in binding.rel_targets:
                    set_targets(targets, torch.empty(shape, dtype=dtype, device="meta"))

    def _restore_tables_meta(self) -> None:
        if not self._tables_by_mod_id:
            return
        with torch.inference_mode(False):
            for binding in self._tables_by_mod_id.values():
                set_targets(
                    binding.targets,
                    torch.empty(
                        binding.placeholder_shape,
                        dtype=binding.placeholder_dtype,
                        device="meta",
                    ),
                )

    def _quiesce_gpu(self) -> None:
        # Close GraphStager first (device-synchronizes & drains Host-Node callbacks),
        # then sync streams and tickets before freeing streaming slots.
        self._blocks.close_graph_stager()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.current_stream(self.device).synchronize()
                self._blocks.sync_streams()
                for pool in self._slice_pools:
                    pool.sync_streams()
                self.tickets.sync_all()
        else:
            self.tickets.sync_all()
        self._blocks.clear_streaming_slots()

    def _cleanup_gpu_state(self) -> None:
        first_err: BaseException | None = None
        try:
            self._quiesce_gpu()
        except BaseException as exc:
            first_err = exc
        self._blocks.unload_units()
        for pool in self._slice_pools:
            try:
                pool.unload()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        self._restore_slices_meta()
        self._restore_tables_meta()
        self._loaded = False
        for binding in self._tables_by_mod_id.values():
            if not binding.table.is_closed:
                try:
                    binding.table.clear_idle()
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
        budget = None if vram_bytes is None else require_nonneg_int(vram_bytes, "vram_bytes")
        if adapters is None and strengths is not None:
            raise ValueError("strengths requires adapters to be provided.")
        self._require_idle("load")

        old_plan = self._adapter_plan
        k, pool_plans = self._plan_vram_budget(budget)
        target_plan, new_plan_created = self._prepare_target_plan(adapters, strengths)

        try:
            if self._loaded:
                self._cleanup_gpu_state()
            self._blocks.validate_all_cpu_slots()
            self._blocks.load_units(k, plan=target_plan, cache_in_ram=cache_in_ram)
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
        self._blocks.commit_layout(k, clear_dirty=True)
        self._loaded = True
        if new_plan_created:
            release_adapter_plan(old_plan, self.host)
        return self

    def set_vram_bytes(self, vram_bytes: int | None, *, cache_in_ram: bool = True) -> None:
        """Adjust VRAM cap at a step boundary, keeping already-pinned blocks intact."""
        self._require_open("set_vram_bytes")
        budget = None if vram_bytes is None else require_nonneg_int(vram_bytes, "vram_bytes")
        self._require_idle("set_vram_bytes")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() first.")

        old_k = self._blocks.pinned_block_count
        new_k, new_pool_plans = self._plan_vram_budget(budget)
        changed_pools = [
            i
            for i, (p, np) in enumerate(zip(self._slice_pools, new_pool_plans, strict=True))
            if p.current_res_counts != np
        ]
        if new_k == old_k and not changed_pools:
            return

        prealloc: dict[int, _Slot] = (
            self._blocks.prealloc_resident_range(old_k, new_k)
            if new_k > old_k and not changed_pools
            else {}
        )
        try:
            self._quiesce_gpu()
            if changed_pools:
                # Free changed slice VRAM before allocating new blocks or slice pools (no 2x peak OOM).
                for i in changed_pools:
                    self._slice_pools[i].unload()
                self._restore_slices_meta({id(self._slice_pools[i]) for i in changed_pools})
            self._blocks.resize_units(
                old_k,
                new_k,
                plan=self._adapter_plan,
                preallocated=prealloc or None,
                cache_in_ram=cache_in_ram,
            )
            if changed_pools:
                self._load_slice_pools(
                    new_pool_plans, cache_in_ram=cache_in_ram, pool_indices=changed_pools
                )
        except BaseException:
            with contextlib.suppress(BaseException):
                self._cleanup_gpu_state()
            raise

        self._blocks.commit_layout(new_k)

    def rebalance(
        self,
        *,
        max_promotions: int = 2,
        hysteresis: float = 1.05,
        cache_in_ram: bool = True,
    ) -> int:
        """Step-boundary 1-way EWMA resident promotion across offloaded `offload_slices` pools."""
        self._require_open("rebalance")
        self._require_idle("rebalance")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before rebalance().")
        rem = require_nonneg_int(max_promotions, "max_promotions")
        eff_hyst = require_finite_float(hysteresis, "hysteresis", ge=0.0)
        require_bool(cache_in_ram, "cache_in_ram")
        promoted = 0
        for pool in self._slice_pools:
            if rem <= 0:
                break
            n = pool.rebalance(max_promotions=rem, hysteresis=eff_hyst, cache_in_ram=cache_in_ram)
            promoted += n
            rem -= n
        return promoted

    def reset_scores(self) -> None:
        """Zero EWMA hotness scores across `offload_slices` pools while keeping residency intact."""
        self._require_open("reset_scores")
        self._require_idle("reset_scores")
        for pool in self._slice_pools:
            pool.reset_scores()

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
        if not new_plan_created and not self._blocks.has_dirty_resident_params:
            return
        had_stager = self._loaded and self._blocks.has_graph_stager
        try:
            if had_stager:
                self._blocks.close_graph_stager()
            if self._loaded and self._blocks.has_resident_slots:
                self._blocks.refresh_resident_adapters(
                    new_plan,
                    old_plan.affected_params | new_plan.affected_params,
                    cache_in_ram=cache_in_ram,
                )
            self._adapter_plan = new_plan
            self._blocks.clear_dirty_resident_params()
            if new_plan_created:
                release_adapter_plan(old_plan, self.host)
        except BaseException:
            if new_plan_created and self._adapter_plan is not new_plan:
                with contextlib.suppress(BaseException):
                    release_adapter_plan(new_plan, self.host)
            raise
        finally:
            if had_stager and self._loaded:
                self._blocks.restore_graph_stager_if_needed()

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
                self._blocks.close_graph_stager,
                lambda: _close_all_best_effort(self._slice_pools),
                lambda: _close_all_best_effort(b.table for b in self._tables_by_mod_id.values()),
                self._release_current_adapter_plan,
                self._blocks.unregister_owned_mem,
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
        blocks = getattr(self, "_blocks", None)
        block_stager, block_wids = (
            blocks.take_gc_cleanup() if blocks is not None else (None, [])
        )
        closables = [
            block_stager,
            *list(getattr(self, "_slice_pools", ())),
            *(b.table for b in list(getattr(self, "_tables_by_mod_id", {}).values())),
        ]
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
        for wid in list(getattr(plan, "owned_mem_wids", ())) + block_wids:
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
        with self._blocks.enter_module(
            module,
            plan=self._adapter_plan,
            prefetch_mods=prefetch_mods,
            cache_in_ram=cache_in_ram,
            allow_capture_prefetch=allow_capture_prefetch,
        ):
            yield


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
    if not loader._blocks.is_offloaded:
        yield from blocks
        return

    mod_list = list(blocks)
    last = len(mod_list) - 1
    loader._blocks.enter_stream_scope()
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
        loader._blocks.exit_stream_scope(exc_active=exc_active)


def _module_slice_views(module: nn.Module) -> Mapping[str, torch.Tensor]:
    raw = unwrap_module(module)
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
) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
    """Yield `(views, ids, slot_map, accumulate)` passes for an `offload_slices` module.

    - `loader is None`: yields 1 pass over `module`'s live parameters/buffers with `slot_map=None`.
    - All-VRAM resident: yields 1 pass with `(views, ids, None, False)` containing the module's
      bound slice weights (including tied aliases; unbound buffers stay directly on `module`).
    - Offloaded & `ids.numel() <= max_active` (decode): 1 pass via `cache_plan_fetch_` +
      `GraphStager` + `cache_scatter_slabs_`, yielding `(views, slot_ids, None, False)`.
    - Offloaded & `ids.numel() > max_active` (prefill / large batch): `cache_plan_waves_` +
      Pass 0 resident followed by transient waves (automatically double-buffered when even
      `max_active >= 2` outside `torch.compile`), CUDA/HIP Graph and `torch.compile(fullgraph=True)` safe.
    """
    require_bool(promote, "promote")
    if loader is None:
        validate_id_tensor(ids, None, "ids")
        yield _module_slice_views(module), ids, None, False
        return
    loader._require_open("stream_slices")
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    validate_id_tensor(ids, loader.device, "ids")
    raw = unwrap_module(module)
    binding = loader._slices_by_mod_id.get(id(raw))
    if binding is None:
        raise ValueError(f"Module {type(raw).__name__} is not registered in offload_slices.")
    if torch.compiler.is_compiling():
        yield from binding.pool.stream_slices(binding.span, ids, promote=promote)
        return
    with loader._slice_lock:
        loader._active_slice_depth += 1
    try:
        yield from binding.pool.stream_slices(binding.span, ids, promote=promote)
    finally:
        with loader._slice_lock:
            loader._active_slice_depth -= 1
