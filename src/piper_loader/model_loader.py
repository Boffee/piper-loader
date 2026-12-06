"""Module-first `ModelLoader` with hybrid residency, `vram_budget`, `unload`, and `stream`/`use`."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ._budget import RebalanceResult, _SlabManager
from .adapters import (
    Adapter,
    AdapterPlan,
    AdapterStrength,
    apply_terms_in_place,
    build_adapter_plan,
)
from .checkpoint import FileSlice, QuantizedSpec, SafetensorsIndex, WeightSource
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
    register_quantized_tensor,
    transcode_staged_on_stream,
    validate_cpu_slots_if_required,
)
from .slab_pool import SlabFieldSource, SlabPool, SlabViews, SlabWave

ModelWeightValue = WeightSource | QuantizedSpec
WeightMapping = Mapping[str, ModelWeightValue | None] | SafetensorsIndex
_ParamTarget = tuple[nn.Module, str, bool]  # (parent_module, leaf_name, is_param)

_DEFAULT_STREAMING_SLOTS_PER_LAYOUT = 2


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
    ready_ticket: int = 0
    reader_ticket: int = 0
    in_use: bool = False
    last_use: int = 0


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


def _validate_vram_budget(vram_budget: int | None) -> int | None:
    if vram_budget is None:
        return None
    if isinstance(vram_budget, bool) or not isinstance(vram_budget, int):
        raise TypeError(f"vram_budget must be an int >= 0 or None; got {vram_budget!r}.")
    if vram_budget < 0:
        raise ValueError(f"vram_budget must be >= 0 or None; got {vram_budget}.")
    return vram_budget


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


def _allocate_slot(unit: _Unit, device: torch.device) -> _Slot:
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
    return _Slot(raw_by_weight=raw_by_weight, raw_ptrs=tuple(raw_ptrs), active_tensors=active_tensors)


def _bind_weight(
    host: HostStore,
    *,
    full_name: str,
    rel_name: str,
    targets: tuple[_ParamTarget, ...],
    cur_tensor: torch.Tensor,
    src: ModelWeightValue | None,
) -> _BoundWeight:
    ph_shape, ph_dtype = tuple(cur_tensor.shape), cur_tensor.dtype
    if src is None:
        return _BoundWeight(
            full_name, rel_name, targets, ph_shape, ph_dtype, ph_shape, ph_dtype, 0, (), is_meta=True
        )
    if isinstance(src, QuantizedSpec) or (
        isinstance(src, torch.Tensor) and hasattr(src, "as_storage") and hasattr(src, "capabilities")
    ):
        if isinstance(src, QuantizedSpec):
            reg, sh, dt = register_quantized(host, src), ph_shape, torch.uint8
        else:
            reg, sh, dt = register_quantized_tensor(host, src), tuple(src.shape), src.dtype
        return _BoundWeight(
            full_name, rel_name, targets, sh, dt, ph_shape, ph_dtype,
            reg.gpu_bytes, reg.slot_weight_ids, quantized=reg,
        )
    sh, dt, nb = (
        (src.shape, src.dtype, src.nbytes)
        if isinstance(src, FileSlice)
        else (tuple(src.shape), src.dtype, src.nbytes)
    )
    wid = host.register_cached(src) if isinstance(src, FileSlice) else host.register(src)
    return _BoundWeight(full_name, rel_name, targets, sh, dt, ph_shape, ph_dtype, nb, (wid,))


def _expand_offload(
    offload: Sequence[nn.Module],
    mod_to_path: Mapping[int, str],
) -> tuple[list[tuple[nn.Module, str]], dict[int, int]]:
    expanded: list[tuple[nn.Module, str]] = []
    owner_map: dict[int, int] = {}
    seen_roots: set[int] = set()
    for entry in offload:
        raw = _unwrap_module(entry)
        if id(raw) not in mod_to_path:
            raise ValueError(
                f"Offload entry {type(raw).__name__} is not a registered submodule of model."
            )
        if id(raw) in seen_roots:
            raise ValueError(
                f"Duplicate offload entry for submodule {mod_to_path[id(raw)]!r}."
            )
        seen_roots.add(id(raw))
        for child in raw if isinstance(raw, nn.ModuleList) else (raw,):
            blk = _unwrap_module(child)
            blk_path = mod_to_path.get(id(blk))
            if blk_path is None:
                raise ValueError(
                    f"Offload block {type(blk).__name__} is not a registered submodule of model."
                )
            blk_idx = len(expanded)
            for _, sub in _iter_unwrapped_modules(blk):
                if (prev := owner_map.get(id(sub))) is not None:
                    raise ValueError(
                        f"Overlapping offload subtrees: {blk_path!r} overlaps with "
                        f"{expanded[prev][1]!r}."
                    )
                owner_map[id(sub)] = blk_idx
            expanded.append((blk, blk_path))
    return expanded, owner_map


def _sources_equivalent(a: ModelWeightValue | None, b: ModelWeightValue | None) -> bool:
    if a is b:
        return True
    if isinstance(a, FileSlice) and isinstance(b, FileSlice):
        return (
            a.index._raw.file_identity(a.file_id) == b.index._raw.file_identity(b.file_id)
            and a._raw.layout_key() == b._raw.layout_key()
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
        if hasattr(a, "as_storage"):
            sa, ma = getattr(a, "as_storage")()  # noqa: B009
            sb, mb = getattr(b, "as_storage")()  # noqa: B009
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
    primary: tuple[nn.Module, str, bool, str, int],
    siblings: Sequence[tuple[nn.Module, str, bool, str, int]],
    src: ModelWeightValue | None,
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
    """Module-first weight loader with hybrid VRAM residency, `vram_budget`, and `unload()`.

    Walks `model.named_modules()` once at construction to bind only keys present
    in `weights` (plus `{key: None}` for adapter-materialized `meta` slots) with
    zero hidden `nn.Module` hooks or `ContextVar` state:

    - Parameters/buffers outside `offload` stay resident while loaded.
    - Offloaded blocks pin in order up to `vram_budget` and stream only the
      overflow through reusable per-layout ping-pong GPU slots via :func:`stream`
      and :func:`use`.
    - `load(vram_budget=None)` pins every weight onto `device` with zero
      per-block forward overhead (100% CUDA/HIP Graph safe).
    - `unload()` frees all GPU weight buffers and restores `meta` placeholders
      while keeping registered records warm in `HostStore` RAM.
    - Each `ModelLoader` owns one `nn.Module` instance; for single-process
      multi-GPU execution, create one `ModelLoader` per GPU replica sharing one
      :class:`HostStore`.
    """

    def __init__(
        self,
        model: nn.Module,
        weights: WeightMapping,
        *,
        host: HostStore,
        device: torch.device | str = "cuda",
        offload: Sequence[nn.Module] = (),
        tickets: TicketRing | None = None,
        slab_paths: Sequence[str] = (),
        slab_groups: Mapping[Hashable, Sequence[Mapping[str, SlabFieldSource | str]]] | None = None,
        slab_scratch_slots: int = 0,
    ) -> None:
        self.model = _unwrap_module(model)
        self.host = host
        self.device = resolve_device(device)
        self.tickets = resolve_ticket_ring(host, self.device, tickets)
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._copy_stream_obj: Any = torch.cuda.Stream(device=self.device)
        else:
            self._copy_stream_obj = None

        self._resident_unit: _Unit | None = None
        self._offload_units: list[_Unit] = []
        self._known_model_mods: frozenset[int] = frozenset()
        self._known_params: set[str] = set()
        self._param_aliases: dict[str, str] = {}

        self._resident_slots: dict[int, tuple[_Unit, _Slot]] = {}
        self._slots_by_layout: dict[tuple[object, ...], list[_Slot]] = {}
        self._streamed_by_mod_id: dict[int, _Unit] = {}
        self._pinned_count = 0

        self._adapter_plan = AdapterPlan(epoch=0, per_param={})
        self._dirty_resident_params: set[str] = set()
        self._loaded = False
        self._vram_budget: int | None = None
        self._streaming_slots_per_layout = _DEFAULT_STREAMING_SLOTS_PER_LAYOUT
        self._slot_lock = threading.Lock()
        self._active_stream_depth = 0
        self._stream_seq = 0
        self._stats: dict[str, int] = {"hits": 0, "misses": 0, "prefetches": 0, "evictions": 0}

        self._slabs = _SlabManager(
            host=self.host,
            device=self.device,
            tickets=self.tickets,
            weights=weights,
            slab_paths=slab_paths,
            slab_groups=slab_groups,
            scratch_slots=slab_scratch_slots,
        )
        self._bind_model(weights, offload, excluded_keys=self._slabs.excluded_keys)

    def _bind_model(
        self,
        weights: WeightMapping,
        offload: Sequence[nn.Module],
        *,
        excluded_keys: frozenset[str] = frozenset(),
    ) -> None:
        named_mods = list(_iter_unwrapped_modules(self.model))
        mod_to_path = {id(mod): path for path, mod in named_mods}
        self._known_model_mods = frozenset(mod_to_path)
        expanded, owner_map = _expand_offload(offload, mod_to_path)

        attrs: list[tuple[nn.Module, str, bool, str, int, torch.Tensor]] = []
        by_tid: dict[int, list[tuple[nn.Module, str, bool, str, int]]] = {}
        for mod_path, mod in named_mods:
            owner = owner_map.get(id(mod), -1)
            for is_param, mapping in ((True, mod._parameters), (False, mod._buffers)):
                for leaf, tensor in mapping.items():
                    if tensor is None:
                        continue
                    full_name = f"{mod_path}.{leaf}" if mod_path else leaf
                    attrs.append((mod, leaf, is_param, full_name, owner, tensor))
                    by_tid.setdefault(id(tensor), []).append((mod, leaf, is_param, full_name, owner))

        resident_weights: list[_BoundWeight] = []
        block_weights: list[list[_BoundWeight]] = [[] for _ in expanded]
        consumed: set[tuple[int, str, bool]] = set()

        for mod, leaf, is_param, full_name, owner, tensor in attrs:
            ref_key = (id(mod), leaf, is_param)
            if ref_key in consumed or full_name in excluded_keys or full_name not in weights:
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
            self._known_params.add(full_name)
            prefix = "" if owner < 0 else expanded[owner][1] + "."
            rel_name = full_name.removeprefix(prefix) if prefix else full_name
            bound = _bind_weight(
                self.host,
                full_name=full_name,
                rel_name=rel_name,
                targets=targets,
                cur_tensor=tensor,
                src=src,
            )
            (resident_weights if owner < 0 else block_weights[owner]).append(bound)

        next_uid = 0
        if resident_weights:
            self._resident_unit = self._make_unit(next_uid, self.model, resident_weights)
            next_uid += 1
        for (blk, _), wlist in zip(expanded, block_weights, strict=True):
            if wlist:
                self._offload_units.append(self._make_unit(next_uid, blk, wlist))
                next_uid += 1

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

    def _dense_total_bytes(self) -> int:
        return self.resident_bytes + sum(u.gpu_bytes for u in self._offload_units)

    def _dense_vram_for(self, pinned_count: int, slots_per_layout: int) -> int:
        return (
            self.resident_bytes
            + sum(u.gpu_bytes for u in self._offload_units[:pinned_count])
            + _streaming_bytes(self._offload_units[pinned_count:], slots_per_layout)
        )

    @property
    def total_bytes(self) -> int:
        return self._dense_total_bytes() + self._slabs.full_vram_bytes

    @property
    def min_vram_bytes(self) -> int:
        return self._dense_vram_for(0, _DEFAULT_STREAMING_SLOTS_PER_LAYOUT) + self._slabs.min_vram_bytes

    @property
    def dense_vram_bytes(self) -> int:
        if not self._loaded:
            return 0
        return self._dense_vram_for(self._pinned_count, self._streaming_slots_per_layout)

    @property
    def slab_vram_bytes(self) -> int:
        return 0 if not self._loaded else self._slabs.vram_bytes

    @property
    def vram_bytes(self) -> int:
        return self.dense_vram_bytes + self.slab_vram_bytes

    @property
    def slab_pools(self) -> tuple[SlabPool, ...]:
        """Auto-created :class:`SlabPool` instances owned by this loader."""
        return self._slabs.pools

    def slab_pool(self, group_id: Hashable) -> SlabPool:
        """Return the :class:`SlabPool` owning `group_id`."""
        return self._slabs.group_to_pool[group_id]

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_all_resident(self) -> bool:
        return self._loaded and not self._streamed_by_mod_id

    @property
    def vram_budget(self) -> int | None:
        return self._vram_budget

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
        return frozenset(self._known_params)

    # --- Device, stream, and slot helpers -----------------------------------

    def _device_ctx(self) -> contextlib.AbstractContextManager[Any]:
        return (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )

    def _copy_stream(self) -> int:
        return int(self._copy_stream_obj.cuda_stream) if self._copy_stream_obj is not None else 2

    def _compute_stream(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def _sync_compute_stream(self) -> None:
        if self.device.type == "cuda":
            with self._device_ctx():
                torch.cuda.current_stream(self.device).synchronize()

    def _require_idle(self, op: str) -> None:
        with self._slot_lock:
            active = self._active_stream_depth > 0 or any(
                s.in_use for pool in self._slots_by_layout.values() for s in pool
            )
        if active:
            raise RuntimeError(f"Cannot call ModelLoader.{op}() while a streamed block is active.")
        self._slabs.require_idle(op)

    def _choose_pinned_count(self, vram_budget: int | None, slots_per_layout: int) -> int:
        n = len(self._offload_units)
        if n == 0 or vram_budget is None or vram_budget >= self._dense_total_bytes():
            return n
        if vram_budget == 0:
            return 0
        pinned_bytes = self.resident_bytes + sum(u.gpu_bytes for u in self._offload_units)
        for k in range(n, -1, -1):
            if k < n:
                pinned_bytes -= self._offload_units[k].gpu_bytes
            if (
                pinned_bytes + _streaming_bytes(self._offload_units[k:], slots_per_layout)
                <= vram_budget
            ):
                return k
        return 0

    def _plan_budget_split(
        self, total_budget: int | None, slots_per_layout: int
    ) -> tuple[int, int | None]:
        """Split one `total_budget` dense-first into `(dense_pinned_count, slab_pool_budget)`."""
        if not self._slabs.has_pools:
            return self._choose_pinned_count(total_budget, slots_per_layout), None
        if total_budget is None:
            return len(self._offload_units), None
        if total_budget == 0:
            return 0, 0
        dense_min = self._dense_vram_for(0, slots_per_layout)
        pools_min = self._slabs.min_vram_bytes
        if total_budget < dense_min + pools_min:
            raise ValueError(
                f"vram_budget={total_budget} is below min_vram_bytes={dense_min + pools_min} "
                "(pass vram_budget=0 for minimum streaming / 0-VRAM mode)."
            )
        dense_k = self._choose_pinned_count(total_budget - pools_min, slots_per_layout)
        dense_used = self._dense_vram_for(dense_k, slots_per_layout)
        return dense_k, max(pools_min, total_budget - dense_used)

    def _apply_weight_post_copy(
        self,
        w: _BoundWeight,
        idx: int,
        slot: _Slot,
        plan: AdapterPlan,
        stream: int,
    ) -> None:
        active = slot.active_tensors[idx]
        if w.quantized is not None:
            raw_map = dict(zip(w.quantized.slot_names, slot.raw_by_weight[idx], strict=True))
            transcode_staged_on_stream(
                w.quantized, raw_map, active, host=self.host, tickets=self.tickets, stream=stream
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
    ) -> None:
        eff_plan = self._adapter_plan if plan is None else plan
        stream_ctx: contextlib.AbstractContextManager[Any] = (
            torch.cuda.stream(self._copy_stream_obj)
            if self._copy_stream_obj is not None and stream == int(self._copy_stream_obj.cuda_stream)
            else contextlib.nullcontext()
        )
        with torch.inference_mode(False), self._device_ctx(), stream_ctx:
            for idx, w in enumerate(unit.weights):
                self._apply_weight_post_copy(w, idx, slot, eff_plan, stream)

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
        with self._device_ctx():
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

            ticket = self.host.transfer_batch(
                wids, ptrs, stream=stream, tickets=self.tickets, cache_in_ram=cache_in_ram
            )
            if ticket != 0:
                self.tickets.sync_host(ticket)
            for unit, slot in allocated:
                self._run_post_copy_ops(unit, slot, stream, plan=plan)
                self._install_slot(unit, slot)
                self._resident_slots[unit.unit_id] = (unit, slot)
            self._sync_compute_stream()

    def _setup_overflow_slots(self, overflow: Sequence[_Unit], slots_per_layout: int) -> None:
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
                count = min(slots_per_layout, len(grp))
                self._slots_by_layout[key] = [
                    _allocate_slot(grp[0], self.device) for _ in range(count)
                ]

    def _quiesce_gpu(self) -> None:
        # Sync compute_stream, copy_stream, and tickets: all-resident forwards stamp
        # zero tickets, and failed copy-stream staging may leave unstamped work.
        with self._device_ctx():
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
                if self._copy_stream_obj is not None:
                    self._copy_stream_obj.synchronize()
            self.tickets.sync_all()
        self._slots_by_layout.clear()

    def _cleanup_gpu_state(self) -> None:
        self._quiesce_gpu()
        self._resident_slots.clear()
        self._streamed_by_mod_id.clear()
        self._dirty_resident_params.clear()
        self._pinned_count = 0
        if self._resident_unit is not None:
            _restore_unit_meta(self._resident_unit)
        for unit in self._offload_units:
            _restore_unit_meta(unit)
        self._loaded = False

    # --- Public lifecycle API -----------------------------------------------

    def load(
        self,
        *,
        vram_budget: int | None = None,
        adapters: Sequence[Adapter] | None = None,
        strengths: Sequence[AdapterStrength] | None = None,
        cache_in_ram: bool = True,
        streaming_slots_per_layout: int = _DEFAULT_STREAMING_SLOTS_PER_LAYOUT,
    ) -> None:
        """Load bound weights onto `self.device` according to `vram_budget`."""
        budget = _validate_vram_budget(vram_budget)
        if streaming_slots_per_layout < 1:
            raise ValueError("streaming_slots_per_layout must be >= 1.")
        if adapters is None and strengths is not None:
            raise ValueError("strengths requires adapters to be provided.")
        self._require_idle("load")

        target_plan = (
            self._adapter_plan
            if adapters is None
            else build_adapter_plan(
                adapters,
                strengths,
                known_params=frozenset(self._known_params),
                aliases=self._param_aliases,
            )
        )
        k, pool_budget = self._plan_budget_split(budget, streaming_slots_per_layout)
        if self._loaded:
            self._slabs.unload_all()
            self._cleanup_gpu_state()

        overflow = self._offload_units[k:]
        to_load = (
            [self._resident_unit] if self._resident_unit is not None else []
        ) + self._offload_units[:k]

        try:
            for unit in overflow:
                for w in unit.weights:
                    if w.quantized is not None:
                        validate_cpu_slots_if_required(self.host, w.quantized)
            if to_load:
                self._load_resident_units(to_load, plan=target_plan, cache_in_ram=cache_in_ram)
            elif overflow:
                self._sync_compute_stream()
            self._setup_overflow_slots(overflow, streaming_slots_per_layout)
            self._slabs.load_all(pool_budget)
        except BaseException:
            self._slabs.unload_all()
            self._cleanup_gpu_state()
            raise

        self._adapter_plan = target_plan
        self._dirty_resident_params.clear()
        self._pinned_count = k
        self._streamed_by_mod_id = {id(u.module): u for u in overflow}
        self._streaming_slots_per_layout = streaming_slots_per_layout
        self._vram_budget = budget
        self._loaded = True

    def set_vram_budget(self, vram_budget: int | None, *, cache_in_ram: bool = True) -> None:
        """Adjust VRAM budget at a step boundary, keeping already-pinned dense blocks intact."""
        budget = _validate_vram_budget(vram_budget)
        self._require_idle("set_vram_budget")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() first.")

        old_k = self._pinned_count
        new_k, pool_budget = self._plan_budget_split(budget, self._streaming_slots_per_layout)
        if new_k == old_k:
            try:
                self._slabs.resize_if_needed(pool_budget)
            except BaseException:
                self._slabs.unload_all()
                self._cleanup_gpu_state()
                raise
            self._vram_budget = budget
            return

        # Pre-allocate newly pinned slots before mutating live dense state when no slabs need unloading.
        prealloc: dict[int, _Slot] = {}
        if not self._slabs.has_pools and new_k > old_k:
            with self._device_ctx():
                for unit in self._offload_units[old_k:new_k]:
                    prealloc[unit.unit_id] = _allocate_slot(unit, self.device)

        new_overflow = self._offload_units[new_k:]
        try:
            if self._slabs.has_pools:
                self._slabs.unload_all()
                if new_k > old_k:
                    with self._device_ctx():
                        for unit in self._offload_units[old_k:new_k]:
                            prealloc[unit.unit_id] = _allocate_slot(unit, self.device)
            self._quiesce_gpu()
            if new_k < old_k:
                for unit in self._offload_units[new_k:old_k]:
                    self._resident_slots.pop(unit.unit_id, None)
            else:
                self._load_resident_units(
                    self._offload_units[old_k:new_k],
                    plan=self._adapter_plan,
                    preallocated=prealloc,
                    cache_in_ram=cache_in_ram,
                )
            self._setup_overflow_slots(new_overflow, self._streaming_slots_per_layout)
            self._slabs.load_all(pool_budget)
        except BaseException:
            self._slabs.unload_all()
            self._cleanup_gpu_state()
            raise

        self._pinned_count = new_k
        self._streamed_by_mod_id = {id(u.module): u for u in new_overflow}
        self._vram_budget = budget

    def unload(self) -> None:
        """Free all GPU weight buffers, slab pools, and restore `meta` placeholders."""
        self._require_idle("unload")
        self._slabs.unload_all()
        if self._loaded:
            self._cleanup_gpu_state()

    @contextlib.contextmanager
    def slab_views(
        self, groups: Sequence[Hashable] | None = None
    ) -> Iterator[Mapping[Hashable, SlabViews]]:
        """Borrow CUDA/HIP Graph-safe :class:`SlabViews` keyed by group id across owned pools."""
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before slab_views().")
        with self._slabs.views(groups) as sv:
            yield sv

    @contextlib.contextmanager
    def slab_waves(
        self, group_id: Hashable, item_ids: Sequence[int] | torch.Tensor
    ) -> Iterator[Iterator[SlabWave]]:
        """Prefill scratch wave iterator for `group_id` on its owning :class:`SlabPool`."""
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before slab_waves().")
        with self._slabs.waves(group_id, item_ids) as ws:
            yield ws

    def promote(self, *, max_promotions: int = 8) -> int:
        """Step-boundary EWMA promotion across all owned :class:`SlabPool`s."""
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() first.")
        self._require_idle("promote")
        return self._slabs.promote(max_promotions=max_promotions)

    def rebalance(
        self,
        *,
        max_pages: int = 4,
        min_gain_ratio: float = 1.25,
        cross_pool_min_gain_ratio: float = 1.5,
        cross_pool_step_bytes: int | None = None,
        allow_cross_pool: bool = True,
    ) -> RebalanceResult:
        """Turn-pause intra-pool page flips (0 recapture) plus optional cross-pool budget shift."""
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() first.")
        self._require_idle("rebalance")
        try:
            return self._slabs.rebalance(
                max_pages=max_pages,
                min_gain_ratio=min_gain_ratio,
                cross_pool_min_gain_ratio=cross_pool_min_gain_ratio,
                cross_pool_step_bytes=cross_pool_step_bytes,
                allow_cross_pool=allow_cross_pool,
            )
        except BaseException:
            if any(not p.is_loaded for p in self._slabs.pools):
                self._slabs.unload_all()
                self._cleanup_gpu_state()
            raise

    def set_adapters(
        self,
        adapters: Sequence[Adapter] = (),
        strengths: Sequence[AdapterStrength] | None = None,
        *,
        cache_in_ram: bool = True,
    ) -> None:
        """Hot-swap active adapters across resident and streamed weights at a step boundary."""
        self._require_idle("set_adapters")
        old_affected = self._adapter_plan.affected_params
        new_plan = build_adapter_plan(
            adapters,
            strengths,
            known_params=frozenset(self._known_params),
            aliases=self._param_aliases,
        )
        if new_plan.epoch == self._adapter_plan.epoch and not self._dirty_resident_params:
            return
        if not self._loaded or not self._resident_slots:
            self._adapter_plan = new_plan
            self._dirty_resident_params.clear()
            return

        dirty_params = old_affected | new_plan.affected_params | self._dirty_resident_params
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

        # Mark touched params dirty before mutating so a mid-merge error recovers cleanly.
        self._dirty_resident_params.update(dirty_params)
        with self._device_ctx():
            stream = self._compute_stream()
            if wids:
                ticket = self.host.transfer_batch(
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

        self._adapter_plan = new_plan
        self._dirty_resident_params.clear()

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

    def _claim_slot_for_enter(self, unit: _Unit, key: tuple[int, int]) -> tuple[_Slot, bool, int]:
        """Atomically claim a cache hit or reserve an idle slot for staging."""
        with self._slot_lock:
            pool = self._slots_by_layout[unit.layout_key]
            hit = next((s for s in pool if not s.in_use and s.resident == key), None)
            if hit is not None:
                hit.in_use = True
                self._stream_seq += 1
                hit.last_use = self._stream_seq
                self._stats["hits"] += 1
                return hit, True, hit.ready_ticket
            chosen = _pick_idle_slot(pool)
            if chosen is None:
                raise RuntimeError(
                    f"No idle GPU streaming slot available for block {unit.unit_id}."
                )
            chosen.in_use = True
            prev_reader = chosen.reader_ticket
            self._stats["misses"] += 1
            if chosen.resident is not None:
                self._stats["evictions"] += 1
            chosen.resident = None
            chosen.ready_ticket = 0
            return chosen, False, prev_reader

    def _claim_slot_for_prefetch(
        self, unit: _Unit, key: tuple[int, int], *, protected: set[int]
    ) -> tuple[_Slot, int] | None:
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
            prev_reader = slot.reader_ticket
            if slot.resident is not None:
                self._stats["evictions"] += 1
            self._stats["prefetches"] += 1
            slot.resident = None
            slot.ready_ticket = 0
            protected.add(id(slot))
            return slot, prev_reader

    def _stage_slot(
        self,
        slot: _Slot,
        unit: _Unit,
        key: tuple[int, int],
        prev_reader: int,
        copy_s: int,
        comp_s: int | None,
        *,
        cache_in_ram: bool,
        mark_in_use: bool,
    ) -> None:
        # `slot` is already exclusively reserved (`in_use=True`, `resident=None`) by
        # `_claim_slot_*`. Order `copy_s` behind `prev_reader` first so a wait error
        # releases `in_use` without clobbering the live compute-stream `reader_ticket`.
        try:
            if prev_reader != 0:
                self.tickets.wait_on_stream(copy_s, prev_reader)
        except BaseException:
            with self._slot_lock:
                slot.in_use = False
            raise

        try:
            self.host.transfer_batch(
                unit.flat_weight_ids,
                slot.raw_ptrs,
                stream=copy_s,
                tickets=self.tickets,
                cache_in_ram=cache_in_ram,
            )
            self._run_post_copy_ops(unit, slot, copy_s)
            ready = self.tickets.stamp(copy_s)
            if comp_s is not None:
                self.tickets.wait_on_stream(comp_s, ready)
        except BaseException:
            drain = prev_reader
            with contextlib.suppress(Exception):
                drain = self.tickets.stamp(copy_s)
            with self._slot_lock:
                slot.reader_ticket = drain
                slot.ready_ticket = 0
                slot.resident = None
                slot.in_use = False
            raise
        with self._slot_lock:
            self._stream_seq += 1
            slot.ready_ticket = ready
            slot.last_use = self._stream_seq
            slot.resident = key
            slot.in_use = mark_in_use

    def _release_slot(self, slot: _Slot, comp_s: int) -> None:
        ticket = self.tickets.stamp(comp_s)
        with self._slot_lock:
            slot.reader_ticket = ticket
            slot.in_use = False

    def _prefetch_units(self, next_units: Sequence[_Unit], *, cache_in_ram: bool) -> None:
        if not next_units:
            return
        epoch = self._adapter_plan.epoch
        protected: set[int] = set()
        with self._device_ctx():
            copy_s = self._copy_stream()
            for next_unit in next_units:
                key = (next_unit.unit_id, epoch)
                claimed = self._claim_slot_for_prefetch(next_unit, key, protected=protected)
                if claimed is None:
                    continue
                slot, prev_reader = claimed
                self._stage_slot(
                    slot,
                    next_unit,
                    key,
                    prev_reader,
                    copy_s,
                    None,
                    cache_in_ram=cache_in_ram,
                    mark_in_use=False,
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

    @contextlib.contextmanager
    def _enter_module(
        self,
        module: nn.Module,
        *,
        prefetch: nn.Module | Sequence[nn.Module] | None = None,
        cache_in_ram: bool = True,
    ) -> Iterator[None]:
        prefetch_mods = _normalize_prefetch(prefetch)
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
        if self.is_all_resident:
            yield
            return

        unit = self._resolve_streamed_unit(module)
        prefetch_units = self._resolve_prefetch_units(
            prefetch_mods, skip_unit_id=None if unit is None else unit.unit_id
        )
        if unit is None:
            self._prefetch_units(prefetch_units, cache_in_ram=cache_in_ram)
            yield
            return

        key = (unit.unit_id, self._adapter_plan.epoch)
        with self._device_ctx():
            comp_s = self._compute_stream()
            copy_s = self._copy_stream()
            slot, is_hit, ticket = self._claim_slot_for_enter(unit, key)
            if is_hit:
                try:
                    self.tickets.wait_on_stream(comp_s, ticket)
                except BaseException:
                    with self._slot_lock:
                        slot.in_use = False
                    raise
            else:
                self._stage_slot(
                    slot,
                    unit,
                    key,
                    ticket,
                    copy_s,
                    comp_s,
                    cache_in_ram=cache_in_ram,
                    mark_in_use=True,
                )

            try:
                self._install_slot(unit, slot)
                self._prefetch_units(prefetch_units, cache_in_ram=cache_in_ram)
            except BaseException:
                self._release_slot(slot, comp_s)
                raise

        with self._slot_lock:
            self._active_stream_depth += 1
        try:
            yield
        finally:
            with self._slot_lock:
                self._active_stream_depth -= 1
            with self._device_ctx():
                self._release_slot(slot, self._compute_stream())

    def streamer_stats(self) -> dict[str, int]:
        with self._slot_lock:
            return dict(self._stats)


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
        return nxt[0] if len(nxt) > 0 else None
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
    with loader._enter_module(module, prefetch=prefetch_mods, cache_in_ram=cache_in_ram):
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
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    if loader.is_all_resident:
        yield from blocks
        return

    mod_list = list(blocks)
    last = len(mod_list) - 1
    for i, blk in enumerate(mod_list):
        prefetch_mod: nn.Module | None = mod_list[i + 1] if i < last else tail_prefetch
        with loader._enter_module(blk, prefetch=prefetch_mod, cache_in_ram=cache_in_ram):
            yield blk
