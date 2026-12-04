"""Module-first `ModelLoader` with hybrid residency, `vram_budget`, `unload`, and `stream`/`use`."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from . import _core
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
)

ModelWeightValue = WeightSource | QuantizedSpec
WeightMapping = Mapping[str, ModelWeightValue | None] | SafetensorsIndex

_DEFAULT_STREAMING_SLOTS_PER_LAYOUT = 2


@dataclass(frozen=True, slots=True)
class _ParamRef:
    parent: nn.Module
    leaf: str
    is_param: bool


@dataclass(slots=True)
class _BoundWeightSlot:
    full_name: str
    rel_name: str
    targets: tuple[_ParamRef, ...]
    shape: tuple[int, ...]
    dtype: torch.dtype
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    nbytes: int
    gpu_bytes: int
    weight_ids: tuple[int, ...]
    quantized: RegisteredQuantized | None = None
    is_meta: bool = False


@dataclass(slots=True)
class _UnitEntry:
    unit_id: int
    module: nn.Module
    layout_sig: int
    slots: tuple[_BoundWeightSlot, ...]
    flat_weight_ids: tuple[int, ...]
    nbytes: int
    gpu_bytes: int


@dataclass(slots=True)
class _AllocatedSlot:
    slot_id: int
    raw_tensors: tuple[torch.Tensor, ...]
    active_tensors: tuple[torch.Tensor, ...]
    raw_by_weight: tuple[dict[str, torch.Tensor] | None, ...]


@dataclass(frozen=True, slots=True)
class _DiscoveredAttr:
    parent: nn.Module
    leaf: str
    is_param: bool
    full_name: str
    owner: int
    tensor: torch.Tensor


def _unwrap_module(mod: nn.Module) -> nn.Module:
    """Unwrap `torch.compile` `OptimizedModule` wrappers to the underlying `nn.Module`."""
    cur = mod
    while True:
        orig = getattr(cur, "_orig_mod", None)
        if not isinstance(orig, nn.Module):
            return cur
        cur = orig


def _canonical_module_path(raw_path: str) -> str:
    if "_orig_mod" not in raw_path:
        return raw_path
    return ".".join(seg for seg in raw_path.split(".") if seg != "_orig_mod")


def _iter_unwrapped_named_modules(root: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Yield `(canonical_dotted_path, unwrapped_module)` skipping `OptimizedModule` wrappers."""
    seen: set[int] = set()
    for raw_path, mod in root.named_modules():
        if isinstance(getattr(mod, "_orig_mod", None), nn.Module):
            continue
        mid = id(mod)
        if mid in seen:
            continue
        seen.add(mid)
        yield _canonical_module_path(raw_path), mod


def _validate_vram_budget(vram_budget: int | None) -> int | None:
    if vram_budget is None:
        return None
    if isinstance(vram_budget, bool) or not isinstance(vram_budget, int):
        raise TypeError(f"vram_budget must be an int >= 0 or None; got {vram_budget!r}.")
    if vram_budget < 0:
        raise ValueError(f"vram_budget must be >= 0 or None; got {vram_budget}.")
    return vram_budget


def _set_slot_targets(targets: Sequence[_ParamRef], value: torch.Tensor) -> None:
    param_val: nn.Parameter | None = None
    for ref in targets:
        if ref.is_param:
            if param_val is None:
                param_val = (
                    value
                    if isinstance(value, nn.Parameter)
                    else nn.Parameter(value, requires_grad=False)
                )
            ref.parent._parameters[ref.leaf] = param_val
        else:
            ref.parent._buffers[ref.leaf] = value


def _restore_unit_meta(unit: _UnitEntry) -> None:
    with torch.inference_mode(False):
        for slot in unit.slots:
            placeholder = torch.empty(
                slot.placeholder_shape, dtype=slot.placeholder_dtype, device="meta"
            )
            _set_slot_targets(slot.targets, placeholder)


def _canonical_meta_repr(meta: Mapping[str, Any]) -> str:
    return ",".join(f"{k}={meta[k]!r}" for k in sorted(meta))


def _compute_layout_sig(slots: Sequence[_BoundWeightSlot]) -> int:
    h = hashlib.blake2b(digest_size=8)
    for s in slots:
        if s.quantized is None:
            q_tag = ""
        else:
            q = s.quantized
            wt = q.spec.wrapper_type
            at = q.resolved_active_type
            q_tag = (
                f"{wt.__module__}.{wt.__qualname__}:"
                f"{at.__module__}.{at.__qualname__}:"
                f"{q.slot_names}:{q.slot_shapes}:{q.slot_dtypes}:"
                f"{{{_canonical_meta_repr(q.spec.metadata)}}}"
            )
        h.update(f"{s.rel_name}:{s.shape}:{s.dtype}:{s.is_meta}:{q_tag};".encode())
    return int.from_bytes(h.digest(), "little")


def _source_meta(src: WeightSource) -> tuple[tuple[int, ...], torch.dtype, int]:
    if isinstance(src, FileSlice):
        return src.shape, src.dtype, src.nbytes
    return tuple(src.shape), src.dtype, src.nbytes


def _streaming_bytes_for_units(units: Sequence[_UnitEntry], slots_per_layout: int) -> int:
    by_sig: dict[int, list[_UnitEntry]] = {}
    for u in units:
        by_sig.setdefault(u.layout_sig, []).append(u)
    return sum(
        min(slots_per_layout, len(grp)) * grp[0].gpu_bytes for grp in by_sig.values()
    )


def _allocate_unit_slot(
    unit: _UnitEntry,
    slot_id: int,
    device: torch.device,
) -> _AllocatedSlot:
    raw_tensors: list[torch.Tensor] = []
    active_tensors: list[torch.Tensor] = []
    raw_by_weight: list[dict[str, torch.Tensor] | None] = []
    with torch.inference_mode(False):
        for b in unit.slots:
            if b.quantized is not None:
                raw_map, active = allocate_quantized_buffers(b.quantized, device)
                for name in b.quantized.slot_names:
                    raw_tensors.append(raw_map[name])
                active_tensors.append(active)
                raw_by_weight.append(raw_map)
            elif b.is_meta:
                meta_t = torch.empty(b.shape, dtype=b.dtype, device="meta")
                active_tensors.append(meta_t)
                raw_by_weight.append(None)
            else:
                t = torch.empty(b.shape, dtype=b.dtype, device=device)
                raw_tensors.append(t)
                active_tensors.append(t)
                raw_by_weight.append(None)
    return _AllocatedSlot(
        slot_id=slot_id,
        raw_tensors=tuple(raw_tensors),
        active_tensors=tuple(active_tensors),
        raw_by_weight=tuple(raw_by_weight),
    )


def _bind_weight_slot(
    host: HostStore,
    *,
    full_name: str,
    rel_name: str,
    targets: tuple[_ParamRef, ...],
    cur_tensor: torch.Tensor,
    src: ModelWeightValue | None,
) -> _BoundWeightSlot:
    placeholder_shape = tuple(cur_tensor.shape)
    placeholder_dtype = cur_tensor.dtype
    if src is None:
        return _BoundWeightSlot(
            full_name=full_name,
            rel_name=rel_name,
            targets=targets,
            shape=placeholder_shape,
            dtype=placeholder_dtype,
            placeholder_shape=placeholder_shape,
            placeholder_dtype=placeholder_dtype,
            nbytes=0,
            gpu_bytes=0,
            weight_ids=(),
            is_meta=True,
        )
    if isinstance(src, QuantizedSpec):
        reg = register_quantized(host, src)
        return _BoundWeightSlot(
            full_name=full_name,
            rel_name=rel_name,
            targets=targets,
            shape=placeholder_shape,
            dtype=torch.uint8,
            placeholder_shape=placeholder_shape,
            placeholder_dtype=placeholder_dtype,
            nbytes=reg.total_storage_bytes,
            gpu_bytes=reg.gpu_bytes,
            weight_ids=reg.slot_weight_ids,
            quantized=reg,
        )
    if isinstance(src, torch.Tensor) and hasattr(src, "as_storage") and hasattr(src, "capabilities"):
        reg = register_quantized_tensor(host, src)
        return _BoundWeightSlot(
            full_name=full_name,
            rel_name=rel_name,
            targets=targets,
            shape=tuple(src.shape),
            dtype=src.dtype,
            placeholder_shape=placeholder_shape,
            placeholder_dtype=placeholder_dtype,
            nbytes=reg.total_storage_bytes,
            gpu_bytes=reg.gpu_bytes,
            weight_ids=reg.slot_weight_ids,
            quantized=reg,
        )
    sh, dt, nb = _source_meta(src)
    wid = host.register_cached(src) if isinstance(src, FileSlice) else host.register(src)
    return _BoundWeightSlot(
        full_name=full_name,
        rel_name=rel_name,
        targets=targets,
        shape=sh,
        dtype=dt,
        placeholder_shape=placeholder_shape,
        placeholder_dtype=placeholder_dtype,
        nbytes=nb,
        gpu_bytes=nb,
        weight_ids=(wid,),
    )


def _expand_offload_blocks(
    offload: Sequence[nn.Module],
    mod_to_path: Mapping[int, str],
) -> tuple[list[tuple[nn.Module, str]], dict[int, int]]:
    """Expand `offload` containers into ordered block modules and map every submodule to its owner."""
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
        children: Iterable[nn.Module] = raw if isinstance(raw, nn.ModuleList) else (raw,)
        for child in children:
            blk = _unwrap_module(child)
            blk_path = mod_to_path.get(id(blk))
            if blk_path is None:
                raise ValueError(
                    f"Offload block {type(blk).__name__} is not a registered submodule of model."
                )
            blk_idx = len(expanded)
            for _, sub in _iter_unwrapped_named_modules(blk):
                sid = id(sub)
                prev = owner_map.get(sid)
                if prev is not None:
                    prev_path = expanded[prev][1]
                    raise ValueError(
                        f"Overlapping offload subtrees: {blk_path!r} overlaps with {prev_path!r}."
                    )
                owner_map[sid] = blk_idx
            expanded.append((blk, blk_path))
    return expanded, owner_map


def _collect_discovered_attrs(
    named_mods: Sequence[tuple[str, nn.Module]],
    owner_map: Mapping[int, int],
) -> tuple[list[_DiscoveredAttr], dict[int, list[_DiscoveredAttr]]]:
    discovered: list[_DiscoveredAttr] = []
    by_tensor_id: dict[int, list[_DiscoveredAttr]] = {}
    for mod_path, mod in named_mods:
        owner = owner_map.get(id(mod), -1)
        for is_param, mapping in ((True, mod._parameters), (False, mod._buffers)):
            for leaf, tensor in mapping.items():
                if tensor is None:
                    continue
                full_name = f"{mod_path}.{leaf}" if mod_path else leaf
                attr = _DiscoveredAttr(mod, leaf, is_param, full_name, owner, tensor)
                discovered.append(attr)
                by_tensor_id.setdefault(id(tensor), []).append(attr)
    return discovered, by_tensor_id


def _relative_name(full_name: str, block_prefix: str) -> str:
    if not block_prefix:
        return full_name
    prefix_dot = block_prefix + "."
    if full_name.startswith(prefix_dot):
        return full_name[len(prefix_dot) :]
    return full_name


class ModelLoader:
    """Module-first weight loader with hybrid VRAM residency, `vram_budget`, and `unload()`.

    Walks `model.named_modules()` once at construction time to bind only keys
    present in `weights` (plus `{key: None}` for adapter-materialized `meta`
    slots) with zero hidden `nn.Module` hooks or `ContextVar` state:

    - Parameters/buffers outside `offload` stay permanently resident in
      `ResidentStore` while loaded.
    - Elements of offloaded `nn.ModuleList`s (or standalone offloaded modules)
      pin in order up to `vram_budget` and stream only the overflow through
      `BlockStreamer` via :func:`stream` and :func:`use`.
    - `load(vram_budget=None)` pins every weight onto `device` with zero
      per-block forward overhead (100% CUDA/HIP Graph safe).
    - `unload()` frees all GPU weight buffers and restores `meta` placeholders
      while keeping registered records warm in `HostStore` RAM.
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
    ) -> None:
        self.model = _unwrap_module(model)
        self.host = host
        self.device = resolve_device(device)
        self.tickets = resolve_ticket_ring(host, self.device, tickets)

        self._resident = _core.ResidentStore(host._raw, self.tickets._raw)
        self._streamer = _core.BlockStreamer(host._raw, self.tickets._raw)
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._copy_stream_obj: Any = torch.cuda.Stream(device=self.device)
        else:
            self._copy_stream_obj = None

        self._resident_unit: _UnitEntry | None = None
        self._offload_units: list[_UnitEntry] = []
        self._units_by_id: dict[int, _UnitEntry] = {}
        self._known_model_mods: frozenset[int] = frozenset()
        self._known_params: set[str] = set()

        self._resident_slots: dict[int, _AllocatedSlot] = {}
        self._slots_by_id: dict[int, _AllocatedSlot] = {}
        self._pinned_unit_ids: set[int] = set()
        self._streamed_by_mod_id: dict[int, _UnitEntry] = {}

        self._adapter_plan: AdapterPlan = AdapterPlan(epoch=0, per_param={})
        self._dirty_resident_params: set[str] = set()
        self._loaded = False
        self._all_resident = False
        self._vram_budget: int | None = None
        self._streaming_slots_per_layout = _DEFAULT_STREAMING_SLOTS_PER_LAYOUT
        self._active_stream_depth = 0
        self._next_unit_id = 0
        self._next_slot_id = 0

        self._bind_model(weights, offload)

    def _bind_model(self, weights: WeightMapping, offload: Sequence[nn.Module]) -> None:
        named_mods = list(_iter_unwrapped_named_modules(self.model))
        mod_to_path = {id(mod): mod_path for mod_path, mod in named_mods}
        self._known_model_mods = frozenset(mod_to_path.keys())

        expanded_blocks, owner_map = _expand_offload_blocks(offload, mod_to_path)
        discovered, by_tensor_id = _collect_discovered_attrs(named_mods, owner_map)

        resident_slots: list[_BoundWeightSlot] = []
        block_slots: list[list[_BoundWeightSlot]] = [[] for _ in expanded_blocks]
        consumed_aliases: set[tuple[int, str, bool]] = set()

        for attr in discovered:
            key_ref = (id(attr.parent), attr.leaf, attr.is_param)
            if key_ref in consumed_aliases or attr.full_name not in weights:
                continue

            targets = self._collect_slot_targets(
                attr, key_ref, by_tensor_id[id(attr.tensor)], weights, consumed_aliases
            )
            self._known_params.add(attr.full_name)
            prefix = "" if attr.owner < 0 else expanded_blocks[attr.owner][1]
            bound = _bind_weight_slot(
                self.host,
                full_name=attr.full_name,
                rel_name=_relative_name(attr.full_name, prefix),
                targets=targets,
                cur_tensor=attr.tensor,
                src=weights[attr.full_name],
            )
            if attr.owner < 0:
                resident_slots.append(bound)
            else:
                block_slots[attr.owner].append(bound)

        if resident_slots:
            self._resident_unit = self._make_unit(
                module=self.model,
                slots=resident_slots,
                register_in_streamer=False,
            )

        for (blk, _blk_path), slots in zip(expanded_blocks, block_slots, strict=True):
            if not slots:
                continue
            unit = self._make_unit(
                module=blk,
                slots=slots,
                register_in_streamer=True,
            )
            self._offload_units.append(unit)

    @staticmethod
    def _collect_slot_targets(
        attr: _DiscoveredAttr,
        key_ref: tuple[int, str, bool],
        siblings: Sequence[_DiscoveredAttr],
        weights: WeightMapping,
        consumed_aliases: set[tuple[int, str, bool]],
    ) -> tuple[_ParamRef, ...]:
        targets: list[_ParamRef] = [_ParamRef(attr.parent, attr.leaf, attr.is_param)]
        for sibling in siblings:
            sib_ref = (id(sibling.parent), sibling.leaf, sibling.is_param)
            if sib_ref == key_ref or sibling.full_name in weights:
                continue
            if sibling.owner != attr.owner:
                raise ValueError(
                    f"Tied parameter/buffer {attr.full_name!r} and {sibling.full_name!r} "
                    "cannot cross an offload boundary."
                )
            targets.append(_ParamRef(sibling.parent, sibling.leaf, sibling.is_param))
            consumed_aliases.add(sib_ref)
        return tuple(targets)

    def _make_unit(
        self,
        *,
        module: nn.Module,
        slots: Sequence[_BoundWeightSlot],
        register_in_streamer: bool,
    ) -> _UnitEntry:
        uid = self._next_unit_id
        self._next_unit_id += 1
        flat_wids: list[int] = []
        nbytes = 0
        gpu_bytes = 0
        for s in slots:
            flat_wids.extend(s.weight_ids)
            nbytes += s.nbytes
            gpu_bytes += s.gpu_bytes
        sig = _compute_layout_sig(slots)
        entry = _UnitEntry(
            unit_id=uid,
            module=module,
            layout_sig=sig,
            slots=tuple(slots),
            flat_weight_ids=tuple(flat_wids),
            nbytes=nbytes,
            gpu_bytes=gpu_bytes,
        )
        self._units_by_id[uid] = entry
        if register_in_streamer:
            self._streamer.register_unit(uid, sig, flat_wids, nbytes)
        return entry

    # --- Pre-load sizing and status properties ------------------------------

    @property
    def resident_bytes(self) -> int:
        """GPU bytes required for always-resident (non-offloaded) bound weights."""
        return 0 if self._resident_unit is None else self._resident_unit.gpu_bytes

    @property
    def total_bytes(self) -> int:
        """GPU bytes required if every bound weight is loaded resident."""
        return self.resident_bytes + sum(u.gpu_bytes for u in self._offload_units)

    @property
    def min_vram_bytes(self) -> int:
        """Minimum GPU bytes needed to run with all offloaded blocks streamed."""
        return self.resident_bytes + _streaming_bytes_for_units(
            self._offload_units, _DEFAULT_STREAMING_SLOTS_PER_LAYOUT
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_all_resident(self) -> bool:
        return self._loaded and self._all_resident

    @property
    def vram_budget(self) -> int | None:
        return self._vram_budget

    @property
    def pinned_block_count(self) -> int:
        return len(self._pinned_unit_ids)

    @property
    def streamed_block_count(self) -> int:
        return len(self._streamed_by_mod_id)

    @property
    def adapter_epoch(self) -> int:
        return self._adapter_plan.epoch

    @property
    def bound_names(self) -> frozenset[str]:
        return frozenset(self._known_params)

    # --- Device and stream helpers ------------------------------------------

    def _device_ctx(self) -> contextlib.AbstractContextManager[Any]:
        if self.device.type == "cuda":
            return torch.cuda.device(self.device)
        return contextlib.nullcontext()

    def _copy_stream_handle(self) -> int:
        if self._copy_stream_obj is not None:
            return int(self._copy_stream_obj.cuda_stream)
        return 2

    def _compute_stream_handle(self) -> int:
        if self.device.type == "cuda":
            return current_stream_handle(self.device)
        return 1

    def _require_idle_step_boundary(self, op: str) -> None:
        if self._active_stream_depth > 0:
            raise RuntimeError(
                f"Cannot call ModelLoader.{op}() while a streamed block is active."
            )

    def _choose_pinned_count(self, vram_budget: int | None, slots_per_layout: int) -> int:
        n = len(self._offload_units)
        if n == 0 or vram_budget is None or vram_budget >= self.total_bytes:
            return n
        if vram_budget == 0:
            return 0
        base = self.resident_bytes
        prefix_bytes = [0] * (n + 1)
        for i, u in enumerate(self._offload_units):
            prefix_bytes[i + 1] = prefix_bytes[i] + u.gpu_bytes
        for k in range(n, -1, -1):
            overflow = self._offload_units[k:]
            needed = base + prefix_bytes[k] + _streaming_bytes_for_units(overflow, slots_per_layout)
            if needed <= vram_budget:
                return k
        return 0

    def _sync_compute_stream(self) -> None:
        if self.device.type == "cuda":
            with self._device_ctx():
                torch.cuda.current_stream(self.device).synchronize()

    def _apply_slot_post_copy(
        self,
        slot: _BoundWeightSlot,
        idx: int,
        alloc: _AllocatedSlot,
        plan: AdapterPlan,
        stream: int,
    ) -> None:
        active = alloc.active_tensors[idx]
        raw_map = alloc.raw_by_weight[idx]
        if slot.quantized is not None and raw_map is not None:
            transcode_staged_on_stream(
                slot.quantized,
                raw_map,
                active,
                host=self.host,
                tickets=self.tickets,
                stream=stream,
            )
        terms = plan.per_param.get(slot.full_name)
        if terms:
            target = (
                torch.empty(slot.shape, dtype=slot.dtype, device="meta")
                if slot.is_meta
                else active
            )
            merged = apply_terms_in_place(
                target,
                terms,
                is_meta_target=slot.is_meta,
                host=self.host,
                tickets=self.tickets,
                stream=stream,
                device=self.device,
            )
            if merged is not active:
                new_list = list(alloc.active_tensors)
                new_list[idx] = merged
                alloc.active_tensors = tuple(new_list)
        elif slot.is_meta and active.device.type != "meta":
            new_list = list(alloc.active_tensors)
            new_list[idx] = torch.empty(slot.shape, dtype=slot.dtype, device="meta")
            alloc.active_tensors = tuple(new_list)

    def _run_post_copy_ops(
        self,
        unit: _UnitEntry,
        alloc: _AllocatedSlot,
        stream: int,
        *,
        plan: AdapterPlan | None = None,
    ) -> None:
        eff_plan = self._adapter_plan if plan is None else plan
        stream_ctx: contextlib.AbstractContextManager[Any] = (
            torch.cuda.stream(self._copy_stream_obj)
            if self._copy_stream_obj is not None
            and stream == int(self._copy_stream_obj.cuda_stream)
            else contextlib.nullcontext()
        )
        with self._device_ctx(), stream_ctx:
            for idx, b in enumerate(unit.slots):
                self._apply_slot_post_copy(b, idx, alloc, eff_plan, stream)

    def _install_slot_onto_unit(self, unit: _UnitEntry, alloc: _AllocatedSlot) -> None:
        for b, tensor in zip(unit.slots, alloc.active_tensors, strict=True):
            _set_slot_targets(b.targets, tensor)

    def _load_resident_units(
        self,
        units: Sequence[_UnitEntry],
        *,
        plan: AdapterPlan,
        preallocated: Mapping[int, _AllocatedSlot] | None = None,
        cache_in_ram: bool,
    ) -> None:
        if not units:
            return
        with self._device_ctx():
            stream = self._compute_stream_handle()
            items: list[tuple[int, int]] = []
            allocated: list[tuple[_UnitEntry, _AllocatedSlot]] = []
            for unit in units:
                alloc = (
                    preallocated[unit.unit_id]
                    if preallocated is not None and unit.unit_id in preallocated
                    else self._alloc_unit_slot(unit)
                )
                allocated.append((unit, alloc))
                for wid, t in zip(unit.flat_weight_ids, alloc.raw_tensors, strict=True):
                    items.append((wid, int(t.data_ptr())))

            ticket = self._resident.load_async(items, stream, cache_in_ram)
            if ticket != 0:
                self._resident.sync_ticket(ticket)
            for unit, alloc in allocated:
                self._run_post_copy_ops(unit, alloc, stream, plan=plan)
                self._install_slot_onto_unit(unit, alloc)
                self._resident_slots[unit.unit_id] = alloc
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()

    def _alloc_unit_slot(self, unit: _UnitEntry) -> _AllocatedSlot:
        sid = self._next_slot_id
        self._next_slot_id += 1
        return _allocate_unit_slot(unit, sid, self.device)

    def _allocate_streaming_slots(
        self,
        overflow_units: Sequence[_UnitEntry],
        slots_per_layout: int,
    ) -> None:
        self._streamer.reset_slots()
        self._slots_by_id.clear()
        if not overflow_units:
            return
        by_layout: dict[int, list[_UnitEntry]] = {}
        for unit in overflow_units:
            by_layout.setdefault(unit.layout_sig, []).append(unit)
        with self._device_ctx():
            for sig, units in by_layout.items():
                exemplar = units[0]
                count = min(slots_per_layout, len(units))
                for _ in range(count):
                    alloc = self._alloc_unit_slot(exemplar)
                    self._slots_by_id[alloc.slot_id] = alloc
                    self._streamer.register_slot(
                        alloc.slot_id,
                        sig,
                        [int(t.data_ptr()) for t in alloc.raw_tensors],
                        exemplar.nbytes,
                    )

    def _cleanup_gpu_state(self) -> None:
        # Synchronize compute_stream in addition to tickets: all-resident forward
        # passes stamp zero tickets, so compute kernels may still read resident slots.
        self._sync_compute_stream()
        self.tickets.sync_all()
        self._streamer.reset_slots()
        self._slots_by_id.clear()
        self._resident_slots.clear()
        self._pinned_unit_ids.clear()
        self._streamed_by_mod_id.clear()
        self._dirty_resident_params.clear()
        if self._resident_unit is not None:
            _restore_unit_meta(self._resident_unit)
        for unit in self._offload_units:
            _restore_unit_meta(unit)
        self._loaded = False
        self._all_resident = False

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
        """Load bound weights onto `self.device` according to `vram_budget`.

        - `vram_budget=None`: all bound weights resident (zero forward overhead,
          CUDA/HIP Graph safe).
        - `vram_budget=<bytes>`: always-resident weights + first `K` offloaded
          blocks pinned in `ResidentStore`; overflow blocks stream through
          `BlockStreamer` (`0` = stream all offloaded blocks).
        """
        budget = _validate_vram_budget(vram_budget)
        if streaming_slots_per_layout < 1:
            raise ValueError("streaming_slots_per_layout must be >= 1.")
        if adapters is None and strengths is not None:
            raise ValueError("strengths requires adapters to be provided.")
        self._require_idle_step_boundary("load")

        target_plan = (
            self._adapter_plan
            if adapters is None
            else build_adapter_plan(
                adapters, strengths, known_params=frozenset(self._known_params)
            )
        )

        if self._loaded:
            self._cleanup_gpu_state()

        k = self._choose_pinned_count(budget, streaming_slots_per_layout)
        pinned = self._offload_units[:k]
        overflow = self._offload_units[k:]
        to_load: list[_UnitEntry] = []
        if self._resident_unit is not None:
            to_load.append(self._resident_unit)
        to_load.extend(pinned)

        try:
            if to_load:
                self._load_resident_units(to_load, plan=target_plan, cache_in_ram=cache_in_ram)
            elif overflow:
                # Ensure compute_stream is idle before copy_stream writes recycled allocator blocks.
                self._sync_compute_stream()
            for unit in overflow:
                _restore_unit_meta(unit)
            self._allocate_streaming_slots(overflow, streaming_slots_per_layout)
        except BaseException:
            self._cleanup_gpu_state()
            raise

        self._adapter_plan = target_plan
        self._dirty_resident_params.clear()
        self._pinned_unit_ids = {u.unit_id for u in pinned}
        self._streamed_by_mod_id = {id(u.module): u for u in overflow}
        self._streaming_slots_per_layout = streaming_slots_per_layout
        self._vram_budget = budget
        self._all_resident = len(overflow) == 0
        self._loaded = True

    def set_vram_budget(
        self,
        vram_budget: int | None,
        *,
        cache_in_ram: bool = True,
    ) -> None:
        """Adjust VRAM budget at a step boundary, keeping already-pinned blocks intact."""
        budget = _validate_vram_budget(vram_budget)
        self._require_idle_step_boundary("set_vram_budget")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() first.")

        old_k = len(self._pinned_unit_ids)
        new_k = self._choose_pinned_count(budget, self._streaming_slots_per_layout)
        if new_k == old_k:
            self._vram_budget = budget
            return

        new_pinned = self._offload_units[:new_k]
        new_overflow = self._offload_units[new_k:]

        # Pre-allocate newly pinned blocks before modifying live state so OOM leaves
        # the current loaded configuration intact.
        prealloc: dict[int, _AllocatedSlot] = {}
        if new_k > old_k:
            with self._device_ctx():
                for unit in self._offload_units[old_k:new_k]:
                    prealloc[unit.unit_id] = self._alloc_unit_slot(unit)

        try:
            # Quiesce compute_stream before releasing resident weights or reusing allocator
            # memory for copy_stream streaming slots.
            self._sync_compute_stream()
            self.tickets.sync_all()
            self._streamer.reset_slots()
            self._slots_by_id.clear()

            if new_k < old_k:
                for unit in self._offload_units[new_k:old_k]:
                    self._resident_slots.pop(unit.unit_id, None)
                    _restore_unit_meta(unit)
            else:
                self._load_resident_units(
                    self._offload_units[old_k:new_k],
                    plan=self._adapter_plan,
                    preallocated=prealloc,
                    cache_in_ram=cache_in_ram,
                )

            for unit in new_overflow:
                _restore_unit_meta(unit)
            self._allocate_streaming_slots(new_overflow, self._streaming_slots_per_layout)
        except BaseException:
            self._cleanup_gpu_state()
            raise

        self._pinned_unit_ids = {u.unit_id for u in new_pinned}
        self._streamed_by_mod_id = {id(u.module): u for u in new_overflow}
        self._vram_budget = budget
        self._all_resident = len(new_overflow) == 0

    def unload(self) -> None:
        """Free all GPU weight buffers and restore `meta` placeholders; keep HostStore RAM warm."""
        self._require_idle_step_boundary("unload")
        if not self._loaded:
            return
        self._cleanup_gpu_state()

    def set_adapters(
        self,
        adapters: Sequence[Adapter] = (),
        strengths: Sequence[AdapterStrength] | None = None,
        *,
        cache_in_ram: bool = True,
    ) -> None:
        """Hot-swap active adapters across both resident and streamed weights at a step boundary."""
        self._require_idle_step_boundary("set_adapters")
        old_affected = self._adapter_plan.affected_params
        new_plan = build_adapter_plan(
            adapters, strengths, known_params=frozenset(self._known_params)
        )
        if new_plan.epoch == self._adapter_plan.epoch and not self._dirty_resident_params:
            return

        if not self._loaded or not self._resident_slots:
            # Unloaded or all-streamed: bumped adapter_epoch invalidates cached GPU slots.
            self._adapter_plan = new_plan
            self._dirty_resident_params.clear()
            return

        # Selectively reload & re-merge ONLY dirty resident matrices from Tier 2a/2b RAM.
        dirty_params = old_affected | new_plan.affected_params | self._dirty_resident_params
        with self._device_ctx():
            stream = self._compute_stream_handle()
            items: list[tuple[int, int]] = []
            dirty_units: list[tuple[_UnitEntry, _AllocatedSlot, list[int]]] = []

            for uid, alloc in self._resident_slots.items():
                unit = self._units_by_id[uid]
                dirty_idxs: list[int] = []
                raw_cursor = 0
                for idx, b in enumerate(unit.slots):
                    n_raw = len(b.weight_ids)
                    if b.full_name in dirty_params:
                        dirty_idxs.append(idx)
                        for k, wid in enumerate(b.weight_ids):
                            items.append((wid, int(alloc.raw_tensors[raw_cursor + k].data_ptr())))
                    raw_cursor += n_raw
                if dirty_idxs:
                    dirty_units.append((unit, alloc, dirty_idxs))

            # Mark touched matrices dirty before mutating so a mid-merge error does not
            # commit the failed plan and a subsequent recovery call reloads cleanly.
            self._dirty_resident_params.update(dirty_params)
            if items:
                self._resident.load_and_sync(items, stream, cache_in_ram)
            for unit, alloc, dirty_idxs in dirty_units:
                for idx in dirty_idxs:
                    b = unit.slots[idx]
                    self._apply_slot_post_copy(b, idx, alloc, new_plan, stream)
                    _set_slot_targets(b.targets, alloc.active_tensors[idx])
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()

        self._adapter_plan = new_plan
        self._dirty_resident_params.clear()

    # --- Internal streaming primitives backing `use()` and `stream()` -------

    def _resolve_streamed_unit(self, module: nn.Module) -> _UnitEntry | None:
        raw = _unwrap_module(module)
        unit = self._streamed_by_mod_id.get(id(raw))
        if unit is not None:
            return unit
        if id(raw) not in self._known_model_mods:
            raise ValueError(
                f"Module {type(raw).__name__} does not belong to this ModelLoader's model."
            )
        return None

    def _prefetch_unit(self, next_unit: _UnitEntry, *, cache_in_ram: bool) -> None:
        with self._device_ctx():
            copy_s = self._copy_stream_handle()
            pref = self._streamer.prefetch_unit(
                next_unit.unit_id, self._adapter_plan.epoch, copy_s, cache_in_ram
            )
            if pref is not None:
                p_sid, _p_hit, p_needs_finish = pref
                if p_needs_finish:
                    try:
                        self._run_post_copy_ops(next_unit, self._slots_by_id[p_sid], copy_s)
                        self._streamer.finish_staging(p_sid, copy_s, None)
                    except BaseException:
                        self._streamer.abort_staging(p_sid, copy_s)
                        raise

    @contextlib.contextmanager
    def _enter_module(
        self,
        module: nn.Module,
        *,
        prefetch: nn.Module | None = None,
        cache_in_ram: bool = True,
    ) -> Iterator[None]:
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
        if self._all_resident:
            yield
            return

        unit = self._resolve_streamed_unit(module)
        prefetch_unit = (
            None if prefetch is None else self._resolve_streamed_unit(prefetch)
        )

        if unit is None:
            if prefetch_unit is not None:
                self._prefetch_unit(prefetch_unit, cache_in_ram=cache_in_ram)
            yield
            return

        with self._device_ctx():
            comp_s = self._compute_stream_handle()
            copy_s = self._copy_stream_handle()
            epoch = self._adapter_plan.epoch
            slot_id, _hit, needs_finish = self._streamer.enter_unit(
                unit.unit_id, epoch, comp_s, copy_s, cache_in_ram
            )
            alloc = self._slots_by_id[slot_id]
            if needs_finish:
                try:
                    self._run_post_copy_ops(unit, alloc, copy_s)
                    self._streamer.finish_staging(slot_id, copy_s, comp_s)
                except BaseException:
                    self._streamer.abort_staging(slot_id, copy_s)
                    raise
            self._install_slot_onto_unit(unit, alloc)

            if prefetch_unit is not None:
                try:
                    self._prefetch_unit(prefetch_unit, cache_in_ram=cache_in_ram)
                except BaseException:
                    self._streamer.exit_unit(slot_id, comp_s)
                    raise

        self._active_stream_depth += 1
        try:
            yield
        finally:
            self._active_stream_depth -= 1
            with self._device_ctx():
                self._streamer.exit_unit(slot_id, self._compute_stream_handle())

    def streamer_stats(self) -> dict[str, int]:
        return self._streamer.stats()


def _resolve_next_target(
    nxt: nn.Module | Iterable[nn.Module] | None,
) -> nn.Module | None:
    if nxt is None:
        return None
    if isinstance(nxt, nn.Module) and not isinstance(nxt, nn.ModuleList):
        return nxt
    for item in nxt:
        return item
    return None


@contextlib.contextmanager
def use(
    module: nn.Module,
    loader: ModelLoader | None,
    *,
    prefetch: nn.Module | None = None,
    cache_in_ram: bool = True,
) -> Iterator[None]:
    """Ensure `module` is staged on device for the duration of the `with` block.

    No-op when `loader is None` or `module` is resident (zero overhead,
    CUDA/HIP Graph safe).
    """
    if loader is None:
        yield
        return
    with loader._enter_module(module, prefetch=prefetch, cache_in_ram=cache_in_ram):
        yield


def stream[T: nn.Module](
    blocks: Iterable[T],
    loader: ModelLoader | None,
    *,
    next: nn.Module | Iterable[nn.Module] | None = None,  # noqa: A002
    cache_in_ram: bool = True,
) -> Iterator[T]:
    """Yield `blocks` in order, staging non-resident blocks and prefetching the next.

    No-op fast path (`yield from blocks`) when `loader is None` or the loader is
    all-resident (zero per-block overhead, CUDA/HIP Graph safe). Pass `next=` to
    overlap prefetch across chained block lists (e.g. `double_blocks` -> `single_blocks`).
    """
    if loader is None:
        yield from blocks
        return
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    if loader.is_all_resident:
        yield from blocks
        return

    mod_list = list(blocks)
    tail_prefetch = _resolve_next_target(next)
    n = len(mod_list)
    for i, blk in enumerate(mod_list):
        prefetch_mod: nn.Module | None = mod_list[i + 1] if i + 1 < n else tail_prefetch
        with loader._enter_module(blk, prefetch=prefetch_mod, cache_in_ram=cache_in_ram):
            yield blk
