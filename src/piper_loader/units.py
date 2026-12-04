"""Explicit DiT & dense-layer `UnitLoader`: `use_unit(name, prefetch=...)` and `install_all()`."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Iterator, Mapping, Sequence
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
from .checkpoint import FileSlice, QuantizedSpec, WeightSource
from .host_store import HostStore, TicketRing, current_stream_handle
from .quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    register_quantized,
    register_quantized_tensor,
    transcode_staged_on_stream,
)

UnitWeightValue = WeightSource | QuantizedSpec


@dataclass(slots=True)
class _BoundWeightSlot:
    full_name: str
    rel_name: str
    parent: nn.Module
    leaf: str
    is_param: bool
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    weight_ids: tuple[int, ...]
    quantized: RegisteredQuantized | None = None
    is_meta: bool = False


@dataclass(slots=True)
class _UnitEntry:
    unit_id: int
    name: str
    module: nn.Module
    layout_sig: int
    slots: tuple[_BoundWeightSlot, ...]
    flat_weight_ids: tuple[int, ...]
    nbytes: int


@dataclass(slots=True)
class _AllocatedSlot:
    slot_id: int
    layout_sig: int
    raw_tensors: tuple[torch.Tensor, ...]
    active_tensors: tuple[torch.Tensor, ...]
    raw_by_weight: tuple[dict[str, torch.Tensor] | None, ...]


def _resolve_attr_target(root: nn.Module, rel_name: str) -> tuple[nn.Module, str, bool]:
    parts = rel_name.split(".")
    parent = root
    for seg in parts[:-1]:
        parent = getattr(parent, seg)
    leaf = parts[-1]
    if leaf in parent._parameters:
        return parent, leaf, True
    if leaf in parent._buffers:
        return parent, leaf, False
    raise KeyError(f"Module has no parameter or buffer named {rel_name!r}.")


def _set_module_tensor(parent: nn.Module, leaf: str, *, is_param: bool, value: torch.Tensor) -> None:
    if is_param:
        parent._parameters[leaf] = (
            value if isinstance(value, nn.Parameter) else nn.Parameter(value, requires_grad=False)
        )
    else:
        parent._buffers[leaf] = value


def _compute_layout_sig(slots: Sequence[_BoundWeightSlot]) -> int:
    h = hashlib.blake2b(digest_size=8)
    for s in slots:
        q_tag = (
            ""
            if s.quantized is None
            else (
                f"{s.quantized.spec.wrapper_type.__name__}:"
                f"{s.quantized.spec.resolved_active_type.__name__}"
            )
        )
        h.update(f"{s.rel_name}:{s.shape}:{s.dtype}:{s.is_meta}:{q_tag};".encode())
    return int.from_bytes(h.digest(), "little")


def _source_meta(src: WeightSource) -> tuple[tuple[int, ...], torch.dtype, int]:
    if isinstance(src, FileSlice):
        return src.shape, src.dtype, src.nbytes
    return tuple(src.shape), src.dtype, src.nbytes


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
        layout_sig=unit.layout_sig,
        raw_tensors=tuple(raw_tensors),
        active_tensors=tuple(active_tensors),
        raw_by_weight=tuple(raw_by_weight),
    )


class UnitLoader:
    """Surgical weight loader for Piper Engine DiTs and dense LLM models.

    Supports two clean modes over one shared :class:`HostStore`:
    - **Full-VRAM mode (`install_all()`):** Loads all units once, runs transcode +
      LoRA merges, host-syncs once, and keeps weights permanently installed on
      modules (`is_all_resident=True`) with zero per-unit calls during forward
      (100% CUDA/HIP Graph safe). Calling `set_adapters()` reloads only affected
      matrices from Tier 2a/2b RAM.
    - **Streaming mode (`prepare_streaming()` + `use_unit(name, prefetch=next)`):**
      Overlaps H2D copy + transcode + LoRA merge of `prefetch` on a dedicated copy
      stream while the current unit computes, sharing ping-pong GPU slots across
      same-layout blocks.
    """

    def __init__(
        self,
        host: HostStore,
        *,
        device: torch.device | str = "cuda",
        tickets: TicketRing | None = None,
    ) -> None:
        self.host = host
        self.device = torch.device(device)
        self.tickets = TicketRing(host.runtime) if tickets is None else tickets
        self._resident = _core.ResidentStore(host._raw, self.tickets._raw)
        self._streamer = _core.BlockStreamer(host._raw, self.tickets._raw)
        self._copy_stream_obj: Any = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        self._units_by_name: dict[str, _UnitEntry] = {}
        self._units_by_id: dict[int, _UnitEntry] = {}
        self._slots_by_id: dict[int, _AllocatedSlot] = {}
        self._resident_slots: dict[str, _AllocatedSlot] = {}
        self._known_params: set[str] = set()
        self._adapter_plan: AdapterPlan = AdapterPlan(epoch=0, per_param={})
        self._all_resident = False
        self._next_unit_id = 0
        self._next_slot_id = 0

    @property
    def is_all_resident(self) -> bool:
        return self._all_resident

    @property
    def adapter_epoch(self) -> int:
        return self._adapter_plan.epoch

    @property
    def unit_names(self) -> tuple[str, ...]:
        return tuple(self._units_by_name.keys())

    def _copy_stream_handle(self) -> int:
        if self._copy_stream_obj is not None:
            return int(self._copy_stream_obj.cuda_stream)
        return 2

    def _compute_stream_handle(self) -> int:
        if self.device.type == "cuda":
            return current_stream_handle(self.device)
        return 1

    def register_unit(
        self,
        name: str,
        module: nn.Module,
        weights: Mapping[str, UnitWeightValue | None],
        *,
        prefix: str | None = None,
    ) -> None:
        """Bind `module` as a named loadable unit (`embed`, `double.0`, `head`, ...).

        Pass `None` for an optional `meta` parameter whose value may be supplied
        later by an adapter.
        """
        if name in self._units_by_name:
            raise ValueError(f"Unit {name!r} is already registered.")
        eff_prefix = name if prefix is None else prefix
        bound_slots: list[_BoundWeightSlot] = []
        flat_wids: list[int] = []
        total_bytes = 0

        for rel_name, src in weights.items():
            parent, leaf, is_param = _resolve_attr_target(module, rel_name)
            full_name = f"{eff_prefix}.{rel_name}" if eff_prefix else rel_name
            self._known_params.add(full_name)

            if src is None:
                cur = parent._parameters[leaf] if is_param else parent._buffers[leaf]
                assert cur is not None
                bound_slots.append(
                    _BoundWeightSlot(
                        full_name=full_name,
                        rel_name=rel_name,
                        parent=parent,
                        leaf=leaf,
                        is_param=is_param,
                        shape=tuple(cur.shape),
                        dtype=cur.dtype,
                        nbytes=0,
                        weight_ids=(),
                        is_meta=True,
                    )
                )
            elif isinstance(src, QuantizedSpec):
                reg = register_quantized(self.host, src)
                flat_wids.extend(reg.slot_weight_ids)
                total_bytes += reg.total_storage_bytes
                bound_slots.append(
                    _BoundWeightSlot(
                        full_name=full_name,
                        rel_name=rel_name,
                        parent=parent,
                        leaf=leaf,
                        is_param=is_param,
                        shape=(),
                        dtype=torch.uint8,
                        nbytes=reg.total_storage_bytes,
                        weight_ids=reg.slot_weight_ids,
                        quantized=reg,
                    )
                )
            elif isinstance(src, torch.Tensor) and hasattr(src, "as_storage") and hasattr(src, "capabilities"):
                reg = register_quantized_tensor(self.host, src)
                flat_wids.extend(reg.slot_weight_ids)
                total_bytes += reg.total_storage_bytes
                bound_slots.append(
                    _BoundWeightSlot(
                        full_name=full_name,
                        rel_name=rel_name,
                        parent=parent,
                        leaf=leaf,
                        is_param=is_param,
                        shape=tuple(src.shape),
                        dtype=src.dtype,
                        nbytes=reg.total_storage_bytes,
                        weight_ids=reg.slot_weight_ids,
                        quantized=reg,
                    )
                )
            else:
                sh, dt, nb = _source_meta(src)
                wid = self.host.register(src)
                flat_wids.append(wid)
                total_bytes += nb
                bound_slots.append(
                    _BoundWeightSlot(
                        full_name=full_name,
                        rel_name=rel_name,
                        parent=parent,
                        leaf=leaf,
                        is_param=is_param,
                        shape=sh,
                        dtype=dt,
                        nbytes=nb,
                        weight_ids=(wid,),
                    )
                )

        uid = self._next_unit_id
        self._next_unit_id += 1
        sig = _compute_layout_sig(bound_slots)
        entry = _UnitEntry(
            unit_id=uid,
            name=name,
            module=module,
            layout_sig=sig,
            slots=tuple(bound_slots),
            flat_weight_ids=tuple(flat_wids),
            nbytes=total_bytes,
        )
        self._units_by_name[name] = entry
        self._units_by_id[uid] = entry
        self._streamer.register_unit(uid, sig, list(flat_wids), total_bytes)

    def _run_post_copy_ops(self, unit: _UnitEntry, alloc: _AllocatedSlot, stream: int) -> None:
        stream_ctx = (
            torch.cuda.stream(self._copy_stream_obj)
            if self._copy_stream_obj is not None and stream == int(self._copy_stream_obj.cuda_stream)
            else contextlib.nullcontext()
        )
        with stream_ctx:
            for idx, b in enumerate(unit.slots):
                active = alloc.active_tensors[idx]
                raw_map = alloc.raw_by_weight[idx]
                if b.quantized is not None and raw_map is not None:
                    transcode_staged_on_stream(
                        b.quantized,
                        raw_map,
                        active,
                        host=self.host,
                        tickets=self.tickets,
                        stream=stream,
                    )
                terms = self._adapter_plan.per_param.get(b.full_name)
                if terms:
                    merged = apply_terms_in_place(
                        active,
                        terms,
                        is_meta_target=b.is_meta,
                        host=self.host,
                        tickets=self.tickets,
                        stream=stream,
                        device=self.device,
                    )
                    if merged is not active:
                        new_list = list(alloc.active_tensors)
                        new_list[idx] = merged
                        alloc.active_tensors = tuple(new_list)

    def _install_slot_onto_unit(self, unit: _UnitEntry, alloc: _AllocatedSlot) -> None:
        for b, tensor in zip(unit.slots, alloc.active_tensors, strict=True):
            _set_module_tensor(b.parent, b.leaf, is_param=b.is_param, value=tensor)

    def install_all(
        self,
        *,
        adapters: Sequence[Adapter] = (),
        strengths: Sequence[AdapterStrength] | None = None,
        cache_in_ram: bool = True,
    ) -> None:
        """Load every registered unit permanently onto device (0 per-unit forward overhead)."""
        self._adapter_plan = build_adapter_plan(
            adapters, strengths, known_params=frozenset(self._known_params)
        )
        stream = self._compute_stream_handle()
        items: list[tuple[int, int]] = []
        self._resident_slots.clear()

        for name, unit in self._units_by_name.items():
            alloc = _allocate_unit_slot(unit, self._next_slot_id, self.device)
            self._next_slot_id += 1
            self._resident_slots[name] = alloc
            for wid, t in zip(unit.flat_weight_ids, alloc.raw_tensors, strict=True):
                items.append((wid, int(t.data_ptr())))

        ticket = self._resident.load_async(items, stream, cache_in_ram)
        if ticket != 0:
            self._resident.sync_ticket(ticket)
        for name, unit in self._units_by_name.items():
            alloc = self._resident_slots[name]
            self._run_post_copy_ops(unit, alloc, stream)
            self._install_slot_onto_unit(unit, alloc)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self._all_resident = True

    def _reapply_dirty_resident_unit(
        self,
        unit: _UnitEntry,
        alloc: _AllocatedSlot,
        dirty_idxs: Sequence[int],
        new_plan: AdapterPlan,
        stream: int,
    ) -> None:
        for idx in dirty_idxs:
            b = unit.slots[idx]
            active = alloc.active_tensors[idx]
            raw_map = alloc.raw_by_weight[idx]
            if b.quantized is not None and raw_map is not None:
                transcode_staged_on_stream(
                    b.quantized,
                    raw_map,
                    active,
                    host=self.host,
                    tickets=self.tickets,
                    stream=stream,
                )
            terms = new_plan.per_param.get(b.full_name)
            if terms:
                merged = apply_terms_in_place(
                    active,
                    terms,
                    is_meta_target=b.is_meta,
                    host=self.host,
                    tickets=self.tickets,
                    stream=stream,
                    device=self.device,
                )
                if merged is not active:
                    lst = list(alloc.active_tensors)
                    lst[idx] = merged
                    alloc.active_tensors = tuple(lst)
            elif b.is_meta:
                lst = list(alloc.active_tensors)
                lst[idx] = torch.empty(b.shape, dtype=b.dtype, device="meta")
                alloc.active_tensors = tuple(lst)
            _set_module_tensor(
                b.parent, b.leaf, is_param=b.is_param, value=alloc.active_tensors[idx]
            )

    def set_adapters(
        self,
        adapters: Sequence[Adapter] = (),
        strengths: Sequence[AdapterStrength] | None = None,
        *,
        cache_in_ram: bool = True,
    ) -> None:
        """Hot-swap active adapters at a step boundary without reloading untouched weights."""
        old_affected = self._adapter_plan.affected_params
        new_plan = build_adapter_plan(
            adapters, strengths, known_params=frozenset(self._known_params)
        )
        if new_plan.epoch == self._adapter_plan.epoch:
            return
        self._adapter_plan = new_plan

        if not self._all_resident:
            # Streaming mode: bumped adapter_epoch invalidates stale cached GPU slots automatically!
            return

        # All-resident mode: selectively reload & re-merge ONLY affected matrices from Tier 2a/2b!
        dirty_params = old_affected | new_plan.affected_params
        stream = self._compute_stream_handle()
        items: list[tuple[int, int]] = []
        dirty_units: list[tuple[_UnitEntry, _AllocatedSlot, list[int]]] = []

        for name, unit in self._units_by_name.items():
            alloc = self._resident_slots[name]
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

        if items:
            self._resident.load_and_sync(items, stream, cache_in_ram)
        for unit, alloc, dirty_idxs in dirty_units:
            self._reapply_dirty_resident_unit(unit, alloc, dirty_idxs, new_plan, stream)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def prepare_streaming(
        self,
        *,
        slots_per_layout: int = 2,
        adapters: Sequence[Adapter] = (),
        strengths: Sequence[AdapterStrength] | None = None,
    ) -> None:
        """Allocate reusable GPU ping-pong/cached slots for `use_unit()` streaming."""
        if slots_per_layout < 1:
            raise ValueError("slots_per_layout must be >= 1.")
        self._adapter_plan = build_adapter_plan(
            adapters, strengths, known_params=frozenset(self._known_params)
        )
        self._all_resident = False
        self._resident_slots.clear()
        self._streamer.reset_slots()
        self._slots_by_id.clear()

        by_layout: dict[int, list[_UnitEntry]] = {}
        for unit in self._units_by_name.values():
            by_layout.setdefault(unit.layout_sig, []).append(unit)

        for sig, units in by_layout.items():
            exemplar = units[0]
            count = min(slots_per_layout, len(units))
            for _ in range(count):
                sid = self._next_slot_id
                self._next_slot_id += 1
                alloc = _allocate_unit_slot(exemplar, sid, self.device)
                self._slots_by_id[sid] = alloc
                self._streamer.register_slot(
                    sid,
                    sig,
                    [int(t.data_ptr()) for t in alloc.raw_tensors],
                    exemplar.nbytes,
                )

    @contextlib.contextmanager
    def use_unit(
        self,
        name: str,
        *,
        prefetch: str | None = None,
        cache_in_ram: bool = True,
    ) -> Iterator[None]:
        """Load `name` onto its bound `nn.Module` and overlap prefetch of `prefetch`."""
        if self._all_resident:
            yield
            return

        unit = self._units_by_name[name]
        comp_s = self._compute_stream_handle()
        copy_s = self._copy_stream_handle()
        epoch = self._adapter_plan.epoch

        slot_id, _hit, needs_finish = self._streamer.enter_unit(
            unit.unit_id, epoch, comp_s, copy_s, cache_in_ram
        )
        alloc = self._slots_by_id[slot_id]
        if needs_finish:
            self._run_post_copy_ops(unit, alloc, copy_s)
            self._streamer.finish_staging(slot_id, copy_s, comp_s)
        self._install_slot_onto_unit(unit, alloc)

        if prefetch is not None and prefetch in self._units_by_name:
            next_unit = self._units_by_name[prefetch]
            pref = self._streamer.prefetch_unit(next_unit.unit_id, epoch, copy_s, cache_in_ram)
            if pref is not None:
                p_sid, _p_hit, p_needs_finish = pref
                if p_needs_finish:
                    self._run_post_copy_ops(next_unit, self._slots_by_id[p_sid], copy_s)
                    self._streamer.finish_staging(p_sid, copy_s, None)

        try:
            yield
        finally:
            self._streamer.exit_unit(slot_id, comp_s)

    def streamer_stats(self) -> dict[str, int]:
        return self._streamer.stats()
