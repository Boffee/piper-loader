"""Internal resident + whole-block streaming pool over `HostStore` and `GraphStager`."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from . import _core
from .adapters import AdapterPlan, StageBatchFn, apply_param_plan
from .checkpoint import CheckpointValue, FileSlice, QuantizedSpec
from .host_store import HostStore, TicketRing, current_stream_handle
from .quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    meta_active_for_spec,
    register_quantized,
    tensor_storage_bytes,
    transcode_staged_on_stream,
    validate_cpu_slots_if_required,
)

_ParamTarget = tuple[nn.Module, str, bool]  # (parent_module, leaf_name, is_param)

_GRAPH_BOUNCE_MAX_BYTES = 4 * 1024 * 1024
_GRAPH_BOUNCE_MIN_BYTES = 4096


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
    base_active_tensors: list[torch.Tensor | None]
    active_tensors: list[torch.Tensor]
    resident: tuple[int, int] | None = None
    in_use: bool = False
    last_use: int = 0
    has_reader: bool = False
    ready_event: torch.cuda.Event | None = None
    reader_event: torch.cuda.Event | None = None


def unwrap_module(mod: nn.Module) -> nn.Module:
    cur = mod
    while isinstance(orig := getattr(cur, "_orig_mod", None), nn.Module):
        cur = orig
    return cur


def set_targets(targets: Sequence[_ParamTarget], value: torch.Tensor) -> None:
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


def _placeholder_meta(w: _BoundWeight) -> torch.Tensor:
    return torch.empty(w.placeholder_shape, dtype=w.placeholder_dtype, device="meta")


def _restore_unit_meta(unit: _Unit) -> None:
    with torch.inference_mode(False):
        for w in unit.weights:
            set_targets(w.targets, _placeholder_meta(w))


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


def _alloc_base_weight(
    w: _BoundWeight, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    if w.quantized is not None:
        raw_map, active = allocate_quantized_buffers(w.quantized, device)
        raws = tuple(raw_map[name] for name in w.quantized.slot_names)
        return raws, active
    if w.is_meta:
        return (), torch.empty(w.shape, dtype=w.dtype, device="meta")
    buf = torch.empty(w.shape, dtype=w.dtype, device=device)
    return (buf,), buf


def _meta_tensor_for_value(val: CheckpointValue) -> torch.Tensor:
    if isinstance(val, QuantizedSpec):
        return meta_active_for_spec(val)
    return torch.empty(tuple(val.shape), dtype=val.dtype, device="meta")


def _slot_gpu_bytes(unit: _Unit, slot: _Slot, *, is_meta_device: bool) -> int:
    total = 0
    for w, base_active, active in zip(
        unit.weights, slot.base_active_tensors, slot.active_tensors, strict=True
    ):
        if base_active is not None:
            if w.is_meta:
                if active.device.type != "meta":
                    total += tensor_storage_bytes(active)
            else:
                total += w.gpu_bytes
        elif is_meta_device or active.device.type != "meta":
            total += tensor_storage_bytes(active)
    return total


def _allocate_slot(
    unit: _Unit,
    device: torch.device,
    *,
    create_events: bool = False,
    plan: AdapterPlan | None = None,
) -> _Slot:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    raw_ptrs: list[int] = []
    base_active_tensors: list[torch.Tensor | None] = []
    active_tensors: list[torch.Tensor] = []
    with torch.inference_mode(False):
        for w in unit.weights:
            pp = plan.per_param.get(w.full_name) if plan is not None else None
            if pp is not None and pp.value is not None:
                raw_by_weight.append(())
                base_active_tensors.append(None)
                active_tensors.append(
                    _meta_tensor_for_value(pp.value.source)
                    if device.type == "meta"
                    else torch.empty((), dtype=w.dtype, device="meta")
                )
            else:
                raws, active = _alloc_base_weight(w, device)
                raw_by_weight.append(raws)
                raw_ptrs.extend(int(t.data_ptr()) for t in raws)
                base_active_tensors.append(active)
                active_tensors.append(active)
    ready_ev: torch.cuda.Event | None = None
    reader_ev: torch.cuda.Event | None = None
    if create_events and device.type == "cuda":
        with torch.cuda.device(device):
            ready_ev = torch.cuda.Event(enable_timing=False)
            reader_ev = torch.cuda.Event(enable_timing=False)
    return _Slot(
        raw_by_weight=raw_by_weight,
        raw_ptrs=tuple(raw_ptrs),
        base_active_tensors=base_active_tensors,
        active_tensors=active_tensors,
        ready_event=ready_ev,
        reader_event=reader_ev,
    )


def bind_weight(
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


def _make_unit(uid: int, module: nn.Module, weights: Sequence[_BoundWeight]) -> _Unit:
    return _Unit(
        unit_id=uid,
        module=module,
        layout_key=_layout_key(weights),
        weights=tuple(weights),
        flat_weight_ids=tuple(wid for w in weights for wid in w.weight_ids),
        gpu_bytes=sum(w.gpu_bytes for w in weights),
    )


class _BlockPool:
    """Resident + sequential whole-block ping-pong streaming pool over `HostStore` + `GraphStager`."""

    def __init__(
        self,
        host: HostStore,
        device: torch.device,
        tickets: TicketRing,
        *,
        streaming_slots_per_layout: int,
    ) -> None:
        self.host = host
        self.device = device
        self.tickets = tickets
        self._streaming_slots_per_layout = streaming_slots_per_layout

        self._copy_stream_obj: torch.cuda.Stream | None = None
        self._host_stream_obj: torch.cuda.Stream | None = None
        self._capture_fork_event: torch.cuda.Event | None = None
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._copy_stream_obj = torch.cuda.Stream(device=self.device)
                self._host_stream_obj = torch.cuda.Stream(device=self.device)
                self._capture_fork_event = torch.cuda.Event(enable_timing=False)

        self._resident_unit: _Unit | None = None
        self._offload_units: list[_Unit] = []
        self._offload_weights_by_name: dict[str, _BoundWeight] = {}
        self._known_model_mods: frozenset[int] = frozenset()
        self._owned_mem_wids: list[int] = []

        self._resident_slots: dict[int, tuple[_Unit, _Slot]] = {}
        self._slots_by_layout: dict[tuple[object, ...], list[_Slot]] = {}
        self._streamed_by_mod_id: dict[int, _Unit] = {}
        self._pinned_count = 0

        self._graph_stager: _core.GraphStager | None = None
        self._graph_bounce: tuple[torch.Tensor, torch.Tensor] | None = None
        self._graph_captured = self._was_capturing = False
        self._dirty_resident_params: set[str] = set()
        self._slot_lock = threading.Lock()
        self._stream_scope_depth = self._stream_seq = 0
        self._stats: dict[str, int] = {"hits": 0, "misses": 0, "prefetches": 0, "evictions": 0}

    def configure_units(
        self,
        root_model: nn.Module,
        resident_weights: Sequence[_BoundWeight],
        offload_blocks: Sequence[tuple[nn.Module, Sequence[_BoundWeight]]],
        *,
        known_model_mods: frozenset[int],
    ) -> None:
        self._known_model_mods = known_model_mods
        next_uid = 0
        if resident_weights:
            self._resident_unit = _make_unit(next_uid, root_model, resident_weights)
            next_uid += 1
        for blk, wlist in offload_blocks:
            if wlist:
                unit = _make_unit(next_uid, blk, wlist)
                self._offload_units.append(unit)
                for w in unit.weights:
                    self._offload_weights_by_name[w.full_name] = w
                next_uid += 1

    def validate_value_target(self, param_name: str, val: CheckpointValue) -> None:
        """Fail fast on adapter `value` entries incompatible with offloaded block layouts."""
        w = self._offload_weights_by_name.get(param_name)
        if w is None or w.is_meta:
            return
        if w.quantized is not None or isinstance(val, QuantizedSpec):
            raise ValueError(
                f"Complete-value adapter entry for offloaded concrete parameter {param_name!r} "
                "cannot replace or introduce a quantized weight; keep the parameter resident "
                "(outside offload=) or bind it as a meta (`None`) placeholder."
            )
        if tuple(val.shape) != w.shape or val.dtype is not w.dtype:
            raise ValueError(
                f"Complete-value adapter entry for offloaded concrete parameter {param_name!r} "
                f"must match base shape {w.shape} and dtype {w.dtype}; got shape "
                f"{tuple(val.shape)} and dtype {val.dtype}. Keep the parameter resident "
                "(outside offload=) for shape- or dtype-changing replacements."
            )

    def track_owned_mem(self, wids: Iterable[int]) -> None:
        self._owned_mem_wids.extend(wids)

    # --- Sizing and status --------------------------------------------------

    @property
    def resident_bytes(self) -> int:
        return 0 if self._resident_unit is None else self._resident_unit.gpu_bytes

    def vram_for(self, pinned_count: int) -> int:
        return (
            self.resident_bytes
            + sum(u.gpu_bytes for u in self._offload_units[:pinned_count])
            + _streaming_bytes(self._offload_units[pinned_count:], self._streaming_slots_per_layout)
        )

    @property
    def full_vram_bytes(self) -> int:
        return self.resident_bytes + sum(u.gpu_bytes for u in self._offload_units)

    @property
    def min_vram_bytes(self) -> int:
        return self.vram_for(0)

    @property
    def current_vram_bytes(self) -> int:
        is_meta_dev = self.device.type == "meta"
        resident_and_pinned = sum(
            _slot_gpu_bytes(unit, slot, is_meta_device=is_meta_dev)
            for unit, slot in self._resident_slots.values()
        )
        return resident_and_pinned + _streaming_bytes(
            self._offload_units[self._pinned_count :], self._streaming_slots_per_layout
        )

    @property
    def is_offloaded(self) -> bool:
        return bool(self._streamed_by_mod_id)

    @property
    def pinned_block_count(self) -> int:
        return self._pinned_count

    @property
    def streamed_block_count(self) -> int:
        return len(self._streamed_by_mod_id)

    @property
    def num_offload_units(self) -> int:
        return len(self._offload_units)

    @property
    def has_dirty_resident_params(self) -> bool:
        return bool(self._dirty_resident_params)

    @property
    def has_graph_stager(self) -> bool:
        return self._graph_stager is not None

    @property
    def has_resident_slots(self) -> bool:
        return bool(self._resident_slots)

    def has_active_stream(self) -> bool:
        with self._slot_lock:
            return any(s.in_use for pool in self._slots_by_layout.values() for s in pool)

    def snapshot_stats(self) -> dict[str, int]:
        with self._slot_lock:
            return dict(self._stats)

    def plan_pinned_count(self, block_budget: int) -> int:
        n = len(self._offload_units)
        pinned_bytes = self.resident_bytes + sum(u.gpu_bytes for u in self._offload_units)
        if pinned_bytes <= block_budget:
            return n
        for cand in range(n - 1, -1, -1):
            pinned_bytes -= self._offload_units[cand].gpu_bytes
            if (
                pinned_bytes
                + _streaming_bytes(self._offload_units[cand:], self._streaming_slots_per_layout)
                <= block_budget
            ):
                return cand
        return 0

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

    def _compute_stream(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def _sync_compute_stream(self) -> None:
        if self.device.type == "cuda":
            with self._device_ctx():
                torch.cuda.current_stream(self.device).synchronize()

    def _apply_weight_post_copy(
        self,
        w: _BoundWeight,
        idx: int,
        slot: _Slot,
        plan: AdapterPlan,
        stream: int,
        *,
        stage_fn: StageBatchFn | None = None,
        cache_in_ram: bool = True,
        value_prestaged: bool = False,
    ) -> None:
        pp = plan.per_param.get(w.full_name)
        if pp is None or pp.value is None:
            base_active = slot.base_active_tensors[idx]
            assert base_active is not None, f"Missing base active buffer for {w.full_name!r}."
            slot.active_tensors[idx] = base_active
            if w.quantized is not None:
                raw_map = dict(zip(w.quantized.slot_names, slot.raw_by_weight[idx], strict=True))
                transcode_staged_on_stream(
                    w.quantized, raw_map, base_active, host=self.host, validate_cpu=False
                )
        if pp is not None:
            target = slot.base_active_tensors[idx] if value_prestaged else slot.active_tensors[idx]
            assert target is not None
            slot.active_tensors[idx] = apply_param_plan(
                target,
                pp,
                value_prestaged=value_prestaged,
                host=self.host,
                tickets=self.tickets,
                stream=stream,
                device=self.device,
                stage_fn=stage_fn,
                cache_in_ram=cache_in_ram,
            )

    def _run_post_copy_ops(
        self,
        unit: _Unit,
        slot: _Slot,
        stream: int,
        *,
        plan: AdapterPlan,
        stage_fn: StageBatchFn | None = None,
        cache_in_ram: bool = True,
        prestaged_value_idxs: frozenset[int] | set[int] = frozenset(),
    ) -> None:
        stream_ctx: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(self._copy_stream_obj)
            if self._copy_stream_obj is not None and stream == int(self._copy_stream_obj.cuda_stream)
            else contextlib.nullcontext()
        )
        with torch.inference_mode(False), self._device_ctx(), stream_ctx:
            for idx, w in enumerate(unit.weights):
                self._apply_weight_post_copy(
                    w,
                    idx,
                    slot,
                    plan,
                    stream,
                    stage_fn=stage_fn,
                    cache_in_ram=cache_in_ram,
                    value_prestaged=idx in prestaged_value_idxs,
                )

    @staticmethod
    def _install_slot(unit: _Unit, slot: _Slot) -> None:
        for w, tensor in zip(unit.weights, slot.active_tensors, strict=True):
            set_targets(w.targets, tensor)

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
                    else _allocate_slot(unit, self.device, plan=plan)
                )
                allocated.append((unit, slot))
                for idx, w in enumerate(unit.weights):
                    raws = slot.raw_by_weight[idx]
                    if not raws:
                        continue
                    for wid, buf in zip(w.weight_ids, raws, strict=True):
                        wids.append(wid)
                        ptrs.append(int(buf.data_ptr()))

            if self.device.type != "meta" and wids:
                ticket = self.host.transfer_batch_to_gpu(
                    wids, ptrs, stream=stream, tickets=self.tickets, cache_in_ram=cache_in_ram
                )
                if ticket != 0:
                    self.tickets.sync_host(ticket)
            for unit, slot in allocated:
                if self.device.type != "meta":
                    self._run_post_copy_ops(
                        unit, slot, stream, plan=plan, cache_in_ram=cache_in_ram
                    )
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

    def invalidate_idle_slots(self, *, clear_readers: bool = False) -> None:
        with self._slot_lock:
            for pool in self._slots_by_layout.values():
                for s in pool:
                    if not s.in_use:
                        s.resident = None
                        if clear_readers:
                            s.has_reader = False

    def close_graph_stager(self) -> None:
        stager = self._graph_stager
        self._graph_stager = None
        self._graph_bounce = None
        try:
            if stager is not None:
                stager.close()
        finally:
            self.invalidate_idle_slots(clear_readers=True)
            with self._slot_lock:
                self._graph_captured = False
                self._was_capturing = False

    def restore_graph_stager_if_needed(self) -> None:
        if self._graph_stager is None:
            self._setup_graph_stager(list(self._streamed_by_mod_id.values()))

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

    # --- Step-boundary load, resize, adapter refresh, and teardown ----------

    def validate_all_cpu_slots(self) -> None:
        units = (
            ([self._resident_unit] if self._resident_unit is not None else [])
            + self._offload_units
        )
        for unit in units:
            for w in unit.weights:
                if w.quantized is not None:
                    validate_cpu_slots_if_required(self.host, w.quantized)

    def load_units(self, pinned_count: int, *, plan: AdapterPlan, cache_in_ram: bool) -> None:
        overflow = self._offload_units[pinned_count:]
        to_load = (
            [self._resident_unit] if self._resident_unit is not None else []
        ) + self._offload_units[:pinned_count]
        if to_load:
            self._load_resident_units(to_load, plan=plan, cache_in_ram=cache_in_ram)
        elif overflow:
            self._sync_compute_stream()
        self._setup_overflow_slots(overflow)

    def commit_layout(self, pinned_count: int, *, clear_dirty: bool = False) -> None:
        if clear_dirty:
            self._dirty_resident_params.clear()
        self._pinned_count = pinned_count
        self._streamed_by_mod_id = {id(u.module): u for u in self._offload_units[pinned_count:]}

    def prealloc_resident_range(
        self, old_k: int, new_k: int, *, plan: AdapterPlan
    ) -> dict[int, _Slot]:
        prealloc: dict[int, _Slot] = {}
        with self._device_ctx():
            for unit in self._offload_units[old_k:new_k]:
                prealloc[unit.unit_id] = _allocate_slot(unit, self.device, plan=plan)
        return prealloc

    def resize_units(
        self,
        old_k: int,
        new_k: int,
        *,
        plan: AdapterPlan,
        preallocated: Mapping[int, _Slot] | None,
        cache_in_ram: bool,
    ) -> None:
        if new_k < old_k:
            for unit in self._offload_units[new_k:old_k]:
                self._resident_slots.pop(unit.unit_id, None)
        elif new_k > old_k:
            self._load_resident_units(
                self._offload_units[old_k:new_k],
                plan=plan,
                preallocated=preallocated,
                cache_in_ram=cache_in_ram,
            )
        self._setup_overflow_slots(self._offload_units[new_k:])

    def quiesce_streams(self, *, invalidate_slots: bool = False) -> None:
        with self._device_ctx():
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
                for stream_obj in (self._copy_stream_obj, self._host_stream_obj):
                    if stream_obj is not None:
                        stream_obj.synchronize()
            self.tickets.sync_all()
        if invalidate_slots:
            self.invalidate_idle_slots(clear_readers=True)

    def clear_streaming_slots(self) -> None:
        self._slots_by_layout.clear()

    def unload_units(self) -> None:
        self._resident_slots.clear()
        self._streamed_by_mod_id.clear()
        self._dirty_resident_params.clear()
        self._pinned_count = 0
        if self._resident_unit is not None:
            _restore_unit_meta(self._resident_unit)
        for unit in self._offload_units:
            _restore_unit_meta(unit)

    def unregister_owned_mem(self) -> None:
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

    def take_gc_cleanup(self) -> tuple[_core.GraphStager | None, list[int]]:
        stager = getattr(self, "_graph_stager", None)
        self._graph_stager = None
        owned = getattr(self, "_owned_mem_wids", None)
        wids = list(owned) if owned else []
        if owned:
            owned.clear()
        return stager, wids

    def _prepare_dirty_resident_units(
        self,
        new_plan: AdapterPlan,
        dirty_params: frozenset[str] | set[str],
    ) -> tuple[list[int], list[int], list[tuple[_Unit, _Slot, list[int]]]]:
        is_meta_dev = self.device.type == "meta"
        wids: list[int] = []
        ptrs: list[int] = []
        dirty_units: list[tuple[_Unit, _Slot, list[int]]] = []
        for unit, slot in self._resident_slots.values():
            dirty_idxs: list[int] = []
            for idx, w in enumerate(unit.weights):
                if w.full_name not in dirty_params:
                    continue
                dirty_idxs.append(idx)
                pp = new_plan.per_param.get(w.full_name)
                if pp is not None and pp.value is not None:
                    # Release unused base/prior GPU buffers before materializing the replacement.
                    ph = _meta_tensor_for_value(pp.value.source) if is_meta_dev else _placeholder_meta(w)
                    slot.raw_by_weight[idx] = ()
                    slot.base_active_tensors[idx] = None
                    slot.active_tensors[idx] = ph
                    set_targets(w.targets, ph)
                    continue
                base_active = slot.base_active_tensors[idx]
                if base_active is None:
                    # Drop the outgoing replacement tensor before lazily restoring base storage.
                    meta_ph = _placeholder_meta(w)
                    slot.active_tensors[idx] = meta_ph
                    set_targets(w.targets, meta_ph)
                    raws, base_active = _alloc_base_weight(w, self.device)
                    slot.raw_by_weight[idx] = raws
                    slot.base_active_tensors[idx] = base_active
                    slot.active_tensors[idx] = base_active
                elif is_meta_dev:
                    slot.active_tensors[idx] = base_active
                if is_meta_dev:
                    set_targets(w.targets, slot.active_tensors[idx])
                    continue
                for wid, buf in zip(w.weight_ids, slot.raw_by_weight[idx], strict=True):
                    wids.append(wid)
                    ptrs.append(int(buf.data_ptr()))
            if dirty_idxs:
                dirty_units.append((unit, slot, dirty_idxs))
        return wids, ptrs, dirty_units

    def refresh_resident_adapters(
        self,
        new_plan: AdapterPlan,
        affected_params: frozenset[str] | set[str],
        *,
        cache_in_ram: bool,
    ) -> None:
        dirty_params = affected_params | self._dirty_resident_params
        # Mark touched params dirty before mutating so a mid-merge error recovers cleanly.
        self._dirty_resident_params.update(dirty_params)
        with torch.inference_mode(False), self._device_ctx():
            wids, ptrs, dirty_units = self._prepare_dirty_resident_units(new_plan, dirty_params)
            if self.device.type == "meta":
                return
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
                    self._apply_weight_post_copy(
                        w, idx, slot, new_plan, stream, cache_in_ram=cache_in_ram
                    )
                    set_targets(w.targets, slot.active_tensors[idx])
            self._sync_compute_stream()

    def clear_dirty_resident_params(self) -> None:
        self._dirty_resident_params.clear()

    # --- Streaming primitives backing `use()` and `stream()` ----------------

    def _resolve_streamed_unit(self, module: nn.Module) -> _Unit | None:
        raw = unwrap_module(module)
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
        self.invalidate_idle_slots(clear_readers=True)
        with self._slot_lock:
            self._graph_captured = True
            self._was_capturing = True
        if self._copy_stream_obj is not None and self._capture_fork_event is not None:
            self._capture_fork_event.record(torch.cuda.current_stream(self.device))
            self._copy_stream_obj.wait_event(self._capture_fork_event)

    def enter_stream_scope(self) -> None:
        with self._slot_lock:
            outermost = self._stream_scope_depth == 0
            self._stream_scope_depth += 1
        if not outermost:
            return
        with self._device_ctx():
            capturing = self.host.runtime.is_stream_capturing(self._compute_stream())
        if capturing:
            if self._copy_stream_obj is None:
                with self._slot_lock:
                    self._was_capturing = False
        elif self._graph_captured:
            self.invalidate_idle_slots(clear_readers=True)

    def exit_stream_scope(self, *, exc_active: bool) -> None:
        with self._slot_lock:
            self._stream_scope_depth -= 1
            outermost = self._stream_scope_depth == 0
        if not outermost:
            return
        copy_capturing = False
        if self._copy_stream_obj is not None:
            with self._device_ctx():
                copy_capturing = self.host.runtime.is_stream_capturing(self._copy_stream())
                if copy_capturing or self._graph_captured:
                    # Join any unconsumed lookahead prefetch (e.g. early `break` or tail
                    # prefetch) back onto `comp_s` before invalidating idle slots.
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
            self.invalidate_idle_slots(clear_readers=not copy_capturing)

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

    def _build_stage_batch(
        self, unit: _Unit, slot: _Slot, plan: AdapterPlan
    ) -> tuple[Sequence[int], Sequence[int], set[int]]:
        if not plan.per_param:
            return unit.flat_weight_ids, slot.raw_ptrs, set()
        wids: list[int] = []
        ptrs: list[int] = []
        prestaged: set[int] = set()
        changed = False
        for idx, w in enumerate(unit.weights):
            raws = slot.raw_by_weight[idx]
            if not raws:
                continue
            pp = plan.per_param.get(w.full_name)
            if pp is not None and pp.value is not None:
                assert pp.value.wid is not None
                assert len(raws) == 1
                wids.append(pp.value.wid)
                ptrs.append(int(raws[0].data_ptr()))
                prestaged.add(idx)
                changed = True
            else:
                for wid, buf in zip(w.weight_ids, raws, strict=True):
                    wids.append(wid)
                    ptrs.append(int(buf.data_ptr()))
        if not changed:
            return unit.flat_weight_ids, slot.raw_ptrs, set()
        return wids, ptrs, prestaged

    def _stage_slot(
        self,
        slot: _Slot,
        unit: _Unit,
        key: tuple[int, int],
        copy_s: int,
        *,
        plan: AdapterPlan,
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
            stage_wids, stage_ptrs, prestaged = self._build_stage_batch(unit, slot, plan)
            if capturing:
                self._graph_stage_batch(stage_wids, stage_ptrs, copy_s)
            elif stage_wids:
                self.host.transfer_batch_to_gpu(
                    stage_wids,
                    stage_ptrs,
                    stream=copy_s,
                    tickets=self.tickets,
                    cache_in_ram=cache_in_ram,
                )
            self._run_post_copy_ops(
                unit,
                slot,
                copy_s,
                plan=plan,
                stage_fn=self._graph_stage_batch if capturing else None,
                cache_in_ram=cache_in_ram,
                prestaged_value_idxs=prestaged,
            )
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
        plan: AdapterPlan,
        cache_in_ram: bool,
        capturing: bool = False,
    ) -> None:
        if not next_units:
            return
        protected: set[int] = set()
        with self._device_ctx():
            copy_s = self._copy_stream()
            for next_unit in next_units:
                key = (next_unit.unit_id, plan.epoch)
                slot = self._claim_slot_for_prefetch(next_unit, key, protected=protected)
                if slot is None:
                    continue
                self._stage_slot(
                    slot,
                    next_unit,
                    key,
                    copy_s,
                    plan=plan,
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
            with self._slot_lock:
                self._was_capturing = False
                outside_scope = self._graph_captured and self._stream_scope_depth == 0
            if outside_scope:
                self.invalidate_idle_slots(clear_readers=True)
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
    def enter_module(
        self,
        module: nn.Module,
        *,
        plan: AdapterPlan,
        prefetch_mods: tuple[nn.Module, ...] = (),
        cache_in_ram: bool = True,
        allow_capture_prefetch: bool = False,
    ) -> Iterator[None]:
        if not self._streamed_by_mod_id:
            yield
            return

        unit = self._resolve_streamed_unit(module)
        raw_prefetch = self._resolve_prefetch_units(
            prefetch_mods, skip_unit_id=None if unit is None else unit.unit_id
        )
        slot: _Slot | None = None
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
                self._prefetch_units(
                    prefetch_units, plan=plan, cache_in_ram=cache_in_ram, capturing=capturing
                )
            else:
                key = (unit.unit_id, plan.epoch)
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
                        plan=plan,
                        wait_compute=True,
                        cache_in_ram=cache_in_ram,
                        mark_in_use=True,
                        capturing=capturing,
                    )
                try:
                    self._install_slot(unit, slot)
                    self._prefetch_units(
                        prefetch_units, plan=plan, cache_in_ram=cache_in_ram, capturing=capturing
                    )
                except BaseException:
                    self._release_slot(slot, suppress_errors=True)
                    raise

        if slot is None:
            yield
            return
        exc_active = False
        try:
            yield
        except BaseException:
            exc_active = True
            raise
        finally:
            self._release_slot(slot, suppress_errors=exc_active)
