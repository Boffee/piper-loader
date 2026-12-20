"""Internal resident + whole-block streaming pool over `HostStore` and `HostMailbox`."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from ._packing import ParamTarget as _ParamTarget
from ._packing import align_up, set_targets
from ._quantized import (
    _RegisteredQuantized,
    allocate_quantized_buffers,
    meta_active_for_spec,
    register_quantized,
    tensor_storage_bytes,
    transcode_staged_on_stream,
    validate_cpu_slots_if_required,
)
from .adapters import _AdapterPlan, _apply_param_plan
from .checkpoint import CheckpointValue, FileSlice, QuantizedSpec
from .host_store import (
    HostStore,
    _device_ctx,
    _EntryGuard,
    _MailboxHandle,
    _OwnedWids,
    _register_source,
    _StageBatchFn,
    _StreamPair,
    _transfer_tensors,
)

_BLOCK_MAILBOX_CHUNK_BYTES = 1024 * 1024
_BLOCK_MAILBOX_MAX_ITEMS = 16


@dataclass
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
    quantized: _RegisteredQuantized | None = None
    is_meta: bool = False


@dataclass
class _Unit:
    unit_id: int
    module: nn.Module
    layout_key: tuple[object, ...]
    weights: tuple[_BoundWeight, ...]
    flat_weight_ids: tuple[int, ...]
    gpu_bytes: int


@dataclass
class _BlockBuffer:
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


def _slot_gpu_bytes(unit: _Unit, slot: _BlockBuffer, *, is_meta_device: bool) -> int:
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
    plan: _AdapterPlan | None = None,
) -> _BlockBuffer:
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
    return _BlockBuffer(
        raw_by_weight=raw_by_weight,
        raw_ptrs=tuple(raw_ptrs),
        base_active_tensors=base_active_tensors,
        active_tensors=active_tensors,
        ready_event=ready_ev,
        reader_event=reader_ev,
    )


def bind_weight(
    store: HostStore,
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
            reg, sh, dt = register_quantized(store, src), ph_shape, torch.uint8
        else:
            reg, sh, dt = (
                register_quantized(store, QuantizedSpec.from_weight(src)),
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
    owned: list[int] = []
    wid = _register_source(store, src, owned)
    return _BoundWeight(
        full_name, rel_name, targets, sh, dt, ph_shape, ph_dtype, nb, (wid,), owned_mem_wids=tuple(owned)
    )


def _pick_idle_slot(
    pool: Sequence[_BlockBuffer], *, exclude: frozenset[int] | set[int] = frozenset()
) -> _BlockBuffer | None:
    best_lru: _BlockBuffer | None = None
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


class _BlockLoader:
    """Resident + sequential whole-block ping-pong streaming pool over `HostStore` + `HostMailbox`."""

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        *,
        num_block_buffers: int,
        guard: _EntryGuard,
    ) -> None:
        self.store = store
        self.device = device
        self._guard = guard
        self._num_block_buffers = num_block_buffers
        self._streams = _StreamPair(device)
        self._mb: _MailboxHandle | None = None
        self._mb_chunk_bytes = _BLOCK_MAILBOX_CHUNK_BYTES

        self._resident_unit: _Unit | None = None
        self._offload_units: list[_Unit] = []
        self._offload_weights_by_name: dict[str, _BoundWeight] = {}
        self._known_model_mods: frozenset[int] = frozenset()
        self._owned_mem = _OwnedWids(store, guard)

        self._resident_slots: dict[int, tuple[_Unit, _BlockBuffer]] = {}
        self._slots_by_layout: dict[tuple[object, ...], list[_BlockBuffer]] = {}
        self._streamed_by_mod_id: dict[int, _Unit] = {}
        self._num_resident = 0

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
                "(outside offload_blocks=) or bind it as a meta (`None`) placeholder."
            )
        if tuple(val.shape) != w.shape or val.dtype is not w.dtype:
            raise ValueError(
                f"Complete-value adapter entry for offloaded concrete parameter {param_name!r} "
                f"must match base shape {w.shape} and dtype {w.dtype}; got shape "
                f"{tuple(val.shape)} and dtype {val.dtype}. Keep the parameter resident "
                "(outside offload_blocks=) for shape- or dtype-changing replacements."
            )

    def track_owned_mem(self, wids: Iterable[int]) -> None:
        self._owned_mem.track(wids)

    # --- Sizing and status --------------------------------------------------

    @property
    def base_vram_bytes(self) -> int:
        return 0 if self._resident_unit is None else self._resident_unit.gpu_bytes

    def vram_for(self, pinned_count: int) -> int:
        return (
            self.base_vram_bytes
            + sum(u.gpu_bytes for u in self._offload_units[:pinned_count])
            + _streaming_bytes(self._offload_units[pinned_count:], self._num_block_buffers)
        )

    @property
    def full_vram_bytes(self) -> int:
        return self.base_vram_bytes + sum(u.gpu_bytes for u in self._offload_units)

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
            self._offload_units[self._num_resident :], self._num_block_buffers
        )

    @property
    def is_offloaded(self) -> bool:
        return bool(self._streamed_by_mod_id)

    @property
    def num_resident_blocks(self) -> int:
        return self._num_resident

    @property
    def num_streamed_blocks(self) -> int:
        return len(self._streamed_by_mod_id)

    @property
    def num_offload_units(self) -> int:
        return len(self._offload_units)

    @property
    def needs_adapter_refresh(self) -> bool:
        return bool(self._dirty_resident_params) or (
            self.is_offloaded and (self._mb is None or not self._mb.is_open)
        )

    @property
    def has_unquiesced_state(self) -> bool:
        with self._slot_lock:
            return (
                self._guard.has_pending_tickets()
                or bool(self._slots_by_layout)
                or (self._mb is not None and self._mb.is_open)
            )

    def has_active_stream(self) -> bool:
        with self._slot_lock:
            return any(s.in_use for pool in self._slots_by_layout.values() for s in pool)

    def snapshot_stats(self) -> dict[str, int]:
        with self._slot_lock:
            return dict(self._stats)

    def plan_resident_count(self, block_budget: int) -> int:
        n = len(self._offload_units)
        pinned_bytes = self.base_vram_bytes + sum(u.gpu_bytes for u in self._offload_units)
        if pinned_bytes <= block_budget:
            return n
        for cand in range(n - 1, -1, -1):
            pinned_bytes -= self._offload_units[cand].gpu_bytes
            if (
                pinned_bytes
                + _streaming_bytes(self._offload_units[cand:], self._num_block_buffers)
                <= block_budget
            ):
                return cand
        return 0

    # --- Device, stream, and slot helpers -----------------------------------

    def _sync_compute_stream(self) -> None:
        if self.device.type == "cuda":
            with _device_ctx(self.device):
                torch.cuda.current_stream(self.device).synchronize()

    def _record_ticket(
        self,
        stream: int,
        ticket: int,
        keep_alive: Sequence[object] | None = None,
    ) -> None:
        if ticket != 0:
            self._guard.record_ticket(stream, ticket, keep_alive)

    def _drain_pending_tickets(self) -> None:
        pending = self._guard.pending_tickets()
        first_err: BaseException | None = None
        for stream, ticket in pending:
            try:
                self.store._sync_ticket(ticket, device=self.device)
                self._guard.clear_ticket(stream, ticket)
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _apply_weight_post_copy(
        self,
        w: _BoundWeight,
        idx: int,
        slot: _BlockBuffer,
        plan: _AdapterPlan,
        stream: int,
        *,
        stage_fn: _StageBatchFn | None = None,
        value_prestaged: bool = False,
    ) -> None:
        pp = plan.per_param.get(w.full_name)
        if pp is None or pp.value is None:
            base_active = slot.base_active_tensors[idx]
            assert base_active is not None, f"Missing base active buffer for {w.full_name!r}."
            slot.active_tensors[idx] = base_active
            if w.quantized is not None:
                raw_map = dict(zip(w.quantized.slot_names, slot.raw_by_weight[idx], strict=True))
                transcode_staged_on_stream(w.quantized, raw_map, base_active)
        if pp is not None:
            target = slot.base_active_tensors[idx] if value_prestaged else slot.active_tensors[idx]
            assert target is not None
            slot.active_tensors[idx] = _apply_param_plan(
                target,
                pp,
                value_prestaged=value_prestaged,
                store=self.store,
                stream=stream,
                device=self.device,
                stage_fn=stage_fn,
                on_ticket=lambda tk, bufs: self._record_ticket(stream, tk, bufs),
            )

    def _run_post_copy_ops(
        self,
        unit: _Unit,
        slot: _BlockBuffer,
        stream: int,
        *,
        plan: _AdapterPlan,
        stage_fn: _StageBatchFn | None = None,
        prestaged_value_idxs: frozenset[int] | set[int] = frozenset(),
    ) -> None:
        copy_obj = self._streams.copy
        stream_ctx: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(copy_obj)
            if copy_obj is not None and stream == int(copy_obj.cuda_stream)
            else contextlib.nullcontext()
        )
        with torch.inference_mode(False), _device_ctx(self.device), stream_ctx:
            for idx, w in enumerate(unit.weights):
                self._apply_weight_post_copy(
                    w,
                    idx,
                    slot,
                    plan,
                    stream,
                    stage_fn=stage_fn,
                    value_prestaged=idx in prestaged_value_idxs,
                )

    @staticmethod
    def _install_slot(unit: _Unit, slot: _BlockBuffer) -> None:
        for w, tensor in zip(unit.weights, slot.active_tensors, strict=True):
            set_targets(w.targets, tensor)

    def _transfer_buffers(
        self,
        wids: Sequence[int],
        bufs: Sequence[torch.Tensor],
        *,
        stream: int,
        sync: bool,
    ) -> None:
        _transfer_tensors(
            self.store,
            wids,
            bufs,
            device=self.device,
            stream=stream,
            on_ticket=lambda tk, b: self._record_ticket(stream, tk, b),
        )
        if sync:
            self._drain_pending_tickets()

    def _resident_adapter_wids_to_cool(
        self,
        plan: _AdapterPlan,
        resident_param_names: Iterable[str],
        overflow_units: Sequence[_Unit],
    ) -> list[int]:
        ad_wids = plan.weight_ids(resident_param_names)
        if not ad_wids or not overflow_units:
            return ad_wids
        streamed_names = {w.full_name for u in overflow_units for w in u.weights}
        streamed_ad_wids = set(plan.weight_ids(streamed_names))
        return [wid for wid in ad_wids if wid not in streamed_ad_wids]

    def _load_resident_units(
        self,
        units: Sequence[_Unit],
        *,
        plan: _AdapterPlan,
        overflow_units: Sequence[_Unit] = (),
        preallocated: Mapping[int, _BlockBuffer] | None = None,
    ) -> None:
        if not units:
            return
        with torch.inference_mode(False), _device_ctx(self.device):
            stream = self._streams.compute_handle()
            wids: list[int] = []
            bufs: list[torch.Tensor] = []
            allocated: list[tuple[_Unit, _BlockBuffer]] = []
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
                        bufs.append(buf)

            if self.device.type != "meta":
                self._transfer_buffers(wids, bufs, stream=stream, sync=True)
            for unit, slot in allocated:
                if self.device.type != "meta":
                    self._run_post_copy_ops(unit, slot, stream, plan=plan)
                self._install_slot(unit, slot)
                self._resident_slots[unit.unit_id] = (unit, slot)
            self._drain_pending_tickets()
            self._sync_compute_stream()
            if self.device.type != "meta":
                cool_wids = list(wids) + self._resident_adapter_wids_to_cool(
                    plan,
                    (w.full_name for u in units for w in u.weights),
                    overflow_units,
                )
                if cool_wids:
                    self.store._cool_entries(cool_wids)

    def _setup_mailbox(self, overflow: Sequence[_Unit]) -> None:
        if not overflow or self.device.type == "meta":
            return
        if self._mb is not None and self._mb.is_open:
            return
        max_w = max(
            (w.gpu_bytes for u in overflow for w in u.weights),
            default=_BLOCK_MAILBOX_CHUNK_BYTES,
        )
        chunk_bytes = align_up(min(_BLOCK_MAILBOX_CHUNK_BYTES, max(64, max_w)), 64)
        self._mb_chunk_bytes = chunk_bytes
        self._mb = _MailboxHandle(
            self.store,
            self.device,
            num_slots=2,
            max_items=_BLOCK_MAILBOX_MAX_ITEMS,
            max_slabs=1,
            slab_max_bytes=(chunk_bytes,),
            max_bounce_items=_BLOCK_MAILBOX_MAX_ITEMS,
            enable_evict=False,
        )

    def invalidate_idle_slots(self, *, clear_readers: bool = False) -> None:
        with self._slot_lock:
            for pool in self._slots_by_layout.values():
                for s in pool:
                    if not s.in_use:
                        s.resident = None
                        if clear_readers:
                            s.has_reader = False

    def close_mailbox(self) -> None:
        try:
            if self._mb is not None:
                self._mb.close()
                self._mb = None
        finally:
            self.invalidate_idle_slots(clear_readers=True)
            with self._slot_lock:
                self._graph_captured = False
                self._was_capturing = False

    def _graph_stage_batch(
        self,
        wids: Sequence[int],
        bufs: Sequence[torch.Tensor],
        stream: int,
    ) -> None:
        if not wids:
            return
        mb = self._mb
        if mb is None or not mb.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded ModelLoader capture.")
        mb.check_error()
        copy_obj = self._streams.copy
        stream_ctx: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(copy_obj)
            if copy_obj is not None and stream == int(copy_obj.cuda_stream)
            else contextlib.nullcontext()
        )
        chunk_bytes = self._mb_chunk_bytes
        with torch.inference_mode(False), _device_ctx(self.device), stream_ctx:
            for wid, buf in zip(wids, bufs, strict=True):
                mb.fetch_chunked_tensor(wid, buf, chunk_bytes, keep_alive=(self._guard,))

    def _setup_overflow_slots(self, overflow: Sequence[_Unit]) -> None:
        for unit in overflow:
            _restore_unit_meta(unit)
        self._slots_by_layout.clear()
        if not overflow:
            return
        self._streams.ensure_cuda()
        by_layout: dict[tuple[object, ...], list[_Unit]] = {}
        for unit in overflow:
            by_layout.setdefault(unit.layout_key, []).append(unit)
        with _device_ctx(self.device):
            for key, grp in by_layout.items():
                count = min(self._num_block_buffers, len(grp))
                self._slots_by_layout[key] = [
                    _allocate_slot(grp[0], self.device, create_events=True) for _ in range(count)
                ]
        self._setup_mailbox(overflow)

    # --- Step-boundary load, resize, adapter refresh, and teardown ----------

    def validate_all_cpu_slots(self) -> None:
        units = (
            ([self._resident_unit] if self._resident_unit is not None else [])
            + self._offload_units
        )
        for unit in units:
            for w in unit.weights:
                if w.quantized is not None:
                    validate_cpu_slots_if_required(self.store, w.quantized)

    def load_units(self, pinned_count: int, *, plan: _AdapterPlan) -> None:
        overflow = self._offload_units[pinned_count:]
        to_load = (
            [self._resident_unit] if self._resident_unit is not None else []
        ) + self._offload_units[:pinned_count]
        if to_load:
            self._load_resident_units(to_load, plan=plan, overflow_units=overflow)
        elif overflow:
            self._sync_compute_stream()
        self._setup_overflow_slots(overflow)

    def commit_layout(self, pinned_count: int, *, clear_dirty: bool = False) -> None:
        if clear_dirty:
            self._dirty_resident_params.clear()
        self._num_resident = pinned_count
        self._streamed_by_mod_id = {id(u.module): u for u in self._offload_units[pinned_count:]}

    def prealloc_resident_range(
        self, old_k: int, new_k: int, *, plan: _AdapterPlan
    ) -> dict[int, _BlockBuffer]:
        prealloc: dict[int, _BlockBuffer] = {}
        with _device_ctx(self.device):
            for unit in self._offload_units[old_k:new_k]:
                prealloc[unit.unit_id] = _allocate_slot(unit, self.device, plan=plan)
        return prealloc

    def resize_units(
        self,
        old_k: int,
        new_k: int,
        *,
        plan: _AdapterPlan,
        preallocated: Mapping[int, _BlockBuffer] | None,
    ) -> None:
        if new_k < old_k:
            for unit in self._offload_units[new_k:old_k]:
                self._resident_slots.pop(unit.unit_id, None)
        elif new_k > old_k:
            self._load_resident_units(
                self._offload_units[old_k:new_k],
                plan=plan,
                overflow_units=self._offload_units[new_k:],
                preallocated=preallocated,
            )
        self._setup_overflow_slots(self._offload_units[new_k:])

    def quiesce_streams(self, *, invalidate_slots: bool = False) -> None:
        self._streams.sync_all()
        self._drain_pending_tickets()
        if invalidate_slots:
            self.invalidate_idle_slots(clear_readers=True)

    def clear_streaming_slots(self) -> None:
        self._slots_by_layout.clear()

    def all_weight_ids(self) -> list[int]:
        wids: list[int] = []
        if self._resident_unit is not None:
            wids.extend(self._resident_unit.flat_weight_ids)
        for unit in self._offload_units:
            wids.extend(unit.flat_weight_ids)
        return wids

    def unload_units(self) -> None:
        self._resident_slots.clear()
        self._streamed_by_mod_id.clear()
        self._dirty_resident_params.clear()
        self._num_resident = 0
        if self._resident_unit is not None:
            _restore_unit_meta(self._resident_unit)
        for unit in self._offload_units:
            _restore_unit_meta(unit)
        if self.device.type != "meta":
            self.store._cool_entries(self.all_weight_ids())

    def unregister_owned_mem(self) -> None:
        self._owned_mem.unregister_all()

    def _prepare_dirty_resident_units(
        self,
        new_plan: _AdapterPlan,
        dirty_params: frozenset[str] | set[str],
    ) -> tuple[list[int], list[torch.Tensor], list[tuple[_Unit, _BlockBuffer, list[int]]]]:
        is_meta_dev = self.device.type == "meta"
        wids: list[int] = []
        bufs: list[torch.Tensor] = []
        dirty_units: list[tuple[_Unit, _BlockBuffer, list[int]]] = []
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
                    bufs.append(buf)
            if dirty_idxs:
                dirty_units.append((unit, slot, dirty_idxs))
        return wids, bufs, dirty_units

    def _refresh_resident_adapters(
        self,
        new_plan: _AdapterPlan,
        affected_params: frozenset[str] | set[str],
    ) -> None:
        dirty_params = affected_params | self._dirty_resident_params
        # Mark touched params dirty before mutating so a mid-merge error recovers cleanly.
        self._dirty_resident_params.update(dirty_params)
        with torch.inference_mode(False), _device_ctx(self.device):
            wids, bufs, dirty_units = self._prepare_dirty_resident_units(new_plan, dirty_params)
            if self.device.type == "meta":
                return
            stream = self._streams.compute_handle()
            self._transfer_buffers(wids, bufs, stream=stream, sync=True)
            for unit, slot, dirty_idxs in dirty_units:
                for idx in dirty_idxs:
                    w = unit.weights[idx]
                    self._apply_weight_post_copy(w, idx, slot, new_plan, stream)
                    set_targets(w.targets, slot.active_tensors[idx])
            self._drain_pending_tickets()
            self._sync_compute_stream()
            cool_wids = list(wids) + self._resident_adapter_wids_to_cool(
                new_plan,
                (unit.weights[idx].full_name for unit, _, dirty_idxs in dirty_units for idx in dirty_idxs),
                tuple(self._streamed_by_mod_id.values()),
            )
            if cool_wids:
                self.store._cool_entries(cool_wids)

    def apply_adapter_change(
        self,
        new_plan: _AdapterPlan,
        affected_params: frozenset[str] | set[str],
        *,
        loaded: bool,
    ) -> None:
        """Quiesce offloaded slots, refresh resident weights for `new_plan`, and restore mailbox."""
        if not loaded:
            self._dirty_resident_params.clear()
            return
        closed_ok = False
        try:
            if self._mb is not None and self._mb.is_open:
                self.close_mailbox()
                self._drain_pending_tickets()
            elif self.is_offloaded:
                self.quiesce_streams(invalidate_slots=True)
            closed_ok = True
            if self._resident_slots:
                self._refresh_resident_adapters(new_plan, affected_params)
        finally:
            if closed_ok and self.is_offloaded:
                self._setup_mailbox(list(self._streamed_by_mod_id.values()))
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
            not self.store.runtime.is_stream_capturing(copy_s)
            if self._streams.copy is not None
            else not self._was_capturing
        )
        if not new_capture:
            return
        self.invalidate_idle_slots(clear_readers=True)
        with self._slot_lock:
            self._graph_captured = True
            self._was_capturing = True
        self._streams.fork_copy_from_compute()

    def enter_stream_scope(self) -> None:
        with self._slot_lock:
            outermost = self._stream_scope_depth == 0
            self._stream_scope_depth += 1
        if not outermost:
            return
        with _device_ctx(self.device):
            capturing = self.store.runtime.is_stream_capturing(self._streams.compute_handle())
        if capturing:
            if self._streams.copy is None:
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
        if self._streams.copy is not None:
            with _device_ctx(self.device):
                copy_capturing = self.store.runtime.is_stream_capturing(self._streams.copy_handle())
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

    def _claim_slot_for_enter(self, unit: _Unit, key: tuple[int, int]) -> tuple[_BlockBuffer, bool]:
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
    ) -> _BlockBuffer | None:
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
        self, unit: _Unit, slot: _BlockBuffer, plan: _AdapterPlan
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
        slot: _BlockBuffer,
        unit: _Unit,
        key: tuple[int, int],
        copy_s: int,
        *,
        plan: _AdapterPlan,
        wait_compute: bool,
        mark_in_use: bool,
        capturing: bool,
    ) -> None:
        # `slot` is exclusively reserved (`in_use=True`, `resident=None`) by `_claim_slot_*`.
        try:
            copy_obj = self._streams.copy
            if copy_obj is not None:
                if slot.has_reader and slot.reader_event is not None:
                    copy_obj.wait_event(slot.reader_event)
                if not capturing and self._graph_captured:
                    self._streams.fork_copy_from_compute()
            stage_wids, stage_ptrs, prestaged = self._build_stage_batch(unit, slot, plan)
            slot_raws = [buf for raws in slot.raw_by_weight for buf in raws]
            _transfer_tensors(
                self.store,
                stage_wids,
                slot_raws,
                device=self.device,
                stream=copy_s,
                ptrs=stage_ptrs,
                stage_fn=self._graph_stage_batch if capturing else None,
                on_ticket=lambda tk, bufs: self._record_ticket(copy_s, tk, bufs),
            )
            self._run_post_copy_ops(
                unit,
                slot,
                copy_s,
                plan=plan,
                stage_fn=self._graph_stage_batch if capturing else None,
                prestaged_value_idxs=prestaged,
            )
            if copy_obj is not None and slot.ready_event is not None:
                slot.ready_event.record(copy_obj)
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

    def _release_slot(self, slot: _BlockBuffer, *, suppress_errors: bool = False) -> None:
        recorded = False
        try:
            with _device_ctx(self.device):
                if self._streams.copy is not None and slot.reader_event is not None:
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
        plan: _AdapterPlan,
        capturing: bool = False,
    ) -> None:
        if not next_units:
            return
        protected: set[int] = set()
        with _device_ctx(self.device):
            copy_s = self._streams.copy_handle()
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
        if self._mb is not None:
            self._mb.check_error()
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
        if self._mb is None or not self._mb.is_open:
            raise RuntimeError(
                "HostMailbox is not open for offloaded ModelLoader capture."
            )
        self._begin_capture_if_needed(copy_s)
        return eff_prefetch

    @contextlib.contextmanager
    def enter_module(
        self,
        module: nn.Module,
        *,
        plan: _AdapterPlan,
        prefetch_mods: tuple[nn.Module, ...] = (),
        allow_capture_prefetch: bool = False,
    ) -> Iterator[None]:
        if not self._streamed_by_mod_id:
            yield
            return

        unit = self._resolve_streamed_unit(module)
        raw_prefetch = self._resolve_prefetch_units(
            prefetch_mods, skip_unit_id=None if unit is None else unit.unit_id
        )
        slot: _BlockBuffer | None = None
        with _device_ctx(self.device):
            comp_s = self._streams.compute_handle()
            copy_s = self._streams.copy_handle()
            capturing = self.store.runtime.is_stream_capturing(comp_s)
            prefetch_units = self._prepare_enter(
                unit,
                raw_prefetch,
                copy_s=copy_s,
                capturing=capturing,
                allow_capture_prefetch=allow_capture_prefetch,
            )
            if unit is None:
                self._prefetch_units(prefetch_units, plan=plan, capturing=capturing)
            else:
                key = (unit.unit_id, plan.epoch)
                slot, is_hit = self._claim_slot_for_enter(unit, key)
                if is_hit:
                    try:
                        if self._streams.copy is not None and slot.ready_event is not None:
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
                        mark_in_use=True,
                        capturing=capturing,
                    )
                try:
                    self._install_slot(unit, slot)
                    self._prefetch_units(prefetch_units, plan=plan, capturing=capturing)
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
