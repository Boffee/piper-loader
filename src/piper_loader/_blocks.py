"""Internal resident + whole-block loader over `HostStore` and `BlockStreamPool`."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from ._block_stream import (
    BlockSpec,
    BlockStreamPool,
    BoundWeight,
    build_placeholder_meta,
    compute_block_buffer_bytes,
    restore_block_meta,
    unwrap_module,
)
from ._packing import ParameterTarget, run_best_effort, set_targets
from ._quantized import (
    allocate_quantized_buffers,
    build_meta_active_for_spec,
    build_quantized_metadata_key,
    compute_tensor_storage_bytes,
    register_quantized,
    transcode_staged_on_stream,
    validate_cpu_fields_if_required,
)
from ._staging import (
    EntryGuard,
    StreamPair,
    enter_device_context,
    register_source,
    transfer_tensors,
)
from .adapters import AdapterPlan, StagedParameterPlan, allocate_plan_staging, apply_staged_plan
from .checkpoint import CheckpointValue, FileTensor, QuantizedWeightSpec
from .host_store import HostStore

__all__ = [
    "BlockLoader",
    "BoundWeight",
    "EntryGuard",
    "bind_weight",
    "unwrap_module",
]


@dataclass
class _ResidentSlot:
    """One resident parameter's GPU storage (decoupled from ping-pong `_StreamBuffer`)."""

    weight: BoundWeight
    raw_buffers: tuple[torch.Tensor, ...]
    base_active: torch.Tensor | None
    active: torch.Tensor


@dataclass
class _LoadedBlocks:
    """Cohesive loaded GPU state for `BlockLoader` (`None` when unloaded)."""

    num_resident: int
    resident_slots: dict[str, _ResidentSlot]
    resident_blocks: dict[int, BlockSpec]
    stream_pool: BlockStreamPool | None
    dirty_parameters: set[str]


def _build_layout_key(weights: Sequence[BoundWeight]) -> tuple[object, ...]:
    parts: list[object] = []
    for weight in weights:
        q = weight.quantized
        q_key = (
            None
            if q is None
            else (
                q.spec.weight_type,
                q.resolved_active_type,
                q.field_names,
                q.field_shapes,
                q.field_dtypes,
                build_quantized_metadata_key(q.spec.metadata),
            )
        )
        parts.append((weight.relative_name, weight.shape, weight.dtype, weight.is_meta, q_key))
    return tuple(parts)


def _compute_streaming_bytes(blocks: Sequence[BlockSpec], buffers_per_layout: int) -> int:
    by_layout: dict[tuple[object, ...], list[BlockSpec]] = {}
    for block in blocks:
        by_layout.setdefault(block.layout_key, []).append(block)
    return sum(min(buffers_per_layout, len(g)) * g[0].streaming_vram_bytes for g in by_layout.values())


def _build_meta_tensor_for_value(value: CheckpointValue) -> torch.Tensor:
    if isinstance(value, QuantizedWeightSpec):
        return build_meta_active_for_spec(value)
    return torch.empty(tuple(value.shape), dtype=value.dtype, device="meta")


def _compute_slot_vram_bytes(slot: _ResidentSlot, *, is_meta_device: bool) -> int:
    if slot.base_active is not None:
        if slot.weight.is_meta:
            return 0 if slot.active.device.type == "meta" else compute_tensor_storage_bytes(slot.active)
        return slot.weight.vram_bytes
    return compute_tensor_storage_bytes(slot.active) if (is_meta_device or slot.active.device.type != "meta") else 0


def bind_weight(
    store: HostStore,
    *,
    full_name: str,
    relative_name: str,
    targets: tuple[ParameterTarget, ...],
    current_tensor: torch.Tensor,
    source: CheckpointValue | None,
) -> BoundWeight:
    ph_shape, ph_dtype = tuple(current_tensor.shape), current_tensor.dtype
    if source is None:
        return BoundWeight(
            full_name, relative_name, targets, ph_shape, ph_dtype, ph_shape, ph_dtype, 0, (), is_meta=True
        )
    if isinstance(source, (QuantizedWeightSpec, QuantizedWeight)):
        if isinstance(source, QuantizedWeightSpec):
            registered, shape, dtype = register_quantized(store, source), ph_shape, torch.uint8
        else:
            registered = register_quantized(store, QuantizedWeightSpec.from_weight(source))
            shape, dtype = tuple(source.shape), source.dtype
        return BoundWeight(
            full_name,
            relative_name,
            targets,
            shape,
            dtype,
            ph_shape,
            ph_dtype,
            registered.vram_bytes,
            registered.field_entry_ids,
            owned_memory_entry_ids=registered.owned_memory_entry_ids,
            quantized=registered,
        )
    shape = source.shape if isinstance(source, FileTensor) else tuple(source.shape)
    owned: list[int] = []
    entry_id = register_source(store, source, owned)
    return BoundWeight(
        full_name,
        relative_name,
        targets,
        shape,
        source.dtype,
        ph_shape,
        ph_dtype,
        source.nbytes,
        (entry_id,),
        owned_memory_entry_ids=tuple(owned),
    )


def _allocate_base_weight(
    weight: BoundWeight, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    if weight.quantized is not None:
        raw_map, active = allocate_quantized_buffers(weight.quantized, device)
        return tuple(raw_map[name] for name in weight.quantized.field_names), active
    if weight.is_meta:
        return (), torch.empty(weight.shape, dtype=weight.dtype, device="meta")
    buffer = torch.empty(weight.shape, dtype=weight.dtype, device=device)
    return (buffer,), buffer


def _compute_block_streaming_vram_bytes(weights: Sequence[BoundWeight]) -> int:
    extra_active_bytes = 0
    for weight in weights:
        if weight.quantized is not None:
            raw_bytes = sum(
                math.prod(shape) * dtype.itemsize
                for shape, dtype in zip(weight.quantized.field_shapes, weight.quantized.field_dtypes, strict=True)
            )
            extra_active_bytes += max(0, weight.vram_bytes - raw_bytes)
    return compute_block_buffer_bytes(weights) + extra_active_bytes


def _build_block(block_id: int, module: nn.Module, weights: Sequence[BoundWeight]) -> BlockSpec:
    return BlockSpec(
        block_id=block_id,
        module=module,
        layout_key=_build_layout_key(weights),
        weights=tuple(weights),
        flat_entry_ids=tuple(eid for w in weights for eid in w.entry_ids),
        vram_bytes=sum(w.vram_bytes for w in weights),
        streaming_vram_bytes=_compute_block_streaming_vram_bytes(weights),
    )


class BlockLoader:
    """Resident + sequential whole-block ping-pong streaming loader over `HostStore` + `HostMailbox`."""

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        *,
        root_model: nn.Module,
        resident_weights: Sequence[BoundWeight],
        offload_blocks: Sequence[tuple[nn.Module, Sequence[BoundWeight]]],
        known_model_modules: frozenset[int],
        num_block_buffers: int,
        guard: EntryGuard,
    ) -> None:
        self.store, self.device = store, device
        self._guard = guard
        self._num_block_buffers = num_block_buffers
        self._known_model_modules = known_model_modules
        self._streams = StreamPair(device)
        self._stats: dict[str, int] = {"hits": 0, "misses": 0, "prefetches": 0, "evictions": 0}

        next_id = 0
        self._resident_block: BlockSpec | None = None
        if resident_weights:
            self._resident_block = _build_block(next_id, root_model, resident_weights)
            next_id += 1
        built_offload: list[BlockSpec] = []
        offload_weights: dict[str, BoundWeight] = {}
        for module, weights in offload_blocks:
            if weights:
                block = _build_block(next_id, module, weights)
                built_offload.append(block)
                for weight in block.weights:
                    offload_weights[weight.full_name] = weight
                next_id += 1
        self._offload_blocks: tuple[BlockSpec, ...] = tuple(built_offload)
        self._offload_weights_by_name: Mapping[str, BoundWeight] = MappingProxyType(offload_weights)
        self._state: _LoadedBlocks | None = None
        self._closed = False

    def validate_value_target(self, parameter_name: str, value: CheckpointValue) -> None:
        """Fail fast on adapter `value` entries incompatible with offloaded block layouts."""
        weight = self._offload_weights_by_name.get(parameter_name)
        if weight is None or weight.is_meta:
            return
        if weight.quantized is not None or isinstance(value, QuantizedWeightSpec):
            raise ValueError(
                f"Complete-value adapter entry for offloaded concrete parameter {parameter_name!r} "
                "cannot replace or introduce a quantized weight; keep the parameter resident "
                "(outside offload_blocks=) or bind it as a meta (`None`) placeholder."
            )
        if tuple(value.shape) != weight.shape or value.dtype is not weight.dtype:
            raise ValueError(
                f"Complete-value adapter entry for offloaded concrete parameter {parameter_name!r} "
                f"must match base shape {weight.shape} and dtype {weight.dtype}; got shape "
                f"{tuple(value.shape)} and dtype {value.dtype}. Keep the parameter resident "
                "(outside offload_blocks=) for shape- or dtype-changing replacements."
            )

    # --- Sizing and status --------------------------------------------------

    @property
    def base_vram_bytes(self) -> int:
        return 0 if self._resident_block is None else self._resident_block.vram_bytes

    def compute_vram_bytes(self, num_resident: int) -> int:
        return (
            self.base_vram_bytes
            + sum(b.vram_bytes for b in self._offload_blocks[:num_resident])
            + _compute_streaming_bytes(self._offload_blocks[num_resident:], self._num_block_buffers)
        )

    @property
    def full_vram_bytes(self) -> int:
        return self.base_vram_bytes + sum(b.vram_bytes for b in self._offload_blocks)

    @property
    def min_vram_bytes(self) -> int:
        return min(self.compute_vram_bytes(nr) for nr in range(len(self._offload_blocks) + 1))

    @property
    def vram_bytes(self) -> int:
        state = self._state
        if state is None:
            return 0
        is_meta = self.device.type == "meta"
        resident_bytes = sum(_compute_slot_vram_bytes(s, is_meta_device=is_meta) for s in state.resident_slots.values())
        streaming_bytes = (
            _compute_streaming_bytes(self._offload_blocks[state.num_resident :], self._num_block_buffers)
            if state.stream_pool is not None
            else 0
        )
        return resident_bytes + streaming_bytes

    @property
    def stream_pool(self) -> BlockStreamPool | None:
        return None if self._state is None else self._state.stream_pool

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and self._state.stream_pool is not None

    @property
    def has_active_stream(self) -> bool:
        return self.stream_pool is not None and self.stream_pool.has_active_stream()

    @property
    def active_stream_label(self) -> str:
        return "a streamed block"

    @property
    def num_resident_blocks(self) -> int:
        return 0 if self._state is None else self._state.num_resident

    @property
    def num_streamed_blocks(self) -> int:
        return 0 if self.stream_pool is None else self.stream_pool.num_streamed_blocks

    @property
    def num_offload_blocks(self) -> int:
        return len(self._offload_blocks)

    @property
    def needs_adapter_refresh(self) -> bool:
        state = self._state
        if state is None:
            return False
        pool = state.stream_pool
        return bool(state.dirty_parameters) or (pool is not None and pool.can_use_mailbox and not pool.has_open_mailbox)

    def snapshot_stats(self) -> dict[str, int]:
        return dict(self._stats)

    def plan_num_resident(self, block_budget: int) -> int:
        num_blocks = len(self._offload_blocks)
        resident_bytes = self.base_vram_bytes + sum(b.vram_bytes for b in self._offload_blocks)
        if resident_bytes <= block_budget:
            return num_blocks
        for candidate in range(num_blocks - 1, -1, -1):
            resident_bytes -= self._offload_blocks[candidate].vram_bytes
            streaming = _compute_streaming_bytes(self._offload_blocks[candidate:], self._num_block_buffers)
            if resident_bytes + streaming <= block_budget:
                return candidate
        return 0

    # --- Device, stream, and resident-loading helpers -----------------------

    def _synchronize_compute_stream(self) -> None:
        if self.device.type == "cuda":
            with enter_device_context(self.device):
                torch.cuda.current_stream(self.device).synchronize()

    def _collect_resident_adapter_entry_ids_to_cool(
        self, plan: AdapterPlan, resident_names: Iterable[str], overflow_blocks: Sequence[BlockSpec]
    ) -> list[int]:
        adapter_ids = plan.collect_entry_ids(resident_names)
        if not adapter_ids or not overflow_blocks:
            return adapter_ids
        streamed = set(plan.collect_entry_ids(w.full_name for b in overflow_blocks for w in b.weights))
        return [eid for eid in adapter_ids if eid not in streamed]

    def _apply_resident_slots(
        self, slots: Sequence[_ResidentSlot], *, plan: AdapterPlan, overflow_blocks: Sequence[BlockSpec]
    ) -> None:
        if not slots:
            return
        with torch.inference_mode(False), enter_device_context(self.device):
            if self.device.type == "meta":
                for slot in slots:
                    set_targets(slot.weight.targets, slot.active)
                return

            stream = self._streams.get_compute_handle()
            base_entry_ids: list[int] = []
            all_entry_ids: list[int] = []
            all_buffers: list[torch.Tensor] = []
            staged_by_name: dict[str, StagedParameterPlan] = {}

            for slot in slots:
                if slot.raw_buffers:
                    for eid, raw_buf in zip(slot.weight.entry_ids, slot.raw_buffers, strict=True):
                        base_entry_ids.append(eid)
                        all_entry_ids.append(eid)
                        all_buffers.append(raw_buf)
                if (parameter_plan := plan.per_parameter.get(slot.weight.full_name)) is not None:
                    staged, a_ids, a_bufs = allocate_plan_staging(parameter_plan, self.device)
                    staged_by_name[slot.weight.full_name] = staged
                    all_entry_ids.extend(a_ids)
                    all_buffers.extend(a_bufs)

            transfer_tensors(
                self.store,
                all_entry_ids,
                all_buffers,
                device=self.device,
                stream=stream,
                guard=self._guard,
                keep_alive=all_buffers,
                synchronize=True,
            )
            for slot in slots:
                weight = slot.weight
                parameter_plan = plan.per_parameter.get(weight.full_name)
                if parameter_plan is None or parameter_plan.value is None:
                    assert slot.base_active is not None
                    slot.active = slot.base_active
                    if weight.quantized is not None:
                        raw_map = dict(zip(weight.quantized.field_names, slot.raw_buffers, strict=True))
                        transcode_staged_on_stream(weight.quantized, raw_map, slot.base_active)
                if parameter_plan is not None:
                    slot.active = apply_staged_plan(
                        slot.active, parameter_plan, staged_by_name[weight.full_name], device=self.device
                    )
                set_targets(weight.targets, slot.active)
            self._synchronize_compute_stream()
            cool_ids = base_entry_ids + self._collect_resident_adapter_entry_ids_to_cool(
                plan, (s.weight.full_name for s in slots), overflow_blocks
            )
            if cool_ids:
                self.store._cool_entries(cool_ids)

    def _allocate_resident_slot(self, weight: BoundWeight, *, plan: AdapterPlan) -> _ResidentSlot:
        parameter_plan = plan.per_parameter.get(weight.full_name)
        if parameter_plan is not None and parameter_plan.value is not None:
            active = (
                _build_meta_tensor_for_value(parameter_plan.value.source)
                if self.device.type == "meta"
                else torch.empty((), dtype=weight.dtype, device="meta")
            )
            return _ResidentSlot(weight, (), None, active)
        raws, active = _allocate_base_weight(weight, self.device)
        return _ResidentSlot(weight, raws, active, active)

    def _load_resident_blocks(
        self,
        state: _LoadedBlocks,
        blocks: Sequence[BlockSpec],
        *,
        plan: AdapterPlan,
        overflow_blocks: Sequence[BlockSpec] = (),
    ) -> None:
        if not blocks:
            return
        new_slots: list[_ResidentSlot] = []
        with torch.inference_mode(False), enter_device_context(self.device):
            for block in blocks:
                for weight in block.weights:
                    slot = self._allocate_resident_slot(weight, plan=plan)
                    state.resident_slots[weight.full_name] = slot
                    new_slots.append(slot)
                state.resident_blocks[block.block_id] = block
        self._apply_resident_slots(new_slots, plan=plan, overflow_blocks=overflow_blocks)

    def _open_stream_pool(self, overflow: Sequence[BlockSpec], *, plan: AdapterPlan) -> BlockStreamPool | None:
        if not overflow:
            return None
        return BlockStreamPool(
            self.store,
            self.device,
            self._streams,
            self._guard,
            overflow,
            plan=plan,
            known_model_modules=self._known_model_modules,
            num_block_buffers=self._num_block_buffers,
            stats=self._stats,
        )

    # --- Step-boundary load, resize, adapter refresh, and teardown ----------

    def validate_all_cpu_fields(self) -> None:
        all_blocks = ([self._resident_block] if self._resident_block is not None else []) + list(self._offload_blocks)
        for block in all_blocks:
            for weight in block.weights:
                if weight.quantized is not None:
                    validate_cpu_fields_if_required(self.store, weight.quantized)

    def load(self, num_resident: int, *, plan: AdapterPlan) -> None:
        if self._state is not None or self._guard.has_pending_tickets():
            self.unload()
        overflow = self._offload_blocks[num_resident:]
        to_load = ([self._resident_block] if self._resident_block is not None else []) + list(
            self._offload_blocks[:num_resident]
        )
        state = _LoadedBlocks(num_resident, {}, {}, None, set())
        self._state = state
        if to_load:
            self._load_resident_blocks(state, to_load, plan=plan, overflow_blocks=overflow)
        elif overflow:
            self._synchronize_compute_stream()
        state.stream_pool = self._open_stream_pool(overflow, plan=plan)

    def resize(self, new_num_resident: int, *, plan: AdapterPlan) -> None:
        state = self._state
        assert state is not None
        old_num_resident = state.num_resident
        if new_num_resident == old_num_resident:
            return
        # Free old streaming pool before allocating newly resident blocks to lower peak VRAM.
        if state.stream_pool is not None:
            pool, state.stream_pool = state.stream_pool, None
            pool.close_mailbox()
        overflow = self._offload_blocks[new_num_resident:]
        if new_num_resident < old_num_resident:
            for block in self._offload_blocks[new_num_resident:old_num_resident]:
                state.resident_blocks.pop(block.block_id, None)
                for weight in block.weights:
                    state.resident_slots.pop(weight.full_name, None)
        else:
            self._load_resident_blocks(
                state, self._offload_blocks[old_num_resident:new_num_resident], plan=plan, overflow_blocks=overflow
            )
        state.num_resident = new_num_resident
        state.stream_pool = self._open_stream_pool(overflow, plan=plan)

    def _drain_streams(self, *, invalidate_buffers: bool = False) -> None:
        self._streams.synchronize_all()
        self._guard.drain_tickets()
        if invalidate_buffers and (pool := self.stream_pool) is not None:
            pool.invalidate_idle_buffers(clear_readers=True)

    def drain(self) -> None:
        if self._closed:
            return
        state = self._state
        if state is None and not self._guard.has_pending_tickets():
            return
        steps: list[Callable[[], object]] = [self._drain_streams]
        if state is not None and state.stream_pool is not None:
            steps.insert(0, state.stream_pool.drain_mailbox)
        run_best_effort(steps)

    def collect_all_entry_ids(self) -> list[int]:
        entry_ids = list(self._resident_block.flat_entry_ids) if self._resident_block is not None else []
        for block in self._offload_blocks:
            entry_ids.extend(block.flat_entry_ids)
        return entry_ids

    def collect_offloaded_entry_groups(self) -> list[list[int]]:
        """Return per-block active entry ID groups for streamed overflow blocks."""
        pool = self.stream_pool
        return [] if pool is None else pool.collect_offloaded_entry_groups()

    def unload(self) -> None:
        state = self._state
        if state is None:
            if self._guard.has_pending_tickets():
                self._drain_streams()
            return

        quiesced = True

        def _close_mailbox() -> None:
            nonlocal quiesced
            assert state.stream_pool is not None
            try:
                state.stream_pool.close_mailbox()
            except BaseException:
                quiesced = False
                raise

        def _drain() -> None:
            nonlocal quiesced
            try:
                self._drain_streams()
            except BaseException:
                quiesced = False
                raise

        def _clear_state() -> None:
            if not quiesced:
                return
            self._state = None
            if self._resident_block is not None:
                restore_block_meta(self._resident_block)
            for block in self._offload_blocks:
                restore_block_meta(block)
            if self.device.type != "meta":
                self.store._cool_entries(self.collect_all_entry_ids())

        steps: list[Callable[[], object]] = [_drain, _clear_state]
        if state.stream_pool is not None:
            steps.insert(0, _close_mailbox)
        run_best_effort(steps)

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.unload()
        finally:
            self._closed = True

    def _refresh_resident_adapters(
        self, state: _LoadedBlocks, new_plan: AdapterPlan, affected_parameters: frozenset[str] | set[str]
    ) -> None:
        dirty_parameters = affected_parameters | state.dirty_parameters
        # Mark touched parameters dirty before mutating so a mid-merge error recovers cleanly.
        state.dirty_parameters.update(dirty_parameters)
        is_meta = self.device.type == "meta"
        dirty_slots: list[_ResidentSlot] = []
        with torch.inference_mode(False), enter_device_context(self.device):
            for name in dirty_parameters:
                if (slot := state.resident_slots.get(name)) is None:
                    continue
                weight = slot.weight
                parameter_plan = new_plan.per_parameter.get(name)
                if parameter_plan is not None and parameter_plan.value is not None:
                    placeholder = (
                        _build_meta_tensor_for_value(parameter_plan.value.source)
                        if is_meta
                        else build_placeholder_meta(weight)
                    )
                    slot.raw_buffers, slot.base_active, slot.active = (), None, placeholder
                    set_targets(weight.targets, placeholder)
                elif slot.base_active is None:
                    placeholder = build_placeholder_meta(weight)
                    slot.active = placeholder
                    set_targets(weight.targets, placeholder)
                    slot.raw_buffers, slot.base_active = _allocate_base_weight(weight, self.device)
                    slot.active = slot.base_active
                elif is_meta:
                    slot.active = slot.base_active
                dirty_slots.append(slot)
        overflow = () if state.stream_pool is None else state.stream_pool.overflow_blocks
        self._apply_resident_slots(dirty_slots, plan=new_plan, overflow_blocks=overflow)

    def apply_adapter_change(
        self, new_plan: AdapterPlan, affected_parameters: frozenset[str] | set[str], *, loaded: bool
    ) -> None:
        """Quiesce offloaded buffers, refresh resident weights for `new_plan`, and restore mailbox."""
        state = self._state
        if not loaded or state is None:
            if state is not None:
                state.dirty_parameters.clear()
            if self._guard.has_pending_tickets():
                self._guard.drain_tickets()
            return
        pool = state.stream_pool
        previous_plan = None if pool is None else pool.active_plan
        closed_ok = False
        refreshed_ok = False
        try:
            if pool is not None:
                if pool.has_open_mailbox:
                    pool.close_mailbox()
                    self._guard.drain_tickets()
                else:
                    self._drain_streams(invalidate_buffers=True)
            closed_ok = True
            if state.resident_slots:
                self._refresh_resident_adapters(state, new_plan, affected_parameters)
            refreshed_ok = True
        finally:
            if closed_ok and pool is not None:
                reopen_plan = new_plan if refreshed_ok else previous_plan
                if reopen_plan is not None:
                    pool.open_mailbox(reopen_plan)
        state.dirty_parameters.clear()
