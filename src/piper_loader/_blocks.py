"""Internal resident + whole-block loader over `HostStore` and `BlockStreamer`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from ._adapters import AdapterPlan
from ._block_layout import (
    BlockBuffer,
    BlockSpec,
    BoundWeight,
    allocate_base_weight,
    build_placeholder_meta,
    collect_block_entry_ids,
    compute_block_streaming_vram_bytes,
    install_buffer,
    record_ticket,
    restore_block_meta,
    unwrap_module,
)
from ._block_stream import BlockStreamer
from ._packing import ParameterTarget, align_up, run_best_effort, set_targets
from ._quantized import (
    build_meta_active_for_spec,
    compute_tensor_storage_bytes,
    register_quantized,
    validate_cpu_slots_if_required,
)
from ._staging import (
    EntryGuard,
    StreamPair,
    enter_device_context,
    register_source,
    transfer_tensors,
)
from .checkpoint import CheckpointValue, FileTensor, QuantizedWeightSpec
from .host_store import HostStore

__all__ = [
    "BlockLoader",
    "BoundWeight",
    "EntryGuard",
    "bind_weight",
    "unwrap_module",
]


def _build_layout_key(weights: Sequence[BoundWeight]) -> tuple[object, ...]:
    parts: list[object] = []
    for weight in weights:
        quantized = weight.quantized
        quantized_key = (
            None
            if quantized is None
            else (
                quantized.spec.weight_type,
                quantized.resolved_active_type,
                quantized.slot_names,
                quantized.slot_shapes,
                quantized.slot_dtypes,
                tuple(sorted((key, repr(value)) for key, value in quantized.spec.metadata.items())),
            )
        )
        parts.append((weight.relative_name, weight.shape, weight.dtype, weight.is_meta, quantized_key))
    return tuple(parts)


def _compute_streaming_bytes(blocks: Sequence[BlockSpec], buffers_per_layout: int) -> int:
    by_layout: dict[tuple[object, ...], list[BlockSpec]] = {}
    for block in blocks:
        by_layout.setdefault(block.layout_key, []).append(block)
    return sum(
        min(buffers_per_layout, len(group)) * group[0].streaming_vram_bytes
        for group in by_layout.values()
    )


def _build_meta_tensor_for_value(value: CheckpointValue) -> torch.Tensor:
    if isinstance(value, QuantizedWeightSpec):
        return build_meta_active_for_spec(value)
    return torch.empty(tuple(value.shape), dtype=value.dtype, device="meta")


def _allocate_resident_buffer(
    block: BlockSpec,
    device: torch.device,
    *,
    plan: AdapterPlan,
) -> BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    raw_pointers: list[int] = []
    base_active_tensors: list[torch.Tensor | None] = []
    active_tensors: list[torch.Tensor] = []
    with torch.inference_mode(False):
        for weight in block.weights:
            parameter_plan = plan.per_parameter.get(weight.full_name)
            if parameter_plan is not None and parameter_plan.value is not None:
                raw_by_weight.append(())
                base_active_tensors.append(None)
                active_tensors.append(
                    _build_meta_tensor_for_value(parameter_plan.value.source)
                    if device.type == "meta"
                    else torch.empty((), dtype=weight.dtype, device="meta")
                )
            else:
                raws, active = allocate_base_weight(weight, device)
                raw_by_weight.append(raws)
                raw_pointers.extend(int(tensor.data_ptr()) for tensor in raws)
                base_active_tensors.append(active)
                active_tensors.append(active)
    return BlockBuffer(
        raw_by_weight=raw_by_weight,
        raw_pointers=tuple(raw_pointers),
        base_active_tensors=base_active_tensors,
        active_tensors=active_tensors,
    )


def _compute_buffer_vram_bytes(
    block: BlockSpec, buffer: BlockBuffer, *, is_meta_device: bool
) -> int:
    total = 0
    for weight, base_active, active in zip(
        block.weights, buffer.base_active_tensors, buffer.active_tensors, strict=True
    ):
        if base_active is not None:
            if weight.is_meta:
                if active.device.type != "meta":
                    total += compute_tensor_storage_bytes(active)
            else:
                total += weight.vram_bytes
        elif is_meta_device or active.device.type != "meta":
            total += compute_tensor_storage_bytes(active)
    return total


def bind_weight(
    store: HostStore,
    *,
    full_name: str,
    relative_name: str,
    targets: tuple[ParameterTarget, ...],
    current_tensor: torch.Tensor,
    source: CheckpointValue | None,
) -> BoundWeight:
    placeholder_shape, placeholder_dtype = tuple(current_tensor.shape), current_tensor.dtype
    if source is None:
        return BoundWeight(
            full_name,
            relative_name,
            targets,
            placeholder_shape,
            placeholder_dtype,
            placeholder_shape,
            placeholder_dtype,
            0,
            (),
            is_meta=True,
        )
    if isinstance(source, (QuantizedWeightSpec, QuantizedWeight)):
        if isinstance(source, QuantizedWeightSpec):
            registered, shape, dtype = register_quantized(store, source), placeholder_shape, torch.uint8
        else:
            registered, shape, dtype = (
                register_quantized(store, QuantizedWeightSpec.from_weight(source)),
                tuple(source.shape),
                source.dtype,
            )
        return BoundWeight(
            full_name,
            relative_name,
            targets,
            shape,
            dtype,
            placeholder_shape,
            placeholder_dtype,
            registered.vram_bytes,
            registered.slot_entry_ids,
            owned_memory_entry_ids=registered.owned_memory_entry_ids,
            quantized=registered,
        )
    shape, dtype, nbytes = (
        (source.shape, source.dtype, source.nbytes)
        if isinstance(source, FileTensor)
        else (tuple(source.shape), source.dtype, source.nbytes)
    )
    owned: list[int] = []
    entry_id = register_source(store, source, owned)
    return BoundWeight(
        full_name,
        relative_name,
        targets,
        shape,
        dtype,
        placeholder_shape,
        placeholder_dtype,
        nbytes,
        (entry_id,),
        owned_memory_entry_ids=tuple(owned),
    )


def _build_block(block_id: int, module: nn.Module, weights: Sequence[BoundWeight]) -> BlockSpec:
    return BlockSpec(
        block_id=block_id,
        module=module,
        layout_key=_build_layout_key(weights),
        weights=tuple(weights),
        flat_entry_ids=tuple(entry_id for weight in weights for entry_id in weight.entry_ids),
        vram_bytes=sum(weight.vram_bytes for weight in weights),
        streaming_vram_bytes=compute_block_streaming_vram_bytes(weights),
    )


class BlockLoader:
    """Resident + sequential whole-block ping-pong streaming loader over `HostStore` + `HostMailbox`."""

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        *,
        num_block_buffers: int,
        guard: EntryGuard,
    ) -> None:
        self.store = store
        self.device = device
        self._guard = guard
        self._num_block_buffers = num_block_buffers
        self._streams = StreamPair(device)
        self.streamer = BlockStreamer(
            store, device, self._streams, guard, num_block_buffers=num_block_buffers
        )

        self._resident_block: BlockSpec | None = None
        self._offload_blocks: list[BlockSpec] = []
        self._offload_weights_by_name: dict[str, BoundWeight] = {}

        self._resident_buffers: dict[int, tuple[BlockSpec, BlockBuffer]] = {}
        self._num_resident = 0
        self._dirty_resident_parameters: set[str] = set()
        self._closed = False

    def configure_blocks(
        self,
        root_model: nn.Module,
        resident_weights: Sequence[BoundWeight],
        offload_blocks: Sequence[tuple[nn.Module, Sequence[BoundWeight]]],
        *,
        known_model_modules: frozenset[int],
    ) -> None:
        self.streamer.set_known_model_modules(known_model_modules)
        next_block_id = 0
        if resident_weights:
            self._resident_block = _build_block(next_block_id, root_model, resident_weights)
            next_block_id += 1
        for module, weights in offload_blocks:
            if weights:
                block = _build_block(next_block_id, module, weights)
                self._offload_blocks.append(block)
                for weight in block.weights:
                    self._offload_weights_by_name[weight.full_name] = weight
                next_block_id += 1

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
            + sum(block.vram_bytes for block in self._offload_blocks[:num_resident])
            + _compute_streaming_bytes(self._offload_blocks[num_resident:], self._num_block_buffers)
        )

    @property
    def full_vram_bytes(self) -> int:
        return self.base_vram_bytes + sum(block.vram_bytes for block in self._offload_blocks)

    @property
    def min_vram_bytes(self) -> int:
        return min(
            self.compute_vram_bytes(num_resident)
            for num_resident in range(len(self._offload_blocks) + 1)
        )

    @property
    def vram_bytes(self) -> int:
        is_meta_device = self.device.type == "meta"
        resident_bytes = sum(
            _compute_buffer_vram_bytes(block, buffer, is_meta_device=is_meta_device)
            for block, buffer in self._resident_buffers.values()
        )
        streaming_bytes = (
            _compute_streaming_bytes(
                self._offload_blocks[self._num_resident :], self._num_block_buffers
            )
            if self.streamer.is_offloaded
            else 0
        )
        return resident_bytes + streaming_bytes

    @property
    def is_offloaded(self) -> bool:
        return self.streamer.is_offloaded

    @property
    def has_active_stream(self) -> bool:
        return self.streamer.has_active_stream()

    @property
    def active_stream_label(self) -> str:
        return "a streamed block"

    @property
    def num_resident_blocks(self) -> int:
        return self._num_resident

    @property
    def num_streamed_blocks(self) -> int:
        return self.streamer.num_streamed_blocks

    @property
    def num_offload_blocks(self) -> int:
        return len(self._offload_blocks)

    @property
    def needs_adapter_refresh(self) -> bool:
        return bool(self._dirty_resident_parameters) or (
            self.streamer.can_use_mailbox
            and self.streamer.is_offloaded
            and not self.streamer.has_open_mailbox
        )

    def plan_num_resident(self, block_budget: int) -> int:
        num_blocks = len(self._offload_blocks)
        resident_bytes = self.base_vram_bytes + sum(
            block.vram_bytes for block in self._offload_blocks
        )
        if resident_bytes <= block_budget:
            return num_blocks
        for candidate in range(num_blocks - 1, -1, -1):
            resident_bytes -= self._offload_blocks[candidate].vram_bytes
            if (
                resident_bytes
                + _compute_streaming_bytes(
                    self._offload_blocks[candidate:], self._num_block_buffers
                )
                <= block_budget
            ):
                return candidate
        return 0

    # --- Device, stream, and resident-loading helpers -----------------------

    def _synchronize_compute_stream(self) -> None:
        if self.device.type == "cuda":
            with enter_device_context(self.device):
                torch.cuda.current_stream(self.device).synchronize()

    def _drain_pending_tickets(self) -> None:
        pending = self._guard.collect_pending_tickets()
        first_error: BaseException | None = None
        for stream, ticket in pending:
            try:
                self.store._synchronize_ticket(ticket, device=self.device)
                self._guard.clear_ticket(stream, ticket)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def _transfer_buffers(
        self,
        entry_ids: Sequence[int],
        buffers: Sequence[torch.Tensor],
        *,
        stream: int,
        synchronize: bool,
    ) -> None:
        transfer_tensors(
            self.store,
            entry_ids,
            buffers,
            device=self.device,
            stream=stream,
            on_ticket=lambda ticket, targets: record_ticket(self._guard, stream, ticket, targets),
        )
        if synchronize:
            self._drain_pending_tickets()

    def _collect_resident_adapter_entry_ids_to_cool(
        self,
        plan: AdapterPlan,
        resident_parameter_names: Iterable[str],
        overflow_blocks: Sequence[BlockSpec],
    ) -> list[int]:
        adapter_entry_ids = plan.collect_entry_ids(resident_parameter_names)
        if not adapter_entry_ids or not overflow_blocks:
            return adapter_entry_ids
        streamed_names = {weight.full_name for block in overflow_blocks for weight in block.weights}
        streamed_adapter_entry_ids = set(plan.collect_entry_ids(streamed_names))
        return [
            entry_id
            for entry_id in adapter_entry_ids
            if entry_id not in streamed_adapter_entry_ids
        ]

    def _load_resident_blocks(
        self,
        blocks: Sequence[BlockSpec],
        *,
        plan: AdapterPlan,
        overflow_blocks: Sequence[BlockSpec] = (),
    ) -> None:
        if not blocks:
            return
        with torch.inference_mode(False), enter_device_context(self.device):
            stream = self._streams.get_compute_handle()
            entry_ids: list[int] = []
            buffers: list[torch.Tensor] = []
            allocated: list[tuple[BlockSpec, BlockBuffer]] = []
            for block in blocks:
                buffer = _allocate_resident_buffer(block, self.device, plan=plan)
                allocated.append((block, buffer))
                for index, weight in enumerate(block.weights):
                    raws = buffer.raw_by_weight[index]
                    if not raws:
                        continue
                    for entry_id, raw_buffer in zip(weight.entry_ids, raws, strict=True):
                        entry_ids.append(entry_id)
                        buffers.append(raw_buffer)

            if self.device.type != "meta":
                self._transfer_buffers(entry_ids, buffers, stream=stream, synchronize=True)
            for block, buffer in allocated:
                if self.device.type != "meta":
                    self.streamer.run_post_copy_operations(block, buffer, stream, plan=plan)
                install_buffer(block, buffer)
                self._resident_buffers[block.block_id] = (block, buffer)
            self._drain_pending_tickets()
            self._synchronize_compute_stream()
            if self.device.type != "meta":
                cool_entry_ids = list(entry_ids) + self._collect_resident_adapter_entry_ids_to_cool(
                    plan,
                    (weight.full_name for block in blocks for weight in block.weights),
                    overflow_blocks,
                )
                if cool_entry_ids:
                    self.store._cool_entries(cool_entry_ids)

    # --- Step-boundary load, resize, adapter refresh, and teardown ----------

    def validate_all_cpu_slots(self) -> None:
        blocks = (
            ([self._resident_block] if self._resident_block is not None else [])
            + self._offload_blocks
        )
        for block in blocks:
            for weight in block.weights:
                if weight.quantized is not None:
                    validate_cpu_slots_if_required(self.store, weight.quantized)

    def _has_gpu_state(self) -> bool:
        return (
            bool(self._resident_buffers)
            or self.streamer.has_gpu_state
            or self._guard.has_pending_tickets()
            or self._num_resident != 0
            or bool(self._dirty_resident_parameters)
        )

    def load(self, num_resident: int, *, plan: AdapterPlan) -> None:
        overflow = self._offload_blocks[num_resident:]
        to_load = (
            [self._resident_block] if self._resident_block is not None else []
        ) + self._offload_blocks[:num_resident]
        if to_load:
            self._load_resident_blocks(to_load, plan=plan, overflow_blocks=overflow)
        elif overflow:
            self._synchronize_compute_stream()
        self.streamer.prepare_overflow_buffers(overflow)
        self._dirty_resident_parameters.clear()
        self._num_resident = num_resident
        self.streamer.commit_streamed(overflow)

    def resize(self, new_num_resident: int, *, plan: AdapterPlan) -> None:
        old_num_resident = self._num_resident
        if new_num_resident == old_num_resident:
            return
        # Free old streaming buffers before allocating newly resident blocks to lower peak VRAM.
        self.streamer.close_mailbox()
        self.streamer.clear_streaming_buffers()
        overflow = self._offload_blocks[new_num_resident:]
        if new_num_resident < old_num_resident:
            for block in self._offload_blocks[new_num_resident:old_num_resident]:
                self._resident_buffers.pop(block.block_id, None)
        else:
            self._load_resident_blocks(
                self._offload_blocks[old_num_resident:new_num_resident],
                plan=plan,
                overflow_blocks=overflow,
            )
        self.streamer.prepare_overflow_buffers(overflow)
        self._num_resident = new_num_resident
        self.streamer.commit_streamed(overflow)

    def _drain_streams(self, *, invalidate_buffers: bool = False) -> None:
        self._streams.synchronize_all()
        self._drain_pending_tickets()
        if invalidate_buffers:
            self.streamer.invalidate_idle_buffers(clear_readers=True)

    def drain(self) -> None:
        if self._closed or not self._has_gpu_state():
            return
        run_best_effort((self.streamer.drain_mailbox, self._drain_streams))

    def collect_all_entry_ids(self) -> list[int]:
        entry_ids: list[int] = []
        if self._resident_block is not None:
            entry_ids.extend(self._resident_block.flat_entry_ids)
        for block in self._offload_blocks:
            entry_ids.extend(block.flat_entry_ids)
        return entry_ids

    def collect_offloaded_entry_groups(self, plan: AdapterPlan) -> tuple[list[list[int]], int]:
        """Return per-block entry ID groups for streamed overflow blocks and max aligned bytes."""
        overflow = self._offload_blocks[self._num_resident :]
        if not overflow:
            self.streamer.set_host_prefetch_max_bytes(0)
            return [], 0
        groups: list[list[int]] = []
        max_block_bytes = 0
        for block in overflow:
            unique_ids = collect_block_entry_ids(block, plan)
            if unique_ids:
                groups.append(unique_ids)
                block_host_bytes = sum(
                    align_up(entry_bytes, 4096)
                    for entry_id in unique_ids
                    if (entry_bytes := self.store._get_entry_bytes(entry_id)) > 0
                )
                max_block_bytes = max(max_block_bytes, block_host_bytes)
        self.streamer.set_host_prefetch_max_bytes(max_block_bytes)
        return groups, max_block_bytes

    def unload(self) -> None:
        if not self._has_gpu_state():
            return

        def _clear_state() -> None:
            self.streamer.clear_streaming_buffers()
            self._resident_buffers.clear()
            self.streamer.clear_streamed()
            self._dirty_resident_parameters.clear()
            self._num_resident = 0
            if self._resident_block is not None:
                restore_block_meta(self._resident_block)
            for block in self._offload_blocks:
                restore_block_meta(block)
            if self.device.type != "meta":
                self.store._cool_entries(self.collect_all_entry_ids())

        run_best_effort((self.streamer.close_mailbox, self._drain_streams, _clear_state))

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.unload()
        finally:
            self._closed = True

    def _prepare_dirty_resident_blocks(
        self,
        new_plan: AdapterPlan,
        dirty_parameters: frozenset[str] | set[str],
    ) -> tuple[list[int], list[torch.Tensor], list[tuple[BlockSpec, BlockBuffer, list[int]]]]:
        is_meta_device = self.device.type == "meta"
        entry_ids: list[int] = []
        buffers: list[torch.Tensor] = []
        dirty_blocks: list[tuple[BlockSpec, BlockBuffer, list[int]]] = []
        for block, buffer in self._resident_buffers.values():
            dirty_indices: list[int] = []
            for index, weight in enumerate(block.weights):
                if weight.full_name not in dirty_parameters:
                    continue
                dirty_indices.append(index)
                parameter_plan = new_plan.per_parameter.get(weight.full_name)
                if parameter_plan is not None and parameter_plan.value is not None:
                    # Release unused base/prior GPU buffers before materializing the replacement.
                    placeholder = (
                        _build_meta_tensor_for_value(parameter_plan.value.source)
                        if is_meta_device
                        else build_placeholder_meta(weight)
                    )
                    buffer.raw_by_weight[index] = ()
                    buffer.base_active_tensors[index] = None
                    buffer.active_tensors[index] = placeholder
                    set_targets(weight.targets, placeholder)
                    continue
                base_active = buffer.base_active_tensors[index]
                if base_active is None:
                    # Drop the outgoing replacement tensor before lazily restoring base storage.
                    meta_placeholder = build_placeholder_meta(weight)
                    buffer.active_tensors[index] = meta_placeholder
                    set_targets(weight.targets, meta_placeholder)
                    raws, base_active = allocate_base_weight(weight, self.device)
                    buffer.raw_by_weight[index] = raws
                    buffer.base_active_tensors[index] = base_active
                    buffer.active_tensors[index] = base_active
                elif is_meta_device:
                    buffer.active_tensors[index] = base_active
                if is_meta_device:
                    set_targets(weight.targets, buffer.active_tensors[index])
                    continue
                for entry_id, raw_buffer in zip(
                    weight.entry_ids, buffer.raw_by_weight[index], strict=True
                ):
                    entry_ids.append(entry_id)
                    buffers.append(raw_buffer)
            if dirty_indices:
                dirty_blocks.append((block, buffer, dirty_indices))
        return entry_ids, buffers, dirty_blocks

    def _refresh_resident_adapters(
        self,
        new_plan: AdapterPlan,
        affected_parameters: frozenset[str] | set[str],
    ) -> None:
        dirty_parameters = affected_parameters | self._dirty_resident_parameters
        # Mark touched parameters dirty before mutating so a mid-merge error recovers cleanly.
        self._dirty_resident_parameters.update(dirty_parameters)
        with torch.inference_mode(False), enter_device_context(self.device):
            entry_ids, buffers, dirty_blocks = self._prepare_dirty_resident_blocks(
                new_plan, dirty_parameters
            )
            if self.device.type == "meta":
                return
            stream = self._streams.get_compute_handle()
            self._transfer_buffers(entry_ids, buffers, stream=stream, synchronize=True)
            for block, buffer, dirty_indices in dirty_blocks:
                for index in dirty_indices:
                    weight = block.weights[index]
                    self.streamer.apply_weight_post_copy(weight, index, buffer, new_plan, stream)
                    set_targets(weight.targets, buffer.active_tensors[index])
            self._drain_pending_tickets()
            self._synchronize_compute_stream()
            cool_entry_ids = list(entry_ids) + self._collect_resident_adapter_entry_ids_to_cool(
                new_plan,
                (
                    block.weights[index].full_name
                    for block, _, dirty_indices in dirty_blocks
                    for index in dirty_indices
                ),
                self.streamer.collect_streamed_blocks(),
            )
            if cool_entry_ids:
                self.store._cool_entries(cool_entry_ids)

    def apply_adapter_change(
        self,
        new_plan: AdapterPlan,
        affected_parameters: frozenset[str] | set[str],
        *,
        loaded: bool,
    ) -> None:
        """Quiesce offloaded buffers, refresh resident weights for `new_plan`, and restore mailbox."""
        if not loaded:
            self._dirty_resident_parameters.clear()
            return
        closed_ok = False
        try:
            if self.streamer.has_open_mailbox:
                self.streamer.close_mailbox()
                self._drain_pending_tickets()
            elif self.streamer.is_offloaded:
                self._drain_streams(invalidate_buffers=True)
            closed_ok = True
            if self._resident_buffers:
                self._refresh_resident_adapters(new_plan, affected_parameters)
        finally:
            if closed_ok:
                self.streamer.restore_mailbox_if_offloaded()
        self._dirty_resident_parameters.clear()
