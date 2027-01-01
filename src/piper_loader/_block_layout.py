"""Internal block-streaming data structures, buffer allocation, and target installation helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from ._adapters import AdapterPlan
from ._packing import FIELD_ALIGNMENT, ParameterTarget, align_up, set_targets
from ._quantized import RegisteredQuantized, allocate_quantized_buffers, build_quantized_active
from ._staging import EntryGuard


@dataclass
class BoundWeight:
    full_name: str
    relative_name: str
    targets: tuple[ParameterTarget, ...]
    shape: tuple[int, ...]
    dtype: torch.dtype
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    vram_bytes: int
    entry_ids: tuple[int, ...]
    owned_memory_entry_ids: tuple[int, ...] = ()
    quantized: RegisteredQuantized | None = None
    is_meta: bool = False


@dataclass
class BlockSpec:
    block_id: int
    module: nn.Module
    layout_key: tuple[object, ...]
    weights: tuple[BoundWeight, ...]
    flat_entry_ids: tuple[int, ...]
    vram_bytes: int
    streaming_vram_bytes: int


@dataclass(eq=False)
class BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]]
    raw_pointers: tuple[int, ...]
    base_active_tensors: list[torch.Tensor | None]
    active_tensors: list[torch.Tensor]
    raw_slab: torch.Tensor | None = None
    raw_spans: tuple[tuple[int, int], ...] = ()
    current_key: tuple[int, int] | None = None
    in_use: bool = False
    last_use: int = 0
    has_reader: bool = False
    ready_event: torch.cuda.Event | None = None
    reader_event: torch.cuda.Event | None = None


def unwrap_module(module: nn.Module) -> nn.Module:
    current = module
    while isinstance(original := getattr(current, "_orig_mod", None), nn.Module):
        current = original
    return current


def build_placeholder_meta(weight: BoundWeight) -> torch.Tensor:
    return torch.empty(weight.placeholder_shape, dtype=weight.placeholder_dtype, device="meta")


def restore_block_meta(block: BlockSpec) -> None:
    with torch.inference_mode(False):
        for weight in block.weights:
            set_targets(weight.targets, build_placeholder_meta(weight))


def allocate_base_weight(
    weight: BoundWeight, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    if weight.quantized is not None:
        raw_map, active = allocate_quantized_buffers(weight.quantized, device)
        raws = tuple(raw_map[name] for name in weight.quantized.slot_names)
        return raws, active
    if weight.is_meta:
        return (), torch.empty(weight.shape, dtype=weight.dtype, device="meta")
    buffer = torch.empty(weight.shape, dtype=weight.dtype, device=device)
    return (buffer,), buffer


def compute_block_slab_bytes(weights: Sequence[BoundWeight]) -> int:
    """Return the 64B-aligned contiguous raw staging slab byte size for `weights`."""
    cursor = 0
    for weight in weights:
        if weight.quantized is not None:
            for shape, dtype in zip(
                weight.quantized.slot_shapes, weight.quantized.slot_dtypes, strict=True
            ):
                nbytes = math.prod(shape) * dtype.itemsize
                if nbytes > 0:
                    cursor = align_up(cursor + nbytes, FIELD_ALIGNMENT)
        elif not weight.is_meta:
            nbytes = math.prod(weight.shape) * weight.dtype.itemsize
            if nbytes > 0:
                cursor = align_up(cursor + nbytes, FIELD_ALIGNMENT)
    return cursor


def compute_block_streaming_vram_bytes(weights: Sequence[BoundWeight]) -> int:
    """Return exact streaming buffer VRAM bytes: 64B-aligned `raw_slab` + separate transcode active targets."""
    extra_active_bytes = 0
    for weight in weights:
        if weight.quantized is not None:
            raw_bytes = sum(
                math.prod(shape) * dtype.itemsize
                for shape, dtype in zip(
                    weight.quantized.slot_shapes, weight.quantized.slot_dtypes, strict=True
                )
            )
            extra_active_bytes += max(0, weight.vram_bytes - raw_bytes)
    return compute_block_slab_bytes(weights) + extra_active_bytes


def allocate_stream_buffer(block: BlockSpec, device: torch.device) -> BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    raw_pointers: list[int] = []
    raw_spans: list[tuple[int, int]] = []
    base_active_tensors: list[torch.Tensor | None] = []
    active_tensors: list[torch.Tensor] = []
    total_slab_bytes = compute_block_slab_bytes(block.weights)
    with torch.inference_mode(False):
        allocate = torch.zeros if device.type == "cpu" else torch.empty
        raw_slab = (
            allocate((total_slab_bytes,), dtype=torch.uint8, device=device)
            if total_slab_bytes > 0
            else None
        )
        cursor = 0

        def _view_from_slab(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            nonlocal cursor
            nbytes = math.prod(shape) * dtype.itemsize
            if nbytes == 0:
                raw_spans.append((cursor, 0))
                return torch.empty(shape, dtype=dtype, device=device)
            assert raw_slab is not None
            offset = cursor
            cursor = align_up(offset + nbytes, FIELD_ALIGNMENT)
            raw_spans.append((offset, nbytes))
            return raw_slab[offset : offset + nbytes].view(dtype).reshape(shape)

        for weight in block.weights:
            if weight.quantized is not None:
                raw_map = {
                    name: _view_from_slab(shape, dtype)
                    for name, shape, dtype in zip(
                        weight.quantized.slot_names,
                        weight.quantized.slot_shapes,
                        weight.quantized.slot_dtypes,
                        strict=True,
                    )
                }
                raws = tuple(raw_map[name] for name in weight.quantized.slot_names)
                active = build_quantized_active(weight.quantized, raw_map, device)
            elif weight.is_meta:
                raws = ()
                active = torch.empty(weight.shape, dtype=weight.dtype, device="meta")
            else:
                view = _view_from_slab(weight.shape, weight.dtype)
                raws, active = (view,), view
            raw_by_weight.append(raws)
            raw_pointers.extend(int(tensor.data_ptr()) for tensor in raws)
            base_active_tensors.append(active)
            active_tensors.append(active)
    ready_event: torch.cuda.Event | None = None
    reader_event: torch.cuda.Event | None = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            ready_event = torch.cuda.Event(enable_timing=False)
            reader_event = torch.cuda.Event(enable_timing=False)
    return BlockBuffer(
        raw_by_weight=raw_by_weight,
        raw_pointers=tuple(raw_pointers),
        base_active_tensors=base_active_tensors,
        active_tensors=active_tensors,
        raw_slab=raw_slab,
        raw_spans=tuple(raw_spans),
        ready_event=ready_event,
        reader_event=reader_event,
    )


def pick_idle_buffer(
    buffers: Sequence[BlockBuffer], *, exclude: frozenset[int] | set[int] = frozenset()
) -> BlockBuffer | None:
    best_lru: BlockBuffer | None = None
    for buffer in buffers:
        if buffer.in_use or id(buffer) in exclude:
            continue
        if buffer.current_key is None:
            return buffer
        if best_lru is None or buffer.last_use < best_lru.last_use:
            best_lru = buffer
    return best_lru


def install_buffer(block: BlockSpec, buffer: BlockBuffer) -> None:
    for weight, tensor in zip(block.weights, buffer.active_tensors, strict=True):
        set_targets(weight.targets, tensor)


def build_stage_batch(
    block: BlockSpec, buffer: BlockBuffer, plan: AdapterPlan
) -> tuple[Sequence[int], Sequence[int], set[int]]:
    if not plan.per_parameter:
        return block.flat_entry_ids, buffer.raw_pointers, set()
    entry_ids: list[int] = []
    pointers: list[int] = []
    prestaged: set[int] = set()
    changed = False
    for index, weight in enumerate(block.weights):
        raws = buffer.raw_by_weight[index]
        if not raws:
            continue
        parameter_plan = plan.per_parameter.get(weight.full_name)
        if parameter_plan is not None and parameter_plan.value is not None:
            assert parameter_plan.value.entry_id is not None
            assert len(raws) == 1
            entry_ids.append(parameter_plan.value.entry_id)
            pointers.append(int(raws[0].data_ptr()))
            prestaged.add(index)
            changed = True
        else:
            for entry_id, raw_buffer in zip(weight.entry_ids, raws, strict=True):
                entry_ids.append(entry_id)
                pointers.append(int(raw_buffer.data_ptr()))
    if not changed:
        return block.flat_entry_ids, buffer.raw_pointers, set()
    return entry_ids, pointers, prestaged


def collect_block_entry_ids(block: BlockSpec, plan: AdapterPlan) -> list[int]:
    """Return deduplicated active base + adapter `HostStore` entry IDs for `block` under `plan`."""
    if not plan.per_parameter:
        return list(dict.fromkeys(block.flat_entry_ids))
    entry_ids: list[int] = []
    for weight in block.weights:
        parameter_plan = plan.per_parameter.get(weight.full_name)
        if parameter_plan is None or parameter_plan.value is None:
            entry_ids.extend(weight.entry_ids)
        if parameter_plan is not None:
            entry_ids.extend(plan.collect_entry_ids((weight.full_name,)))
    return list(dict.fromkeys(entry_ids))


def record_ticket(
    guard: EntryGuard,
    stream: int,
    ticket: int,
    keep_alive: Sequence[object] | None = None,
) -> None:
    if ticket != 0:
        guard.record_ticket(stream, ticket, keep_alive)
