"""Internal block-streaming data structures, buffer allocation, and target installation helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from ._packing import ParameterTarget, set_targets
from ._quantized import RegisteredQuantized, allocate_quantized_buffers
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


@dataclass
class BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]]
    raw_pointers: tuple[int, ...]
    base_active_tensors: list[torch.Tensor | None]
    active_tensors: list[torch.Tensor]
    resident: tuple[int, int] | None = None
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


def allocate_stream_buffer(block: BlockSpec, device: torch.device) -> BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    raw_pointers: list[int] = []
    base_active_tensors: list[torch.Tensor | None] = []
    active_tensors: list[torch.Tensor] = []
    with torch.inference_mode(False):
        for weight in block.weights:
            raws, active = allocate_base_weight(weight, device)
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
        if buffer.resident is None:
            return buffer
        if best_lru is None or buffer.last_use < best_lru.last_use:
            best_lru = buffer
    return best_lru


def install_buffer(block: BlockSpec, buffer: BlockBuffer) -> None:
    for weight, tensor in zip(block.weights, buffer.active_tensors, strict=True):
        set_targets(weight.targets, tensor)


def record_ticket(
    guard: EntryGuard,
    stream: int,
    ticket: int,
    keep_alive: Sequence[object] | None = None,
) -> None:
    if ticket != 0:
        guard.record_ticket(stream, ticket, keep_alive)
