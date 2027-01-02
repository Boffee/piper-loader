"""Internal whole-block layout records, ping-pong streaming pool, prefetch scheduler, and graph capture."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

import torch
from torch import nn

from ._packing import FIELD_ALIGNMENT, ParameterTarget, align_up, set_targets, with_error_suppressed
from ._quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    build_quantized_active,
    transcode_staged_on_stream,
)
from ._staging import (
    EntryGuard,
    MailboxHandle,
    SegmentedStage,
    StreamPair,
    can_use_mailbox,
    enter_device_context,
    is_current_stream_capturing,
    require_open_mailbox,
    transfer_tensors,
)
from .adapters import AdapterPlan, StagedParameterPlan, allocate_plan_staging, apply_staged_plan
from .host_store import HostStore

_BLOCK_MAILBOX_SEGMENT_BYTES = 1024 * 1024
_BLOCK_MAILBOX_MAX_ENTRIES = 16


class _CaptureState(Enum):
    IDLE = "idle"
    CAPTURING = "capturing"
    CAPTURED = "captured"


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class BlockSpec:
    block_id: int
    module: nn.Module
    layout_key: tuple[object, ...]
    weights: tuple[BoundWeight, ...]
    flat_entry_ids: tuple[int, ...]
    vram_bytes: int
    streaming_vram_bytes: int


@dataclass(eq=False)
class _StreamBuffer:
    """One 64B-aligned ping-pong GPU streaming slot for overflow `offload_blocks`."""

    raw_by_weight: tuple[tuple[torch.Tensor, ...], ...]
    flat_raw_buffers: tuple[torch.Tensor, ...]
    raw_pointers: tuple[int, ...]
    base_active_tensors: tuple[torch.Tensor, ...]
    active_tensors: list[torch.Tensor]
    raw_slab: torch.Tensor | None
    raw_spans: tuple[tuple[int, int], ...]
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
        return tuple(raw_map[name] for name in weight.quantized.slot_names), active
    if weight.is_meta:
        return (), torch.empty(weight.shape, dtype=weight.dtype, device="meta")
    buffer = torch.empty(weight.shape, dtype=weight.dtype, device=device)
    return (buffer,), buffer


def compute_block_slab_bytes(weights: Sequence[BoundWeight]) -> int:
    """Return the 64B-aligned contiguous raw staging slab byte size for `weights`."""
    cursor = 0
    for weight in weights:
        if weight.quantized is not None:
            for shape, dtype in zip(weight.quantized.slot_shapes, weight.quantized.slot_dtypes, strict=True):
                if (nbytes := math.prod(shape) * dtype.itemsize) > 0:
                    cursor = align_up(cursor + nbytes, FIELD_ALIGNMENT)
        elif not weight.is_meta and (nbytes := math.prod(weight.shape) * weight.dtype.itemsize) > 0:
            cursor = align_up(cursor + nbytes, FIELD_ALIGNMENT)
    return cursor


def compute_block_streaming_vram_bytes(weights: Sequence[BoundWeight]) -> int:
    """Return exact streaming buffer VRAM bytes: 64B-aligned `raw_slab` + separate transcode active targets."""
    extra_active_bytes = 0
    for weight in weights:
        if weight.quantized is not None:
            raw_bytes = sum(
                math.prod(shape) * dtype.itemsize
                for shape, dtype in zip(weight.quantized.slot_shapes, weight.quantized.slot_dtypes, strict=True)
            )
            extra_active_bytes += max(0, weight.vram_bytes - raw_bytes)
    return compute_block_slab_bytes(weights) + extra_active_bytes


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
    guard: EntryGuard, stream: int, ticket: int, keep_alive: Sequence[object] | None = None
) -> None:
    if ticket != 0:
        guard.record_ticket(stream, ticket, keep_alive)


def _allocate_stream_buffer(block: BlockSpec, device: torch.device) -> _StreamBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    flat_raw_buffers: list[torch.Tensor] = []
    raw_pointers: list[int] = []
    raw_spans: list[tuple[int, int]] = []
    base_active_tensors: list[torch.Tensor] = []
    active_tensors: list[torch.Tensor] = []
    total_slab_bytes = compute_block_slab_bytes(block.weights)
    with torch.inference_mode(False):
        allocate = torch.zeros if device.type == "cpu" else torch.empty
        raw_slab = allocate((total_slab_bytes,), dtype=torch.uint8, device=device) if total_slab_bytes > 0 else None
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
                raws, active = (), torch.empty(weight.shape, dtype=weight.dtype, device="meta")
            else:
                view = _view_from_slab(weight.shape, weight.dtype)
                raws, active = (view,), view
            raw_by_weight.append(raws)
            flat_raw_buffers.extend(raws)
            raw_pointers.extend(int(t.data_ptr()) for t in raws)
            base_active_tensors.append(active)
            active_tensors.append(active)
    ready_event = reader_event = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            ready_event = torch.cuda.Event(enable_timing=False)
            reader_event = torch.cuda.Event(enable_timing=False)
    return _StreamBuffer(
        tuple(raw_by_weight),
        tuple(flat_raw_buffers),
        tuple(raw_pointers),
        tuple(base_active_tensors),
        active_tensors,
        raw_slab,
        tuple(raw_spans),
        ready_event=ready_event,
        reader_event=reader_event,
    )


def _pick_idle_buffer(
    buffers: Sequence[_StreamBuffer], *, exclude: frozenset[int] | set[int] = frozenset()
) -> _StreamBuffer | None:
    best_lru: _StreamBuffer | None = None
    for buffer in buffers:
        if buffer.in_use or id(buffer) in exclude:
            continue
        if buffer.current_key is None:
            return buffer
        if best_lru is None or buffer.last_use < best_lru.last_use:
            best_lru = buffer
    return best_lru


def _build_stage_batch(
    block: BlockSpec, buffer: _StreamBuffer, plan: AdapterPlan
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
    return (entry_ids, pointers, prestaged) if changed else (block.flat_entry_ids, buffer.raw_pointers, set())


class BlockStreamPool:
    """Active ping-pong streaming pool and capture mailbox instantiated only for overflow blocks.

    Single-thread-per-`ModelLoader`-replica concurrency (no Python lock); marks
    `buffer.in_use = True; buffer.current_key = None` before any GIL-releasing DMA/copy op.
    """

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        streams: StreamPair,
        guard: EntryGuard,
        overflow: Sequence[BlockSpec],
        *,
        plan: AdapterPlan,
        known_model_modules: frozenset[int],
        num_block_buffers: int,
        stats: dict[str, int],
    ) -> None:
        assert overflow
        self.store, self.device = store, device
        self._streams, self._guard = streams, guard
        self._known_model_modules, self._stats = known_model_modules, stats
        self._overflow = tuple(overflow)
        self._streamed_by_module_id: Mapping[int, BlockSpec] = MappingProxyType(
            {id(block.module): block for block in self._overflow}
        )
        self._mailbox: MailboxHandle | None = None
        self._mailbox_segment_bytes = _BLOCK_MAILBOX_SEGMENT_BYTES
        self._active_plan = plan
        self._block_stages: dict[int, SegmentedStage] = {}
        self._adapter_stages: dict[int, SegmentedStage] = {}
        self._capture_state = _CaptureState.IDLE
        self._stream_scope_depth = 0
        self._stream_sequence = 0

        for block in self._overflow:
            restore_block_meta(block)
        self._streams.prepare_cuda()
        by_layout: dict[tuple[object, ...], list[BlockSpec]] = {}
        for block in self._overflow:
            by_layout.setdefault(block.layout_key, []).append(block)
        with enter_device_context(self.device):
            self._buffers_by_layout: Mapping[tuple[object, ...], tuple[_StreamBuffer, ...]] = MappingProxyType(
                {
                    key: tuple(
                        _allocate_stream_buffer(group[0], self.device)
                        for _ in range(min(num_block_buffers, len(group)))
                    )
                    for key, group in by_layout.items()
                }
            )
        self.open_mailbox(plan)

    @property
    def num_streamed_blocks(self) -> int:
        return len(self._overflow)

    @property
    def overflow_blocks(self) -> tuple[BlockSpec, ...]:
        return self._overflow

    @property
    def active_plan(self) -> AdapterPlan:
        return self._active_plan

    @property
    def can_use_mailbox(self) -> bool:
        return can_use_mailbox(self.store, self.device)

    @property
    def has_open_mailbox(self) -> bool:
        return self._mailbox is not None and self._mailbox.is_open

    def has_active_stream(self) -> bool:
        return any(buf.in_use for bufs in self._buffers_by_layout.values() for buf in bufs)

    def _collect_overflow_adapter_entry_ids(self, plan: AdapterPlan) -> list[int]:
        if not plan.per_parameter:
            return []
        adapter_ids: list[int] = []
        for block in self._overflow:
            for weight in block.weights:
                parameter_plan = plan.per_parameter.get(weight.full_name)
                if parameter_plan is None:
                    continue
                entry_ids = plan.collect_entry_ids((weight.full_name,))
                if parameter_plan.value is not None and not weight.is_meta:
                    entry_ids = entry_ids[1:]
                adapter_ids.extend(entry_ids)
        return list(dict.fromkeys(adapter_ids))

    def _register_mailbox_stages(
        self, mailbox: MailboxHandle, plan: AdapterPlan, segment_bytes: int
    ) -> tuple[dict[int, SegmentedStage], dict[int, SegmentedStage]]:
        keep_alive: list[object] = [
            self._guard,
            *(
                buf.raw_slab
                for bufs in self._buffers_by_layout.values()
                for buf in bufs
                if buf.raw_slab is not None
            ),
        ]
        mailbox.register_keep_alive(keep_alive)

        block_stages: dict[int, SegmentedStage] = {}
        for block in self._overflow:
            sample_buf = self._buffers_by_layout[block.layout_key][0]
            if sample_buf.raw_slab is None:
                continue
            base_ids, _, _ = _build_stage_batch(block, sample_buf, plan)
            spans = tuple(
                (eid, off, sz)
                for eid, (off, sz) in zip(base_ids, sample_buf.raw_spans, strict=True)
            )
            stage = mailbox.register_segmented_stage(spans, int(sample_buf.raw_slab.numel()), segment_bytes)
            if stage is not None:
                block_stages[block.block_id] = stage

        adapter_stages: dict[int, SegmentedStage] = {}
        for eid in self._collect_overflow_adapter_entry_ids(plan):
            entry_bytes = self.store._raw.get_entry_bytes(eid)
            if entry_bytes > 0:
                stage = mailbox.register_segmented_stage(((eid, 0, entry_bytes),), entry_bytes, segment_bytes)
                if stage is not None:
                    adapter_stages[eid] = stage
        return block_stages, adapter_stages

    def open_mailbox(self, plan: AdapterPlan | None = None) -> None:
        if plan is not None:
            self._active_plan = plan
        if not self.can_use_mailbox or self.has_open_mailbox:
            return
        max_slab = max(
            (compute_block_slab_bytes(b.weights) for b in self._overflow),
            default=_BLOCK_MAILBOX_SEGMENT_BYTES,
        )
        seg_bytes = align_up(min(_BLOCK_MAILBOX_SEGMENT_BYTES, max(64, max_slab)), 64)
        self._mailbox_segment_bytes = seg_bytes
        mailbox = MailboxHandle(
            self.store.runtime,
            self.device,
            store=self.store,
            max_entries=_BLOCK_MAILBOX_MAX_ENTRIES,
            max_slabs=1,
            max_slab_bytes=(seg_bytes,),
            max_bounce_entries=_BLOCK_MAILBOX_MAX_ENTRIES,
            enable_evict=False,
            guard=self._guard,
        )
        try:
            block_stages, adapter_stages = self._register_mailbox_stages(mailbox, self._active_plan, seg_bytes)
            if self.device.type == "cuda" and mailbox.stager is not None:
                with enter_device_context(self.device):
                    torch.cuda.current_stream(self.device).synchronize()
        except BaseException:
            with contextlib.suppress(BaseException):
                mailbox.close()
            raise
        self._mailbox = mailbox
        self._block_stages = block_stages
        self._adapter_stages = adapter_stages

    def drain_mailbox(self) -> None:
        if self._mailbox is not None and self._mailbox.is_open:
            self._mailbox.drain()

    def invalidate_idle_buffers(self, *, clear_readers: bool = False) -> None:
        for buf in (b for bufs in self._buffers_by_layout.values() for b in bufs if not b.in_use):
            buf.current_key = None
            if clear_readers:
                buf.has_reader = False

    def close_mailbox(self) -> None:
        mailbox, self._mailbox = self._mailbox, None
        try:
            if mailbox is not None:
                mailbox.close()
        finally:
            self._block_stages.clear()
            self._adapter_stages.clear()
            self.invalidate_idle_buffers(clear_readers=True)
            self._capture_state = _CaptureState.IDLE

    def _wait_reader_event(self, buffer: _StreamBuffer) -> None:
        if self._streams.copy is not None and buffer.has_reader and buffer.reader_event is not None:
            self._streams.copy.wait_event(buffer.reader_event)

    def _wait_ready_event(self, buffer: _StreamBuffer) -> None:
        if self._streams.copy is not None and buffer.ready_event is not None:
            torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)

    def _record_ready_event(self, buffer: _StreamBuffer, *, wait_compute: bool = False) -> None:
        if self._streams.copy is not None and buffer.ready_event is not None:
            buffer.ready_event.record(self._streams.copy)
            if wait_compute:
                torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)

    @contextlib.contextmanager
    def _enter_copy_context(self, stream: int) -> Generator[None]:
        copy = self._streams.copy
        stream_ctx = (
            torch.cuda.stream(copy)
            if copy is not None and stream == int(copy.cuda_stream)
            else contextlib.nullcontext()
        )
        with torch.inference_mode(False), enter_device_context(self.device), stream_ctx:
            yield

    def _stage_mailbox(
        self,
        block: BlockSpec,
        buffer: _StreamBuffer,
        adapter_entry_ids: Sequence[int],
        adapter_buffers: Sequence[torch.Tensor],
        stream: int,
    ) -> None:
        mailbox = require_open_mailbox(self._mailbox, "offloaded ModelLoader capture")
        with self._enter_copy_context(stream):
            if buffer.raw_slab is not None and (block_stage := self._block_stages.get(block.block_id)) is not None:
                mailbox.fetch_segmented_stage(block_stage, buffer.raw_slab)
            for eid, buf in zip(adapter_entry_ids, adapter_buffers, strict=True):
                if int(buf.nbytes) > 0:
                    mailbox.fetch_segmented_stage(
                        self._adapter_stages[eid], buf.reshape(-1).view(torch.uint8), keep_alive=(buf,)
                    )

    def _resolve_streamed_block(self, module: nn.Module) -> BlockSpec | None:
        raw = unwrap_module(module)
        if (block := self._streamed_by_module_id.get(id(raw))) is not None:
            return block
        if id(raw) not in self._known_model_modules:
            raise ValueError(f"Module {type(raw).__name__} does not belong to this ModelLoader's model.")
        return None

    def _start_capture_if_needed(self) -> None:
        new_capture = (
            not self.store.runtime.is_stream_capturing(self._streams.get_copy_handle())
            if self._streams.copy is not None
            else self._capture_state is not _CaptureState.CAPTURING
        )
        if not new_capture:
            return
        self._guard.clear_prefetch()
        self.invalidate_idle_buffers(clear_readers=True)
        self._capture_state = _CaptureState.CAPTURING
        self._streams.fork_copy_from_compute()

    def enter_stream_scope(self) -> None:
        outermost = self._stream_scope_depth == 0
        self._stream_scope_depth += 1
        if not outermost:
            return
        capturing = is_current_stream_capturing(self.store.runtime, self.device)
        if capturing and self._streams.copy is None:
            if self._capture_state is _CaptureState.CAPTURING:
                self._capture_state = _CaptureState.CAPTURED
        elif not capturing and self._capture_state is not _CaptureState.IDLE:
            self._capture_state = _CaptureState.CAPTURED
            self.invalidate_idle_buffers(clear_readers=True)

    def exit_stream_scope(self, *, exception_active: bool) -> None:
        self._stream_scope_depth -= 1
        if self._stream_scope_depth != 0:
            return
        copy_capturing = False
        if self._streams.copy is not None:
            with enter_device_context(self.device):
                copy_capturing = self.store.runtime.is_stream_capturing(self._streams.get_copy_handle())
                if copy_capturing or self._capture_state is not _CaptureState.IDLE:
                    compute_stream = torch.cuda.current_stream(self.device)
                    for bufs in self._buffers_by_layout.values():
                        for buf in bufs:
                            if buf.ready_event is not None and not buf.in_use and buf.current_key is not None:
                                with with_error_suppressed(exception_active):
                                    compute_stream.wait_event(buf.ready_event)
        if self._capture_state is not _CaptureState.IDLE:
            self.invalidate_idle_buffers(clear_readers=not copy_capturing)

    def _claim_buffer_for_enter(self, block: BlockSpec, key: tuple[int, int]) -> tuple[_StreamBuffer, bool]:
        buffers = self._buffers_by_layout[block.layout_key]
        if (hit := next((b for b in buffers if not b.in_use and b.current_key == key), None)) is not None:
            hit.in_use = True
            self._stream_sequence += 1
            hit.last_use = self._stream_sequence
            self._stats["hits"] += 1
            return hit, True
        if (chosen := _pick_idle_buffer(buffers)) is not None:
            chosen.in_use = True
            self._stats["misses"] += 1
            if chosen.current_key is not None:
                self._stats["evictions"] += 1
            chosen.current_key = None
            return chosen, False
        raise RuntimeError(f"No idle GPU streaming buffer available for block {block.block_id}.")

    def _allocate_block_adapters(
        self, block: BlockSpec, plan: AdapterPlan, prestaged: set[int], stream: int
    ) -> tuple[dict[int, StagedParameterPlan], list[int], list[torch.Tensor]]:
        staged_plans: dict[int, StagedParameterPlan] = {}
        adapter_entry_ids: list[int] = []
        adapter_buffers: list[torch.Tensor] = []
        if not plan.per_parameter:
            return staged_plans, adapter_entry_ids, adapter_buffers
        with self._enter_copy_context(stream):
            for index, weight in enumerate(block.weights):
                if (parameter_plan := plan.per_parameter.get(weight.full_name)) is not None:
                    staged, eids, bufs = allocate_plan_staging(
                        parameter_plan, self.device, value_prestaged=index in prestaged
                    )
                    staged_plans[index] = staged
                    adapter_entry_ids.extend(eids)
                    adapter_buffers.extend(bufs)
        return staged_plans, adapter_entry_ids, adapter_buffers

    def _apply_block_post_copy(
        self,
        buffer: _StreamBuffer,
        block: BlockSpec,
        plan: AdapterPlan,
        prestaged: set[int],
        staged_plans: Mapping[int, StagedParameterPlan],
        stream: int,
    ) -> None:
        with self._enter_copy_context(stream):
            for index, weight in enumerate(block.weights):
                if index not in prestaged:
                    base_active = buffer.base_active_tensors[index]
                    buffer.active_tensors[index] = base_active
                    if weight.quantized is not None:
                        raw_map = dict(zip(weight.quantized.slot_names, buffer.raw_by_weight[index], strict=True))
                        transcode_staged_on_stream(weight.quantized, raw_map, base_active)
                if (staged_plan := staged_plans.get(index)) is not None:
                    target = buffer.base_active_tensors[index] if index in prestaged else buffer.active_tensors[index]
                    buffer.active_tensors[index] = apply_staged_plan(
                        target,
                        plan.per_parameter[weight.full_name],
                        staged_plan,
                        device=self.device,
                        value_prestaged=index in prestaged,
                    )

    def _stage_buffer(
        self,
        buffer: _StreamBuffer,
        block: BlockSpec,
        key: tuple[int, int],
        *,
        plan: AdapterPlan,
        wait_compute: bool,
        capturing: bool,
        pinned_only: bool = False,
        restore_key: tuple[int, int] | None = None,
    ) -> bool:
        # `buffer` is exclusively reserved (`in_use=True`, `current_key=None`) before any DMA.
        copy_stream_handle = self._streams.get_copy_handle()
        try:
            if self._streams.copy is not None:
                self._wait_reader_event(buffer)
                if not capturing and self._capture_state is not _CaptureState.IDLE:
                    self._streams.fork_copy_from_compute()
            base_ids, base_ptrs, prestaged = _build_stage_batch(block, buffer, plan)
            staged_plans, adapter_ids, adapter_bufs = self._allocate_block_adapters(
                block, plan, prestaged, copy_stream_handle
            )
            if capturing:
                self._stage_mailbox(block, buffer, adapter_ids, adapter_bufs, copy_stream_handle)
            else:
                all_ids: Sequence[int] = (*base_ids, *adapter_ids) if adapter_ids else base_ids
                all_bufs: Sequence[torch.Tensor] = (
                    (*buffer.flat_raw_buffers, *adapter_bufs) if adapter_bufs else buffer.flat_raw_buffers
                )
                all_ptrs: Sequence[int] = (
                    (*base_ptrs, *(int(b.data_ptr()) for b in adapter_bufs)) if adapter_bufs else base_ptrs
                )
                keep_targets: Sequence[object] = (
                    (buffer.raw_slab, *adapter_bufs) if buffer.raw_slab is not None else all_bufs
                )
                # Single atomic FFI batch for base + adapter entries: in `pinned_only=True` mode,
                # Rust verifies every entry is pinned under one lock before issuing any DMA copy.
                ticket = transfer_tensors(
                    self.store,
                    all_ids,
                    all_bufs,
                    device=self.device,
                    stream=copy_stream_handle,
                    pointers=all_ptrs,
                    pinned_only=pinned_only,
                    on_ticket=lambda t, _targets: record_ticket(self._guard, copy_stream_handle, t, keep_targets),
                )
                if ticket is None:
                    buffer.current_key = restore_key
                    buffer.in_use = False
                    return False

            self._apply_block_post_copy(buffer, block, plan, prestaged, staged_plans, copy_stream_handle)
            self._record_ready_event(buffer, wait_compute=wait_compute)
        except BaseException:
            buffer.current_key = None
            buffer.in_use = False
            if restore_key is not None:
                self._stats["evictions"] += 1
            raise
        self._stream_sequence += 1
        buffer.last_use = self._stream_sequence
        buffer.current_key = key
        buffer.in_use = wait_compute
        return True

    def _release_buffer(self, buffer: _StreamBuffer, *, suppress_errors: bool = False) -> None:
        recorded = False
        try:
            with enter_device_context(self.device):
                if self._streams.copy is not None and buffer.reader_event is not None:
                    buffer.reader_event.record(torch.cuda.current_stream(self.device))
                    recorded = True
        except BaseException:
            if not suppress_errors:
                raise
        finally:
            if recorded:
                buffer.has_reader = True
            buffer.in_use = False

    def _prefetch_blocks(
        self, next_blocks: Sequence[BlockSpec], *, plan: AdapterPlan, capturing: bool = False
    ) -> None:
        if not next_blocks or (not capturing and self.device.type == "cpu" and self.store.runtime.backend != "fake"):
            return
        protected: set[int] = set()
        with enter_device_context(self.device):
            for next_block in next_blocks:
                key = (next_block.block_id, plan.version)
                buffers = self._buffers_by_layout[next_block.layout_key]
                if (existing := next((b for b in buffers if b.current_key == key), None)) is not None:
                    protected.add(id(existing))
                    continue
                if (chosen := _pick_idle_buffer(buffers, exclude=protected)) is None:
                    continue
                if not capturing:
                    active_ids = collect_block_entry_ids(next_block, plan)
                    if active_ids and not self.store._is_all_pinned(active_ids):
                        continue
                restore_key = chosen.current_key
                chosen.in_use = True
                chosen.current_key = None
                if self._stage_buffer(
                    chosen,
                    next_block,
                    key,
                    plan=plan,
                    wait_compute=False,
                    capturing=capturing,
                    pinned_only=not capturing,
                    restore_key=restore_key,
                ):
                    if restore_key is not None:
                        self._stats["evictions"] += 1
                    self._stats["prefetches"] += 1
                    protected.add(id(chosen))

    def _prefetch_host_blocks(self, next_blocks: Sequence[BlockSpec], *, plan: AdapterPlan) -> None:
        if not next_blocks:
            return
        current_keys = {
            buf.current_key
            for bufs in self._buffers_by_layout.values()
            for buf in bufs
            if buf.current_key is not None
        }
        self._guard.prefetch_entries(
            [
                eid
                for b in next_blocks
                if (b.block_id, plan.version) not in current_keys
                for eid in collect_block_entry_ids(b, plan)
            ]
        )

    def _resolve_prefetch_blocks(
        self, prefetch_modules: tuple[nn.Module, ...], *, skip_block_id: int | None = None
    ) -> tuple[BlockSpec, ...]:
        if not prefetch_modules:
            return ()
        blocks: list[BlockSpec] = []
        seen = set() if skip_block_id is None else {skip_block_id}
        for module in prefetch_modules:
            if (block := self._resolve_streamed_block(module)) is not None and block.block_id not in seen:
                seen.add(block.block_id)
                blocks.append(block)
        return tuple(blocks)

    def _prepare_enter(
        self,
        block: BlockSpec | None,
        prefetch_blocks: tuple[BlockSpec, ...],
        host_prefetch_blocks: tuple[BlockSpec, ...],
        *,
        capturing: bool,
        allow_capture_prefetch: bool,
    ) -> tuple[tuple[BlockSpec, ...], tuple[BlockSpec, ...]]:
        if self._mailbox is not None:
            self._mailbox.validate_status()
        if not capturing:
            was_captured = self._capture_state is not _CaptureState.IDLE
            if self._capture_state is _CaptureState.CAPTURING:
                self._capture_state = _CaptureState.CAPTURED
            if was_captured and self._stream_scope_depth == 0:
                self.invalidate_idle_buffers(clear_readers=True)
                return (), ()
            return prefetch_blocks, host_prefetch_blocks
        effective_prefetch = prefetch_blocks if allow_capture_prefetch else ()
        if block is None and not effective_prefetch:
            return (), ()
        require_open_mailbox(self._mailbox, "offloaded ModelLoader capture")
        self._start_capture_if_needed()
        return effective_prefetch, ()

    def _schedule_prefetch(
        self,
        prefetch_blocks: tuple[BlockSpec, ...],
        host_prefetch_blocks: tuple[BlockSpec, ...],
        *,
        plan: AdapterPlan,
        capturing: bool,
    ) -> None:
        self._prefetch_blocks(prefetch_blocks, plan=plan, capturing=capturing)
        if not capturing:
            self._prefetch_host_blocks(host_prefetch_blocks, plan=plan)

    @contextlib.contextmanager
    def enter_module(
        self,
        module: nn.Module,
        *,
        plan: AdapterPlan,
        prefetch_modules: tuple[nn.Module, ...] = (),
        host_prefetch_modules: tuple[nn.Module, ...] = (),
        allow_capture_prefetch: bool = False,
    ) -> Generator[None]:
        block = self._resolve_streamed_block(module)
        skip_id = None if block is None else block.block_id
        raw_prefetch = self._resolve_prefetch_blocks(prefetch_modules, skip_block_id=skip_id)
        raw_host_prefetch = (
            self._resolve_prefetch_blocks(host_prefetch_modules, skip_block_id=skip_id)
            if host_prefetch_modules
            else raw_prefetch
        )
        buffer: _StreamBuffer | None = None
        with enter_device_context(self.device):
            capturing = is_current_stream_capturing(self.store.runtime, self.device)
            prefetch_blocks, host_prefetch_blocks = self._prepare_enter(
                block,
                raw_prefetch,
                raw_host_prefetch,
                capturing=capturing,
                allow_capture_prefetch=allow_capture_prefetch,
            )
            if block is None:
                self._schedule_prefetch(prefetch_blocks, host_prefetch_blocks, plan=plan, capturing=capturing)
            else:
                key = (block.block_id, plan.version)
                buffer, is_hit = self._claim_buffer_for_enter(block, key)
                if is_hit:
                    try:
                        self._wait_ready_event(buffer)
                    except BaseException:
                        buffer.in_use = False
                        raise
                else:
                    self._stage_buffer(buffer, block, key, plan=plan, wait_compute=True, capturing=capturing)
                try:
                    for weight, tensor in zip(block.weights, buffer.active_tensors, strict=True):
                        set_targets(weight.targets, tensor)
                    self._schedule_prefetch(prefetch_blocks, host_prefetch_blocks, plan=plan, capturing=capturing)
                except BaseException:
                    self._release_buffer(buffer, suppress_errors=True)
                    raise

        if buffer is None:
            yield
            return
        exception_active = False
        try:
            yield
        except BaseException:
            exception_active = True
            raise
        finally:
            self._release_buffer(buffer, suppress_errors=exception_active)
