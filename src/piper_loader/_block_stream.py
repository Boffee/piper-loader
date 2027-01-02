"""Internal whole-block layout records, ping-pong streaming pool, prefetch scheduler, and graph capture."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from ._packing import FIELD_ALIGNMENT, ParameterTarget, align_up, set_targets, with_error_suppressed
from ._quantized import RegisteredQuantized, build_quantized_active, transcode_staged_on_stream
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
from .adapters import AdapterPlan, ParameterPlan, StagedParameterPlan, allocate_plan_staging, apply_staged_plan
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


@dataclass(frozen=True)
class _BlockPlan:
    """Pre-indexed immutable per-block staging, transcode, and adapter metadata for one `AdapterPlan`."""

    base_entry_ids: tuple[int, ...]
    prestaged: frozenset[int]
    quantized_transcodes: tuple[tuple[int, RegisteredQuantized], ...]
    parameter_plans: tuple[tuple[int, ParameterPlan], ...]
    adapter_entry_ids: tuple[int, ...]
    active_entry_ids: tuple[int, ...]


@dataclass(eq=False)
class _StreamBuffer:
    """One 64B-aligned ping-pong GPU streaming slot for overflow `offload_blocks`."""

    raw_by_weight: tuple[tuple[torch.Tensor, ...], ...]
    flat_raw_buffers: tuple[torch.Tensor, ...]
    base_active_tensors: tuple[torch.Tensor, ...]
    active_tensors: list[torch.Tensor]
    raw_buffer: torch.Tensor | None
    raw_spans: tuple[tuple[int, int], ...]
    has_custom_active: bool = False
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


def compute_block_buffer_bytes(weights: Sequence[BoundWeight]) -> int:
    """Return the 64B-aligned contiguous raw staging buffer byte size for `weights`."""
    cursor = 0
    for weight in weights:
        if weight.quantized is not None:
            for shape, dtype in zip(weight.quantized.field_shapes, weight.quantized.field_dtypes, strict=True):
                if (nbytes := math.prod(shape) * dtype.itemsize) > 0:
                    cursor = align_up(cursor + nbytes, FIELD_ALIGNMENT)
        elif not weight.is_meta and (nbytes := math.prod(weight.shape) * weight.dtype.itemsize) > 0:
            cursor = align_up(cursor + nbytes, FIELD_ALIGNMENT)
    return cursor


def _build_block_plan(block: BlockSpec, plan: AdapterPlan) -> _BlockPlan:
    base_ids: list[int] = []
    prestaged: set[int] = set()
    quantized_transcodes: list[tuple[int, RegisteredQuantized]] = []
    parameter_plans: list[tuple[int, ParameterPlan]] = []
    adapter_ids: list[int] = []
    changed_base = False
    for index, weight in enumerate(block.weights):
        parameter_plan = plan.per_parameter.get(weight.full_name) if plan.per_parameter else None
        planned_value = None if parameter_plan is None else parameter_plan.value
        is_prestaged = planned_value is not None and not weight.is_meta
        if not weight.is_meta:
            if is_prestaged:
                assert planned_value is not None
                assert planned_value.entry_id is not None
                base_ids.append(planned_value.entry_id)
                prestaged.add(index)
                changed_base = True
            else:
                base_ids.extend(weight.entry_ids)
                if weight.quantized is not None and weight.quantized.needs_transcode:
                    quantized_transcodes.append((index, weight.quantized))
        if parameter_plan is not None:
            parameter_plans.append((index, parameter_plan))
            adapter_ids.extend(parameter_plan.collect_entry_ids(include_value=not is_prestaged))
    resolved_base = tuple(base_ids) if changed_base else block.flat_entry_ids
    unique_adapter = tuple(dict.fromkeys(adapter_ids))
    active_ids = tuple(dict.fromkeys((*resolved_base, *unique_adapter) if unique_adapter else resolved_base))
    return _BlockPlan(
        resolved_base, frozenset(prestaged), tuple(quantized_transcodes),
        tuple(parameter_plans), unique_adapter, active_ids,
    )


def _allocate_stream_buffer(block: BlockSpec, device: torch.device) -> _StreamBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    flat_raw_buffers: list[torch.Tensor] = []
    raw_spans: list[tuple[int, int]] = []
    base_active_tensors: list[torch.Tensor] = []
    active_tensors: list[torch.Tensor] = []
    total_bytes = compute_block_buffer_bytes(block.weights)
    with torch.inference_mode(False):
        allocate = torch.zeros if device.type == "cpu" else torch.empty
        raw_buffer = allocate((total_bytes,), dtype=torch.uint8, device=device) if total_bytes > 0 else None
        cursor = 0

        def _view_from_buffer(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            nonlocal cursor
            nbytes = math.prod(shape) * dtype.itemsize
            if nbytes == 0:
                raw_spans.append((cursor, 0))
                return torch.empty(shape, dtype=dtype, device=device)
            assert raw_buffer is not None
            offset = cursor
            cursor = align_up(offset + nbytes, FIELD_ALIGNMENT)
            raw_spans.append((offset, nbytes))
            return raw_buffer[offset : offset + nbytes].view(dtype).reshape(shape)

        for weight in block.weights:
            if weight.quantized is not None:
                q = weight.quantized
                raw_map = {
                    name: _view_from_buffer(shape, dtype)
                    for name, shape, dtype in zip(q.field_names, q.field_shapes, q.field_dtypes, strict=True)
                }
                raws = tuple(raw_map[name] for name in q.field_names)
                active = build_quantized_active(q, raw_map, device)
            elif weight.is_meta:
                raws, active = (), torch.empty(weight.shape, dtype=weight.dtype, device="meta")
            else:
                view = _view_from_buffer(weight.shape, weight.dtype)
                raws, active = (view,), view
            raw_by_weight.append(raws)
            flat_raw_buffers.extend(raws)
            base_active_tensors.append(active)
            active_tensors.append(active)
    ready_event = reader_event = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            ready_event = torch.cuda.Event(enable_timing=False)
            reader_event = torch.cuda.Event(enable_timing=False)
    return _StreamBuffer(
        tuple(raw_by_weight), tuple(flat_raw_buffers), tuple(base_active_tensors), active_tensors,
        raw_buffer, tuple(raw_spans), ready_event=ready_event, reader_event=reader_event,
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
        self._block_plans: Mapping[int, _BlockPlan] = self._build_block_plans(plan)
        self._block_stages: dict[int, SegmentedStage] = {}
        self._adapter_stages: dict[int, SegmentedStage] = {}
        self._capture_state = _CaptureState.IDLE
        self._capture_epoch: int | None = None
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
        return self._stream_scope_depth > 0 or any(
            buf.in_use for bufs in self._buffers_by_layout.values() for buf in bufs
        )

    def _build_block_plans(self, plan: AdapterPlan) -> Mapping[int, _BlockPlan]:
        return MappingProxyType({block.block_id: _build_block_plan(block, plan) for block in self._overflow})

    def _get_block_plan(self, block: BlockSpec, plan: AdapterPlan) -> _BlockPlan:
        return self._block_plans[block.block_id] if plan is self._active_plan else _build_block_plan(block, plan)

    def collect_offloaded_entry_groups(self) -> list[list[int]]:
        """Return per-block active entry ID groups for streamed overflow blocks."""
        return [list(ids) for b in self._overflow if (ids := self._block_plans[b.block_id].active_entry_ids)]

    def _register_mailbox_stages(
        self, mailbox: MailboxHandle, block_plans: Mapping[int, _BlockPlan], segment_bytes: int
    ) -> tuple[dict[int, SegmentedStage], dict[int, SegmentedStage]]:
        raw_bufs = [b.raw_buffer for bufs in self._buffers_by_layout.values() for b in bufs if b.raw_buffer is not None]
        mailbox.register_keep_alive([self._guard, *raw_bufs])

        block_stages: dict[int, SegmentedStage] = {}
        adapter_entry_ids: list[int] = []
        for block in self._overflow:
            block_plan = block_plans[block.block_id]
            adapter_entry_ids.extend(block_plan.adapter_entry_ids)
            sample = self._buffers_by_layout[block.layout_key][0]
            if sample.raw_buffer is None:
                continue
            spans = tuple((eid, o, s) for eid, (o, s) in zip(block_plan.base_entry_ids, sample.raw_spans, strict=True))
            stage = mailbox.register_segmented_stage(spans, int(sample.raw_buffer.numel()), segment_bytes)
            if stage is not None:
                block_stages[block.block_id] = stage

        adapter_stages: dict[int, SegmentedStage] = {}
        for eid in dict.fromkeys(adapter_entry_ids):
            entry_bytes = self.store._raw.get_entry_bytes(eid)
            if entry_bytes > 0:
                stage = mailbox.register_segmented_stage(((eid, 0, entry_bytes),), entry_bytes, segment_bytes)
                if stage is not None:
                    adapter_stages[eid] = stage
        return block_stages, adapter_stages

    def open_mailbox(self, plan: AdapterPlan | None = None) -> None:
        target_plan = self._active_plan if plan is None else plan
        if not self.can_use_mailbox:
            self._active_plan = target_plan
            self._block_plans = self._build_block_plans(target_plan)
            return
        if self.has_open_mailbox:
            return
        target_plans = self._build_block_plans(target_plan)
        adapter_entry_ids = dict.fromkeys(
            eid for block_plan in target_plans.values() for eid in block_plan.adapter_entry_ids
        )
        max_buf = max(
            (
                *(compute_block_buffer_bytes(b.weights) for b in self._overflow),
                *(self.store._raw.get_entry_bytes(eid) for eid in adapter_entry_ids),
            ),
            default=_BLOCK_MAILBOX_SEGMENT_BYTES,
        )
        seg_bytes = align_up(min(_BLOCK_MAILBOX_SEGMENT_BYTES, max(64, max_buf)), 64)
        self._mailbox_segment_bytes = seg_bytes
        mailbox = MailboxHandle(
            self.store.runtime, self.device, store=self.store, max_entries=_BLOCK_MAILBOX_MAX_ENTRIES,
            max_slabs=1, max_slab_bytes=(seg_bytes,), max_bounce_entries=_BLOCK_MAILBOX_MAX_ENTRIES,
            enable_evict=False, guard=self._guard,
        )
        try:
            block_stages, adapter_stages = self._register_mailbox_stages(mailbox, target_plans, seg_bytes)
            if self.device.type == "cuda" and mailbox.stager is not None:
                with enter_device_context(self.device):
                    torch.cuda.current_stream(self.device).synchronize()
        except BaseException:
            with contextlib.suppress(BaseException):
                mailbox.close()
            raise
        self._mailbox = mailbox
        self._block_stages, self._adapter_stages = block_stages, adapter_stages
        self._active_plan, self._block_plans = target_plan, target_plans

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
            self._capture_epoch = None

    @contextlib.contextmanager
    def _enter_copy_context(self, stream: int) -> Generator[None]:
        copy = self._streams.copy
        use_copy = copy is not None and stream == int(copy.cuda_stream)
        stream_ctx = torch.cuda.stream(copy) if use_copy else contextlib.nullcontext()
        with torch.inference_mode(False), enter_device_context(self.device), stream_ctx:
            yield

    def _stage_mailbox(
        self, block: BlockSpec, buffer: _StreamBuffer,
        adapter_entry_ids: Sequence[int], adapter_buffers: Sequence[torch.Tensor], stream: int,
    ) -> None:
        mailbox = require_open_mailbox(self._mailbox, "offloaded ModelLoader capture")
        with self._enter_copy_context(stream):
            if buffer.raw_buffer is not None and (block_stage := self._block_stages.get(block.block_id)) is not None:
                mailbox.fetch_segmented_stage(block_stage, buffer.raw_buffer)
            for eid, buf in zip(adapter_entry_ids, adapter_buffers, strict=True):
                if int(buf.nbytes) > 0:
                    mailbox.fetch_segmented_stage(
                        self._adapter_stages[eid], buf.reshape(-1).view(torch.uint8), keep_alive=(buf,)
                    )

    def resolve_block(self, module: nn.Module) -> BlockSpec | None:
        raw = unwrap_module(module)
        if (block := self._streamed_by_module_id.get(id(raw))) is not None:
            return block
        if id(raw) not in self._known_model_modules:
            raise ValueError(f"Module {type(raw).__name__} does not belong to this ModelLoader's model.")
        return None

    def resolve_blocks(self, modules: Sequence[nn.Module]) -> tuple[BlockSpec | None, ...]:
        return tuple(self.resolve_block(module) for module in modules)

    def _get_fake_capture_epoch(self) -> int | None:
        if self.store.runtime.backend != "fake":
            return None
        return self.store.runtime._get_fake_stats().get("capture_epochs")

    def _start_capture_if_needed(self) -> None:
        epoch: int | None = None
        if self._streams.copy is not None:
            new_capture = not self.store.runtime.is_stream_capturing(self._streams.get_copy_handle())
        else:
            epoch = self._get_fake_capture_epoch()
            new_capture = (
                epoch != self._capture_epoch
                if epoch is not None
                else self._capture_state is not _CaptureState.CAPTURING
            )
        if not new_capture:
            return
        self._guard.clear_prefetch()
        self.invalidate_idle_buffers(clear_readers=True)
        self._capture_state = _CaptureState.CAPTURING
        if self._streams.copy is None:
            self._capture_epoch = epoch
        self._streams.fork_copy_from_compute()

    def enter_stream_scope(self) -> None:
        outermost = self._stream_scope_depth == 0
        self._stream_scope_depth += 1
        if not outermost:
            return
        if is_current_stream_capturing(self.store.runtime, self.device):
            if self._streams.copy is not None:
                with enter_device_context(self.device):
                    if not self.store.runtime.is_stream_capturing(self._streams.get_copy_handle()):
                        self.invalidate_idle_buffers(clear_readers=True)
            elif (epoch := self._get_fake_capture_epoch()) is not None and epoch != self._capture_epoch:
                self.invalidate_idle_buffers(clear_readers=True)
        elif self._capture_state is not _CaptureState.IDLE:
            self._capture_state = _CaptureState.CAPTURED
            self._capture_epoch = None
            self.invalidate_idle_buffers(clear_readers=True)

    def exit_stream_scope(self, *, exception_active: bool) -> None:
        self._stream_scope_depth -= 1
        if self._stream_scope_depth != 0:
            return
        copy_capturing = False
        if self._streams.copy is not None:
            with enter_device_context(self.device):
                copy_capturing = self.store.runtime.is_stream_capturing(self._streams.get_copy_handle())
                compute_capturing = is_current_stream_capturing(self.store.runtime, self.device)
                if copy_capturing or (not compute_capturing and self._capture_state is not _CaptureState.IDLE):
                    compute_stream = torch.cuda.current_stream(self.device)
                    for bufs in self._buffers_by_layout.values():
                        for buf in bufs:
                            if buf.ready_event is not None and not buf.in_use and buf.current_key is not None:
                                with with_error_suppressed(exception_active):
                                    compute_stream.wait_event(buf.ready_event)
        if self._capture_state is not _CaptureState.IDLE:
            self.invalidate_idle_buffers(clear_readers=not copy_capturing)
            if (
                self._streams.copy is None
                and self._capture_state is _CaptureState.CAPTURING
                and self._get_fake_capture_epoch() is None
            ):
                self._capture_state = _CaptureState.CAPTURED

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
        self, block_plan: _BlockPlan, stream: int
    ) -> tuple[tuple[StagedParameterPlan, ...], list[int], list[torch.Tensor]]:
        if not block_plan.parameter_plans:
            return (), [], []
        staged_plans: list[StagedParameterPlan] = []
        adapter_ids: list[int] = []
        adapter_bufs: list[torch.Tensor] = []
        with self._enter_copy_context(stream):
            for index, parameter_plan in block_plan.parameter_plans:
                staged, eids, bufs = allocate_plan_staging(
                    parameter_plan, self.device, value_prestaged=index in block_plan.prestaged
                )
                staged_plans.append(staged)
                adapter_ids.extend(eids)
                adapter_bufs.extend(bufs)
        return tuple(staged_plans), adapter_ids, adapter_bufs

    def _apply_block_post_copy(
        self, buffer: _StreamBuffer, block_plan: _BlockPlan,
        staged_plans: Sequence[StagedParameterPlan], stream: int, *, capturing: bool,
    ) -> None:
        if buffer.has_custom_active:
            buffer.active_tensors[:] = buffer.base_active_tensors
            buffer.has_custom_active = False
        if not block_plan.quantized_transcodes and not block_plan.parameter_plans:
            return
        compute_stream = torch.cuda.current_stream(self.device) if self._streams.copy is not None else None
        retained: list[object] = []
        synthesized_storage: list[torch.Tensor] = []
        with self._enter_copy_context(stream):
            for index, registered in block_plan.quantized_transcodes:
                raw_map = dict(zip(registered.field_names, buffer.raw_by_weight[index], strict=True))
                transcode_staged_on_stream(registered, raw_map, buffer.base_active_tensors[index])
            for (index, parameter_plan), staged_plan in zip(block_plan.parameter_plans, staged_plans, strict=True):
                base_active = buffer.base_active_tensors[index]
                result = apply_staged_plan(
                    base_active, parameter_plan, staged_plan,
                    device=self.device, value_prestaged=index in block_plan.prestaged,
                )
                buffer.active_tensors[index] = result
                if result is not base_active:
                    buffer.has_custom_active = True
                    if result.device.type != "meta":
                        retained.append(result)
                        if isinstance(result, QuantizedWeight):
                            storage_tensors = tuple(result.as_storage()[0].values())
                            retained.extend(storage_tensors)
                            synthesized_storage.extend(storage_tensors)
                        else:
                            synthesized_storage.append(result)
        if compute_stream is not None:
            for tensor in synthesized_storage:
                if tensor.device.type == "cuda":
                    tensor.record_stream(compute_stream)
        if capturing and retained:
            require_open_mailbox(self._mailbox, "offloaded ModelLoader capture").register_keep_alive(retained)

    def _record_ready_event(self, buffer: _StreamBuffer, *, wait_compute: bool) -> None:
        if self._streams.copy is not None and buffer.ready_event is not None:
            buffer.ready_event.record(self._streams.copy)
            if wait_compute:
                torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)

    def _stage_buffer(
        self, buffer: _StreamBuffer, block: BlockSpec, key: tuple[int, int], *,
        plan: AdapterPlan, wait_compute: bool, capturing: bool,
        pinned_only: bool = False, restore_key: tuple[int, int] | None = None,
    ) -> bool:
        # `buffer` is exclusively reserved (`in_use=True`, `current_key=None`) before any DMA.
        copy_handle = self._streams.get_copy_handle()
        block_plan = self._get_block_plan(block, plan)
        try:
            if self._streams.copy is not None:
                if buffer.has_reader and buffer.reader_event is not None:
                    self._streams.copy.wait_event(buffer.reader_event)
                if not capturing and self._capture_state is not _CaptureState.IDLE:
                    self._streams.fork_copy_from_compute()
            staged_plans, adapter_ids, adapter_bufs = self._allocate_block_adapters(block_plan, copy_handle)
            if capturing:
                self._stage_mailbox(block, buffer, adapter_ids, adapter_bufs, copy_handle)
            else:
                all_ids = (*block_plan.base_entry_ids, *adapter_ids) if adapter_ids else block_plan.base_entry_ids
                all_bufs = (*buffer.flat_raw_buffers, *adapter_bufs) if adapter_bufs else buffer.flat_raw_buffers
                keep_targets = (buffer.raw_buffer, *adapter_bufs) if buffer.raw_buffer is not None else all_bufs
                ticket = transfer_tensors(
                    self.store, all_ids, all_bufs, device=self.device, stream=copy_handle,
                    guard=self._guard, keep_alive=keep_targets, pinned_only=pinned_only,
                )
                if ticket is None:
                    buffer.current_key, buffer.in_use = restore_key, False
                    return False
            self._apply_block_post_copy(buffer, block_plan, staged_plans, copy_handle, capturing=capturing)
            self._record_ready_event(buffer, wait_compute=wait_compute)
        except BaseException:
            if capturing:
                with contextlib.suppress(BaseException), enter_device_context(self.device):
                    self._record_ready_event(buffer, wait_compute=True)
            buffer.current_key, buffer.in_use = None, False
            if restore_key is not None:
                self._stats["evictions"] += 1
            raise
        self._stream_sequence += 1
        buffer.last_use, buffer.current_key, buffer.in_use = self._stream_sequence, key, wait_compute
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

    def _prefetch_blocks(self, next_blocks: Sequence[BlockSpec], *, plan: AdapterPlan, capturing: bool = False) -> None:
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
                    active_ids = self._get_block_plan(next_block, plan).active_entry_ids
                    if active_ids and not self.store._is_all_pinned(active_ids):
                        continue
                restore_key = chosen.current_key
                chosen.in_use = True
                chosen.current_key = None
                if self._stage_buffer(
                    chosen, next_block, key, plan=plan, wait_compute=False, capturing=capturing,
                    pinned_only=not capturing, restore_key=restore_key,
                ):
                    if restore_key is not None:
                        self._stats["evictions"] += 1
                    self._stats["prefetches"] += 1
                    protected.add(id(chosen))

    def _prefetch_host_blocks(
        self, next_blocks: Sequence[BlockSpec], *, start: int, skip_block_id: int | None, plan: AdapterPlan
    ) -> None:
        if start >= len(next_blocks):
            return
        skip_ids: set[int] = {
            buf.current_key[0]
            for bufs in self._buffers_by_layout.values()
            for buf in bufs
            if buf.current_key is not None and buf.current_key[1] == plan.version
        }
        if skip_block_id is not None:
            skip_ids.add(skip_block_id)
        entry_ids: list[int] = []
        for idx in range(start, len(next_blocks)):
            block = next_blocks[idx]
            if block.block_id in skip_ids:
                continue
            skip_ids.add(block.block_id)
            entry_ids.extend(self._get_block_plan(block, plan).active_entry_ids)
        if entry_ids:
            self._guard.prefetch_entries(entry_ids)

    def _prepare_enter(
        self, block: BlockSpec | None, prefetch_blocks: tuple[BlockSpec, ...], *,
        capturing: bool, allow_capture_prefetch: bool,
    ) -> tuple[tuple[BlockSpec, ...], bool]:
        if self._mailbox is not None:
            self._mailbox.validate_status()
        if not capturing:
            was_captured = self._capture_state is not _CaptureState.IDLE
            if self._capture_state is _CaptureState.CAPTURING:
                self._capture_state = _CaptureState.CAPTURED
            self._capture_epoch = None
            if was_captured and self._stream_scope_depth == 0:
                self.invalidate_idle_buffers(clear_readers=True)
                return (), False
            return prefetch_blocks, True
        effective_prefetch = prefetch_blocks if allow_capture_prefetch else ()
        if block is None and not effective_prefetch:
            return (), False
        require_open_mailbox(self._mailbox, "offloaded ModelLoader capture")
        self._start_capture_if_needed()
        return effective_prefetch, False

    def _schedule_prefetch(
        self, prefetch_blocks: tuple[BlockSpec, ...], host_blocks: Sequence[BlockSpec], *,
        host_start: int, skip_id: int | None, plan: AdapterPlan, capturing: bool, run_host: bool,
    ) -> None:
        self._prefetch_blocks(prefetch_blocks, plan=plan, capturing=capturing)
        if run_host:
            self._prefetch_host_blocks(host_blocks, start=host_start, skip_block_id=skip_id, plan=plan)

    @contextlib.contextmanager
    def enter_block(
        self, block: BlockSpec | None, *, plan: AdapterPlan,
        prefetch_blocks: tuple[BlockSpec, ...] = (), host_prefetch_blocks: Sequence[BlockSpec] = (),
        host_prefetch_start: int = 0, allow_capture_prefetch: bool = False,
    ) -> Generator[None]:
        skip_id = None if block is None else block.block_id
        buffer: _StreamBuffer | None = None
        with enter_device_context(self.device):
            capturing = is_current_stream_capturing(self.store.runtime, self.device)
            effective_prefetch, run_host = self._prepare_enter(
                block, prefetch_blocks, capturing=capturing, allow_capture_prefetch=allow_capture_prefetch
            )
            if block is None:
                self._schedule_prefetch(
                    effective_prefetch, host_prefetch_blocks, host_start=host_prefetch_start,
                    skip_id=skip_id, plan=plan, capturing=capturing, run_host=run_host,
                )
            else:
                key = (block.block_id, plan.version)
                buffer, is_hit = self._claim_buffer_for_enter(block, key)
                if is_hit:
                    try:
                        if self._streams.copy is not None and buffer.ready_event is not None:
                            torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)
                    except BaseException:
                        buffer.in_use = False
                        raise
                else:
                    self._stage_buffer(buffer, block, key, plan=plan, wait_compute=True, capturing=capturing)
                try:
                    for weight, tensor in zip(block.weights, buffer.active_tensors, strict=True):
                        set_targets(weight.targets, tensor)
                    self._schedule_prefetch(
                        effective_prefetch, host_prefetch_blocks, host_start=host_prefetch_start,
                        skip_id=skip_id, plan=plan, capturing=capturing, run_host=run_host,
                    )
                except BaseException:
                    self._release_buffer(buffer, suppress_errors=True)
                    raise

        if buffer is None:
            yield
            return
        exception_active = False
        try:
            yield
        except BaseException as exc:
            exception_active = not isinstance(exc, GeneratorExit)
            raise
        finally:
            self._release_buffer(buffer, suppress_errors=exception_active)

    @contextlib.contextmanager
    def enter_module(
        self, module: nn.Module, *, plan: AdapterPlan,
        prefetch_modules: tuple[nn.Module, ...] = (), allow_capture_prefetch: bool = False,
    ) -> Generator[None]:
        block = self.resolve_block(module)
        seen = set() if block is None else {block.block_id}
        prefetch_blocks: list[BlockSpec] = []
        for prefetch_module in prefetch_modules:
            if (resolved := self.resolve_block(prefetch_module)) is not None and resolved.block_id not in seen:
                seen.add(resolved.block_id)
                prefetch_blocks.append(resolved)
        resolved_prefetch = tuple(prefetch_blocks)
        with self.enter_block(
            block, plan=plan, prefetch_blocks=resolved_prefetch,
            host_prefetch_blocks=resolved_prefetch, allow_capture_prefetch=allow_capture_prefetch,
        ):
            yield
