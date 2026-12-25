"""Internal whole-block streaming buffer manager, prefetch scheduler, and graph-capture engine."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Generator, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from ._adapters import AdapterPlan, apply_parameter_plan
from ._packing import ParameterTarget, align_up, set_targets
from ._quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    transcode_staged_on_stream,
)
from ._staging import (
    EntryGuard,
    MailboxHandle,
    StageBatchCallback,
    StreamPair,
    can_use_mailbox,
    enter_device_context,
    transfer_tensors,
)
from .host_store import HostStore

_BLOCK_MAILBOX_SEGMENT_BYTES = 1024 * 1024
_BLOCK_MAILBOX_MAX_ENTRIES = 16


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
    active_depth: int = 0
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


def _allocate_stream_buffer(block: BlockSpec, device: torch.device) -> BlockBuffer:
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


def _pick_idle_buffer(
    buffers: Sequence[BlockBuffer], *, exclude: frozenset[int] | set[int] = frozenset()
) -> BlockBuffer | None:
    best_lru: BlockBuffer | None = None
    for buffer in buffers:
        if buffer.active_depth > 0 or id(buffer) in exclude:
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


class BlockStreamer:
    """Ping-pong GPU streaming buffer manager, prefetch scheduler, and capture mailbox for `BlockLoader`."""

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        streams: StreamPair,
        guard: EntryGuard,
        *,
        num_block_buffers: int,
    ) -> None:
        self.store = store
        self.device = device
        self._streams = streams
        self._guard = guard
        self._num_block_buffers = num_block_buffers
        self._mailbox: MailboxHandle | None = None
        self._mailbox_segment_bytes = _BLOCK_MAILBOX_SEGMENT_BYTES

        self._known_model_modules: frozenset[int] = frozenset()
        self._buffers_by_layout: dict[tuple[object, ...], list[BlockBuffer]] = {}
        self._streamed_by_module_id: dict[int, BlockSpec] = {}

        self._graph_captured = self._was_capturing = False
        self._buffer_lock = threading.Lock()
        self._stream_scope_depth = self._stream_sequence = 0
        self._stats: dict[str, int] = {"hits": 0, "misses": 0, "prefetches": 0, "evictions": 0}

    def set_known_model_modules(self, known_model_modules: frozenset[int]) -> None:
        self._known_model_modules = known_model_modules

    @property
    def is_offloaded(self) -> bool:
        return bool(self._streamed_by_module_id)

    @property
    def num_streamed_blocks(self) -> int:
        return len(self._streamed_by_module_id)

    @property
    def can_use_mailbox(self) -> bool:
        return can_use_mailbox(self.store, self.device)

    @property
    def has_open_mailbox(self) -> bool:
        return self._mailbox is not None and self._mailbox.is_open

    @property
    def has_gpu_state(self) -> bool:
        with self._buffer_lock:
            return (
                bool(self._buffers_by_layout)
                or bool(self._streamed_by_module_id)
                or (self._mailbox is not None and self._mailbox.is_open)
            )

    def has_active_stream(self) -> bool:
        with self._buffer_lock:
            return any(
                buffer.active_depth > 0
                for buffers in self._buffers_by_layout.values()
                for buffer in buffers
            )

    def snapshot_stats(self) -> dict[str, int]:
        with self._buffer_lock:
            return dict(self._stats)

    def collect_streamed_blocks(self) -> tuple[BlockSpec, ...]:
        return tuple(self._streamed_by_module_id.values())

    def _open_mailbox(self, overflow: Sequence[BlockSpec]) -> None:
        if not overflow or not self.can_use_mailbox:
            return
        if self._mailbox is not None and self._mailbox.is_open:
            return
        max_weight_bytes = max(
            (weight.vram_bytes for block in overflow for weight in block.weights),
            default=_BLOCK_MAILBOX_SEGMENT_BYTES,
        )
        segment_bytes = align_up(min(_BLOCK_MAILBOX_SEGMENT_BYTES, max(64, max_weight_bytes)), 64)
        self._mailbox_segment_bytes = segment_bytes
        self._mailbox = MailboxHandle(
            self.store,
            self.device,
            num_slots=2,
            max_entries=_BLOCK_MAILBOX_MAX_ENTRIES,
            max_slabs=1,
            max_slab_bytes=(segment_bytes,),
            max_bounce_entries=_BLOCK_MAILBOX_MAX_ENTRIES,
            enable_evict=False,
            guard=self._guard,
        )

    def drain_mailbox(self) -> None:
        if self._mailbox is not None and self._mailbox.is_open:
            self._mailbox.drain()

    def restore_mailbox_if_offloaded(self) -> None:
        if self.is_offloaded:
            self._open_mailbox(list(self._streamed_by_module_id.values()))

    def invalidate_idle_buffers(self, *, clear_readers: bool = False) -> None:
        with self._buffer_lock:
            for buffers in self._buffers_by_layout.values():
                for buffer in buffers:
                    if buffer.active_depth == 0:
                        buffer.resident = None
                        if clear_readers:
                            buffer.has_reader = False

    def close_mailbox(self) -> None:
        mailbox = self._mailbox
        self._mailbox = None
        try:
            if mailbox is not None:
                mailbox.close()
        finally:
            self.invalidate_idle_buffers(clear_readers=True)
            with self._buffer_lock:
                self._graph_captured = False
                self._was_capturing = False

    def _stage_graph_batch(
        self,
        entry_ids: Sequence[int],
        buffers: Sequence[torch.Tensor],
        stream: int,
    ) -> None:
        if not entry_ids:
            return
        mailbox = self._mailbox
        if mailbox is None or not mailbox.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded ModelLoader capture.")
        mailbox.validate_status()
        copy_stream = self._streams.copy
        stream_context: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(copy_stream)
            if copy_stream is not None and stream == int(copy_stream.cuda_stream)
            else contextlib.nullcontext()
        )
        segment_bytes = self._mailbox_segment_bytes
        with torch.inference_mode(False), enter_device_context(self.device), stream_context:
            for entry_id, buffer in zip(entry_ids, buffers, strict=True):
                mailbox.fetch_segmented_tensor(
                    entry_id, buffer, segment_bytes, keep_alive=(self._guard,)
                )

    def apply_weight_post_copy(
        self,
        weight: BoundWeight,
        index: int,
        buffer: BlockBuffer,
        plan: AdapterPlan,
        stream: int,
        *,
        stage_callback: StageBatchCallback | None = None,
        value_prestaged: bool = False,
    ) -> None:
        parameter_plan = plan.per_parameter.get(weight.full_name)
        if parameter_plan is None or parameter_plan.value is None:
            base_active = buffer.base_active_tensors[index]
            assert base_active is not None, f"Missing base active buffer for {weight.full_name!r}."
            buffer.active_tensors[index] = base_active
            if weight.quantized is not None:
                raw_map = dict(
                    zip(weight.quantized.slot_names, buffer.raw_by_weight[index], strict=True)
                )
                transcode_staged_on_stream(weight.quantized, raw_map, base_active)
        if parameter_plan is not None:
            target = (
                buffer.base_active_tensors[index]
                if value_prestaged
                else buffer.active_tensors[index]
            )
            assert target is not None
            buffer.active_tensors[index] = apply_parameter_plan(
                target,
                parameter_plan,
                value_prestaged=value_prestaged,
                store=self.store,
                stream=stream,
                device=self.device,
                stage_callback=stage_callback,
                on_ticket=lambda ticket, targets: record_ticket(
                    self._guard, stream, ticket, targets
                ),
            )

    def run_post_copy_operations(
        self,
        block: BlockSpec,
        buffer: BlockBuffer,
        stream: int,
        *,
        plan: AdapterPlan,
        stage_callback: StageBatchCallback | None = None,
        prestaged_value_indices: frozenset[int] | set[int] = frozenset(),
    ) -> None:
        copy_stream = self._streams.copy
        stream_context: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(copy_stream)
            if copy_stream is not None and stream == int(copy_stream.cuda_stream)
            else contextlib.nullcontext()
        )
        with torch.inference_mode(False), enter_device_context(self.device), stream_context:
            for index, weight in enumerate(block.weights):
                self.apply_weight_post_copy(
                    weight,
                    index,
                    buffer,
                    plan,
                    stream,
                    stage_callback=stage_callback,
                    value_prestaged=index in prestaged_value_indices,
                )

    def prepare_overflow_buffers(self, overflow: Sequence[BlockSpec]) -> None:
        for block in overflow:
            restore_block_meta(block)
        self._buffers_by_layout.clear()
        if not overflow:
            return
        self._streams.prepare_cuda()
        by_layout: dict[tuple[object, ...], list[BlockSpec]] = {}
        for block in overflow:
            by_layout.setdefault(block.layout_key, []).append(block)
        with enter_device_context(self.device):
            for key, group in by_layout.items():
                num_buffers = min(self._num_block_buffers, len(group))
                self._buffers_by_layout[key] = [
                    _allocate_stream_buffer(group[0], self.device) for _ in range(num_buffers)
                ]
        self._open_mailbox(overflow)

    def commit_streamed(self, overflow: Sequence[BlockSpec]) -> None:
        self._streamed_by_module_id = {id(block.module): block for block in overflow}

    def clear_streaming_buffers(self) -> None:
        self._buffers_by_layout.clear()

    def clear_streamed(self) -> None:
        self._streamed_by_module_id.clear()

    # --- Streaming primitives backing `use_block()` and `stream_blocks()` ---

    def _resolve_streamed_block(self, module: nn.Module) -> BlockSpec | None:
        raw = unwrap_module(module)
        if (block := self._streamed_by_module_id.get(id(raw))) is not None:
            return block
        if id(raw) not in self._known_model_modules:
            raise ValueError(
                f"Module {type(raw).__name__} does not belong to this ModelLoader's model."
            )
        return None

    def _start_capture_if_needed(self, copy_stream: int) -> None:
        new_capture = (
            not self.store.runtime.is_stream_capturing(copy_stream)
            if self._streams.copy is not None
            else not self._was_capturing
        )
        if not new_capture:
            return
        self.invalidate_idle_buffers(clear_readers=True)
        with self._buffer_lock:
            self._graph_captured = True
            self._was_capturing = True
        self._streams.fork_copy_from_compute()

    def enter_stream_scope(self) -> None:
        with self._buffer_lock:
            outermost = self._stream_scope_depth == 0
            self._stream_scope_depth += 1
        if not outermost:
            return
        with enter_device_context(self.device):
            capturing = self.store.runtime.is_stream_capturing(self._streams.get_compute_handle())
        if capturing:
            if self._streams.copy is None:
                with self._buffer_lock:
                    self._was_capturing = False
        elif self._graph_captured:
            self.invalidate_idle_buffers(clear_readers=True)

    def exit_stream_scope(self, *, exception_active: bool) -> None:
        with self._buffer_lock:
            self._stream_scope_depth -= 1
            outermost = self._stream_scope_depth == 0
        if not outermost:
            return
        copy_capturing = False
        if self._streams.copy is not None:
            with enter_device_context(self.device):
                copy_capturing = self.store.runtime.is_stream_capturing(
                    self._streams.get_copy_handle()
                )
                if copy_capturing or self._graph_captured:
                    # Join any unconsumed lookahead prefetch (e.g. early `break` or tail
                    # prefetch) back onto compute stream before invalidating idle buffers.
                    compute_stream = torch.cuda.current_stream(self.device)
                    with self._buffer_lock:
                        pending = [
                            buffer
                            for buffers in self._buffers_by_layout.values()
                            for buffer in buffers
                            if buffer.active_depth == 0
                            and buffer.resident is not None
                            and buffer.ready_event is not None
                        ]
                    for buffer in pending:
                        assert buffer.ready_event is not None
                        if exception_active:
                            with contextlib.suppress(BaseException):
                                compute_stream.wait_event(buffer.ready_event)
                        else:
                            compute_stream.wait_event(buffer.ready_event)
        if self._graph_captured:
            # Keep `has_reader` intact while still inside an active capture so sequential
            # `stream()` loops sharing a layout still wait for prior readers on compute stream.
            self.invalidate_idle_buffers(clear_readers=not copy_capturing)

    def _claim_buffer_for_enter(
        self, block: BlockSpec, key: tuple[int, int]
    ) -> tuple[BlockBuffer, bool, bool]:
        """Atomically claim a re-entrant/cache hit or reserve an idle buffer for staging."""
        with self._buffer_lock:
            buffers = self._buffers_by_layout[block.layout_key]
            hit = next((buffer for buffer in buffers if buffer.resident == key), None)
            if hit is not None:
                is_active = hit.active_depth > 0
                hit.active_depth += 1
                self._stream_sequence += 1
                hit.last_use = self._stream_sequence
                self._stats["hits"] += 1
                return hit, True, is_active
            chosen = _pick_idle_buffer(buffers)
            if chosen is None:
                raise RuntimeError(
                    f"No idle GPU streaming buffer available for block {block.block_id}."
                )
            chosen.active_depth = 1
            self._stats["misses"] += 1
            if chosen.resident is not None:
                self._stats["evictions"] += 1
            chosen.resident = None
            return chosen, False, False

    def _claim_buffer_for_prefetch(
        self, block: BlockSpec, key: tuple[int, int], *, protected: set[int]
    ) -> BlockBuffer | None:
        """Atomically reserve an idle buffer for best-effort prefetch, or return `None`."""
        with self._buffer_lock:
            buffers = self._buffers_by_layout[block.layout_key]
            for buffer in buffers:
                if buffer.resident == key:
                    protected.add(id(buffer))
                    return None
            buffer = _pick_idle_buffer(buffers, exclude=protected)
            if buffer is None:
                return None
            buffer.active_depth = 1
            if buffer.resident is not None:
                self._stats["evictions"] += 1
            self._stats["prefetches"] += 1
            buffer.resident = None
            protected.add(id(buffer))
            return buffer

    def _build_stage_batch(
        self, block: BlockSpec, buffer: BlockBuffer, plan: AdapterPlan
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

    def _stage_buffer(
        self,
        buffer: BlockBuffer,
        block: BlockSpec,
        key: tuple[int, int],
        copy_stream_handle: int,
        *,
        plan: AdapterPlan,
        wait_compute: bool,
        keep_active: bool,
        capturing: bool,
    ) -> None:
        # `buffer` is exclusively reserved (`active_depth=1`, `resident=None`) by `_claim_buffer_*`.
        try:
            copy_stream = self._streams.copy
            if copy_stream is not None:
                if buffer.has_reader and buffer.reader_event is not None:
                    copy_stream.wait_event(buffer.reader_event)
                if not capturing and self._graph_captured:
                    self._streams.fork_copy_from_compute()
            stage_entry_ids, stage_pointers, prestaged = self._build_stage_batch(block, buffer, plan)
            raw_buffers = [raw for raws in buffer.raw_by_weight for raw in raws]
            transfer_tensors(
                self.store,
                stage_entry_ids,
                raw_buffers,
                device=self.device,
                stream=copy_stream_handle,
                pointers=stage_pointers,
                stage_callback=self._stage_graph_batch if capturing else None,
                on_ticket=lambda ticket, targets: record_ticket(
                    self._guard, copy_stream_handle, ticket, targets
                ),
            )
            self.run_post_copy_operations(
                block,
                buffer,
                copy_stream_handle,
                plan=plan,
                stage_callback=self._stage_graph_batch if capturing else None,
                prestaged_value_indices=prestaged,
            )
            if copy_stream is not None and buffer.ready_event is not None:
                buffer.ready_event.record(copy_stream)
                if wait_compute:
                    torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)
        except BaseException:
            with self._buffer_lock:
                buffer.resident = None
                buffer.active_depth = 0
            raise
        with self._buffer_lock:
            self._stream_sequence += 1
            buffer.last_use = self._stream_sequence
            buffer.resident = key
            buffer.active_depth = 1 if keep_active else 0

    def _wait_buffer_ready(self, buffer: BlockBuffer) -> None:
        if self._streams.copy is None or buffer.ready_event is None:
            return
        try:
            torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)
        except BaseException:
            with self._buffer_lock:
                buffer.active_depth = max(0, buffer.active_depth - 1)
            raise

    def _release_buffer(
        self, block: BlockSpec, buffer: BlockBuffer, *, suppress_errors: bool = False
    ) -> None:
        with self._buffer_lock:
            if buffer.active_depth > 1:
                buffer.active_depth -= 1
                return
        recorded = False
        try:
            try:
                restore_block_meta(block)
            finally:
                with enter_device_context(self.device):
                    if self._streams.copy is not None and buffer.reader_event is not None:
                        buffer.reader_event.record(torch.cuda.current_stream(self.device))
                        recorded = True
        except BaseException:
            if not suppress_errors:
                raise
        finally:
            with self._buffer_lock:
                if recorded:
                    buffer.has_reader = True
                buffer.active_depth = max(0, buffer.active_depth - 1)

    def _prefetch_blocks(
        self,
        next_blocks: Sequence[BlockSpec],
        *,
        plan: AdapterPlan,
        capturing: bool = False,
    ) -> None:
        if not next_blocks:
            return
        protected: set[int] = set()
        with enter_device_context(self.device):
            copy_stream = self._streams.get_copy_handle()
            for next_block in next_blocks:
                key = (next_block.block_id, plan.version)
                buffer = self._claim_buffer_for_prefetch(next_block, key, protected=protected)
                if buffer is None:
                    continue
                self._stage_buffer(
                    buffer,
                    next_block,
                    key,
                    copy_stream,
                    plan=plan,
                    wait_compute=False,
                    keep_active=False,
                    capturing=capturing,
                )

    def _resolve_prefetch_blocks(
        self,
        prefetch_modules: tuple[nn.Module, ...],
        *,
        skip_block_id: int | None = None,
    ) -> tuple[BlockSpec, ...]:
        if not prefetch_modules:
            return ()
        blocks: list[BlockSpec] = []
        seen: set[int] = set()
        if skip_block_id is not None:
            seen.add(skip_block_id)
        for module in prefetch_modules:
            prefetch_block = self._resolve_streamed_block(module)
            if prefetch_block is not None and prefetch_block.block_id not in seen:
                seen.add(prefetch_block.block_id)
                blocks.append(prefetch_block)
        return tuple(blocks)

    def _prepare_enter(
        self,
        block: BlockSpec | None,
        prefetch_blocks: tuple[BlockSpec, ...],
        *,
        copy_stream: int,
        capturing: bool,
        allow_capture_prefetch: bool,
    ) -> tuple[BlockSpec, ...]:
        if self._mailbox is not None:
            self._mailbox.validate_status()
        if not capturing:
            with self._buffer_lock:
                self._was_capturing = False
                outside_scope = self._graph_captured and self._stream_scope_depth == 0
            if outside_scope:
                self.invalidate_idle_buffers(clear_readers=True)
                return ()
            return prefetch_blocks
        effective_prefetch = prefetch_blocks if allow_capture_prefetch else ()
        if block is None and not effective_prefetch:
            return ()
        if self._mailbox is None or not self._mailbox.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded ModelLoader capture.")
        self._start_capture_if_needed(copy_stream)
        return effective_prefetch

    @contextlib.contextmanager
    def enter_module(
        self,
        module: nn.Module,
        *,
        plan: AdapterPlan,
        prefetch_modules: tuple[nn.Module, ...] = (),
        allow_capture_prefetch: bool = False,
    ) -> Generator[None]:
        if not self._streamed_by_module_id:
            yield
            return

        block = self._resolve_streamed_block(module)
        raw_prefetch = self._resolve_prefetch_blocks(
            prefetch_modules, skip_block_id=None if block is None else block.block_id
        )
        buffer: BlockBuffer | None = None
        with enter_device_context(self.device):
            compute_stream = self._streams.get_compute_handle()
            copy_stream = self._streams.get_copy_handle()
            capturing = self.store.runtime.is_stream_capturing(compute_stream)
            prefetch_blocks = self._prepare_enter(
                block,
                raw_prefetch,
                copy_stream=copy_stream,
                capturing=capturing,
                allow_capture_prefetch=allow_capture_prefetch,
            )
            if block is None:
                self._prefetch_blocks(prefetch_blocks, plan=plan, capturing=capturing)
            else:
                key = (block.block_id, plan.version)
                buffer, is_hit, is_active = self._claim_buffer_for_enter(block, key)
                if not is_active:
                    if is_hit:
                        self._wait_buffer_ready(buffer)
                    else:
                        self._stage_buffer(
                            buffer,
                            block,
                            key,
                            copy_stream,
                            plan=plan,
                            wait_compute=True,
                            keep_active=True,
                            capturing=capturing,
                        )
                try:
                    if not is_active:
                        install_buffer(block, buffer)
                    self._prefetch_blocks(prefetch_blocks, plan=plan, capturing=capturing)
                except BaseException:
                    self._release_buffer(block, buffer, suppress_errors=True)
                    raise

        if buffer is None:
            yield
            return
        assert block is not None
        exception_active = False
        try:
            yield
        except BaseException:
            exception_active = True
            raise
        finally:
            self._release_buffer(block, buffer, suppress_errors=exception_active)
