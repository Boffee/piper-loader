"""Internal whole-block streaming buffer manager, prefetch scheduler, and graph-capture engine."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Generator, Sequence

import torch
from torch import nn

from ._adapters import AdapterPlan, apply_parameter_plan
from ._block_layout import (
    BlockBuffer,
    BlockSpec,
    BoundWeight,
    PendingStage,
    PrefetchRunner,
    allocate_stream_buffer,
    build_stage_batch,
    install_buffer,
    pick_idle_buffer,
    record_ticket,
    restore_block_meta,
    unwrap_module,
)
from ._packing import align_up, run_best_effort
from ._quantized import transcode_staged_on_stream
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
        self._prefetch_runner = PrefetchRunner()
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
                buffer.in_use for buffers in self._buffers_by_layout.values() for buffer in buffers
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

    def _drain_idle_buffers(
        self,
        *,
        clear_resident: bool,
        clear_readers: bool = False,
    ) -> None:
        claimed: list[tuple[BlockBuffer, PendingStage]] = []
        with self._buffer_lock:
            for buffers in self._buffers_by_layout.values():
                for buffer in buffers:
                    if buffer.in_use:
                        continue
                    if clear_resident:
                        buffer.resident = None
                        if clear_readers:
                            buffer.has_reader = False
                    if buffer.pending is not None:
                        buffer.in_use = True
                        claimed.append((buffer, buffer.pending))
                        buffer.pending = None
        if not claimed:
            return
        try:
            run_best_effort(stage.transfer.cancel_and_wait for _, stage in claimed)
        finally:
            with self._buffer_lock:
                for buffer, stage in claimed:
                    if stage.transfer.is_done:
                        buffer.in_use = False

    def close_pending_prefetches(self) -> None:
        self._drain_idle_buffers(clear_resident=False)

    def invalidate_idle_buffers(self, *, clear_readers: bool = False) -> None:
        self._drain_idle_buffers(clear_resident=True, clear_readers=clear_readers)

    def close_prefetch_runner(self) -> None:
        self.close_pending_prefetches()
        self._prefetch_runner.close()

    def close_mailbox(self) -> None:
        mailbox, self._mailbox = self._mailbox, None
        steps: list[Callable[[], None]] = [
            lambda: self.invalidate_idle_buffers(clear_readers=True),
            *((mailbox.close,) if mailbox is not None else ()),
        ]
        try:
            run_best_effort(steps)
        finally:
            with self._buffer_lock:
                self._graph_captured = self._was_capturing = False

    def _copy_stream_context(self, stream: int) -> contextlib.AbstractContextManager[object]:
        copy_stream = self._streams.copy
        if copy_stream is not None and stream == int(copy_stream.cuda_stream):
            return torch.cuda.stream(copy_stream)
        return contextlib.nullcontext()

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
        segment_bytes = self._mailbox_segment_bytes
        with (
            torch.inference_mode(False),
            enter_device_context(self.device),
            self._copy_stream_context(stream),
        ):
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
        with (
            torch.inference_mode(False),
            enter_device_context(self.device),
            self._copy_stream_context(stream),
        ):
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
                    allocate_stream_buffer(group[0], self.device) for _ in range(num_buffers)
                ]
        self._open_mailbox(overflow)

    def commit_streamed(self, overflow: Sequence[BlockSpec]) -> None:
        self._streamed_by_module_id = {id(block.module): block for block in overflow}

    def clear_streaming_buffers(self) -> None:
        self.close_pending_prefetches()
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

    def _start_capture_if_needed(self) -> None:
        new_capture = (
            not self.store.runtime.is_stream_capturing(self._streams.get_copy_handle())
            if self._streams.copy is not None
            else not self._was_capturing
        )
        if not new_capture:
            return
        self.invalidate_idle_buffers(clear_readers=True)
        with self._buffer_lock:
            self._graph_captured = self._was_capturing = True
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
            self.close_pending_prefetches()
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
                            if not buffer.in_use
                            and buffer.resident is not None
                            and buffer.ready_event is not None
                        ]
                    for buffer in pending:
                        assert buffer.ready_event is not None
                        with (
                            contextlib.suppress(BaseException)
                            if exception_active
                            else contextlib.nullcontext()
                        ):
                            compute_stream.wait_event(buffer.ready_event)
        if exception_active:
            with contextlib.suppress(BaseException):
                self.close_pending_prefetches()
        if self._graph_captured:
            # Keep `has_reader` intact while still inside an active capture so sequential
            # `stream()` loops sharing a layout still wait for prior readers on compute stream.
            self.invalidate_idle_buffers(clear_readers=not copy_capturing)

    def _reserve_idle_locked(self, buffer: BlockBuffer) -> PendingStage | None:
        buffer.in_use = True
        if buffer.resident is not None or buffer.pending is not None:
            self._stats["evictions"] += 1
        buffer.resident = None
        evicted = buffer.pending
        buffer.pending = None
        return evicted

    def _close_evicted_pending(self, buffer: BlockBuffer, evicted: PendingStage | None) -> None:
        if evicted is None:
            return
        try:
            evicted.transfer.cancel_and_wait()
        except BaseException:
            if evicted.transfer.is_done:
                with self._buffer_lock:
                    buffer.in_use = False
            raise

    def _claim_buffer_for_enter(
        self, block: BlockSpec, key: tuple[int, int]
    ) -> tuple[BlockBuffer, bool, PendingStage | None]:
        """Atomically claim a resident/pending hit or reserve an idle buffer for staging."""
        with self._buffer_lock:
            buffers = self._buffers_by_layout[block.layout_key]
            hit = next((b for b in buffers if not b.in_use and b.has_key(key)), None)
            if hit is not None:
                hit.in_use = True
                self._stream_sequence += 1
                hit.last_use = self._stream_sequence
                self._stats["hits"] += 1
                pending, hit.pending = hit.pending, None
                return hit, True, pending
            chosen = pick_idle_buffer(buffers)
            if chosen is None:
                raise RuntimeError(
                    f"No idle GPU streaming buffer available for block {block.block_id}."
                )
            self._stats["misses"] += 1
            evicted_pending = self._reserve_idle_locked(chosen)
        self._close_evicted_pending(chosen, evicted_pending)
        return chosen, False, None

    def _claim_buffer_for_prefetch(
        self, block: BlockSpec, key: tuple[int, int], *, protected: set[int]
    ) -> BlockBuffer | None:
        """Atomically reserve an idle buffer for best-effort prefetch, or return `None`."""
        with self._buffer_lock:
            buffers = self._buffers_by_layout[block.layout_key]
            for buffer in buffers:
                if buffer.has_key(key):
                    protected.add(id(buffer))
                    return None
            buffer = pick_idle_buffer(buffers, exclude=protected)
            if buffer is None:
                return None
            self._stats["prefetches"] += 1
            evicted_pending = self._reserve_idle_locked(buffer)
            protected.add(id(buffer))
        self._close_evicted_pending(buffer, evicted_pending)
        return buffer

    def _start_stage(
        self,
        buffer: BlockBuffer,
        block: BlockSpec,
        key: tuple[int, int],
        *,
        plan: AdapterPlan,
        capturing: bool,
        allow_async: bool,
    ) -> tuple[set[int], PendingStage | None]:
        # `buffer` is exclusively reserved (`in_use=True`, `resident=None`, `pending=None`).
        copy_stream_handle = self._streams.get_copy_handle()
        try:
            copy_stream = self._streams.copy
            if copy_stream is not None:
                if buffer.has_reader and buffer.reader_event is not None:
                    copy_stream.wait_event(buffer.reader_event)
                if not capturing and self._graph_captured:
                    self._streams.fork_copy_from_compute()
            stage_entry_ids, stage_pointers, prestaged = build_stage_batch(block, buffer, plan)
            can_async = (
                allow_async
                and not capturing
                and bool(stage_entry_ids)
                and self.can_use_mailbox
                and all(type(raw_buffer) is torch.Tensor for raw_buffer in buffer.flat_raw_buffers)
            )
            if can_async:
                ticket = self.store._try_transfer_pinned_batch_to_gpu(
                    stage_entry_ids, stage_pointers, stream=copy_stream_handle, device=self.device
                )
                if ticket is not None:
                    record_ticket(self._guard, copy_stream_handle, ticket, buffer.flat_raw_buffers)
                    return prestaged, None
                pending = self._prefetch_runner.start(
                    self.store,
                    self._guard,
                    stage_entry_ids,
                    stage_pointers,
                    buffer.flat_raw_buffers,
                    stream=copy_stream_handle,
                    device=self.device,
                )
                return prestaged, PendingStage(key=key, prestaged=prestaged, transfer=pending)
            transfer_tensors(
                self.store,
                stage_entry_ids,
                buffer.flat_raw_buffers,
                device=self.device,
                stream=copy_stream_handle,
                pointers=stage_pointers,
                stage_callback=self._stage_graph_batch if capturing else None,
                on_ticket=lambda ticket, targets: record_ticket(
                    self._guard, copy_stream_handle, ticket, targets
                ),
            )
            return prestaged, None
        except BaseException:
            with self._buffer_lock:
                buffer.resident = None
                buffer.in_use = False
            raise

    def _finish_stage(
        self,
        buffer: BlockBuffer,
        block: BlockSpec,
        key: tuple[int, int],
        *,
        plan: AdapterPlan,
        prestaged: set[int],
        pending: PendingStage | None,
        wait_compute: bool,
        capturing: bool,
    ) -> None:
        try:
            if pending is not None:
                pending.transfer.wait()
            self.run_post_copy_operations(
                block,
                buffer,
                self._streams.get_copy_handle(),
                plan=plan,
                stage_callback=self._stage_graph_batch if capturing else None,
                prestaged_value_indices=prestaged,
            )
            copy_stream = self._streams.copy
            if copy_stream is not None and buffer.ready_event is not None:
                buffer.ready_event.record(copy_stream)
                if wait_compute:
                    torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)
        except BaseException:
            with self._buffer_lock:
                buffer.resident = None
                buffer.in_use = False
            raise
        with self._buffer_lock:
            self._stream_sequence += 1
            buffer.last_use = self._stream_sequence
            buffer.resident = key
            buffer.in_use = wait_compute

    def _release_buffer(self, buffer: BlockBuffer, *, suppress_errors: bool = False) -> None:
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
            with self._buffer_lock:
                if recorded:
                    buffer.has_reader = True
                buffer.in_use = False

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
            for next_block in next_blocks:
                key = (next_block.block_id, plan.version)
                buffer = self._claim_buffer_for_prefetch(next_block, key, protected=protected)
                if buffer is None:
                    continue
                prestaged, pending = self._start_stage(
                    buffer, next_block, key, plan=plan, capturing=capturing, allow_async=True
                )
                if pending is not None:
                    with self._buffer_lock:
                        self._stream_sequence += 1
                        buffer.last_use = self._stream_sequence
                        buffer.pending = pending
                        buffer.in_use = False
                    continue
                self._finish_stage(
                    buffer,
                    next_block,
                    key,
                    plan=plan,
                    prestaged=prestaged,
                    pending=None,
                    wait_compute=False,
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
        seen = set() if skip_block_id is None else {skip_block_id}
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
        self.close_pending_prefetches()
        effective_prefetch = prefetch_blocks if allow_capture_prefetch else ()
        if block is None and not effective_prefetch:
            return ()
        if self._mailbox is None or not self._mailbox.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded ModelLoader capture.")
        self._start_capture_if_needed()
        return effective_prefetch

    def _prepare_active_buffer(
        self,
        block: BlockSpec,
        *,
        plan: AdapterPlan,
        capturing: bool,
    ) -> BlockBuffer:
        key = (block.block_id, plan.version)
        buffer, is_hit, pending = self._claim_buffer_for_enter(block, key)
        if is_hit and pending is None:
            try:
                if self._streams.copy is not None and buffer.ready_event is not None:
                    torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)
            except BaseException:
                with self._buffer_lock:
                    buffer.in_use = False
                raise
            return buffer
        prestaged = (
            pending.prestaged
            if pending is not None
            else self._start_stage(
                buffer, block, key, plan=plan, capturing=capturing, allow_async=False
            )[0]
        )
        self._finish_stage(
            buffer,
            block,
            key,
            plan=plan,
            prestaged=prestaged,
            pending=pending,
            wait_compute=True,
            capturing=capturing,
        )
        return buffer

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
            capturing = self.store.runtime.is_stream_capturing(self._streams.get_compute_handle())
            prefetch_blocks = self._prepare_enter(
                block, raw_prefetch, capturing=capturing, allow_capture_prefetch=allow_capture_prefetch
            )
            if block is None:
                self._prefetch_blocks(prefetch_blocks, plan=plan, capturing=capturing)
            else:
                buffer = self._prepare_active_buffer(block, plan=plan, capturing=capturing)
                try:
                    install_buffer(block, buffer)
                    self._prefetch_blocks(prefetch_blocks, plan=plan, capturing=capturing)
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
