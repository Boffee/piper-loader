"""Internal whole-block streaming buffer manager, prefetch scheduler, and graph-capture engine."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Generator, Sequence

import torch
from torch import nn

from ._adapters import AdapterPlan, apply_parameter_plan
from ._block_layout import (
    BlockBuffer,
    BlockSpec,
    BoundWeight,
    allocate_stream_buffer,
    compute_block_slab_bytes,
    install_buffer,
    pick_idle_buffer,
    record_ticket,
    restore_block_meta,
    unwrap_module,
)
from ._packing import align_up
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
        self._all_streamed_entry_ids: tuple[int, ...] = ()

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
                buffer.in_use for buffers in self._buffers_by_layout.values() for buffer in buffers
            )

    def snapshot_stats(self) -> dict[str, int]:
        with self._buffer_lock:
            return dict(self._stats)

    def collect_streamed_blocks(self) -> tuple[BlockSpec, ...]:
        return tuple(self._streamed_by_module_id.values())

    def _open_mailbox(self, overflow: Sequence[BlockSpec]) -> None:
        if not overflow or not self.can_use_mailbox or self.has_open_mailbox:
            return
        max_slab_bytes = max(
            (compute_block_slab_bytes(block.weights) for block in overflow),
            default=_BLOCK_MAILBOX_SEGMENT_BYTES,
        )
        segment_bytes = align_up(min(_BLOCK_MAILBOX_SEGMENT_BYTES, max(64, max_slab_bytes)), 64)
        self._mailbox_segment_bytes = segment_bytes
        self._mailbox = MailboxHandle(
            self.store.runtime, self.device, store=self.store, num_slots=2,
            max_entries=_BLOCK_MAILBOX_MAX_ENTRIES, max_slabs=1, max_slab_bytes=(segment_bytes,),
            max_bounce_entries=_BLOCK_MAILBOX_MAX_ENTRIES, enable_evict=False, guard=self._guard,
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
                    if not buffer.in_use:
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
                self._graph_captured = self._was_capturing = False

    def _copy_stream_context(self, stream: int) -> contextlib.AbstractContextManager[object]:
        copy_stream = self._streams.copy
        if copy_stream is not None and stream == int(copy_stream.cuda_stream):
            return torch.cuda.stream(copy_stream)
        return contextlib.nullcontext()

    def _stage_mailbox_slab(
        self,
        buffer: BlockBuffer,
        entry_ids: Sequence[int],
        stream: int,
        *,
        capturing: bool,
    ) -> None:
        if not entry_ids or buffer.raw_slab is None:
            return
        mailbox = self._mailbox
        if mailbox is None or not mailbox.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded ModelLoader staging.")
        mailbox.validate_status()
        spans = [
            (entry_id, offset, size_bytes)
            for entry_id, (offset, size_bytes) in zip(entry_ids, buffer.raw_spans, strict=True)
        ]
        with torch.inference_mode(False), enter_device_context(self.device), self._copy_stream_context(stream):
            mailbox.fetch_segmented_slab(
                buffer.raw_slab,
                spans,
                self._mailbox_segment_bytes,
                keep_alive=(self._guard,),
                capturing=capturing,
            )

    def _stage_mailbox_batch(
        self,
        entry_ids: Sequence[int],
        buffers: Sequence[torch.Tensor],
        stream: int,
        *,
        capturing: bool = False,
    ) -> None:
        if not entry_ids:
            return
        mailbox = self._mailbox
        if mailbox is None or not mailbox.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded ModelLoader staging.")
        mailbox.validate_status()
        segment_bytes = self._mailbox_segment_bytes
        with torch.inference_mode(False), enter_device_context(self.device), self._copy_stream_context(stream):
            for entry_id, buffer in zip(entry_ids, buffers, strict=True):
                mailbox.fetch_segmented_tensor(
                    entry_id,
                    buffer,
                    segment_bytes,
                    keep_alive=(self._guard,),
                    capturing=capturing,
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
        with torch.inference_mode(False), enter_device_context(self.device), self._copy_stream_context(stream):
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
        self._all_streamed_entry_ids = tuple(
            entry_id for block in overflow for entry_id in block.flat_entry_ids
        )

    def clear_streaming_buffers(self) -> None:
        self._buffers_by_layout.clear()

    def clear_streamed(self) -> None:
        self._streamed_by_module_id.clear()
        self._all_streamed_entry_ids = ()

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
        if self._graph_captured:
            # Keep `has_reader` intact while still inside an active capture so sequential
            # `stream()` loops sharing a layout still wait for prior readers on compute stream.
            self.invalidate_idle_buffers(clear_readers=not copy_capturing)

    def _claim_buffer_for_enter(
        self, block: BlockSpec, key: tuple[int, int]
    ) -> tuple[BlockBuffer, bool]:
        """Atomically claim a cache hit or reserve an idle buffer for staging."""
        with self._buffer_lock:
            buffers = self._buffers_by_layout[block.layout_key]
            hit = next((b for b in buffers if not b.in_use and b.resident == key), None)
            if hit is not None:
                hit.in_use = True
                self._stream_sequence += 1
                hit.last_use = self._stream_sequence
                self._stats["hits"] += 1
                return hit, True
            chosen = pick_idle_buffer(buffers)
            if chosen is not None:
                chosen.in_use = True
                self._stats["misses"] += 1
                if chosen.resident is not None:
                    self._stats["evictions"] += 1
                chosen.resident = None
                return chosen, False
        raise RuntimeError(f"No idle GPU streaming buffer available for block {block.block_id}.")

    def _claim_buffer_for_prefetch(
        self,
        block: BlockSpec,
        key: tuple[int, int],
        *,
        protected: set[int],
    ) -> BlockBuffer | None:
        """Atomically reserve an idle buffer for best-effort prefetch, or return `None`."""
        with self._buffer_lock:
            buffers = self._buffers_by_layout[block.layout_key]
            for buffer in buffers:
                if buffer.resident == key:
                    protected.add(id(buffer))
                    return None
            chosen = pick_idle_buffer(buffers, exclude=protected)
            if chosen is None:
                return None
            chosen.in_use = True
            if chosen.resident is not None:
                self._stats["evictions"] += 1
            self._stats["prefetches"] += 1
            chosen.resident = None
            protected.add(id(chosen))
            return chosen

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
        *,
        plan: AdapterPlan,
        wait_compute: bool,
        capturing: bool,
    ) -> None:
        # `buffer` is exclusively reserved (`in_use=True`, `resident=None`) by `_claim_buffer_*`.
        copy_stream_handle = self._streams.get_copy_handle()
        try:
            copy_stream = self._streams.copy
            if copy_stream is not None:
                if buffer.has_reader and buffer.reader_event is not None:
                    copy_stream.wait_event(buffer.reader_event)
                if not capturing and self._graph_captured:
                    self._streams.fork_copy_from_compute()
            stage_entry_ids, stage_pointers, prestaged = self._build_stage_batch(block, buffer, plan)
            raw_buffers = [raw for raws in buffer.raw_by_weight for raw in raws]
            keep_targets: Sequence[torch.Tensor] = (
                (buffer.raw_slab,) if buffer.raw_slab is not None else raw_buffers
            )
            if capturing:
                def _stage_capture(
                    ids: Sequence[int], bufs: Sequence[torch.Tensor], s: int
                ) -> None:
                    self._stage_mailbox_batch(ids, bufs, s, capturing=True)

                self._stage_mailbox_slab(buffer, stage_entry_ids, copy_stream_handle, capturing=True)
                post_stage_callback: StageBatchCallback | None = _stage_capture
            elif self.has_open_mailbox:
                ticket = self.store._try_transfer_pinned_batch_to_gpu(
                    stage_entry_ids,
                    stage_pointers,
                    stream=copy_stream_handle,
                    device=self.device,
                )
                if ticket is not None:
                    if ticket != 0:
                        record_ticket(self._guard, copy_stream_handle, ticket, keep_targets)
                else:
                    reserve_ids = (
                        self._all_streamed_entry_ids
                        if stage_entry_ids is block.flat_entry_ids and self._all_streamed_entry_ids
                        else (*self._all_streamed_entry_ids, *stage_entry_ids)
                    )
                    self.store._reserve_pinned_for(reserve_ids, reset_limit=False)
                    self._stage_mailbox_slab(
                        buffer, stage_entry_ids, copy_stream_handle, capturing=False
                    )
                post_stage_callback = None
            else:
                transfer_tensors(
                    self.store,
                    stage_entry_ids,
                    raw_buffers,
                    device=self.device,
                    stream=copy_stream_handle,
                    pointers=stage_pointers,
                    on_ticket=lambda ticket, _targets: record_ticket(
                        self._guard, copy_stream_handle, ticket, keep_targets
                    ),
                )
                post_stage_callback = None
            self.run_post_copy_operations(
                block, buffer, copy_stream_handle, plan=plan,
                stage_callback=post_stage_callback, prestaged_value_indices=prestaged,
            )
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
        self, next_blocks: Sequence[BlockSpec], *, plan: AdapterPlan, capturing: bool = False
    ) -> None:
        if not next_blocks:
            return
        protected: set[int] = set()
        with enter_device_context(self.device):
            for next_block in next_blocks:
                key = (next_block.block_id, plan.version)
                buffer = self._claim_buffer_for_prefetch(
                    next_block, key, protected=protected
                )
                if buffer is not None:
                    self._stage_buffer(
                        buffer, next_block, key, plan=plan, wait_compute=False, capturing=capturing
                    )

    def _resolve_prefetch_blocks(
        self, prefetch_modules: tuple[nn.Module, ...], *, skip_block_id: int | None = None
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
        effective_prefetch = prefetch_blocks if allow_capture_prefetch else ()
        if block is None and not effective_prefetch:
            return ()
        if self._mailbox is None or not self._mailbox.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded ModelLoader capture.")
        self._start_capture_if_needed()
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
            capturing = self.store.runtime.is_stream_capturing(self._streams.get_compute_handle())
            prefetch_blocks = self._prepare_enter(
                block, raw_prefetch, capturing=capturing, allow_capture_prefetch=allow_capture_prefetch
            )
            if block is None:
                self._prefetch_blocks(prefetch_blocks, plan=plan, capturing=capturing)
            else:
                key = (block.block_id, plan.version)
                buffer, is_hit = self._claim_buffer_for_enter(block, key)
                if is_hit:
                    try:
                        if self._streams.copy is not None and buffer.ready_event is not None:
                            torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)
                    except BaseException:
                        with self._buffer_lock:
                            buffer.in_use = False
                        raise
                else:
                    self._stage_buffer(
                        buffer,
                        block,
                        key,
                        plan=plan,
                        wait_compute=True,
                        capturing=capturing,
                    )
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
