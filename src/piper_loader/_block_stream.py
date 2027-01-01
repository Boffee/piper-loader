"""Internal whole-block streaming buffer manager, prefetch scheduler, and graph-capture engine."""

from __future__ import annotations

import contextlib
import threading
from collections import deque
from collections.abc import Callable, Generator, Iterator, Sequence

import torch
from torch import nn

from ._adapters import AdapterPlan, apply_parameter_plan
from ._block_layout import (
    BlockBuffer,
    BlockSpec,
    BoundWeight,
    PendingBlockStage,
    allocate_stream_buffer,
    build_stage_batch,
    compute_block_slab_bytes,
    install_buffer,
    pick_idle_buffer,
    record_ticket,
    restore_block_meta,
    unwrap_module,
)
from ._packing import align_up, with_error_suppressed
from ._quantized import transcode_staged_on_stream
from ._staging import (
    EntryGuard,
    MailboxHandle,
    StageBatchCallback,
    StreamPair,
    can_use_mailbox,
    enter_device_context,
    require_open_mailbox,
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
        self._has_pinned_budget = True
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
            return bool(self._buffers_by_layout or self._streamed_by_module_id or self.has_open_mailbox)

    def has_active_stream(self) -> bool:
        with self._buffer_lock:
            return any(buf.in_use for bufs in self._buffers_by_layout.values() for buf in bufs)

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
            self.store.runtime, self.device, store=self.store,
            max_entries=_BLOCK_MAILBOX_MAX_ENTRIES, max_slabs=1, max_slab_bytes=(segment_bytes,),
            max_bounce_entries=_BLOCK_MAILBOX_MAX_ENTRIES, enable_evict=False, guard=self._guard,
            num_rings=2 if self._num_block_buffers >= 2 else 1,
        )

    def drain_mailbox(self) -> None:
        if self._mailbox is not None and self._mailbox.is_open:
            self._mailbox.drain()

    def restore_mailbox_if_offloaded(self) -> None:
        if self.is_offloaded:
            self._open_mailbox(list(self._streamed_by_module_id.values()))

    def invalidate_idle_buffers(self, *, clear_readers: bool = False) -> None:
        self._drain_pending_rings(abort=True)
        with self._buffer_lock:
            for buf in (b for bufs in self._buffers_by_layout.values() for b in bufs if not b.in_use):
                buf.resident = None
                if clear_readers:
                    buf.has_reader = False

    def close_mailbox(self) -> None:
        mailbox = self._mailbox
        self._mailbox = None
        for buffer in self._iter_pending_buffers():
            buffer.pending_stage = None
        try:
            if mailbox is not None:
                mailbox.close()
        finally:
            self.invalidate_idle_buffers(clear_readers=True)
            with self._buffer_lock:
                self._graph_captured = self._was_capturing = False

    def _iter_pending_buffers(self) -> Iterator[BlockBuffer]:
        return (b for bufs in self._buffers_by_layout.values() for b in bufs if b.pending_stage is not None)

    @property
    def has_pending_stage(self) -> bool:
        return next(self._iter_pending_buffers(), None) is not None

    def _wait_reader_event(self, buffer: BlockBuffer) -> None:
        copy_stream = self._streams.copy
        if copy_stream is not None and buffer.has_reader and buffer.reader_event is not None:
            copy_stream.wait_event(buffer.reader_event)

    def _wait_pending_reader(self, buffer: BlockBuffer, pending: PendingBlockStage) -> None:
        if not pending.waited_reader:
            self._wait_reader_event(buffer)
            pending.waited_reader = True

    def _wait_ready_event(self, buffer: BlockBuffer) -> None:
        if self._streams.copy is not None and buffer.ready_event is not None:
            torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)

    def _record_ready_event(self, buffer: BlockBuffer, *, wait_compute: bool = False) -> None:
        copy_stream = self._streams.copy
        if copy_stream is not None and buffer.ready_event is not None:
            buffer.ready_event.record(copy_stream)
            if wait_compute:
                torch.cuda.current_stream(self.device).wait_event(buffer.ready_event)

    def _commit_buffer_state(
        self, buffer: BlockBuffer, key: tuple[int, int], *, in_use: bool
    ) -> None:
        with self._buffer_lock:
            self._stream_sequence += 1
            buffer.last_use = self._stream_sequence
            buffer.resident = key
            buffer.in_use = in_use

    def _run_pending_segments(self, buffer: BlockBuffer) -> None:
        """Ping-pong any queued segment batches of a large block across both rings."""
        pending = buffer.pending_stage
        if pending is None or not pending.pending_segments:
            return
        mailbox = require_open_mailbox(self._mailbox, "offloaded ModelLoader staging")
        try:
            with self._enter_copy_context(pending.copy_stream_handle):
                while pending.pending_segments:
                    next_stage = pending.pending_segments.popleft()
                    if mailbox.has_free_ring:
                        pending.pipeline.push(next_stage())
                        self._wait_pending_reader(buffer, pending)
                        pending.pipeline.finish_next()
                    else:
                        self._wait_pending_reader(buffer, pending)
                        pending.pipeline.finish_next()
                        pending.pipeline.push(next_stage())
        except BaseException:
            if pending.pipeline.is_empty:
                buffer.pending_stage = None
            raise

    def _complete_pending(
        self,
        buffer: BlockBuffer,
        *,
        finish: bool,
        wait_compute: bool = False,
        suppress_errors: bool = False,
    ) -> None:
        """Finish (`finish=True`) or abort (`finish=False`) a buffer's in-flight mailbox transfer."""
        pending = buffer.pending_stage
        if pending is None:
            return
        buffer.pending_stage = None
        needs_ready_event = False
        try:
            with self._enter_copy_context(pending.copy_stream_handle):
                if not pending.pipeline.is_empty:
                    self._wait_pending_reader(buffer, pending)
                    needs_ready_event = True
                    pending.pipeline.drain(exception_active=suppress_errors)
                if finish:
                    while pending.pending_segments:
                        needs_ready_event = True
                        if (done := pending.pending_segments.popleft()()) is not None:
                            done()
            if finish:
                pending.finish_post_copy()
            with enter_device_context(self.device):
                self._record_ready_event(buffer, wait_compute=finish and wait_compute)
        except BaseException:
            if not pending.pipeline.is_empty:
                with contextlib.suppress(BaseException), self._enter_copy_context(
                    pending.copy_stream_handle
                ):
                    needs_ready_event = True
                    pending.pipeline.drain(exception_active=True)
            if needs_ready_event:
                with contextlib.suppress(BaseException), enter_device_context(self.device):
                    self._record_ready_event(buffer, wait_compute=False)
            with self._buffer_lock:
                buffer.resident = None
            if not suppress_errors:
                raise
        else:
            if not finish:
                with self._buffer_lock:
                    buffer.resident = None

    def _drain_pending_rings(
        self, *, abort: bool = False, suppress_errors: bool = False, drained_ids: set[int] | None = None
    ) -> set[int]:
        drained = set() if drained_ids is None else drained_ids
        first_error: BaseException | None = None
        for pending_buffer in list(self._iter_pending_buffers()):
            try:
                self._complete_pending(
                    pending_buffer,
                    finish=not (abort or suppress_errors or first_error is not None),
                    suppress_errors=suppress_errors,
                )
            except BaseException as error:
                if first_error is None:
                    first_error = error
            finally:
                drained.add(id(pending_buffer))
        if first_error is not None:
            raise first_error
        return drained

    @contextlib.contextmanager
    def _enter_copy_context(self, stream: int) -> Generator[None]:
        copy_stream = self._streams.copy
        stream_ctx = (
            torch.cuda.stream(copy_stream)
            if copy_stream is not None and stream == int(copy_stream.cuda_stream)
            else contextlib.nullcontext()
        )
        with torch.inference_mode(False), enter_device_context(self.device), stream_ctx:
            yield

    def _plan_mailbox_slab(
        self, buffer: BlockBuffer, entry_ids: Sequence[int], stream: int, *, capturing: bool
    ) -> list[Callable[[], Callable[[], None] | None]]:
        if not entry_ids or buffer.raw_slab is None:
            return []
        mailbox = require_open_mailbox(self._mailbox, "offloaded ModelLoader staging")
        spans = [(eid, off, sz) for eid, (off, sz) in zip(entry_ids, buffer.raw_spans, strict=True)]
        with self._enter_copy_context(stream):
            return mailbox.plan_segmented_slab(
                buffer.raw_slab, spans, self._mailbox_segment_bytes,
                keep_alive=(self._guard,), capturing=capturing,
            )

    def _stage_mailbox_batch(
        self, entry_ids: Sequence[int], buffers: Sequence[torch.Tensor], stream: int,
        *, capturing: bool = False,
    ) -> None:
        if not entry_ids:
            return
        mailbox = require_open_mailbox(self._mailbox, "offloaded ModelLoader staging")
        segment_bytes = self._mailbox_segment_bytes
        with self._enter_copy_context(stream):
            for entry_id, buffer in zip(entry_ids, buffers, strict=True):
                mailbox.fetch_segmented_tensor(
                    entry_id, buffer, segment_bytes,
                    keep_alive=(self._guard,), capturing=capturing,
                )

    def apply_weight_post_copy(
        self, weight: BoundWeight, index: int, buffer: BlockBuffer, plan: AdapterPlan, stream: int,
        *, stage_callback: StageBatchCallback | None = None, value_prestaged: bool = False,
    ) -> None:
        parameter_plan = plan.per_parameter.get(weight.full_name)
        if parameter_plan is None or parameter_plan.value is None:
            base_active = buffer.base_active_tensors[index]
            assert base_active is not None, f"Missing base active buffer for {weight.full_name!r}."
            buffer.active_tensors[index] = base_active
            if weight.quantized is not None:
                raw_map = dict(zip(weight.quantized.slot_names, buffer.raw_by_weight[index], strict=True))
                transcode_staged_on_stream(weight.quantized, raw_map, base_active)
        if parameter_plan is not None:
            target = buffer.base_active_tensors[index] if value_prestaged else buffer.active_tensors[index]
            assert target is not None
            buffer.active_tensors[index] = apply_parameter_plan(
                target, parameter_plan, value_prestaged=value_prestaged,
                store=self.store, stream=stream, device=self.device,
                stage_callback=stage_callback,
                on_ticket=lambda ticket, targets: record_ticket(self._guard, stream, ticket, targets),
            )

    def run_post_copy_operations(
        self, block: BlockSpec, buffer: BlockBuffer, stream: int,
        *, plan: AdapterPlan, stage_callback: StageBatchCallback | None = None,
        prestaged_value_indices: frozenset[int] | set[int] = frozenset(),
    ) -> None:
        with self._enter_copy_context(stream):
            for index, weight in enumerate(block.weights):
                self.apply_weight_post_copy(
                    weight, index, buffer, plan, stream,
                    stage_callback=stage_callback, value_prestaged=index in prestaged_value_indices,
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
        stats = self.store.stats
        self._has_pinned_budget = stats.max_pinned_bytes > 0 or stats.pinned_used_bytes > 0
        with enter_device_context(self.device):
            capturing = self.store.runtime.is_stream_capturing(self._streams.get_compute_handle())
        if capturing and self._streams.copy is None:
            with self._buffer_lock:
                self._was_capturing = False
        elif not capturing and self._graph_captured:
            self.invalidate_idle_buffers(clear_readers=True)

    def exit_stream_scope(self, *, exception_active: bool) -> None:
        with self._buffer_lock:
            self._stream_scope_depth -= 1
            outermost = self._stream_scope_depth == 0
        if not outermost:
            return
        drained_ids: set[int] = set()
        drain_error: BaseException | None = None
        try:
            self._drain_pending_rings(suppress_errors=exception_active, drained_ids=drained_ids)
        except BaseException as error:
            drain_error = error
        suppress = exception_active or drain_error is not None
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
                        events = [
                            buf.ready_event
                            for bufs in self._buffers_by_layout.values()
                            for buf in bufs
                            if buf.ready_event is not None
                            and ((not buf.in_use and buf.resident is not None) or id(buf) in drained_ids)
                        ]
                    for event in events:
                        with with_error_suppressed(suppress):
                            compute_stream.wait_event(event)
        if self._graph_captured:
            # Keep `has_reader` intact while still inside an active capture so sequential
            # `stream()` loops sharing a layout still wait for prior readers on compute stream.
            self.invalidate_idle_buffers(clear_readers=not copy_capturing)
        if drain_error is not None:
            raise drain_error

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
        self, block: BlockSpec, key: tuple[int, int], *, protected: set[int]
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

    def _try_stage_pinned(
        self, buffer: BlockBuffer, block: BlockSpec,
        stage_entry_ids: Sequence[int], stage_pointers: Sequence[int],
        keep_targets: Sequence[torch.Tensor], copy_stream_handle: int,
    ) -> tuple[bool, bool]:
        """Try zero-mailbox pinned H2D fast path; return `(staged, waited_reader)`."""
        waited_reader = self._stream_scope_depth == 0 or self._has_pinned_budget
        if not waited_reader:
            stats = self.store.stats
            if stats.max_pinned_bytes > 0 or stats.pinned_used_bytes > 0:
                self._has_pinned_budget = waited_reader = True
        if waited_reader:
            self._wait_reader_event(buffer)
        ticket = self.store._try_transfer_pinned_batch_to_gpu(
            stage_entry_ids, stage_pointers, stream=copy_stream_handle, device=self.device
        )
        if ticket is not None:
            if not waited_reader:
                self._wait_reader_event(buffer)
            if ticket != 0:
                record_ticket(self._guard, copy_stream_handle, ticket, keep_targets)
            return True, True
        if waited_reader:
            reserve_ids = (
                self._all_streamed_entry_ids
                if stage_entry_ids is block.flat_entry_ids and self._all_streamed_entry_ids
                else (*self._all_streamed_entry_ids, *stage_entry_ids)
            )
            self.store._reserve_pinned_for(reserve_ids, reset_limit=False)
        return False, waited_reader

    def _stage_via_mailbox(
        self, buffer: BlockBuffer, block: BlockSpec, key: tuple[int, int],
        stage_batch: tuple[Sequence[int], Sequence[int], set[int]],
        keep_targets: Sequence[torch.Tensor], copy_stream_handle: int,
        finish_post_copy: Callable[[], None],
        *, capturing: bool, allow_async: bool, wait_compute: bool,
    ) -> bool:
        """Stage via pinned-RAM fast path (eager) or mailbox; return True if deferred asynchronously."""
        stage_entry_ids, stage_pointers, _ = stage_batch
        waited_reader = False
        if not capturing:
            staged, waited_reader = self._try_stage_pinned(
                buffer, block, stage_entry_ids, stage_pointers, keep_targets, copy_stream_handle
            )
            if staged:
                return False
        segment_batches = self._plan_mailbox_slab(
            buffer, stage_entry_ids, copy_stream_handle, capturing=capturing
        )
        if not segment_batches:
            if not waited_reader:
                self._wait_reader_event(buffer)
            if capturing:
                self._drain_pending_rings()
            return False
        mailbox = self._mailbox
        if (
            allow_async
            and self._stream_scope_depth > 0
            and mailbox is not None
            and mailbox.num_rings >= 2
            and mailbox.has_free_ring
        ):
            pipeline = mailbox.open_pipeline()
            with self._enter_copy_context(copy_stream_handle):
                pushed = pipeline.push(segment_batches[0]())
            if pushed:
                buffer.pending_stage = PendingBlockStage(
                    pipeline, deque(segment_batches[1:]), copy_stream_handle,
                    finish_post_copy, waited_reader=waited_reader,
                )
                self._commit_buffer_state(buffer, key, in_use=wait_compute)
                return True
        if not waited_reader:
            self._wait_reader_event(buffer)
        self._drain_pending_rings()
        with self._enter_copy_context(copy_stream_handle):
            for stage_segment in segment_batches:
                if (complete := stage_segment()) is not None:
                    complete()
        return False

    def _stage_buffer(
        self, buffer: BlockBuffer, block: BlockSpec, key: tuple[int, int],
        *, plan: AdapterPlan, wait_compute: bool, capturing: bool, allow_async: bool = False,
    ) -> None:
        # `buffer` is exclusively reserved (`in_use=True`, `resident=None`) by `_claim_buffer_*`.
        copy_stream_handle = self._streams.get_copy_handle()
        try:
            if buffer.pending_stage is not None:
                self._complete_pending(buffer, finish=False)
            if self._streams.copy is not None and not capturing and self._graph_captured:
                self._streams.fork_copy_from_compute()
            stage_batch = build_stage_batch(block, buffer, plan)
            stage_entry_ids, stage_pointers, prestaged = stage_batch
            raw_buffers = [raw for raws in buffer.raw_by_weight for raw in raws]
            keep_targets: Sequence[torch.Tensor] = (
                (buffer.raw_slab,) if buffer.raw_slab is not None else raw_buffers
            )

            def _finish_post_copy() -> None:
                callback: StageBatchCallback | None = (
                    (lambda ids, bufs, s: self._stage_mailbox_batch(ids, bufs, s, capturing=True))
                    if capturing
                    else None
                )
                self.run_post_copy_operations(
                    block, buffer, copy_stream_handle, plan=plan,
                    stage_callback=callback, prestaged_value_indices=prestaged,
                )

            if capturing or self.has_open_mailbox:
                if self._stage_via_mailbox(
                    buffer, block, key, stage_batch, keep_targets, copy_stream_handle,
                    _finish_post_copy, capturing=capturing, allow_async=allow_async, wait_compute=wait_compute,
                ):
                    return
            else:
                self._wait_reader_event(buffer)
                transfer_tensors(
                    self.store, stage_entry_ids, raw_buffers,
                    device=self.device, stream=copy_stream_handle, pointers=stage_pointers,
                    on_ticket=lambda ticket, _targets: record_ticket(
                        self._guard, copy_stream_handle, ticket, keep_targets
                    ),
                )
            _finish_post_copy()
            self._record_ready_event(buffer, wait_compute=wait_compute)
        except BaseException:
            with self._buffer_lock:
                buffer.resident = None
                buffer.in_use = False
            raise
        self._commit_buffer_state(buffer, key, in_use=wait_compute)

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
        self, next_blocks: Sequence[BlockSpec], *, plan: AdapterPlan,
        capturing: bool = False, allow_async: bool = False,
    ) -> None:
        if not next_blocks:
            return
        protected: set[int] = set()
        with enter_device_context(self.device):
            for next_block in next_blocks:
                key = (next_block.block_id, plan.version)
                buffer = self._claim_buffer_for_prefetch(next_block, key, protected=protected)
                if buffer is not None:
                    self._stage_buffer(
                        buffer, next_block, key, plan=plan, wait_compute=False,
                        capturing=capturing, allow_async=allow_async,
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
        self, block: BlockSpec | None, prefetch_blocks: tuple[BlockSpec, ...],
        *, capturing: bool, allow_capture_prefetch: bool,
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
        require_open_mailbox(self._mailbox, "offloaded ModelLoader capture")
        self._start_capture_if_needed()
        return effective_prefetch

    def _finish_entered_buffer(
        self, block: BlockSpec, buffer: BlockBuffer, prefetch_blocks: tuple[BlockSpec, ...],
        *, is_hit: bool, plan: AdapterPlan, capturing: bool,
    ) -> None:
        try:
            if buffer.pending_stage is not None:
                self._run_pending_segments(buffer)
                self._prefetch_blocks(
                    prefetch_blocks, plan=plan, capturing=capturing, allow_async=True
                )
                if buffer.pending_stage is not None:
                    self._complete_pending(buffer, finish=True, wait_compute=True)
                else:
                    self._wait_ready_event(buffer)
            else:
                if is_hit:
                    self._wait_ready_event(buffer)
                self._prefetch_blocks(
                    prefetch_blocks, plan=plan, capturing=capturing, allow_async=True
                )
            install_buffer(block, buffer)
        except BaseException:
            self._complete_pending(buffer, finish=False, suppress_errors=True)
            self._release_buffer(buffer, suppress_errors=True)
            raise

    @contextlib.contextmanager
    def enter_module(
        self, module: nn.Module, *, plan: AdapterPlan,
        prefetch_modules: tuple[nn.Module, ...] = (), allow_capture_prefetch: bool = False,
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
                if not is_hit:
                    self._stage_buffer(
                        buffer, block, key, plan=plan, wait_compute=True,
                        capturing=capturing, allow_async=True,
                    )
                self._finish_entered_buffer(
                    block, buffer, prefetch_blocks, is_hit=is_hit, plan=plan, capturing=capturing
                )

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
