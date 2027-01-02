"""Internal unified table loader (`TableLoader`) over pure Rust `RowStore` and `HostMailbox`."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import torch
from torch import nn

from . import _core
from ._packing import (
    ParameterTarget,
    align_up,
    enter_prefetch_scope,
    require_nonnegative_int,
    run_best_effort,
    set_targets,
    with_error_suppressed,
)
from ._staging import (
    EntryGuard,
    MailboxHandle,
    MailboxPipeline,
    can_use_mailbox,
    enter_device_context,
    get_current_stream_handle,
    require_open_mailbox,
)
from ._table_ops import (
    TableBatch,
    TableBuffer,
    TableSpec,
    TableStats,
    allocate_table_buffer,
    build_table_spec,
    compute_table_mailbox_entries,
    evaluate_standalone_table_module,
    iter_batch_views,
    materialize_staged_batch,
    plan_table_batches,
    prepare_ids_for_mailbox,
    stage_table_batch,
    stream_rows_cpu_fallback,
    validate_table_ids,
)
from .checkpoint import FileTensor, QuantizedWeightSpec
from .host_store import HostStore

_MAX_GROUP_TAGS = 64
_MAX_EAGER_BUFFER_BYTES = 4 * 1024 * 1024

__all__ = [
    "TableLoader",
    "TableSpec",
    "TableStats",
    "evaluate_standalone_table_module",
    "validate_table_ids",
]


class _EagerStreamState:
    """Serialize alternating eager CUDA/HIP streams onto one `HostMailbox` (zero events in capture)."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._eager_stream: int | None = None
        self._done_event: torch.cuda.Event | None = None

    def enter(self, *, capturing: bool) -> torch.cuda.Stream | None:
        if self._device.type != "cuda":
            return None
        stream = torch.cuda.current_stream(self._device)
        if (
            not capturing
            and self._eager_stream is not None
            and self._eager_stream != int(stream.cuda_stream)
            and self._done_event is not None
        ):
            with enter_device_context(self._device):
                stream.wait_event(self._done_event)
        return stream

    def finish(
        self, stream: torch.cuda.Stream | None, *, capturing: bool, exception_active: bool
    ) -> None:
        if not capturing and stream is not None:
            with enter_device_context(self._device), with_error_suppressed(exception_active):
                if self._done_event is None:
                    self._done_event = torch.cuda.Event(enable_timing=False)
                self._done_event.record(stream)
                self._eager_stream = int(stream.cuda_stream)


@dataclass
class _LoadedTables:
    """Cohesive loaded GPU/mailbox state for `TableLoader` (`None` when unloaded)."""

    shared_device_by_table: tuple[Mapping[str, torch.Tensor], ...]
    mailbox: MailboxHandle | None
    batch_tags: dict[tuple[int, ...], int]
    num_operations_cache: dict[int, torch.Tensor]
    eager_state: _EagerStreamState
    eager_buffers: dict[tuple[object, ...], dict[int, TableBuffer]] = field(default_factory=dict)
    captured_buffers: dict[tuple[tuple[object, ...], int], TableBuffer] = field(default_factory=dict)
    graph_private_buffers: list[TableBuffer] = field(default_factory=list)
    in_flight_vram_bytes: int = 0


@dataclass(frozen=True)
class _TableSession:
    """Active single-stream staging session shared across `stream_rows`, `lookup_rows`, `prefetch_rows`."""

    device: torch.device
    state: _LoadedTables
    mailbox: MailboxHandle
    pipeline: MailboxPipeline
    compute_stream: torch.cuda.Stream | None
    buffers_by_key: dict[tuple[tuple[object, ...], int], TableBuffer]
    temporary_vram_bytes: int
    capturing: bool

    def require_stream(self, operation: str) -> None:
        if (
            self.compute_stream is not None
            and get_current_stream_handle(self.device) != int(self.compute_stream.cuda_stream)
        ):
            raise RuntimeError(f"{operation} must stay on the same CUDA/HIP stream that entered it.")

    def stage_batch(
        self, batch: TableBatch, ids_int32: torch.Tensor, tag: int, *, is_async: bool = False
    ) -> Callable[[], None] | None:
        return stage_table_batch(
            self.mailbox,
            batch,
            self.buffers_by_key[(batch.layout_key, batch.batch_rows)],
            ids_int32,
            tag,
            self.state.num_operations_cache,
            capturing=self.capturing,
            is_async=is_async,
        )

    def finish_batch(
        self, batch: TableBatch, ids_int32: torch.Tensor, tag: int, *, copy_dense_output: bool
    ) -> torch.Tensor:
        if not self.pipeline.is_empty:
            with torch.inference_mode(False), enter_device_context(self.device):
                self.pipeline.finish_next()
        else:
            self.stage_batch(batch, ids_int32, tag)
        buffer = self.buffers_by_key[(batch.layout_key, batch.batch_rows)]
        return materialize_staged_batch(
            self.device, batch.specs[0], buffer, copy_dense_output=copy_dense_output
        )

    def close(self, *, exception_active: bool) -> None:
        drain_failed = False
        try:
            if not self.pipeline.is_empty:
                stream_ctx = (
                    torch.cuda.stream(self.compute_stream)
                    if self.compute_stream is not None
                    else contextlib.nullcontext()
                )
                with torch.inference_mode(False), enter_device_context(self.device), stream_ctx:
                    self.pipeline.drain(exception_active=exception_active)
        except BaseException:
            drain_failed = True
            raise
        finally:
            try:
                self.state.eager_state.finish(
                    self.compute_stream, capturing=self.capturing, exception_active=exception_active or drain_failed
                )
            finally:
                self.state.in_flight_vram_bytes -= self.temporary_vram_bytes


class TableLoader:
    """Unified multi-table loader over pure Rust `RowStore` + single-stream `HostMailbox`."""

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        specs_input: Sequence[
            tuple[nn.Module, str, tuple[ParameterTarget, ...], torch.Tensor, FileTensor | QuantizedWeightSpec]
        ],
        *,
        max_table_cache_bytes: int = 0,
        direct_io: bool = True,
        guard: EntryGuard,
    ) -> None:
        cache_bytes = require_nonnegative_int(max_table_cache_bytes, "max_table_cache_bytes")
        if cache_bytes > sys.maxsize:
            raise ValueError("max_table_cache_bytes exceeds isize::MAX")
        self.store, self.device, self._guard = store, device, guard

        built_specs: list[TableSpec] = []
        by_module_id: dict[int, TableSpec] = {}
        parameter_names: set[str] = set()
        raw_tables: list[list[_core.FileTensor]] = []
        for table_index, (module, full_name, targets, placeholder, source) in enumerate(specs_input):
            spec, raw_fields = build_table_spec(table_index, full_name, targets, placeholder, source)
            built_specs.append(spec)
            by_module_id[id(module)] = spec
            parameter_names.add(full_name)
            raw_tables.append(raw_fields)

        self._specs: tuple[TableSpec, ...] = tuple(built_specs)
        self._by_module_id: Mapping[int, TableSpec] = MappingProxyType(by_module_id)
        self._parameter_names: frozenset[str] = frozenset(parameter_names)
        self._raw = _core.RowStore(
            raw_tables, direct_io=direct_io, max_cache_bytes=0 if device.type == "meta" else cache_bytes
        )
        self._active_stream: str | None = None
        self._state: _LoadedTables | None = None
        self._closed = False

    # --- Sizing & status properties -----------------------------------------

    @property
    def parameter_names(self) -> frozenset[str]:
        return self._parameter_names

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and bool(self._specs)

    @property
    def has_active_stream(self) -> bool:
        return self._active_stream is not None

    @property
    def active_stream_label(self) -> str:
        return self._active_stream or "stream_rows()"

    @property
    def min_vram_bytes(self) -> int:
        return sum(spec.shared_vram_bytes for spec in self._specs)

    @property
    def full_vram_bytes(self) -> int:
        return self.min_vram_bytes

    @property
    def vram_bytes(self) -> int:
        state = self._state
        if state is None or self.device.type == "meta":
            return 0
        shared_bytes = sum(int(v.nbytes) for shared in state.shared_device_by_table for v in shared.values())
        return (
            shared_bytes
            + state.in_flight_vram_bytes
            + sum(buf.vram_bytes for by_rows in state.eager_buffers.values() for buf in by_rows.values())
            + sum(buf.vram_bytes for buf in state.captured_buffers.values())
            + sum(buf.vram_bytes for buf in state.graph_private_buffers)
        )

    @property
    def stats(self) -> TableStats:
        raw = self._raw.stats
        return TableStats(
            num_tables=raw["num_tables"],
            num_open_files=raw["num_open_files"],
            max_cached_rows=raw["max_cached_rows"],
            num_cached_rows=raw["num_cached_rows"],
            cache_hits=raw["cache_hits"],
            cache_misses=raw["cache_misses"],
            cache_evictions=raw["cache_evictions"],
            disk_reads=raw["disk_reads"],
            io_operations=raw["io_operations"],
            deduplicated_rows=raw["deduplicated_rows"],
        )

    def get_spec(self, module: nn.Module) -> TableSpec | None:
        return self._by_module_id.get(id(module))

    def _acquire_scope(self, label: str) -> None:
        if self._active_stream is not None:
            raise RuntimeError(
                "Nested stream_rows()/lookup_rows()/prefetch_rows() calls on the same "
                "ModelLoader are not supported."
            )
        self._active_stream = label

    # --- Lifecycle: Load, Drain, Unload, Close ------------------------------

    def _restore_spec_meta(self, spec: TableSpec) -> None:
        with torch.inference_mode(False):
            set_targets(
                spec.targets, torch.empty(spec.placeholder_shape, dtype=spec.placeholder_dtype, device="meta")
            )

    def _initialize_shared_device(self) -> tuple[Mapping[str, torch.Tensor], ...]:
        need_sync = False
        result: list[Mapping[str, torch.Tensor]] = []
        with torch.inference_mode(False), enter_device_context(self.device):
            for spec in self._specs:
                if spec.quantized is None or not spec.quantized.shared_cpu:
                    result.append(MappingProxyType({}))
                    continue
                if self.device.type == "meta":
                    shared = {
                        k: torch.empty(tuple(v.shape), dtype=v.dtype, device="meta")
                        for k, v in spec.quantized.shared_cpu.items()
                    }
                else:
                    shared = {k: v.to(device=self.device, copy=True) for k, v in spec.quantized.shared_cpu.items()}
                    need_sync = self.device.type == "cuda"
                result.append(MappingProxyType(shared))
            if need_sync and torch.cuda.is_available():
                torch.cuda.current_stream(self.device).synchronize()
        return tuple(result)

    def _open_mailbox(self) -> tuple[MailboxHandle | None, dict[tuple[int, ...], int]]:
        if not self._specs or not can_use_mailbox(self.store, self.device):
            return None, {}
        max_slabs = max(len(spec.field_row_bytes) for spec in self._specs)
        max_slab_bytes = [0] * max_slabs
        for spec in self._specs:
            for i, row_bytes in enumerate(spec.field_row_bytes):
                max_slab_bytes[i] = max(max_slab_bytes[i], align_up(row_bytes, 16))
        mailbox = MailboxHandle(
            self.store.runtime,
            self.device,
            max_entries=compute_table_mailbox_entries(max_slab_bytes),
            max_slabs=max_slabs,
            max_slab_bytes=max_slab_bytes,
            enable_evict=False,
            guard=self._guard,
            num_rings=2,
        )
        tags: dict[tuple[int, ...], int] = {}
        try:
            if mailbox.stager is not None:
                for spec in self._specs:
                    tags[(spec.table_id,)] = mailbox.register_row_table(
                        self._raw, (spec.table_id,), spec.field_row_bytes, (self._raw, self._guard)
                    )
        except BaseException:
            with contextlib.suppress(BaseException):
                mailbox.close()
            raise
        return mailbox, tags

    def drain(self) -> None:
        state = self._state
        if self._closed or state is None:
            return
        steps: list[Callable[[], object]] = []
        if state.mailbox is not None and state.mailbox.is_open:
            steps.append(state.mailbox.drain)
        if self.device.type == "cuda" and torch.cuda.is_available():
            steps.append(lambda: torch.cuda.synchronize(self.device))
        if steps:
            run_best_effort(steps)

    def load(self) -> None:
        for spec in self._specs:
            self._restore_spec_meta(spec)
        state = _LoadedTables(
            shared_device_by_table=self._initialize_shared_device(),
            mailbox=None,
            batch_tags={},
            num_operations_cache={},
            eager_state=_EagerStreamState(self.device),
        )
        self._state = state
        state.mailbox, state.batch_tags = self._open_mailbox()

    def unload(self) -> None:
        state = self._state
        if state is None:
            if not self._closed:
                self._raw.clear_idle()
            return

        def _close_mailbox() -> None:
            mailbox, state.mailbox = state.mailbox, None
            if mailbox is not None:
                mailbox.close()

        def _sync_cuda() -> None:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)

        def _reset() -> None:
            self._state = None
            for spec in self._specs:
                self._restore_spec_meta(spec)

        steps: list[Callable[[], object]] = [_close_mailbox, _sync_cuda, _reset]
        if not self._closed:
            steps.append(self._raw.clear_idle)
        run_best_effort(steps)

    def close(self) -> None:
        if self._closed:
            return
        steps: list[Callable[[], object]] = [self._raw.close]
        if self._state is not None:
            steps.insert(0, self.unload)
        try:
            run_best_effort(steps)
        finally:
            self._closed = True

    # --- Unified GPU Staging Buffer Management ------------------------------

    def _resolve_batch_tags(
        self, state: _LoadedTables, mailbox: MailboxHandle, raw_batches: Sequence[TableBatch]
    ) -> tuple[list[TableBatch], list[int]]:
        batches: list[TableBatch] = []
        tags: list[int] = []
        tag_limit = len(self._specs) + _MAX_GROUP_TAGS
        for batch in raw_batches:
            tag = state.batch_tags.get(batch.table_ids)
            if tag is None:
                if mailbox.stager is None:
                    tag = 0
                elif len(state.batch_tags) < tag_limit:
                    tag = mailbox.register_row_table(
                        self._raw, batch.table_ids, batch.specs[0].field_row_bytes, (self._raw, self._guard)
                    )
                    state.batch_tags[batch.table_ids] = tag
            if tag is not None:
                batches.append(batch)
                tags.append(tag)
                continue
            for offset, spec in enumerate(batch.specs):
                batches.append(TableBatch(batch.start_position + offset, (spec,), batch.num_rows, (spec.table_id,)))
                tags.append(state.batch_tags.get((spec.table_id,), 0))
        return batches, tags

    def _acquire_captured_key(
        self, state: _LoadedTables, key: tuple[tuple[object, ...], int], spec: TableSpec
    ) -> TableBuffer:
        layout_key, batch_rows = key
        if (captured := state.captured_buffers.get(key)) is not None:
            return captured
        eager_map = state.eager_buffers.get(layout_key)
        if eager_map is not None and (eager_hit := eager_map.pop(batch_rows, None)) is not None:
            if not eager_map:
                state.eager_buffers.pop(layout_key, None)
            state.captured_buffers[key] = eager_hit
            return eager_hit
        # Un-warmed shape captured directly: isolate graph-private buffer to this capture.
        private_buf = allocate_table_buffer(
            self.device, spec, batch_rows, shared_device=state.shared_device_by_table[spec.table_id]
        )
        state.graph_private_buffers.append(private_buf)
        return private_buf

    def _acquire_batch_buffers(
        self, state: _LoadedTables, batches: Sequence[TableBatch], *, capturing: bool
    ) -> tuple[dict[tuple[tuple[object, ...], int], TableBuffer], int]:
        by_layout: dict[tuple[object, ...], dict[int, TableSpec]] = {}
        for batch in batches:
            by_layout.setdefault(batch.layout_key, {}).setdefault(batch.batch_rows, batch.specs[0])

        acquired: dict[tuple[tuple[object, ...], int], TableBuffer] = {}
        temporary_vram_bytes = 0
        for layout_key, rows_map in by_layout.items():
            if capturing:
                for batch_rows, spec in rows_map.items():
                    acquired[(layout_key, batch_rows)] = self._acquire_captured_key(
                        state, (layout_key, batch_rows), spec
                    )
                continue
            eager_map = state.eager_buffers.get(layout_key)
            if eager_map is not None and all(r in eager_map for r in rows_map):
                for r in rows_map:
                    acquired[(layout_key, r)] = eager_map[r]
                continue
            layout_buffers: dict[int, TableBuffer] = {}
            layout_bytes = 0
            for batch_rows, spec in rows_map.items():
                allocated = allocate_table_buffer(
                    self.device, spec, batch_rows, shared_device=state.shared_device_by_table[spec.table_id]
                )
                layout_buffers[batch_rows] = allocated
                layout_bytes += allocated.vram_bytes
                acquired[(layout_key, batch_rows)] = allocated
            if layout_bytes <= _MAX_EAGER_BUFFER_BYTES:
                state.eager_buffers[layout_key] = layout_buffers
            else:
                temporary_vram_bytes += layout_bytes
        return acquired, temporary_vram_bytes

    # --- Unified Single-Stream Session (Eager + Monolithic CUDA/HIP Graph) --

    def _validate_row_call(self, ids: torch.Tensor, label: str) -> tuple[bool, bool, tuple[int, ...], int]:
        if self.device.type == "meta":
            if ids.device.type != "meta":
                raise RuntimeError(
                    f"Cannot evaluate meta table weight with {ids.device} ids; "
                    "load ModelLoader onto a concrete device or pass meta ids."
                )
        elif ids.device.type not in ("cpu", self.device.type) or (
            ids.device.type == "cuda" and ids.device != self.device
        ):
            raise ValueError(f"ids device {ids.device} is incompatible with ModelLoader device {self.device}.")
        use_mailbox = can_use_mailbox(self.store, self.device)
        capturing = False
        if use_mailbox:
            with enter_device_context(self.device):
                handle = get_current_stream_handle(self.device) if self.device.type == "cuda" else 1
                capturing = self.store.runtime.is_stream_capturing(handle)
        ids_shape = tuple(int(dim) for dim in ids.shape)
        num_rows = int(ids.numel())
        if capturing and num_rows > 0 and self.device.type != "meta" and ids.device != self.device:
            raise ValueError(
                f"CUDA/HIP Graph capture of {label.removesuffix('()')} requires ids on "
                f"{self.device}; got {ids.device}."
            )
        return use_mailbox, capturing, ids_shape, num_rows

    def _create_table_session(
        self, state: _LoadedTables, batches: Sequence[TableBatch], *, capturing: bool
    ) -> _TableSession:
        mailbox = require_open_mailbox(state.mailbox, "offload_tables")
        compute_stream = state.eager_state.enter(capturing=capturing)
        current_handle = 0 if compute_stream is None else int(compute_stream.cuda_stream)
        buffers_by_key, temporary_vram_bytes = self._acquire_batch_buffers(state, batches, capturing=capturing)
        if not capturing and compute_stream is not None:
            for buf in buffers_by_key.values():
                if buf.stream_handle != current_handle:
                    for tensor in buf.owned_gpu_tensors:
                        tensor.record_stream(compute_stream)
        state.in_flight_vram_bytes += temporary_vram_bytes
        return _TableSession(
            self.device,
            state,
            mailbox,
            mailbox.open_pipeline(),
            compute_stream,
            buffers_by_key,
            temporary_vram_bytes,
            capturing,
        )

    @contextlib.contextmanager
    def _open_table_session(
        self, state: _LoadedTables, batches: Sequence[TableBatch], *, capturing: bool
    ) -> Generator[_TableSession]:
        session = self._create_table_session(state, batches, capturing=capturing)
        exception_active = False
        try:
            yield session
        except BaseException:
            exception_active = True
            raise
        finally:
            session.close(exception_active=exception_active)

    def _stream_staged_rows(
        self,
        state: _LoadedTables,
        targets: Sequence[TableSpec | nn.Module],
        ids: torch.Tensor,
        ids_shape: tuple[int, ...],
        num_rows: int,
        *,
        capturing: bool,
        copy_dense_output: bool,
    ) -> Generator[torch.Tensor]:
        mailbox = require_open_mailbox(state.mailbox, "offload_tables")
        batches, batch_tags = self._resolve_batch_tags(
            state, mailbox, plan_table_batches(targets, num_rows, max_mailbox_entries=mailbox.max_entries)
        )
        assert batches
        with self._open_table_session(state, batches, capturing=capturing) as session:
            ids_by_total: dict[int, torch.Tensor] = {}

            def _get_ids(batch: TableBatch) -> torch.Tensor:
                if (ids_int32 := ids_by_total.get(batch.total_rows)) is None:
                    ids_int32 = ids_by_total[batch.total_rows] = prepare_ids_for_mailbox(
                        self.device, ids, batch.total_rows, capturing=capturing
                    )
                return ids_int32

            def _enqueue(i: int) -> None:
                b = batches[i]
                session.pipeline.push(session.stage_batch(b, _get_ids(b), batch_tags[i], is_async=True))

            if batches[0].start_position > 0:
                _enqueue(0)
            batch_index = position = 0
            while position < len(targets):
                if batch_index < len(batches) and batches[batch_index].start_position == position:
                    session.require_stream("stream_rows()")
                    batch = batches[batch_index]
                    has_next = batch_index + 1 < len(batches)
                    if has_next and session.pipeline.can_pipeline:
                        if session.pipeline.is_empty:
                            _enqueue(batch_index)
                        if not session.pipeline.is_empty:
                            _enqueue(batch_index + 1)
                    materialized = session.finish_batch(
                        batch, _get_ids(batch), batch_tags[batch_index], copy_dense_output=copy_dense_output
                    )
                    if session.pipeline.is_empty and has_next:
                        _enqueue(batch_index + 1)
                    yield from iter_batch_views(
                        materialized, len(batch.specs), batch.num_rows, (*ids_shape, *batch.specs[0].row_shape)
                    )
                    position += len(batch.specs)
                    batch_index += 1
                else:
                    target = targets[position]
                    assert isinstance(target, nn.Module)
                    yield evaluate_standalone_table_module(target, ids)
                    position += 1

    def stream_rows(
        self, targets: Sequence[TableSpec | nn.Module], ids: torch.Tensor, *, copy_dense_output: bool = False
    ) -> Generator[torch.Tensor]:
        if not targets:
            return
        state = self._state
        assert state is not None
        use_mailbox, capturing, ids_shape, num_rows = self._validate_row_call(ids, "stream_rows()")
        self._acquire_scope("stream_rows()")
        try:
            if num_rows == 0 or self.device.type == "meta":
                for target in targets:
                    yield (
                        torch.empty((*ids_shape, *target.row_shape), dtype=target.dtype, device=self.device)
                        if isinstance(target, TableSpec)
                        else evaluate_standalone_table_module(target, ids)
                    )
                return
            if not use_mailbox:
                yield from stream_rows_cpu_fallback(
                    self._raw, self.device, targets, ids, ids_shape, state.shared_device_by_table
                )
                return
            yield from self._stream_staged_rows(
                state, targets, ids, ids_shape, num_rows, capturing=capturing, copy_dense_output=copy_dense_output
            )
        finally:
            self._active_stream = None

    def lookup_rows(self, spec: TableSpec, ids: torch.Tensor) -> torch.Tensor:
        generator = self.stream_rows((spec,), ids, copy_dense_output=True)
        try:
            return next(generator)
        finally:
            generator.close()

    @contextlib.contextmanager
    def prefetch_rows(
        self, spec: TableSpec, ids: torch.Tensor
    ) -> Generator[Callable[[], torch.Tensor]]:
        """Submit a non-blocking single-table lookup and yield a one-shot `take_rows()` callable."""
        state = self._state
        assert state is not None
        use_mailbox, capturing, ids_shape, num_rows = self._validate_row_call(ids, "prefetch_rows()")
        self._acquire_scope("prefetch_rows()")
        output_shape = (*ids_shape, *spec.row_shape)
        if num_rows == 0 or self.device.type == "meta" or not use_mailbox:
            try:
                ready = (
                    torch.empty(output_shape, dtype=spec.dtype, device=self.device)
                    if (num_rows == 0 or self.device.type == "meta")
                    else next(
                        stream_rows_cpu_fallback(
                            self._raw, self.device, (spec,), ids, ids_shape, state.shared_device_by_table
                        )
                    )
                )
            finally:
                self._active_stream = None
            with enter_prefetch_scope(lambda: ready, label="prefetch_rows()", take_label="take_rows()") as take:
                yield take
            return

        session: _TableSession | None = None

        def _finalize(exception_active: bool) -> None:
            nonlocal session
            active, session = session, None
            if active is None:
                return
            try:
                active.close(exception_active=exception_active)
            finally:
                self._active_stream = None

        try:
            batch = TableBatch(0, (spec,), num_rows, (spec.table_id,))
            tag = state.batch_tags.get((spec.table_id,), 0)
            session = self._create_table_session(state, (batch,), capturing=capturing)
            ids_int32 = prepare_ids_for_mailbox(self.device, ids, spec.total_rows, capturing=capturing)
            session.pipeline.push(session.stage_batch(batch, ids_int32, tag, is_async=True))
        except BaseException:
            _finalize(True)
            self._active_stream = None
            raise

        def _resolve() -> torch.Tensor:
            assert session is not None
            exception_active = False
            try:
                session.require_stream("prefetch_rows() take_rows()")
                return session.finish_batch(batch, ids_int32, tag, copy_dense_output=True).reshape(output_shape)
            except BaseException:
                exception_active = True
                raise
            finally:
                _finalize(exception_active)

        with enter_prefetch_scope(
            _resolve, label="prefetch_rows()", take_label="take_rows()", on_finish=_finalize
        ) as take:
            yield take
