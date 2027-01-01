"""Internal unified table loader (`TableLoader`) over pure Rust `RowStore` and `HostMailbox`."""

from __future__ import annotations

import contextlib
import sys
import threading
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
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
    TableEntry,
    TableStats,
    allocate_table_buffer,
    build_table_entry,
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
    "TableEntry",
    "TableLoader",
    "TableStats",
    "evaluate_standalone_table_module",
    "validate_table_ids",
]


@dataclass(frozen=True)
class _StagedScope:
    mailbox: MailboxHandle
    compute_stream: torch.cuda.Stream | None
    buffers_by_key: dict[tuple[tuple[object, ...], int], TableBuffer]
    temporary_vram_bytes: int
    capturing: bool


class TableLoader:
    """Unified multi-table loader for `ModelLoader(offload_tables=...)`.

    Combines one pure-CPU/NVMe Rust `RowStore` (deduplicated shard FDs, `AsyncPageReader`,
    unified per-`row_bytes` `S3FifoRowCache`) with ONE strictly single-stream `HostMailbox`
    engine serving eager 1-ahead `stream_rows()`, caller-scheduled `prefetch_rows()`, and
    monolithic CUDA/HIP Graph capture with zero side streams.
    """

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        entries_spec: Sequence[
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
        self.store = store
        self.device = device
        self._guard = guard

        self._entries: list[TableEntry] = []
        self._by_module_id: dict[int, TableEntry] = {}
        self._parameter_names: set[str] = set()
        raw_tables: list[list[_core.FileTensor]] = []
        for table_index, (module, full_name, targets, placeholder, source) in enumerate(entries_spec):
            entry, raw_fields = build_table_entry(table_index, full_name, targets, placeholder, source)
            self._entries.append(entry)
            self._by_module_id[id(module)] = entry
            self._parameter_names.add(full_name)
            raw_tables.append(raw_fields)

        effective_cache_bytes = 0 if device.type == "meta" else cache_bytes
        self._raw = _core.RowStore(raw_tables, direct_io=direct_io, max_cache_bytes=effective_cache_bytes)

        self._lock = threading.Lock()
        self._loaded = False
        self._closed = False
        self._active_depth = 0
        self._active_label = "stream_rows()"

        self._mailbox: MailboxHandle | None = None
        self._batch_tags: dict[tuple[int, ...], int] = {}
        self._num_operations_cache: dict[int, torch.Tensor] = {}
        # Tracks the last eager CUDA stream + completion event so alternating eager streams
        # serialize cleanly on the single `HostMailbox` with zero events inside captured graphs.
        self._eager_stream: int | None = None
        self._eager_done_event: torch.cuda.Event | None = None
        # At most 1 cached eager buffer per (layout, batch_rows) (<=4 MiB/layout); reused on
        # steady-state eager decode/prefill and promoted into `_captured_buffers` on capture.
        self._eager_buffers: dict[tuple[object, ...], dict[int, TableBuffer]] = {}
        self._in_flight_vram_bytes = 0
        # Captured buffers + un-warmed graph-private buffers (cleared on _close_mailbox).
        self._captured_buffers: dict[tuple[tuple[object, ...], int], TableBuffer] = {}
        self._graph_private_buffers: list[TableBuffer] = []

    # --- Sizing & status properties -----------------------------------------

    @property
    def parameter_names(self) -> frozenset[str]:
        return frozenset(self._parameter_names)

    @property
    def is_offloaded(self) -> bool:
        return self._loaded and bool(self._entries)

    @property
    def has_active_stream(self) -> bool:
        with self._lock:
            return self._active_depth > 0

    @property
    def active_stream_label(self) -> str:
        with self._lock:
            return self._active_label

    @property
    def min_vram_bytes(self) -> int:
        return sum(entry.shared_vram_bytes for entry in self._entries)

    @property
    def full_vram_bytes(self) -> int:
        return self.min_vram_bytes

    @property
    def vram_bytes(self) -> int:
        if not self._loaded or self.device.type == "meta":
            return 0
        total = sum(
            int(value.nbytes)
            for entry in self._entries
            if entry.shared_device is not None
            for value in entry.shared_device.values()
        )
        with self._lock:
            total += (
                self._in_flight_vram_bytes
                + sum(
                    buffer.vram_bytes
                    for by_rows in self._eager_buffers.values()
                    for buffer in by_rows.values()
                )
                + sum(buffer.vram_bytes for buffer in self._captured_buffers.values())
                + sum(buffer.vram_bytes for buffer in self._graph_private_buffers)
            )
        return total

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

    def get_entry(self, module: nn.Module) -> TableEntry | None:
        return self._by_module_id.get(id(module))

    # --- Lifecycle: Load, Drain, Unload, Close ------------------------------

    def _restore_entry_meta(self, entry: TableEntry) -> None:
        with torch.inference_mode(False):
            set_targets(
                entry.targets,
                torch.empty(entry.placeholder_shape, dtype=entry.placeholder_dtype, device="meta"),
            )

    def _initialize_shared_device(self) -> None:
        need_synchronize = False
        with torch.inference_mode(False), enter_device_context(self.device):
            for entry in self._entries:
                if entry.quantized is None or not entry.quantized.shared_cpu:
                    entry.shared_device = MappingProxyType({})
                    continue
                if self.device.type == "meta":
                    shared_device = {
                        key: torch.empty(tuple(value.shape), dtype=value.dtype, device="meta")
                        for key, value in entry.quantized.shared_cpu.items()
                    }
                else:
                    shared_device = {
                        key: value.to(device=self.device, copy=True)
                        for key, value in entry.quantized.shared_cpu.items()
                    }
                    need_synchronize = self.device.type == "cuda"
                entry.shared_device = MappingProxyType(shared_device)
            if need_synchronize and torch.cuda.is_available():
                torch.cuda.current_stream(self.device).synchronize()

    def _open_mailbox(self) -> None:
        if (
            not self._entries
            or not can_use_mailbox(self.store, self.device)
            or (self._mailbox is not None and self._mailbox.is_open)
        ):
            return
        max_slabs = max(len(entry.field_row_bytes) for entry in self._entries)
        max_slab_bytes = [0] * max_slabs
        for entry in self._entries:
            for slab_index, row_bytes in enumerate(entry.field_row_bytes):
                max_slab_bytes[slab_index] = max(max_slab_bytes[slab_index], align_up(row_bytes, 16))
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
                for entry in self._entries:
                    tags[(entry.table_id,)] = mailbox.register_row_table(
                        self._raw,
                        (entry.table_id,),
                        entry.field_row_bytes,
                        (self._raw, self._guard),
                    )
        except BaseException:
            with contextlib.suppress(BaseException):
                mailbox.close()
            raise
        self._mailbox = mailbox
        self._batch_tags = tags

    def _has_gpu_state(self) -> bool:
        with self._lock:
            has_buffers = bool(
                self._eager_buffers or self._captured_buffers or self._graph_private_buffers
            )
        return (
            self._loaded
            or self._mailbox is not None
            or has_buffers
            or any(entry.shared_device is not None for entry in self._entries)
        )

    def _close_mailbox(self) -> None:
        mailbox = self._mailbox
        self._mailbox = None
        close_succeeded = False
        try:
            if mailbox is not None:
                mailbox.close()
            close_succeeded = True
        finally:
            self._batch_tags.clear()
            self._eager_stream = None
            self._eager_done_event = None
            if close_succeeded:
                self._num_operations_cache.clear()
                with self._lock:
                    self._captured_buffers.clear()
                    self._graph_private_buffers.clear()

    def _clear_idle_staging(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._eager_stream = None
        self._eager_done_event = None
        with self._lock:
            self._eager_buffers.clear()

    def drain(self) -> None:
        if self._closed or not self._has_gpu_state():
            return
        steps: list[Callable[[], object]] = []
        if self._mailbox is not None and self._mailbox.is_open:
            steps.append(self._mailbox.drain)
        if self.device.type == "cuda" and torch.cuda.is_available():
            steps.append(lambda: torch.cuda.synchronize(self.device))
        if steps:
            run_best_effort(steps)

    def load(self) -> None:
        for entry in self._entries:
            self._restore_entry_meta(entry)
        self._initialize_shared_device()
        self._open_mailbox()
        self._loaded = True

    def unload(self) -> None:
        if not self._has_gpu_state():
            if not self._closed:
                self._raw.clear_idle()
            return

        def _reset_entries() -> None:
            for entry in self._entries:
                self._restore_entry_meta(entry)
                entry.shared_device = None
            self._loaded = False

        steps: list[Callable[[], object]] = [
            self._close_mailbox,
            self._clear_idle_staging,
            _reset_entries,
        ]
        if not self._closed:
            steps.append(self._raw.clear_idle)
        run_best_effort(steps)

    def close(self) -> None:
        if self._closed:
            return
        steps = [self._raw.close]
        if self._has_gpu_state():
            steps.insert(0, self.unload)
        try:
            run_best_effort(steps)
        finally:
            self._closed = True

    # --- Unified GPU Staging Buffer Management ------------------------------

    def _resolve_batch_tags(
        self, mailbox: MailboxHandle, raw_batches: Sequence[TableBatch]
    ) -> tuple[list[TableBatch], list[int]]:
        batches: list[TableBatch] = []
        tags: list[int] = []
        tag_limit = len(self._entries) + _MAX_GROUP_TAGS
        for batch in raw_batches:
            tag = self._batch_tags.get(batch.table_ids)
            if tag is None:
                if mailbox.stager is None:
                    tag = 0
                elif len(self._batch_tags) < tag_limit:
                    tag = mailbox.register_row_table(
                        self._raw,
                        batch.table_ids,
                        batch.entries[0].field_row_bytes,
                        (self._raw, self._guard),
                    )
                    self._batch_tags[batch.table_ids] = tag
            if tag is not None:
                batches.append(batch)
                tags.append(tag)
                continue
            for offset, entry in enumerate(batch.entries):
                batches.append(
                    TableBatch(batch.start_position + offset, (entry,), batch.num_rows, (entry.table_id,))
                )
                tags.append(self._batch_tags.get((entry.table_id,), 0))
        return batches, tags

    def _acquire_captured_key(
        self, key: tuple[tuple[object, ...], int], entry: TableEntry
    ) -> TableBuffer:
        layout_key, batch_rows = key
        with self._lock:
            captured = self._captured_buffers.get(key)
            if captured is not None:
                return captured
            eager_map = self._eager_buffers.get(layout_key)
            eager_hit = None if eager_map is None else eager_map.pop(batch_rows, None)
            if eager_hit is not None:
                assert eager_map is not None
                if not eager_map:
                    self._eager_buffers.pop(layout_key, None)
                self._captured_buffers[key] = eager_hit
                return eager_hit
        # Un-warmed shape captured directly: isolate graph-private buffer to this capture.
        private_buffer = allocate_table_buffer(self.device, entry, batch_rows)
        with self._lock:
            self._graph_private_buffers.append(private_buffer)
        return private_buffer

    def _acquire_batch_buffers(
        self, batches: Sequence[TableBatch], *, capturing: bool
    ) -> tuple[dict[tuple[tuple[object, ...], int], TableBuffer], int]:
        """Acquire 1 staging buffer per unique `(layout_key, batch_rows)` shape."""
        by_layout: dict[tuple[object, ...], dict[int, TableEntry]] = {}
        for batch in batches:
            by_layout.setdefault(batch.layout_key, {}).setdefault(
                batch.batch_rows, batch.entries[0]
            )

        acquired: dict[tuple[tuple[object, ...], int], TableBuffer] = {}
        temporary_vram_bytes = 0
        for layout_key, rows_map in by_layout.items():
            if capturing:
                for batch_rows, lead_entry in rows_map.items():
                    key = (layout_key, batch_rows)
                    acquired[key] = self._acquire_captured_key(key, lead_entry)
                continue
            with self._lock:
                eager_map = self._eager_buffers.get(layout_key)
                if eager_map is not None and all(batch_rows in eager_map for batch_rows in rows_map):
                    for batch_rows in rows_map:
                        acquired[(layout_key, batch_rows)] = eager_map[batch_rows]
                    continue

            layout_buffers: dict[int, TableBuffer] = {}
            layout_bytes = 0
            for batch_rows, lead_entry in rows_map.items():
                allocated = allocate_table_buffer(self.device, lead_entry, batch_rows)
                layout_buffers[batch_rows] = allocated
                layout_bytes += allocated.vram_bytes
                acquired[(layout_key, batch_rows)] = allocated
            if layout_bytes <= _MAX_EAGER_BUFFER_BYTES:
                with self._lock:
                    self._eager_buffers[layout_key] = layout_buffers
            else:
                temporary_vram_bytes += layout_bytes
        return acquired, temporary_vram_bytes

    # --- Unified Single-Stream Execution (Eager + Monolithic CUDA/HIP Graph) ---

    def _add_in_flight_vram(self, delta: int) -> None:
        if delta:
            with self._lock:
                self._in_flight_vram_bytes += delta

    def _prepare_row_call(
        self, ids: torch.Tensor, label: str
    ) -> tuple[bool, bool, tuple[int, ...], int]:
        if self.device.type == "meta":
            if ids.device.type != "meta":
                raise RuntimeError(
                    f"Cannot evaluate meta table weight with {ids.device} ids; "
                    "load ModelLoader onto a concrete device or pass meta ids."
                )
        elif (
            ids.device.type not in ("cpu", self.device.type)
            or (ids.device.type == "cuda" and ids.device != self.device)
        ):
            raise ValueError(
                f"ids device {ids.device} is incompatible with ModelLoader device {self.device}."
            )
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
        with self._lock:
            if self._active_depth > 0:
                raise RuntimeError(
                    "Nested stream_rows()/lookup_rows()/prefetch_rows() calls on the same "
                    "ModelLoader are not supported."
                )
            self._active_depth += 1
            self._active_label = label
        return use_mailbox, capturing, ids_shape, num_rows

    def _release_active(self) -> None:
        with self._lock:
            self._active_depth -= 1

    def _require_scope_stream(self, scope: _StagedScope, operation: str) -> None:
        if (
            scope.compute_stream is not None
            and get_current_stream_handle(self.device) != int(scope.compute_stream.cuda_stream)
        ):
            raise RuntimeError(
                f"{operation} must stay on the same CUDA/HIP stream that entered it."
            )

    def _open_staged_scope(
        self, mailbox: MailboxHandle, batches: Sequence[TableBatch], *, capturing: bool
    ) -> _StagedScope:
        compute_stream: torch.cuda.Stream | None = (
            torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        )
        current_handle = 0 if compute_stream is None else int(compute_stream.cuda_stream)
        if (
            not capturing
            and compute_stream is not None
            and self._eager_stream is not None
            and self._eager_stream != current_handle
            and self._eager_done_event is not None
        ):
            with enter_device_context(self.device):
                compute_stream.wait_event(self._eager_done_event)
        buffers_by_key, temporary_vram_bytes = self._acquire_batch_buffers(
            batches, capturing=capturing
        )
        if not capturing and compute_stream is not None:
            for buffer in buffers_by_key.values():
                if buffer.stream_handle != current_handle:
                    for tensor in buffer.owned_gpu_tensors:
                        tensor.record_stream(compute_stream)
        self._add_in_flight_vram(temporary_vram_bytes)
        return _StagedScope(mailbox, compute_stream, buffers_by_key, temporary_vram_bytes, capturing)

    def _close_staged_scope(
        self,
        scope: _StagedScope,
        pipeline: MailboxPipeline,
        *,
        exception_active: bool,
    ) -> None:
        drain_failed = False
        try:
            if not pipeline.is_empty:
                stream_context = (
                    torch.cuda.stream(scope.compute_stream)
                    if scope.compute_stream is not None
                    else contextlib.nullcontext()
                )
                with torch.inference_mode(False), enter_device_context(self.device), stream_context:
                    pipeline.drain(exception_active=exception_active)
        except BaseException:
            drain_failed = True
            raise
        finally:
            try:
                if not scope.capturing and scope.compute_stream is not None:
                    with enter_device_context(self.device), with_error_suppressed(
                        exception_active or drain_failed
                    ):
                        if self._eager_done_event is None:
                            self._eager_done_event = torch.cuda.Event(enable_timing=False)
                        self._eager_done_event.record(scope.compute_stream)
                        self._eager_stream = int(scope.compute_stream.cuda_stream)
            finally:
                self._add_in_flight_vram(-scope.temporary_vram_bytes)

    def _stage_batch(
        self,
        scope: _StagedScope,
        batch: TableBatch,
        ids_int32: torch.Tensor,
        tag: int,
        *,
        is_async: bool = False,
    ) -> Callable[[], None] | None:
        buffer = scope.buffers_by_key[(batch.layout_key, batch.batch_rows)]
        return stage_table_batch(
            scope.mailbox,
            batch,
            buffer,
            ids_int32,
            tag,
            self._num_operations_cache,
            capturing=scope.capturing,
            is_async=is_async,
        )

    def _finish_batch(
        self,
        scope: _StagedScope,
        batch: TableBatch,
        ids_int32: torch.Tensor,
        tag: int,
        pipeline: MailboxPipeline,
        *,
        copy_dense_output: bool,
    ) -> torch.Tensor:
        if not pipeline.is_empty:
            with torch.inference_mode(False), enter_device_context(self.device):
                pipeline.finish_next()
        else:
            self._stage_batch(scope, batch, ids_int32, tag)
        buffer = scope.buffers_by_key[(batch.layout_key, batch.batch_rows)]
        return materialize_staged_batch(
            self.device, batch.entries[0], buffer, copy_dense_output=copy_dense_output
        )

    def _stream_rows_staged(
        self,
        targets: Sequence[TableEntry | nn.Module],
        ids: torch.Tensor,
        ids_shape: tuple[int, ...],
        num_rows: int,
        *,
        capturing: bool,
        copy_dense_output: bool,
    ) -> Iterator[torch.Tensor]:
        mailbox = require_open_mailbox(self._mailbox, "offload_tables")
        batches, batch_tags = self._resolve_batch_tags(
            mailbox, plan_table_batches(targets, num_rows, max_mailbox_entries=mailbox.max_entries)
        )
        assert batches
        scope = self._open_staged_scope(mailbox, batches, capturing=capturing)
        pipeline = mailbox.open_pipeline()
        exception_active = False
        ids_by_total: dict[int, torch.Tensor] = {}

        def _get_ids(batch: TableBatch) -> torch.Tensor:
            if (ids_int32 := ids_by_total.get(batch.total_rows)) is None:
                ids_int32 = ids_by_total[batch.total_rows] = prepare_ids_for_mailbox(
                    self.device, ids, batch.total_rows, capturing=capturing
                )
            return ids_int32

        def _enqueue(index: int) -> None:
            batch = batches[index]
            pipeline.push(
                self._stage_batch(scope, batch, _get_ids(batch), batch_tags[index], is_async=True)
            )

        try:
            if batches[0].start_position > 0:
                _enqueue(0)
            batch_index = position = 0
            while position < len(targets):
                if batch_index < len(batches) and batches[batch_index].start_position == position:
                    self._require_scope_stream(scope, "stream_rows()")
                    batch = batches[batch_index]
                    has_next = batch_index + 1 < len(batches)
                    if has_next and pipeline.can_pipeline:
                        if pipeline.is_empty:
                            _enqueue(batch_index)
                        if not pipeline.is_empty:
                            _enqueue(batch_index + 1)
                    materialized = self._finish_batch(
                        scope, batch, _get_ids(batch), batch_tags[batch_index], pipeline,
                        copy_dense_output=copy_dense_output,
                    )
                    if pipeline.is_empty and has_next:
                        _enqueue(batch_index + 1)
                    yield from iter_batch_views(
                        materialized, len(batch.entries), batch.num_rows,
                        (*ids_shape, *batch.entries[0].row_shape),
                    )
                    position += len(batch.entries)
                    batch_index += 1
                else:
                    target = targets[position]
                    assert isinstance(target, nn.Module)
                    yield evaluate_standalone_table_module(target, ids)
                    position += 1
        except BaseException:
            exception_active = True
            raise
        finally:
            self._close_staged_scope(scope, pipeline, exception_active=exception_active)

    def stream_rows(
        self,
        targets: Sequence[TableEntry | nn.Module],
        ids: torch.Tensor,
        *,
        copy_dense_output: bool = False,
    ) -> Generator[torch.Tensor]:
        if not targets:
            return
        use_mailbox, capturing, ids_shape, num_rows = self._prepare_row_call(ids, "stream_rows()")
        try:
            if num_rows == 0 or self.device.type == "meta":
                for target in targets:
                    yield (
                        torch.empty(
                            (*ids_shape, *target.row_shape), dtype=target.dtype, device=self.device
                        )
                        if isinstance(target, TableEntry)
                        else evaluate_standalone_table_module(target, ids)
                    )
                return
            if not use_mailbox:
                yield from stream_rows_cpu_fallback(self._raw, self.device, targets, ids, ids_shape)
                return
            yield from self._stream_rows_staged(
                targets, ids, ids_shape, num_rows,
                capturing=capturing, copy_dense_output=copy_dense_output,
            )
        finally:
            self._release_active()

    def lookup_rows(self, entry: TableEntry, ids: torch.Tensor) -> torch.Tensor:
        generator = self.stream_rows((entry,), ids, copy_dense_output=True)
        try:
            return next(generator)
        finally:
            generator.close()

    @contextlib.contextmanager
    def prefetch_rows(
        self, entry: TableEntry, ids: torch.Tensor
    ) -> Generator[Callable[[], torch.Tensor]]:
        """Submit a non-blocking single-table lookup and yield a one-shot `take_rows()` callable."""
        use_mailbox, capturing, ids_shape, num_rows = self._prepare_row_call(ids, "prefetch_rows()")
        output_shape = (*ids_shape, *entry.row_shape)
        if num_rows == 0 or self.device.type == "meta" or not use_mailbox:
            try:
                ready = (
                    torch.empty(output_shape, dtype=entry.dtype, device=self.device)
                    if (num_rows == 0 or self.device.type == "meta")
                    else next(
                        stream_rows_cpu_fallback(self._raw, self.device, (entry,), ids, ids_shape)
                    )
                )
            finally:
                self._release_active()
            with enter_prefetch_scope(
                lambda: ready, label="prefetch_rows()", take_label="take_rows()"
            ) as take:
                yield take
            return

        scope: _StagedScope | None = None
        pipeline: MailboxPipeline | None = None
        finalized = False

        def _finalize(exception_active: bool) -> None:
            nonlocal finalized
            if finalized:
                return
            finalized = True
            try:
                if scope is not None and pipeline is not None:
                    self._close_staged_scope(scope, pipeline, exception_active=exception_active)
            finally:
                self._release_active()

        try:
            batch = TableBatch(0, (entry,), num_rows, (entry.table_id,))
            tag = self._batch_tags.get((entry.table_id,), 0)
            mailbox = require_open_mailbox(self._mailbox, "offload_tables")
            active_pipeline = pipeline = mailbox.open_pipeline()
            active_scope = scope = self._open_staged_scope(mailbox, (batch,), capturing=capturing)
            ids_int32 = prepare_ids_for_mailbox(
                self.device, ids, entry.total_rows, capturing=capturing
            )
            active_pipeline.push(self._stage_batch(active_scope, batch, ids_int32, tag, is_async=True))
        except BaseException:
            _finalize(True)
            raise

        def _resolve() -> torch.Tensor:
            exception_active = False
            try:
                self._require_scope_stream(active_scope, "prefetch_rows() take_rows()")
                return self._finish_batch(
                    active_scope, batch, ids_int32, tag, active_pipeline, copy_dense_output=True
                ).reshape(output_shape)
            except BaseException:
                exception_active = True
                raise
            finally:
                _finalize(exception_active)

        with enter_prefetch_scope(
            _resolve, label="prefetch_rows()", take_label="take_rows()", on_finish=_finalize
        ) as take:
            yield take
