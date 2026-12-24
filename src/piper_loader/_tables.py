"""Internal unified table loader (`TableLoader`) over pure Rust `RowStore` and `HostMailbox`."""

from __future__ import annotations

import contextlib
import sys
import threading
from collections.abc import Callable, Generator, Iterator, Sequence
from types import MappingProxyType

import torch
from torch import nn

from . import _core
from ._packing import (
    ParameterTarget,
    align_up,
    require_nonnegative_int,
    run_best_effort,
    set_targets,
)
from ._quantized import (
    allocate_quantized_buffers,
    compute_tensor_storage_bytes,
    register_quantized,
)
from ._staging import (
    EntryGuard,
    MailboxHandle,
    StreamPair,
    can_use_mailbox,
    enter_device_context,
    transfer_tensors_synchronized,
)
from ._table_ops import (
    TableBatch,
    TableBuffer,
    TableEntry,
    TableStats,
    allocate_table_buffer,
    build_table_entry,
    clear_pending_staged,
    compute_table_mailbox_entries,
    evaluate_non_offloaded,
    evaluate_standalone_table_module,
    plan_table_batches,
    prepare_ids_for_mailbox,
    stage_table_batch,
    stream_rows_cpu_fallback,
    validate_table_ids,
    yield_staged_batch,
)
from .checkpoint import FileTensor, QuantizedWeightSpec
from .host_store import HostStore

_MAX_GROUP_TAGS = 64
_MAX_EAGER_PAIR_BYTES = 4 * 1024 * 1024

__all__ = [
    "TableEntry",
    "TableLoader",
    "TableStats",
    "evaluate_standalone_table_module",
    "validate_table_ids",
]


class TableLoader:
    """Unified multi-table loader for `ModelLoader(offload_tables=...)`.

    Combines one pure-CPU/NVMe Rust `RowStore` (deduplicated shard FDs, `AsyncPageReader`,
    unified per-`row_bytes` `S3FifoRowCache`) with ONE unified `HostMailbox` ping-pong engine
    serving both eager 1-ahead prefetch and monolithic CUDA/HIP Graph capture.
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
            entry, raw_fields = build_table_entry(table_index, module, full_name, targets, placeholder, source)
            self._entries.append(entry)
            self._by_module_id[id(module)] = entry
            self._parameter_names.add(full_name)
            raw_tables.append(raw_fields)

        effective_cache_bytes = 0 if device.type == "meta" else cache_bytes
        self._raw = _core.RowStore(raw_tables, direct_io=direct_io, max_cache_bytes=effective_cache_bytes)

        self._lock = threading.Lock()
        self._loaded = False
        self._closed = False
        self._num_resident = 0
        self._active_depth = 0

        self._streams = StreamPair(device)
        self._mailbox: MailboxHandle | None = None
        self._batch_tags: dict[tuple[int, ...], int] = {}
        # At most 1 cached eager buffer set per layout (<=4 MiB/layout); reused on steady-state
        # eager decode/prefill and promoted into `_captured_buffers` on warmup -> capture.
        self._eager_buffers: dict[tuple[object, ...], dict[int, tuple[TableBuffer, ...]]] = {}
        self._in_flight_vram_bytes = 0
        # Captured buffers + un-warmed graph-private buffers (cleared on _close_mailbox).
        self._captured_buffers: dict[tuple[tuple[object, ...], int], tuple[TableBuffer, ...]] = {}
        self._graph_private_buffers: list[TableBuffer] = []

    # --- Sizing & status properties -----------------------------------------

    @property
    def parameter_names(self) -> frozenset[str]:
        return frozenset(self._parameter_names)

    @property
    def num_tables(self) -> int:
        return len(self._entries)

    @property
    def num_resident_tables(self) -> int:
        return self._num_resident if self._loaded else 0

    @property
    def num_streamed_tables(self) -> int:
        return (len(self._entries) - self._num_resident) if self._loaded else 0

    @property
    def is_offloaded(self) -> bool:
        return self._loaded and self._num_resident < len(self._entries)

    @property
    def has_active_stream(self) -> bool:
        with self._lock:
            return self._active_depth > 0

    @property
    def active_stream_label(self) -> str:
        return "stream_rows()"

    @property
    def full_vram_bytes(self) -> int:
        return sum(entry.full_vram_bytes for entry in self._entries)

    @property
    def min_vram_bytes(self) -> int:
        return sum(entry.shared_vram_bytes for entry in self._entries)

    def plan_num_resident(self, available_bytes: int) -> int:
        if available_bytes >= self.full_vram_bytes:
            return len(self._entries)
        base_shared = self.min_vram_bytes
        if available_bytes < base_shared:
            return 0
        used = base_shared
        num_resident = 0
        for entry in self._entries:
            delta = entry.full_vram_bytes - entry.shared_vram_bytes
            if used + delta > available_bytes:
                break
            used += delta
            num_resident += 1
        return num_resident

    def compute_vram_bytes(self, num_resident: int) -> int:
        return sum(
            entry.full_vram_bytes if index < num_resident else entry.shared_vram_bytes
            for index, entry in enumerate(self._entries)
        )

    @property
    def vram_bytes(self) -> int:
        if not self._loaded or self.device.type == "meta":
            return 0
        total = 0
        for index, entry in enumerate(self._entries):
            if index < self._num_resident and entry.resident_tensor is not None:
                total += compute_tensor_storage_bytes(entry.resident_tensor)
            elif entry.shared_device is not None:
                total += sum(int(value.nbytes) for value in entry.shared_device.values())
        with self._lock:
            total += (
                self._in_flight_vram_bytes
                + sum(
                    buffer.vram_bytes
                    for by_rows in self._eager_buffers.values()
                    for buffers in by_rows.values()
                    for buffer in buffers
                )
                + sum(buffer.vram_bytes for buffers in self._captured_buffers.values() for buffer in buffers)
                + sum(buffer.vram_bytes for buffer in self._graph_private_buffers)
            )
        return total

    @property
    def stats(self) -> TableStats:
        raw = self._raw.stats
        return TableStats(
            num_tables=raw["num_tables"],
            num_resident_tables=self.num_resident_tables,
            num_streamed_tables=self.num_streamed_tables,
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

    # --- Resident / Offload Load, Resize, Unload, Close ---------------------

    def _require_resident_registered(self, entry: TableEntry) -> None:
        if isinstance(entry.source, QuantizedWeightSpec):
            if entry.resident_registered is None:
                registered = register_quantized(self.store, entry.source)
                entry.resident_registered = registered
                if registered.owned_memory_entry_ids:
                    self._guard.track_entries(registered.owned_memory_entry_ids)
        elif entry.resident_entry_id is None:
            entry.resident_entry_id = self.store._register_cached_file(entry.source)

    def _restore_entry_meta(self, entry: TableEntry) -> None:
        entry.resident_tensor = None
        with torch.inference_mode(False):
            set_targets(
                entry.targets,
                torch.empty(entry.placeholder_shape, dtype=entry.placeholder_dtype, device="meta"),
            )

    def _allocate_resident_target(
        self, entry: TableEntry, entry_ids: list[int], buffers: list[torch.Tensor]
    ) -> torch.Tensor:
        self._require_resident_registered(entry)
        if entry.resident_registered is not None:
            raw_buffers, active = allocate_quantized_buffers(entry.resident_registered, self.device)
            for name, entry_id in zip(
                entry.resident_registered.slot_names, entry.resident_registered.slot_entry_ids, strict=True
            ):
                entry_ids.append(entry_id)
                buffers.append(raw_buffers[name])
            return active
        assert entry.resident_entry_id is not None
        buffer = torch.empty(entry.logical_shape, dtype=entry.dtype, device=self.device)
        entry_ids.append(entry.resident_entry_id)
        buffers.append(buffer)
        return buffer

    def _load_resident_entries(self, entries: Sequence[TableEntry]) -> None:
        if not entries:
            return
        with torch.inference_mode(False), enter_device_context(self.device):
            if self.device.type == "meta":
                for entry in entries:
                    value: torch.Tensor = (
                        entry.source.to_meta()
                        if isinstance(entry.source, QuantizedWeightSpec)
                        else torch.empty(entry.logical_shape, dtype=entry.dtype, device="meta")
                    )
                    entry.resident_tensor = value
                    set_targets(entry.targets, value)
                return

            entry_ids: list[int] = []
            buffers: list[torch.Tensor] = []
            allocated = [(entry, self._allocate_resident_target(entry, entry_ids, buffers)) for entry in entries]
            transfer_tensors_synchronized(
                self.store,
                entry_ids,
                buffers,
                device=self.device,
                stream=self._streams.get_compute_handle(),
                guard=self._guard,
            )
            if entry_ids:
                self.store._cool_entries(entry_ids)
            for entry, tensor in allocated:
                entry.resident_tensor = tensor
                set_targets(entry.targets, tensor)

    def _initialize_offloaded_shared_device(self, entries: Sequence[TableEntry]) -> None:
        need_synchronize = False
        with torch.inference_mode(False), enter_device_context(self.device):
            for entry in entries:
                if entry.quantized is None or not entry.quantized.shared_cpu:
                    entry.shared_device = MappingProxyType({})
                    continue
                if entry.shared_device is not None and len(entry.shared_device) == len(
                    entry.quantized.shared_cpu
                ):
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
                    need_synchronize = need_synchronize or (self.device.type == "cuda" and bool(shared_device))
                entry.shared_device = MappingProxyType(shared_device)
            if need_synchronize and torch.cuda.is_available():
                torch.cuda.current_stream(self.device).synchronize()

    def _open_mailbox(self, offloaded: Sequence[TableEntry]) -> None:
        if (
            not offloaded
            or not can_use_mailbox(self.store, self.device)
            or (self._mailbox is not None and self._mailbox.is_open)
        ):
            return
        max_slabs = max(len(entry.field_row_bytes) for entry in offloaded)
        max_slab_bytes = [0] * max_slabs
        for entry in offloaded:
            for slab_index, row_bytes in enumerate(entry.field_row_bytes):
                max_slab_bytes[slab_index] = max(max_slab_bytes[slab_index], align_up(row_bytes, 16))
        self._streams.prepare_cuda()
        mailbox = MailboxHandle(
            self.store,
            self.device,
            num_slots=2,
            max_entries=compute_table_mailbox_entries(max_slab_bytes),
            max_slabs=max_slabs,
            max_slab_bytes=max_slab_bytes,
            enable_evict=False,
            guard=self._guard,
        )
        tags: dict[tuple[int, ...], int] = {}
        try:
            if mailbox.stager is not None:
                for entry in offloaded:
                    tags[(entry.table_id,)] = mailbox.stager.register_row_table(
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
            or self._num_resident != 0
            or has_buffers
            or any(
                entry.resident_tensor is not None or entry.shared_device is not None
                for entry in self._entries
            )
        )

    def _close_mailbox(self) -> None:
        mailbox = self._mailbox
        self._mailbox = None
        try:
            if mailbox is not None:
                mailbox.close()
        finally:
            self._batch_tags.clear()
            with self._lock:
                self._captured_buffers.clear()
                self._graph_private_buffers.clear()

    def _clear_idle_staging(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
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

    def load(self, num_resident: int) -> None:
        resident = self._entries[:num_resident]
        offloaded = self._entries[num_resident:]
        for entry in offloaded:
            self._restore_entry_meta(entry)
        self._load_resident_entries(resident)
        self._initialize_offloaded_shared_device(offloaded)
        self._open_mailbox(offloaded)
        self._num_resident = num_resident
        self._loaded = True

    def resize(self, new_num_resident: int) -> None:
        old_num_resident = self._num_resident
        if new_num_resident == old_num_resident:
            return
        run_best_effort((self._close_mailbox, self._clear_idle_staging))
        if new_num_resident < old_num_resident:
            for entry in self._entries[new_num_resident:old_num_resident]:
                self._restore_entry_meta(entry)
            self._initialize_offloaded_shared_device(self._entries[new_num_resident:])
        else:
            for entry in self._entries[old_num_resident:new_num_resident]:
                entry.shared_device = None
            self._load_resident_entries(self._entries[old_num_resident:new_num_resident])
        offloaded = self._entries[new_num_resident:]
        if not offloaded and not self._closed:
            self._raw.clear_idle()
        self._open_mailbox(offloaded)
        self._num_resident = new_num_resident

    def _collect_resident_entry_ids(self) -> list[int]:
        entry_ids: list[int] = []
        for entry in self._entries:
            if entry.resident_entry_id is not None:
                entry_ids.append(entry.resident_entry_id)
            if entry.resident_registered is not None:
                entry_ids.extend(entry.resident_registered.slot_entry_ids)
        return entry_ids

    def unload(self) -> None:
        if not self._has_gpu_state():
            if not self._closed:
                self._raw.clear_idle()
            return

        def _reset_entries() -> None:
            for entry in self._entries:
                self._restore_entry_meta(entry)
                entry.shared_device = None
            self._num_resident = 0
            self._loaded = False
            if self.device.type != "meta":
                self.store._cool_entries(self._collect_resident_entry_ids())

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
                    tag = mailbox.stager.register_row_table(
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
        self, key: tuple[tuple[object, ...], int], entry: TableEntry, needed: int
    ) -> tuple[TableBuffer, ...]:
        layout_key, batch_rows = key
        with self._lock:
            captured = self._captured_buffers.get(key)
            if captured is not None and len(captured) >= needed:
                return captured
            eager_map = self._eager_buffers.get(layout_key)
            eager_hit = None if eager_map is None else eager_map.get(batch_rows)
            if eager_hit is not None and len(eager_hit) >= needed:
                assert eager_map is not None
                eager_map.pop(batch_rows)
                if not eager_map:
                    self._eager_buffers.pop(layout_key, None)
                if captured is not None:
                    self._graph_private_buffers.extend(captured)
                self._captured_buffers[key] = eager_hit
                return eager_hit
        # Un-warmed shape captured directly: isolate graph-private buffers to this capture.
        private_buffers = tuple(
            allocate_table_buffer(self.device, entry, batch_rows) for _ in range(needed)
        )
        with self._lock:
            self._graph_private_buffers.extend(private_buffers)
        return private_buffers

    def _acquire_batch_buffers(
        self, batches: Sequence[TableBatch], *, capturing: bool
    ) -> tuple[dict[tuple[tuple[object, ...], int], tuple[TableBuffer, ...]], int]:
        """Acquire staging buffers (1 per unique batch shape, or 2 ping-pong when repeated)."""
        by_layout: dict[tuple[object, ...], dict[int, tuple[TableEntry, int]]] = {}
        for batch in batches:
            rows_map = by_layout.setdefault(batch.layout_key, {})
            previous = rows_map.get(batch.batch_rows)
            rows_map[batch.batch_rows] = (
                batch.entries[0],
                1 if previous is None else min(2, previous[1] + 1),
            )

        acquired: dict[tuple[tuple[object, ...], int], tuple[TableBuffer, ...]] = {}
        temporary_vram_bytes = 0
        for layout_key, rows_map in by_layout.items():
            if capturing:
                for batch_rows, (lead_entry, needed) in rows_map.items():
                    key = (layout_key, batch_rows)
                    acquired[key] = self._acquire_captured_key(key, lead_entry, needed)
                continue
            with self._lock:
                eager_map = self._eager_buffers.get(layout_key)
                if eager_map is not None and all(
                    (hit := eager_map.get(batch_rows)) is not None and len(hit) >= needed
                    for batch_rows, (_, needed) in rows_map.items()
                ):
                    for batch_rows in rows_map:
                        acquired[(layout_key, batch_rows)] = eager_map[batch_rows]
                    continue

            layout_buffers: dict[int, tuple[TableBuffer, ...]] = {}
            layout_bytes = 0
            for batch_rows, (lead_entry, needed) in rows_map.items():
                allocated = tuple(
                    allocate_table_buffer(
                        self.device, lead_entry, batch_rows, record_stream_event=True
                    )
                    for _ in range(needed)
                )
                layout_buffers[batch_rows] = allocated
                layout_bytes += sum(buffer.vram_bytes for buffer in allocated)
                acquired[(layout_key, batch_rows)] = allocated
            if layout_bytes <= _MAX_EAGER_PAIR_BYTES:
                with self._lock:
                    self._eager_buffers[layout_key] = layout_buffers
            else:
                temporary_vram_bytes += layout_bytes
        return acquired, temporary_vram_bytes

    # --- Unified Execution: Eager 1-Ahead + Monolithic CUDA/HIP Graph -------

    def _add_in_flight_vram(self, delta: int) -> None:
        if delta:
            with self._lock:
                self._in_flight_vram_bytes += delta

    def _stream_rows_staged(
        self,
        targets: Sequence[TableEntry | nn.Module],
        ids: torch.Tensor,
        offloaded_positions: Sequence[int],
        *,
        capturing: bool,
        copy_dense_output: bool,
    ) -> Iterator[torch.Tensor]:
        mailbox = self._mailbox
        if mailbox is None or not mailbox.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded offload_tables.")
        mailbox.validate_status()

        ids_shape, num_rows = tuple(int(dim) for dim in ids.shape), int(ids.numel())
        batches, batch_tags = self._resolve_batch_tags(
            mailbox,
            plan_table_batches(
                targets, offloaded_positions, num_rows, max_mailbox_entries=mailbox.max_entries
            ),
        )
        buffers_by_key, temporary_vram_bytes = self._acquire_batch_buffers(
            batches, capturing=capturing
        )
        compute_stream: torch.cuda.Stream | None = (
            torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        )
        exception_active = False
        staged_by_batch: dict[int, TableBuffer] = {}
        ids_by_total: dict[int, torch.Tensor] = {}
        num_operations_by_rows: dict[int, torch.Tensor] = {}
        cursors, used_in_scope = dict.fromkeys(buffers_by_key, 0), set[int]()
        self._add_in_flight_vram(temporary_vram_bytes)
        try:
            def _stage_batch(batch_index: int) -> None:
                batch = batches[batch_index]
                ids_int32 = ids_by_total.get(batch.total_rows)
                if ids_int32 is None:
                    ids_int32 = prepare_ids_for_mailbox(
                        self.device, self._streams, ids, batch.total_rows, capturing=capturing
                    )
                    ids_by_total[batch.total_rows] = ids_int32
                key = (batch.layout_key, batch.batch_rows)
                pool, cursor = buffers_by_key[key], cursors[key]
                buffer = pool[cursor % len(pool)]
                cursors[key] = cursor + 1
                staged_by_batch[batch_index] = buffer
                stage_table_batch(
                    mailbox,
                    self._streams,
                    batch,
                    buffer,
                    ids_int32,
                    batch_tags[batch_index],
                    num_operations_by_rows,
                    capturing=capturing,
                    wait_reader=(id(buffer) in used_in_scope) if capturing else buffer.has_reader,
                )

            # Pipeline 1-ahead across table batches: stage batch 0 (layer 0 solo) up front,
            # then prefetch batch k+1 while compute consumes batch k.
            _stage_batch(0)
            batch_index = position = 0
            while position < len(targets):
                if batch_index < len(batches) and batches[batch_index].start_position == position:
                    batch = batches[batch_index]
                    if batch_index + 1 < len(batches):
                        _stage_batch(batch_index + 1)
                    yield from yield_staged_batch(
                        self.device,
                        batch,
                        staged_by_batch.pop(batch_index),
                        ids_shape,
                        compute_stream,
                        used_in_scope,
                        capturing=capturing,
                        copy_dense_output=copy_dense_output,
                    )
                    position += len(batch.entries)
                    batch_index += 1
                else:
                    yield evaluate_non_offloaded(self.device, targets[position], ids)
                    position += 1
        except BaseException:
            exception_active = True
            raise
        finally:
            try:
                clear_pending_staged(
                    self.device, staged_by_batch, compute_stream, exception_active=exception_active
                )
            finally:
                self._add_in_flight_vram(-temporary_vram_bytes)

    def stream_rows(
        self,
        targets: Sequence[TableEntry | nn.Module],
        ids: torch.Tensor,
        *,
        copy_dense_output: bool = False,
    ) -> Generator[torch.Tensor]:
        if not targets:
            return
        if self.device.type != "meta" and (
            ids.device.type not in ("cpu", self.device.type)
            or (ids.device.type == "cuda" and ids.device != self.device)
        ):
            raise ValueError(
                f"ids device {ids.device} is incompatible with ModelLoader device {self.device}."
            )

        use_mailbox = can_use_mailbox(self.store, self.device)
        with enter_device_context(self.device):
            capturing = use_mailbox and self.store.runtime.is_stream_capturing(
                self._streams.get_compute_handle()
            )
        with self._lock:
            if self._active_depth > 0:
                raise RuntimeError(
                    "Nested stream_rows()/lookup_rows() calls on the same ModelLoader are not supported."
                )
            self._active_depth += 1
        try:
            ids_shape = tuple(int(dim) for dim in ids.shape)
            num_rows = int(ids.numel())
            if num_rows == 0 or self.device.type == "meta":
                for target in targets:
                    yield (
                        torch.empty(
                            (*ids_shape, *target.row_shape), dtype=target.dtype, device=self.device
                        )
                        if isinstance(target, TableEntry)
                        else evaluate_non_offloaded(self.device, target, ids)
                    )
                return

            if capturing and ids.device != self.device:
                raise ValueError(
                    f"CUDA/HIP Graph capture of stream_rows requires ids on {self.device}; "
                    f"got {ids.device}."
                )
            offloaded_positions = [
                index
                for index, target in enumerate(targets)
                if isinstance(target, TableEntry) and target.table_id >= self._num_resident
            ]
            if not offloaded_positions:
                for target in targets:
                    yield evaluate_non_offloaded(self.device, target, ids)
                return

            if not use_mailbox:
                yield from stream_rows_cpu_fallback(
                    self._raw, self.device, self._num_resident, targets, ids, ids_shape
                )
                return

            yield from self._stream_rows_staged(
                targets,
                ids,
                offloaded_positions,
                capturing=capturing,
                copy_dense_output=copy_dense_output,
            )
        finally:
            with self._lock:
                self._active_depth -= 1

    def lookup_rows(self, entry: TableEntry, ids: torch.Tensor) -> torch.Tensor:
        generator = self.stream_rows((entry,), ids, copy_dense_output=True)
        try:
            return next(generator)
        finally:
            generator.close()
