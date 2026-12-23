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
    compute_packed_field_offsets,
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
    enter_device_context,
    transfer_tensors_synchronized,
    uses_mailbox,
)
from ._table_ops import (
    TableBuffer,
    TableEntry,
    TableStats,
    allocate_table_buffer,
    build_table_entry,
    clear_pending_staged,
    evaluate_resident_weight,
    evaluate_standalone_table_module,
    launch_table_stage,
    normalize_cpu_ids_flat,
    prepare_ids_for_mailbox,
    validate_table_ids,
    yield_staged_buffer,
)
from .checkpoint import FileTensor, QuantizedWeightSpec
from .host_store import HostStore

_TABLE_MAILBOX_MAX_ENTRIES = 64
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
        self._table_tags: dict[int, int] = {}
        # At most 1 cached normal-allocator ping-pong pair per layout (<=4 MiB/pair); reused on
        # steady-state eager decode and promoted into `_captured_pairs` on warmup -> capture.
        self._eager_pairs: dict[tuple[object, ...], tuple[int, TableBuffer, TableBuffer]] = {}
        self._in_flight_vram_bytes = 0
        # Captured ping-pong pairs + un-warmed graph-private buffers (cleared on _close_mailbox).
        self._captured_pairs: dict[
            tuple[tuple[object, ...], int], tuple[TableBuffer, TableBuffer]
        ] = {}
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
            total += self._in_flight_vram_bytes
            for _, first, second in self._eager_pairs.values():
                total += first.vram_bytes + second.vram_bytes
            for first, second in self._captured_pairs.values():
                total += first.vram_bytes + second.vram_bytes
            total += sum(buffer.vram_bytes for buffer in self._graph_private_buffers)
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

    @staticmethod
    def _get_entry_field_row_bytes(entry: TableEntry) -> list[int]:
        return (
            [field.row_bytes for field in entry.quantized.fields]
            if entry.quantized is not None
            else [entry.row_bytes]
        )

    def _open_mailbox(self, offloaded: Sequence[TableEntry]) -> None:
        if (
            not offloaded
            or not uses_mailbox(self.store, self.device)
            or (self._mailbox is not None and self._mailbox.is_open)
        ):
            return
        max_slabs = max(len(self._get_entry_field_row_bytes(entry)) for entry in offloaded)
        max_slab_bytes = [0] * max_slabs
        for entry in offloaded:
            for slab_index, row_bytes in enumerate(self._get_entry_field_row_bytes(entry)):
                max_slab_bytes[slab_index] = max(max_slab_bytes[slab_index], align_up(row_bytes, 16))
        self._streams.prepare_cuda()
        mailbox = MailboxHandle(
            self.store,
            self.device,
            num_slots=2,
            max_entries=_TABLE_MAILBOX_MAX_ENTRIES,
            max_slabs=max_slabs,
            max_slab_bytes=max_slab_bytes,
            max_bounce_entries=_TABLE_MAILBOX_MAX_ENTRIES,
            enable_evict=False,
            guard=self._guard,
        )
        tags: dict[int, int] = {}
        try:
            if mailbox.stager is not None:
                for entry in offloaded:
                    tags[entry.table_id] = mailbox.stager.register_row_table(
                        self._raw,
                        entry.table_id,
                        self._get_entry_field_row_bytes(entry),
                        (self._raw, self._guard),
                    )
        except BaseException:
            with contextlib.suppress(BaseException):
                mailbox.close()
            raise
        self._mailbox = mailbox
        self._table_tags = tags

    def _has_gpu_state(self) -> bool:
        with self._lock:
            has_buffers = bool(
                self._eager_pairs or self._captured_pairs or self._graph_private_buffers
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
            self._table_tags.clear()
            with self._lock:
                self._captured_pairs.clear()
                self._graph_private_buffers.clear()

    def _clear_idle_staging(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        with self._lock:
            self._eager_pairs.clear()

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

    def _acquire_layout_pairs(
        self,
        targets: Sequence[TableEntry | nn.Module],
        offloaded_positions: Sequence[int],
        num_rows: int,
        *,
        capturing: bool,
    ) -> tuple[dict[tuple[object, ...], tuple[TableBuffer, ...]], int]:
        """Acquire ping-pong GPU buffers per distinct layout for both eager and captured calls."""
        num_by_layout: dict[tuple[object, ...], int] = {}
        first_entry: dict[tuple[object, ...], TableEntry] = {}
        for position in offloaded_positions:
            entry = targets[position]
            assert isinstance(entry, TableEntry)
            num_by_layout[entry.layout_key] = num_by_layout.get(entry.layout_key, 0) + 1
            first_entry.setdefault(entry.layout_key, entry)

        pairs: dict[tuple[object, ...], tuple[TableBuffer, ...]] = {}
        temporary_vram_bytes = 0
        for key, entry in first_entry.items():
            if capturing:
                capture_key = (key, num_rows)
                with self._lock:
                    captured_pair = self._captured_pairs.get(capture_key)
                    if captured_pair is not None:
                        pairs[key] = captured_pair
                        continue
                    eager_hit = self._eager_pairs.get(key)
                    if eager_hit is not None and eager_hit[0] == num_rows:
                        self._eager_pairs.pop(key)
                        captured_pair = (eager_hit[1], eager_hit[2])
                        self._captured_pairs[capture_key] = captured_pair
                        pairs[key] = captured_pair
                        continue
                # Un-warmed shape captured directly: isolate graph-private buffers to this capture.
                private_pair = (
                    allocate_table_buffer(self.device, entry, num_rows),
                    allocate_table_buffer(self.device, entry, num_rows),
                )
                with self._lock:
                    self._graph_private_buffers.extend(private_pair)
                pairs[key] = private_pair
                continue

            with self._lock:
                eager_hit = self._eager_pairs.get(key)
                if eager_hit is not None and eager_hit[0] == num_rows:
                    pairs[key] = (eager_hit[1], eager_hit[2])
                    continue

            first = allocate_table_buffer(self.device, entry, num_rows)
            if num_by_layout[key] > 1 or first.vram_bytes * 2 <= _MAX_EAGER_PAIR_BYTES:
                second = allocate_table_buffer(self.device, entry, num_rows)
                pair_bytes = first.vram_bytes + second.vram_bytes
                if pair_bytes <= _MAX_EAGER_PAIR_BYTES:
                    with self._lock:
                        # Replaced pairs already have `record_stream` on copy + compute streams,
                        # so PyTorch's caching allocator defers freeing them safely across streams.
                        self._eager_pairs[key] = (num_rows, first, second)
                else:
                    temporary_vram_bytes += pair_bytes
                pairs[key] = (first, second)
            else:
                temporary_vram_bytes += first.vram_bytes
                pairs[key] = (first,)
        return pairs, temporary_vram_bytes

    # --- Unified Execution: Eager 1-Ahead + Monolithic CUDA/HIP Graph -------

    def _evaluate_non_offloaded(
        self, target: TableEntry | nn.Module, ids: torch.Tensor
    ) -> torch.Tensor:
        with enter_device_context(self.device):
            if isinstance(target, TableEntry):
                assert target.resident_tensor is not None
                return evaluate_resident_weight(target.resident_tensor, ids)
            return evaluate_standalone_table_module(target, ids)

    def _stream_rows_cpu_fallback(
        self,
        targets: Sequence[TableEntry | nn.Module],
        ids: torch.Tensor,
        ids_shape: tuple[int, ...],
    ) -> Iterator[torch.Tensor]:
        """Pure-CPU fallback when `device='cpu'` is paired with a real CUDA/ROCm `HostStore`."""
        ids_cpu = normalize_cpu_ids_flat(ids)
        num_rows = int(ids_cpu.numel())
        for target in targets:
            if not (isinstance(target, TableEntry) and target.table_id >= self._num_resident):
                yield self._evaluate_non_offloaded(target, ids)
                continue
            buffer = allocate_table_buffer(self.device, target, num_rows)
            buffer.backing.zero_()
            offsets = (
                compute_packed_field_offsets(
                    [field.row_bytes for field in target.quantized.fields], num_rows
                )[0]
                if target.quantized is not None
                else (0,)
            )
            self._raw.gather_packed_i64(
                target.table_id,
                int(ids_cpu.data_ptr()),
                num_rows,
                int(buffer.backing.data_ptr()),
                int(buffer.backing.nbytes),
                list(offsets),
            )
            base = buffer.wrapped.dequantize() if target.quantized is not None else buffer.wrapped
            yield base.reshape((*ids_shape, *target.row_shape))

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
        pairs, temporary_vram_bytes = self._acquire_layout_pairs(
            targets, offloaded_positions, num_rows, capturing=capturing
        )
        compute_stream: torch.cuda.Stream | None = None
        exception_active = False
        staged_by_position: dict[int, TableBuffer] = {}
        ids_by_total: dict[int, torch.Tensor] = {}
        self._add_in_flight_vram(temporary_vram_bytes)
        try:
            first_entry = targets[offloaded_positions[0]]
            assert isinstance(first_entry, TableEntry)
            compute_stream, first_ids_int32 = prepare_ids_for_mailbox(
                self.device,
                self._streams,
                ids,
                int(first_entry.logical_shape[0]),
                capturing=capturing,
            )
            ids_by_total[int(first_entry.logical_shape[0])] = first_ids_int32
            cursors, used_in_scope = dict.fromkeys(pairs, 0), set[int]()

            def _stage_position(position: int) -> None:
                entry = targets[position]
                assert isinstance(entry, TableEntry)
                total_rows = int(entry.logical_shape[0])
                ids_int32 = ids_by_total.get(total_rows)
                if ids_int32 is None:
                    _, ids_int32 = prepare_ids_for_mailbox(
                        self.device, self._streams, ids, total_rows, capturing=capturing
                    )
                    ids_by_total[total_rows] = ids_int32
                pair, cursor = pairs[entry.layout_key], cursors[entry.layout_key]
                buffer = pair[cursor % len(pair)]
                cursors[entry.layout_key] = cursor + 1
                launch_table_stage(
                    self.device,
                    mailbox,
                    self._streams,
                    buffer,
                    ids_int32,
                    num_rows,
                    self._table_tags.get(entry.table_id, 0),
                    capturing=capturing,
                    wait_reader=(id(buffer) in used_in_scope) if capturing else buffer.has_reader,
                )
                staged_by_position[position] = buffer

            # Pipeline 1-ahead: launch only the first offloaded table up front so at most 2 buffers
            # (current + next) are ever in flight simultaneously.
            _stage_position(offloaded_positions[0])
            offloaded_index = 1
            for position, target in enumerate(targets):
                if not (isinstance(target, TableEntry) and target.table_id >= self._num_resident):
                    yield self._evaluate_non_offloaded(target, ids)
                    continue
                if offloaded_index < len(offloaded_positions):
                    _stage_position(offloaded_positions[offloaded_index])
                    offloaded_index += 1
                yield from yield_staged_buffer(
                    self.device,
                    target,
                    staged_by_position.pop(position),
                    ids_shape,
                    compute_stream,
                    used_in_scope,
                    capturing=capturing,
                    copy_dense_output=copy_dense_output,
                )
        except BaseException:
            exception_active = True
            raise
        finally:
            try:
                clear_pending_staged(self.device, staged_by_position, compute_stream, exception_active=exception_active)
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
        if self.device.type != "meta" and ids.device.type not in ("cpu", self.device.type):
            raise ValueError(
                f"ids device {ids.device} is incompatible with ModelLoader device {self.device}."
            )
        if ids.device.type == "cuda" and self.device.type == "cuda" and ids.device != self.device:
            raise ValueError(
                f"ids device {ids.device} does not match ModelLoader device {self.device}."
            )

        use_mailbox = uses_mailbox(self.store, self.device)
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
                        else self._evaluate_non_offloaded(target, ids)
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
                    yield self._evaluate_non_offloaded(target, ids)
                return

            if not use_mailbox:
                yield from self._stream_rows_cpu_fallback(targets, ids, ids_shape)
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
