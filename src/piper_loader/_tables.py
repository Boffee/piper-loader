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
    ParamTarget,
    align_up,
    packed_field_offsets,
    require_nonneg_int,
    run_best_effort,
    set_targets,
)
from ._quantized import (
    allocate_quantized_buffers,
    register_quantized,
    tensor_storage_bytes,
)
from ._staging import (
    EntryGuard,
    MailboxHandle,
    StreamPair,
    device_ctx,
    transfer_tensors_sync,
    uses_mailbox,
)
from ._table_ops import (
    TableBuffer,
    TableEntry,
    TableStats,
    alloc_table_buffer,
    build_table_entry,
    cleanup_pending_staged,
    eval_resident_weight,
    eval_standalone_table_module,
    launch_table_stage,
    normalize_cpu_ids_flat,
    prepare_ids_for_mailbox,
    validate_table_ids,
    yield_staged_buffer,
)
from .checkpoint import FileTensor, QuantizedWeightSpec
from .host_store import HostStore

_TABLE_MAILBOX_MAX_ITEMS = 64
_MAX_EAGER_PAIR_BYTES = 4 * 1024 * 1024

__all__ = [
    "TableEntry",
    "TableLoader",
    "TableStats",
    "eval_standalone_table_module",
    "validate_table_ids",
]


class TableLoader:
    """Unified multi-table loader for `ModelLoader(offload_tables=...)`.

    Combines one pure-CPU/NVMe Rust `RowStore` (deduped shard FDs, `AsyncPageReader`, unified
    per-`row_bytes` `S3FifoRowCache`) with ONE unified `HostMailbox` ping-pong engine
    serving both eager 1-ahead prefetch and monolithic CUDA/HIP Graph capture.
    """

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        entries_spec: Sequence[
            tuple[nn.Module, str, tuple[ParamTarget, ...], torch.Tensor, FileTensor | QuantizedWeightSpec]
        ],
        *,
        max_table_cache_bytes: int = 0,
        direct_io: bool = True,
        guard: EntryGuard,
    ) -> None:
        cb = require_nonneg_int(max_table_cache_bytes, "max_table_cache_bytes")
        if cb > sys.maxsize:
            raise ValueError("max_table_cache_bytes exceeds isize::MAX")
        self.store = store
        self.device = device
        self._guard = guard

        self._entries: list[TableEntry] = []
        self._by_mod_id: dict[int, TableEntry] = {}
        self._param_names: set[str] = set()
        raw_tables: list[list[_core.FileTensor]] = []
        for t_idx, (mod, full_name, targets, placeholder, src) in enumerate(entries_spec):
            entry, raw_fields = build_table_entry(t_idx, mod, full_name, targets, placeholder, src)
            self._entries.append(entry)
            self._by_mod_id[id(mod)] = entry
            self._param_names.add(full_name)
            raw_tables.append(raw_fields)

        eff_cache_bytes = 0 if device.type == "meta" else cb
        self._raw = _core.RowStore(raw_tables, direct_io=direct_io, max_cache_bytes=eff_cache_bytes)

        self._lock = threading.Lock()
        self._loaded = False
        self._closed = False
        self._num_resident = 0
        self._active_depth = 0

        self._streams = StreamPair(device)
        self._mb: MailboxHandle | None = None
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
    def param_names(self) -> frozenset[str]:
        return frozenset(self._param_names)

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
        return sum(e.full_vram_bytes for e in self._entries)

    @property
    def min_vram_bytes(self) -> int:
        return sum(e.shared_vram_bytes for e in self._entries)

    def plan_num_resident(self, available_bytes: int) -> int:
        if available_bytes >= self.full_vram_bytes:
            return len(self._entries)
        base_shared = self.min_vram_bytes
        if available_bytes < base_shared:
            return 0
        used = base_shared
        count = 0
        for e in self._entries:
            delta = e.full_vram_bytes - e.shared_vram_bytes
            if used + delta > available_bytes:
                break
            used += delta
            count += 1
        return count

    def vram_bytes_for(self, num_resident: int) -> int:
        return sum(
            e.full_vram_bytes if i < num_resident else e.shared_vram_bytes
            for i, e in enumerate(self._entries)
        )

    @property
    def vram_bytes(self) -> int:
        if not self._loaded or self.device.type == "meta":
            return 0
        total = 0
        for i, e in enumerate(self._entries):
            if i < self._num_resident and e.resident_tensor is not None:
                total += tensor_storage_bytes(e.resident_tensor)
            elif e.shared_dev is not None:
                total += sum(int(v.nbytes) for v in e.shared_dev.values())
        with self._lock:
            total += self._in_flight_vram_bytes
            for _, b0, b1 in self._eager_pairs.values():
                total += b0.vram_bytes + b1.vram_bytes
            for b0, b1 in self._captured_pairs.values():
                total += b0.vram_bytes + b1.vram_bytes
            total += sum(b.vram_bytes for b in self._graph_private_buffers)
        return total

    @property
    def stats(self) -> TableStats:
        raw = self._raw.stats()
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
            io_ops=raw["io_ops"],
            deduped_rows=raw["deduped_rows"],
        )

    def get_entry(self, module: nn.Module) -> TableEntry | None:
        return self._by_mod_id.get(id(module))

    # --- Resident / Offload Load, Resize, Unload, Close ---------------------

    def _ensure_resident_registered(self, entry: TableEntry) -> None:
        if isinstance(entry.src, QuantizedWeightSpec):
            if entry.resident_reg is None:
                reg = register_quantized(self.store, entry.src)
                entry.resident_reg = reg
                if reg.owned_mem_entry_ids:
                    self._guard.track_entries(reg.owned_mem_entry_ids)
        elif entry.resident_entry_id is None:
            entry.resident_entry_id = self.store._register_cached_file(entry.src)

    def _restore_entry_meta(self, entry: TableEntry) -> None:
        entry.resident_tensor = None
        with torch.inference_mode(False):
            set_targets(
                entry.targets,
                torch.empty(
                    entry.placeholder_shape, dtype=entry.placeholder_dtype, device="meta"
                ),
            )

    def _alloc_resident_target(
        self, entry: TableEntry, entry_ids: list[int], bufs: list[torch.Tensor]
    ) -> torch.Tensor:
        self._ensure_resident_registered(entry)
        if entry.resident_reg is not None:
            raw_bufs, active = allocate_quantized_buffers(entry.resident_reg, self.device)
            for name, eid in zip(
                entry.resident_reg.slot_names, entry.resident_reg.slot_entry_ids, strict=True
            ):
                entry_ids.append(eid)
                bufs.append(raw_bufs[name])
            return active
        assert entry.resident_entry_id is not None
        buf = torch.empty(entry.logical_shape, dtype=entry.dtype, device=self.device)
        entry_ids.append(entry.resident_entry_id)
        bufs.append(buf)
        return buf

    def _load_resident_entries(self, entries: Sequence[TableEntry]) -> None:
        if not entries:
            return
        with torch.inference_mode(False), device_ctx(self.device):
            if self.device.type == "meta":
                for entry in entries:
                    val: torch.Tensor = (
                        entry.src.to_meta()
                        if isinstance(entry.src, QuantizedWeightSpec)
                        else torch.empty(entry.logical_shape, dtype=entry.dtype, device="meta")
                    )
                    entry.resident_tensor = val
                    set_targets(entry.targets, val)
                return

            entry_ids: list[int] = []
            bufs: list[torch.Tensor] = []
            allocated = [
                (entry, self._alloc_resident_target(entry, entry_ids, bufs)) for entry in entries
            ]
            transfer_tensors_sync(
                self.store,
                entry_ids,
                bufs,
                device=self.device,
                stream=self._streams.compute_handle(),
                guard=self._guard,
            )
            if entry_ids:
                self.store._cool_entries(entry_ids)
            for entry, tensor in allocated:
                entry.resident_tensor = tensor
                set_targets(entry.targets, tensor)

    def _init_offloaded_shared_dev(self, entries: Sequence[TableEntry]) -> None:
        need_sync = False
        with torch.inference_mode(False), device_ctx(self.device):
            for entry in entries:
                if entry.quant is None or not entry.quant.shared_cpu:
                    entry.shared_dev = MappingProxyType({})
                    continue
                if entry.shared_dev is not None and len(entry.shared_dev) == len(
                    entry.quant.shared_cpu
                ):
                    continue
                if self.device.type == "meta":
                    shared_dev = {
                        k: torch.empty(tuple(v.shape), dtype=v.dtype, device="meta")
                        for k, v in entry.quant.shared_cpu.items()
                    }
                else:
                    shared_dev = {
                        k: v.to(device=self.device, copy=True)
                        for k, v in entry.quant.shared_cpu.items()
                    }
                    need_sync = need_sync or (self.device.type == "cuda" and bool(shared_dev))
                entry.shared_dev = MappingProxyType(shared_dev)
            if need_sync and torch.cuda.is_available():
                torch.cuda.current_stream(self.device).synchronize()

    @staticmethod
    def _entry_field_row_bytes(entry: TableEntry) -> list[int]:
        return (
            [f.row_bytes for f in entry.quant.fields]
            if entry.quant is not None
            else [entry.row_bytes]
        )

    def _setup_mailbox(self, offloaded: Sequence[TableEntry]) -> None:
        if (
            not offloaded
            or not uses_mailbox(self.store, self.device)
            or (self._mb is not None and self._mb.is_open)
        ):
            return
        max_slabs = max(len(self._entry_field_row_bytes(e)) for e in offloaded)
        max_slab_bytes = [0] * max_slabs
        for e in offloaded:
            for s, rb in enumerate(self._entry_field_row_bytes(e)):
                max_slab_bytes[s] = max(max_slab_bytes[s], align_up(rb, 16))
        self._streams.ensure_cuda()
        mb = MailboxHandle(
            self.store,
            self.device,
            num_slots=2,
            max_items=_TABLE_MAILBOX_MAX_ITEMS,
            max_slabs=max_slabs,
            max_slab_bytes=max_slab_bytes,
            max_bounce_items=_TABLE_MAILBOX_MAX_ITEMS,
            enable_evict=False,
            guard=self._guard,
        )
        tags: dict[int, int] = {}
        try:
            if mb.stager is not None:
                for e in offloaded:
                    tags[e.table_id] = mb.stager.register_row_table(
                        self._raw,
                        e.table_id,
                        self._entry_field_row_bytes(e),
                        (self._raw, self._guard),
                    )
        except BaseException:
            with contextlib.suppress(BaseException):
                mb.close()
            raise
        self._mb = mb
        self._table_tags = tags

    def _has_gpu_state(self) -> bool:
        with self._lock:
            has_buffers = bool(
                self._eager_pairs or self._captured_pairs or self._graph_private_buffers
            )
        return (
            self._loaded
            or self._mb is not None
            or self._num_resident != 0
            or has_buffers
            or any(
                e.resident_tensor is not None or e.shared_dev is not None
                for e in self._entries
            )
        )

    def _close_mailbox(self) -> None:
        mb = self._mb
        self._mb = None
        try:
            if mb is not None:
                mb.close()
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
        if self._mb is not None and self._mb.is_open:
            steps.append(self._mb.drain)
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
        self._init_offloaded_shared_dev(offloaded)
        self._setup_mailbox(offloaded)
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
            self._init_offloaded_shared_dev(self._entries[new_num_resident:])
        else:
            for entry in self._entries[old_num_resident:new_num_resident]:
                entry.shared_dev = None
            self._load_resident_entries(self._entries[old_num_resident:new_num_resident])
        offloaded = self._entries[new_num_resident:]
        if not offloaded and not self._closed:
            self._raw.clear_idle()
        self._setup_mailbox(offloaded)
        self._num_resident = new_num_resident

    def _resident_entry_ids(self) -> list[int]:
        entry_ids: list[int] = []
        for entry in self._entries:
            if entry.resident_entry_id is not None:
                entry_ids.append(entry.resident_entry_id)
            if entry.resident_reg is not None:
                entry_ids.extend(entry.resident_reg.slot_entry_ids)
        return entry_ids

    def unload(self) -> None:
        if not self._has_gpu_state():
            if not self._closed:
                self._raw.clear_idle()
            return

        def _reset_entries() -> None:
            for entry in self._entries:
                self._restore_entry_meta(entry)
                entry.shared_dev = None
            self._num_resident = 0
            self._loaded = False
            if self.device.type != "meta":
                self.store._cool_entries(self._resident_entry_ids())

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
        items: Sequence[TableEntry | nn.Module],
        offloaded_positions: Sequence[int],
        num_rows: int,
        *,
        capturing: bool,
    ) -> tuple[dict[tuple[object, ...], tuple[TableBuffer, ...]], int]:
        """Acquire ping-pong GPU buffers per distinct layout for both eager and captured calls."""
        counts: dict[tuple[object, ...], int] = {}
        first_entry: dict[tuple[object, ...], TableEntry] = {}
        for pos in offloaded_positions:
            entry = items[pos]
            assert isinstance(entry, TableEntry)
            counts[entry.layout_key] = counts.get(entry.layout_key, 0) + 1
            first_entry.setdefault(entry.layout_key, entry)

        pairs: dict[tuple[object, ...], tuple[TableBuffer, ...]] = {}
        temp_vram_bytes = 0
        for key, entry in first_entry.items():
            if capturing:
                cap_key = (key, num_rows)
                with self._lock:
                    cap_pair = self._captured_pairs.get(cap_key)
                    if cap_pair is not None:
                        pairs[key] = cap_pair
                        continue
                    eager_hit = self._eager_pairs.get(key)
                    if eager_hit is not None and eager_hit[0] == num_rows:
                        self._eager_pairs.pop(key)
                        cap_pair = (eager_hit[1], eager_hit[2])
                        self._captured_pairs[cap_key] = cap_pair
                        pairs[key] = cap_pair
                        continue
                # Un-warmed shape captured directly: isolate graph-private buffers to this capture.
                priv = (
                    alloc_table_buffer(self.device, entry, num_rows),
                    alloc_table_buffer(self.device, entry, num_rows),
                )
                with self._lock:
                    self._graph_private_buffers.extend(priv)
                pairs[key] = priv
                continue

            with self._lock:
                eager_hit = self._eager_pairs.get(key)
                if eager_hit is not None and eager_hit[0] == num_rows:
                    pairs[key] = (eager_hit[1], eager_hit[2])
                    continue

            b0 = alloc_table_buffer(self.device, entry, num_rows)
            if counts[key] > 1 or b0.vram_bytes * 2 <= _MAX_EAGER_PAIR_BYTES:
                b1 = alloc_table_buffer(self.device, entry, num_rows)
                pair_bytes = b0.vram_bytes + b1.vram_bytes
                if pair_bytes <= _MAX_EAGER_PAIR_BYTES:
                    with self._lock:
                        # Replaced pairs already have `record_stream` on copy + compute streams,
                        # so PyTorch's caching allocator defers freeing them safely across streams.
                        self._eager_pairs[key] = (num_rows, b0, b1)
                else:
                    temp_vram_bytes += pair_bytes
                pairs[key] = (b0, b1)
            else:
                temp_vram_bytes += b0.vram_bytes
                pairs[key] = (b0,)
        return pairs, temp_vram_bytes

    # --- Unified Execution: Eager 1-Ahead + Monolithic CUDA/HIP Graph -------

    def _eval_non_offloaded(self, item: TableEntry | nn.Module, ids: torch.Tensor) -> torch.Tensor:
        with device_ctx(self.device):
            if isinstance(item, TableEntry):
                assert item.resident_tensor is not None
                return eval_resident_weight(item.resident_tensor, ids)
            return eval_standalone_table_module(item, ids)

    def _stream_rows_cpu_fallback(
        self,
        items: Sequence[TableEntry | nn.Module],
        ids: torch.Tensor,
        ids_shape: tuple[int, ...],
    ) -> Iterator[torch.Tensor]:
        """Pure-CPU fallback when `device='cpu'` is paired with a real CUDA/ROCm `HostStore`."""
        ids_cpu = normalize_cpu_ids_flat(ids)
        num_rows = int(ids_cpu.numel())
        for item in items:
            if not (isinstance(item, TableEntry) and item.table_id >= self._num_resident):
                yield self._eval_non_offloaded(item, ids)
                continue
            buf = alloc_table_buffer(self.device, item, num_rows)
            buf.backing.zero_()
            offs = (
                packed_field_offsets([f.row_bytes for f in item.quant.fields], num_rows)[0]
                if item.quant is not None
                else (0,)
            )
            self._raw.gather_packed_i64(
                item.table_id,
                int(ids_cpu.data_ptr()),
                num_rows,
                int(buf.backing.data_ptr()),
                int(buf.backing.nbytes),
                list(offs),
            )
            base = buf.wrapped.dequantize() if item.quant is not None else buf.wrapped
            yield base.reshape((*ids_shape, *item.row_shape))

    def _add_in_flight_vram(self, delta: int) -> None:
        if delta:
            with self._lock:
                self._in_flight_vram_bytes += delta

    def _stream_rows_staged(
        self,
        items: Sequence[TableEntry | nn.Module],
        ids: torch.Tensor,
        offloaded_positions: Sequence[int],
        *,
        capturing: bool,
        copy_dense_output: bool,
    ) -> Iterator[torch.Tensor]:
        mb = self._mb
        if mb is None or not mb.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded offload_tables.")
        mb.check_error()

        ids_shape, num_rows = tuple(int(d) for d in ids.shape), int(ids.numel())
        pairs, temp_vram_bytes = self._acquire_layout_pairs(
            items, offloaded_positions, num_rows, capturing=capturing
        )
        comp_obj: torch.cuda.Stream | None = None
        exc_active = False
        staged_by_pos: dict[int, TableBuffer] = {}
        ids_by_total: dict[int, torch.Tensor] = {}
        self._add_in_flight_vram(temp_vram_bytes)
        try:
            first_entry = items[offloaded_positions[0]]
            assert isinstance(first_entry, TableEntry)
            comp_obj, first_ids_i32 = prepare_ids_for_mailbox(
                self.device, self._streams, ids, int(first_entry.logical_shape[0]), capturing=capturing
            )
            ids_by_total[int(first_entry.logical_shape[0])] = first_ids_i32
            cursors, used_in_scope = dict.fromkeys(pairs, 0), set[int]()

            def _stage_pos(pos: int) -> None:
                entry = items[pos]
                assert isinstance(entry, TableEntry)
                total_r = int(entry.logical_shape[0])
                ids_i32 = ids_by_total.get(total_r)
                if ids_i32 is None:
                    _, ids_i32 = prepare_ids_for_mailbox(
                        self.device, self._streams, ids, total_r, capturing=capturing
                    )
                    ids_by_total[total_r] = ids_i32
                pair, cur = pairs[entry.layout_key], cursors[entry.layout_key]
                buf = pair[cur % len(pair)]
                cursors[entry.layout_key] = cur + 1
                launch_table_stage(
                    self.device,
                    mb,
                    self._streams,
                    buf,
                    ids_i32,
                    num_rows,
                    self._table_tags.get(entry.table_id, 0),
                    capturing=capturing,
                    wait_reader=(id(buf) in used_in_scope) if capturing else buf.has_reader,
                )
                staged_by_pos[pos] = buf

            # Pipeline 1-ahead: launch only the first offloaded table up front so at most 2 buffers
            # (current + next) are ever in flight simultaneously.
            _stage_pos(offloaded_positions[0])
            off_idx = 1
            for pos, item in enumerate(items):
                if not (isinstance(item, TableEntry) and item.table_id >= self._num_resident):
                    yield self._eval_non_offloaded(item, ids)
                    continue
                if off_idx < len(offloaded_positions):
                    _stage_pos(offloaded_positions[off_idx])
                    off_idx += 1
                yield from yield_staged_buffer(
                    self.device,
                    item,
                    staged_by_pos.pop(pos),
                    ids_shape,
                    comp_obj,
                    used_in_scope,
                    capturing=capturing,
                    copy_dense_output=copy_dense_output,
                )
        except BaseException:
            exc_active = True
            raise
        finally:
            try:
                cleanup_pending_staged(
                    self.device, staged_by_pos, comp_obj, exc_active=exc_active
                )
            finally:
                self._add_in_flight_vram(-temp_vram_bytes)

    def stream_rows(
        self,
        items: Sequence[TableEntry | nn.Module],
        ids: torch.Tensor,
        *,
        copy_dense_output: bool = False,
    ) -> Generator[torch.Tensor]:
        if not items:
            return
        if self.device.type != "meta" and ids.device.type not in ("cpu", self.device.type):
            raise ValueError(
                f"ids device {ids.device} is incompatible with ModelLoader device {self.device}."
            )
        if ids.device.type == "cuda" and self.device.type == "cuda" and ids.device != self.device:
            raise ValueError(
                f"ids device {ids.device} does not match ModelLoader device {self.device}."
            )

        use_mb = uses_mailbox(self.store, self.device)
        with device_ctx(self.device):
            capturing = (
                use_mb
                and self.store.runtime.is_stream_capturing(self._streams.compute_handle())
            )
        with self._lock:
            if self._active_depth > 0:
                raise RuntimeError(
                    "Nested stream_rows()/lookup_rows() calls on the same ModelLoader are not supported."
                )
            self._active_depth += 1
        try:
            ids_shape = tuple(int(d) for d in ids.shape)
            num_rows = int(ids.numel())
            if num_rows == 0 or self.device.type == "meta":
                for item in items:
                    yield (
                        torch.empty((*ids_shape, *item.row_shape), dtype=item.dtype, device=self.device)
                        if isinstance(item, TableEntry)
                        else self._eval_non_offloaded(item, ids)
                    )
                return

            if capturing and ids.device != self.device:
                raise ValueError(
                    f"CUDA/HIP Graph capture of stream_rows requires ids on {self.device}; "
                    f"got {ids.device}."
                )
            offloaded_positions = [
                i
                for i, item in enumerate(items)
                if isinstance(item, TableEntry) and item.table_id >= self._num_resident
            ]
            if not offloaded_positions:
                for item in items:
                    yield self._eval_non_offloaded(item, ids)
                return

            if not use_mb:
                yield from self._stream_rows_cpu_fallback(items, ids, ids_shape)
                return

            yield from self._stream_rows_staged(
                items,
                ids,
                offloaded_positions,
                capturing=capturing,
                copy_dense_output=copy_dense_output,
            )
        finally:
            with self._lock:
                self._active_depth -= 1

    def lookup_rows(self, entry: TableEntry, ids: torch.Tensor) -> torch.Tensor:
        gen = self.stream_rows((entry,), ids, copy_dense_output=True)
        try:
            return next(gen)
        finally:
            gen.close()
