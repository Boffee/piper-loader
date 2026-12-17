"""Internal unified table pool (`_TablePool`) over pure Rust `TablePool` and `GraphStager`."""

from __future__ import annotations

import contextlib
import math
import sys
import threading
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch
import torch.nn.functional as F
from piper_kernels.weights import QuantizedWeight, SlotSpan
from torch import nn

from . import _core
from ._packing import ParamTarget, packed_field_offsets, require_nonneg_int, set_targets
from .checkpoint import FileSlice, QuantizedSpec, read_bounded_cpu_slot
from .host_store import HostStore, TicketRing, current_stream_handle
from .quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    register_quantized,
    tensor_storage_bytes,
)

_GRAPH_BOUNCE_MIN_BYTES = 64 * 1024
_GRAPH_BOUNCE_MAX_BYTES = 2 * 1024 * 1024
_GRAPH_IDS_CAPACITY = 4096
_MAX_EAGER_PAIR_BYTES = 4 * 1024 * 1024

_INT_INDEX_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8}
)


@dataclass(frozen=True, slots=True)
class TableStats:
    """Observable runtime statistics for `ModelLoader(offload_tables=...)`."""

    num_tables: int
    pinned_tables: int
    streamed_tables: int
    open_files: int
    cache_capacity_rows: int
    cache_cached_rows: int
    cache_hits: int
    cache_misses: int
    cache_evictions: int
    disk_reads: int
    io_ops: int
    deduped_rows: int


@dataclass(frozen=True, slots=True)
class _QuantizedFieldLayout:
    name: str
    dtype: torch.dtype
    row_shape: tuple[int, ...]
    row_bytes: int


@dataclass(frozen=True, slots=True)
class _QuantizedTableLayout:
    wrapper_type: type[QuantizedWeight]
    metadata: Mapping[str, object]
    fields: tuple[_QuantizedFieldLayout, ...]
    shared_cpu: Mapping[str, torch.Tensor]
    shared_bytes: int


@dataclass(slots=True)
class _TableEntry:
    table_id: int
    module: nn.Module
    targets: tuple[ParamTarget, ...]
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    logical_shape: tuple[int, ...]
    row_shape: tuple[int, ...]
    dtype: torch.dtype
    row_bytes: int
    full_gpu_bytes: int
    shared_gpu_bytes: int
    layout_key: tuple[object, ...]
    src: FileSlice | QuantizedSpec
    quant: _QuantizedTableLayout | None
    resident_wid: int | None = None
    resident_reg: RegisteredQuantized | None = None
    resident_tensor: torch.Tensor | None = None
    shared_dev: Mapping[str, torch.Tensor] | None = None


@dataclass(slots=True)
class _TableGpuSlot:
    layout_key: tuple[object, ...]
    num_rows: int
    backing: torch.Tensor
    wrapped: torch.Tensor
    owned_gpu_tensors: tuple[torch.Tensor, ...]
    field_ptrs: tuple[int, ...]
    single_dma_nbytes: int | None
    vram_bytes: int
    ready_event: torch.cuda.Event | None = None
    reader_event: torch.cuda.Event | None = None
    has_reader: bool = False


def _check_strided_storage(tensor: torch.Tensor, name: str) -> None:
    if tensor.layout != torch.strided or tensor.is_nested:
        raise ValueError(f"{name} tensor must be a dense strided tensor.")
    if tensor.numel() > 0:
        max_elem = tensor.storage_offset() + sum(
            (dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride(), strict=True)
        )
        end_byte = (max_elem + 1) * tensor.element_size()
        if end_byte > tensor.untyped_storage().nbytes():
            raise ValueError(f"{name} tensor storage is smaller than its logical view.")


def validate_table_ids(ids: object) -> torch.Tensor:
    if not isinstance(ids, torch.Tensor) or isinstance(ids, QuantizedWeight):
        raise TypeError(f"ids must be a plain integer torch.Tensor; got {type(ids).__name__}.")
    _check_strided_storage(ids, "ids")
    if ids.dtype not in _INT_INDEX_DTYPES:
        raise TypeError(f"ids must have an integer dtype; got {ids.dtype}.")
    return ids


def _normalize_cpu_ids_flat(ids: torch.Tensor) -> torch.Tensor:
    flat = ids.detach().reshape(-1)
    if (
        flat.device.type == "cpu"
        and flat.dtype is torch.int64
        and flat.is_contiguous()
        and not flat.is_neg()
        and (flat.nbytes == 0 or flat.data_ptr() % 8 == 0)
    ):
        return flat
    cpu = flat.to(device="cpu", dtype=torch.int64)
    if cpu.is_neg():
        cpu = cpu.resolve_neg()
    cpu = cpu.contiguous()
    if cpu.nbytes > 0 and cpu.data_ptr() % 8 != 0:
        cpu = cpu.clone()
    return cpu


def _inspect_quantized_table(
    spec: QuantizedSpec,
) -> tuple[list[_QuantizedFieldLayout], list[_core.TensorSlice], dict[str, torch.Tensor], dict[str, object]]:
    if spec.needs_transcode:
        raise ValueError(
            f"QuantizedSpec specifies active_type={spec.resolved_active_type.__name__} != "
            f"wrapper_type={spec.wrapper_type.__name__}; offload_tables wraps weights zero-copy."
        )
    if spec.ndim < 1 or spec.shape[0] <= 0:
        raise ValueError(f"QuantizedSpec tables must have ndim >= 1 and >= 1 row; got shape {spec.shape}.")
    num_rows = int(spec.shape[0])
    shell = spec.to_meta()
    cpu_slots = spec._validate_cpu_slots()
    plan0 = shell.row_slice_plan(0, 1, cpu_slots=cpu_slots or None)
    plan1 = shell.row_slice_plan(1, 2, cpu_slots=cpu_slots or None) if num_rows >= 2 else None
    if plan1 is not None and (
        plan1.slots.keys() != plan0.slots.keys() or dict(plan1.metadata) != dict(plan0.metadata)
    ):
        raise ValueError("offload_tables only supports fixed-row QuantizedSpec with uniform metadata.")

    fields: list[_QuantizedFieldLayout] = []
    raw_fields: list[_core.TensorSlice] = []
    shared: dict[str, torch.Tensor] = {}
    for slot_name, span0 in plan0.slots.items():
        if slot_name not in spec.storage:
            raise RuntimeError(
                f"{spec.wrapper_type.__name__} row_slice_plan referenced unknown slot {slot_name!r}."
            )
        src = spec.storage[slot_name]
        if span0 is None:
            if plan1 is not None and plan1.slots.get(slot_name) is not None:
                raise ValueError(f"QuantizedSpec slot {slot_name!r} has non-uniform shared slice plan.")
            shared[slot_name] = read_bounded_cpu_slot(src, slot_name)
            continue
        if not isinstance(span0, SlotSpan) or span0.offset != 0 or not span0.shape or span0.shape[0] != 1:
            raise ValueError(
                f"offload_tables only supports fixed-row QuantizedSpec (slot {slot_name!r} is not fixed-row)."
            )
        slot_row_shape = tuple(int(d) for d in span0.shape[1:])
        slot_row_elems = math.prod(slot_row_shape)
        if plan1 is not None and plan1.slots.get(slot_name) != SlotSpan(slot_row_elems, span0.shape):
            raise ValueError(
                f"offload_tables only supports fixed-row QuantizedSpec (slot {slot_name!r} has variable stride)."
            )
        if not isinstance(src, FileSlice):
            raise ValueError(
                f"offload_tables requires disk-backed FileSlice for per-row slot {slot_name!r}; "
                f"got {type(src).__name__}."
            )
        if tuple(src.shape) != (num_rows, *slot_row_shape):
            raise ValueError(
                f"offload_tables only supports fixed-row QuantizedSpec (slot {slot_name!r} shape "
                f"{tuple(src.shape)} != expected {(num_rows, *slot_row_shape)})."
            )
        fields.append(
            _QuantizedFieldLayout(
                name=slot_name,
                dtype=src.dtype,
                row_shape=slot_row_shape,
                row_bytes=slot_row_elems * src.dtype.itemsize,
            )
        )
        raw_fields.append(src._raw)
    if not fields:
        raise ValueError("QuantizedSpec must have at least one per-row storage slot.")
    return fields, raw_fields, shared, dict(plan0.metadata)


def _quantized_slot_owned_storage(
    wrapper: QuantizedWeight,
    backing: torch.Tensor,
    shared_dev: Mapping[str, torch.Tensor],
) -> tuple[tuple[torch.Tensor, ...], int]:
    """Collect unique device tensors owned by a staging wrapper (excluding `_shared_dev`) and sum bytes."""
    shared_ptrs = {int(t.untyped_storage().data_ptr()) for t in shared_dev.values()}
    seen: set[int] = {int(backing.untyped_storage().data_ptr())}
    owned: list[torch.Tensor] = [backing]
    total = int(backing.untyped_storage().nbytes())
    names, _ = wrapper.__tensor_flatten__()
    for name in names:
        t = getattr(wrapper, name, None)
        if isinstance(t, torch.Tensor) and t.device.type != "meta":
            s = t.untyped_storage()
            ptr = int(s.data_ptr())
            if ptr not in shared_ptrs and ptr not in seen:
                seen.add(ptr)
                owned.append(t)
                total += int(s.nbytes())
    return tuple(owned), total


def eval_resident_weight(weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Evaluate a resident table weight (plain `Tensor` or `QuantizedWeight`) for any-rank `ids`."""
    if isinstance(weight, QuantizedWeight):
        idx = ids if ids.device == weight.device else ids.to(device=weight.device)
        if idx.dtype not in (torch.int32, torch.int64):
            idx = idx.to(torch.int64)
        return F.embedding(idx, weight)
    out_shape = (*ids.shape, *weight.shape[1:])
    if ids.numel() == 0 or weight.device.type == "meta":
        return torch.empty(out_shape, dtype=weight.dtype, device=weight.device)
    flat = ids.reshape(-1)
    if flat.device != weight.device:
        flat = flat.to(device=weight.device)
    if flat.dtype is not torch.int64:
        flat = flat.to(torch.int64)
    return weight.index_select(0, flat).reshape(out_shape)


def eval_standalone_table_module(module: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """Evaluate an unbound resident table module when `loader is None` or outside `offload_tables`."""
    validate_table_ids(ids)
    if isinstance(module, nn.Embedding):
        return eval_resident_weight(module.weight, ids)
    tensors = [
        t
        for mapping in (module._parameters, module._buffers)
        for t in mapping.values()
        if t is not None
    ]
    if len(tensors) != 1:
        raise ValueError(
            f"Table module {type(module).__name__} must have exactly 1 weight tensor; "
            f"found {len(tensors)}."
        )
    return eval_resident_weight(tensors[0], ids)


def _shared_layout_signature(shared_cpu: Mapping[str, torch.Tensor]) -> tuple[object, ...]:
    return tuple(
        (
            k,
            str(v.dtype),
            tuple(v.shape),
            bytes(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()),
        )
        for k, v in sorted(shared_cpu.items())
    )


def _build_table_entry(
    table_id: int,
    mod: nn.Module,
    full_name: str,
    targets: tuple[ParamTarget, ...],
    placeholder: torch.Tensor,
    src: FileSlice | QuantizedSpec,
) -> tuple[_TableEntry, list[_core.TensorSlice]]:
    if isinstance(src, QuantizedSpec):
        q_fields, q_raw_fields, shared_cpu, meta0 = _inspect_quantized_table(src)
        with torch.inference_mode(False):
            shared_clean = {
                k: v.detach().to(device="cpu", copy=True) for k, v in shared_cpu.items()
            }
        shared_bytes = sum(int(v.nbytes) for v in shared_clean.values())
        q_layout: _QuantizedTableLayout | None = _QuantizedTableLayout(
            wrapper_type=src.wrapper_type,
            metadata=MappingProxyType(meta0),
            fields=tuple(q_fields),
            shared_cpu=MappingProxyType(shared_clean),
            shared_bytes=shared_bytes,
        )
        row_bytes = sum(f.row_bytes for f in q_fields)
        logical_shape = tuple(int(d) for d in src.shape)
        full_gpu_bytes = sum(
            slot.dtype.itemsize * math.prod(int(d) for d in slot.shape)
            for slot in src.storage.values()
        )
        layout_key: tuple[object, ...] = (
            "quant",
            src.wrapper_type,
            tuple((f.name, str(f.dtype), f.row_shape) for f in q_fields),
            tuple(sorted((k, repr(v)) for k, v in meta0.items())),
            _shared_layout_signature(shared_clean),
        )
        raw_fields = q_raw_fields
        dtype = src.dtype
    else:
        if src.ndim < 1:
            raise ValueError(f"offload_tables slice {full_name!r} must have ndim >= 1.")
        q_layout = None
        shared_bytes = 0
        logical_shape = tuple(int(d) for d in src.shape)
        row_bytes = math.prod(logical_shape[1:]) * src.dtype.itemsize
        full_gpu_bytes = int(src.nbytes)
        layout_key = ("dense", logical_shape[1:], str(src.dtype))
        raw_fields = [src._raw]
        dtype = src.dtype

    entry = _TableEntry(
        table_id=table_id,
        module=mod,
        targets=targets,
        placeholder_shape=tuple(int(d) for d in placeholder.shape),
        placeholder_dtype=placeholder.dtype,
        logical_shape=logical_shape,
        row_shape=logical_shape[1:],
        dtype=dtype,
        row_bytes=row_bytes,
        full_gpu_bytes=full_gpu_bytes,
        shared_gpu_bytes=shared_bytes,
        layout_key=layout_key,
        src=src,
        quant=q_layout,
    )
    return entry, raw_fields


class _TablePool:
    """Unified multi-table pool for `ModelLoader(offload_tables=...)`.

    Combines one pure-CPU/NVMe Rust `TablePool` (deduped shard FDs, `AsyncPageReader`, unified
    per-`row_bytes` `S3FifoRowCache`) with ONE unified `GraphStager` Host-Node ping-pong engine
    serving both eager 1-ahead prefetch and monolithic CUDA/HIP Graph capture.
    """

    def __init__(
        self,
        host: HostStore,
        device: torch.device,
        tickets: TicketRing | None,
        entries_spec: Sequence[
            tuple[nn.Module, str, tuple[ParamTarget, ...], torch.Tensor, FileSlice | QuantizedSpec]
        ],
        *,
        table_cache_bytes: int = 0,
        direct_io: bool = True,
    ) -> None:
        cb = require_nonneg_int(table_cache_bytes, "table_cache_bytes")
        if cb > sys.maxsize:
            raise ValueError("table_cache_bytes exceeds isize::MAX")
        self.host = host
        self.device = device
        self.tickets = None if device.type == "meta" else tickets

        self._entries: list[_TableEntry] = []
        self._by_mod_id: dict[int, _TableEntry] = {}
        self._param_names: set[str] = set()
        raw_tables: list[list[_core.TensorSlice]] = []
        for t_idx, (mod, full_name, targets, placeholder, src) in enumerate(entries_spec):
            entry, raw_fields = _build_table_entry(t_idx, mod, full_name, targets, placeholder, src)
            self._entries.append(entry)
            self._by_mod_id[id(mod)] = entry
            self._param_names.add(full_name)
            raw_tables.append(raw_fields)

        eff_cache_bytes = 0 if device.type == "meta" else cb
        self._raw = _core.TablePool(raw_tables, direct_io=direct_io, cache_bytes=eff_cache_bytes)

        self._lock = threading.Lock()
        self._loaded = False
        self._closed = False
        self._pinned_count = 0
        self._active_depth = 0

        self._copy_stream_obj: torch.cuda.Stream | None = None
        self._host_stream_obj: torch.cuda.Stream | None = None
        self._capture_fork_event: torch.cuda.Event | None = None
        self._ids_host_done_event: torch.cuda.Event | None = None
        self._ids_host_has_work = False
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._copy_stream_obj = torch.cuda.Stream(device=self.device)
                self._host_stream_obj = torch.cuda.Stream(device=self.device)
                self._capture_fork_event = torch.cuda.Event(enable_timing=False)
                self._ids_host_done_event = torch.cuda.Event(enable_timing=False)

        self._graph_stager: _core.GraphStager | None = None
        self._graph_bounce: tuple[torch.Tensor, torch.Tensor] | None = None
        self._graph_ids_host: torch.Tensor | None = None
        # At most 1 cached normal-allocator ping-pong pair per layout (<=4 MiB/pair); reused on
        # steady-state eager decode and promoted into `_captured_pairs` on warmup -> capture.
        self._eager_pairs: dict[tuple[object, ...], tuple[int, _TableGpuSlot, _TableGpuSlot]] = {}
        self._in_flight_vram_bytes = 0
        # Captured ping-pong pairs + un-warmed graph-private slots (cleared on GraphStager.close).
        self._captured_pairs: dict[
            tuple[tuple[object, ...], int], tuple[_TableGpuSlot, _TableGpuSlot]
        ] = {}
        self._graph_private_slots: list[_TableGpuSlot] = []
        self._owned_mem_wids: list[int] = []

    def _device_ctx(self) -> contextlib.AbstractContextManager[object]:
        return torch.cuda.device(self.device) if self.device.type == "cuda" else contextlib.nullcontext()

    def _compute_stream(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def _copy_stream(self) -> int:
        return int(self._copy_stream_obj.cuda_stream) if self._copy_stream_obj is not None else 2

    def _host_stream(self) -> int:
        return int(self._host_stream_obj.cuda_stream) if self._host_stream_obj is not None else 3

    def _use_graph_stager(self) -> bool:
        return self.device.type == "cuda" or (
            self.device.type == "cpu" and self.host.runtime.backend == "fake"
        )

    # --- Sizing & status properties -----------------------------------------

    @property
    def param_names(self) -> frozenset[str]:
        return frozenset(self._param_names)

    @property
    def num_tables(self) -> int:
        return len(self._entries)

    @property
    def pinned_table_count(self) -> int:
        return self._pinned_count if self._loaded else 0

    @property
    def streamed_table_count(self) -> int:
        return (len(self._entries) - self._pinned_count) if self._loaded else 0

    @property
    def is_offloaded(self) -> bool:
        return self._loaded and self._pinned_count < len(self._entries)

    @property
    def has_active_stream(self) -> bool:
        with self._lock:
            return self._active_depth > 0

    @property
    def full_vram_bytes(self) -> int:
        return sum(e.full_gpu_bytes for e in self._entries)

    @property
    def min_vram_bytes(self) -> int:
        return sum(e.shared_gpu_bytes for e in self._entries)

    def plan_pinned_count(self, available_bytes: int) -> int:
        if available_bytes >= self.full_vram_bytes:
            return len(self._entries)
        base_shared = self.min_vram_bytes
        if available_bytes < base_shared:
            return 0
        used = base_shared
        count = 0
        for e in self._entries:
            delta = e.full_gpu_bytes - e.shared_gpu_bytes
            if used + delta > available_bytes:
                break
            used += delta
            count += 1
        return count

    @property
    def vram_bytes(self) -> int:
        if not self._loaded or self.device.type == "meta":
            return 0
        total = 0
        for i, e in enumerate(self._entries):
            if i < self._pinned_count and e.resident_tensor is not None:
                total += tensor_storage_bytes(e.resident_tensor)
            elif e.shared_dev is not None:
                total += sum(int(v.nbytes) for v in e.shared_dev.values())
        with self._lock:
            total += self._in_flight_vram_bytes
            for _, s0, s1 in self._eager_pairs.values():
                total += s0.vram_bytes + s1.vram_bytes
            for s0, s1 in self._captured_pairs.values():
                total += s0.vram_bytes + s1.vram_bytes
            total += sum(s.vram_bytes for s in self._graph_private_slots)
        return total

    @property
    def stats(self) -> TableStats:
        raw = self._raw.stats()
        return TableStats(
            num_tables=raw["num_tables"],
            pinned_tables=self.pinned_table_count,
            streamed_tables=self.streamed_table_count,
            open_files=raw["open_files"],
            cache_capacity_rows=raw["cache_capacity_rows"],
            cache_cached_rows=raw["cache_cached_rows"],
            cache_hits=raw["cache_hits"],
            cache_misses=raw["cache_misses"],
            cache_evictions=raw["cache_evictions"],
            disk_reads=raw["disk_reads"],
            io_ops=raw["io_ops"],
            deduped_rows=raw["deduped_rows"],
        )

    def resolve_entry(self, module: nn.Module) -> _TableEntry:
        entry = self._by_mod_id.get(id(module))
        if entry is None:
            raise ValueError(
                f"Module {type(module).__name__} is not registered in offload_tables."
            )
        return entry

    # --- Resident / Offload Load, Resize, Unload, Close ---------------------

    def _ensure_resident_registered(self, entry: _TableEntry) -> None:
        if isinstance(entry.src, QuantizedSpec):
            if entry.resident_reg is None:
                reg = register_quantized(self.host, entry.src)
                entry.resident_reg = reg
                self._owned_mem_wids.extend(reg.owned_mem_weight_ids)
        elif entry.resident_wid is None:
            entry.resident_wid = self.host.register_cached(entry.src)

    def _restore_entry_meta(self, entry: _TableEntry) -> None:
        entry.resident_tensor = None
        with torch.inference_mode(False):
            set_targets(
                entry.targets,
                torch.empty(
                    entry.placeholder_shape, dtype=entry.placeholder_dtype, device="meta"
                ),
            )

    def _alloc_resident_target(
        self, entry: _TableEntry, wids: list[int], ptrs: list[int]
    ) -> torch.Tensor:
        self._ensure_resident_registered(entry)
        if entry.resident_reg is not None:
            raw_bufs, active = allocate_quantized_buffers(entry.resident_reg, self.device)
            for name, wid in zip(
                entry.resident_reg.slot_names, entry.resident_reg.slot_weight_ids, strict=True
            ):
                wids.append(wid)
                ptrs.append(int(raw_bufs[name].data_ptr()))
            return active
        assert entry.resident_wid is not None
        buf = torch.empty(entry.logical_shape, dtype=entry.dtype, device=self.device)
        wids.append(entry.resident_wid)
        ptrs.append(int(buf.data_ptr()))
        return buf

    def _load_resident_entries(
        self, entries: Sequence[_TableEntry], *, cache_in_ram: bool
    ) -> None:
        if not entries:
            return
        with torch.inference_mode(False), self._device_ctx():
            if self.device.type == "meta":
                for entry in entries:
                    val: torch.Tensor = (
                        entry.src.to_meta()
                        if isinstance(entry.src, QuantizedSpec)
                        else torch.empty(entry.logical_shape, dtype=entry.dtype, device="meta")
                    )
                    entry.resident_tensor = val
                    set_targets(entry.targets, val)
                return

            wids: list[int] = []
            ptrs: list[int] = []
            allocated = [(entry, self._alloc_resident_target(entry, wids, ptrs)) for entry in entries]
            if wids:
                assert self.tickets is not None
                ticket = self.host.transfer_batch_to_gpu(
                    wids,
                    ptrs,
                    stream=self._compute_stream(),
                    tickets=self.tickets,
                    cache_in_ram=cache_in_ram,
                )
                if ticket != 0:
                    self.tickets.sync_host(ticket)
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.current_stream(self.device).synchronize()
            for entry, tensor in allocated:
                entry.resident_tensor = tensor
                set_targets(entry.targets, tensor)

    def _init_offloaded_shared_dev(self, entries: Sequence[_TableEntry]) -> None:
        need_sync = False
        with torch.inference_mode(False), self._device_ctx():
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

    def _setup_graph_stager(self, offloaded: Sequence[_TableEntry]) -> None:
        if not offloaded or not self._use_graph_stager() or not self.host.runtime.supports_host_func:
            return
        if self._graph_stager is not None:
            return
        max_single_row = max(
            packed_field_offsets([f.row_bytes for f in e.quant.fields], 1)[1]
            if e.quant is not None
            else e.row_bytes
            for e in offloaded
        )
        target_bytes = max(e.row_bytes * 64 for e in offloaded)
        slot_bytes = max(
            max_single_row,
            min(_GRAPH_BOUNCE_MAX_BYTES, max(_GRAPH_BOUNCE_MIN_BYTES, target_bytes)),
        )
        pin = self.device.type == "cuda"
        dev_id = (
            int(self.device.index)
            if self.device.type == "cuda" and self.device.index is not None
            else 0
        )
        with torch.inference_mode(False):
            # Zero-init bounce slots (once at load/resize) so Rust `&mut [u8]` slices and
            # 64B alignment padding in single-DMA H2D never observe uninitialized memory.
            b0 = torch.zeros((slot_bytes,), dtype=torch.uint8, pin_memory=pin)
            b1 = torch.zeros((slot_bytes,), dtype=torch.uint8, pin_memory=pin)
            ids_host = torch.zeros((_GRAPH_IDS_CAPACITY,), dtype=torch.int64, pin_memory=pin)
        self._graph_stager = _core.GraphStager(self.host._raw, dev_id)
        self._graph_bounce = (b0, b1)
        self._graph_ids_host = ids_host
        self._ids_host_has_work = False

    def close_graph_stager(self) -> None:
        stager = self._graph_stager
        self._graph_stager = None
        self._graph_bounce = None
        self._graph_ids_host = None
        self._ids_host_has_work = False
        try:
            if stager is not None:
                stager.close()
        finally:
            with self._lock:
                self._captured_pairs.clear()
                self._graph_private_slots.clear()

    def restore_graph_stager_if_needed(self) -> None:
        if self._graph_stager is None and self._loaded:
            self._setup_graph_stager(self._entries[self._pinned_count :])

    def clear_idle_staging(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        with self._lock:
            self._eager_pairs.clear()

    def load(self, pinned_count: int, *, cache_in_ram: bool = True) -> None:
        resident = self._entries[:pinned_count]
        offloaded = self._entries[pinned_count:]
        for entry in offloaded:
            self._restore_entry_meta(entry)
        self._load_resident_entries(resident, cache_in_ram=cache_in_ram)
        self._init_offloaded_shared_dev(offloaded)
        self._setup_graph_stager(offloaded)
        self._pinned_count = pinned_count
        self._loaded = True

    def resize(self, old_k: int, new_k: int, *, cache_in_ram: bool = True) -> None:
        if new_k == old_k:
            return
        self.close_graph_stager()
        self.clear_idle_staging()
        if new_k < old_k:
            for entry in self._entries[new_k:old_k]:
                self._restore_entry_meta(entry)
            self._init_offloaded_shared_dev(self._entries[new_k:])
        else:
            for entry in self._entries[old_k:new_k]:
                entry.shared_dev = None
            self._load_resident_entries(self._entries[old_k:new_k], cache_in_ram=cache_in_ram)
        offloaded = self._entries[new_k:]
        if not offloaded and not self._closed:
            self._raw.clear_idle()
        self._setup_graph_stager(offloaded)
        self._pinned_count = new_k

    def unload(self) -> None:
        first_err: BaseException | None = None
        for step in (self.close_graph_stager, self.clear_idle_staging):
            try:
                step()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        for entry in self._entries:
            self._restore_entry_meta(entry)
            entry.shared_dev = None
        self._pinned_count = 0
        self._loaded = False
        if not self._closed:
            try:
                self._raw.clear_idle()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def close(self, *, already_unloaded: bool = False) -> None:
        if self._closed:
            return
        first_err: BaseException | None = None
        steps = (
            (self._raw.close, self._unregister_owned_mem)
            if already_unloaded
            else (self.unload, self._raw.close, self._unregister_owned_mem)
        )
        for step in steps:
            try:
                step()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        self._closed = True
        if first_err is not None:
            raise first_err

    def _unregister_owned_mem(self) -> None:
        wids = list(self._owned_mem_wids)
        self._owned_mem_wids.clear()
        first_err: BaseException | None = None
        for wid in wids:
            try:
                self.host.unregister(wid)
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def take_gc_cleanup(self) -> tuple[_core.GraphStager | None, _core.TablePool | None, list[int]]:
        stager = self._graph_stager
        self._graph_stager = None
        raw = self._raw
        wids = list(self._owned_mem_wids)
        self._owned_mem_wids.clear()
        return stager, raw, wids

    # --- Unified GPU Staging Slot Allocation & Pool Management --------------

    def _alloc_gpu_slot(self, entry: _TableEntry, num_rows: int) -> _TableGpuSlot:
        with torch.inference_mode(False), self._device_ctx():
            ready_ev = torch.cuda.Event(enable_timing=False) if self.device.type == "cuda" else None
            reader_ev = torch.cuda.Event(enable_timing=False) if self.device.type == "cuda" else None
            q = entry.quant
            if q is not None:
                offs, total_packed = packed_field_offsets([f.row_bytes for f in q.fields], num_rows)
                backing = torch.empty((total_packed,), dtype=torch.uint8, device=self.device)
                views: dict[str, torch.Tensor] = {}
                f_ptrs: list[int] = []
                for f, off in zip(q.fields, offs, strict=True):
                    nbytes = num_rows * f.row_bytes
                    v = (
                        torch.empty((0, *f.row_shape), dtype=f.dtype, device=self.device)
                        if num_rows == 0
                        else backing[off : off + nbytes].view(f.dtype).view(num_rows, *f.row_shape)
                    )
                    views[f.name] = v
                    f_ptrs.append(int(v.data_ptr()) if v.nbytes > 0 else 0)
                shared_dev = entry.shared_dev if entry.shared_dev is not None else MappingProxyType({})
                views.update(shared_dev)
                wrapped = q.wrapper_type.from_storage(views, q.metadata)
                single_dma = (
                    total_packed
                    if (num_rows > 0 and len(f_ptrs) > 1 and self.device.type != "meta")
                    else None
                )
                if self.device.type == "meta":
                    owned_tensors: tuple[torch.Tensor, ...] = (backing,)
                    vbytes = 0
                else:
                    owned_tensors, vbytes = _quantized_slot_owned_storage(wrapped, backing, shared_dev)
                return _TableGpuSlot(
                    layout_key=entry.layout_key,
                    num_rows=num_rows,
                    backing=backing,
                    wrapped=wrapped,
                    owned_gpu_tensors=owned_tensors,
                    field_ptrs=tuple(f_ptrs),
                    single_dma_nbytes=single_dma,
                    vram_bytes=vbytes,
                    ready_event=ready_ev,
                    reader_event=reader_ev,
                )

            buf = torch.empty((num_rows, *entry.row_shape), dtype=entry.dtype, device=self.device)
            vbytes = 0 if self.device.type == "meta" else int(buf.nbytes)
            return _TableGpuSlot(
                layout_key=entry.layout_key,
                num_rows=num_rows,
                backing=buf,
                wrapped=buf,
                owned_gpu_tensors=(buf,),
                field_ptrs=(int(buf.data_ptr()) if buf.nbytes > 0 else 0,),
                single_dma_nbytes=None,
                vram_bytes=vbytes,
                ready_event=ready_ev,
                reader_event=reader_ev,
            )

    def _acquire_layout_pairs(
        self,
        items: Sequence[_TableEntry | nn.Module],
        offloaded_positions: Sequence[int],
        num_rows: int,
        *,
        capturing: bool,
    ) -> tuple[dict[tuple[object, ...], tuple[_TableGpuSlot, ...]], int]:
        """Acquire ping-pong GPU slots per distinct layout for both eager and captured calls."""
        counts: dict[tuple[object, ...], int] = {}
        first_entry: dict[tuple[object, ...], _TableEntry] = {}
        for pos in offloaded_positions:
            entry = items[pos]
            assert isinstance(entry, _TableEntry)
            counts[entry.layout_key] = counts.get(entry.layout_key, 0) + 1
            first_entry.setdefault(entry.layout_key, entry)

        pairs: dict[tuple[object, ...], tuple[_TableGpuSlot, ...]] = {}
        temp_vram = 0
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
                # Un-warmed shape captured directly: isolate graph-private slots to this capture.
                priv = (self._alloc_gpu_slot(entry, num_rows), self._alloc_gpu_slot(entry, num_rows))
                with self._lock:
                    self._graph_private_slots.extend(priv)
                pairs[key] = priv
                continue

            with self._lock:
                eager_hit = self._eager_pairs.get(key)
                if eager_hit is not None and eager_hit[0] == num_rows:
                    pairs[key] = (eager_hit[1], eager_hit[2])
                    continue

            s0 = self._alloc_gpu_slot(entry, num_rows)
            if counts[key] > 1 or s0.vram_bytes * 2 <= _MAX_EAGER_PAIR_BYTES:
                s1 = self._alloc_gpu_slot(entry, num_rows)
                pair_bytes = s0.vram_bytes + s1.vram_bytes
                if pair_bytes <= _MAX_EAGER_PAIR_BYTES:
                    with self._lock:
                        # Replaced pairs already have `record_stream` on copy + compute streams,
                        # so PyTorch's caching allocator defers freeing them safely across streams.
                        self._eager_pairs[key] = (num_rows, s0, s1)
                else:
                    temp_vram += pair_bytes
                pairs[key] = (s0, s1)
            else:
                temp_vram += s0.vram_bytes
                pairs[key] = (s0,)
        return pairs, temp_vram

    # --- Unified Execution: Eager 1-Ahead + Monolithic CUDA/HIP Graph -------

    def _eval_non_offloaded(self, item: _TableEntry | nn.Module, ids: torch.Tensor) -> torch.Tensor:
        with self._device_ctx():
            if isinstance(item, _TableEntry):
                assert item.resident_tensor is not None
                return eval_resident_weight(item.resident_tensor, ids)
            return eval_standalone_table_module(item, ids)

    def _prepare_staged_ids(
        self, ids: torch.Tensor, num_rows: int, *, capturing: bool
    ) -> tuple[torch.cuda.Stream | None, torch.Tensor, bool, bool]:
        """Prepare `ids` for `GraphStager.stage_table` and fork `_copy_stream_obj` from `comp_obj`."""
        with self._device_ctx():
            comp_obj = (
                torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
            )
            # Eager CPU ids (or >4096-row eager GPU prefill): pass owned CPU int64 directly so
            # Rust validates OOB synchronously and supports arbitrary prefill lengths.
            if not capturing and (ids.device.type == "cpu" or num_rows > _GRAPH_IDS_CAPACITY):
                ids_buf = _normalize_cpu_ids_flat(ids)
                ids_is_i32, ids_owned_cpu = False, True
            else:
                assert self._graph_ids_host is not None
                if (
                    not capturing
                    and comp_obj is not None
                    and self._ids_host_done_event is not None
                    and self._ids_host_has_work
                ):
                    comp_obj.wait_event(self._ids_host_done_event)

                ids_flat = ids.reshape(-1)
                if ids_flat.dtype is torch.int32:
                    ids_is_i32 = True
                    ids_buf = self._graph_ids_host.view(torch.int32)[:num_rows]
                else:
                    ids_is_i32 = False
                    if ids_flat.dtype is not torch.int64:
                        ids_flat = ids_flat.to(torch.int64)
                    ids_buf = self._graph_ids_host[:num_rows]
                ids_buf.copy_(ids_flat, non_blocking=(self.device.type == "cuda"))
                ids_owned_cpu = False

            # Always fork `_copy_stream_obj` AFTER slot allocation & `ids` D2H copy so H2D never
            # races with `CUDACachingAllocator` fresh-block reuse or `ids_buf.copy_` on `comp_obj`.
            if self._copy_stream_obj is not None and self._capture_fork_event is not None:
                assert comp_obj is not None
                self._capture_fork_event.record(comp_obj)
                self._copy_stream_obj.wait_event(self._capture_fork_event)
            return comp_obj, ids_buf, ids_is_i32, ids_owned_cpu

    def _launch_stage(
        self,
        entry: _TableEntry,
        slot: _TableGpuSlot,
        ids_buf: torch.Tensor,
        ids_is_i32: bool,
        ids_owned_cpu: bool,
        num_rows: int,
        copy_s: int,
        host_s: int,
        *,
        capturing: bool,
        wait_reader: bool,
    ) -> None:
        stager, bounce, ids_owner = self._graph_stager, self._graph_bounce, self._graph_ids_host
        assert stager is not None
        assert bounce is not None
        assert ids_owner is not None
        b0, b1 = bounce
        keep_alive: list[object] = [b0, b1, self._raw]
        if not ids_owned_cpu:
            keep_alive.append(ids_owner)
        if capturing:
            keep_alive.extend((slot.backing, slot.wrapped))

        with self._device_ctx():
            if (
                self._copy_stream_obj is not None
                and wait_reader
                and slot.reader_event is not None
            ):
                self._copy_stream_obj.wait_event(slot.reader_event)
            stager.stage_table(
                copy_s,
                host_s,
                self._raw,
                entry.table_id,
                int(ids_buf.data_ptr()),
                ids_is_i32,
                ids_owned_cpu,
                num_rows,
                list(slot.field_ptrs),
                slot.single_dma_nbytes,
                (int(b0.data_ptr()), int(b1.data_ptr())),
                (int(b0.nbytes), int(b1.nbytes)),
                keep_alive,
            )
            if self._copy_stream_obj is not None:
                if not capturing:
                    slot.backing.record_stream(self._copy_stream_obj)
                if slot.ready_event is not None:
                    slot.ready_event.record(self._copy_stream_obj)

    def _yield_staged_slot(
        self,
        entry: _TableEntry,
        slot: _TableGpuSlot,
        ids_shape: tuple[int, ...],
        comp_obj: torch.cuda.Stream | None,
        used_in_scope: set[int],
        *,
        capturing: bool,
        copy_dense_output: bool,
    ) -> Iterator[torch.Tensor]:
        def _finish_reader() -> None:
            suppress = sys.exc_info()[0] is not None
            recorded = False
            with self._device_ctx():
                if comp_obj is not None:
                    cm = contextlib.suppress(BaseException) if suppress else contextlib.nullcontext()
                    with cm:
                        if not capturing:
                            for tensor in slot.owned_gpu_tensors:
                                tensor.record_stream(comp_obj)
                        if slot.reader_event is not None:
                            slot.reader_event.record(comp_obj)
                            recorded = True
            if not capturing and recorded:
                slot.has_reader = True
            used_in_scope.add(id(slot))

        with self._device_ctx():
            if comp_obj is not None and slot.ready_event is not None:
                comp_obj.wait_event(slot.ready_event)
            if entry.quant is not None or copy_dense_output:
                try:
                    base = slot.wrapped.dequantize() if entry.quant is not None else slot.wrapped
                    out = base.reshape((*ids_shape, *entry.row_shape))
                    if entry.quant is None:
                        out = out.clone()
                finally:
                    _finish_reader()
                yield out
                return
            out = slot.wrapped.reshape((*ids_shape, *entry.row_shape))
        try:
            yield out
        finally:
            _finish_reader()

    def _cleanup_pending_staged(
        self,
        staged_by_pos: Mapping[int, _TableGpuSlot],
        comp_obj: torch.cuda.Stream | None,
        *,
        capturing: bool,
        ids_host_used: bool,
        exc_active: bool,
    ) -> None:
        cm = contextlib.suppress(BaseException) if exc_active else contextlib.nullcontext()
        with self._device_ctx():
            for pending_slot in staged_by_pos.values():
                if comp_obj is not None and pending_slot.ready_event is not None:
                    with cm:
                        comp_obj.wait_event(pending_slot.ready_event)
            if (
                not capturing
                and ids_host_used
                and self._copy_stream_obj is not None
                and self._ids_host_done_event is not None
            ):
                with cm:
                    self._ids_host_done_event.record(self._copy_stream_obj)
                    self._ids_host_has_work = True

    def _stream_rows_cpu_fallback(
        self,
        items: Sequence[_TableEntry | nn.Module],
        ids: torch.Tensor,
        ids_shape: tuple[int, ...],
    ) -> Iterator[torch.Tensor]:
        """Pure-CPU fallback when `device='cpu'` is paired with a real CUDA/ROCm `HostStore`."""
        ids_cpu = _normalize_cpu_ids_flat(ids)
        num_rows = int(ids_cpu.numel())
        for item in items:
            if not (isinstance(item, _TableEntry) and item.table_id >= self._pinned_count):
                yield self._eval_non_offloaded(item, ids)
                continue
            slot = self._alloc_gpu_slot(item, num_rows)
            slot.backing.zero_()
            offs = (
                packed_field_offsets([f.row_bytes for f in item.quant.fields], num_rows)[0]
                if item.quant is not None
                else (0,)
            )
            self._raw.gather_packed_i64(
                item.table_id,
                int(ids_cpu.data_ptr()),
                num_rows,
                int(slot.backing.data_ptr()),
                int(slot.backing.nbytes),
                list(offs),
            )
            base = slot.wrapped.dequantize() if item.quant is not None else slot.wrapped
            yield base.reshape((*ids_shape, *item.row_shape))

    def _add_in_flight_vram(self, delta: int) -> None:
        if delta:
            with self._lock:
                self._in_flight_vram_bytes += delta

    def _stream_rows_staged(
        self,
        items: Sequence[_TableEntry | nn.Module],
        ids: torch.Tensor,
        offloaded_positions: Sequence[int],
        *,
        capturing: bool,
        copy_dense_output: bool,
    ) -> Iterator[torch.Tensor]:
        if self._graph_stager is None or self._graph_bounce is None or self._graph_ids_host is None:
            raise RuntimeError("Offloaded offload_tables requires GpuRuntime.supports_host_func.")
        self._graph_stager.check_error()

        ids_shape, num_rows = tuple(int(d) for d in ids.shape), int(ids.numel())
        if capturing and num_rows > int(self._graph_ids_host.numel()):
            raise ValueError(
                f"Captured stream_rows supports at most {int(self._graph_ids_host.numel())} "
                f"rows per graph; got {num_rows}."
            )

        pairs, temp_vram = self._acquire_layout_pairs(
            items, offloaded_positions, num_rows, capturing=capturing
        )
        comp_obj: torch.cuda.Stream | None = None
        ids_host_used, exc_active = False, False
        staged_by_pos: dict[int, _TableGpuSlot] = {}
        self._add_in_flight_vram(temp_vram)
        try:
            comp_obj, ids_buf, ids_is_i32, ids_owned_cpu = self._prepare_staged_ids(
                ids, num_rows, capturing=capturing
            )
            ids_host_used = not ids_owned_cpu
            copy_s, host_s = self._copy_stream(), self._host_stream()
            cursors, used_in_scope = dict.fromkeys(pairs, 0), set[int]()

            def _stage_pos(pos: int) -> None:
                entry = items[pos]
                assert isinstance(entry, _TableEntry)
                pair, cur = pairs[entry.layout_key], cursors[entry.layout_key]
                slot = pair[cur % len(pair)]
                cursors[entry.layout_key] = cur + 1
                self._launch_stage(
                    entry, slot, ids_buf, ids_is_i32, ids_owned_cpu, num_rows, copy_s, host_s,
                    capturing=capturing,
                    wait_reader=(id(slot) in used_in_scope) if capturing else slot.has_reader,
                )
                staged_by_pos[pos] = slot

            # Pipeline 1-ahead: launch only the first offloaded table up front so at most 2 slots
            # (current + next) are ever in flight simultaneously.
            _stage_pos(offloaded_positions[0])
            off_idx = 1
            for pos, item in enumerate(items):
                if not (isinstance(item, _TableEntry) and item.table_id >= self._pinned_count):
                    yield self._eval_non_offloaded(item, ids)
                    continue
                if off_idx < len(offloaded_positions):
                    _stage_pos(offloaded_positions[off_idx])
                    off_idx += 1
                yield from self._yield_staged_slot(
                    item, staged_by_pos.pop(pos), ids_shape, comp_obj, used_in_scope,
                    capturing=capturing, copy_dense_output=copy_dense_output,
                )
        except BaseException:
            exc_active = True
            raise
        finally:
            try:
                self._cleanup_pending_staged(
                    staged_by_pos, comp_obj, capturing=capturing,
                    ids_host_used=ids_host_used, exc_active=exc_active,
                )
            finally:
                self._add_in_flight_vram(-temp_vram)

    def stream_rows(
        self,
        items: Sequence[_TableEntry | nn.Module],
        ids: torch.Tensor,
        *,
        copy_dense_output: bool = False,
    ) -> Generator[torch.Tensor]:
        validate_table_ids(ids)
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

        with self._device_ctx():
            capturing = (
                self._use_graph_stager()
                and self.host.runtime.is_stream_capturing(self._compute_stream())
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
                        if isinstance(item, _TableEntry)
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
                if isinstance(item, _TableEntry) and item.table_id >= self._pinned_count
            ]
            if not offloaded_positions:
                for item in items:
                    yield self._eval_non_offloaded(item, ids)
                return

            if not self._use_graph_stager():
                yield from self._stream_rows_cpu_fallback(items, ids, ids_shape)
                return

            yield from self._stream_rows_staged(
                items, ids, offloaded_positions,
                capturing=capturing, copy_dense_output=copy_dense_output,
            )
        finally:
            with self._lock:
                self._active_depth -= 1

    def lookup_rows(self, entry: _TableEntry, ids: torch.Tensor) -> torch.Tensor:
        gen = self.stream_rows((entry,), ids, copy_dense_output=True)
        try:
            return next(gen)
        finally:
            gen.close()
