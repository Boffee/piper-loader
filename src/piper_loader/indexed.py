"""Batched and async dim-0 `index_select` over single or sharded disk-backed `FileSlice` or `QuantizedSpec`."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType, TracebackType
from typing import Self

import torch
from piper_kernels.weights import QuantizedWeight, SlotSpan

from . import _core
from .checkpoint import FileSlice, QuantizedSpec, read_bounded_cpu_slot, torch_dtype_from_name
from .host_store import (
    GpuRuntime,
    HostStore,
    TicketRing,
    current_stream_handle,
    resolve_device,
)

_DEFAULT_STAGING_BYTES = 4 * 1024 * 1024
_FIELD_ALIGN = 64


@dataclass(frozen=True, slots=True)
class IndexedFileTensorStats:
    total_rows: int
    row_bytes: int
    open_files: int
    cache_capacity_rows: int
    cache_cached_rows: int
    cache_hits: int
    cache_misses: int
    cache_evictions: int
    disk_reads: int
    io_ops: int
    deduped_rows: int
    closed: bool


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


@dataclass(frozen=True, slots=True)
class _PreparedOut:
    out: torch.Tensor
    field_tensors: tuple[torch.Tensor, ...]
    single_dma_nbytes: int | None = None


_INT_INDEX_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8}
)


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    return value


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


def _validate_dense_out(
    tensor: torch.Tensor,
    *,
    expected_shape: tuple[int, ...],
    expected_dtype: torch.dtype,
    device: torch.device,
    label: str = "out",
) -> None:
    _check_strided_storage(tensor, label)
    if tensor.dtype is not expected_dtype:
        raise ValueError(f"{label} dtype {tensor.dtype} != IndexedFileTensor dtype {expected_dtype}.")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"{label} shape {tuple(tensor.shape)} != expected {expected_shape}.")
    if not tensor.is_contiguous():
        raise ValueError(f"{label} tensor must be contiguous.")
    if tensor.requires_grad:
        raise ValueError(f"{label} tensor must not require gradients (requires_grad=False).")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{label} tensor must not be a negated or conjugated view.")
    if tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise ValueError(
            f"{label} tensor is an inference tensor and cannot be mutated outside inference_mode."
        )
    if tensor.device.type == "cuda":
        if device.type != "cuda" or tensor.device != device:
            raise ValueError(
                f"{label} device {tensor.device} does not match IndexedFileTensor device {device}."
            )
    elif tensor.device.type == "meta":
        if device.type != "meta":
            raise ValueError(
                f"{label} device {tensor.device} does not match IndexedFileTensor device {device}."
            )
    elif tensor.device.type != "cpu":
        raise ValueError(f"Unsupported {label} tensor device: {tensor.device}.")


def _normalize_indices(indices: Sequence[int] | torch.Tensor) -> torch.Tensor:
    if isinstance(indices, torch.Tensor):
        if indices.device.type != "cpu":
            raise ValueError(f"indices tensor must be on CPU; got {indices.device}.")
        _check_strided_storage(indices, "indices")
        if indices.ndim != 1:
            raise ValueError(f"indices must be 1-D; got shape {tuple(indices.shape)}.")
        if indices.dtype not in _INT_INDEX_DTYPES:
            raise TypeError(f"indices must have an integer dtype; got {indices.dtype}.")
        if (
            indices.dtype is torch.int64
            and indices.is_contiguous()
            and not indices.is_neg()
            and (indices.nbytes == 0 or indices.data_ptr() % 8 == 0)
        ):
            return indices
        idx = indices.detach().to(dtype=torch.int64)
        if idx.is_neg():
            idx = idx.resolve_neg()
        idx = idx.contiguous()
        if idx.nbytes > 0 and idx.data_ptr() % 8 != 0:
            idx = idx.clone()
        return idx
    if isinstance(indices, (str, bytes, bytearray)) or not isinstance(indices, Sequence):
        raise TypeError("indices must be a 1-D CPU integer Tensor or Sequence[int].")
    return torch.tensor([_require_int(x, "index") for x in indices], dtype=torch.int64, device="cpu")


def _resolve_indexed_tickets(
    device: torch.device,
    host: HostStore | None,
    tickets: TicketRing | None,
) -> TicketRing | None:
    if device.type == "cuda":
        if host is not None and host.runtime.backend == "fake":
            raise ValueError("CUDA/HIP IndexedFileTensor requires a real GpuRuntime.")
        if tickets is not None:
            if tickets.runtime.backend == "fake":
                raise ValueError("CUDA/HIP IndexedFileTensor requires a real GpuRuntime TicketRing.")
            if tickets.device_id != device.index:
                raise ValueError(
                    f"CUDA/HIP IndexedFileTensor requires TicketRing bound to {device}; "
                    f"got device_id={tickets.device_id}."
                )
            return tickets
        rt = host.runtime if host is not None else GpuRuntime.auto()
        if rt.backend == "fake":
            raise ValueError("CUDA/HIP IndexedFileTensor requires a real GpuRuntime.")
        return TicketRing(rt, device=device)
    if tickets is not None:
        if tickets.runtime.backend != "fake":
            raise ValueError("CPU IndexedFileTensor only accepts a FakeGpuRuntime TicketRing.")
        return tickets
    if host is not None and host.runtime.backend == "fake":
        return TicketRing(host.runtime, device=device)
    return None


def _packed_field_offsets(fields: Sequence[_QuantizedFieldLayout], num_rows: int) -> tuple[tuple[int, ...], int]:
    offs: list[int] = []
    cursor = 0
    for i, f in enumerate(fields):
        offs.append(cursor)
        end = cursor + num_rows * f.row_bytes
        cursor = (end + _FIELD_ALIGN - 1) & ~(_FIELD_ALIGN - 1) if i + 1 < len(fields) else end
    return tuple(offs), cursor


def _detect_exact_packed_nbytes(
    f_list: Sequence[torch.Tensor],
    out_storage: Mapping[str, torch.Tensor],
    shared_names: Sequence[str],
    offs: tuple[int, ...],
    total_packed: int,
    num_rows: int,
) -> int | None:
    if num_rows == 0 or len(f_list) <= 1:
        return None
    base_storage = f_list[0].untyped_storage()
    base_storage_ptr = int(base_storage.data_ptr())
    base_ptr = int(f_list[0].data_ptr())
    if (
        base_ptr == base_storage_ptr
        and int(base_storage.nbytes()) == total_packed
        and all(
            int(t.untyped_storage().data_ptr()) == base_storage_ptr
            and int(t.untyped_storage().nbytes()) == total_packed
            and int(t.data_ptr()) == base_ptr + off
            for t, off in zip(f_list, offs, strict=True)
        )
        and all(int(out_storage[s].untyped_storage().data_ptr()) != base_storage_ptr for s in shared_names)
    ):
        return total_packed
    return None


def _check_shared_disjoint_from_fields(
    f_list: Sequence[torch.Tensor],
    shared_slots: Mapping[str, torch.Tensor],
) -> None:
    if not shared_slots or (f_list and f_list[0].device.type == "meta"):
        return
    field_ranges = [(int(t.data_ptr()), int(t.data_ptr()) + int(t.nbytes)) for t in f_list if t.nbytes > 0]
    if not field_ranges:
        return
    for sname, st in shared_slots.items():
        if st.numel() == 0:
            continue
        _check_strided_storage(st, f"out.{sname}")
        s_start = int(st.data_ptr())
        max_delta = sum((dim - 1) * stride for dim, stride in zip(st.shape, st.stride(), strict=True))
        s_end = s_start + (max_delta + 1) * st.element_size()
        for f_start, f_end in field_ranges:
            if s_start < f_end and f_start < s_end:
                raise ValueError(f"out.{sname} overlaps writable per-row output storage.")


def _inspect_quantized_shard(
    spec: QuantizedSpec,
) -> tuple[list[_QuantizedFieldLayout], dict[str, FileSlice], dict[str, torch.Tensor], dict[str, object]]:
    if spec.needs_transcode:
        raise ValueError(
            f"QuantizedSpec specifies active_type={spec.resolved_active_type.__name__} != "
            f"wrapper_type={spec.wrapper_type.__name__}; IndexedFileTensor wraps weights zero-copy."
        )
    if spec.ndim < 1 or spec.shape[0] <= 0:
        raise ValueError(f"QuantizedSpec shards must have ndim >= 1 and >= 1 row; got shape {spec.shape}.")
    shard_rows = int(spec.shape[0])
    shell = spec.to_meta()
    cpu_slots = spec._validate_cpu_slots()
    plan0 = shell.row_slice_plan(0, 1, cpu_slots=cpu_slots or None)
    plan1 = shell.row_slice_plan(1, 2, cpu_slots=cpu_slots or None) if shard_rows >= 2 else None
    if plan1 is not None and (
        plan1.slots.keys() != plan0.slots.keys() or dict(plan1.metadata) != dict(plan0.metadata)
    ):
        raise ValueError("IndexedFileTensor only supports fixed-row QuantizedSpec with uniform metadata.")

    fields: list[_QuantizedFieldLayout] = []
    slices: dict[str, FileSlice] = {}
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
                f"IndexedFileTensor only supports fixed-row QuantizedSpec (slot {slot_name!r} is not fixed-row)."
            )
        slot_row_shape = tuple(int(d) for d in span0.shape[1:])
        slot_row_elems = math.prod(slot_row_shape)
        if plan1 is not None and plan1.slots.get(slot_name) != SlotSpan(slot_row_elems, span0.shape):
            raise ValueError(
                f"IndexedFileTensor only supports fixed-row QuantizedSpec (slot {slot_name!r} has variable stride)."
            )
        if not isinstance(src, FileSlice):
            raise ValueError(
                f"IndexedFileTensor requires disk-backed FileSlice for per-row slot {slot_name!r}; "
                f"got {type(src).__name__}."
            )
        if tuple(src.shape) != (shard_rows, *slot_row_shape):
            raise ValueError(
                f"IndexedFileTensor only supports fixed-row QuantizedSpec (slot {slot_name!r} shape "
                f"{tuple(src.shape)} != expected {(shard_rows, *slot_row_shape)})."
            )
        fields.append(
            _QuantizedFieldLayout(
                name=slot_name,
                dtype=src.dtype,
                row_shape=slot_row_shape,
                row_bytes=slot_row_elems * src.dtype.itemsize,
            )
        )
        slices[slot_name] = src
    if not fields:
        raise ValueError("QuantizedSpec must have at least one per-row storage slot.")
    return fields, slices, shared, dict(plan0.metadata)


def _parse_quantized_shards(
    specs: Sequence[QuantizedSpec],
) -> tuple[
    list[list[_core.TensorSlice]],
    tuple[int, ...],
    torch.dtype,
    type[QuantizedWeight],
    dict[str, object],
    tuple[_QuantizedFieldLayout, ...],
    dict[str, torch.Tensor],
]:
    fields0, slices0, shared_cpu, meta0 = _inspect_quantized_shard(specs[0])
    wrapper_type = specs[0].wrapper_type
    logical_dtype = specs[0].dtype
    logical_row_shape = tuple(int(d) for d in specs[0].shape[1:])
    total_rows = int(specs[0].shape[0])
    per_field_shards: dict[str, list[FileSlice]] = {f.name: [slices0[f.name]] for f in fields0}

    for idx, sp in enumerate(specs[1:], start=1):
        if (
            sp.wrapper_type is not wrapper_type
            or sp.dtype is not logical_dtype
            or tuple(int(d) for d in sp.shape[1:]) != logical_row_shape
        ):
            raise ValueError(f"QuantizedSpec shard {idx} type/dtype/trailing shape does not match shard 0.")
        f_i, s_i, sh_i, meta_i = _inspect_quantized_shard(sp)
        if f_i != fields0 or meta_i != meta0 or sh_i.keys() != shared_cpu.keys():
            raise ValueError(f"QuantizedSpec shard {idx} storage layout/metadata does not match shard 0.")
        for sname, sval in sh_i.items():
            ref = shared_cpu[sname]
            if sval.dtype is not ref.dtype or sval.shape != ref.shape or not torch.equal(sval, ref):
                raise ValueError(f"QuantizedSpec shard {idx} shared slot {sname!r} does not match shard 0.")
        for f in fields0:
            per_field_shards[f.name].append(s_i[f.name])
        total_rows += int(sp.shape[0])

    raw_fields = [[s._raw for s in per_field_shards[f.name]] for f in fields0]
    return raw_fields, (total_rows, *logical_row_shape), logical_dtype, wrapper_type, meta0, tuple(fields0), shared_cpu


class GatherTicket:
    """In-flight handle returned by :meth:`IndexedFileTensor.index_select_async`.

    Keeps `out` alive across background disk I/O and async H2D DMA; if dropped
    unawaited, drains the job and host-syncs the DMA before releasing `out`.
    """

    __slots__ = ("_job", "_out", "_table", "_waited")

    _table: IndexedFileTensor
    _job: _core.GatherJob | None
    _out: torch.Tensor
    _waited: bool

    def __init__(self) -> None:
        raise TypeError("Obtain GatherTicket from IndexedFileTensor.index_select_async()")

    @classmethod
    def _create(
        cls,
        table: IndexedFileTensor,
        job: _core.GatherJob | None,
        out: torch.Tensor,
    ) -> GatherTicket:
        inst = object.__new__(cls)
        inst._table = table
        inst._job = job
        inst._out = out
        inst._waited = job is None
        return inst

    @property
    def out(self) -> torch.Tensor:
        return self._out

    def wait(self) -> torch.Tensor:
        """Wait for the async gather to enqueue and order `compute_stream` after H2D."""
        return self._table.wait(self)

    def __del__(self) -> None:
        if getattr(self, "_waited", True):
            return
        job = getattr(self, "_job", None)
        table = getattr(self, "_table", None)
        self._waited = True
        if job is not None and table is not None:
            # Avoid module-global lookups (`contextlib`) that may be None during Py_FinalizeEx.
            try:  # noqa: SIM105
                table._abandon(job)
            except Exception:
                pass


class IndexedFileTensor:
    """Disk-backed virtual tensor supporting fast parallel and async `index_select(dim=0)`.

    Accepts single or dim-0 sharded :class:`FileSlice`s or fixed-row :class:`QuantizedSpec`s.
    """

    def __init__(
        self,
        slices: FileSlice | QuantizedSpec | Sequence[FileSlice] | Sequence[QuantizedSpec],
        *,
        host: HostStore | None = None,
        device: torch.device | str | None = None,
        direct_io: bool = True,
        cache_bytes: int = 0,
        staging_bytes: int = _DEFAULT_STAGING_BYTES,
        tickets: TicketRing | None = None,
    ) -> None:
        raw_list = [slices] if isinstance(slices, (FileSlice, QuantizedSpec)) else list(slices)
        if not raw_list:
            raise ValueError("slices must be a FileSlice/QuantizedSpec or non-empty sequence thereof.")
        is_quant = all(isinstance(s, QuantizedSpec) for s in raw_list)
        if not is_quant and not all(isinstance(s, FileSlice) for s in raw_list):
            raise ValueError(
                "slices must contain only FileSlice or only QuantizedSpec items (cannot mix types)."
            )
        if not isinstance(direct_io, bool):
            raise TypeError(f"direct_io must be a bool; got {type(direct_io).__name__}.")
        cb = _require_int(cache_bytes, "cache_bytes")
        sb = _require_int(staging_bytes, "staging_bytes")
        if cb < 0:
            raise ValueError(f"cache_bytes must be >= 0; got {cb}.")
        if sb <= 0:
            raise ValueError(f"staging_bytes must be > 0; got {sb}.")

        self.device: torch.device = torch.device("cpu") if device is None else resolve_device(device)
        if self.device.type not in ("cpu", "cuda", "meta"):
            raise ValueError(f"Unsupported IndexedFileTensor device: {self.device}.")

        self.host = host
        self.tickets = _resolve_indexed_tickets(self.device, host, tickets)
        if self.device.type == "cuda":
            with self._device_ctx():
                self._copy_stream_obj: torch.cuda.Stream | None = torch.cuda.Stream(device=self.device)
        else:
            self._copy_stream_obj = None

        self._quant: _QuantizedTableLayout | None = None
        self._shared_dev: Mapping[str, torch.Tensor] | None = None
        if is_quant:
            q_specs = [s for s in raw_list if isinstance(s, QuantizedSpec)]
            raw_fields, logical_shape, logical_dtype, wtype, meta0, q_fields, shared_cpu = (
                _parse_quantized_shards(q_specs)
            )
            with torch.inference_mode(False):
                shared_cpu_clean = {k: v.detach().to(device="cpu", copy=True) for k, v in shared_cpu.items()}
            self._raw = _core.IndexedFileTensor(
                raw_fields,
                tickets=None if self.tickets is None else self.tickets._raw,
                direct_io=direct_io,
                cache_bytes=cb,
                staging_bytes=sb,
            )
            self._quant = _QuantizedTableLayout(
                wrapper_type=wtype,
                metadata=MappingProxyType(meta0),
                fields=q_fields,
                shared_cpu=MappingProxyType(shared_cpu_clean),
            )
            self._shape: tuple[int, ...] = logical_shape
            self._row_shape: tuple[int, ...] = logical_shape[1:]
            self._dtype: torch.dtype = logical_dtype
        else:
            f_slices = [s for s in raw_list if isinstance(s, FileSlice)]
            self._raw = _core.IndexedFileTensor(
                [[s._raw for s in f_slices]],
                tickets=None if self.tickets is None else self.tickets._raw,
                direct_io=direct_io,
                cache_bytes=cb,
                staging_bytes=sb,
            )
            self._shape = tuple(self._raw.shape)
            self._row_shape = self._shape[1:]
            self._dtype = torch_dtype_from_name(self._raw.dtype)

    def _device_ctx(self) -> contextlib.AbstractContextManager[object]:
        return torch.cuda.device(self.device) if self.device.type == "cuda" else contextlib.nullcontext()

    def _copy_stream_handle(self) -> int:
        return int(self._copy_stream_obj.cuda_stream) if self._copy_stream_obj is not None else 2

    def _compute_stream_handle(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def row_bytes(self) -> int:
        return self._raw.row_bytes

    @property
    def staging_rows(self) -> int:
        return self._raw.staging_rows

    @property
    def vram_bytes(self) -> int:
        if self._shared_dev is None or self.device.type not in ("cuda", "meta"):
            return 0
        return sum(int(v.nbytes) for v in self._shared_dev.values())

    def numel(self) -> int:
        return math.prod(self._shape)

    def _ensure_shared_dev(self) -> Mapping[str, torch.Tensor]:
        if self._shared_dev is not None:
            return self._shared_dev
        assert self._quant is not None
        with torch.inference_mode(False), self._device_ctx():
            if self.device.type == "meta":
                shared_dev = {
                    k: torch.empty(tuple(v.shape), dtype=v.dtype, device="meta")
                    for k, v in self._quant.shared_cpu.items()
                }
            else:
                shared_dev = {
                    k: v.to(device=self.device, copy=True) for k, v in self._quant.shared_cpu.items()
                }
                if (
                    self.device.type == "cuda"
                    and shared_dev
                    and type(next(iter(shared_dev.values()))) is torch.Tensor
                    and torch.cuda.is_available()
                ):
                    torch.cuda.current_stream(self.device).synchronize()
        self._shared_dev = MappingProxyType(shared_dev)
        return self._shared_dev

    def _alloc_quantized_out(
        self,
        q: _QuantizedTableLayout,
        num_rows: int,
        offs: tuple[int, ...],
        total_packed: int,
    ) -> _PreparedOut:
        shared_dev = self._ensure_shared_dev()
        with torch.inference_mode(False), self._device_ctx():
            backing = torch.empty((total_packed,), dtype=torch.uint8, device=self.device)
            views: dict[str, torch.Tensor] = {}
            f_list: list[torch.Tensor] = []
            for f, off in zip(q.fields, offs, strict=True):
                nbytes = num_rows * f.row_bytes
                v = (
                    torch.empty((0, *f.row_shape), dtype=f.dtype, device=self.device)
                    if num_rows == 0
                    else backing[off : off + nbytes].view(f.dtype).view(num_rows, *f.row_shape)
                )
                views[f.name] = v
                f_list.append(v)
            views.update(shared_dev)
            wrapped = q.wrapper_type.from_storage(views, q.metadata)
        single_dma = total_packed if (num_rows > 0 and len(f_list) > 1 and self.device.type != "meta") else None
        return _PreparedOut(wrapped, tuple(f_list), single_dma)

    def _prepare_quantized_out(
        self,
        q: _QuantizedTableLayout,
        num_rows: int,
        out: torch.Tensor | None,
    ) -> _PreparedOut:
        offs, total_packed = _packed_field_offsets(q.fields, num_rows)
        if out is None:
            return self._alloc_quantized_out(q, num_rows, offs, total_packed)

        shared_dev = self._ensure_shared_dev()
        if type(out) is not q.wrapper_type:
            raise TypeError(f"out must be a {q.wrapper_type.__name__}; got {type(out).__name__}.")
        if out.requires_grad:
            raise ValueError("out tensor must not require gradients (requires_grad=False).")
        if out.is_inference() and not torch.is_inference_mode_enabled():
            raise ValueError(
                "out tensor is an inference tensor and cannot be mutated outside inference_mode."
            )
        out_storage, out_meta = out.as_storage()
        if dict(out_meta) != dict(q.metadata):
            raise ValueError(f"out metadata {dict(out_meta)} != expected {dict(q.metadata)}.")
        expected_keys = {f.name for f in q.fields} | set(shared_dev)
        if set(out_storage) != expected_keys:
            raise ValueError(f"out storage keys {sorted(out_storage)} != expected {sorted(expected_keys)}.")

        f_list = []
        for f in q.fields:
            t = out_storage[f.name]
            _validate_dense_out(
                t,
                expected_shape=(num_rows, *f.row_shape),
                expected_dtype=f.dtype,
                device=self.device,
                label=f"out.{f.name}",
            )
            f_list.append(t)
        out_dev = f_list[0].device
        if any(t.device != out_dev for t in f_list[1:]):
            raise ValueError("All per-row field tensors in out must reside on the same device.")
        shared_out = {sname: out_storage[sname] for sname in shared_dev}
        for sname, ref_dev in shared_dev.items():
            st = shared_out[sname]
            ref_cpu = q.shared_cpu[sname]
            if st is not ref_dev and (
                st.device != out_dev
                or st.dtype is not ref_cpu.dtype
                or tuple(st.shape) != tuple(ref_cpu.shape)
                or (out_dev.type != "meta" and not torch.equal(st.detach().cpu(), ref_cpu))
            ):
                raise ValueError(f"out.{sname} does not match IndexedFileTensor shared slot.")
            if st.device != out_dev:
                raise ValueError(f"out.{sname} device {st.device} != out field device {out_dev}.")
        _check_shared_disjoint_from_fields(f_list, shared_out)

        single_dma = (
            _detect_exact_packed_nbytes(f_list, out_storage, tuple(shared_dev), offs, total_packed, num_rows)
            if self._use_gpu_dma(f_list[0])
            else None
        )
        return _PreparedOut(out, tuple(f_list), single_dma)

    def _prepare_out(self, num_rows: int, out: torch.Tensor | None) -> _PreparedOut:
        q = self._quant
        if self.is_closed:
            raise RuntimeError("IndexedFileTensor is closed")
        if q is not None:
            return self._prepare_quantized_out(q, num_rows, out)
        expected_shape = (num_rows, *self._row_shape)
        if out is None:
            with torch.inference_mode(False), self._device_ctx():
                dst = torch.empty(expected_shape, dtype=self._dtype, device=self.device)
        else:
            if not isinstance(out, torch.Tensor) or isinstance(out, QuantizedWeight):
                raise TypeError(f"out must be a dense torch.Tensor; got {type(out).__name__}.")
            _validate_dense_out(out, expected_shape=expected_shape, expected_dtype=self._dtype, device=self.device)
            dst = out
        return _PreparedOut(dst, (dst,))

    def _use_gpu_dma(self, dst: torch.Tensor) -> bool:
        return dst.device.type == "cuda" or (self.tickets is not None and self.device.type == "cpu")

    def _submit_async(self, idx_cpu: torch.Tensor, prep: _PreparedOut) -> GatherTicket:
        first_field = prep.field_tensors[0]
        if first_field.device.type == "meta":
            return GatherTicket._create(self, None, prep.out)
        if not self._use_gpu_dma(first_field):
            raise ValueError(
                "index_select_async requires a GPU destination or FakeGpuRuntime TicketRing."
            )
        n = int(idx_cpu.numel())
        job = self._raw.index_select_async_fields(
            int(idx_cpu.data_ptr()) if n > 0 else 0,
            n,
            [int(t.data_ptr()) if t.nbytes > 0 else 0 for t in prep.field_tensors],
            [int(t.nbytes) for t in prep.field_tensors],
            prep.single_dma_nbytes,
            self._copy_stream_handle(),
            self._compute_stream_handle(),
        )
        try:
            if job is not None and first_field.device.type == "cuda" and self._copy_stream_obj is not None:
                seen_storages: set[int] = set()
                for t in prep.field_tensors:
                    sptr = int(t.untyped_storage().data_ptr())
                    if sptr not in seen_storages:
                        seen_storages.add(sptr)
                        t.record_stream(self._copy_stream_obj)
            return GatherTicket._create(self, job, prep.out)
        except BaseException:
            if job is not None:
                self._abandon(job)
            raise

    def alloc_staging(self, n_rows: int) -> torch.Tensor:
        """Allocate a reusable output staging buffer (`QuantizedWeight` if quantized, dense `Tensor` otherwise)."""
        count = _require_int(n_rows, "n_rows")
        if count < 0:
            raise ValueError(f"n_rows must be >= 0; got {count}.")
        return self._prepare_out(count, None).out

    def materialize(
        self,
        staging: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dequantize a staged `QuantizedWeight` (or return a dense staging tensor zero-copy)."""
        if self.is_closed:
            raise RuntimeError("IndexedFileTensor is closed")
        q = self._quant
        if q is not None:
            if type(staging) is not q.wrapper_type:
                raise TypeError(
                    f"staging must be a {q.wrapper_type.__name__}; got {type(staging).__name__}."
                )
            decoded = (
                torch.empty(tuple(int(d) for d in staging.shape), dtype=self._dtype, device="meta")
                if staging.device.type == "meta"
                else staging.dequantize()
            )
            if out is None:
                return decoded
            _validate_dense_out(
                out,
                expected_shape=tuple(int(d) for d in decoded.shape),
                expected_dtype=self._dtype,
                device=staging.device,
                label="out",
            )
            if out.device.type != "meta":
                out.copy_(decoded)
            return out

        if not isinstance(staging, torch.Tensor) or isinstance(staging, QuantizedWeight):
            raise TypeError(f"staging must be a dense torch.Tensor; got {type(staging).__name__}.")
        if staging.dtype is not self._dtype:
            raise ValueError(f"staging dtype {staging.dtype} != table dtype {self._dtype}.")
        if staging.ndim != self.ndim or tuple(int(d) for d in staging.shape[1:]) != self._row_shape:
            raise ValueError(
                f"staging shape {tuple(staging.shape)} does not match table row shape {self._row_shape}."
            )
        if out is None:
            return staging
        _validate_dense_out(
            out,
            expected_shape=tuple(int(d) for d in staging.shape),
            expected_dtype=self._dtype,
            device=staging.device,
            label="out",
        )
        same_buffer = out is staging or (
            not torch.compiler.is_compiling()
            and staging.is_contiguous()
            and out.numel() > 0
            and int(out.data_ptr()) == int(staging.data_ptr())
        )
        if out.device.type != "meta" and not same_buffer:
            out.copy_(staging)
        return out

    def gather(self, indices: Sequence[int] | torch.Tensor) -> torch.Tensor:
        """Synchronously gather `indices` onto `self.device` and dequantize if quantized."""
        return self.materialize(self.index_select(indices))

    def index_select(
        self,
        indices: Sequence[int] | torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Synchronously gather rows at `indices` along `dim=0` into CPU, GPU, or `meta` storage."""
        idx_cpu = _normalize_indices(indices)
        n = int(idx_cpu.numel())
        prep = self._prepare_out(n, out)
        if prep.field_tensors[0].device.type == "meta":
            return prep.out
        if self._use_gpu_dma(prep.field_tensors[0]):
            return self.wait(self._submit_async(idx_cpu, prep))
        self._raw.index_select_cpu_fields(
            int(idx_cpu.data_ptr()) if n > 0 else 0,
            n,
            [int(t.data_ptr()) if t.nbytes > 0 else 0 for t in prep.field_tensors],
            [int(t.nbytes) for t in prep.field_tensors],
        )
        return prep.out

    def index_select_async(
        self,
        indices: Sequence[int] | torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> GatherTicket:
        """Start a non-blocking gather + H2D transfer; call :meth:`wait` before consuming `out`."""
        idx_cpu = _normalize_indices(indices)
        prep = self._prepare_out(int(idx_cpu.numel()), out)
        return self._submit_async(idx_cpu, prep)

    def wait(self, ticket: GatherTicket) -> torch.Tensor:
        """Wait for an async gather to enqueue and order `compute_stream` after H2D."""
        if not isinstance(ticket, GatherTicket) or ticket._table is not self:
            raise ValueError("ticket does not belong to this IndexedFileTensor.")
        if ticket._waited or ticket._job is None:
            return ticket._out
        comp_s = self._compute_stream_handle()
        self._raw.wait(ticket._job, comp_s)
        ticket._waited = True
        return ticket._out

    def _abandon(self, job: _core.GatherJob) -> None:
        self._raw.abandon(job)

    @property
    def stats(self) -> IndexedFileTensorStats:
        return IndexedFileTensorStats(**self._raw.stats())

    @property
    def is_closed(self) -> bool:
        return bool(self._raw.stats()["closed"])

    def clear_idle(self) -> None:
        """Clear cached rows and release idle pinned staging buffers while keeping shard files open."""
        if self._shared_dev is not None:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            self._shared_dev = None
        self._raw.clear_idle()

    def close(self) -> None:
        if self._shared_dev is not None:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            self._shared_dev = None
        self._raw.close()
        self._quant = None

    def __del__(self) -> None:
        raw = getattr(self, "_raw", None)
        if raw is not None:
            # Avoid module-global lookups (`contextlib`) that may be None during Py_FinalizeEx.
            try:  # noqa: SIM105
                raw.close()
            except Exception:
                pass

    def __enter__(self) -> Self:
        if self.is_closed:
            raise RuntimeError("IndexedFileTensor has been closed.")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.close()
