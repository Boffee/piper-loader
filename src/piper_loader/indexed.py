"""Batched and async dim-0 `index_select` over single or sharded disk-backed `FileSlice`s."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import torch

from . import _core
from .checkpoint import FileSlice, torch_dtype_from_name
from .host_store import (
    GpuRuntime,
    HostStore,
    TicketRing,
    current_stream_handle,
    resolve_device,
)

_DEFAULT_STAGING_BYTES = 4 * 1024 * 1024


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
    """Disk-backed virtual tensor supporting fast parallel and async `index_select(dim=0)`."""

    def __init__(
        self,
        slices: FileSlice | Sequence[FileSlice],
        *,
        host: HostStore | None = None,
        device: torch.device | str | None = None,
        direct_io: bool = True,
        cache_bytes: int = 0,
        staging_bytes: int = _DEFAULT_STAGING_BYTES,
        tickets: TicketRing | None = None,
    ) -> None:
        shard_list = [slices] if isinstance(slices, FileSlice) else list(slices)
        if not shard_list or not all(isinstance(s, FileSlice) for s in shard_list):
            raise ValueError("slices must be a FileSlice or non-empty Sequence[FileSlice].")
        if not isinstance(direct_io, bool):
            raise TypeError(f"direct_io must be a bool; got {type(direct_io).__name__}.")
        cb = _require_int(cache_bytes, "cache_bytes")
        sb = _require_int(staging_bytes, "staging_bytes")
        if cb < 0:
            raise ValueError(f"cache_bytes must be >= 0; got {cb}.")
        if sb <= 0:
            raise ValueError(f"staging_bytes must be > 0; got {sb}.")

        self.device: torch.device = torch.device("cpu") if device is None else resolve_device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported IndexedFileTensor device: {self.device}.")

        self.host = host
        self.tickets = _resolve_indexed_tickets(self.device, host, tickets)
        if self.device.type == "cuda":
            with self._device_ctx():
                self._copy_stream_obj: torch.cuda.Stream | None = torch.cuda.Stream(device=self.device)
        else:
            self._copy_stream_obj = None

        self._raw = _core.IndexedFileTensor(
            [(s.index._raw, s._raw) for s in shard_list],
            tickets=None if self.tickets is None else self.tickets._raw,
            direct_io=direct_io,
            cache_bytes=cb,
            staging_bytes=sb,
        )
        self._shape: tuple[int, ...] = tuple(self._raw.shape)
        self._row_shape: tuple[int, ...] = self._shape[1:]
        self._dtype: torch.dtype = torch_dtype_from_name(self._raw.dtype)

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

    def numel(self) -> int:
        return math.prod(self._shape)

    def _prepare_out(self, num_rows: int, out: torch.Tensor | None) -> torch.Tensor:
        expected_shape = (num_rows, *self._row_shape)
        if out is None:
            with torch.inference_mode(False), self._device_ctx():
                return torch.empty(expected_shape, dtype=self._dtype, device=self.device)
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"out must be a torch.Tensor; got {type(out).__name__}.")
        _check_strided_storage(out, "out")
        if out.dtype is not self._dtype:
            raise ValueError(f"out dtype {out.dtype} != IndexedFileTensor dtype {self._dtype}.")
        if tuple(out.shape) != expected_shape:
            raise ValueError(f"out shape {tuple(out.shape)} != expected {expected_shape}.")
        if not out.is_contiguous():
            raise ValueError("out tensor must be contiguous.")
        if out.requires_grad:
            raise ValueError("out tensor must not require gradients (requires_grad=False).")
        if out.is_neg() or out.is_conj():
            raise ValueError("out tensor must not be a negated or conjugated view.")
        if out.is_inference() and not torch.is_inference_mode_enabled():
            raise ValueError(
                "out tensor is an inference tensor and cannot be mutated outside inference_mode."
            )
        if out.device.type == "cuda":
            if self.device.type != "cuda" or out.device != self.device:
                raise ValueError(
                    f"out device {out.device} does not match IndexedFileTensor device {self.device}."
                )
        elif out.device.type != "cpu":
            raise ValueError(f"Unsupported out tensor device: {out.device}.")
        return out

    def _use_gpu_dma(self, dst: torch.Tensor) -> bool:
        return dst.device.type == "cuda" or (self.tickets is not None and self.device.type == "cpu")

    def _submit_async(self, idx_cpu: torch.Tensor, dst: torch.Tensor) -> GatherTicket:
        if not self._use_gpu_dma(dst):
            raise ValueError(
                "index_select_async requires a GPU destination or FakeGpuRuntime TicketRing."
            )
        n = int(idx_cpu.numel())
        job = self._raw.index_select_async(
            int(idx_cpu.data_ptr()) if n > 0 else 0,
            n,
            int(dst.data_ptr()) if dst.nbytes > 0 else 0,
            int(dst.nbytes),
            self._copy_stream_handle(),
            self._compute_stream_handle(),
        )
        try:
            if job is not None and dst.device.type == "cuda" and self._copy_stream_obj is not None:
                dst.record_stream(self._copy_stream_obj)
            return GatherTicket._create(self, job, dst)
        except BaseException:
            if job is not None:
                self._abandon(job)
            raise

    def index_select(
        self,
        indices: Sequence[int] | torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Synchronously gather rows at `indices` along `dim=0` into CPU or GPU storage."""
        idx_cpu = _normalize_indices(indices)
        n = int(idx_cpu.numel())
        dst = self._prepare_out(n, out)
        if self._use_gpu_dma(dst):
            return self.wait(self._submit_async(idx_cpu, dst))
        self._raw.index_select_cpu(
            int(idx_cpu.data_ptr()) if n > 0 else 0,
            n,
            int(dst.data_ptr()) if dst.nbytes > 0 else 0,
            int(dst.nbytes),
        )
        return dst

    def index_select_async(
        self,
        indices: Sequence[int] | torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> GatherTicket:
        """Start a non-blocking gather + H2D transfer; call :meth:`wait` before consuming `out`."""
        idx_cpu = _normalize_indices(indices)
        dst = self._prepare_out(int(idx_cpu.numel()), out)
        return self._submit_async(idx_cpu, dst)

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
        self._raw.clear_idle()

    def close(self) -> None:
        self._raw.close()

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
