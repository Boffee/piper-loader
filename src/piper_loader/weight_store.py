"""Unified 3-tier WeightStore, GpuRuntime, and internal transfer/staging helpers."""

from __future__ import annotations

import contextlib
import ctypes
import math
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch

from . import _core
from ._core import MappedHostBuffer
from .checkpoint import FileSlice, WeightSource

_StageBatchFn = Callable[[Sequence[int], Sequence[int], int, Sequence[object]], None]
_OnTicketFn = Callable[[int, Sequence[torch.Tensor]], None]
_WeightGuard = _core.WeightGuard


def default_ram_budgets() -> tuple[int, int]:
    """Return OS/cgroup/WDDM-derived `(max_pinned_bytes, max_pageable_bytes)`."""
    return _core.py_default_ram_budgets()


def _validate_frozen_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type != "cpu":
        raise ValueError(f"Host tensor must live on CPU; got {tensor.device}.")
    if tensor.requires_grad:
        raise ValueError("Host tensor must be frozen (requires_grad=False).")
    return tensor.detach().contiguous()


def _validate_dst_tensor(dst: torch.Tensor, expected_dev: str, op: str) -> None:
    if dst.device.type != expected_dev:
        raise ValueError(f"{op} destination must live on {expected_dev}; got {dst.device}.")
    if dst.requires_grad:
        raise ValueError(f"{op} destination must not require gradients.")
    if not dst.is_contiguous():
        raise ValueError(f"{op} destination must be contiguous.")


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    """Extract contiguous raw bytes from a frozen CPU tensor (zero-overhead C memcpy)."""
    contig = _validate_frozen_cpu_tensor(tensor)
    if contig.nbytes == 0:
        return b""
    return ctypes.string_at(int(contig.data_ptr()), int(contig.nbytes))


def resolve_device(device: torch.device | str) -> torch.device:
    """Resolve `device`, pinning unindexed `"cuda"` to the concrete current CUDA/HIP index."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return dev


def _device_ctx(
    device: torch.device, *, enabled: bool = True
) -> contextlib.AbstractContextManager[object]:
    """Activate `device` when it is a live CUDA/HIP device and `enabled` is true."""
    return torch.cuda.device(device) if enabled and device.type == "cuda" else contextlib.nullcontext()


def _resolve_cuda_device_index(device: torch.device | str | int | None) -> int | None:
    """Resolve an optional device specification into a concrete CUDA/HIP device index."""
    if device is None:
        return None
    if isinstance(device, bool):
        raise TypeError("device must be a torch.device, str, int, or None; got bool.")
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"device index must be >= 0; got {device}.")
        return device
    dev = resolve_device(device)
    if dev.type == "cuda":
        assert dev.index is not None
        return int(dev.index)
    if dev.type == "cpu":
        return None
    raise ValueError(f"Unsupported device type for WeightStore: {dev}.")


def _current_stream_handle(device: torch.device) -> int:
    """Return opaque CUDA/HIP stream pointer (`0` for CPU/fake devices)."""
    if device.type == "cuda":
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


class GpuRuntime:
    """Runtime-loaded CUDA/ROCm backend or deterministic CPU `fake()` test runtime."""

    _raw: _core.GpuRuntime

    def __init__(self) -> None:
        raise TypeError("Construct GpuRuntime via GpuRuntime.auto(), .cuda(), .hip(), or .fake()")

    @classmethod
    def _from_raw(cls, raw: _core.GpuRuntime) -> GpuRuntime:
        inst = object.__new__(cls)
        inst._raw = raw
        return inst

    @classmethod
    def auto(cls) -> GpuRuntime:
        if getattr(torch.version, "hip", None) is not None:
            return cls._from_raw(_core.GpuRuntime.hip())
        if getattr(torch.version, "cuda", None) is not None:
            return cls._from_raw(_core.GpuRuntime.cuda())
        return cls._from_raw(_core.GpuRuntime.auto())

    @classmethod
    def cuda(cls) -> GpuRuntime:
        return cls._from_raw(_core.GpuRuntime.cuda())

    @classmethod
    def hip(cls) -> GpuRuntime:
        return cls._from_raw(_core.GpuRuntime.hip())

    @classmethod
    def fake(cls) -> GpuRuntime:
        return cls._from_raw(_core.GpuRuntime.fake())

    @property
    def backend(self) -> str:
        return self._raw.backend

    @property
    def supports_host_func(self) -> bool:
        return self._raw.supports_host_func

    def is_stream_capturing(self, stream: int) -> bool:
        return self._raw.is_stream_capturing(stream)

    def stream_query(self, stream: int) -> bool:
        return self._raw.stream_query(stream)

    def device_synchronize(self, device_id: int) -> None:
        self._raw.device_synchronize(device_id)

    def device_can_access_peer(self, device_id: int, peer_device_id: int) -> bool:
        return self._raw.device_can_access_peer(device_id, peer_device_id)

    def device_enable_peer_access(self, device_id: int, peer_device_id: int) -> None:
        self._raw.device_enable_peer_access(device_id, peer_device_id)

    def alloc_mapped_host(self, size: int) -> MappedHostBuffer:
        return self._raw.alloc_mapped_host(size)

    def fake_stats(self) -> dict[str, int]:
        return self._raw.fake_stats()


@dataclass(frozen=True)
class WeightStoreStats:
    pinned_used_bytes: int
    pinned_reserved_bytes: int
    pageable_used_bytes: int
    pageable_reserved_bytes: int
    io_buffer_reserved_bytes: int
    max_pinned_bytes: int
    max_pageable_bytes: int
    num_pinned_entries: int
    num_pageable_entries: int
    pinned_hits: int
    pageable_hits: int
    disk_reads: int
    promotions: int
    demotions: int


class WeightStore:
    """Unified pinned RAM + pageable RAM + NVMe read-only weight store.

    One `WeightStore` instance can be shared across multiple models and 1-4
    local GPUs on a single node.
    """

    def __init__(
        self,
        runtime: GpuRuntime | None = None,
        *,
        max_pinned_bytes: int | None = None,
        max_pageable_bytes: int | None = None,
        chunk_bytes: int = 256 * 1024 * 1024,
        num_io_buffers: int = 4,
        io_buffer_bytes: int = 4 * 1024 * 1024,
        direct_io: bool = True,
    ) -> None:
        resolved_rt = GpuRuntime.auto() if runtime is None else runtime
        self.runtime = resolved_rt
        self._direct_io = bool(direct_io)
        self._raw = _core.WeightStore(
            resolved_rt._raw,
            max_pinned_bytes,
            max_pageable_bytes,
            chunk_bytes,
            num_io_buffers,
            io_buffer_bytes,
            direct_io,
        )
        self._file_cache_lock = threading.RLock()
        self._file_cache: dict[_core.SliceIdentity, int] = {}
        self._wid_to_file_key: dict[int, _core.SliceIdentity] = {}

    def _register(self, source: WeightSource) -> int:
        if isinstance(source, FileSlice):
            return self._raw.register_file_slice(source._raw)
        contig = _validate_frozen_cpu_tensor(source)
        return self._raw.register_cpu_ptr(int(contig.data_ptr()), int(contig.nbytes))

    def _register_cached_file(self, source: FileSlice) -> int:
        """Deduplicate a `FileSlice` by OS identity (non-refcounted store-lifetime entry)."""
        key = source._identity_key()
        with self._file_cache_lock:
            wid = self._file_cache.get(key)
            if wid is None:
                wid = self._register(source)
                self._file_cache[key] = wid
                self._wid_to_file_key[wid] = key
            return wid

    def _register_packed_record(
        self,
        record_stride: int,
        fields: Sequence[tuple[int, WeightSource]],
    ) -> int:
        file_fields: list[tuple[int, _core.TensorSlice]] = []
        mem_fields: list[tuple[int, bytes]] = []
        for offset, src in fields:
            if isinstance(src, FileSlice):
                file_fields.append((offset, src._raw))
            else:
                mem_fields.append((offset, _tensor_to_bytes(src)))
        return self._raw.register_packed_record(record_stride, file_fields, mem_fields)

    def _unregister(self, weight_id: int) -> None:
        """Unregister `weight_id`; production callers only unregister private non-cached IDs."""
        with self._file_cache_lock:
            key = self._wid_to_file_key.pop(weight_id, None)
            if key is not None and self._file_cache.get(key) == weight_id:
                self._file_cache.pop(key, None)
        self._raw.unregister_weight(weight_id)

    def _read_cpu_tensor(
        self,
        weight_id: int,
        *,
        dtype: torch.dtype,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        expected = math.prod(shape) * dtype.itemsize
        actual = self._raw.weight_nbytes(weight_id)
        if actual != expected:
            raise ValueError(
                f"Registered weight size ({actual}B) does not match shape {shape} "
                f"and dtype {dtype} ({expected}B)."
            )
        with torch.inference_mode(False):
            # Zero-init so Rust `&mut [u8]` never observes uninitialized host memory.
            out = torch.zeros(shape, dtype=dtype, device="cpu")
        if expected > 0:
            self._read_cpu_region((weight_id,), out, (0,))
        return out

    def _read_cpu_region(
        self,
        weight_ids: Sequence[int],
        dst: torch.Tensor,
        dst_offsets: Sequence[int],
    ) -> None:
        _validate_dst_tensor(dst, "cpu", "read_cpu_region")
        self._raw.read_cpu_region(
            weight_ids,
            dst_offsets,
            int(dst.data_ptr()),
            int(dst.nbytes),
        )

    def _resolve_gpu_device_id(
        self,
        device: torch.device | str | int | None,
        op: str,
    ) -> int | None:
        if device is None:
            if self.runtime.backend == "fake":
                return None
            return _resolve_cuda_device_index("cuda")
        device_id = _resolve_cuda_device_index(device)
        if self.runtime.backend == "fake":
            if not isinstance(device, int) and device_id is not None:
                raise ValueError(f"{op} cannot target CUDA/HIP device {device!r} on fake runtime.")
            return device_id
        if device_id is None:
            raise ValueError(
                f"{op} requires a CUDA/HIP device on {self.runtime.backend} "
                f"runtime; got {device!r}."
            )
        return device_id

    def _transfer_batch_to_gpu(
        self,
        weight_ids: Sequence[int],
        dst_gpu_ptrs: Sequence[int],
        *,
        stream: int,
        device: torch.device | str | int | None = None,
    ) -> int:
        device_id = self._resolve_gpu_device_id(device, "transfer_batch_to_gpu")
        return self._raw.transfer_batch_to_gpu(
            weight_ids,
            dst_gpu_ptrs,
            stream,
            device_id,
        )

    def _transfer_region_to_gpu(
        self,
        weight_ids: Sequence[int],
        dst: torch.Tensor,
        dst_offsets: Sequence[int],
        *,
        stream: int,
    ) -> int:
        expected_dev = "cpu" if self.runtime.backend == "fake" else "cuda"
        _validate_dst_tensor(dst, expected_dev, "transfer_region_to_gpu")
        device_id = _resolve_cuda_device_index(dst.device)
        return self._raw.transfer_region_to_gpu(
            weight_ids,
            dst_offsets,
            int(dst.data_ptr()),
            int(dst.nbytes),
            stream,
            device_id,
        )

    def _cool_weights(self, weight_ids: Sequence[int]) -> None:
        if weight_ids:
            self._raw.cool_weights(weight_ids)

    def _reserve_pinned_for(self, weight_ids: Sequence[int]) -> None:
        if weight_ids:
            self._raw.reserve_pinned_for(weight_ids)

    def _sync_ticket(
        self,
        ticket: int,
        *,
        device: torch.device | str | int | None = None,
    ) -> None:
        if isinstance(ticket, bool) or not isinstance(ticket, int):
            raise TypeError(f"ticket must be an int; got {type(ticket).__name__}.")
        if ticket < 0:
            raise ValueError(f"ticket must be >= 0; got {ticket}.")
        device_id = self._resolve_gpu_device_id(device, "sync_ticket")
        self._raw.sync_ticket(ticket, device_id)

    def _new_guard(self, device: torch.device) -> _core.WeightGuard:
        dev_id = device.index if device.type == "cuda" else None
        return _core.WeightGuard(self._raw, dev_id)

    def set_budgets(
        self,
        max_pinned_bytes: int,
        max_pageable_bytes: int,
    ) -> None:
        self._raw.set_budgets(max_pinned_bytes, max_pageable_bytes)

    def clear_idle(self) -> None:
        self._raw.clear_idle()

    @property
    def stats(self) -> WeightStoreStats:
        return WeightStoreStats(**self._raw.stats())


# --- Shared internal transfer & staging helpers -----------------------------


def _register_source(store: WeightStore, src: WeightSource, owned_wids: list[int]) -> int:
    """Register `FileSlice` (deduplicated) or CPU `Tensor` (tracked in `owned_wids`)."""
    if isinstance(src, FileSlice):
        return store._register_cached_file(src)
    wid = store._register(src)
    owned_wids.append(wid)
    return wid


def _unregister_wids(
    store: WeightStore,
    wids: Iterable[int],
    *,
    guard: _core.WeightGuard | None = None,
) -> None:
    """Best-effort unregister every `weight_id`, re-raising the first exception."""
    first_err: BaseException | None = None
    for wid in wids:
        try:
            store._unregister(wid)
            if guard is not None:
                guard.untrack_wids((wid,))
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


def _transfer_tensors(
    store: WeightStore,
    wids: Sequence[int],
    bufs: Sequence[torch.Tensor],
    *,
    device: torch.device,
    stream: int,
    ptrs: Sequence[int] | None = None,
    stage_fn: _StageBatchFn | None = None,
    on_ticket: _OnTicketFn | None = None,
) -> int:
    """Transfer `wids` into `bufs` via GraphStager, CPU host read, or batched GPU DMA."""
    if not wids:
        return 0
    if stage_fn is not None:
        resolved_ptrs = ptrs if ptrs is not None else [int(b.data_ptr()) for b in bufs]
        stage_fn(wids, resolved_ptrs, stream, bufs)
        return 0
    if device.type == "cpu" and store.runtime.backend != "fake":
        for wid, buf in zip(wids, bufs, strict=True):
            actual = store._raw.weight_nbytes(wid)
            if actual != int(buf.nbytes):
                raise ValueError(
                    f"Registered weight size ({actual}B) does not match destination buffer "
                    f"size ({int(buf.nbytes)}B)."
                )
            if actual > 0:
                buf.zero_()
                store._read_cpu_region((wid,), buf, (0,))
        return 0
    resolved_ptrs = ptrs if ptrs is not None else [int(b.data_ptr()) for b in bufs]
    ticket = store._transfer_batch_to_gpu(
        wids,
        resolved_ptrs,
        stream=stream,
        device=device,
    )
    if on_ticket is not None and ticket != 0:
        on_ticket(ticket, bufs)
    return ticket


class _StreamPair:
    """Lazily initialized dedicated `(copy, host)` CUDA stream pair for one offloader."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._cuda: tuple[torch.cuda.Stream, torch.cuda.Stream, torch.cuda.Event] | None = None

    @property
    def copy(self) -> torch.cuda.Stream | None:
        return None if self._cuda is None else self._cuda[0]

    def ensure_cuda(self) -> None:
        if self.device.type == "cuda" and self._cuda is None:
            with torch.cuda.device(self.device):
                self._cuda = (
                    torch.cuda.Stream(device=self.device),
                    torch.cuda.Stream(device=self.device),
                    torch.cuda.Event(enable_timing=False),
                )

    def compute_handle(self) -> int:
        return _current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def copy_handle(self) -> int:
        return int(self._cuda[0].cuda_stream) if self._cuda is not None else 2

    def host_handle(self) -> int:
        return int(self._cuda[1].cuda_stream) if self._cuda is not None else 3

    def fork_copy_from_compute(self) -> torch.cuda.Stream | None:
        """Order `self.copy` after the current compute stream via the fork event."""
        if self._cuda is None:
            return None
        copy_s, _, fork_ev = self._cuda
        comp = torch.cuda.current_stream(self.device)
        fork_ev.record(comp)
        copy_s.wait_event(fork_ev)
        return comp

    def sync_all(self) -> None:
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.current_stream(self.device).synchronize()
                if self._cuda is not None:
                    self._cuda[0].synchronize()
                    self._cuda[1].synchronize()


class _StageBuffers:
    """Owns a `GraphStager` paired with two zero-initialized ping-pong staging buffers."""

    def __init__(self, store: WeightStore, device: torch.device) -> None:
        self.store = store
        self.device = device
        self._open: tuple[_core.GraphStager, tuple[torch.Tensor, torch.Tensor]] | None = None

    @property
    def is_open(self) -> bool:
        return self._open is not None

    @property
    def stager(self) -> _core.GraphStager | None:
        return None if self._open is None else self._open[0]

    def open(self, buffer_bytes: int) -> bool:
        if self._open is not None:
            return True
        if not self.store.runtime.supports_host_func:
            return False
        pin = self.device.type == "cuda"
        dev_id = (
            int(self.device.index)
            if self.device.type == "cuda" and self.device.index is not None
            else 0
        )
        with torch.inference_mode(False):
            # Zero-init staging buffers so Rust `&mut [u8]` slices and alignment padding
            # never observe uninitialized memory.
            b0 = torch.zeros((buffer_bytes,), dtype=torch.uint8, pin_memory=pin)
            b1 = torch.zeros((buffer_bytes,), dtype=torch.uint8, pin_memory=pin)
        self._open = (_core.GraphStager(self.store._raw, dev_id), (b0, b1))
        return True

    def buffer_args(
        self,
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
        assert self._open is not None
        b0, b1 = self._open[1]
        return (
            (int(b0.data_ptr()), int(b1.data_ptr())),
            (int(b0.nbytes), int(b1.nbytes)),
            (b0, b1),
        )

    def check_error(self) -> None:
        if self._open is not None:
            self._open[0].check_error()

    def close(self) -> None:
        if self._open is not None:
            # Synchronize and close stager before dropping staging buffers so a failed
            # close retains both for retry and never frees pinned memory during capture.
            self._open[0].close()
            self._open = None
