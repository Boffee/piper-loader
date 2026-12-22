"""Unified 3-tier HostStore and GpuRuntime facades."""

from __future__ import annotations

import ctypes
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from . import _core
from ._core import MappedHostBuffer
from .checkpoint import FileTensor, WeightSource


def default_ram_budgets() -> tuple[int, int]:
    """Return OS/cgroup/WDDM-derived `(max_pinned_bytes, max_pageable_bytes)`."""
    return _core.default_ram_budgets()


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
    raise ValueError(f"Unsupported device type for HostStore: {dev}.")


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

    def is_stream_capturing(self, stream: int) -> bool:
        return self._raw.is_stream_capturing(stream)

    def is_stream_complete(self, stream: int) -> bool:
        return self._raw.is_stream_complete(stream)

    def device_synchronize(self, device_id: int) -> None:
        self._raw.device_synchronize(device_id)

    def device_can_access_peer(self, device_id: int, peer_device_id: int) -> bool:
        return self._raw.device_can_access_peer(device_id, peer_device_id)

    def device_enable_peer_access(self, device_id: int, peer_device_id: int) -> None:
        self._raw.device_enable_peer_access(device_id, peer_device_id)

    def alloc_mapped_host(self, size_bytes: int) -> MappedHostBuffer:
        return self._raw.alloc_mapped_host(size_bytes)

    def _fake_stats(self) -> dict[str, int]:
        return self._raw.fake_stats()


@dataclass(frozen=True)
class HostStoreStats:
    pinned_used_bytes: int
    pinned_reserved_bytes: int
    pageable_used_bytes: int
    pageable_reserved_bytes: int
    state_used_bytes: int
    io_buffer_reserved_bytes: int
    max_pinned_bytes: int
    max_pageable_bytes: int
    num_pinned_entries: int
    num_pageable_entries: int
    num_state_entries: int
    pinned_hits: int
    pageable_hits: int
    disk_reads: int
    promotions: int
    demotions: int


class HostStore:
    """Unified pinned RAM + pageable RAM + NVMe host store for weights and runtime state.

    One `HostStore` instance can be shared across multiple models, `StateCache`s,
    and 1-4 local GPUs on a single node.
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
        self._raw = _core.HostStore(
            resolved_rt._raw,
            max_pinned_bytes,
            max_pageable_bytes,
            chunk_bytes,
            num_io_buffers,
            io_buffer_bytes,
            direct_io,
        )
        self._file_cache_lock = threading.RLock()
        self._file_cache: dict[_core.FileTensorIdentity, int] = {}
        self._entry_id_to_file_key: dict[int, _core.FileTensorIdentity] = {}

    def _register(self, source: WeightSource) -> int:
        if isinstance(source, FileTensor):
            return self._raw.register_file_tensor(source._raw)
        contig = _validate_frozen_cpu_tensor(source)
        return self._raw.register_cpu_ptr(int(contig.data_ptr()), int(contig.nbytes))

    def _register_cached_file(self, source: FileTensor) -> int:
        """Deduplicate a `FileTensor` by OS identity (non-refcounted store-lifetime entry)."""
        key = source._identity_key()
        with self._file_cache_lock:
            entry_id = self._file_cache.get(key)
            if entry_id is None:
                entry_id = self._register(source)
                self._file_cache[key] = entry_id
                self._entry_id_to_file_key[entry_id] = key
            return entry_id

    def _register_packed_record(
        self,
        record_stride_bytes: int,
        fields: Sequence[tuple[int, WeightSource]],
    ) -> int:
        file_fields: list[tuple[int, _core.FileTensor]] = []
        mem_fields: list[tuple[int, bytes]] = []
        for offset, src in fields:
            if isinstance(src, FileTensor):
                file_fields.append((offset, src._raw))
            else:
                mem_fields.append((offset, _tensor_to_bytes(src)))
        return self._raw.register_packed_record(record_stride_bytes, file_fields, mem_fields)

    def _unregister(self, entry_id: int) -> None:
        """Unregister `entry_id`; production callers only unregister private non-cached IDs."""
        with self._file_cache_lock:
            key = self._entry_id_to_file_key.pop(entry_id, None)
            if key is not None and self._file_cache.get(key) == entry_id:
                self._file_cache.pop(key, None)
        self._raw.unregister_entry(entry_id)

    def _read_cpu_tensor(
        self,
        entry_id: int,
        *,
        dtype: torch.dtype,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        expected = math.prod(shape) * dtype.itemsize
        actual = self._raw.entry_bytes(entry_id)
        if actual != expected:
            raise ValueError(
                f"Registered entry size ({actual}B) does not match shape {shape} "
                f"and dtype {dtype} ({expected}B)."
            )
        with torch.inference_mode(False):
            # Zero-init so Rust `&mut [u8]` never observes uninitialized host memory.
            out = torch.zeros(shape, dtype=dtype, device="cpu")
        if expected > 0:
            self._read_cpu_region((entry_id,), out, (0,))
        return out

    def _read_cpu_region(
        self,
        entry_ids: Sequence[int],
        dst: torch.Tensor,
        dst_offsets: Sequence[int],
    ) -> None:
        _validate_dst_tensor(dst, "cpu", "read_cpu_region")
        self._raw.read_cpu_region(
            entry_ids,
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
        entry_ids: Sequence[int],
        dst_gpu_ptrs: Sequence[int],
        *,
        stream: int,
        device: torch.device | str | int | None = None,
    ) -> int:
        device_id = self._resolve_gpu_device_id(device, "transfer_batch_to_gpu")
        return self._raw.transfer_batch_to_gpu(
            entry_ids,
            dst_gpu_ptrs,
            stream,
            device_id,
        )

    def _transfer_region_to_gpu(
        self,
        entry_ids: Sequence[int],
        dst: torch.Tensor,
        dst_offsets: Sequence[int],
        *,
        stream: int,
    ) -> int:
        expected_dev = "cpu" if self.runtime.backend == "fake" else "cuda"
        _validate_dst_tensor(dst, expected_dev, "transfer_region_to_gpu")
        device_id = _resolve_cuda_device_index(dst.device)
        return self._raw.transfer_region_to_gpu(
            entry_ids,
            dst_offsets,
            int(dst.data_ptr()),
            int(dst.nbytes),
            stream,
            device_id,
        )

    def _cool_entries(self, entry_ids: Sequence[int]) -> None:
        if entry_ids:
            self._raw.cool_entries(entry_ids)

    def _reserve_pinned_for(self, entry_ids: Sequence[int]) -> None:
        if entry_ids:
            self._raw.reserve_pinned_for(entry_ids)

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

    def _new_guard(self, device: torch.device) -> _core.EntryGuard:
        dev_id = device.index if device.type == "cuda" else None
        return _core.EntryGuard(self._raw, dev_id)

    def set_budgets(
        self,
        max_pinned_bytes: int,
        max_pageable_bytes: int,
    ) -> None:
        self._raw.set_budgets(max_pinned_bytes, max_pageable_bytes)

    def clear_idle(self) -> None:
        self._raw.clear_idle()

    @property
    def stats(self) -> HostStoreStats:
        return HostStoreStats(**self._raw.stats())
