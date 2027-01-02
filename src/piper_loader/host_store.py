"""Unified 3-tier HostStore and GpuRuntime facades."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

import torch

from . import _core
from ._core import MappedHostBuffer
from .checkpoint import FileTensor, WeightSource


def resolve_default_ram_budgets() -> tuple[int, int]:
    """Return OS/cgroup/WDDM-derived `(max_pinned_bytes, max_pageable_bytes)`."""
    return _core.resolve_default_ram_budgets()


def _validate_frozen_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type != "cpu":
        raise ValueError(f"Host tensor must live on CPU; got {tensor.device}.")
    if tensor.requires_grad:
        raise ValueError("Host tensor must be frozen (requires_grad=False).")
    return tensor.detach().contiguous()


def validate_destination_tensor(
    destination: torch.Tensor,
    expected_device: torch.device,
    label: str,
    *,
    require_uint8: bool = False,
) -> None:
    """Validate that `destination` is a contiguous non-grad tensor within its backing storage."""
    if not isinstance(destination, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor; got {type(destination).__name__}.")
    if destination.device != expected_device:
        raise ValueError(f"{label} must live on {expected_device}; got {destination.device}.")
    if require_uint8 and destination.dtype is not torch.uint8:
        raise ValueError(f"{label} must have dtype torch.uint8; got {destination.dtype}.")
    if destination.requires_grad:
        raise ValueError(f"{label} must not require gradients.")
    if not destination.is_contiguous():
        raise ValueError(f"{label} must be contiguous.")
    nbytes = int(destination.nbytes)
    storage_end = destination.storage_offset() * destination.element_size() + nbytes
    if nbytes > 0 and storage_end > destination.untyped_storage().nbytes():
        raise ValueError(f"{label} exceeds backing storage size.")


def copy_tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Extract contiguous raw bytes from a frozen CPU tensor via single-boundary Rust copy."""
    contiguous = _validate_frozen_cpu_tensor(tensor)
    if contiguous.nbytes == 0:
        return b""
    return _core.copy_host_bytes(int(contiguous.data_ptr()), int(contiguous.nbytes))


def resolve_device(device: torch.device | str) -> torch.device:
    """Resolve `device`, pinning unindexed `"cuda"` to the concrete current CUDA/HIP index."""
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        index = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        return torch.device("cuda", index)
    return resolved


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
    resolved = resolve_device(device)
    if resolved.type == "cuda":
        assert resolved.index is not None
        return int(resolved.index)
    if resolved.type == "cpu":
        return None
    raise ValueError(f"Unsupported device type for HostStore: {resolved}.")


class GpuRuntime:
    """Runtime-loaded CUDA/ROCm backend or deterministic CPU `create_fake()` test runtime."""

    _raw: _core.GpuRuntime

    def __init__(self) -> None:
        raise TypeError(
            "Construct GpuRuntime via GpuRuntime.create_auto(), .create_cuda(), .create_hip(), or .create_fake()"
        )

    @classmethod
    def _from_raw(cls, raw: _core.GpuRuntime) -> GpuRuntime:
        instance = object.__new__(cls)
        instance._raw = raw
        return instance

    @classmethod
    def create_auto(cls) -> GpuRuntime:
        if getattr(torch.version, "hip", None) is not None:
            return cls._from_raw(_core.GpuRuntime.create_hip())
        if getattr(torch.version, "cuda", None) is not None:
            return cls._from_raw(_core.GpuRuntime.create_cuda())
        return cls._from_raw(_core.GpuRuntime.create_auto())

    @classmethod
    def create_cuda(cls) -> GpuRuntime:
        return cls._from_raw(_core.GpuRuntime.create_cuda())

    @classmethod
    def create_hip(cls) -> GpuRuntime:
        return cls._from_raw(_core.GpuRuntime.create_hip())

    @classmethod
    def create_fake(cls) -> GpuRuntime:
        return cls._from_raw(_core.GpuRuntime.create_fake())

    @property
    def backend(self) -> str:
        return self._raw.backend

    def is_stream_capturing(self, stream: int) -> bool:
        return self._raw.is_stream_capturing(stream)

    def is_stream_complete(self, stream: int) -> bool:
        return self._raw.is_stream_complete(stream)

    def synchronize_device(self, device_id: int) -> None:
        self._raw.synchronize_device(device_id)

    def can_access_peer(self, device_id: int, peer_device_id: int) -> bool:
        return self._raw.can_access_peer(device_id, peer_device_id)

    def enable_peer_access(self, device_id: int, peer_device_id: int) -> None:
        self._raw.enable_peer_access(device_id, peer_device_id)

    def allocate_mapped_host(self, size_bytes: int) -> MappedHostBuffer:
        return self._raw.allocate_mapped_host(size_bytes)

    def _get_fake_stats(self) -> dict[str, int]:
        return self._raw.get_fake_stats()


@dataclass(frozen=True)
class HostStoreStats:
    pinned_used_bytes: int
    pinned_reserved_bytes: int
    pageable_used_bytes: int
    pageable_reserved_bytes: int
    max_pinned_bytes: int
    max_pageable_bytes: int
    num_pinned_entries: int
    num_pageable_entries: int
    pinned_hits: int
    pageable_hits: int
    disk_reads: int
    promotions: int
    demotions: int


class HostStore:
    """Unified pinned RAM + pageable RAM + NVMe host store for read-only model weights.

    One `HostStore` instance can be shared across multiple models and 1-4 local GPUs
    on a single node.
    """

    def __init__(
        self,
        runtime: GpuRuntime | None = None,
        *,
        max_pinned_bytes: int | None = None,
        max_pageable_bytes: int | None = None,
        chunk_bytes: int = 256 * 1024 * 1024,
        direct_io: bool = True,
    ) -> None:
        resolved_runtime = GpuRuntime.create_auto() if runtime is None else runtime
        self.runtime = resolved_runtime
        self._direct_io = bool(direct_io)
        self._raw = _core.HostStore(
            resolved_runtime._raw,
            max_pinned_bytes,
            max_pageable_bytes,
            chunk_bytes,
            direct_io,
        )

    def _register(self, source: WeightSource) -> int:
        if isinstance(source, FileTensor):
            return self._raw.register_file_tensor(source._raw)
        contiguous = _validate_frozen_cpu_tensor(source)
        return self._raw.register_cpu_pointer(int(contiguous.data_ptr()), int(contiguous.nbytes))

    def _register_cached_file(self, source: FileTensor) -> int:
        """Deduplicate a `FileTensor` by OS identity atomically inside Rust `HostStore`."""
        return self._raw.register_file_tensor(source._raw, True)

    def _register_packed_record(
        self,
        record_stride_bytes: int,
        fields: Sequence[tuple[int, WeightSource]],
    ) -> int:
        file_fields: list[tuple[int, _core.FileTensor]] = []
        memory_fields: list[tuple[int, int, int]] = []
        keep_alive: list[torch.Tensor] = []
        for offset, source in fields:
            if isinstance(source, FileTensor):
                file_fields.append((offset, source._raw))
            else:
                contiguous = _validate_frozen_cpu_tensor(source)
                keep_alive.append(contiguous)
                memory_fields.append((offset, int(contiguous.data_ptr()), int(contiguous.nbytes)))
        return self._raw.register_packed_record(record_stride_bytes, file_fields, memory_fields)

    def _unregister(self, entry_id: int) -> None:
        """Unregister `entry_id`; production callers only unregister private non-cached IDs."""
        self._raw.unregister_entry(entry_id)

    def _read_cpu_tensor(
        self,
        entry_id: int,
        *,
        dtype: torch.dtype,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        expected = math.prod(shape) * dtype.itemsize
        actual = self._raw.get_entry_bytes(entry_id)
        if actual != expected:
            raise ValueError(
                f"Registered entry size ({actual}B) does not match shape {shape} "
                f"and dtype {dtype} ({expected}B)."
            )
        with torch.inference_mode(False):
            output = torch.empty(shape, dtype=dtype, device="cpu")
        if expected > 0:
            self._read_cpu_region((entry_id,), output, (0,))
        return output

    def _read_cpu_region(
        self,
        entry_ids: Sequence[int],
        destination: torch.Tensor,
        destination_offsets: Sequence[int],
    ) -> None:
        """Read registered entries into a contiguous, initialized CPU `destination` tensor."""
        validate_destination_tensor(destination, torch.device("cpu"), "read_cpu_region destination")
        self._raw.read_cpu_region(
            entry_ids,
            destination_offsets,
            int(destination.data_ptr()),
            int(destination.nbytes),
        )

    def _resolve_gpu_device_id(
        self,
        device: torch.device | str | int | None,
        operation: str,
    ) -> int | None:
        if device is None:
            if self.runtime.backend == "fake":
                return None
            return _resolve_cuda_device_index("cuda")
        device_id = _resolve_cuda_device_index(device)
        if self.runtime.backend == "fake":
            if not isinstance(device, int) and device_id is not None:
                raise ValueError(
                    f"{operation} cannot target CUDA/HIP device {device!r} on fake runtime."
                )
            return device_id
        if device_id is None:
            raise ValueError(
                f"{operation} requires a CUDA/HIP device on {self.runtime.backend} "
                f"runtime; got {device!r}."
            )
        return device_id

    @overload
    def _transfer_batch_to_gpu(
        self,
        entry_ids: Sequence[int],
        destination_gpu_pointers: Sequence[int],
        *,
        stream: int,
        device: torch.device | str | int | None = None,
        pinned_only: Literal[False] = False,
        guard: _core.EntryGuard | None = None,
        keep_alive: Sequence[object] | None = None,
        synchronize: bool = False,
    ) -> int: ...

    @overload
    def _transfer_batch_to_gpu(
        self,
        entry_ids: Sequence[int],
        destination_gpu_pointers: Sequence[int],
        *,
        stream: int,
        device: torch.device | str | int | None = None,
        pinned_only: bool = ...,
        guard: _core.EntryGuard | None = None,
        keep_alive: Sequence[object] | None = None,
        synchronize: bool = False,
    ) -> int | None: ...

    def _transfer_batch_to_gpu(
        self,
        entry_ids: Sequence[int],
        destination_gpu_pointers: Sequence[int],
        *,
        stream: int,
        device: torch.device | str | int | None = None,
        pinned_only: bool = False,
        guard: _core.EntryGuard | None = None,
        keep_alive: Sequence[object] | None = None,
        synchronize: bool = False,
    ) -> int | None:
        device_id = self._resolve_gpu_device_id(device, "transfer_batch_to_gpu")
        return self._raw.transfer_batch_to_gpu(
            entry_ids,
            destination_gpu_pointers,
            stream,
            device_id,
            pinned_only,
            guard,
            keep_alive,
            synchronize,
        )

    def _is_all_pinned(self, entry_ids: Sequence[int]) -> bool:
        return self._raw.is_all_pinned(entry_ids)

    def _cool_entries(self, entry_ids: Sequence[int]) -> None:
        if entry_ids:
            self._raw.cool_entries(entry_ids)

    def _reserve_pinned_for(self, entry_ids: Sequence[int]) -> None:
        if entry_ids:
            self._raw.reserve_pinned_for(entry_ids)

    def _synchronize_ticket(
        self,
        ticket: int,
        *,
        device: torch.device | str | int | None = None,
    ) -> None:
        if isinstance(ticket, bool) or not isinstance(ticket, int):
            raise TypeError(f"ticket must be an int; got {type(ticket).__name__}.")
        if ticket < 0:
            raise ValueError(f"ticket must be >= 0; got {ticket}.")
        device_id = self._resolve_gpu_device_id(device, "synchronize_ticket")
        self._raw.synchronize_ticket(ticket, device_id)

    def _create_guard(self, device: torch.device) -> _core.EntryGuard:
        resolved = resolve_device(device)
        device_id = resolved.index if resolved.type == "cuda" else None
        return _core.EntryGuard(self._raw, device_id)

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
        return HostStoreStats(*self._raw.stats)
