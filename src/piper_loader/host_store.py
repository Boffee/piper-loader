"""Unified 3-tier HostStore, GpuRuntime, and TicketRing Python facades."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from . import _core
from .checkpoint import FileSlice, WeightSource


def default_host_budgets() -> tuple[int, int]:
    """Return OS/cgroup/WDDM-derived `(max_pinned_bytes, max_private_bytes)`."""
    return _core.py_default_host_budgets()


def tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    """Extract contiguous raw bytes from a frozen CPU tensor (zero-overhead C memcpy)."""
    if tensor.device.type != "cpu":
        raise ValueError(f"Host tensor must live on CPU; got {tensor.device}.")
    if tensor.requires_grad:
        raise ValueError("Host tensor must be frozen (requires_grad=False).")
    contig = tensor.detach().contiguous()
    if contig.nbytes == 0:
        return b""
    return ctypes.string_at(int(contig.data_ptr()), int(contig.nbytes))


def current_stream_handle(device: torch.device) -> int:
    """Return opaque CUDA/HIP stream pointer (`0` for CPU/fake devices)."""
    if device.type == "cuda":
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


class GpuRuntime:
    """Runtime-loaded CUDA/ROCm backend or deterministic CPU `fake()` test runtime."""

    def __init__(self, raw: _core.GpuRuntime) -> None:
        self._raw = raw

    @classmethod
    def auto(cls) -> GpuRuntime:
        if getattr(torch.version, "hip", None) is not None:
            return cls(_core.GpuRuntime.hip())
        if getattr(torch.version, "cuda", None) is not None:
            return cls(_core.GpuRuntime.cuda())
        return cls(_core.GpuRuntime.auto())

    @classmethod
    def cuda(cls) -> GpuRuntime:
        return cls(_core.GpuRuntime.cuda())

    @classmethod
    def hip(cls) -> GpuRuntime:
        return cls(_core.GpuRuntime.hip())

    @classmethod
    def fake(cls) -> GpuRuntime:
        return cls(_core.GpuRuntime.fake())

    @property
    def backend(self) -> str:
        return self._raw.backend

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

    def alloc_mapped_host(self, size: int) -> _core.MappedHostBuffer:
        return self._raw.alloc_mapped_host(size)

    def fake_stats(self) -> dict[str, int]:
        return self._raw.fake_stats()


class TicketRing:
    """Monotonic deli-ticket GPU event ring shared by one device's loaders."""

    def __init__(self, runtime: GpuRuntime, *, capacity: int = 256) -> None:
        self.runtime = runtime
        self._raw = _core.TicketRing(runtime._raw, capacity)

    def stamp(self, stream: int) -> int:
        return self._raw.stamp(stream)

    def wait_on_stream(self, stream: int, ticket: int) -> None:
        self._raw.wait_on_stream(stream, ticket)

    def sync_host(self, ticket: int) -> None:
        self._raw.sync_host(ticket)

    def sync_all(self) -> None:
        self._raw.sync_all()

    def is_complete(self, ticket: int) -> bool:
        return self._raw.is_complete(ticket)


@dataclass(frozen=True, slots=True)
class HostStoreStats:
    pinned_used_bytes: int
    pinned_reserved_bytes: int
    private_used_bytes: int
    private_reserved_bytes: int
    bounce_bytes: int
    max_pinned_bytes: int
    max_private_bytes: int
    tier2a_entries: int
    tier2b_entries: int
    tier2a_hits: int
    tier2b_hits: int
    disk_reads: int
    promotions: int
    demotions: int


class HostStore:
    """Unified Tier 2a (portable pinned) + Tier 2b (private) + NVMe Bounce store.

    One `HostStore` instance can be shared across multiple models (DiTs, LLMs,
    MoEs, LoRAs) and 1-4 local GPUs (SP/TP/EP) on a single node.
    """

    def __init__(
        self,
        runtime: GpuRuntime | None = None,
        *,
        max_pinned_bytes: int | None = None,
        max_private_bytes: int | None = None,
        slab_bytes: int = 64 * 1024 * 1024,
        bounce_slots: int = 4,
        bounce_slot_bytes: int = 4 * 1024 * 1024,
        enable_direct_io: bool = True,
    ) -> None:
        resolved_rt = GpuRuntime.auto() if runtime is None else runtime
        self.runtime = resolved_rt
        self._raw = _core.HostStore(
            resolved_rt._raw,
            max_pinned_bytes,
            max_private_bytes,
            slab_bytes,
            bounce_slots,
            bounce_slot_bytes,
            enable_direct_io,
        )
        self._source_cache: dict[tuple[object, ...], int] = {}

    def register(self, source: WeightSource) -> int:
        """Register a :class:`FileSlice` or frozen CPU `torch.Tensor` and return its `weight_id`."""
        if isinstance(source, FileSlice):
            return self._raw.register_file_slice(source.index._raw, source._raw)
        if source.device.type != "cpu":
            raise ValueError(f"Host tensor must live on CPU; got {source.device}.")
        if source.requires_grad:
            raise ValueError("Host tensor must be frozen (requires_grad=False).")
        contig = source.detach().contiguous()
        return self._raw.register_cpu_ptr(int(contig.data_ptr()), int(contig.nbytes))

    def register_cached(self, source: WeightSource) -> int:
        """Idempotently register `source` (reusing its `weight_id` across repeated adapter merges)."""
        key: tuple[object, ...] = (
            ("file", id(source.index), source.file_id, source.offset, source.nbytes)
            if isinstance(source, FileSlice)
            else ("mem", id(source), source.data_ptr(), source.nbytes)
        )
        wid = self._source_cache.get(key)
        if wid is None:
            wid = self.register(source)
            self._source_cache[key] = wid
        return wid

    def register_packed_record(
        self,
        record_stride: int,
        fields: Sequence[tuple[int, WeightSource]],
    ) -> int:
        """Register a 1-DMA packed expert record assembled at exact byte offsets."""
        file_fields: list[tuple[int, _core.SafetensorsIndex, _core.TensorSlice]] = []
        mem_fields: list[tuple[int, bytes]] = []
        for offset, src in fields:
            if isinstance(src, FileSlice):
                file_fields.append((offset, src.index._raw, src._raw))
            else:
                mem_fields.append((offset, tensor_to_bytes(src)))
        return self._raw.register_packed_record(record_stride, file_fields, mem_fields)

    def unregister(self, weight_id: int, tickets: TicketRing | None = None) -> None:
        self._raw.unregister_weight(weight_id, None if tickets is None else tickets._raw)

    def read_cpu_tensor(
        self,
        weight_id: int,
        *,
        dtype: torch.dtype,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        raw = self._raw.read_cpu_bytes(weight_id)
        buf = bytearray(raw)
        return torch.frombuffer(buf, dtype=torch.uint8).clone().view(dtype).reshape(shape)

    def transfer_to_tensor(
        self,
        weight_id: int,
        dst: torch.Tensor,
        *,
        stream: int,
        tickets: TicketRing,
        cache_in_ram: bool = True,
    ) -> int:
        """Asynchronously transfer `weight_id` into `dst`'s data pointer."""
        return self._raw.transfer_to_gpu(
            weight_id,
            int(dst.data_ptr()),
            stream,
            tickets._raw,
            cache_in_ram,
        )

    def set_budgets(
        self,
        max_pinned_bytes: int,
        max_private_bytes: int,
        tickets: TicketRing,
    ) -> None:
        self._raw.set_budgets(max_pinned_bytes, max_private_bytes, tickets._raw)

    def clear_idle(self, tickets: TicketRing) -> None:
        self._raw.clear_idle(tickets._raw)

    @property
    def stats(self) -> HostStoreStats:
        d: dict[str, Any] = self._raw.stats()
        return HostStoreStats(**d)
