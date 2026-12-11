"""Unified 3-tier HostStore, GpuRuntime, and TicketRing Python facades."""

from __future__ import annotations

import ctypes
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from . import _core
from ._core import MappedHostBuffer
from .checkpoint import FileSlice, WeightSource, bytes_to_cpu_tensor


def default_host_budgets() -> tuple[int, int]:
    """Return OS/cgroup/WDDM-derived `(max_pinned_bytes, max_private_bytes)`."""
    return _core.py_default_host_budgets()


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


def tensor_to_bytes(tensor: torch.Tensor) -> bytes:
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
    raise ValueError(f"Unsupported device type for TicketRing: {dev}.")


def resolve_ticket_ring(
    host: HostStore,
    device: torch.device,
    tickets: TicketRing | None,
) -> TicketRing:
    """Create a device-bound :class:`TicketRing` or validate an explicit caller ring."""
    if tickets is None:
        return TicketRing(host.runtime, device=device)
    if (
        device.type == "cuda"
        and tickets.device_id is not None
        and tickets.device_id != device.index
    ):
        raise ValueError(
            f"TicketRing is bound to cuda:{tickets.device_id}, but loader uses {device}."
        )
    return tickets


def current_stream_handle(device: torch.device) -> int:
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


class TicketRing:
    """Monotonic deli-ticket GPU event ring shared by one device's loaders."""

    def __init__(
        self,
        runtime: GpuRuntime,
        *,
        capacity: int = 256,
        device: torch.device | str | int | None = None,
    ) -> None:
        self.runtime = runtime
        device_id = _resolve_cuda_device_index(device)
        self._raw = _core.TicketRing(runtime._raw, capacity, device_id)

    @property
    def device_id(self) -> int | None:
        return self._raw.device_id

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


def _evict_cached_source(
    lock: threading.RLock,
    cache: dict[tuple[object, ...], int],
    key: tuple[object, ...],
    expected_wid: int,
) -> None:
    with lock:
        if cache.get(key) == expected_wid:
            cache.pop(key, None)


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
        direct_io: bool = True,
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
            direct_io,
        )
        self._source_cache_lock = threading.RLock()
        self._source_cache: dict[tuple[object, ...], int] = {}

    def register(self, source: WeightSource) -> int:
        """Register a :class:`FileSlice` or frozen CPU `torch.Tensor` and return its `weight_id`."""
        if isinstance(source, FileSlice):
            return self._raw.register_file_slice(source.index._raw, source._raw)
        contig = _validate_frozen_cpu_tensor(source)
        return self._raw.register_cpu_ptr(int(contig.data_ptr()), int(contig.nbytes))

    def register_cached(self, source: WeightSource) -> int:
        """Idempotently register `source` (reusing its `weight_id` across shared loaders/adapters)."""
        if isinstance(source, FileSlice):
            file_ident = source.index._raw.file_identity(source.file_id)
            key: tuple[object, ...] = ("file", file_ident, source._raw.layout_key())
            with self._source_cache_lock:
                wid = self._source_cache.get(key)
                if wid is None:
                    wid = self.register(source)
                    self._source_cache[key] = wid
                return wid

        key = (
            "mem",
            id(source),
            int(source.data_ptr()),
            tuple(source.shape),
            source.dtype,
            tuple(source.stride()),
        )
        with self._source_cache_lock:
            wid = self._source_cache.get(key)
            if wid is None:
                wid = self.register(source)
                self._source_cache[key] = wid
                weakref.finalize(
                    source,
                    _evict_cached_source,
                    self._source_cache_lock,
                    self._source_cache,
                    key,
                    wid,
                )
            return wid

    def register_packed_record(
        self,
        record_stride: int,
        fields: Sequence[tuple[int, WeightSource]],
    ) -> int:
        """Register a 1-DMA packed record assembled at exact byte offsets."""
        file_fields: list[tuple[int, _core.SafetensorsIndex, _core.TensorSlice]] = []
        mem_fields: list[tuple[int, bytes]] = []
        for offset, src in fields:
            if isinstance(src, FileSlice):
                file_fields.append((offset, src.index._raw, src._raw))
            else:
                mem_fields.append((offset, tensor_to_bytes(src)))
        return self._raw.register_packed_record(record_stride, file_fields, mem_fields)

    def unregister(self, weight_id: int) -> None:
        with self._source_cache_lock:
            stale = [k for k, v in self._source_cache.items() if v == weight_id]
            for k in stale:
                self._source_cache.pop(k, None)
        self._raw.unregister_weight(weight_id)

    def read_cpu_tensor(
        self,
        weight_id: int,
        *,
        dtype: torch.dtype,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        raw = self._raw.read_cpu_bytes(weight_id)
        return bytes_to_cpu_tensor(raw, dtype=dtype, shape=shape)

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
        expected_dev = "cpu" if self.runtime.backend == "fake" else "cuda"
        _validate_dst_tensor(dst, expected_dev, "transfer_to_tensor")
        return self._raw.transfer_to_gpu(
            weight_id,
            int(dst.data_ptr()),
            stream,
            tickets._raw,
            cache_in_ram,
        )

    def transfer_batch(
        self,
        weight_ids: Sequence[int],
        dst_ptrs: Sequence[int],
        *,
        stream: int,
        tickets: TicketRing,
        cache_in_ram: bool = True,
    ) -> int:
        """Asynchronously DMA all `(weight_id, dst_ptr)` pairs in one GIL-released batch."""
        return self._raw.transfer_batch(
            weight_ids,
            dst_ptrs,
            stream,
            tickets._raw,
            cache_in_ram,
        )

    def populate_tensor(
        self,
        weight_ids: Sequence[int],
        dst: torch.Tensor,
        dst_offsets: Sequence[int],
    ) -> None:
        """Populate registered weights in parallel into a contiguous writable CPU byte buffer."""
        _validate_dst_tensor(dst, "cpu", "populate_tensor")
        self._raw.populate_host_buffer(
            weight_ids,
            dst_offsets,
            int(dst.data_ptr()),
            int(dst.nbytes),
        )

    def populate_gpu_tensor(
        self,
        weight_ids: Sequence[int],
        dst: torch.Tensor,
        dst_offsets: Sequence[int],
        *,
        stream: int,
        tickets: TicketRing,
    ) -> int:
        """Populate registered weights in parallel into a contiguous GPU byte buffer via BounceRing."""
        expected_dev = "cpu" if self.runtime.backend == "fake" else "cuda"
        _validate_dst_tensor(dst, expected_dev, "populate_gpu_tensor")
        return self._raw.transfer_gpu_region(
            weight_ids,
            dst_offsets,
            int(dst.data_ptr()),
            int(dst.nbytes),
            stream,
            tickets._raw,
        )

    def set_budgets(
        self,
        max_pinned_bytes: int,
        max_private_bytes: int,
    ) -> None:
        self._raw.set_budgets(max_pinned_bytes, max_private_bytes)

    def clear_idle(self) -> None:
        self._raw.clear_idle()

    @property
    def stats(self) -> HostStoreStats:
        d: dict[str, Any] = self._raw.stats()
        return HostStoreStats(**d)
