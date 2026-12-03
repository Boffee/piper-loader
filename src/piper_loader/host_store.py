"""Unified 3-tier HostStore, GpuRuntime, and TicketRing Python facades."""

from __future__ import annotations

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
    """Extract contiguous raw bytes from a frozen CPU tensor."""
    if tensor.device.type != "cpu":
        raise ValueError(f"Host tensor must live on CPU; got {tensor.device}.")
    if tensor.requires_grad:
        raise ValueError("Host tensor must be frozen (requires_grad=False).")
    contig = tensor.detach().contiguous()
    if contig.numel() == 0:
        return b""
    return bytes(contig.view(torch.uint8).reshape(-1).numpy() if False else contig.untyped_storage()[
        contig.storage_offset() * contig.element_size() :
        contig.storage_offset() * contig.element_size() + contig.nbytes
    ])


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
        return cls(_core.GpuRuntime.auto())

    @classmethod
    def fake(cls) -> GpuRuntime:
        return cls(_core.GpuRuntime.fake())

    @property
    def backend(self) -> str:
        return self._raw.backend

    def is_stream_capturing(self, stream: int) -> bool:
        return self._raw.is_stream_capturing(stream)

    def set_device(self, device_id: int) -> None:
        self._raw.set_device(device_id)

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

    def register(self, source: WeightSource) -> int:
        """Register a :class:`FileSlice` or frozen CPU `torch.Tensor` and return its `weight_id`."""
        if isinstance(source, FileSlice):
            return self._raw.register_file_slice(source.index._raw, source._raw)
        return self._raw.register_bytes(tensor_to_bytes(source))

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
