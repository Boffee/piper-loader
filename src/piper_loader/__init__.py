"""Piper Loader — Rust-backed weight loader, 3-tier host/NVMe store, DiT streamer, and MoE slab pool."""

from ._core import CheckpointError
from .adapters import (
    Adapter,
    AdapterPlan,
    AdapterStrength,
    build_adapter_plan,
    resolve_path_strength,
)
from .checkpoint import FileSlice, QuantizedSpec, SafetensorsIndex, WeightSource
from .collectives import CollectiveGroup, CollectiveTransportSelection
from .experts import (
    ExpertPool,
    ExpertProjectionSource,
    ExpertViews,
    ExpertWave,
    FieldSpec,
    QuantizedFieldSpec,
    SlotSchema,
)
from .host_store import (
    GpuRuntime,
    HostStore,
    HostStoreStats,
    TicketRing,
    default_host_budgets,
    resolve_device,
)
from .indexed import GatherTicket, IndexedFileTensor
from .model_loader import ModelLoader, stream, use
from .quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    register_quantized,
    register_quantized_tensor,
)

__all__ = [
    "Adapter",
    "AdapterPlan",
    "AdapterStrength",
    "CheckpointError",
    "CollectiveGroup",
    "CollectiveTransportSelection",
    "ExpertPool",
    "ExpertProjectionSource",
    "ExpertViews",
    "ExpertWave",
    "FieldSpec",
    "FileSlice",
    "GatherTicket",
    "GpuRuntime",
    "HostStore",
    "HostStoreStats",
    "IndexedFileTensor",
    "ModelLoader",
    "QuantizedFieldSpec",
    "QuantizedSpec",
    "RegisteredQuantized",
    "SafetensorsIndex",
    "SlotSchema",
    "TicketRing",
    "WeightSource",
    "allocate_quantized_buffers",
    "build_adapter_plan",
    "default_host_budgets",
    "register_quantized",
    "register_quantized_tensor",
    "resolve_device",
    "resolve_path_strength",
    "stream",
    "use",
]
