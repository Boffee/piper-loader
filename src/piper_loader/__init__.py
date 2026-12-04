"""Piper Loader — Rust-backed weight loader, 3-tier host/NVMe store, DiT streamer, and MoE slab pool."""

from ._core import CheckpointError
from .adapters import Adapter, AdapterPlan, AdapterStrength, build_adapter_plan
from .checkpoint import FileSlice, QuantizedSpec, SafetensorsIndex, WeightSource
from .collectives import CollectiveGroup, CollectiveTransportSelection
from .experts import (
    ExpertPool,
    ExpertWave,
    FieldSpec,
    MoESlotLayout,
    ResidentExpertViews,
    SlotSchema,
)
from .host_store import (
    GpuRuntime,
    HostStore,
    HostStoreStats,
    TicketRing,
    default_host_budgets,
)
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
    "ExpertWave",
    "FieldSpec",
    "FileSlice",
    "GpuRuntime",
    "HostStore",
    "HostStoreStats",
    "MoESlotLayout",
    "ModelLoader",
    "QuantizedSpec",
    "RegisteredQuantized",
    "ResidentExpertViews",
    "SafetensorsIndex",
    "SlotSchema",
    "TicketRing",
    "WeightSource",
    "allocate_quantized_buffers",
    "build_adapter_plan",
    "default_host_budgets",
    "register_quantized",
    "register_quantized_tensor",
    "stream",
    "use",
]
