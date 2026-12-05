"""Piper Loader — Rust-backed weight loader, 3-tier host/NVMe store, DiT streamer, and MoE slab pool."""

from ._core import CheckpointError
from .adapters import (
    Adapter,
    AdapterPlan,
    AdapterStrength,
    build_adapter_plan,
    resolve_path_strength,
)
from .checkpoint import (
    PIPER_QUANT_FORMAT_VERSION,
    PIPER_QUANT_METADATA_KEY,
    CheckpointValue,
    FileSlice,
    QuantizedSpec,
    SafetensorsIndex,
    WeightSource,
    decode_checkpoint_quantization,
    encode_checkpoint_quantization,
    fold_quantized_checkpoint,
    open_checkpoint,
    prepare_quantized_export,
)
from .collectives import CollectiveGroup, CollectiveTransportSelection
from .experts import (
    ExpertPool,
    ExpertProjectionSource,
    ExpertViews,
    ExpertWave,
    FieldSpec,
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
    "PIPER_QUANT_FORMAT_VERSION",
    "PIPER_QUANT_METADATA_KEY",
    "Adapter",
    "AdapterPlan",
    "AdapterStrength",
    "CheckpointError",
    "CheckpointValue",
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
    "QuantizedSpec",
    "RegisteredQuantized",
    "SafetensorsIndex",
    "SlotSchema",
    "TicketRing",
    "WeightSource",
    "allocate_quantized_buffers",
    "build_adapter_plan",
    "decode_checkpoint_quantization",
    "default_host_budgets",
    "encode_checkpoint_quantization",
    "fold_quantized_checkpoint",
    "open_checkpoint",
    "prepare_quantized_export",
    "register_quantized",
    "register_quantized_tensor",
    "resolve_device",
    "resolve_path_strength",
    "stream",
    "use",
]
