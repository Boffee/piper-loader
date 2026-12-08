"""Piper Loader — Rust-backed weight loader, 3-tier host/NVMe store, GPU WeightCache, and PageCache."""

from ._core import CheckpointError
from ._packing import WeightCacheSource, split_vram_budget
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
from .host_store import (
    GpuRuntime,
    HostStore,
    HostStoreStats,
    TicketRing,
    default_host_budgets,
    resolve_device,
)
from .indexed import GatherTicket, IndexedFileTensor, IndexedFileTensorStats
from .model_loader import ModelLoader, stream, use
from .page_cache import PageCache, PageStaging
from .quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    register_quantized,
    register_quantized_tensor,
)
from .weight_cache import WeightCache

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
    "FileSlice",
    "GatherTicket",
    "GpuRuntime",
    "HostStore",
    "HostStoreStats",
    "IndexedFileTensor",
    "IndexedFileTensorStats",
    "ModelLoader",
    "PageCache",
    "PageStaging",
    "QuantizedSpec",
    "RegisteredQuantized",
    "SafetensorsIndex",
    "TicketRing",
    "WeightCache",
    "WeightCacheSource",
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
    "split_vram_budget",
    "stream",
    "use",
]
