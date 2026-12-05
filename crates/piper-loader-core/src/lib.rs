pub mod arena;
pub mod direct_io;
pub mod error;
pub mod gpu_ffi;
pub mod host_memory;
pub mod host_store;
pub mod indexed_io;
pub mod io_pool;
pub mod policy;
pub mod row_cache;
pub mod safetensors;
pub mod slab_pool;
pub mod ticket_ring;

pub use arena::{
    ArenaBudgetParams, ArenaMode, ArenaPlan, PAYLOAD_ALIGN, SlabLayoutSummary, build_size_classes,
    plan_fixed_stride, plan_variable,
};
pub use direct_io::DirectFileReader;
pub use error::{LoaderError, Result};
pub use gpu_ffi::{
    DeviceGuard, DynamicGpuRuntime, EventHandle, FakeGpuRuntime, FakeGpuStats, GpuBackendKind,
    GpuRuntime, MAPPED_HOST_ALIGNMENT, MappedHostBuffer, MappedHostLease, StreamHandle,
};
pub use host_memory::{AlignedRegion, align_down, align_up, default_host_budgets, os_page_size};
pub use host_store::{
    HostStore, HostStoreConfig, HostStoreStats, PackedField, PackedFieldSource, WeightBacking,
    WeightId,
};
pub use indexed_io::{
    DEFAULT_STAGING_BYTES, GatherJob, IndexedFileTensor, IndexedFileTensorConfig,
    IndexedFileTensorStats,
};
pub use io_pool::{IoPool, WorkerScratch};
pub use policy::{EvictionPolicy, ItemKey, LruPolicy, PolicyKind, S3FifoPolicy, WTinyLfuPolicy};
pub use row_cache::{RowCacheStats, S3FifoRowCache};
pub use safetensors::{DType, FileFingerprint, SafetensorsIndex, SliceLayout, TensorSlice};
pub use slab_pool::{SlabLoadArgs, SlabPool, SlabPoolStats, SlabWaveResult};
pub use ticket_ring::{DEFAULT_RING_CAPACITY, TicketRing};
