mod async_page_io;
pub mod direct_io;
pub mod error;
pub mod gpu_ffi;
pub mod host_memory;
pub mod host_store;
pub mod indexed_io;
pub mod io_pool;
pub mod row_cache;
pub mod safetensors;
pub mod ticket_ring;

pub use direct_io::DirectFileReader;
pub use error::{LoaderError, Result};
pub use gpu_ffi::{
    DeviceGuard, DynamicGpuRuntime, EventHandle, FakeGpuRuntime, FakeGpuStats, GpuBackendKind,
    GpuRuntime, HostFuncCallback, MAPPED_HOST_ALIGNMENT, MappedHostBuffer, StreamHandle,
};
pub use host_memory::{AlignedRegion, align_down, align_up, default_host_budgets, os_page_size};
pub use host_store::{
    CpuReadRange, DEFAULT_BOUNCE_SLOT_BYTES, DEFAULT_BOUNCE_SLOTS, DEFAULT_SLAB_BYTES, GraphStager,
    HostBufferSpan, HostStore, HostStoreConfig, HostStoreStats, IndexedTableSpec, PING_PONG_SLOTS,
    PackedField, PackedFieldSource, WeightBacking, WeightId,
};
pub use indexed_io::{
    DEFAULT_STAGING_BYTES, GatherJob, IndexedFileTensor, IndexedFileTensorConfig,
    IndexedFileTensorStats,
};
pub use io_pool::{IoPool, WorkerScratch};
pub use row_cache::{RowCacheStats, S3FifoRowCache};
pub use safetensors::{
    DType, FileFingerprint, FileSegment, SafetensorsIndex, SliceLayout, TensorSlice,
};
pub use ticket_ring::{DEFAULT_RING_CAPACITY, TicketRing};
