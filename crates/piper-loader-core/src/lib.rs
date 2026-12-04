pub mod direct_io;
pub mod error;
pub mod expert_pool;
pub mod gpu_ffi;
pub mod host_memory;
pub mod host_store;
pub mod policy;
pub mod resident;
pub mod safetensors;
pub mod streamer;
pub mod ticket_ring;

pub use direct_io::DirectFileReader;
pub use error::{LoaderError, Result};
pub use expert_pool::{ExpertPool, ExpertPoolConfig, ExpertPoolStats, ExpertWaveResult};
pub use gpu_ffi::{
    DeviceGuard, DynamicGpuRuntime, EventHandle, FakeGpuRuntime, FakeGpuStats, GpuBackendKind,
    GpuRuntime, MAPPED_HOST_ALIGNMENT, MappedHostBuffer, StreamHandle,
};
pub use host_memory::{AlignedRegion, align_down, align_up, default_host_budgets, os_page_size};
pub use host_store::{
    HostStore, HostStoreConfig, HostStoreStats, PackedField, PackedFieldSource, WeightBacking,
    WeightId,
};
pub use policy::{ExpertKey, ExpertPolicy, LruPolicy, PolicyKind, S3FifoPolicy, WTinyLfuPolicy};
pub use resident::ResidentStore;
pub use safetensors::{DType, FileFingerprint, SafetensorsIndex, TensorSlice};
pub use streamer::{BlockStreamer, StreamerStats, UnitAcquire, UnitDef, UnitSlotDef};
pub use ticket_ring::{DEFAULT_RING_CAPACITY, TicketRing};
