mod async_page_io;
mod direct_io;
mod error;
mod gpu_ffi;
mod host_memory;
mod host_store;
mod io_pool;
mod row_cache;
mod row_store;
mod safetensors;
mod ticket_ring;

pub use error::{LoaderError, Result};
pub use gpu_ffi::{
    DynamicGpuRuntime, EventHandle, FakeGpuRuntime, FakeGpuStats, GpuBackendKind, GpuRuntime,
    MappedHostBuffer, StreamHandle,
};
pub use host_memory::resolve_default_ram_budgets;
pub use host_store::{
    DEFAULT_CHUNK_BYTES, DEFAULT_IO_BUFFER_BYTES, DEFAULT_NUM_IO_BUFFERS, EntryBacking, EntryId,
    HostStateMap, HostStore, HostStoreConfig, HostStoreStats, MAILBOX_ALIGNMENT,
    MAILBOX_OFFSET_ACK_SEQUENCE, MAILBOX_OFFSET_DONE_SEQUENCE, MAILBOX_OFFSET_FETCH_ENTRIES,
    MAILBOX_OFFSET_FLAGS, MAILBOX_OFFSET_FREE_GENERATION, MAILBOX_OFFSET_NUM_EVICT,
    MAILBOX_OFFSET_NUM_FETCH, MAILBOX_OFFSET_NUM_SLABS, MAILBOX_OFFSET_PROMOTED_MASK,
    MAILBOX_OFFSET_REQUEST_SEQUENCE, MAILBOX_OFFSET_STATUS, MAILBOX_OFFSET_TAG, MailboxConfig,
    MailboxStager, MailboxTargetSpec, PackedField, PackedFieldSource, compute_mailbox_slot_layout,
};
pub use row_cache::RowCacheStats;
pub use row_store::{RowStore, RowStoreConfig, RowStoreStats};
pub use safetensors::{
    DType, FileFingerprint, FileSegment, FileTensor, SafetensorsIndex, SliceLayout,
};

#[cfg(test)]
pub(crate) fn build_proptest_config(
    normal_cases: u32,
    miri_cases: u32,
) -> proptest::prelude::ProptestConfig {
    let cases = if cfg!(miri) {
        miri_cases
    } else {
        std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(normal_cases)
    };
    proptest::prelude::ProptestConfig {
        cases,
        // Keep CI and Miri isolation free of on-disk regression files.
        failure_persistence: None,
        ..proptest::prelude::ProptestConfig::default()
    }
}
