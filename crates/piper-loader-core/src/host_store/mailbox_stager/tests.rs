mod exchange;
mod lifecycle;

use super::*;
use crate::gpu_ffi::FakeGpuRuntime;
use crate::host_store::HostStoreConfig;

fn make_store(pinned: usize, pageable: usize) -> (Arc<FakeGpuRuntime>, Arc<HostStore>) {
    let rt = Arc::new(FakeGpuRuntime::new());
    let cfg = HostStoreConfig {
        max_pinned_bytes: pinned,
        max_pageable_bytes: pageable,
        chunk_bytes: 64 * 1024,
        num_io_buffers: 2,
        io_buffer_bytes: 16 * 1024,
        direct_io: false,
    };
    let store = Arc::new(HostStore::new(rt.clone(), cfg).unwrap());
    (rt, store)
}
