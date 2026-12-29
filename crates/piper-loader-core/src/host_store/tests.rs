mod async_transfer;
mod bulk_region;
mod cache_policy;
mod cpu_read;
mod dma_lifecycle;
mod packed_and_io;
mod reserve_and_state;

use super::*;
use crate::gpu_ffi::{FakeGpuRuntime, StreamHandle};
use crate::safetensors::{FileFingerprint, SliceLayout};

fn transfer_into(
    store: &HostStore,
    id: EntryId,
    dst: &mut [u8],
    stream: StreamHandle,
    device_id: Option<i32>,
) -> Result<u64> {
    // SAFETY: `dst` is a live writable CPU slice passed to `FakeGpuRuntime` in tests.
    unsafe { store.transfer_to_gpu(id, dst.as_mut_ptr() as usize, stream, device_id) }
}

fn transfer_region_into(
    store: &HostStore,
    dst: &mut [u8],
    targets: &[(EntryId, usize)],
    stream: StreamHandle,
    device_id: Option<i32>,
) -> Result<u64> {
    // SAFETY: `dst` is a live writable CPU slice of `dst.len()` bytes passed to `FakeGpuRuntime`.
    unsafe {
        store.transfer_region_to_gpu(
            dst.as_mut_ptr() as usize,
            dst.len(),
            targets,
            stream,
            device_id,
        )
    }
}
