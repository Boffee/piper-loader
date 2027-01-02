mod async_transfer;
mod bulk_region;
mod cache_policy;
mod cpu_read;
mod dma_lifecycle;
mod packed_and_io;
mod prefetch;
mod reserve_and_state;

use super::*;
use crate::gpu_ffi::{FakeGpuRuntime, StreamHandle};
use crate::safetensors::{FileFingerprint, SliceLayout};

impl HostStore {
    unsafe fn transfer_to_gpu(
        &self,
        id: EntryId,
        destination_gpu_pointer: usize,
        stream: StreamHandle,
        device_id: Option<i32>,
    ) -> Result<u64> {
        // SAFETY: Preconditions forwarded directly from caller.
        unsafe { self.transfer_batch_to_gpu(&[id], &[destination_gpu_pointer], stream, device_id) }
    }
}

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

fn transfer_offsets_into(
    store: &HostStore,
    dst: &mut [u8],
    targets: &[(EntryId, usize)],
    stream: StreamHandle,
    device_id: Option<i32>,
) -> Result<u64> {
    let mut ids = Vec::with_capacity(targets.len());
    let mut pointers = Vec::with_capacity(targets.len());
    let base = dst.as_mut_ptr() as usize;
    for &(id, offset) in targets {
        ids.push(id);
        pointers.push(base + offset);
    }
    // SAFETY: Caller passes disjoint offsets within live writable CPU slice `dst`.
    unsafe { store.transfer_batch_to_gpu(&ids, &pointers, stream, device_id) }
}
