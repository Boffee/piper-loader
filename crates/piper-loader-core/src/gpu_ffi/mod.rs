mod dynamic;
mod fake;
mod pinned;

#[cfg(test)]
mod tests;

use std::ptr::NonNull;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};

pub use dynamic::DynamicGpuRuntime;
#[cfg(test)]
pub(crate) use fake::MappedHostFault;
pub use fake::{FakeGpuRuntime, FakeGpuStats};
pub use pinned::PinnedHostRegion;

/// Validate that a destination GPU pointer range `[pointer, pointer + size_bytes)` is non-null and
/// non-wrapping whenever `size_bytes > 0`.
pub(crate) fn validate_gpu_range(pointer: usize, size_bytes: usize) -> Result<()> {
    if size_bytes > 0 && (pointer == 0 || pointer.checked_add(size_bytes).is_none()) {
        return Err(LoaderError::InvalidArgument(
            "destination GPU pointer must be non-null and non-wrapping".into(),
        ));
    }
    Ok(())
}

/// Opaque GPU stream handle (`cudaStream_t` or `hipStream_t` encoded as `usize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct StreamHandle(pub usize);

/// Opaque GPU event handle (`cudaEvent_t` or `hipEvent_t` encoded as `usize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EventHandle(pub usize);

/// Active GPU backend kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBackendKind {
    Cuda,
    Hip,
    Fake,
}

/// Minimal stream/event/DMA runtime contract shared across CUDA, ROCm/HIP, and
/// the deterministic CPU `FakeGpuRuntime`.
///
/// Safety: Callers pass valid host/device pointers and byte lengths (PyTorch
/// owns GPU buffer allocations and provides raw `data_ptr()` + stream handles).
pub trait GpuRuntime: Send + Sync {
    fn backend(&self) -> GpuBackendKind;

    /// Allocate `size_bytes` (rounded up to OS page size) of page-aligned, portable multi-GPU
    /// pinned host memory, mapped for zero-copy GPU kernel access when supported by the backend.
    ///
    /// Each backend selects its coherent pinning strategy internally (CUDA: 2 MiB THP OS
    /// allocation + `cudaHostRegister`; ROCm/HIP: `hipHostMalloc(..., Portable | Mapped | Coherent)`
    /// with Portable-only fallback).
    fn allocate_pinned_host(self: Arc<Self>, size_bytes: usize) -> Result<PinnedHostRegion>;

    /// Asynchronous host-to-device copy on `stream`.
    ///
    /// # Safety
    /// `destination_gpu_pointer` and `source_host` must be valid for `size_bytes` bytes until `stream` completes the copy.
    unsafe fn copy_h2d_async(
        &self,
        destination_gpu_pointer: usize,
        source_host: *const u8,
        size_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()>;

    fn create_event(&self) -> Result<EventHandle>;
    fn destroy_event(&self, event: EventHandle) -> Result<()>;
    fn record_event(&self, event: EventHandle, stream: StreamHandle) -> Result<()>;
    fn is_event_complete(&self, event: EventHandle) -> Result<bool>;
    fn synchronize_event(&self, event: EventHandle) -> Result<()>;
    fn wait_stream_event(&self, stream: StreamHandle, event: EventHandle) -> Result<()>;
    fn synchronize_stream(&self, stream: StreamHandle) -> Result<()>;
    /// Non-blocking stream completion check (`Ok(true)` if complete, `Ok(false)` if still running).
    /// On Windows WDDM, calling this flushes queued GPU command buffers to the scheduler.
    fn is_stream_complete(&self, stream: StreamHandle) -> Result<bool>;
    fn is_stream_capturing(&self, stream: StreamHandle) -> Result<bool>;
    fn get_device(&self) -> Result<i32>;
    fn set_device(&self, device_id: i32) -> Result<()>;
    /// Synchronize all queued work on `device_id` and restore the calling thread's active device.
    fn synchronize_device(&self, device_id: i32) -> Result<()>;

    /// Query whether `device_id` can directly access peer VRAM on `peer_device_id`.
    fn can_access_peer(&self, device_id: i32, peer_device_id: i32) -> Result<bool>;

    /// Enable direct P2P access from `device_id` to `peer_device_id` (idempotent if already enabled).
    /// Restores the calling thread's active device on exit.
    fn enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> Result<()>;

    /// Allocate portable, device-mapped pinned host memory (`cudaHostAlloc` / `hipHostMalloc`
    /// with coherent system visibility). Returned bytes may be uninitialized; [`MappedHostBuffer::allocate`]
    /// zero-initializes the buffer before exposing it.
    ///
    /// # Safety
    /// Caller must release the returned pointer with `free_mapped_host` once no GPU stream
    /// accesses it. Prefer [`MappedHostBuffer`] for RAII ownership.
    unsafe fn allocate_mapped_host(&self, size_bytes: usize) -> Result<*mut u8>;

    /// Free memory previously allocated by `allocate_mapped_host`.
    ///
    /// # Safety
    /// `pointer` must have been returned by `allocate_mapped_host(size_bytes)` on this runtime and have no
    /// in-flight GPU reads or writes.
    unsafe fn free_mapped_host(&self, pointer: *mut u8, size_bytes: usize) -> Result<()>;

    /// Pin a live page-aligned host allocation via backend host registration.
    ///
    /// Returns `Ok(true)` if the allocation was mapped for zero-copy GPU access, or `Ok(false)`
    /// if it was registered for portable DMA only.
    ///
    /// # Safety
    /// `[pointer, pointer + size_bytes)` must be a live page-aligned host allocation that outlives
    /// the registration until `unregister_host`.
    unsafe fn register_host(&self, _pointer: *mut u8, _size_bytes: usize) -> Result<bool> {
        Err(LoaderError::Gpu(format!(
            "{:?} backend does not support register_host",
            self.backend()
        )))
    }

    /// Unregister a host allocation previously registered by this runtime.
    ///
    /// # Safety
    /// `pointer` must have been registered on this runtime and have no in-flight DMA or GPU access.
    unsafe fn unregister_host(&self, _pointer: *mut u8) -> Result<()> {
        Err(LoaderError::Gpu(format!(
            "{:?} backend does not support unregister_host",
            self.backend()
        )))
    }

    /// Resolve the device virtual address for a mapped pinned host buffer on `device_id`.
    /// Restores the calling thread's active device on exit.
    ///
    /// # Safety
    /// `host_pointer` must be a live mapped host allocation owned by this runtime.
    unsafe fn get_mapped_device_pointer(
        &self,
        host_pointer: *mut u8,
        device_id: i32,
    ) -> Result<usize>;
}

/// Minimum alignment required by `piper_kernels.collectives.CollectiveMailbox` (128 bytes).
pub const MAPPED_HOST_ALIGNMENT: usize = 128;

#[derive(Clone, Copy)]
struct MappedPointer(NonNull<u8>);

// SAFETY: `MappedPointer` points to a portable host-mapped allocation exclusively owned by
// `MappedHostBuffer` and serialized behind its internal `Mutex`.
unsafe impl Send for MappedPointer {}

/// Allocate `size_bytes` zero-initialized bytes of mapped pinned host memory verified to be
/// non-null and `alignment`-byte aligned, capturing the allocating thread's active GPU device
/// for cross-thread teardown.
pub(super) fn allocate_zeroed_mapped_host(
    runtime: &dyn GpuRuntime,
    size_bytes: usize,
    alignment: usize,
) -> Result<(NonNull<u8>, Option<i32>)> {
    debug_assert!(alignment.is_power_of_two());
    if size_bytes == 0 || size_bytes > isize::MAX as usize {
        return Err(LoaderError::InvalidArgument(format!(
            "MappedHostBuffer size_bytes must be in 1..={}, got {size_bytes}",
            isize::MAX
        )));
    }
    // SAFETY: `size_bytes` is in `1..=isize::MAX`; the runtime allocates an owned mapped host
    // buffer of at least `size_bytes` bytes or returns an error.
    let raw = unsafe { runtime.allocate_mapped_host(size_bytes)? };
    let Some(non_null) = NonNull::new(raw) else {
        return Err(LoaderError::Gpu(
            "allocate_mapped_host returned null".into(),
        ));
    };
    if !(raw as usize).is_multiple_of(alignment) {
        // SAFETY: `raw` was just returned by `runtime.allocate_mapped_host(size_bytes)` and has
        // never been exposed to any GPU stream, so freeing it immediately is exclusive and leak-free.
        let _ = unsafe { runtime.free_mapped_host(raw, size_bytes) };
        return Err(LoaderError::Gpu(format!(
            "allocate_mapped_host pointer {:#x} is not {alignment}-byte aligned",
            raw as usize
        )));
    }
    // SAFETY: `raw` is non-null, `alignment`-byte aligned, exclusively owned here, and valid for
    // writes of `size_bytes <= isize::MAX` bytes.
    unsafe { std::ptr::write_bytes(raw, 0, size_bytes) };
    Ok((non_null, runtime.get_device().ok()))
}

/// RAII handle for a portable, GPU-mapped pinned host buffer.
///
/// Frees the underlying allocation automatically on [`MappedHostBuffer::close`] or [`Drop`].
/// Serializes `zero()`, `get_device_pointer()`, and `close()` via an internal mutex so concurrent
/// callers cannot race a host write or FFI lookup against deallocation. Callers must still
/// synchronize every GPU device that touched this buffer before closing or dropping it.
pub struct MappedHostBuffer {
    runtime: Arc<dyn GpuRuntime>,
    device_id: Option<i32>,
    host_pointer: Mutex<Option<MappedPointer>>,
    size_bytes: usize,
}

impl MappedHostBuffer {
    /// Allocate `size_bytes` zero-initialized bytes of mapped pinned host memory.
    pub fn allocate(runtime: Arc<dyn GpuRuntime>, size_bytes: usize) -> Result<Self> {
        let (non_null, device_id) =
            allocate_zeroed_mapped_host(runtime.as_ref(), size_bytes, MAPPED_HOST_ALIGNMENT)?;
        Ok(Self {
            runtime,
            device_id,
            host_pointer: Mutex::new(Some(MappedPointer(non_null))),
            size_bytes,
        })
    }

    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    #[must_use]
    pub fn host_pointer(&self) -> usize {
        self.host_pointer
            .lock()
            .map_or(0, |p| p.0.as_ptr() as usize)
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.host_pointer.lock().is_none()
    }

    /// Resolve the 128-byte-aligned GPU device virtual address visible from `device_id`.
    pub fn get_device_pointer(&self, device_id: i32) -> Result<usize> {
        let guard = self.host_pointer.lock();
        let Some(host) = *guard else {
            return Err(LoaderError::State("MappedHostBuffer is closed".into()));
        };
        // SAFETY: Holding `self.host_pointer` mutex with `Some(host)` prevents concurrent `close()`.
        let device_pointer = unsafe {
            self.runtime
                .get_mapped_device_pointer(host.0.as_ptr(), device_id)?
        };
        if device_pointer == 0 {
            return Err(LoaderError::Gpu(format!(
                "get_mapped_device_pointer returned null for device {device_id}"
            )));
        }
        if (device_pointer & (MAPPED_HOST_ALIGNMENT - 1)) != 0 {
            return Err(LoaderError::Gpu(format!(
                "device pointer {device_pointer:#x} on device {device_id} is not {}-byte aligned",
                MAPPED_HOST_ALIGNMENT
            )));
        }
        Ok(device_pointer)
    }

    /// Zero all bytes of this host buffer.
    ///
    /// Caller must ensure all GPU streams referencing this buffer are synchronized first.
    pub fn zero(&self) -> Result<()> {
        let guard = self.host_pointer.lock();
        let Some(host) = *guard else {
            return Err(LoaderError::State("MappedHostBuffer is closed".into()));
        };
        // SAFETY: Holding `self.host_pointer` serializes against concurrent `zero()` and `close()`,
        // and `host` is valid and writable for `self.size_bytes <= isize::MAX` bytes.
        unsafe { std::ptr::write_bytes(host.0.as_ptr(), 0, self.size_bytes) };
        Ok(())
    }

    /// Release the underlying mapped host memory (idempotent).
    ///
    /// Caller must ensure all GPU streams referencing this buffer are synchronized first.
    pub fn close(&self) -> Result<()> {
        let mut guard = self.host_pointer.lock();
        let Some(host) = guard.take() else {
            return Ok(());
        };
        let _device = DeviceGuard::enter_optional(self.runtime.as_ref(), self.device_id).ok();
        // SAFETY: Holding `self.host_pointer` while transitioning to `None` guarantees `host`
        // (allocated by `self.runtime.allocate_mapped_host(self.size_bytes)`) is freed at most once
        // after no concurrent `zero()` or `get_device_pointer()` can access it.
        unsafe {
            self.runtime
                .free_mapped_host(host.0.as_ptr(), self.size_bytes)
        }
    }
}

impl std::fmt::Debug for MappedHostBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedHostBuffer")
            .field("backend", &self.runtime.backend())
            .field("size_bytes", &self.size_bytes)
            .field("is_closed", &self.is_closed())
            .finish()
    }
}

impl Drop for MappedHostBuffer {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// RAII guard that switches the calling thread's active GPU device and restores
/// the previous device on drop.
pub struct DeviceGuard<'a> {
    runtime: &'a dyn GpuRuntime,
    restore_to: Option<i32>,
}

impl<'a> DeviceGuard<'a> {
    pub fn enter(runtime: &'a dyn GpuRuntime, target: i32) -> Result<Self> {
        let previous = runtime.get_device()?;
        if previous == target {
            return Ok(Self {
                runtime,
                restore_to: None,
            });
        }
        runtime.set_device(target)?;
        Ok(Self {
            runtime,
            restore_to: Some(previous),
        })
    }

    pub fn enter_optional(runtime: &'a dyn GpuRuntime, target: Option<i32>) -> Result<Self> {
        match target {
            Some(device_id) => Self::enter(runtime, device_id),
            None => Ok(Self {
                runtime,
                restore_to: None,
            }),
        }
    }
}

impl Drop for DeviceGuard<'_> {
    fn drop(&mut self) {
        if let Some(previous) = self.restore_to {
            let _ = self.runtime.set_device(previous);
        }
    }
}
