mod dynamic;
mod fake;

#[cfg(test)]
mod tests;

use std::ptr::NonNull;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};

pub use dynamic::DynamicGpuRuntime;
pub use fake::{FakeGpuRuntime, FakeGpuStats};

/// Validate that a destination GPU pointer range `[ptr, ptr + size_bytes)` is non-null and
/// non-wrapping whenever `size_bytes > 0`.
pub(crate) fn validate_gpu_range(ptr: usize, size_bytes: usize) -> Result<()> {
    if size_bytes > 0 && (ptr == 0 || ptr.checked_add(size_bytes).is_none()) {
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

    /// Pin host memory with `Portable` visibility across all local GPUs (2–4 GPU SP/TP/EP).
    ///
    /// # Safety
    /// `ptr` must point to a valid, page-aligned host allocation of at least `size_bytes` bytes
    /// that outlives the registration until `host_unregister`.
    unsafe fn host_register(&self, ptr: *mut u8, size_bytes: usize) -> Result<()>;

    /// Pin host memory with `Portable | Mapped` GPU visibility when supported by the backend,
    /// falling back to `Portable`-only DMA registration.
    ///
    /// Returns `Ok(true)` if the registered region is directly GPU-accessible via
    /// [`GpuRuntime::host_get_device_ptr`], or `Ok(false)` if it is DMA-only (`Portable`).
    ///
    /// # Safety
    /// `ptr` must point to a valid, page-aligned host allocation of at least `size_bytes` bytes
    /// that outlives the registration until `host_unregister`.
    unsafe fn host_register_mapped(&self, ptr: *mut u8, size_bytes: usize) -> Result<bool> {
        // SAFETY: Caller guarantees `[ptr, ptr + size_bytes)` is a valid page-aligned host allocation.
        unsafe { self.host_register(ptr, size_bytes)? };
        Ok(false)
    }

    /// Unregister host memory previously pinned with `host_register`.
    ///
    /// # Safety
    /// `ptr` must have been registered on this runtime and have no in-flight DMA or GPU access.
    unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()>;

    /// Asynchronous host-to-device copy on `stream`.
    ///
    /// # Safety
    /// `dst_gpu_ptr` and `src_host` must be valid for `size_bytes` bytes until `stream` completes the copy.
    unsafe fn memcpy_h2d_async(
        &self,
        dst_gpu_ptr: usize,
        src_host: *const u8,
        size_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()>;

    fn event_create_disable_timing(&self) -> Result<EventHandle>;
    fn event_destroy(&self, event: EventHandle) -> Result<()>;
    fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<()>;
    fn event_query(&self, event: EventHandle) -> Result<bool>;
    fn event_synchronize(&self, event: EventHandle) -> Result<()>;
    fn stream_wait_event(&self, stream: StreamHandle, event: EventHandle) -> Result<()>;
    fn stream_synchronize(&self, stream: StreamHandle) -> Result<()>;
    /// Non-blocking stream completion check (`Ok(true)` if complete, `Ok(false)` if still running).
    /// On Windows WDDM, calling this flushes queued GPU command buffers to the scheduler.
    fn is_stream_complete(&self, stream: StreamHandle) -> Result<bool>;
    fn is_stream_capturing(&self, stream: StreamHandle) -> Result<bool>;
    fn get_device(&self) -> Result<i32>;
    fn set_device(&self, device_id: i32) -> Result<()>;
    /// Synchronize all queued work on `device_id` and restore the calling thread's active device.
    fn device_synchronize(&self, device_id: i32) -> Result<()>;

    /// Query whether `device_id` can directly access peer VRAM on `peer_device_id`.
    fn device_can_access_peer(&self, device_id: i32, peer_device_id: i32) -> Result<bool>;

    /// Enable direct P2P access from `device_id` to `peer_device_id` (idempotent if already enabled).
    /// Restores the calling thread's active device on exit.
    fn device_enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> Result<()>;

    /// Allocate portable, device-mapped pinned host memory (`cudaHostAlloc` / `hipHostMalloc`
    /// with coherent system visibility). Returned bytes may be uninitialized; [`MappedHostBuffer::alloc`]
    /// zero-initializes the buffer before exposing it.
    ///
    /// # Safety
    /// Caller must release the returned pointer with `host_free_mapped` once no GPU stream
    /// accesses it. Prefer [`MappedHostBuffer`] for RAII ownership.
    unsafe fn host_alloc_mapped(&self, size_bytes: usize) -> Result<*mut u8>;

    /// Free memory previously allocated by `host_alloc_mapped`.
    ///
    /// # Safety
    /// `ptr` must have been returned by `host_alloc_mapped(size_bytes)` on this runtime and have no
    /// in-flight GPU reads or writes.
    unsafe fn host_free_mapped(&self, ptr: *mut u8, size_bytes: usize) -> Result<()>;

    /// Resolve the device virtual address for a `host_alloc_mapped` or `host_register_mapped`
    /// buffer on `device_id`. Restores the calling thread's active device on exit.
    ///
    /// # Safety
    /// `host_ptr` must be a live allocation returned by `host_alloc_mapped` or registered
    /// with `host_register_mapped` returning `Ok(true)`.
    unsafe fn host_get_device_ptr(&self, host_ptr: *mut u8, device_id: i32) -> Result<usize>;
}

/// Minimum alignment required by `piper_kernels.collectives.CollectiveMailbox` (128 bytes).
pub const MAPPED_HOST_ALIGNMENT: usize = 128;

#[derive(Clone, Copy)]
struct MappedPtr(NonNull<u8>);

// SAFETY: `MappedPtr` points to a portable host-mapped allocation exclusively owned by
// `MappedHostBuffer` and serialized behind its internal `Mutex`.
unsafe impl Send for MappedPtr {}

/// RAII handle for a portable, GPU-mapped pinned host buffer.
///
/// Frees the underlying allocation automatically on [`MappedHostBuffer::close`] or [`Drop`].
/// Serializes `zero()`, `device_ptr()`, and `close()` via an internal mutex so concurrent
/// callers cannot race a host write or FFI lookup against deallocation. Callers must still
/// synchronize every GPU device that touched this buffer before closing or dropping it.
pub struct MappedHostBuffer {
    runtime: Arc<dyn GpuRuntime>,
    host_ptr: Mutex<Option<MappedPtr>>,
    size_bytes: usize,
}

impl MappedHostBuffer {
    /// Allocate `size_bytes` zero-initialized bytes of mapped pinned host memory.
    pub fn alloc(runtime: Arc<dyn GpuRuntime>, size_bytes: usize) -> Result<Self> {
        if size_bytes == 0 || size_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "MappedHostBuffer size_bytes must be in 1..={}, got {size_bytes}",
                isize::MAX
            )));
        }
        // SAFETY: `size_bytes` is in `1..=isize::MAX`; the runtime allocates an owned mapped host
        // buffer of at least `size_bytes` bytes or returns an error.
        let raw = unsafe { runtime.host_alloc_mapped(size_bytes)? };
        let Some(non_null) = NonNull::new(raw) else {
            return Err(LoaderError::Gpu("host_alloc_mapped returned null".into()));
        };
        if ((raw as usize) & (MAPPED_HOST_ALIGNMENT - 1)) != 0 {
            // SAFETY: `raw` was just returned by `runtime.host_alloc_mapped(size_bytes)` and has never
            // been exposed to any GPU stream, so freeing it immediately is exclusive and leak-free.
            let _ = unsafe { runtime.host_free_mapped(raw, size_bytes) };
            return Err(LoaderError::Gpu(format!(
                "host_alloc_mapped pointer {:#x} is not {}-byte aligned",
                raw as usize, MAPPED_HOST_ALIGNMENT
            )));
        }
        // SAFETY: `raw` is non-null, 128-byte aligned, exclusively owned by this constructor
        // prior to returning `Self`, and valid for writes of `size_bytes <= isize::MAX` bytes.
        unsafe { std::ptr::write_bytes(raw, 0, size_bytes) };
        Ok(Self {
            runtime,
            host_ptr: Mutex::new(Some(MappedPtr(non_null))),
            size_bytes,
        })
    }

    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    #[must_use]
    pub fn host_ptr(&self) -> usize {
        self.host_ptr.lock().map_or(0, |p| p.0.as_ptr() as usize)
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.host_ptr.lock().is_none()
    }

    /// Resolve the 128-byte-aligned GPU device virtual address visible from `device_id`.
    pub fn device_ptr(&self, device_id: i32) -> Result<usize> {
        let guard = self.host_ptr.lock();
        let Some(host) = *guard else {
            return Err(LoaderError::State("MappedHostBuffer is closed".into()));
        };
        // SAFETY: Holding `self.host_ptr` mutex with `Some(host)` prevents concurrent `close()`.
        let dev_ptr = unsafe {
            self.runtime
                .host_get_device_ptr(host.0.as_ptr(), device_id)?
        };
        if dev_ptr == 0 {
            return Err(LoaderError::Gpu(format!(
                "host_get_device_ptr returned null for device {device_id}"
            )));
        }
        if (dev_ptr & (MAPPED_HOST_ALIGNMENT - 1)) != 0 {
            return Err(LoaderError::Gpu(format!(
                "device pointer {dev_ptr:#x} on device {device_id} is not {}-byte aligned",
                MAPPED_HOST_ALIGNMENT
            )));
        }
        Ok(dev_ptr)
    }

    /// Zero all bytes of this host buffer.
    ///
    /// Caller must ensure all GPU streams referencing this buffer are synchronized first.
    pub fn zero(&self) -> Result<()> {
        let guard = self.host_ptr.lock();
        let Some(host) = *guard else {
            return Err(LoaderError::State("MappedHostBuffer is closed".into()));
        };
        // SAFETY: Holding `self.host_ptr` serializes against concurrent `zero()` and `close()`,
        // and `host` is valid and writable for `self.size_bytes <= isize::MAX` bytes.
        unsafe { std::ptr::write_bytes(host.0.as_ptr(), 0, self.size_bytes) };
        Ok(())
    }

    /// Release the underlying mapped host memory (idempotent).
    ///
    /// Caller must ensure all GPU streams referencing this buffer are synchronized first.
    pub fn close(&self) -> Result<()> {
        let mut guard = self.host_ptr.lock();
        let Some(host) = guard.take() else {
            return Ok(());
        };
        // SAFETY: Holding `self.host_ptr` while transitioning to `None` guarantees `host`
        // (allocated by `self.runtime.host_alloc_mapped(self.size_bytes)`) is freed at most once
        // after no concurrent `zero()` or `device_ptr()` can access it.
        unsafe {
            self.runtime
                .host_free_mapped(host.0.as_ptr(), self.size_bytes)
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
    rt: &'a dyn GpuRuntime,
    restore_to: Option<i32>,
}

impl<'a> DeviceGuard<'a> {
    pub fn enter(rt: &'a dyn GpuRuntime, target: i32) -> Result<Self> {
        let prev = rt.get_device()?;
        if prev == target {
            return Ok(Self {
                rt,
                restore_to: None,
            });
        }
        rt.set_device(target)?;
        Ok(Self {
            rt,
            restore_to: Some(prev),
        })
    }

    pub fn enter_optional(rt: &'a dyn GpuRuntime, target: Option<i32>) -> Result<Self> {
        match target {
            Some(dev) => Self::enter(rt, dev),
            None => Ok(Self {
                rt,
                restore_to: None,
            }),
        }
    }
}

impl Drop for DeviceGuard<'_> {
    fn drop(&mut self) {
        if let Some(prev) = self.restore_to {
            let _ = self.rt.set_device(prev);
        }
    }
}
