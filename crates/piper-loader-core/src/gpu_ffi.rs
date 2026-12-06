use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::thread::ThreadId;

use libloading::Library;
use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::host_memory::AlignedRegion;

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

    /// Pin host memory with `Portable` (and optionally `Mapped` device-accessible) visibility
    /// across all local GPUs (2–4 GPU SP/TP/EP).
    ///
    /// # Safety
    /// `ptr` must point to a valid, page-aligned host allocation of at least `size` bytes
    /// that outlives the registration until `host_unregister`.
    unsafe fn host_register(&self, ptr: *mut u8, size: usize, mapped: bool) -> Result<()>;

    /// Unregister host memory previously pinned with `host_register`.
    ///
    /// # Safety
    /// `ptr` must have been registered on this runtime and have no in-flight DMA or GPU access.
    unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()>;

    /// Asynchronous host-to-device copy on `stream`.
    ///
    /// # Safety
    /// `dst_gpu` and `src_host` must be valid for `size` bytes until `stream` completes the copy.
    unsafe fn memcpy_h2d_async(
        &self,
        dst_gpu: usize,
        src_host: *const u8,
        size: usize,
        stream: StreamHandle,
    ) -> Result<()>;

    /// Asynchronous device-to-device copy on `stream`.
    ///
    /// # Safety
    /// `dst_gpu` and `src_gpu` must be valid for `size` bytes.
    unsafe fn memcpy_d2d_async(
        &self,
        dst_gpu: usize,
        src_gpu: usize,
        size: usize,
        stream: StreamHandle,
    ) -> Result<()>;

    /// Asynchronous device-to-host copy on `stream`.
    ///
    /// # Safety
    /// `dst_host` and `src_gpu` must be valid for `size` bytes until `stream` completes the copy.
    unsafe fn memcpy_d2h_async(
        &self,
        dst_host: *mut u8,
        src_gpu: usize,
        size: usize,
        stream: StreamHandle,
    ) -> Result<()>;

    fn event_create_disable_timing(&self) -> Result<EventHandle>;
    fn event_destroy(&self, event: EventHandle) -> Result<()>;
    fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<()>;
    fn event_query(&self, event: EventHandle) -> Result<bool>;
    fn event_synchronize(&self, event: EventHandle) -> Result<()>;
    fn stream_wait_event(&self, stream: StreamHandle, event: EventHandle) -> Result<()>;
    fn stream_synchronize(&self, stream: StreamHandle) -> Result<()>;
    /// Non-blocking stream query (`Ok(true)` if complete, `Ok(false)` if still running).
    /// On Windows WDDM, calling this flushes queued GPU command buffers to the scheduler.
    fn stream_query(&self, stream: StreamHandle) -> Result<bool>;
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
    unsafe fn host_alloc_mapped(&self, size: usize) -> Result<*mut u8>;

    /// Free memory previously allocated by `host_alloc_mapped`.
    ///
    /// # Safety
    /// `ptr` must have been returned by `host_alloc_mapped(size)` on this runtime and have no
    /// in-flight GPU reads or writes.
    unsafe fn host_free_mapped(&self, ptr: *mut u8, size: usize) -> Result<()>;

    /// Resolve the device virtual address for a `host_alloc_mapped` or `host_register(..., true)`
    /// buffer on `device_id`. Restores the calling thread's active device on exit.
    ///
    /// # Safety
    /// `host_ptr` must be a live allocation returned by `host_alloc_mapped` or registered via
    /// `host_register(..., true)`.
    unsafe fn host_get_device_pointer(&self, host_ptr: *mut u8, device_id: i32) -> Result<usize>;
}

/// Minimum alignment required by `piper_kernels.collectives.CollectiveMailbox` (128 bytes).
pub const MAPPED_HOST_ALIGNMENT: usize = 128;

/// RAII lease keeping a [`MappedHostBuffer`] open and non-zeroable while a
/// zero-copy DLPack tensor view or Rust scheduler references its memory.
pub struct MappedHostLease {
    buf: Arc<MappedHostBuffer>,
    host_ptr: usize,
    data_ptr: usize,
    size: usize,
}

impl MappedHostLease {
    #[must_use]
    pub fn host_ptr(&self) -> usize {
        self.host_ptr
    }

    #[must_use]
    pub fn data_ptr(&self) -> usize {
        self.data_ptr
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for MappedHostLease {
    fn drop(&mut self) {
        let prev = self.buf.leases.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "MappedHostLease underflow");
    }
}

enum MappedBacking {
    /// Allocated by `GpuRuntime::host_alloc_mapped` and released via `host_free_mapped`.
    RuntimeAlloc(usize),
    /// OS `AlignedRegion` registered via `GpuRuntime::host_register(..., true)`.
    RegisteredRegion(AlignedRegion),
    /// Released via `close()` or `Drop`.
    Closed,
}

impl MappedBacking {
    #[inline]
    fn host_ptr(&self) -> usize {
        match self {
            Self::RuntimeAlloc(ptr) => *ptr,
            Self::RegisteredRegion(region) => region.as_ptr() as usize,
            Self::Closed => 0,
        }
    }
}

/// RAII handle for a portable, GPU-mapped pinned host buffer.
///
/// Frees or unregisters the underlying allocation automatically on
/// [`MappedHostBuffer::close`] or [`Drop`]. Serializes `zero()`, `device_pointer()`,
/// lease acquisition, and `close()` via an internal mutex so concurrent callers cannot
/// race a host write or FFI lookup against deallocation. Callers must still synchronize
/// every GPU device that touched this buffer before closing or dropping it.
pub struct MappedHostBuffer {
    runtime: Arc<dyn GpuRuntime>,
    backing: Mutex<MappedBacking>,
    size: usize,
    leases: AtomicUsize,
}

impl MappedHostBuffer {
    /// Allocate `size` zero-initialized bytes of mapped pinned host memory.
    pub fn alloc(runtime: Arc<dyn GpuRuntime>, size: usize) -> Result<Self> {
        if size == 0 || size > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "MappedHostBuffer size must be in 1..={}, got {size}",
                isize::MAX
            )));
        }
        // SAFETY: `size` is in `1..=isize::MAX`; the runtime allocates an owned mapped host
        // buffer of at least `size` bytes or returns an error.
        let raw = unsafe { runtime.host_alloc_mapped(size)? };
        if raw.is_null() {
            return Err(LoaderError::Gpu("host_alloc_mapped returned null".into()));
        }
        if ((raw as usize) & (MAPPED_HOST_ALIGNMENT - 1)) != 0 {
            // SAFETY: `raw` was just returned by `runtime.host_alloc_mapped(size)` and has never
            // been exposed to any GPU stream, so freeing it immediately is exclusive and leak-free.
            let _ = unsafe { runtime.host_free_mapped(raw, size) };
            return Err(LoaderError::Gpu(format!(
                "host_alloc_mapped pointer {:#x} is not {}-byte aligned",
                raw as usize, MAPPED_HOST_ALIGNMENT
            )));
        }
        // SAFETY: `raw` is non-null, 128-byte aligned, exclusively owned by this constructor
        // prior to returning `Self`, and valid for writes of `size <= isize::MAX` bytes.
        unsafe { std::ptr::write_bytes(raw, 0, size) };
        Ok(Self {
            runtime,
            backing: Mutex::new(MappedBacking::RuntimeAlloc(raw as usize)),
            size,
            leases: AtomicUsize::new(0),
        })
    }

    /// Wrap an already-populated, `PORTABLE | MAPPED`-registered [`AlignedRegion`] as a
    /// [`MappedHostBuffer`] with logical byte length `logical_size`.
    pub fn from_registered_region(region: AlignedRegion, logical_size: usize) -> Result<Self> {
        if logical_size == 0 || logical_size > isize::MAX as usize || logical_size > region.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "MappedHostBuffer logical_size {logical_size} must be in 1..={} (region_len={})",
                region.len().min(isize::MAX as usize),
                region.len()
            )));
        }
        if !region.is_mapped() || region.as_ptr().is_null() {
            return Err(LoaderError::State(
                "AlignedRegion must be open and registered with register_mapped()".into(),
            ));
        }
        if ((region.as_ptr() as usize) & (MAPPED_HOST_ALIGNMENT - 1)) != 0 {
            return Err(LoaderError::Gpu(format!(
                "AlignedRegion pointer {:#x} is not {}-byte aligned",
                region.as_ptr() as usize,
                MAPPED_HOST_ALIGNMENT
            )));
        }
        let runtime = Arc::clone(region.pinned_runtime().ok_or_else(|| {
            LoaderError::State("AlignedRegion missing pinned runtime handle".into())
        })?);
        Ok(Self {
            runtime,
            backing: Mutex::new(MappedBacking::RegisteredRegion(region)),
            size: logical_size,
            leases: AtomicUsize::new(0),
        })
    }

    #[must_use]
    pub fn backend(&self) -> GpuBackendKind {
        self.runtime.backend()
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    #[must_use]
    pub fn host_ptr(&self) -> usize {
        self.backing.lock().host_ptr()
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        matches!(*self.backing.lock(), MappedBacking::Closed)
    }

    #[must_use]
    pub fn lease_count(&self) -> usize {
        self.leases.load(Ordering::Acquire)
    }

    fn resolve_dev_ptr_locked(&self, host: usize, device_id: i32) -> Result<usize> {
        // SAFETY: Caller holds `self.backing` mutex with `host != 0`, preventing concurrent `close()`.
        let dev_ptr = unsafe {
            self.runtime
                .host_get_device_pointer(host as *mut u8, device_id)?
        };
        if dev_ptr == 0 {
            return Err(LoaderError::Gpu(format!(
                "host_get_device_pointer returned null for device {device_id}"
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

    /// Acquire an RAII lease preventing `close()` / `zero()` until dropped.
    ///
    /// When `device_id` is `Some(dev)`, resolves the aligned GPU device pointer
    /// on CUDA/HIP (or returns `host_ptr` on `GpuBackendKind::Fake` for CPU tests).
    pub fn lease(self: &Arc<Self>, device_id: Option<i32>) -> Result<MappedHostLease> {
        if let Some(dev) = device_id
            && dev < 0
        {
            return Err(LoaderError::InvalidArgument(format!(
                "device_id must be >= 0, got {dev}"
            )));
        }
        let guard = self.backing.lock();
        let host = guard.host_ptr();
        if host == 0 {
            return Err(LoaderError::State("MappedHostBuffer is closed".into()));
        }
        if self.leases.load(Ordering::Acquire) >= isize::MAX as usize {
            return Err(LoaderError::Capacity(
                "MappedHostBuffer lease count overflow".into(),
            ));
        }
        let data_ptr = match (device_id, self.runtime.backend()) {
            (Some(dev), GpuBackendKind::Cuda | GpuBackendKind::Hip) => {
                self.resolve_dev_ptr_locked(host, dev)?
            }
            _ => host,
        };
        self.leases.fetch_add(1, Ordering::AcqRel);
        Ok(MappedHostLease {
            buf: Arc::clone(self),
            host_ptr: host,
            data_ptr,
            size: self.size,
        })
    }

    /// Resolve the 128-byte-aligned GPU device virtual address visible from `device_id`.
    pub fn device_pointer(&self, device_id: i32) -> Result<usize> {
        let guard = self.backing.lock();
        let host = guard.host_ptr();
        if host == 0 {
            return Err(LoaderError::State("MappedHostBuffer is closed".into()));
        }
        self.resolve_dev_ptr_locked(host, device_id)
    }

    /// Zero all bytes of this host buffer.
    ///
    /// Fails with `LoaderError::State` while any lease (DLPack view or scheduler pin) is active.
    /// Caller must ensure all GPU streams referencing this buffer are synchronized first.
    pub fn zero(&self) -> Result<()> {
        let guard = self.backing.lock();
        let host = guard.host_ptr();
        if host == 0 {
            return Err(LoaderError::State("MappedHostBuffer is closed".into()));
        }
        if self.leases.load(Ordering::Acquire) != 0 {
            return Err(LoaderError::State(
                "cannot zero MappedHostBuffer while live leases exist".into(),
            ));
        }
        // SAFETY: Holding `self.backing` serializes against concurrent `zero()`, `lease()`, and
        // `close()`, `host != 0` is valid and writable for `self.size <= isize::MAX` bytes, and
        // no leases exist.
        unsafe { std::ptr::write_bytes(host as *mut u8, 0, self.size) };
        Ok(())
    }

    /// Release the underlying mapped host memory (idempotent).
    ///
    /// Fails with `LoaderError::State` while any lease (DLPack view or scheduler pin) is active.
    /// Caller must ensure all GPU streams referencing this buffer are synchronized first.
    pub fn close(&self) -> Result<()> {
        let mut guard = self.backing.lock();
        if matches!(*guard, MappedBacking::Closed) {
            return Ok(());
        }
        if self.leases.load(Ordering::Acquire) != 0 {
            return Err(LoaderError::State(
                "cannot close MappedHostBuffer while live leases exist".into(),
            ));
        }
        let prev = std::mem::replace(&mut *guard, MappedBacking::Closed);
        drop(guard);
        match prev {
            MappedBacking::RuntimeAlloc(host) => {
                // SAFETY: Transitioning `self.backing` to `Closed` while holding the mutex
                // with `leases == 0` guarantees `host` (allocated by
                // `self.runtime.host_alloc_mapped(self.size)`) is freed at most once after no
                // concurrent `zero()`, `device_pointer()`, or live lease can access it.
                unsafe { self.runtime.host_free_mapped(host as *mut u8, self.size) }
            }
            MappedBacking::RegisteredRegion(mut region) => region.close(),
            MappedBacking::Closed => Ok(()),
        }
    }
}

impl std::fmt::Debug for MappedHostBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedHostBuffer")
            .field("backend", &self.runtime.backend())
            .field("size", &self.size)
            .field("is_closed", &self.is_closed())
            .field("leases", &self.lease_count())
            .finish()
    }
}

impl Drop for MappedHostBuffer {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

// --- Dynamic CUDA / ROCm HIP runtime loader ---------------------------------

// Identical numeric constants in both CUDA Runtime API and HIP Runtime API:
const MEMCPY_HOST_TO_DEVICE: c_int = 1;
const MEMCPY_DEVICE_TO_HOST: c_int = 2;
const MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
const HOST_REGISTER_PORTABLE: c_uint = 0x01;
const HOST_REGISTER_MAPPED: c_uint = 0x02;
const HOST_ALLOC_PORTABLE: c_uint = 0x01;
const HOST_ALLOC_MAPPED: c_uint = 0x02;
const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;
const EVENT_DISABLE_TIMING: c_uint = 0x02;
const ERROR_NOT_READY: c_int = 600;
const ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;
const STREAM_CAPTURE_STATUS_NONE: c_int = 0;

type FnHostRegister = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int;
type FnHostUnregister = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int;
type FnHostFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnHostGetDevicePointer = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int;
type FnMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int;
type FnEventCreateWithFlags = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type FnEventDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type FnEventQuery = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnEventSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnStreamWaitEvent = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int;
type FnStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnStreamQuery = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnStreamIsCapturing = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;
type FnGetDevice = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnSetDevice = unsafe extern "C" fn(c_int) -> c_int;
type FnDeviceSynchronize = unsafe extern "C" fn() -> c_int;
type FnDeviceCanAccessPeer = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type FnDeviceEnablePeerAccess = unsafe extern "C" fn(c_int, c_uint) -> c_int;
type FnGetLastError = unsafe extern "C" fn() -> c_int;
type FnGetErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

struct GpuSymbols {
    host_register: FnHostRegister,
    host_unregister: FnHostUnregister,
    host_alloc: FnHostAlloc,
    host_free: FnHostFree,
    host_get_device_pointer: FnHostGetDevicePointer,
    memcpy_async: FnMemcpyAsync,
    event_create_with_flags: FnEventCreateWithFlags,
    event_destroy: FnEventDestroy,
    event_record: FnEventRecord,
    event_query: FnEventQuery,
    event_synchronize: FnEventSynchronize,
    stream_wait_event: FnStreamWaitEvent,
    stream_synchronize: FnStreamSynchronize,
    stream_query: FnStreamQuery,
    stream_is_capturing: Option<FnStreamIsCapturing>,
    get_device: FnGetDevice,
    set_device: FnSetDevice,
    device_synchronize: FnDeviceSynchronize,
    device_can_access_peer: FnDeviceCanAccessPeer,
    device_enable_peer_access: FnDeviceEnablePeerAccess,
    get_last_error: FnGetLastError,
    get_error_string: FnGetErrorString,
}

/// Runtime-loaded NVIDIA CUDA (`cudart`) or AMD ROCm (`amdhip64`) backend.
///
/// Requires zero build-time GPU SDK: dynamically binds to PyTorch's already-loaded
/// runtime library on Linux and Windows.
pub struct DynamicGpuRuntime {
    kind: GpuBackendKind,
    _library: Option<Library>,
    syms: GpuSymbols,
}

// Safety: C function pointers in `GpuSymbols` and the loaded OS library handle are thread-safe.
unsafe impl Send for DynamicGpuRuntime {}
unsafe impl Sync for DynamicGpuRuntime {}

impl DynamicGpuRuntime {
    /// Load CUDA or ROCm/HIP dynamically, preferring whichever runtime is already
    /// mapped into the current process (e.g. by PyTorch).
    pub fn load_auto() -> Result<Self> {
        if let Ok(rt) = Self::try_load_backend(GpuBackendKind::Cuda, true) {
            return Ok(rt);
        }
        if let Ok(rt) = Self::try_load_backend(GpuBackendKind::Hip, true) {
            return Ok(rt);
        }
        if let Ok(rt) = Self::try_load_backend(GpuBackendKind::Cuda, false) {
            return Ok(rt);
        }
        if let Ok(rt) = Self::try_load_backend(GpuBackendKind::Hip, false) {
            return Ok(rt);
        }
        Err(LoaderError::Gpu(
            "neither NVIDIA CUDA (cudart) nor AMD ROCm (amdhip64) runtime could be loaded".into(),
        ))
    }

    /// Explicitly load NVIDIA CUDA (`cudart`) runtime.
    pub fn load_cuda() -> Result<Self> {
        Self::try_load_backend(GpuBackendKind::Cuda, true)
            .or_else(|_| Self::try_load_backend(GpuBackendKind::Cuda, false))
    }

    /// Explicitly load AMD ROCm (`amdhip64`) runtime.
    pub fn load_hip() -> Result<Self> {
        Self::try_load_backend(GpuBackendKind::Hip, true)
            .or_else(|_| Self::try_load_backend(GpuBackendKind::Hip, false))
    }

    fn try_load_backend(kind: GpuBackendKind, loaded_only: bool) -> Result<Self> {
        let (prefix, candidates): (&str, &[&str]) = match kind {
            GpuBackendKind::Cuda => (
                "cuda",
                #[cfg(unix)]
                &["libcudart.so", "libcudart.so.13", "libcudart.so.12"],
                #[cfg(windows)]
                &[
                    "cudart64_13.dll",
                    "cudart64_130.dll",
                    "cudart64_12.dll",
                    "cudart64_120.dll",
                ],
            ),
            GpuBackendKind::Hip => (
                "hip",
                #[cfg(unix)]
                &[
                    "libamdhip64.so.7",
                    "libamdhip64.so.6",
                    "libamdhip64.so",
                    "/opt/rocm/lib/libamdhip64.so",
                ],
                #[cfg(windows)]
                &["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"],
            ),
            GpuBackendKind::Fake => {
                return Err(LoaderError::InvalidArgument(
                    "cannot dynamically load Fake backend".into(),
                ));
            }
        };

        // On Unix, first try the global process symbol table when PyTorch has already
        // dlopened cudart/amdhip64 into RTLD_GLOBAL or linked it into libtorch_cuda.
        #[cfg(unix)]
        if loaded_only {
            let lib = Library::from(libloading::os::unix::Library::this());
            if let Ok(syms) = unsafe { resolve_symbols(&lib, kind, prefix) } {
                return Ok(Self {
                    kind,
                    _library: Some(lib),
                    syms,
                });
            }
        }

        for name in candidates {
            let lib_res = open_library(name, loaded_only);
            if let Ok(lib) = lib_res
                && let Ok(syms) = unsafe { resolve_symbols(&lib, kind, prefix) }
            {
                return Ok(Self {
                    kind,
                    _library: Some(lib),
                    syms,
                });
            }
        }
        Err(LoaderError::Gpu(format!(
            "failed to locate {prefix} runtime symbols"
        )))
    }

    fn check(&self, code: c_int, op: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let msg = unsafe {
            let ptr = (self.syms.get_error_string)(code);
            if ptr.is_null() {
                format!("error code {code}")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(LoaderError::Gpu(format!(
            "{:?} {op} failed ({code}): {msg}",
            self.kind
        )))
    }
}

#[cfg(unix)]
fn open_library(name: &str, loaded_only: bool) -> std::result::Result<Library, libloading::Error> {
    if loaded_only {
        let flags = libc::RTLD_LAZY | libc::RTLD_NOLOAD;
        unsafe { libloading::os::unix::Library::open(Some(name), flags) }.map(Library::from)
    } else {
        unsafe { Library::new(name) }
    }
}

#[cfg(windows)]
fn open_library(name: &str, loaded_only: bool) -> std::result::Result<Library, libloading::Error> {
    if loaded_only {
        libloading::os::windows::Library::open_already_loaded(name).map(Library::from)
    } else {
        unsafe { Library::new(name) }
    }
}

unsafe fn load_sym<T: Copy>(lib: &Library, prefix: &str, suffix: &str) -> Result<T> {
    let sym_name = format!("{prefix}{suffix}\0");
    let sym: libloading::Symbol<'_, T> = unsafe { lib.get(sym_name.as_bytes()) }
        .map_err(|e| LoaderError::Gpu(format!("missing symbol {prefix}{suffix}: {e}")))?;
    Ok(*sym)
}

unsafe fn resolve_symbols(lib: &Library, kind: GpuBackendKind, prefix: &str) -> Result<GpuSymbols> {
    let (alloc_suffix, free_suffix) = match kind {
        GpuBackendKind::Cuda => ("HostAlloc", "FreeHost"),
        GpuBackendKind::Hip => ("HostMalloc", "HostFree"),
        GpuBackendKind::Fake => {
            return Err(LoaderError::InvalidArgument(
                "cannot resolve symbols for Fake backend".into(),
            ));
        }
    };
    // SAFETY: Each `load_sym` binds an `extern "C"` function pointer matching the official
    // CUDA Runtime API (`cuda*`) / ROCm HIP Runtime API (`hip*`) C ABI; `lib` stays loaded
    // inside `DynamicGpuRuntime._library` for the full lifetime of `GpuSymbols`.
    Ok(GpuSymbols {
        host_register: unsafe { load_sym(lib, prefix, "HostRegister")? },
        host_unregister: unsafe { load_sym(lib, prefix, "HostUnregister")? },
        host_alloc: unsafe { load_sym(lib, prefix, alloc_suffix)? },
        host_free: unsafe { load_sym(lib, prefix, free_suffix)? },
        host_get_device_pointer: unsafe { load_sym(lib, prefix, "HostGetDevicePointer")? },
        memcpy_async: unsafe { load_sym(lib, prefix, "MemcpyAsync")? },
        event_create_with_flags: unsafe { load_sym(lib, prefix, "EventCreateWithFlags")? },
        event_destroy: unsafe { load_sym(lib, prefix, "EventDestroy")? },
        event_record: unsafe { load_sym(lib, prefix, "EventRecord")? },
        event_query: unsafe { load_sym(lib, prefix, "EventQuery")? },
        event_synchronize: unsafe { load_sym(lib, prefix, "EventSynchronize")? },
        stream_wait_event: unsafe { load_sym(lib, prefix, "StreamWaitEvent")? },
        stream_synchronize: unsafe { load_sym(lib, prefix, "StreamSynchronize")? },
        stream_query: unsafe { load_sym(lib, prefix, "StreamQuery")? },
        stream_is_capturing: unsafe { load_sym(lib, prefix, "StreamIsCapturing").ok() },
        get_device: unsafe { load_sym(lib, prefix, "GetDevice")? },
        set_device: unsafe { load_sym(lib, prefix, "SetDevice")? },
        device_synchronize: unsafe { load_sym(lib, prefix, "DeviceSynchronize")? },
        device_can_access_peer: unsafe { load_sym(lib, prefix, "DeviceCanAccessPeer")? },
        device_enable_peer_access: unsafe { load_sym(lib, prefix, "DeviceEnablePeerAccess")? },
        get_last_error: unsafe { load_sym(lib, prefix, "GetLastError")? },
        get_error_string: unsafe { load_sym(lib, prefix, "GetErrorString")? },
    })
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

impl GpuRuntime for DynamicGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        self.kind
    }

    unsafe fn host_register(&self, ptr: *mut u8, size: usize, mapped: bool) -> Result<()> {
        let flags = if mapped {
            HOST_REGISTER_PORTABLE | HOST_REGISTER_MAPPED
        } else {
            HOST_REGISTER_PORTABLE
        };
        let code = unsafe { (self.syms.host_register)(ptr.cast::<c_void>(), size, flags) };
        if code != 0 {
            // SAFETY: `{cuda,hip}GetLastError` takes no pointers and clears the sticky error
            // just produced by `HostRegister` so fallback/recovery calls stay unpoisoned.
            let _ = unsafe { (self.syms.get_last_error)() };
        }
        self.check(
            code,
            if mapped {
                "HostRegister(Mapped)"
            } else {
                "HostRegister"
            },
        )
    }

    unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()> {
        let code = unsafe { (self.syms.host_unregister)(ptr.cast::<c_void>()) };
        if code != 0 {
            // SAFETY: `{cuda,hip}GetLastError` takes no pointers and clears the sticky error
            // produced by `HostUnregister` (especially important when called from `Drop`).
            let _ = unsafe { (self.syms.get_last_error)() };
        }
        self.check(code, "HostUnregister")
    }

    unsafe fn memcpy_h2d_async(
        &self,
        dst_gpu: usize,
        src_host: *const u8,
        size: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        let code = unsafe {
            (self.syms.memcpy_async)(
                dst_gpu as *mut c_void,
                src_host.cast::<c_void>(),
                size,
                MEMCPY_HOST_TO_DEVICE,
                stream.0 as *mut c_void,
            )
        };
        self.check(code, "MemcpyAsync(H2D)")
    }

    unsafe fn memcpy_d2d_async(
        &self,
        dst_gpu: usize,
        src_gpu: usize,
        size: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        let code = unsafe {
            (self.syms.memcpy_async)(
                dst_gpu as *mut c_void,
                src_gpu as *const c_void,
                size,
                MEMCPY_DEVICE_TO_DEVICE,
                stream.0 as *mut c_void,
            )
        };
        self.check(code, "MemcpyAsync(D2D)")
    }

    unsafe fn memcpy_d2h_async(
        &self,
        dst_host: *mut u8,
        src_gpu: usize,
        size: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        let code = unsafe {
            (self.syms.memcpy_async)(
                dst_host.cast::<c_void>(),
                src_gpu as *const c_void,
                size,
                MEMCPY_DEVICE_TO_HOST,
                stream.0 as *mut c_void,
            )
        };
        self.check(code, "MemcpyAsync(D2H)")
    }

    fn event_create_disable_timing(&self) -> Result<EventHandle> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (self.syms.event_create_with_flags)(&mut raw, EVENT_DISABLE_TIMING) };
        self.check(code, "EventCreateWithFlags")?;
        Ok(EventHandle(raw as usize))
    }

    fn event_destroy(&self, event: EventHandle) -> Result<()> {
        let code = unsafe { (self.syms.event_destroy)(event.0 as *mut c_void) };
        self.check(code, "EventDestroy")
    }

    fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<()> {
        let code =
            unsafe { (self.syms.event_record)(event.0 as *mut c_void, stream.0 as *mut c_void) };
        self.check(code, "EventRecord")
    }

    fn event_query(&self, event: EventHandle) -> Result<bool> {
        let code = unsafe { (self.syms.event_query)(event.0 as *mut c_void) };
        if code == 0 {
            Ok(true)
        } else if code == ERROR_NOT_READY {
            Ok(false)
        } else {
            self.check(code, "EventQuery")?;
            unreachable!()
        }
    }

    fn event_synchronize(&self, event: EventHandle) -> Result<()> {
        let code = unsafe { (self.syms.event_synchronize)(event.0 as *mut c_void) };
        self.check(code, "EventSynchronize")
    }

    fn stream_wait_event(&self, stream: StreamHandle, event: EventHandle) -> Result<()> {
        let code = unsafe {
            (self.syms.stream_wait_event)(stream.0 as *mut c_void, event.0 as *mut c_void, 0)
        };
        self.check(code, "StreamWaitEvent")
    }

    fn stream_synchronize(&self, stream: StreamHandle) -> Result<()> {
        let code = unsafe { (self.syms.stream_synchronize)(stream.0 as *mut c_void) };
        self.check(code, "StreamSynchronize")
    }

    fn stream_query(&self, stream: StreamHandle) -> Result<bool> {
        // SAFETY: `stream` is either `0` (default stream) or an opaque live CUDA/HIP stream handle.
        let code = unsafe { (self.syms.stream_query)(stream.0 as *mut c_void) };
        if code == 0 {
            Ok(true)
        } else if code == ERROR_NOT_READY {
            Ok(false)
        } else {
            self.check(code, "StreamQuery")?;
            unreachable!()
        }
    }

    fn is_stream_capturing(&self, stream: StreamHandle) -> Result<bool> {
        let Some(func) = self.syms.stream_is_capturing else {
            return Ok(false);
        };
        let mut status: c_int = STREAM_CAPTURE_STATUS_NONE;
        // SAFETY: `&mut status` is a valid stack out-pointer; `stream` is a valid opaque handle.
        let code = unsafe { func(stream.0 as *mut c_void, &mut status) };
        self.check(code, "StreamIsCapturing")?;
        Ok(status != STREAM_CAPTURE_STATUS_NONE)
    }

    fn get_device(&self) -> Result<i32> {
        let mut dev: c_int = 0;
        // SAFETY: `&mut dev` is a valid aligned stack out-pointer for `{cuda,hip}GetDevice`.
        let code = unsafe { (self.syms.get_device)(&mut dev) };
        self.check(code, "GetDevice")?;
        Ok(dev)
    }

    fn set_device(&self, device_id: i32) -> Result<()> {
        // SAFETY: `{cuda,hip}SetDevice` validates `device_id` and returns an error code if invalid.
        let code = unsafe { (self.syms.set_device)(device_id as c_int) };
        self.check(code, "SetDevice")
    }

    fn device_synchronize(&self, device_id: i32) -> Result<()> {
        let _guard = DeviceGuard::enter(self, device_id)?;
        // SAFETY: `DeviceGuard` activated `device_id` on this thread and restores the previous
        // device on drop; `{cuda,hip}DeviceSynchronize` takes no pointers.
        let code = unsafe { (self.syms.device_synchronize)() };
        self.check(code, "DeviceSynchronize")
    }

    fn device_can_access_peer(&self, device_id: i32, peer_device_id: i32) -> Result<bool> {
        if device_id == peer_device_id {
            return Ok(false);
        }
        let mut can_access: c_int = 0;
        // SAFETY: `&mut can_access` is a valid aligned stack out-pointer; runtime validates device IDs.
        let code = unsafe {
            (self.syms.device_can_access_peer)(
                &mut can_access,
                device_id as c_int,
                peer_device_id as c_int,
            )
        };
        self.check(code, "DeviceCanAccessPeer")?;
        Ok(can_access != 0)
    }

    fn device_enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> Result<()> {
        if device_id == peer_device_id {
            return Err(LoaderError::InvalidArgument(
                "cannot enable peer access from a device to itself".into(),
            ));
        }
        let _guard = DeviceGuard::enter(self, device_id)?;
        // SAFETY: `DeviceGuard` activated `device_id` and restores the previous device on exit;
        // flags is `0` per CUDA/HIP ABI.
        let code = unsafe { (self.syms.device_enable_peer_access)(peer_device_id as c_int, 0) };
        if code == 0 {
            return Ok(());
        }
        // SAFETY: `{cuda,hip}GetLastError` takes no pointers and clears only the current thread's
        // sticky error just produced by `device_enable_peer_access` (preventing stale errors from
        // poisoning subsequent PyTorch calls on 704 or host_mapped fallback).
        let _ = unsafe { (self.syms.get_last_error)() };
        if code == ERROR_PEER_ACCESS_ALREADY_ENABLED {
            return Ok(());
        }
        self.check(code, "DeviceEnablePeerAccess")
    }

    unsafe fn host_alloc_mapped(&self, size: usize) -> Result<*mut u8> {
        let flags = match self.kind {
            GpuBackendKind::Cuda => HOST_ALLOC_PORTABLE | HOST_ALLOC_MAPPED,
            GpuBackendKind::Hip => {
                HOST_ALLOC_PORTABLE | HOST_ALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT
            }
            GpuBackendKind::Fake => unreachable!(),
        };
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `&mut raw` is a valid stack out-pointer; runtime allocates `size` bytes of
        // portable device-mapped pinned host memory (coherent on HIP) or returns a non-zero error.
        let code = unsafe { (self.syms.host_alloc)(&mut raw, size, flags) };
        if code != 0 {
            // SAFETY: `{cuda,hip}GetLastError` takes no pointers and clears the sticky error
            // just produced by `HostAlloc(Mapped)` so cleanup/recovery calls stay unpoisoned.
            let _ = unsafe { (self.syms.get_last_error)() };
        }
        self.check(code, "HostAlloc(Mapped)")?;
        Ok(raw.cast::<u8>())
    }

    unsafe fn host_free_mapped(&self, ptr: *mut u8, _size: usize) -> Result<()> {
        // SAFETY: Caller guarantees `ptr` was returned by `host_alloc_mapped` on this runtime,
        // has not already been freed, and has no in-flight GPU reads or writes.
        let code = unsafe { (self.syms.host_free)(ptr.cast::<c_void>()) };
        self.check(code, "HostFree(Mapped)")
    }

    unsafe fn host_get_device_pointer(&self, host_ptr: *mut u8, device_id: i32) -> Result<usize> {
        let _guard = DeviceGuard::enter(self, device_id)?;
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `DeviceGuard` activated `device_id`, `&mut dev_ptr` is a valid stack out-pointer,
        // and caller guarantees `host_ptr` is a live `host_alloc_mapped` or `host_register(..., true)`
        // allocation.
        let code = unsafe {
            (self.syms.host_get_device_pointer)(&mut dev_ptr, host_ptr.cast::<c_void>(), 0)
        };
        if code != 0 {
            // SAFETY: `{cuda,hip}GetLastError` takes no pointers and clears the sticky error
            // just produced by `HostGetDevicePointer` so later calls stay unpoisoned.
            let _ = unsafe { (self.syms.get_last_error)() };
        }
        self.check(code, "HostGetDevicePointer")?;
        Ok(dev_ptr as usize)
    }
}

// --- Deterministic CPU FakeGpuRuntime (for unit & integration tests) --------

#[derive(Debug, Default, Clone)]
pub struct FakeGpuStats {
    pub h2d_calls: u64,
    pub h2d_bytes: u64,
    pub d2d_calls: u64,
    pub d2h_calls: u64,
    pub events_created: u64,
    pub events_destroyed: u64,
    pub events_recorded: u64,
    pub stream_waits: u64,
    pub event_syncs: u64,
    pub stream_syncs: u64,
    pub stream_queries: u64,
    pub device_syncs: u64,
    pub registered_regions: usize,
    pub mapped_allocs: u64,
    pub mapped_frees: u64,
    pub live_mapped_allocs: usize,
    pub enabled_peer_pairs: usize,
}

struct FakeEventState {
    ready: bool,
    stream: Option<StreamHandle>,
    device_id: i32,
}

/// CPU-backed deterministic GPU runtime for testing without a physical GPU.
///
/// Treats `dst_gpu` / `src_gpu` addresses as ordinary CPU memory pointers (matching
/// CPU PyTorch tensors or `Vec<u8>` buffers) and records full event/stream telemetry.
pub struct FakeGpuRuntime {
    auto_ready: AtomicBool,
    capturing: AtomicBool,
    fail_host_register: AtomicBool,
    fail_host_unregister: AtomicBool,
    fail_enable_peer: AtomicBool,
    fail_device_sync: AtomicBool,
    fail_event_record: AtomicBool,
    fail_h2d_countdown: AtomicU64,
    current_devices: Mutex<HashMap<ThreadId, i32>>,
    last_h2d_device: AtomicI32,
    last_d2d_device: AtomicI32,
    last_event_device: AtomicI32,
    last_unregister_device: AtomicI32,
    next_event_id: AtomicUsize,
    h2d_calls: AtomicU64,
    h2d_bytes: AtomicU64,
    d2d_calls: AtomicU64,
    d2h_calls: AtomicU64,
    events_created: AtomicU64,
    events_destroyed: AtomicU64,
    events_recorded: AtomicU64,
    stream_waits: AtomicU64,
    event_syncs: AtomicU64,
    stream_syncs: AtomicU64,
    stream_queries: AtomicU64,
    device_syncs: AtomicU64,
    mapped_allocs: AtomicU64,
    mapped_frees: AtomicU64,
    events: Mutex<HashMap<EventHandle, FakeEventState>>,
    registered: Mutex<HashSet<usize>>,
    registered_mapped: Mutex<HashSet<usize>>,
    mapped_live: Mutex<HashMap<usize, usize>>,
    can_access_peer: Mutex<HashSet<(i32, i32)>>,
    enabled_peers: Mutex<HashSet<(i32, i32)>>,
}

impl Default for FakeGpuRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl FakeGpuRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self {
            auto_ready: AtomicBool::new(true),
            capturing: AtomicBool::new(false),
            fail_host_register: AtomicBool::new(false),
            fail_host_unregister: AtomicBool::new(false),
            fail_enable_peer: AtomicBool::new(false),
            fail_device_sync: AtomicBool::new(false),
            fail_event_record: AtomicBool::new(false),
            fail_h2d_countdown: AtomicU64::new(0),
            current_devices: Mutex::new(HashMap::new()),
            last_h2d_device: AtomicI32::new(-1),
            last_d2d_device: AtomicI32::new(-1),
            last_event_device: AtomicI32::new(-1),
            last_unregister_device: AtomicI32::new(-1),
            next_event_id: AtomicUsize::new(1),
            h2d_calls: AtomicU64::new(0),
            h2d_bytes: AtomicU64::new(0),
            d2d_calls: AtomicU64::new(0),
            d2h_calls: AtomicU64::new(0),
            events_created: AtomicU64::new(0),
            events_destroyed: AtomicU64::new(0),
            events_recorded: AtomicU64::new(0),
            stream_waits: AtomicU64::new(0),
            event_syncs: AtomicU64::new(0),
            stream_syncs: AtomicU64::new(0),
            stream_queries: AtomicU64::new(0),
            device_syncs: AtomicU64::new(0),
            mapped_allocs: AtomicU64::new(0),
            mapped_frees: AtomicU64::new(0),
            events: Mutex::new(HashMap::new()),
            registered: Mutex::new(HashSet::new()),
            registered_mapped: Mutex::new(HashSet::new()),
            mapped_live: Mutex::new(HashMap::new()),
            can_access_peer: Mutex::new(HashSet::new()),
            enabled_peers: Mutex::new(HashSet::new()),
        }
    }

    #[must_use]
    pub fn last_h2d_device(&self) -> i32 {
        self.last_h2d_device.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn last_d2d_device(&self) -> i32 {
        self.last_d2d_device.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn last_event_device(&self) -> i32 {
        self.last_event_device.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn last_unregister_device(&self) -> i32 {
        self.last_unregister_device.load(Ordering::Acquire)
    }

    fn thread_device(&self) -> i32 {
        *self
            .current_devices
            .lock()
            .get(&std::thread::current().id())
            .unwrap_or(&0)
    }

    /// Control whether newly recorded events report ready immediately (`true`)
    /// or stay pending until synchronized/completed (`false`).
    pub fn set_auto_ready(&self, auto_ready: bool) {
        self.auto_ready.store(auto_ready, Ordering::Release);
    }

    pub fn set_capturing(&self, capturing: bool) {
        self.capturing.store(capturing, Ordering::Release);
    }

    pub fn set_fail_host_register(&self, fail: bool) {
        self.fail_host_register.store(fail, Ordering::Release);
    }

    pub fn set_fail_host_unregister(&self, fail: bool) {
        self.fail_host_unregister.store(fail, Ordering::Release);
    }

    pub fn set_peer_access(&self, device_id: i32, peer_device_id: i32, can_access: bool) {
        let mut peers = self.can_access_peer.lock();
        if can_access {
            peers.insert((device_id, peer_device_id));
        } else {
            peers.remove(&(device_id, peer_device_id));
        }
    }

    pub fn set_fail_enable_peer(&self, fail: bool) {
        self.fail_enable_peer.store(fail, Ordering::Release);
    }

    pub fn set_fail_device_sync(&self, fail: bool) {
        self.fail_device_sync.store(fail, Ordering::Release);
    }

    pub fn set_fail_event_record(&self, fail: bool) {
        self.fail_event_record.store(fail, Ordering::Release);
    }

    /// Inject a one-shot failure on the `call_index`-th subsequent `memcpy_h2d_async`
    /// (`0` disables injection, `1` fails the very next H2D, `2` succeeds once then fails).
    pub fn set_fail_h2d_on_call(&self, call_index: u64) {
        self.fail_h2d_countdown.store(call_index, Ordering::Release);
    }

    pub fn complete_all_events(&self) {
        let mut events = self.events.lock();
        for ev in events.values_mut() {
            ev.ready = true;
        }
    }

    #[must_use]
    pub fn stats(&self) -> FakeGpuStats {
        let reg_portable = self.registered.lock().len();
        let reg_mapped = self.registered_mapped.lock().len();
        let mapped_alloc_live = self.mapped_live.lock().len();
        let enabled_peer_pairs = self.enabled_peers.lock().len();
        FakeGpuStats {
            h2d_calls: self.h2d_calls.load(Ordering::Relaxed),
            h2d_bytes: self.h2d_bytes.load(Ordering::Relaxed),
            d2d_calls: self.d2d_calls.load(Ordering::Relaxed),
            d2h_calls: self.d2h_calls.load(Ordering::Relaxed),
            events_created: self.events_created.load(Ordering::Relaxed),
            events_destroyed: self.events_destroyed.load(Ordering::Relaxed),
            events_recorded: self.events_recorded.load(Ordering::Relaxed),
            stream_waits: self.stream_waits.load(Ordering::Relaxed),
            event_syncs: self.event_syncs.load(Ordering::Relaxed),
            stream_syncs: self.stream_syncs.load(Ordering::Relaxed),
            stream_queries: self.stream_queries.load(Ordering::Relaxed),
            device_syncs: self.device_syncs.load(Ordering::Relaxed),
            registered_regions: reg_portable + reg_mapped,
            mapped_allocs: self.mapped_allocs.load(Ordering::Relaxed),
            mapped_frees: self.mapped_frees.load(Ordering::Relaxed),
            live_mapped_allocs: mapped_alloc_live + reg_mapped,
            enabled_peer_pairs,
        }
    }
}

impl GpuRuntime for FakeGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        GpuBackendKind::Fake
    }

    unsafe fn host_register(&self, ptr: *mut u8, _size: usize, mapped: bool) -> Result<()> {
        if self.fail_host_register.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu(if mapped {
                "injected host_register(mapped) failure".into()
            } else {
                "injected host_register failure".into()
            }));
        }
        if mapped {
            if self.registered_mapped.lock().insert(ptr as usize) {
                self.mapped_allocs.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            self.registered.lock().insert(ptr as usize);
        }
        Ok(())
    }

    unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()> {
        self.last_unregister_device
            .store(self.thread_device(), Ordering::Release);
        if self.fail_host_unregister.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected host_unregister failure".into()));
        }
        if self.registered_mapped.lock().remove(&(ptr as usize)) {
            self.mapped_frees.fetch_add(1, Ordering::Relaxed);
        } else {
            self.registered.lock().remove(&(ptr as usize));
        }
        Ok(())
    }

    unsafe fn memcpy_h2d_async(
        &self,
        dst_gpu: usize,
        src_host: *const u8,
        size: usize,
        _stream: StreamHandle,
    ) -> Result<()> {
        let mut cur = self.fail_h2d_countdown.load(Ordering::Acquire);
        while cur > 0 {
            match self.fail_h2d_countdown.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(1) => {
                    return Err(LoaderError::Gpu("injected memcpy_h2d_async failure".into()));
                }
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        self.last_h2d_device
            .store(self.thread_device(), Ordering::Release);
        if size > 0 {
            unsafe { std::ptr::copy_nonoverlapping(src_host, dst_gpu as *mut u8, size) };
        }
        self.h2d_calls.fetch_add(1, Ordering::Relaxed);
        self.h2d_bytes.fetch_add(size as u64, Ordering::Relaxed);
        Ok(())
    }

    unsafe fn memcpy_d2d_async(
        &self,
        dst_gpu: usize,
        src_gpu: usize,
        size: usize,
        _stream: StreamHandle,
    ) -> Result<()> {
        self.last_d2d_device
            .store(self.thread_device(), Ordering::Release);
        if size > 0 {
            unsafe { std::ptr::copy(src_gpu as *const u8, dst_gpu as *mut u8, size) };
        }
        self.d2d_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    unsafe fn memcpy_d2h_async(
        &self,
        dst_host: *mut u8,
        src_gpu: usize,
        size: usize,
        _stream: StreamHandle,
    ) -> Result<()> {
        if size > 0 {
            unsafe { std::ptr::copy_nonoverlapping(src_gpu as *const u8, dst_host, size) };
        }
        self.d2h_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn event_create_disable_timing(&self) -> Result<EventHandle> {
        let dev = self.thread_device();
        self.last_event_device.store(dev, Ordering::Release);
        let id = self.next_event_id.fetch_add(1, Ordering::Relaxed);
        let handle = EventHandle(id);
        self.events.lock().insert(
            handle,
            FakeEventState {
                ready: true,
                stream: None,
                device_id: dev,
            },
        );
        self.events_created.fetch_add(1, Ordering::Relaxed);
        Ok(handle)
    }

    fn event_destroy(&self, event: EventHandle) -> Result<()> {
        self.events.lock().remove(&event);
        self.events_destroyed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<()> {
        if self.fail_event_record.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected event_record failure".into()));
        }
        let cur = self.thread_device();
        let mut events = self.events.lock();
        let st = events
            .get_mut(&event)
            .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
        if st.device_id != cur {
            return Err(LoaderError::Gpu(format!(
                "fake event created on device {} recorded while active device is {cur}",
                st.device_id
            )));
        }
        self.last_event_device.store(cur, Ordering::Release);
        st.ready = self.auto_ready.load(Ordering::Acquire);
        st.stream = Some(stream);
        self.events_recorded.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn event_query(&self, event: EventHandle) -> Result<bool> {
        let events = self.events.lock();
        let st = events
            .get(&event)
            .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
        Ok(st.ready)
    }

    fn event_synchronize(&self, event: EventHandle) -> Result<()> {
        let mut events = self.events.lock();
        let st = events
            .get_mut(&event)
            .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
        st.ready = true;
        self.event_syncs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn stream_wait_event(&self, _stream: StreamHandle, event: EventHandle) -> Result<()> {
        let events = self.events.lock();
        if !events.contains_key(&event) {
            return Err(LoaderError::Gpu("unknown fake event".into()));
        }
        self.stream_waits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn stream_synchronize(&self, stream: StreamHandle) -> Result<()> {
        let mut events = self.events.lock();
        for st in events.values_mut() {
            if st.stream == Some(stream) {
                st.ready = true;
            }
        }
        self.stream_syncs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn stream_query(&self, stream: StreamHandle) -> Result<bool> {
        self.stream_queries.fetch_add(1, Ordering::Relaxed);
        let events = self.events.lock();
        let all_ready = events
            .values()
            .filter(|st| st.stream == Some(stream))
            .all(|st| st.ready);
        Ok(all_ready)
    }

    fn is_stream_capturing(&self, _stream: StreamHandle) -> Result<bool> {
        Ok(self.capturing.load(Ordering::Acquire))
    }

    fn get_device(&self) -> Result<i32> {
        Ok(self.thread_device())
    }

    fn set_device(&self, device_id: i32) -> Result<()> {
        self.current_devices
            .lock()
            .insert(std::thread::current().id(), device_id);
        Ok(())
    }

    fn device_synchronize(&self, device_id: i32) -> Result<()> {
        self.device_syncs.fetch_add(1, Ordering::Relaxed);
        if self.fail_device_sync.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu(
                "injected device_synchronize failure".into(),
            ));
        }
        let mut events = self.events.lock();
        for ev in events.values_mut() {
            if ev.device_id == device_id {
                ev.ready = true;
            }
        }
        Ok(())
    }

    fn device_can_access_peer(&self, device_id: i32, peer_device_id: i32) -> Result<bool> {
        if device_id == peer_device_id {
            return Ok(false);
        }
        Ok(self
            .can_access_peer
            .lock()
            .contains(&(device_id, peer_device_id)))
    }

    fn device_enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> Result<()> {
        if device_id == peer_device_id {
            return Err(LoaderError::InvalidArgument(
                "cannot enable peer access from a device to itself".into(),
            ));
        }
        if self.fail_enable_peer.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu(
                "injected device_enable_peer_access failure".into(),
            ));
        }
        if !self
            .can_access_peer
            .lock()
            .contains(&(device_id, peer_device_id))
        {
            return Err(LoaderError::Gpu(format!(
                "peer access unsupported between {device_id} and {peer_device_id}"
            )));
        }
        self.enabled_peers
            .lock()
            .insert((device_id, peer_device_id));
        Ok(())
    }

    unsafe fn host_alloc_mapped(&self, size: usize) -> Result<*mut u8> {
        let layout = Layout::from_size_align(size, MAPPED_HOST_ALIGNMENT).map_err(|e| {
            LoaderError::InvalidArgument(format!("invalid mapped host layout: {e}"))
        })?;
        // SAFETY: `layout` has non-zero size (validated by caller / Layout) and valid power-of-two
        // alignment `MAPPED_HOST_ALIGNMENT`; returned pointer is checked for null before tracking.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(LoaderError::Capacity(format!(
                "failed to allocate {size} bytes of mapped host memory"
            )));
        }
        self.mapped_live.lock().insert(ptr as usize, size);
        self.mapped_allocs.fetch_add(1, Ordering::Relaxed);
        Ok(ptr)
    }

    unsafe fn host_free_mapped(&self, ptr: *mut u8, size: usize) -> Result<()> {
        let recorded = self.mapped_live.lock().remove(&(ptr as usize));
        let Some(recorded_size) = recorded else {
            return Err(LoaderError::State(
                "host_free_mapped called for unknown or already-freed pointer".into(),
            ));
        };
        debug_assert_eq!(recorded_size, size);
        let layout =
            Layout::from_size_align(recorded_size, MAPPED_HOST_ALIGNMENT).map_err(|e| {
                LoaderError::InvalidArgument(format!("invalid mapped host layout: {e}"))
            })?;
        // SAFETY: `ptr` was removed from `self.mapped_live`, proving it was allocated by
        // `alloc_zeroed(layout)` above and is deallocated exactly once with the identical layout.
        unsafe { dealloc(ptr, layout) };
        self.mapped_frees.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    unsafe fn host_get_device_pointer(&self, host_ptr: *mut u8, _device_id: i32) -> Result<usize> {
        let addr = host_ptr as usize;
        let in_alloc = self.mapped_live.lock().contains_key(&addr);
        let in_reg = !in_alloc && self.registered_mapped.lock().contains(&addr);
        if !in_alloc && !in_reg {
            return Err(LoaderError::State(
                "host_get_device_pointer called for unknown host pointer".into(),
            ));
        }
        Ok(addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_host_buffer_alloc_zero_devptr_and_raii_drop() {
        let fake = Arc::new(FakeGpuRuntime::new());
        let rt: Arc<dyn GpuRuntime> = fake.clone();

        {
            let buf = MappedHostBuffer::alloc(rt.clone(), 4096).expect("alloc");
            assert_eq!(buf.size(), 4096);
            assert!(!buf.is_closed());
            assert_eq!(buf.host_ptr() % MAPPED_HOST_ALIGNMENT, 0);
            let dev0 = buf.device_pointer(0).expect("dev0");
            let dev1 = buf.device_pointer(1).expect("dev1");
            assert_eq!(dev0, buf.host_ptr());
            assert_eq!(dev1, buf.host_ptr());

            // Write non-zero bytes and verify zero() clears them.
            unsafe {
                std::ptr::write_bytes(buf.host_ptr() as *mut u8, 0xAB, 64);
                assert_eq!(*(buf.host_ptr() as *const u8), 0xAB);
            }
            buf.zero().expect("zero");
            unsafe {
                assert_eq!(*(buf.host_ptr() as *const u8), 0);
            }

            assert_eq!(fake.stats().live_mapped_allocs, 1);
            buf.close().expect("close");
            // Double close is idempotent.
            buf.close().expect("second close");
            assert!(buf.is_closed());
            assert!(buf.device_pointer(0).is_err());
            assert!(buf.zero().is_err());
        }

        let st = fake.stats();
        assert_eq!(st.mapped_allocs, 1);
        assert_eq!(st.mapped_frees, 1);
        assert_eq!(st.live_mapped_allocs, 0);

        // Verify Drop frees without explicit close().
        {
            let _buf = MappedHostBuffer::alloc(rt, 512).expect("alloc2");
            assert_eq!(fake.stats().live_mapped_allocs, 1);
        }
        assert_eq!(fake.stats().live_mapped_allocs, 0);
        assert_eq!(fake.stats().mapped_frees, 2);
    }

    #[test]
    fn fake_peer_access_and_stream_query() {
        let fake = FakeGpuRuntime::new();
        assert!(!fake.device_can_access_peer(0, 1).expect("can_access"));
        assert!(fake.device_enable_peer_access(0, 1).is_err());

        fake.set_peer_access(0, 1, true);
        assert!(fake.device_can_access_peer(0, 1).expect("can_access"));
        fake.device_enable_peer_access(0, 1).expect("enable");
        // Idempotent second enable.
        fake.device_enable_peer_access(0, 1).expect("enable2");
        assert_eq!(fake.stats().enabled_peer_pairs, 1);

        fake.set_fail_enable_peer(true);
        assert!(fake.device_enable_peer_access(0, 1).is_err());

        assert!(fake.stream_query(StreamHandle(0)).expect("query"));
        assert_eq!(fake.stats().stream_queries, 1);
    }

    #[test]
    fn mapped_host_buffer_concurrent_zero_devptr_and_close_is_race_free() {
        let fake = Arc::new(FakeGpuRuntime::new());
        let rt: Arc<dyn GpuRuntime> = fake.clone();
        assert!(MappedHostBuffer::alloc(rt.clone(), 0).is_err());
        assert!(MappedHostBuffer::alloc(rt.clone(), (isize::MAX as usize) + 1).is_err());

        for _ in 0..32 {
            let buf = Arc::new(MappedHostBuffer::alloc(rt.clone(), 16 * 1024).expect("alloc"));
            let barrier = Arc::new(std::sync::Barrier::new(4));

            let mut handles = Vec::new();
            for tid in 0..3 {
                let b = buf.clone();
                let bar = barrier.clone();
                handles.push(std::thread::spawn(move || {
                    bar.wait();
                    for _ in 0..16 {
                        if tid == 0 {
                            let _ = b.zero();
                        } else if tid == 1 {
                            let _ = b.device_pointer(0);
                        } else {
                            let _ = b.close();
                        }
                    }
                }));
            }
            barrier.wait();
            let _ = buf.close();
            for h in handles {
                h.join().expect("thread join");
            }
            assert!(buf.is_closed());
        }
        assert_eq!(fake.stats().live_mapped_allocs, 0);
        assert_eq!(fake.stats().mapped_allocs, fake.stats().mapped_frees);
    }

    #[test]
    fn mapped_host_buffer_lease_blocks_close_and_zero_until_released() {
        let fake = Arc::new(FakeGpuRuntime::new());
        let rt: Arc<dyn GpuRuntime> = fake.clone();
        let buf = Arc::new(MappedHostBuffer::alloc(rt, 4096).expect("alloc"));
        let dev_lease = buf.lease(Some(0)).expect("dev_lease");
        assert_eq!(dev_lease.data_ptr(), buf.host_ptr());
        assert_eq!(buf.lease_count(), 1);
        assert!(matches!(buf.close(), Err(LoaderError::State(_))));
        assert!(matches!(buf.zero(), Err(LoaderError::State(_))));
        assert!(!buf.is_closed());

        let host_lease = buf.lease(None).expect("host_lease");
        assert_eq!(host_lease.host_ptr(), buf.host_ptr());
        assert_eq!(buf.lease_count(), 2);
        drop(dev_lease);
        assert_eq!(buf.lease_count(), 1);
        assert!(matches!(buf.close(), Err(LoaderError::State(_))));
        assert!(matches!(buf.zero(), Err(LoaderError::State(_))));

        drop(host_lease);
        assert_eq!(buf.lease_count(), 0);
        buf.zero().expect("zero after release");
        buf.close().expect("close after release");
        assert!(buf.is_closed());
        assert!(matches!(buf.lease(Some(0)), Err(LoaderError::State(_))));
        assert!(matches!(buf.lease(None), Err(LoaderError::State(_))));
        assert_eq!(fake.stats().live_mapped_allocs, 0);
    }

    #[test]
    fn mapped_host_buffer_from_registered_region_lifecycle_and_negative_checks() {
        let fake = Arc::new(FakeGpuRuntime::new());
        let rt: Arc<dyn GpuRuntime> = fake.clone();

        // Rejects unregistered and portable-only regions without leaking registrations.
        let unreg = AlignedRegion::allocate(4096).expect("alloc unreg");
        assert!(matches!(
            MappedHostBuffer::from_registered_region(unreg, 256),
            Err(LoaderError::State(_))
        ));
        let portable = AlignedRegion::allocate_pinned(4096, rt.clone()).expect("alloc portable");
        assert!(matches!(
            MappedHostBuffer::from_registered_region(portable, 256),
            Err(LoaderError::State(_))
        ));
        assert_eq!(fake.stats().registered_regions, 0);
        assert_eq!(fake.stats().live_mapped_allocs, 0);

        // Rejects 0 and out-of-bounds logical_size while unregistering region on drop.
        let mut r_bad = AlignedRegion::allocate(4096).expect("alloc bad");
        r_bad.register_mapped(rt.clone()).expect("register_mapped");
        assert!(matches!(
            MappedHostBuffer::from_registered_region(r_bad, 0),
            Err(LoaderError::InvalidArgument(_))
        ));
        let mut r_big = AlignedRegion::allocate(4096).expect("alloc big");
        let cap = r_big.len();
        r_big.register_mapped(rt.clone()).expect("register_mapped");
        assert!(matches!(
            MappedHostBuffer::from_registered_region(r_big, cap + 1),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert_eq!(fake.stats().registered_regions, 0);
        assert_eq!(fake.stats().live_mapped_allocs, 0);

        // Populate before register_mapped, wrap with logical_size < page_size, verify bytes stay intact.
        let mut reg = AlignedRegion::allocate(4096).expect("alloc");
        reg.as_mut_slice()[..300].fill(0x5C);
        reg.register_mapped(rt.clone()).expect("register_mapped");
        let buf = Arc::new(MappedHostBuffer::from_registered_region(reg, 300).expect("wrap"));
        assert_eq!(buf.size(), 300);
        assert_eq!(fake.stats().registered_regions, 1);
        assert_eq!(fake.stats().live_mapped_allocs, 1);
        assert_eq!(buf.device_pointer(0).expect("devptr"), buf.host_ptr());
        unsafe {
            assert_eq!(
                std::slice::from_raw_parts(buf.host_ptr() as *const u8, 300),
                &[0x5Cu8; 300]
            );
        }

        let lease = buf.lease(Some(0)).expect("lease");
        assert_eq!(lease.size(), 300);
        assert!(matches!(buf.close(), Err(LoaderError::State(_))));
        assert!(matches!(buf.zero(), Err(LoaderError::State(_))));
        drop(lease);

        buf.zero().expect("zero");
        unsafe {
            assert_eq!(*(buf.host_ptr() as *const u8), 0);
        }
        buf.close().expect("close");
        buf.close().expect("idempotent close");
        assert!(buf.is_closed());
        assert_eq!(fake.stats().registered_regions, 0);
        assert_eq!(fake.stats().live_mapped_allocs, 0);
        assert_eq!(fake.stats().mapped_allocs, fake.stats().mapped_frees);
    }
}
