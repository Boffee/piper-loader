use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::thread::ThreadId;

use libloading::Library;
use parking_lot::Mutex;

use crate::error::{LoaderError, Result};

/// Validate that a destination GPU pointer range `[ptr, ptr + nbytes)` is non-null and
/// non-wrapping whenever `nbytes > 0`.
pub(crate) fn validate_gpu_range(ptr: usize, nbytes: usize) -> Result<()> {
    if nbytes > 0 && (ptr == 0 || ptr.checked_add(nbytes).is_none()) {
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

/// C ABI callback signature for `cudaLaunchHostFunc` and `hipLaunchHostFunc`.
///
/// Targets 64-bit Linux and 64-bit Windows (`x86_64` / `aarch64`), where `"C"` matches both
/// `CUDART_CB` (`__stdcall` on x64 is the unified Microsoft x64 ABI) and `hipHostFn_t`.
/// Callbacks MUST NOT invoke any CUDA/HIP runtime or driver API functions and MUST NOT
/// unwind across the C FFI boundary.
pub type HostFuncCallback = unsafe extern "C" fn(*mut c_void);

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
    /// `ptr` must point to a valid, page-aligned host allocation of at least `size` bytes
    /// that outlives the registration until `host_unregister`.
    unsafe fn host_register(&self, ptr: *mut u8, size: usize) -> Result<()>;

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

    /// Resolve the device virtual address for a `host_alloc_mapped` buffer on `device_id`.
    /// Restores the calling thread's active device on exit.
    ///
    /// # Safety
    /// `host_ptr` must be a live allocation returned by `host_alloc_mapped`.
    unsafe fn host_get_device_pointer(&self, host_ptr: *mut u8, device_id: i32) -> Result<usize>;

    /// Whether this runtime resolved `{cuda,hip}LaunchHostFunc` (always `true` for
    /// [`FakeGpuRuntime`] unless disabled in tests).
    fn supports_host_func(&self) -> bool;

    /// Enqueue a native host callback on `stream` (capturable as a CUDA/HIP Graph Host Node).
    ///
    /// # Safety
    /// - `stream` must be `0` or a live stream handle on the active device.
    /// - `callback` must never call any CUDA/HIP runtime or driver API and must never unwind
    ///   across the C FFI boundary.
    /// - `user_data` must remain valid for every execution of `callback` (including repeated
    ///   CUDA/HIP Graph replays) until all streams and graphs referencing this launch have been
    ///   synchronized or destroyed.
    unsafe fn launch_host_func(
        &self,
        stream: StreamHandle,
        callback: HostFuncCallback,
        user_data: *mut c_void,
    ) -> Result<()>;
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
/// Serializes `zero()`, `device_pointer()`, and `close()` via an internal mutex so concurrent
/// callers cannot race a host write or FFI lookup against deallocation. Callers must still
/// synchronize every GPU device that touched this buffer before closing or dropping it.
pub struct MappedHostBuffer {
    runtime: Arc<dyn GpuRuntime>,
    host_ptr: Mutex<Option<MappedPtr>>,
    size: usize,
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
        let Some(non_null) = NonNull::new(raw) else {
            return Err(LoaderError::Gpu("host_alloc_mapped returned null".into()));
        };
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
            host_ptr: Mutex::new(Some(MappedPtr(non_null))),
            size,
        })
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.size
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
    pub fn device_pointer(&self, device_id: i32) -> Result<usize> {
        let guard = self.host_ptr.lock();
        let Some(host) = *guard else {
            return Err(LoaderError::State("MappedHostBuffer is closed".into()));
        };
        // SAFETY: Holding `self.host_ptr` mutex with `Some(host)` prevents concurrent `close()`.
        let dev_ptr = unsafe {
            self.runtime
                .host_get_device_pointer(host.0.as_ptr(), device_id)?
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

    /// Zero all bytes of this host buffer.
    ///
    /// Caller must ensure all GPU streams referencing this buffer are synchronized first.
    pub fn zero(&self) -> Result<()> {
        let guard = self.host_ptr.lock();
        let Some(host) = *guard else {
            return Err(LoaderError::State("MappedHostBuffer is closed".into()));
        };
        // SAFETY: Holding `self.host_ptr` serializes against concurrent `zero()` and `close()`,
        // and `host` is valid and writable for `self.size <= isize::MAX` bytes.
        unsafe { std::ptr::write_bytes(host.0.as_ptr(), 0, self.size) };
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
        // (allocated by `self.runtime.host_alloc_mapped(self.size)`) is freed at most once
        // after no concurrent `zero()` or `device_pointer()` can access it.
        unsafe { self.runtime.host_free_mapped(host.0.as_ptr(), self.size) }
    }
}

impl std::fmt::Debug for MappedHostBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedHostBuffer")
            .field("backend", &self.runtime.backend())
            .field("size", &self.size)
            .field("is_closed", &self.is_closed())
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
const HOST_REGISTER_PORTABLE: c_uint = 0x01;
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
type FnLaunchHostFunc = unsafe extern "C" fn(*mut c_void, HostFuncCallback, *mut c_void) -> c_int;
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
    launch_host_func: Option<FnLaunchHostFunc>,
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

// SAFETY: C function pointers in `GpuSymbols` and the loaded OS library handle are thread-safe.
unsafe impl Send for DynamicGpuRuntime {}
// SAFETY: All `GpuSymbols` calls are thread-safe CUDA/HIP runtime entry points and `_library` is immutable.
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
            // SAFETY: `lib` is the live process handle; `resolve_symbols` binds matching CUDA/HIP C ABI symbols.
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
            if let Ok(lib) = lib_res {
                // SAFETY: `lib` is kept alive inside `DynamicGpuRuntime._library` for the lifetime of `syms`.
                if let Ok(syms) = unsafe { resolve_symbols(&lib, kind, prefix) } {
                    return Ok(Self {
                        kind,
                        _library: Some(lib),
                        syms,
                    });
                }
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
        // SAFETY: `{cuda,hip}GetErrorString` returns either null or a static NUL-terminated C string.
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

    fn check_and_clear(&self, code: c_int, op: &str) -> Result<()> {
        if code != 0 {
            // SAFETY: `{cuda,hip}GetLastError` takes no pointers and clears only this thread's
            // sticky runtime error so fallback/drop recovery calls remain unpoisoned.
            let _ = unsafe { (self.syms.get_last_error)() };
        }
        self.check(code, op)
    }

    fn check_query(&self, code: c_int, op: &str) -> Result<bool> {
        if code == 0 {
            Ok(true)
        } else if code == ERROR_NOT_READY {
            Ok(false)
        } else {
            self.check(code, op)?;
            unreachable!()
        }
    }
}

#[cfg(unix)]
fn open_library(name: &str, loaded_only: bool) -> std::result::Result<Library, libloading::Error> {
    if loaded_only {
        let flags = libc::RTLD_LAZY | libc::RTLD_NOLOAD;
        // SAFETY: Opens an already-loaded CUDA/HIP runtime shared library handle by known SONAME.
        unsafe { libloading::os::unix::Library::open(Some(name), flags) }.map(Library::from)
    } else {
        // SAFETY: Loads a standard CUDA/HIP runtime shared library (`libcudart` / `libamdhip64`).
        unsafe { Library::new(name) }
    }
}

#[cfg(windows)]
fn open_library(name: &str, loaded_only: bool) -> std::result::Result<Library, libloading::Error> {
    if loaded_only {
        libloading::os::windows::Library::open_already_loaded(name).map(Library::from)
    } else {
        // SAFETY: Loads a standard CUDA/HIP runtime DLL (`cudart64_*` / `amdhip64*`).
        unsafe { Library::new(name) }
    }
}

unsafe fn load_sym<T: Copy>(lib: &Library, prefix: &str, suffix: &str) -> Result<T> {
    let sym_name = format!("{prefix}{suffix}\0");
    // SAFETY: Caller guarantees `T` matches the exact C ABI signature of `{prefix}{suffix}`
    // and keeps `lib` loaded for the lifetime of the returned function pointer.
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
    unsafe {
        Ok(GpuSymbols {
            host_register: load_sym(lib, prefix, "HostRegister")?,
            host_unregister: load_sym(lib, prefix, "HostUnregister")?,
            host_alloc: load_sym(lib, prefix, alloc_suffix)?,
            host_free: load_sym(lib, prefix, free_suffix)?,
            host_get_device_pointer: load_sym(lib, prefix, "HostGetDevicePointer")?,
            memcpy_async: load_sym(lib, prefix, "MemcpyAsync")?,
            event_create_with_flags: load_sym(lib, prefix, "EventCreateWithFlags")?,
            event_destroy: load_sym(lib, prefix, "EventDestroy")?,
            event_record: load_sym(lib, prefix, "EventRecord")?,
            event_query: load_sym(lib, prefix, "EventQuery")?,
            event_synchronize: load_sym(lib, prefix, "EventSynchronize")?,
            stream_wait_event: load_sym(lib, prefix, "StreamWaitEvent")?,
            stream_synchronize: load_sym(lib, prefix, "StreamSynchronize")?,
            stream_query: load_sym(lib, prefix, "StreamQuery")?,
            stream_is_capturing: load_sym(lib, prefix, "StreamIsCapturing").ok(),
            launch_host_func: load_sym(lib, prefix, "LaunchHostFunc").ok(),
            get_device: load_sym(lib, prefix, "GetDevice")?,
            set_device: load_sym(lib, prefix, "SetDevice")?,
            device_synchronize: load_sym(lib, prefix, "DeviceSynchronize")?,
            device_can_access_peer: load_sym(lib, prefix, "DeviceCanAccessPeer")?,
            device_enable_peer_access: load_sym(lib, prefix, "DeviceEnablePeerAccess")?,
            get_last_error: load_sym(lib, prefix, "GetLastError")?,
            get_error_string: load_sym(lib, prefix, "GetErrorString")?,
        })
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

impl GpuRuntime for DynamicGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        self.kind
    }

    unsafe fn host_register(&self, ptr: *mut u8, size: usize) -> Result<()> {
        // SAFETY: Caller guarantees `[ptr, ptr + size)` is a live page-aligned host allocation.
        let code = unsafe {
            (self.syms.host_register)(ptr.cast::<c_void>(), size, HOST_REGISTER_PORTABLE)
        };
        self.check_and_clear(code, "HostRegister")
    }

    unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()> {
        // SAFETY: Caller guarantees `ptr` was registered by `host_register` and no DMA is in flight.
        let code = unsafe { (self.syms.host_unregister)(ptr.cast::<c_void>()) };
        self.check_and_clear(code, "HostUnregister")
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
        // SAFETY: Caller guarantees `src_host` and `dst_gpu` remain valid for `size` bytes until
        // the async copy on `stream` completes.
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

    fn event_create_disable_timing(&self) -> Result<EventHandle> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `&mut raw` is valid writable out-parameter storage for `{cuda,hip}EventCreateWithFlags`.
        let code = unsafe { (self.syms.event_create_with_flags)(&mut raw, EVENT_DISABLE_TIMING) };
        self.check(code, "EventCreateWithFlags")?;
        Ok(EventHandle(raw as usize))
    }

    fn event_destroy(&self, event: EventHandle) -> Result<()> {
        // SAFETY: `event` is a live opaque CUDA/HIP event handle created by this runtime.
        let code = unsafe { (self.syms.event_destroy)(event.0 as *mut c_void) };
        self.check(code, "EventDestroy")
    }

    fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<()> {
        // SAFETY: `event` and `stream` are live opaque CUDA/HIP handles (or default stream 0).
        let code =
            unsafe { (self.syms.event_record)(event.0 as *mut c_void, stream.0 as *mut c_void) };
        self.check(code, "EventRecord")
    }

    fn event_query(&self, event: EventHandle) -> Result<bool> {
        // SAFETY: `event` is a live opaque CUDA/HIP event handle.
        let code = unsafe { (self.syms.event_query)(event.0 as *mut c_void) };
        self.check_query(code, "EventQuery")
    }

    fn event_synchronize(&self, event: EventHandle) -> Result<()> {
        // SAFETY: `event` is a live opaque CUDA/HIP event handle.
        let code = unsafe { (self.syms.event_synchronize)(event.0 as *mut c_void) };
        self.check(code, "EventSynchronize")
    }

    fn stream_wait_event(&self, stream: StreamHandle, event: EventHandle) -> Result<()> {
        // SAFETY: `stream` and `event` are live opaque CUDA/HIP handles (or default stream 0).
        let code = unsafe {
            (self.syms.stream_wait_event)(stream.0 as *mut c_void, event.0 as *mut c_void, 0)
        };
        self.check(code, "StreamWaitEvent")
    }

    fn stream_synchronize(&self, stream: StreamHandle) -> Result<()> {
        // SAFETY: `stream` is either `0` (default stream) or a live opaque CUDA/HIP stream handle.
        let code = unsafe { (self.syms.stream_synchronize)(stream.0 as *mut c_void) };
        self.check(code, "StreamSynchronize")
    }

    fn stream_query(&self, stream: StreamHandle) -> Result<bool> {
        // SAFETY: `stream` is either `0` (default stream) or an opaque live CUDA/HIP stream handle.
        let code = unsafe { (self.syms.stream_query)(stream.0 as *mut c_void) };
        self.check_query(code, "StreamQuery")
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
        self.check_and_clear(code, "HostAlloc(Mapped)")?;
        Ok(raw.cast::<u8>())
    }

    unsafe fn host_free_mapped(&self, ptr: *mut u8, _size: usize) -> Result<()> {
        // SAFETY: Caller guarantees `ptr` was returned by `host_alloc_mapped` on this runtime,
        // has not already been freed, and has no in-flight GPU reads or writes.
        let code = unsafe { (self.syms.host_free)(ptr.cast::<c_void>()) };
        self.check_and_clear(code, "HostFree(Mapped)")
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
        self.check_and_clear(code, "HostGetDevicePointer")?;
        Ok(dev_ptr as usize)
    }

    fn supports_host_func(&self) -> bool {
        self.syms.launch_host_func.is_some()
    }

    unsafe fn launch_host_func(
        &self,
        stream: StreamHandle,
        callback: HostFuncCallback,
        user_data: *mut c_void,
    ) -> Result<()> {
        let Some(func) = self.syms.launch_host_func else {
            return Err(LoaderError::Gpu(format!(
                "{:?} LaunchHostFunc symbol is unavailable on this runtime",
                self.kind
            )));
        };
        // SAFETY: Caller guarantees `stream` is valid on the active device, `callback` never calls
        // any CUDA/HIP API or unwinds across FFI, and `user_data` outlives all invocations.
        let code = unsafe { func(stream.0 as *mut c_void, callback, user_data) };
        self.check_and_clear(code, "LaunchHostFunc")
    }
}

// --- Deterministic CPU FakeGpuRuntime (for unit & integration tests) --------

#[derive(Debug, Default, Clone)]
pub struct FakeGpuStats {
    pub h2d_calls: u64,
    pub h2d_bytes: u64,
    pub events_created: u64,
    pub events_destroyed: u64,
    pub events_recorded: u64,
    pub event_queries: u64,
    pub stream_waits: u64,
    pub event_syncs: u64,
    pub stream_syncs: u64,
    pub stream_queries: u64,
    pub device_syncs: u64,
    pub host_register_calls: u64,
    pub host_unregister_calls: u64,
    pub registered_regions: usize,
    pub mapped_allocs: u64,
    pub mapped_frees: u64,
    pub live_mapped_allocs: usize,
    pub enabled_peer_pairs: usize,
    pub host_func_calls: u64,
}

struct FakeEventState {
    ready: bool,
    stream: Option<StreamHandle>,
    device_id: i32,
    record_seq: u64,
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
    supports_host_func: AtomicBool,
    fail_host_func: AtomicBool,
    fail_h2d_countdown: AtomicU64,
    current_devices: Mutex<HashMap<ThreadId, i32>>,
    last_h2d_device: AtomicI32,
    last_event_device: AtomicI32,
    last_unregister_device: AtomicI32,
    last_host_func_device: AtomicI32,
    next_event_id: AtomicUsize,
    h2d_calls: AtomicU64,
    h2d_bytes: AtomicU64,
    events_created: AtomicU64,
    events_destroyed: AtomicU64,
    events_recorded: AtomicU64,
    event_queries: AtomicU64,
    stream_waits: AtomicU64,
    event_syncs: AtomicU64,
    stream_syncs: AtomicU64,
    stream_queries: AtomicU64,
    device_syncs: AtomicU64,
    host_register_calls: AtomicU64,
    host_unregister_calls: AtomicU64,
    mapped_allocs: AtomicU64,
    mapped_frees: AtomicU64,
    host_func_calls: AtomicU64,
    events: Mutex<HashMap<EventHandle, FakeEventState>>,
    registered: Mutex<HashSet<usize>>,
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
            supports_host_func: AtomicBool::new(true),
            fail_host_func: AtomicBool::new(false),
            fail_h2d_countdown: AtomicU64::new(0),
            current_devices: Mutex::new(HashMap::new()),
            last_h2d_device: AtomicI32::new(-1),
            last_event_device: AtomicI32::new(-1),
            last_unregister_device: AtomicI32::new(-1),
            last_host_func_device: AtomicI32::new(-1),
            next_event_id: AtomicUsize::new(1),
            h2d_calls: AtomicU64::new(0),
            h2d_bytes: AtomicU64::new(0),
            events_created: AtomicU64::new(0),
            events_destroyed: AtomicU64::new(0),
            events_recorded: AtomicU64::new(0),
            event_queries: AtomicU64::new(0),
            stream_waits: AtomicU64::new(0),
            event_syncs: AtomicU64::new(0),
            stream_syncs: AtomicU64::new(0),
            stream_queries: AtomicU64::new(0),
            device_syncs: AtomicU64::new(0),
            host_register_calls: AtomicU64::new(0),
            host_unregister_calls: AtomicU64::new(0),
            mapped_allocs: AtomicU64::new(0),
            mapped_frees: AtomicU64::new(0),
            host_func_calls: AtomicU64::new(0),
            events: Mutex::new(HashMap::new()),
            registered: Mutex::new(HashSet::new()),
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
    pub fn last_event_device(&self) -> i32 {
        self.last_event_device.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn last_unregister_device(&self) -> i32 {
        self.last_unregister_device.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn last_host_func_device(&self) -> i32 {
        self.last_host_func_device.load(Ordering::Acquire)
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

    pub fn set_supports_host_func(&self, supported: bool) {
        self.supports_host_func.store(supported, Ordering::Release);
    }

    pub fn set_fail_host_func(&self, fail: bool) {
        self.fail_host_func.store(fail, Ordering::Release);
    }

    /// Inject a one-shot failure on the `call_index`-th subsequent `memcpy_h2d_async`
    /// (`0` disables injection, `1` fails the very next H2D, `2` succeeds once then fails).
    pub fn set_fail_h2d_on_call(&self, call_index: u64) {
        self.fail_h2d_countdown.store(call_index, Ordering::Release);
    }

    #[must_use]
    pub fn stats(&self) -> FakeGpuStats {
        let registered_regions = self.registered.lock().len();
        let live_mapped_allocs = self.mapped_live.lock().len();
        let enabled_peer_pairs = self.enabled_peers.lock().len();
        FakeGpuStats {
            h2d_calls: self.h2d_calls.load(Ordering::Relaxed),
            h2d_bytes: self.h2d_bytes.load(Ordering::Relaxed),
            events_created: self.events_created.load(Ordering::Relaxed),
            events_destroyed: self.events_destroyed.load(Ordering::Relaxed),
            events_recorded: self.events_recorded.load(Ordering::Relaxed),
            event_queries: self.event_queries.load(Ordering::Relaxed),
            stream_waits: self.stream_waits.load(Ordering::Relaxed),
            event_syncs: self.event_syncs.load(Ordering::Relaxed),
            stream_syncs: self.stream_syncs.load(Ordering::Relaxed),
            stream_queries: self.stream_queries.load(Ordering::Relaxed),
            device_syncs: self.device_syncs.load(Ordering::Relaxed),
            host_register_calls: self.host_register_calls.load(Ordering::Relaxed),
            host_unregister_calls: self.host_unregister_calls.load(Ordering::Relaxed),
            registered_regions,
            mapped_allocs: self.mapped_allocs.load(Ordering::Relaxed),
            mapped_frees: self.mapped_frees.load(Ordering::Relaxed),
            live_mapped_allocs,
            enabled_peer_pairs,
            host_func_calls: self.host_func_calls.load(Ordering::Relaxed),
        }
    }
}

impl GpuRuntime for FakeGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        GpuBackendKind::Fake
    }

    unsafe fn host_register(&self, ptr: *mut u8, _size: usize) -> Result<()> {
        self.host_register_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_host_register.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected host_register failure".into()));
        }
        self.registered.lock().insert(ptr as usize);
        Ok(())
    }

    unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()> {
        self.host_unregister_calls.fetch_add(1, Ordering::Relaxed);
        self.last_unregister_device
            .store(self.thread_device(), Ordering::Release);
        if self.fail_host_unregister.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected host_unregister failure".into()));
        }
        self.registered.lock().remove(&(ptr as usize));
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
            // SAFETY: Caller guarantees `src_host` and `dst_gpu` are valid non-overlapping buffers of `size` bytes.
            unsafe { std::ptr::copy_nonoverlapping(src_host, dst_gpu as *mut u8, size) };
        }
        self.h2d_calls.fetch_add(1, Ordering::Relaxed);
        self.h2d_bytes.fetch_add(size as u64, Ordering::Relaxed);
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
                record_seq: 0,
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
        st.record_seq = self.events_recorded.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(())
    }

    fn event_query(&self, event: EventHandle) -> Result<bool> {
        self.event_queries.fetch_add(1, Ordering::Relaxed);
        let events = self.events.lock();
        let st = events
            .get(&event)
            .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
        Ok(st.ready)
    }

    fn event_synchronize(&self, event: EventHandle) -> Result<()> {
        let mut events = self.events.lock();
        let (dev, stream, seq) = {
            let st = events
                .get_mut(&event)
                .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
            st.ready = true;
            (st.device_id, st.stream, st.record_seq)
        };
        // FIFO stream semantics: syncing an event also completes all earlier events on the same stream.
        if let Some(stream) = stream {
            for st in events.values_mut() {
                if st.device_id == dev && st.stream == Some(stream) && st.record_seq <= seq {
                    st.ready = true;
                }
            }
        }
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
        if !self.mapped_live.lock().contains_key(&addr) {
            return Err(LoaderError::State(
                "host_get_device_pointer called for unknown host pointer".into(),
            ));
        }
        Ok(addr)
    }

    fn supports_host_func(&self) -> bool {
        self.supports_host_func.load(Ordering::Acquire)
    }

    unsafe fn launch_host_func(
        &self,
        _stream: StreamHandle,
        callback: HostFuncCallback,
        user_data: *mut c_void,
    ) -> Result<()> {
        if !self.supports_host_func.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu(
                "fake runtime host_func support disabled".into(),
            ));
        }
        if self.fail_host_func.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected launch_host_func failure".into()));
        }
        self.last_host_func_device
            .store(self.thread_device(), Ordering::Release);
        self.host_func_calls.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller guarantees `callback` and `user_data` uphold the `launch_host_func`
        // contract; executing synchronously models immediate completion on the fake CPU stream.
        unsafe { callback(user_data) };
        Ok(())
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
            // SAFETY: `buf` is a live 4096-byte `MappedHostBuffer` owned exclusively by this test.
            unsafe {
                std::ptr::write_bytes(buf.host_ptr() as *mut u8, 0xAB, 64);
                assert_eq!(*(buf.host_ptr() as *const u8), 0xAB);
            }
            buf.zero().expect("zero");
            // SAFETY: `buf` is still open and exclusively owned by this test.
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
    fn fake_launch_host_func_executes_and_respects_support_and_error_flags() {
        unsafe extern "C" fn bump(ctx: *mut c_void) {
            // SAFETY: Test passes a valid `&AtomicUsize` pointer.
            let counter = unsafe { &*(ctx.cast::<AtomicUsize>()) };
            counter.fetch_add(1, Ordering::Relaxed);
        }

        let fake = FakeGpuRuntime::new();
        assert!(fake.supports_host_func());
        fake.set_device(2).expect("set_device");
        let hits = AtomicUsize::new(0);
        // SAFETY: `bump` never calls GPU APIs or unwinds, and `hits` lives on this stack frame.
        unsafe {
            fake.launch_host_func(
                StreamHandle(7),
                bump,
                std::ptr::from_ref(&hits).cast::<c_void>().cast_mut(),
            )
            .expect("launch_host_func");
        }
        assert_eq!(hits.load(Ordering::Relaxed), 1);
        assert_eq!(fake.stats().host_func_calls, 1);
        assert_eq!(fake.last_host_func_device(), 2);

        fake.set_fail_host_func(true);
        let res_fail =
            // SAFETY: Same valid callback/data as above; runtime injects error before invoking.
            unsafe {
                fake.launch_host_func(
                    StreamHandle(7),
                    bump,
                    std::ptr::from_ref(&hits).cast::<c_void>().cast_mut(),
                )
            };
        assert!(res_fail.is_err());
        assert_eq!(hits.load(Ordering::Relaxed), 1);

        fake.set_fail_host_func(false);
        fake.set_supports_host_func(false);
        assert!(!fake.supports_host_func());
        let res_unsup =
            // SAFETY: Same valid callback/data as above; unsupported returns error.
            unsafe {
                fake.launch_host_func(
                    StreamHandle(7),
                    bump,
                    std::ptr::from_ref(&hits).cast::<c_void>().cast_mut(),
                )
            };
        assert!(res_unsup.is_err());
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
}
