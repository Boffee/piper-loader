use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::Arc;

use libloading::Library;

use super::{DeviceGuard, EventHandle, GpuBackendKind, GpuRuntime, PinnedHostRegion, StreamHandle};
use crate::error::{LoaderError, Result};

// Identical numeric constants in both CUDA Runtime API and HIP Runtime API:
const MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HOST_REGISTER_PORTABLE: c_uint = 0x01;
const HOST_REGISTER_MAPPED: c_uint = 0x02;
const HOST_ALLOCATE_PORTABLE: c_uint = 0x01;
const HOST_ALLOCATE_MAPPED: c_uint = 0x02;
const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;
const EVENT_DISABLE_TIMING: c_uint = 0x02;
const ERROR_NOT_READY: c_int = 600;
const ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;
const STREAM_CAPTURE_STATUS_NONE: c_int = 0;

macro_rules! define_gpu_symbols {
    (
        required { $($field:ident : $suffix:literal => $ty:ty),* $(,)? }
        host_alloc { $($alloc_field:ident : ($cuda:literal, $hip:literal) => $alloc_ty:ty),* $(,)? }
        optional { $($opt_field:ident : $opt_suffix:literal => $opt_ty:ty),* $(,)? }
    ) => {
        struct GpuSymbols {
            $($field: $ty,)*
            $($alloc_field: $alloc_ty,)*
            $($opt_field: Option<$opt_ty>,)*
        }

        unsafe fn resolve_symbols(
            library: &Library,
            kind: GpuBackendKind,
            prefix: &str,
        ) -> Result<GpuSymbols> {
            let is_cuda = match kind {
                GpuBackendKind::Cuda => true,
                GpuBackendKind::Hip => false,
                GpuBackendKind::Fake => {
                    return Err(LoaderError::InvalidArgument(
                        "cannot resolve symbols for Fake backend".into(),
                    ));
                }
            };
            // SAFETY: Each `load_symbol` binds an `extern "C"` function pointer matching the
            // official CUDA Runtime API (`cuda*`) / ROCm HIP Runtime API (`hip*`) C ABI;
            // `library` stays loaded inside `DynamicGpuRuntime._library` for the lifetime of `GpuSymbols`.
            unsafe {
                Ok(GpuSymbols {
                    $($field: load_symbol(library, prefix, $suffix)?,)*
                    $($alloc_field: load_symbol(library, prefix, if is_cuda { $cuda } else { $hip })?,)*
                    $($opt_field: load_symbol(library, prefix, $opt_suffix).ok(),)*
                })
            }
        }
    };
}

define_gpu_symbols! {
    required {
        host_register: "HostRegister" => unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int,
        host_unregister: "HostUnregister" => unsafe extern "C" fn(*mut c_void) -> c_int,
        host_get_device_pointer: "HostGetDevicePointer" => unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int,
        copy_async: "MemcpyAsync" => unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int,
        event_create_with_flags: "EventCreateWithFlags" => unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int,
        event_destroy: "EventDestroy" => unsafe extern "C" fn(*mut c_void) -> c_int,
        event_record: "EventRecord" => unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
        event_query: "EventQuery" => unsafe extern "C" fn(*mut c_void) -> c_int,
        event_synchronize: "EventSynchronize" => unsafe extern "C" fn(*mut c_void) -> c_int,
        stream_synchronize: "StreamSynchronize" => unsafe extern "C" fn(*mut c_void) -> c_int,
        stream_query: "StreamQuery" => unsafe extern "C" fn(*mut c_void) -> c_int,
        get_device: "GetDevice" => unsafe extern "C" fn(*mut c_int) -> c_int,
        set_device: "SetDevice" => unsafe extern "C" fn(c_int) -> c_int,
        device_synchronize: "DeviceSynchronize" => unsafe extern "C" fn() -> c_int,
        device_can_access_peer: "DeviceCanAccessPeer" => unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
        device_enable_peer_access: "DeviceEnablePeerAccess" => unsafe extern "C" fn(c_int, c_uint) -> c_int,
        get_last_error: "GetLastError" => unsafe extern "C" fn() -> c_int,
        get_error_string: "GetErrorString" => unsafe extern "C" fn(c_int) -> *const c_char,
    }
    host_alloc {
        host_allocate: ("HostAlloc", "HostMalloc") => unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
        host_free: ("FreeHost", "HostFree") => unsafe extern "C" fn(*mut c_void) -> c_int,
    }
    optional {
        stream_is_capturing: "StreamIsCapturing" => unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int,
    }
}

/// Runtime-loaded NVIDIA CUDA (`cudart`) or AMD ROCm (`amdhip64`) backend.
///
/// Requires zero build-time GPU SDK: dynamically binds to PyTorch's already-loaded
/// runtime library on Linux and Windows.
pub struct DynamicGpuRuntime {
    kind: GpuBackendKind,
    _library: Library,
    symbols: GpuSymbols,
}

// SAFETY: C function pointers in `GpuSymbols` and the loaded OS library handle are thread-safe.
unsafe impl Send for DynamicGpuRuntime {}
// SAFETY: All `GpuSymbols` calls are thread-safe CUDA/HIP runtime entry points and `_library` is immutable.
unsafe impl Sync for DynamicGpuRuntime {}

impl DynamicGpuRuntime {
    /// Create a dynamic CUDA or ROCm/HIP runtime, preferring whichever library is
    /// already mapped into the current process (e.g. by PyTorch).
    pub fn create_auto() -> Result<Self> {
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

    /// Explicitly create an NVIDIA CUDA (`cudart`) runtime.
    pub fn create_cuda() -> Result<Self> {
        Self::try_load_backend(GpuBackendKind::Cuda, true)
            .or_else(|_| Self::try_load_backend(GpuBackendKind::Cuda, false))
    }

    /// Explicitly create an AMD ROCm (`amdhip64`) runtime.
    pub fn create_hip() -> Result<Self> {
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
            let library = Library::from(libloading::os::unix::Library::this());
            // SAFETY: `library` is the live process handle; `resolve_symbols` binds matching CUDA/HIP C ABI symbols.
            if let Ok(symbols) = unsafe { resolve_symbols(&library, kind, prefix) } {
                return Ok(Self {
                    kind,
                    _library: library,
                    symbols,
                });
            }
        }

        for name in candidates {
            if let Ok(library) = open_library(name, loaded_only) {
                // SAFETY: `library` is kept alive inside `DynamicGpuRuntime._library` for the lifetime of `symbols`.
                if let Ok(symbols) = unsafe { resolve_symbols(&library, kind, prefix) } {
                    return Ok(Self {
                        kind,
                        _library: library,
                        symbols,
                    });
                }
            }
        }
        Err(LoaderError::Gpu(format!(
            "failed to locate {prefix} runtime symbols"
        )))
    }

    fn validate_code(&self, code: c_int, operation: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        // Clear this thread's sticky runtime error on every non-zero failure so recoverable
        // errors (e.g. capture sync errors, fallback paths, teardown) never poison later calls.
        // SAFETY: `{cuda,hip}GetLastError` takes no pointers and clears only thread-local error state.
        let _ = unsafe { (self.symbols.get_last_error)() };
        // SAFETY: `{cuda,hip}GetErrorString` returns either null or a static NUL-terminated C string.
        let message = unsafe {
            let pointer = (self.symbols.get_error_string)(code);
            if pointer.is_null() {
                format!("error code {code}")
            } else {
                CStr::from_ptr(pointer).to_string_lossy().into_owned()
            }
        };
        Err(LoaderError::Gpu(format!(
            "{:?} {operation} failed ({code}): {message}",
            self.kind
        )))
    }

    fn validate_query_code(&self, code: c_int, operation: &str) -> Result<bool> {
        if code == 0 {
            Ok(true)
        } else if code == ERROR_NOT_READY {
            if self.kind == GpuBackendKind::Hip {
                // ROCm 6 (`libamdhip64.so.6`) leaves `hipErrorNotReady` sticky in thread-local
                // `hipGetLastError()` on non-ready EventQuery/StreamQuery polls; clear it only on
                // HIP so CUDA never consumes an unrelated thread-local error on pending polls.
                // SAFETY: `hipGetLastError` takes no pointers and clears only thread-local state.
                let _ = unsafe { (self.symbols.get_last_error)() };
            }
            Ok(false)
        } else {
            self.validate_code(code, operation)?;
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

unsafe fn load_symbol<T: Copy>(library: &Library, prefix: &str, suffix: &str) -> Result<T> {
    let symbol_name = format!("{prefix}{suffix}\0");
    // SAFETY: Caller guarantees `T` matches the exact C ABI signature of `{prefix}{suffix}`
    // and keeps `library` loaded for the lifetime of the returned function pointer.
    let symbol: libloading::Symbol<'_, T> = unsafe { library.get(symbol_name.as_bytes()) }
        .map_err(|error| LoaderError::Gpu(format!("missing symbol {prefix}{suffix}: {error}")))?;
    Ok(*symbol)
}

impl GpuRuntime for DynamicGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        self.kind
    }

    fn allocate_pinned_host(self: Arc<Self>, size_bytes: usize) -> Result<PinnedHostRegion> {
        // On HIP, fine-grained coherent zero-copy requires `hipHostMalloc(..., Coherent)`;
        // CUDA keeps 2 MiB THP OS allocation + `cudaHostRegister(Portable | Mapped)`.
        let use_allocated_mapped = self.kind == GpuBackendKind::Hip;
        PinnedHostRegion::allocate(self, size_bytes, use_allocated_mapped)
    }

    unsafe fn register_host(&self, pointer: *mut u8, size_bytes: usize) -> Result<bool> {
        if self.kind == GpuBackendKind::Cuda {
            // SAFETY: Caller guarantees `[pointer, pointer + size_bytes)` is a live page-aligned host allocation.
            let code = unsafe {
                (self.symbols.host_register)(
                    pointer.cast::<c_void>(),
                    size_bytes,
                    HOST_REGISTER_PORTABLE | HOST_REGISTER_MAPPED,
                )
            };
            if code == 0 {
                return Ok(true);
            }
            // Clear sticky error and fall back to Portable-only DMA registration.
            // SAFETY: `{cuda,hip}GetLastError` takes no pointers and clears thread-local error state.
            let _ = unsafe { (self.symbols.get_last_error)() };
        }
        // SAFETY: Caller guarantees `[pointer, pointer + size_bytes)` is a live page-aligned host allocation.
        let code = unsafe {
            (self.symbols.host_register)(
                pointer.cast::<c_void>(),
                size_bytes,
                HOST_REGISTER_PORTABLE,
            )
        };
        self.validate_code(code, "HostRegister")?;
        Ok(false)
    }

    unsafe fn unregister_host(&self, pointer: *mut u8) -> Result<()> {
        // SAFETY: Caller guarantees `pointer` was registered via `register_host` and no DMA is in flight.
        let code = unsafe { (self.symbols.host_unregister)(pointer.cast::<c_void>()) };
        self.validate_code(code, "HostUnregister")
    }

    unsafe fn copy_h2d_async(
        &self,
        destination_gpu_pointer: usize,
        source_host: *const u8,
        size_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if size_bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `source_host` and `destination_gpu_pointer` remain valid for `size_bytes` bytes until
        // the async copy on `stream` completes.
        let code = unsafe {
            (self.symbols.copy_async)(
                destination_gpu_pointer as *mut c_void,
                source_host.cast::<c_void>(),
                size_bytes,
                MEMCPY_HOST_TO_DEVICE,
                stream.0 as *mut c_void,
            )
        };
        self.validate_code(code, "MemcpyAsync(H2D)")
    }

    fn create_event(&self) -> Result<EventHandle> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `&mut raw` is valid writable out-parameter storage for `{cuda,hip}EventCreateWithFlags`.
        let code =
            unsafe { (self.symbols.event_create_with_flags)(&mut raw, EVENT_DISABLE_TIMING) };
        self.validate_code(code, "EventCreateWithFlags")?;
        Ok(EventHandle(raw as usize))
    }

    fn destroy_event(&self, event: EventHandle) -> Result<()> {
        // SAFETY: `event` is a live opaque CUDA/HIP event handle created by this runtime.
        let code = unsafe { (self.symbols.event_destroy)(event.0 as *mut c_void) };
        self.validate_code(code, "EventDestroy")
    }

    fn record_event(&self, event: EventHandle, stream: StreamHandle) -> Result<()> {
        // SAFETY: `event` and `stream` are live opaque CUDA/HIP handles (or default stream 0).
        let code =
            unsafe { (self.symbols.event_record)(event.0 as *mut c_void, stream.0 as *mut c_void) };
        self.validate_code(code, "EventRecord")
    }

    fn is_event_complete(&self, event: EventHandle) -> Result<bool> {
        // SAFETY: `event` is a live opaque CUDA/HIP event handle.
        let code = unsafe { (self.symbols.event_query)(event.0 as *mut c_void) };
        self.validate_query_code(code, "EventQuery")
    }

    fn synchronize_event(&self, event: EventHandle) -> Result<()> {
        // SAFETY: `event` is a live opaque CUDA/HIP event handle.
        let code = unsafe { (self.symbols.event_synchronize)(event.0 as *mut c_void) };
        self.validate_code(code, "EventSynchronize")
    }

    fn synchronize_stream(&self, stream: StreamHandle) -> Result<()> {
        // SAFETY: `stream` is either `0` (default stream) or a live opaque CUDA/HIP stream handle.
        let code = unsafe { (self.symbols.stream_synchronize)(stream.0 as *mut c_void) };
        self.validate_code(code, "StreamSynchronize")
    }

    fn is_stream_complete(&self, stream: StreamHandle) -> Result<bool> {
        // SAFETY: `stream` is either `0` (default stream) or an opaque live CUDA/HIP stream handle.
        let code = unsafe { (self.symbols.stream_query)(stream.0 as *mut c_void) };
        self.validate_query_code(code, "StreamQuery")
    }

    fn is_stream_capturing(&self, stream: StreamHandle) -> Result<bool> {
        let Some(query_capture) = self.symbols.stream_is_capturing else {
            return Ok(false);
        };
        let mut status: c_int = STREAM_CAPTURE_STATUS_NONE;
        // SAFETY: `&mut status` is a valid stack out-pointer; `stream` is a valid opaque handle.
        let code = unsafe { query_capture(stream.0 as *mut c_void, &mut status) };
        self.validate_code(code, "StreamIsCapturing")?;
        Ok(status != STREAM_CAPTURE_STATUS_NONE)
    }

    fn get_device(&self) -> Result<i32> {
        let mut device_id: c_int = 0;
        // SAFETY: `&mut device_id` is a valid aligned stack out-pointer for `{cuda,hip}GetDevice`.
        let code = unsafe { (self.symbols.get_device)(&mut device_id) };
        self.validate_code(code, "GetDevice")?;
        Ok(device_id)
    }

    fn set_device(&self, device_id: i32) -> Result<()> {
        // SAFETY: `{cuda,hip}SetDevice` validates `device_id` and returns an error code if invalid.
        let code = unsafe { (self.symbols.set_device)(device_id as c_int) };
        self.validate_code(code, "SetDevice")
    }

    fn synchronize_device(&self, device_id: i32) -> Result<()> {
        let _guard = DeviceGuard::enter(self, device_id)?;
        // SAFETY: `DeviceGuard` activated `device_id` on this thread and restores the previous
        // device on drop; `{cuda,hip}DeviceSynchronize` takes no pointers.
        let code = unsafe { (self.symbols.device_synchronize)() };
        self.validate_code(code, "DeviceSynchronize")
    }

    fn can_access_peer(&self, device_id: i32, peer_device_id: i32) -> Result<bool> {
        if device_id == peer_device_id {
            return Ok(false);
        }
        let mut can_access: c_int = 0;
        // SAFETY: `&mut can_access` is a valid aligned stack out-pointer; runtime validates device IDs.
        let code = unsafe {
            (self.symbols.device_can_access_peer)(
                &mut can_access,
                device_id as c_int,
                peer_device_id as c_int,
            )
        };
        self.validate_code(code, "DeviceCanAccessPeer")?;
        Ok(can_access != 0)
    }

    fn enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> Result<()> {
        if device_id == peer_device_id {
            return Err(LoaderError::InvalidArgument(
                "cannot enable peer access from a device to itself".into(),
            ));
        }
        let _guard = DeviceGuard::enter(self, device_id)?;
        // SAFETY: `DeviceGuard` activated `device_id` and restores the previous device on exit;
        // flags is `0` per CUDA/HIP ABI.
        let code = unsafe { (self.symbols.device_enable_peer_access)(peer_device_id as c_int, 0) };
        if code == 0 {
            return Ok(());
        }
        if code == ERROR_PEER_ACCESS_ALREADY_ENABLED {
            // SAFETY: `{cuda,hip}GetLastError` clears the benign 704 sticky error so subsequent
            // PyTorch calls remain unpoisoned.
            let _ = unsafe { (self.symbols.get_last_error)() };
            return Ok(());
        }
        self.validate_code(code, "DeviceEnablePeerAccess")
    }

    unsafe fn allocate_mapped_host(&self, size_bytes: usize) -> Result<*mut u8> {
        let flags = match self.kind {
            GpuBackendKind::Cuda => HOST_ALLOCATE_PORTABLE | HOST_ALLOCATE_MAPPED,
            GpuBackendKind::Hip => {
                HOST_ALLOCATE_PORTABLE | HOST_ALLOCATE_MAPPED | HIP_HOST_MALLOC_COHERENT
            }
            GpuBackendKind::Fake => unreachable!(),
        };
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `&mut raw` is a valid stack out-pointer; runtime allocates `size_bytes` bytes of
        // portable device-mapped pinned host memory (coherent on HIP) or returns a non-zero error.
        let code = unsafe { (self.symbols.host_allocate)(&mut raw, size_bytes, flags) };
        self.validate_code(code, "HostAlloc(Mapped)")?;
        Ok(raw.cast::<u8>())
    }

    unsafe fn free_mapped_host(&self, pointer: *mut u8, _size_bytes: usize) -> Result<()> {
        // SAFETY: Caller guarantees `pointer` was returned by `allocate_mapped_host` on this runtime,
        // has not already been freed, and has no in-flight GPU reads or writes.
        let code = unsafe { (self.symbols.host_free)(pointer.cast::<c_void>()) };
        self.validate_code(code, "HostFree(Mapped)")
    }

    unsafe fn get_mapped_device_pointer(
        &self,
        host_pointer: *mut u8,
        device_id: i32,
    ) -> Result<usize> {
        let _guard = DeviceGuard::enter(self, device_id)?;
        let mut device_pointer: *mut c_void = std::ptr::null_mut();
        // SAFETY: `DeviceGuard` activated `device_id`, `&mut device_pointer` is a valid stack out-pointer,
        // and caller guarantees `host_pointer` is a live mapped host allocation owned by this runtime.
        let code = unsafe {
            (self.symbols.host_get_device_pointer)(
                &mut device_pointer,
                host_pointer.cast::<c_void>(),
                0,
            )
        };
        self.validate_code(code, "HostGetDevicePointer")?;
        Ok(device_pointer as usize)
    }
}
