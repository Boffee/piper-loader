use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use libloading::Library;
use parking_lot::Mutex;

use crate::error::{LoaderError, Result};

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
    /// `ptr` must point to a valid, page-aligned host allocation of at least `size` bytes
    /// that outlives the registration until `host_unregister`.
    unsafe fn host_register_portable(&self, ptr: *mut u8, size: usize) -> Result<()>;

    /// Unregister host memory previously pinned with `host_register_portable`.
    ///
    /// # Safety
    /// `ptr` must have been registered by `host_register_portable` and have no in-flight DMA.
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
    fn is_stream_capturing(&self, stream: StreamHandle) -> Result<bool>;
    fn set_device(&self, device_id: i32) -> Result<()>;
}

// --- Dynamic CUDA / ROCm HIP runtime loader ---------------------------------

// Identical numeric constants in both CUDA Runtime API and HIP Runtime API:
const MEMCPY_HOST_TO_DEVICE: c_int = 1;
const MEMCPY_DEVICE_TO_HOST: c_int = 2;
const MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
const HOST_REGISTER_PORTABLE: c_uint = 0x01;
const EVENT_DISABLE_TIMING: c_uint = 0x02;
const ERROR_NOT_READY: c_int = 600;
const STREAM_CAPTURE_STATUS_NONE: c_int = 0;

type FnHostRegister = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int;
type FnHostUnregister = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int;
type FnEventCreateWithFlags = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type FnEventDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type FnEventQuery = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnEventSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnStreamWaitEvent = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int;
type FnStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnStreamIsCapturing = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;
type FnSetDevice = unsafe extern "C" fn(c_int) -> c_int;
type FnGetErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

struct GpuSymbols {
    host_register: FnHostRegister,
    host_unregister: FnHostUnregister,
    memcpy_async: FnMemcpyAsync,
    event_create_with_flags: FnEventCreateWithFlags,
    event_destroy: FnEventDestroy,
    event_record: FnEventRecord,
    event_query: FnEventQuery,
    event_synchronize: FnEventSynchronize,
    stream_wait_event: FnStreamWaitEvent,
    stream_synchronize: FnStreamSynchronize,
    stream_is_capturing: Option<FnStreamIsCapturing>,
    set_device: FnSetDevice,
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
            if let Ok(syms) = unsafe { resolve_symbols(&lib, prefix) } {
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
                && let Ok(syms) = unsafe { resolve_symbols(&lib, prefix) }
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

unsafe fn resolve_symbols(lib: &Library, prefix: &str) -> Result<GpuSymbols> {
    Ok(GpuSymbols {
        host_register: unsafe { load_sym(lib, prefix, "HostRegister")? },
        host_unregister: unsafe { load_sym(lib, prefix, "HostUnregister")? },
        memcpy_async: unsafe { load_sym(lib, prefix, "MemcpyAsync")? },
        event_create_with_flags: unsafe { load_sym(lib, prefix, "EventCreateWithFlags")? },
        event_destroy: unsafe { load_sym(lib, prefix, "EventDestroy")? },
        event_record: unsafe { load_sym(lib, prefix, "EventRecord")? },
        event_query: unsafe { load_sym(lib, prefix, "EventQuery")? },
        event_synchronize: unsafe { load_sym(lib, prefix, "EventSynchronize")? },
        stream_wait_event: unsafe { load_sym(lib, prefix, "StreamWaitEvent")? },
        stream_synchronize: unsafe { load_sym(lib, prefix, "StreamSynchronize")? },
        stream_is_capturing: unsafe { load_sym(lib, prefix, "StreamIsCapturing").ok() },
        set_device: unsafe { load_sym(lib, prefix, "SetDevice")? },
        get_error_string: unsafe { load_sym(lib, prefix, "GetErrorString")? },
    })
}

impl GpuRuntime for DynamicGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        self.kind
    }

    unsafe fn host_register_portable(&self, ptr: *mut u8, size: usize) -> Result<()> {
        let code = unsafe {
            (self.syms.host_register)(ptr.cast::<c_void>(), size, HOST_REGISTER_PORTABLE)
        };
        self.check(code, "HostRegister")
    }

    unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()> {
        let code = unsafe { (self.syms.host_unregister)(ptr.cast::<c_void>()) };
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

    fn is_stream_capturing(&self, stream: StreamHandle) -> Result<bool> {
        let Some(func) = self.syms.stream_is_capturing else {
            return Ok(false);
        };
        let mut status: c_int = STREAM_CAPTURE_STATUS_NONE;
        let code = unsafe { func(stream.0 as *mut c_void, &mut status) };
        self.check(code, "StreamIsCapturing")?;
        Ok(status != STREAM_CAPTURE_STATUS_NONE)
    }

    fn set_device(&self, device_id: i32) -> Result<()> {
        let code = unsafe { (self.syms.set_device)(device_id as c_int) };
        self.check(code, "SetDevice")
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
    pub registered_regions: usize,
}

struct FakeEventState {
    ready: bool,
    stream: Option<StreamHandle>,
}

/// CPU-backed deterministic GPU runtime for testing without a physical GPU.
///
/// Treats `dst_gpu` / `src_gpu` addresses as ordinary CPU memory pointers (matching
/// CPU PyTorch tensors or `Vec<u8>` buffers) and records full event/stream telemetry.
pub struct FakeGpuRuntime {
    auto_ready: AtomicBool,
    capturing: AtomicBool,
    fail_host_register: AtomicBool,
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
    events: Mutex<HashMap<EventHandle, FakeEventState>>,
    registered: Mutex<HashSet<usize>>,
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
            events: Mutex::new(HashMap::new()),
            registered: Mutex::new(HashSet::new()),
        }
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

    pub fn complete_all_events(&self) {
        let mut events = self.events.lock();
        for ev in events.values_mut() {
            ev.ready = true;
        }
    }

    #[must_use]
    pub fn stats(&self) -> FakeGpuStats {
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
            registered_regions: self.registered.lock().len(),
        }
    }
}

impl GpuRuntime for FakeGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        GpuBackendKind::Fake
    }

    unsafe fn host_register_portable(&self, ptr: *mut u8, _size: usize) -> Result<()> {
        if self.fail_host_register.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected host_register failure".into()));
        }
        self.registered.lock().insert(ptr as usize);
        Ok(())
    }

    unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()> {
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
        let id = self.next_event_id.fetch_add(1, Ordering::Relaxed);
        let handle = EventHandle(id);
        self.events.lock().insert(
            handle,
            FakeEventState {
                ready: true,
                stream: None,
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
        let mut events = self.events.lock();
        let st = events
            .get_mut(&event)
            .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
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

    fn is_stream_capturing(&self, _stream: StreamHandle) -> Result<bool> {
        Ok(self.capturing.load(Ordering::Acquire))
    }

    fn set_device(&self, _device_id: i32) -> Result<()> {
        Ok(())
    }
}
