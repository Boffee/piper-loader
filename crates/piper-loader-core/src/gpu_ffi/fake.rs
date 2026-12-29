use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::thread::ThreadId;

use parking_lot::Mutex;

use super::pinned::PinnedHostRuntime;
use super::{
    EventHandle, GpuBackendKind, GpuRuntime, MAPPED_HOST_ALIGNMENT, PinnedHostRegion, StreamHandle,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::get_os_page_bytes;

#[derive(Debug, Default, Clone)]
pub struct FakeGpuStats {
    pub h2d_calls: u64,
    pub h2d_bytes: u64,
    pub events_created: u64,
    pub events_destroyed: u64,
    pub events_recorded: u64,
    pub event_queries: u64,
    pub stream_waits: u64,
    pub event_synchronizations: u64,
    pub stream_synchronizations: u64,
    pub stream_queries: u64,
    pub device_synchronizations: u64,
    pub host_register_calls: u64,
    pub host_unregister_calls: u64,
    pub registered_regions: usize,
    pub mapped_allocations: u64,
    pub mapped_frees: u64,
    pub live_mapped_allocations: usize,
    pub enabled_peer_pairs: usize,
}

struct FakeEventState {
    ready: bool,
    stream: Option<StreamHandle>,
    device_id: i32,
    record_sequence: u64,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MappedHostFault {
    None,
    FailAllocate,
    ReturnNull,
    Misaligned,
    PrefillGarbage,
    NonUva,
    FailFree,
}

#[cfg(test)]
struct MappedTestHooks {
    register_mapped_supported: bool,
    fault: MappedHostFault,
    misaligned_pointers: HashSet<usize>,
    last_free_device: i32,
    free_attempts: u64,
}

#[cfg(test)]
impl Default for MappedTestHooks {
    fn default() -> Self {
        Self {
            register_mapped_supported: true,
            fault: MappedHostFault::None,
            misaligned_pointers: HashSet::new(),
            last_free_device: -1,
            free_attempts: 0,
        }
    }
}

#[cfg(test)]
type H2dHook = Arc<dyn Fn(i32, StreamHandle) + Send + Sync>;

/// CPU-backed deterministic GPU runtime for testing without a physical GPU.
///
/// Treats GPU destination/source addresses as ordinary CPU memory pointers (matching
/// CPU PyTorch tensors or `Vec<u8>` buffers) and records full event/stream telemetry.
pub struct FakeGpuRuntime {
    auto_ready: AtomicBool,
    capturing: AtomicBool,
    fail_host_register: AtomicBool,
    fail_register_mapped_host: AtomicBool,
    fail_host_unregister: AtomicBool,
    fail_enable_peer: AtomicBool,
    fail_device_synchronize: AtomicBool,
    #[cfg(test)]
    fail_stream_synchronize: AtomicBool,
    fail_h2d_countdown: AtomicU64,
    #[cfg(test)]
    h2d_hook: Mutex<Option<H2dHook>>,
    #[cfg(test)]
    mapped_hooks: Mutex<MappedTestHooks>,
    current_devices: Mutex<HashMap<ThreadId, i32>>,
    last_h2d_device: AtomicI32,
    last_event_device: AtomicI32,
    last_unregister_device: AtomicI32,
    next_event_id: AtomicUsize,
    h2d_calls: AtomicU64,
    h2d_bytes: AtomicU64,
    events_created: AtomicU64,
    events_destroyed: AtomicU64,
    events_recorded: AtomicU64,
    event_queries: AtomicU64,
    stream_waits: AtomicU64,
    event_synchronizations: AtomicU64,
    stream_synchronizations: AtomicU64,
    stream_queries: AtomicU64,
    device_synchronizations: AtomicU64,
    host_register_calls: AtomicU64,
    host_unregister_calls: AtomicU64,
    mapped_allocations: AtomicU64,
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
            fail_register_mapped_host: AtomicBool::new(false),
            fail_host_unregister: AtomicBool::new(false),
            fail_enable_peer: AtomicBool::new(false),
            fail_device_synchronize: AtomicBool::new(false),
            #[cfg(test)]
            fail_stream_synchronize: AtomicBool::new(false),
            fail_h2d_countdown: AtomicU64::new(0),
            #[cfg(test)]
            h2d_hook: Mutex::new(None),
            #[cfg(test)]
            mapped_hooks: Mutex::new(MappedTestHooks::default()),
            current_devices: Mutex::new(HashMap::new()),
            last_h2d_device: AtomicI32::new(-1),
            last_event_device: AtomicI32::new(-1),
            last_unregister_device: AtomicI32::new(-1),
            next_event_id: AtomicUsize::new(1),
            h2d_calls: AtomicU64::new(0),
            h2d_bytes: AtomicU64::new(0),
            events_created: AtomicU64::new(0),
            events_destroyed: AtomicU64::new(0),
            events_recorded: AtomicU64::new(0),
            event_queries: AtomicU64::new(0),
            stream_waits: AtomicU64::new(0),
            event_synchronizations: AtomicU64::new(0),
            stream_synchronizations: AtomicU64::new(0),
            stream_queries: AtomicU64::new(0),
            device_synchronizations: AtomicU64::new(0),
            host_register_calls: AtomicU64::new(0),
            host_unregister_calls: AtomicU64::new(0),
            mapped_allocations: AtomicU64::new(0),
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

    pub fn set_fail_register_mapped_host(&self, fail: bool) {
        self.fail_register_mapped_host
            .store(fail, Ordering::Release);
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

    pub fn set_fail_device_synchronize(&self, fail: bool) {
        self.fail_device_synchronize.store(fail, Ordering::Release);
    }

    /// Inject a one-shot failure on the `call_index`-th subsequent `copy_h2d_async`
    /// (`0` disables injection, `1` fails the very next H2D, `2` succeeds once then fails).
    pub fn set_fail_h2d_on_call(&self, call_index: u64) {
        self.fail_h2d_countdown.store(call_index, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn set_fail_stream_synchronize(&self, fail: bool) {
        self.fail_stream_synchronize.store(fail, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn set_h2d_hook(&self, hook: Option<H2dHook>) {
        *self.h2d_hook.lock() = hook;
    }

    #[cfg(test)]
    pub(crate) fn set_can_register_mapped_host(&self, supported: bool) {
        self.mapped_hooks.lock().register_mapped_supported = supported;
    }

    #[cfg(test)]
    pub(crate) fn set_mapped_host_fault(&self, fault: MappedHostFault) {
        self.mapped_hooks.lock().fault = fault;
    }

    #[cfg(test)]
    pub(crate) fn last_free_mapped_device(&self) -> i32 {
        self.mapped_hooks.lock().last_free_device
    }

    #[cfg(test)]
    pub(crate) fn free_mapped_attempts(&self) -> u64 {
        self.mapped_hooks.lock().free_attempts
    }

    #[must_use]
    pub fn stats(&self) -> FakeGpuStats {
        let registered_regions = self.registered.lock().len();
        let live_mapped_allocations = self.mapped_live.lock().len();
        let enabled_peer_pairs = self.enabled_peers.lock().len();
        FakeGpuStats {
            h2d_calls: self.h2d_calls.load(Ordering::Relaxed),
            h2d_bytes: self.h2d_bytes.load(Ordering::Relaxed),
            events_created: self.events_created.load(Ordering::Relaxed),
            events_destroyed: self.events_destroyed.load(Ordering::Relaxed),
            events_recorded: self.events_recorded.load(Ordering::Relaxed),
            event_queries: self.event_queries.load(Ordering::Relaxed),
            stream_waits: self.stream_waits.load(Ordering::Relaxed),
            event_synchronizations: self.event_synchronizations.load(Ordering::Relaxed),
            stream_synchronizations: self.stream_synchronizations.load(Ordering::Relaxed),
            stream_queries: self.stream_queries.load(Ordering::Relaxed),
            device_synchronizations: self.device_synchronizations.load(Ordering::Relaxed),
            host_register_calls: self.host_register_calls.load(Ordering::Relaxed),
            host_unregister_calls: self.host_unregister_calls.load(Ordering::Relaxed),
            registered_regions,
            mapped_allocations: self.mapped_allocations.load(Ordering::Relaxed),
            mapped_frees: self.mapped_frees.load(Ordering::Relaxed),
            live_mapped_allocations,
            enabled_peer_pairs,
        }
    }
    unsafe fn register_host_raw(&self, pointer: *mut u8, _size_bytes: usize) -> Result<()> {
        self.host_register_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_host_register.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected register_host failure".into()));
        }
        self.registered.lock().insert(pointer as usize);
        Ok(())
    }

    pub(super) unsafe fn register_mapped_host_raw(
        &self,
        pointer: *mut u8,
        size_bytes: usize,
    ) -> Result<bool> {
        // SAFETY: Caller guarantees `[pointer, pointer + size_bytes)` is a live page-aligned allocation.
        unsafe { self.register_host_raw(pointer, size_bytes)? };
        #[cfg(test)]
        if !self.mapped_hooks.lock().register_mapped_supported {
            return Ok(false);
        }
        if self.fail_register_mapped_host.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.registered_mapped.lock().insert(pointer as usize);
        Ok(true)
    }

    pub(super) unsafe fn unregister_host_raw(&self, pointer: *mut u8) -> Result<()> {
        self.host_unregister_calls.fetch_add(1, Ordering::Relaxed);
        self.last_unregister_device
            .store(self.thread_device(), Ordering::Release);
        if self.fail_host_unregister.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected unregister_host failure".into()));
        }
        let address = pointer as usize;
        self.registered.lock().remove(&address);
        self.registered_mapped.lock().remove(&address);
        Ok(())
    }
}

fn fake_mapped_host_alignment() -> usize {
    get_os_page_bytes().max(4096).max(MAPPED_HOST_ALIGNMENT)
}

impl GpuRuntime for FakeGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        GpuBackendKind::Fake
    }

    fn allocate_pinned_host(self: Arc<Self>, size_bytes: usize) -> Result<PinnedHostRegion> {
        #[cfg(test)]
        let use_allocated_mapped = !self.mapped_hooks.lock().register_mapped_supported;
        #[cfg(not(test))]
        let use_allocated_mapped = false;
        PinnedHostRegion::allocate(
            PinnedHostRuntime::Fake(self),
            size_bytes,
            use_allocated_mapped,
        )
    }

    unsafe fn copy_h2d_async(
        &self,
        destination_gpu_pointer: usize,
        source_host: *const u8,
        size_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        #[cfg(test)]
        {
            let hook = self.h2d_hook.lock().clone();
            if let Some(hook) = hook {
                hook(self.thread_device(), stream);
            }
        }
        let _ = stream;
        let mut current = self.fail_h2d_countdown.load(Ordering::Acquire);
        while current > 0 {
            match self.fail_h2d_countdown.compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(1) => {
                    return Err(LoaderError::Gpu("injected copy_h2d_async failure".into()));
                }
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
        self.last_h2d_device
            .store(self.thread_device(), Ordering::Release);
        if size_bytes > 0 {
            // SAFETY: Caller guarantees `source_host` and `destination_gpu_pointer` are valid non-overlapping buffers of `size_bytes` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source_host,
                    destination_gpu_pointer as *mut u8,
                    size_bytes,
                )
            };
        }
        self.h2d_calls.fetch_add(1, Ordering::Relaxed);
        self.h2d_bytes
            .fetch_add(size_bytes as u64, Ordering::Relaxed);
        Ok(())
    }

    fn create_event(&self) -> Result<EventHandle> {
        let device_id = self.thread_device();
        self.last_event_device.store(device_id, Ordering::Release);
        let id = self.next_event_id.fetch_add(1, Ordering::Relaxed);
        let handle = EventHandle(id);
        self.events.lock().insert(
            handle,
            FakeEventState {
                ready: true,
                stream: None,
                device_id,
                record_sequence: 0,
            },
        );
        self.events_created.fetch_add(1, Ordering::Relaxed);
        Ok(handle)
    }

    fn destroy_event(&self, event: EventHandle) -> Result<()> {
        self.events.lock().remove(&event);
        self.events_destroyed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn record_event(&self, event: EventHandle, stream: StreamHandle) -> Result<()> {
        let current = self.thread_device();
        let mut events = self.events.lock();
        let state = events
            .get_mut(&event)
            .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
        if state.device_id != current {
            return Err(LoaderError::Gpu(format!(
                "fake event created on device {} recorded while active device is {current}",
                state.device_id
            )));
        }
        self.last_event_device.store(current, Ordering::Release);
        state.ready = self.auto_ready.load(Ordering::Acquire);
        state.stream = Some(stream);
        state.record_sequence = self.events_recorded.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(())
    }

    fn is_event_complete(&self, event: EventHandle) -> Result<bool> {
        self.event_queries.fetch_add(1, Ordering::Relaxed);
        let events = self.events.lock();
        let state = events
            .get(&event)
            .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
        Ok(state.ready)
    }

    fn synchronize_event(&self, event: EventHandle) -> Result<()> {
        let mut events = self.events.lock();
        let (device_id, stream, sequence) = {
            let state = events
                .get_mut(&event)
                .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
            state.ready = true;
            (state.device_id, state.stream, state.record_sequence)
        };
        // FIFO stream semantics: syncing an event also completes all earlier events on the same stream.
        if let Some(stream) = stream {
            for state in events.values_mut() {
                if state.device_id == device_id
                    && state.stream == Some(stream)
                    && state.record_sequence <= sequence
                {
                    state.ready = true;
                }
            }
        }
        self.event_synchronizations.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn wait_stream_event(&self, _stream: StreamHandle, event: EventHandle) -> Result<()> {
        let events = self.events.lock();
        if !events.contains_key(&event) {
            return Err(LoaderError::Gpu("unknown fake event".into()));
        }
        self.stream_waits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn synchronize_stream(&self, stream: StreamHandle) -> Result<()> {
        self.stream_synchronizations.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        if self.fail_stream_synchronize.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu(
                "injected synchronize_stream failure".into(),
            ));
        }
        let mut events = self.events.lock();
        for state in events.values_mut() {
            if state.stream == Some(stream) {
                state.ready = true;
            }
        }
        Ok(())
    }

    fn is_stream_complete(&self, stream: StreamHandle) -> Result<bool> {
        self.stream_queries.fetch_add(1, Ordering::Relaxed);
        let events = self.events.lock();
        let all_ready = events
            .values()
            .filter(|state| state.stream == Some(stream))
            .all(|state| state.ready);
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

    fn synchronize_device(&self, device_id: i32) -> Result<()> {
        self.device_synchronizations.fetch_add(1, Ordering::Relaxed);
        if self.fail_device_synchronize.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu(
                "injected synchronize_device failure".into(),
            ));
        }
        let mut events = self.events.lock();
        for event in events.values_mut() {
            if event.device_id == device_id {
                event.ready = true;
            }
        }
        Ok(())
    }

    fn can_access_peer(&self, device_id: i32, peer_device_id: i32) -> Result<bool> {
        if device_id == peer_device_id {
            return Ok(false);
        }
        Ok(self
            .can_access_peer
            .lock()
            .contains(&(device_id, peer_device_id)))
    }

    fn enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> Result<()> {
        if device_id == peer_device_id {
            return Err(LoaderError::InvalidArgument(
                "cannot enable peer access from a device to itself".into(),
            ));
        }
        if self.fail_enable_peer.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu(
                "injected enable_peer_access failure".into(),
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

    unsafe fn allocate_mapped_host(&self, size_bytes: usize) -> Result<*mut u8> {
        if size_bytes == 0 {
            return Err(LoaderError::InvalidArgument(
                "mapped host allocation size must be > 0".into(),
            ));
        }
        #[cfg(test)]
        let (fault, alloc_size) = {
            let fault = self.mapped_hooks.lock().fault;
            match fault {
                MappedHostFault::FailAllocate => {
                    return Err(LoaderError::Gpu(
                        "injected allocate_mapped_host failure".into(),
                    ));
                }
                MappedHostFault::ReturnNull => return Ok(std::ptr::null_mut()),
                MappedHostFault::Misaligned => (
                    fault,
                    size_bytes.checked_add(128).ok_or_else(|| {
                        LoaderError::InvalidArgument("misaligned size overflow".into())
                    })?,
                ),
                _ => (fault, size_bytes),
            }
        };
        #[cfg(not(test))]
        let alloc_size = size_bytes;

        let align = fake_mapped_host_alignment();
        let layout = Layout::from_size_align(alloc_size, align).map_err(|error| {
            LoaderError::InvalidArgument(format!("invalid mapped host layout: {error}"))
        })?;
        // SAFETY: `alloc_size > 0` was checked above and `layout` has valid power-of-two alignment
        // `align` (>= `MAPPED_HOST_ALIGNMENT` and OS page size); returned pointer is checked for
        // null before tracking.
        let pointer = unsafe { alloc_zeroed(layout) };
        if pointer.is_null() {
            return Err(LoaderError::Capacity(format!(
                "failed to allocate {alloc_size} bytes of mapped host memory"
            )));
        }
        self.mapped_live.lock().insert(pointer as usize, alloc_size);
        self.mapped_allocations.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        match fault {
            MappedHostFault::PrefillGarbage => {
                // SAFETY: `pointer` is exclusively owned here and valid for `alloc_size` bytes.
                unsafe { std::ptr::write_bytes(pointer, 0xCC, alloc_size) };
            }
            MappedHostFault::Misaligned => {
                // SAFETY: `alloc_size == size_bytes + 128`, so `pointer.add(128)` is in-bounds and
                // non-page-aligned; tracked in `misaligned_pointers` so `free_mapped_host` restores `pointer`.
                let offset_pointer = unsafe { pointer.add(128) };
                self.mapped_hooks
                    .lock()
                    .misaligned_pointers
                    .insert(offset_pointer as usize);
                return Ok(offset_pointer);
            }
            _ => {}
        }
        Ok(pointer)
    }

    unsafe fn free_mapped_host(&self, pointer: *mut u8, size_bytes: usize) -> Result<()> {
        #[cfg(test)]
        let (pointer, size_bytes) = {
            let mut hooks = self.mapped_hooks.lock();
            hooks.free_attempts += 1;
            hooks.last_free_device = self.thread_device();
            if hooks.fault == MappedHostFault::FailFree {
                return Err(LoaderError::Gpu("injected free_mapped_host failure".into()));
            }
            if hooks.misaligned_pointers.remove(&(pointer as usize)) {
                // SAFETY: `pointer` was recorded as `base.add(128)` in `allocate_mapped_host` above.
                (unsafe { pointer.sub(128) }, size_bytes + 128)
            } else {
                (pointer, size_bytes)
            }
        };
        let recorded = self.mapped_live.lock().remove(&(pointer as usize));
        let Some(recorded_size_bytes) = recorded else {
            return Err(LoaderError::State(
                "free_mapped_host called for unknown or already-freed pointer".into(),
            ));
        };
        debug_assert_eq!(recorded_size_bytes, size_bytes);
        let align = fake_mapped_host_alignment();
        let layout = Layout::from_size_align(recorded_size_bytes, align).map_err(|error| {
            LoaderError::InvalidArgument(format!("invalid mapped host layout: {error}"))
        })?;
        // SAFETY: `pointer` was removed from `self.mapped_live`, proving it was allocated by
        // `alloc_zeroed(layout)` above and is deallocated exactly once with the identical layout.
        unsafe { dealloc(pointer, layout) };
        self.mapped_frees.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    unsafe fn get_mapped_device_pointer(
        &self,
        host_pointer: *mut u8,
        _device_id: i32,
    ) -> Result<usize> {
        let address = host_pointer as usize;
        let is_mapped = self.mapped_live.lock().contains_key(&address)
            || self.registered_mapped.lock().contains(&address);
        if !is_mapped {
            return Err(LoaderError::State(
                "get_mapped_device_pointer called for unknown host pointer".into(),
            ));
        }
        #[cfg(test)]
        if self.mapped_hooks.lock().fault == MappedHostFault::NonUva {
            return Ok(address.wrapping_add(0x1000));
        }
        Ok(address)
    }
}
