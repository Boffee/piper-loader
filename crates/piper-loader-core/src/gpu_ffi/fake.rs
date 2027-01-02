use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::thread::ThreadId;

use parking_lot::Mutex;

use super::{
    EventHandle, GpuBackendKind, GpuRuntime, MAPPED_HOST_ALIGNMENT, PinnedHostRegion, StreamHandle,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::resolve_os_page_limit;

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
    pub capture_epochs: u64,
}

struct FakeEventState {
    ready: bool,
    stream: Option<StreamHandle>,
    device_id: i32,
    record_sequence: u64,
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MappedHostFault {
    #[default]
    None,
    FailAllocate,
    ReturnNull,
    Misaligned,
    PrefillGarbage,
    NonUva,
    FailFree,
}

#[cfg(test)]
type H2dHook = Arc<dyn Fn(i32, StreamHandle) + Send + Sync>;

#[derive(Default)]
struct FakeFaults {
    defer_ready: bool,
    capturing: bool,
    fail_host_register: bool,
    fail_register_mapped_host: bool,
    fail_host_unregister: bool,
    fail_enable_peer: bool,
    fail_device_synchronize: bool,
    #[cfg(test)]
    fail_stream_synchronize: bool,
    fail_h2d_countdown: u64,
    #[cfg(test)]
    disable_register_mapped: bool,
    #[cfg(test)]
    mapped_fault: MappedHostFault,
}

#[derive(Default)]
struct FakeAllocations {
    registered: HashSet<usize>,
    registered_mapped: HashSet<usize>,
    mapped_live: HashMap<usize, usize>,
    #[cfg(test)]
    misaligned_pointers: HashSet<usize>,
    #[cfg(test)]
    last_free_device: Option<i32>,
    #[cfg(test)]
    free_attempts: u64,
}

#[derive(Default)]
struct FakePeers {
    can_access: HashSet<(i32, i32)>,
    enabled: HashSet<(i32, i32)>,
}

#[derive(Default)]
struct FakeState {
    stats: FakeGpuStats,
    faults: FakeFaults,
    current_devices: HashMap<ThreadId, i32>,
    last_h2d_device: Option<i32>,
    last_event_device: Option<i32>,
    last_unregister_device: Option<i32>,
    next_event_id: usize,
    events: HashMap<EventHandle, FakeEventState>,
    allocations: FakeAllocations,
    peers: FakePeers,
    #[cfg(test)]
    h2d_hook: Option<H2dHook>,
}

impl FakeState {
    fn thread_device(&self) -> i32 {
        *self
            .current_devices
            .get(&std::thread::current().id())
            .unwrap_or(&0)
    }
}

fn is_event_on_stream(event: &FakeEventState, stream: StreamHandle, current_device: i32) -> bool {
    event.stream == Some(stream) && (stream.0 != 0 || event.device_id == current_device)
}

fn fake_mapped_host_alignment() -> usize {
    resolve_os_page_limit().0.max(MAPPED_HOST_ALIGNMENT)
}

/// CPU-backed deterministic GPU runtime for testing without a physical GPU.
///
/// Treats GPU destination/source addresses as ordinary CPU memory pointers (matching
/// CPU PyTorch tensors or `Vec<u8>` buffers) and records full event/stream telemetry.
#[derive(Default)]
pub struct FakeGpuRuntime {
    state: Mutex<FakeState>,
}

impl FakeGpuRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn last_h2d_device(&self) -> i32 {
        self.state.lock().last_h2d_device.unwrap_or(-1)
    }

    #[must_use]
    pub fn last_event_device(&self) -> i32 {
        self.state.lock().last_event_device.unwrap_or(-1)
    }

    #[must_use]
    pub fn last_unregister_device(&self) -> i32 {
        self.state.lock().last_unregister_device.unwrap_or(-1)
    }

    /// Control whether newly recorded events report ready immediately (`true`)
    /// or stay pending until synchronized/completed (`false`).
    pub fn set_auto_ready(&self, auto_ready: bool) {
        self.state.lock().faults.defer_ready = !auto_ready;
    }

    pub fn set_capturing(&self, capturing: bool) {
        let mut state = self.state.lock();
        if capturing && !state.faults.capturing {
            state.stats.capture_epochs += 1;
        }
        state.faults.capturing = capturing;
    }

    pub fn set_fail_host_register(&self, fail: bool) {
        self.state.lock().faults.fail_host_register = fail;
    }

    pub fn set_fail_register_mapped_host(&self, fail: bool) {
        self.state.lock().faults.fail_register_mapped_host = fail;
    }

    pub fn set_fail_host_unregister(&self, fail: bool) {
        self.state.lock().faults.fail_host_unregister = fail;
    }

    pub fn set_peer_access(&self, device_id: i32, peer_device_id: i32, can_access: bool) {
        let mut state = self.state.lock();
        if can_access {
            state.peers.can_access.insert((device_id, peer_device_id));
        } else {
            state.peers.can_access.remove(&(device_id, peer_device_id));
        }
    }

    pub fn set_fail_enable_peer(&self, fail: bool) {
        self.state.lock().faults.fail_enable_peer = fail;
    }

    pub fn set_fail_device_synchronize(&self, fail: bool) {
        self.state.lock().faults.fail_device_synchronize = fail;
    }

    /// Inject a one-shot failure on the `call_index`-th subsequent `copy_h2d_async`
    /// (`0` disables injection, `1` fails the very next H2D, `2` succeeds once then fails).
    pub fn set_fail_h2d_on_call(&self, call_index: u64) {
        self.state.lock().faults.fail_h2d_countdown = call_index;
    }

    #[cfg(test)]
    pub(crate) fn set_fail_stream_synchronize(&self, fail: bool) {
        self.state.lock().faults.fail_stream_synchronize = fail;
    }

    #[cfg(test)]
    pub(crate) fn set_h2d_hook(&self, hook: Option<H2dHook>) {
        self.state.lock().h2d_hook = hook;
    }

    #[cfg(test)]
    pub(crate) fn set_can_register_mapped_host(&self, supported: bool) {
        self.state.lock().faults.disable_register_mapped = !supported;
    }

    #[cfg(test)]
    pub(crate) fn set_mapped_host_fault(&self, fault: MappedHostFault) {
        self.state.lock().faults.mapped_fault = fault;
    }

    #[cfg(test)]
    pub(crate) fn last_free_mapped_device(&self) -> i32 {
        self.state.lock().allocations.last_free_device.unwrap_or(-1)
    }

    #[cfg(test)]
    pub(crate) fn free_mapped_attempts(&self) -> u64 {
        self.state.lock().allocations.free_attempts
    }

    #[must_use]
    pub fn stats(&self) -> FakeGpuStats {
        let state = self.state.lock();
        let mut stats = state.stats.clone();
        stats.registered_regions = state.allocations.registered.len();
        stats.live_mapped_allocations = state.allocations.mapped_live.len();
        stats.enabled_peer_pairs = state.peers.enabled.len();
        stats
    }
}

impl GpuRuntime for FakeGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        GpuBackendKind::Fake
    }

    fn allocate_pinned_host(self: Arc<Self>, size_bytes: usize) -> Result<PinnedHostRegion> {
        #[cfg(test)]
        let use_allocated_mapped = self.state.lock().faults.disable_register_mapped;
        #[cfg(not(test))]
        let use_allocated_mapped = false;
        PinnedHostRegion::allocate(self, size_bytes, use_allocated_mapped)
    }

    unsafe fn register_host(&self, pointer: *mut u8, _size_bytes: usize) -> Result<bool> {
        let mut state = self.state.lock();
        state.stats.host_register_calls += 1;
        if state.faults.fail_host_register {
            return Err(LoaderError::Gpu("injected register_host failure".into()));
        }
        let address = pointer as usize;
        state.allocations.registered.insert(address);
        #[cfg(test)]
        if state.faults.disable_register_mapped {
            return Ok(false);
        }
        if state.faults.fail_register_mapped_host {
            return Ok(false);
        }
        state.allocations.registered_mapped.insert(address);
        Ok(true)
    }

    unsafe fn unregister_host(&self, pointer: *mut u8) -> Result<()> {
        let mut state = self.state.lock();
        state.stats.host_unregister_calls += 1;
        state.last_unregister_device = Some(state.thread_device());
        if state.faults.fail_host_unregister {
            return Err(LoaderError::Gpu("injected unregister_host failure".into()));
        }
        let address = pointer as usize;
        state.allocations.registered.remove(&address);
        state.allocations.registered_mapped.remove(&address);
        Ok(())
    }

    unsafe fn copy_h2d_async(
        &self,
        destination_gpu_pointer: usize,
        source_host: *const u8,
        size_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        #[cfg(test)]
        let hook = {
            let state = self.state.lock();
            state
                .h2d_hook
                .as_ref()
                .map(|hook| (Arc::clone(hook), state.thread_device()))
        };
        #[cfg(test)]
        if let Some((hook, device)) = hook {
            hook(device, stream);
        }
        let _ = stream;
        {
            let mut state = self.state.lock();
            if state.faults.fail_h2d_countdown > 0 {
                let current = state.faults.fail_h2d_countdown;
                state.faults.fail_h2d_countdown = current - 1;
                if current == 1 {
                    return Err(LoaderError::Gpu("injected copy_h2d_async failure".into()));
                }
            }
            state.last_h2d_device = Some(state.thread_device());
            state.stats.h2d_calls += 1;
            state.stats.h2d_bytes += size_bytes as u64;
        }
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
        Ok(())
    }

    fn create_event(&self) -> Result<EventHandle> {
        let mut state = self.state.lock();
        let device_id = state.thread_device();
        state.last_event_device = Some(device_id);
        state.next_event_id += 1;
        let handle = EventHandle(state.next_event_id);
        state.events.insert(
            handle,
            FakeEventState {
                ready: true,
                stream: None,
                device_id,
                record_sequence: 0,
            },
        );
        state.stats.events_created += 1;
        Ok(handle)
    }

    fn destroy_event(&self, event: EventHandle) -> Result<()> {
        let mut state = self.state.lock();
        state.events.remove(&event);
        state.stats.events_destroyed += 1;
        Ok(())
    }

    fn record_event(&self, event: EventHandle, stream: StreamHandle) -> Result<()> {
        let mut state = self.state.lock();
        let current = state.thread_device();
        let auto_ready = !state.faults.defer_ready;
        let next_sequence = state.stats.events_recorded + 1;
        let event_state = state
            .events
            .get_mut(&event)
            .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
        if event_state.device_id != current {
            return Err(LoaderError::Gpu(format!(
                "fake event created on device {} recorded while active device is {current}",
                event_state.device_id
            )));
        }
        event_state.ready = auto_ready;
        event_state.stream = Some(stream);
        event_state.record_sequence = next_sequence;
        state.last_event_device = Some(current);
        state.stats.events_recorded = next_sequence;
        Ok(())
    }

    fn is_event_complete(&self, event: EventHandle) -> Result<bool> {
        let mut state = self.state.lock();
        state.stats.event_queries += 1;
        let event_state = state
            .events
            .get(&event)
            .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
        Ok(event_state.ready)
    }

    fn synchronize_event(&self, event: EventHandle) -> Result<()> {
        let mut state = self.state.lock();
        let (device_id, stream, sequence) = {
            let event_state = state
                .events
                .get_mut(&event)
                .ok_or_else(|| LoaderError::Gpu("unknown fake event".into()))?;
            event_state.ready = true;
            (
                event_state.device_id,
                event_state.stream,
                event_state.record_sequence,
            )
        };
        // FIFO stream semantics: syncing an event also completes all earlier events on the same stream.
        if let Some(stream) = stream {
            for event_state in state.events.values_mut() {
                if event_state.device_id == device_id
                    && event_state.stream == Some(stream)
                    && event_state.record_sequence <= sequence
                {
                    event_state.ready = true;
                }
            }
        }
        state.stats.event_synchronizations += 1;
        Ok(())
    }

    fn wait_stream_event(&self, _stream: StreamHandle, event: EventHandle) -> Result<()> {
        let mut state = self.state.lock();
        if !state.events.contains_key(&event) {
            return Err(LoaderError::Gpu("unknown fake event".into()));
        }
        state.stats.stream_waits += 1;
        Ok(())
    }

    fn synchronize_stream(&self, stream: StreamHandle) -> Result<()> {
        let mut state = self.state.lock();
        state.stats.stream_synchronizations += 1;
        #[cfg(test)]
        if state.faults.fail_stream_synchronize {
            return Err(LoaderError::Gpu(
                "injected synchronize_stream failure".into(),
            ));
        }
        let current_device = state.thread_device();
        for event_state in state.events.values_mut() {
            if is_event_on_stream(event_state, stream, current_device) {
                event_state.ready = true;
            }
        }
        Ok(())
    }

    fn is_stream_complete(&self, stream: StreamHandle) -> Result<bool> {
        let mut state = self.state.lock();
        state.stats.stream_queries += 1;
        let current_device = state.thread_device();
        let all_ready = state
            .events
            .values()
            .filter(|event_state| is_event_on_stream(event_state, stream, current_device))
            .all(|event_state| event_state.ready);
        Ok(all_ready)
    }

    fn is_stream_capturing(&self, _stream: StreamHandle) -> Result<bool> {
        Ok(self.state.lock().faults.capturing)
    }

    fn get_device(&self) -> Result<i32> {
        Ok(self.state.lock().thread_device())
    }

    fn set_device(&self, device_id: i32) -> Result<()> {
        self.state
            .lock()
            .current_devices
            .insert(std::thread::current().id(), device_id);
        Ok(())
    }

    fn synchronize_device(&self, device_id: i32) -> Result<()> {
        let mut state = self.state.lock();
        state.stats.device_synchronizations += 1;
        if state.faults.fail_device_synchronize {
            return Err(LoaderError::Gpu(
                "injected synchronize_device failure".into(),
            ));
        }
        for event in state.events.values_mut() {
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
            .state
            .lock()
            .peers
            .can_access
            .contains(&(device_id, peer_device_id)))
    }

    fn enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> Result<()> {
        if device_id == peer_device_id {
            return Err(LoaderError::InvalidArgument(
                "cannot enable peer access from a device to itself".into(),
            ));
        }
        let mut state = self.state.lock();
        if state.faults.fail_enable_peer {
            return Err(LoaderError::Gpu(
                "injected enable_peer_access failure".into(),
            ));
        }
        if !state
            .peers
            .can_access
            .contains(&(device_id, peer_device_id))
        {
            return Err(LoaderError::Gpu(format!(
                "peer access unsupported between {device_id} and {peer_device_id}"
            )));
        }
        state.peers.enabled.insert((device_id, peer_device_id));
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
            let fault = self.state.lock().faults.mapped_fault;
            match fault {
                MappedHostFault::FailAllocate => {
                    return Err(LoaderError::Gpu(
                        "injected allocate_mapped_host failure".into(),
                    ));
                }
                MappedHostFault::ReturnNull => return Ok(std::ptr::null_mut()),
                MappedHostFault::Misaligned => (
                    fault,
                    size_bytes.checked_add(64).ok_or_else(|| {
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
        let mut state = self.state.lock();
        state
            .allocations
            .mapped_live
            .insert(pointer as usize, alloc_size);
        state.stats.mapped_allocations += 1;
        #[cfg(test)]
        match fault {
            MappedHostFault::PrefillGarbage => {
                // SAFETY: `pointer` is exclusively owned here and valid for `alloc_size` bytes.
                unsafe { std::ptr::write_bytes(pointer, 0xCC, alloc_size) };
            }
            MappedHostFault::Misaligned => {
                // SAFETY: `alloc_size == size_bytes + 64`, so `pointer.add(64)` is in-bounds and
                // violates both 128B mapped alignment and OS page alignment; tracked so
                // `free_mapped_host` restores `pointer`.
                let offset_pointer = unsafe { pointer.add(64) };
                state
                    .allocations
                    .misaligned_pointers
                    .insert(offset_pointer as usize);
                return Ok(offset_pointer);
            }
            _ => {}
        }
        Ok(pointer)
    }

    unsafe fn free_mapped_host(&self, pointer: *mut u8, size_bytes: usize) -> Result<()> {
        let (base_pointer, layout) = {
            let mut state = self.state.lock();
            #[cfg(test)]
            let (pointer, size_bytes) = {
                state.allocations.free_attempts += 1;
                state.allocations.last_free_device = Some(state.thread_device());
                if state.faults.mapped_fault == MappedHostFault::FailFree {
                    return Err(LoaderError::Gpu("injected free_mapped_host failure".into()));
                }
                if state
                    .allocations
                    .misaligned_pointers
                    .remove(&(pointer as usize))
                {
                    // SAFETY: `pointer` was recorded as `base.add(64)` in `allocate_mapped_host` above.
                    (unsafe { pointer.sub(64) }, size_bytes + 64)
                } else {
                    (pointer, size_bytes)
                }
            };
            let Some(&recorded_size_bytes) = state.allocations.mapped_live.get(&(pointer as usize))
            else {
                return Err(LoaderError::State(
                    "free_mapped_host called for unknown or already-freed pointer".into(),
                ));
            };
            debug_assert_eq!(recorded_size_bytes, size_bytes);
            let align = fake_mapped_host_alignment();
            let layout = Layout::from_size_align(recorded_size_bytes, align).map_err(|error| {
                LoaderError::InvalidArgument(format!("invalid mapped host layout: {error}"))
            })?;
            state.allocations.mapped_live.remove(&(pointer as usize));
            state.stats.mapped_frees += 1;
            (pointer, layout)
        };
        // SAFETY: `base_pointer` was removed from `mapped_live`, proving it was allocated by
        // `alloc_zeroed(layout)` above and is deallocated exactly once with the identical layout.
        unsafe { dealloc(base_pointer, layout) };
        Ok(())
    }

    unsafe fn get_mapped_device_pointer(
        &self,
        host_pointer: *mut u8,
        _device_id: i32,
    ) -> Result<usize> {
        let state = self.state.lock();
        let address = host_pointer as usize;
        let is_mapped = state.allocations.mapped_live.contains_key(&address)
            || state.allocations.registered_mapped.contains(&address);
        if !is_mapped {
            return Err(LoaderError::State(
                "get_mapped_device_pointer called for unknown host pointer".into(),
            ));
        }
        #[cfg(test)]
        if state.faults.mapped_fault == MappedHostFault::NonUva {
            return Ok(address.wrapping_add(0x1000));
        }
        Ok(address)
    }
}
