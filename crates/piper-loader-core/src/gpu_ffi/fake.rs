use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::thread::ThreadId;

use parking_lot::Mutex;

use super::{EventHandle, GpuBackendKind, GpuRuntime, MAPPED_HOST_ALIGNMENT, StreamHandle};
use crate::error::{LoaderError, Result};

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
    fail_host_register_mapped: AtomicBool,
    fail_host_unregister: AtomicBool,
    fail_enable_peer: AtomicBool,
    fail_device_sync: AtomicBool,
    fail_h2d_countdown: AtomicU64,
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
    event_syncs: AtomicU64,
    stream_syncs: AtomicU64,
    stream_queries: AtomicU64,
    device_syncs: AtomicU64,
    host_register_calls: AtomicU64,
    host_unregister_calls: AtomicU64,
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
            fail_host_register_mapped: AtomicBool::new(false),
            fail_host_unregister: AtomicBool::new(false),
            fail_enable_peer: AtomicBool::new(false),
            fail_device_sync: AtomicBool::new(false),
            fail_h2d_countdown: AtomicU64::new(0),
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
            event_syncs: AtomicU64::new(0),
            stream_syncs: AtomicU64::new(0),
            stream_queries: AtomicU64::new(0),
            device_syncs: AtomicU64::new(0),
            host_register_calls: AtomicU64::new(0),
            host_unregister_calls: AtomicU64::new(0),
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

    pub fn set_fail_host_register_mapped(&self, fail: bool) {
        self.fail_host_register_mapped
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

    pub fn set_fail_device_sync(&self, fail: bool) {
        self.fail_device_sync.store(fail, Ordering::Release);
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
        }
    }
}

impl GpuRuntime for FakeGpuRuntime {
    fn backend(&self) -> GpuBackendKind {
        GpuBackendKind::Fake
    }

    unsafe fn host_register(&self, ptr: *mut u8, _size_bytes: usize) -> Result<()> {
        self.host_register_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_host_register.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected host_register failure".into()));
        }
        self.registered.lock().insert(ptr as usize);
        Ok(())
    }

    unsafe fn host_register_mapped(&self, ptr: *mut u8, size_bytes: usize) -> Result<bool> {
        // SAFETY: Caller guarantees `[ptr, ptr + size_bytes)` is a live page-aligned allocation.
        unsafe { self.host_register(ptr, size_bytes)? };
        if self.fail_host_register_mapped.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.registered_mapped.lock().insert(ptr as usize);
        Ok(true)
    }

    unsafe fn host_unregister(&self, ptr: *mut u8) -> Result<()> {
        self.host_unregister_calls.fetch_add(1, Ordering::Relaxed);
        self.last_unregister_device
            .store(self.thread_device(), Ordering::Release);
        if self.fail_host_unregister.load(Ordering::Acquire) {
            return Err(LoaderError::Gpu("injected host_unregister failure".into()));
        }
        let addr = ptr as usize;
        self.registered.lock().remove(&addr);
        self.registered_mapped.lock().remove(&addr);
        Ok(())
    }

    unsafe fn memcpy_h2d_async(
        &self,
        dst_gpu_ptr: usize,
        src_host: *const u8,
        size_bytes: usize,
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
        if size_bytes > 0 {
            // SAFETY: Caller guarantees `src_host` and `dst_gpu_ptr` are valid non-overlapping buffers of `size_bytes` bytes.
            unsafe { std::ptr::copy_nonoverlapping(src_host, dst_gpu_ptr as *mut u8, size_bytes) };
        }
        self.h2d_calls.fetch_add(1, Ordering::Relaxed);
        self.h2d_bytes
            .fetch_add(size_bytes as u64, Ordering::Relaxed);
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

    fn is_stream_complete(&self, stream: StreamHandle) -> Result<bool> {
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

    unsafe fn host_alloc_mapped(&self, size_bytes: usize) -> Result<*mut u8> {
        let layout = Layout::from_size_align(size_bytes, MAPPED_HOST_ALIGNMENT).map_err(|e| {
            LoaderError::InvalidArgument(format!("invalid mapped host layout: {e}"))
        })?;
        // SAFETY: `layout` has non-zero size (validated by caller / Layout) and valid power-of-two
        // alignment `MAPPED_HOST_ALIGNMENT`; returned pointer is checked for null before tracking.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(LoaderError::Capacity(format!(
                "failed to allocate {size_bytes} bytes of mapped host memory"
            )));
        }
        self.mapped_live.lock().insert(ptr as usize, size_bytes);
        self.mapped_allocs.fetch_add(1, Ordering::Relaxed);
        Ok(ptr)
    }

    unsafe fn host_free_mapped(&self, ptr: *mut u8, size_bytes: usize) -> Result<()> {
        let recorded = self.mapped_live.lock().remove(&(ptr as usize));
        let Some(recorded_size_bytes) = recorded else {
            return Err(LoaderError::State(
                "host_free_mapped called for unknown or already-freed pointer".into(),
            ));
        };
        debug_assert_eq!(recorded_size_bytes, size_bytes);
        let layout =
            Layout::from_size_align(recorded_size_bytes, MAPPED_HOST_ALIGNMENT).map_err(|e| {
                LoaderError::InvalidArgument(format!("invalid mapped host layout: {e}"))
            })?;
        // SAFETY: `ptr` was removed from `self.mapped_live`, proving it was allocated by
        // `alloc_zeroed(layout)` above and is deallocated exactly once with the identical layout.
        unsafe { dealloc(ptr, layout) };
        self.mapped_frees.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    unsafe fn host_get_device_ptr(&self, host_ptr: *mut u8, _device_id: i32) -> Result<usize> {
        let addr = host_ptr as usize;
        let is_mapped = self.mapped_live.lock().contains_key(&addr)
            || self.registered_mapped.lock().contains(&addr);
        if !is_mapped {
            return Err(LoaderError::State(
                "host_get_device_ptr called for unknown host pointer".into(),
            ));
        }
        Ok(addr)
    }
}
