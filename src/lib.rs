use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use piper_loader_core::{
    DEFAULT_CHUNK_BYTES, DEFAULT_IO_BUFFER_BYTES, DEFAULT_NUM_IO_BUFFERS, DynamicGpuRuntime,
    FakeGpuRuntime, GpuBackendKind, GpuRuntime, GraphStager, HostBufferSpan, IndexedTableSpec,
    LoaderError, MappedHostBuffer, PackedField, PackedFieldSource, RowStore, RowStoreConfig,
    SafetensorsIndex, SliceLayout, StreamHandle, TableIdsSource, TensorSlice, WeightBacking,
    WeightId, WeightStore, WeightStoreConfig, default_ram_budgets,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

create_exception!(piper_loader._core, CheckpointError, PyRuntimeError);

fn to_py_err(err: LoaderError) -> PyErr {
    match err {
        LoaderError::Io(e) => PyErr::from(e),
        LoaderError::InvalidArgument(msg) => PyValueError::new_err(msg),
        LoaderError::Checkpoint(msg) => CheckpointError::new_err(msg),
        LoaderError::Gpu(msg) | LoaderError::State(msg) | LoaderError::Capacity(msg) => {
            PyRuntimeError::new_err(msg)
        }
    }
}

/// Run `f` with the GIL detached when the Python runtime is attached (e.g. normal
/// `Drop`), falling back to running `f` inline during late `Py_FinalizeEx` teardown.
fn run_detached_if_attached<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let mut slot = Some(f);
    Python::try_attach(|py| {
        let func = slot.take().expect("closure invoked once");
        py.detach(func)
    })
    .unwrap_or_else(|| (slot.take().expect("closure invoked once"))())
}

#[pyfunction]
fn py_default_ram_budgets() -> (usize, usize) {
    default_ram_budgets()
}

// --- SafetensorsIndex & TensorSlice -----------------------------------------

type FileIdTuple = (u64, u64, u64, i128);

#[pyclass(name = "SliceIdentity", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PySliceIdentity {
    entries: Vec<(FileIdTuple, SliceLayout, u64)>,
}

#[pyclass(name = "TensorSlice", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PyTensorSlice {
    inner: TensorSlice,
}

#[pymethods]
impl PyTensorSlice {
    #[getter]
    fn files(&self) -> Vec<PathBuf> {
        self.inner.files()
    }

    #[getter]
    fn offset(&self) -> u64 {
        self.inner.offset()
    }

    #[getter]
    fn nbytes(&self) -> u64 {
        self.inner.nbytes
    }

    #[getter]
    fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype.torch_name()
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape.clone()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.shape.len()
    }

    fn numel(&self) -> usize {
        self.inner.numel()
    }

    /// Canonical segment-level identity for deduplicating slices across indices/files.
    fn identity(&self) -> PySliceIdentity {
        PySliceIdentity {
            entries: self
                .inner
                .segments
                .iter()
                .map(|seg| {
                    (
                        (
                            seg.fp.identity_hi,
                            seg.fp.identity_lo,
                            seg.fp.len,
                            seg.fp.modified_ns,
                        ),
                        seg.layout.clone(),
                        seg.nbytes,
                    )
                })
                .collect(),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (parts, dim = 0))]
    fn cat(parts: Vec<PyRef<'_, PyTensorSlice>>, dim: isize) -> PyResult<Self> {
        let refs: Vec<&TensorSlice> = parts.iter().map(|sl| &sl.inner).collect();
        TensorSlice::cat(&refs, dim)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }

    #[pyo3(signature = (max_bytes = None))]
    fn read_bytes<'py>(
        &self,
        py: Python<'py>,
        max_bytes: Option<u64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let sl = self.inner.clone();
        let data = py
            .detach(move || sl.read_bytes_bounded(max_bytes))
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &data))
    }

    fn reshape(&self, shape: Vec<isize>) -> PyResult<Self> {
        self.inner
            .reshape(&shape)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }

    fn narrow(&self, dim: isize, start: usize, length: usize) -> PyResult<Self> {
        self.inner
            .narrow(dim, start, length)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }

    #[pyo3(signature = (sizes, dim = 0))]
    fn split(&self, sizes: Vec<usize>, dim: isize) -> PyResult<Vec<Self>> {
        self.inner
            .split(&sizes, dim)
            .map(|v| v.into_iter().map(|inner| Self { inner }).collect())
            .map_err(to_py_err)
    }

    fn slice_contiguous_elems(&self, offset: usize, shape: Vec<usize>) -> PyResult<Self> {
        self.inner
            .slice_contiguous_elems(offset, shape)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }

    fn slice_strided_elems(
        &self,
        offset: usize,
        chunk: usize,
        stride: usize,
        num_chunks: usize,
        shape: Vec<usize>,
    ) -> PyResult<Self> {
        self.inner
            .slice_strided_elems(offset, chunk, stride, num_chunks, shape)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }

    fn slice_gather_elems(
        &self,
        offsets: Vec<i64>,
        lengths: Vec<i64>,
        shape: Vec<usize>,
    ) -> PyResult<Self> {
        self.inner
            .slice_gather_elems(&offsets, &lengths, shape)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }
}

#[pyclass(name = "SafetensorsIndex")]
struct PySafetensorsIndex {
    inner: Arc<SafetensorsIndex>,
}

#[pymethods]
impl PySafetensorsIndex {
    #[staticmethod]
    #[pyo3(signature = (path, allow_external_symlinks = true))]
    fn open(py: Python<'_>, path: &str, allow_external_symlinks: bool) -> PyResult<Self> {
        let p = path.to_owned();
        let inner = py
            .detach(move || SafetensorsIndex::open(p, allow_external_symlinks))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn keys(&self) -> Vec<String> {
        self.inner.keys().map(str::to_owned).collect()
    }

    fn metadata(&self) -> BTreeMap<String, String> {
        self.inner.metadata().clone()
    }

    fn shard_metadata(&self) -> Vec<(PathBuf, BTreeMap<String, String>)> {
        self.inner
            .files()
            .iter()
            .zip(self.inner.shard_metadata())
            .map(|(fp, meta)| (fp.path.clone(), meta.clone()))
            .collect()
    }

    fn get(&self, name: &str) -> Option<PyTensorSlice> {
        self.inner
            .get(name)
            .cloned()
            .map(|inner| PyTensorSlice { inner })
    }
}

// --- GpuRuntime & MappedHostBuffer ------------------------------------------

#[pyclass(name = "GpuRuntime")]
#[derive(Clone)]
struct PyGpuRuntime {
    inner: Arc<dyn GpuRuntime>,
    fake: Option<Arc<FakeGpuRuntime>>,
}

impl PyGpuRuntime {
    fn require_fake(&self) -> PyResult<&Arc<FakeGpuRuntime>> {
        self.fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))
    }
}

#[pymethods]
impl PyGpuRuntime {
    #[staticmethod]
    fn auto() -> PyResult<Self> {
        let rt = DynamicGpuRuntime::load_auto().map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(rt),
            fake: None,
        })
    }

    #[staticmethod]
    fn cuda() -> PyResult<Self> {
        let rt = DynamicGpuRuntime::load_cuda().map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(rt),
            fake: None,
        })
    }

    #[staticmethod]
    fn hip() -> PyResult<Self> {
        let rt = DynamicGpuRuntime::load_hip().map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(rt),
            fake: None,
        })
    }

    #[staticmethod]
    fn fake() -> Self {
        let f = Arc::new(FakeGpuRuntime::new());
        Self {
            inner: f.clone(),
            fake: Some(f),
        }
    }

    #[getter]
    fn backend(&self) -> &'static str {
        match self.inner.backend() {
            GpuBackendKind::Cuda => "cuda",
            GpuBackendKind::Hip => "hip",
            GpuBackendKind::Fake => "fake",
        }
    }

    #[getter]
    fn supports_host_func(&self) -> bool {
        self.inner.supports_host_func()
    }

    fn is_stream_capturing(&self, stream: usize) -> PyResult<bool> {
        self.inner
            .is_stream_capturing(StreamHandle(stream))
            .map_err(to_py_err)
    }

    fn stream_query(&self, stream: usize) -> PyResult<bool> {
        self.inner
            .stream_query(StreamHandle(stream))
            .map_err(to_py_err)
    }

    fn device_synchronize(&self, py: Python<'_>, device_id: i32) -> PyResult<()> {
        let rt = self.inner.clone();
        py.detach(move || rt.device_synchronize(device_id))
            .map_err(to_py_err)
    }

    fn device_can_access_peer(&self, device_id: i32, peer_device_id: i32) -> PyResult<bool> {
        self.inner
            .device_can_access_peer(device_id, peer_device_id)
            .map_err(to_py_err)
    }

    fn device_enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> PyResult<()> {
        self.inner
            .device_enable_peer_access(device_id, peer_device_id)
            .map_err(to_py_err)
    }

    fn alloc_mapped_host(&self, size: usize) -> PyResult<PyMappedHostBuffer> {
        let inner = MappedHostBuffer::alloc(self.inner.clone(), size).map_err(to_py_err)?;
        Ok(PyMappedHostBuffer { inner })
    }

    fn fake_set_capturing(&self, capturing: bool) -> PyResult<()> {
        self.require_fake()?.set_capturing(capturing);
        Ok(())
    }

    fn fake_set_peer_access(
        &self,
        device_id: i32,
        peer_device_id: i32,
        can_access: bool,
    ) -> PyResult<()> {
        self.require_fake()?
            .set_peer_access(device_id, peer_device_id, can_access);
        Ok(())
    }

    fn fake_set_fail_enable_peer(&self, fail: bool) -> PyResult<()> {
        self.require_fake()?.set_fail_enable_peer(fail);
        Ok(())
    }

    fn fake_set_fail_device_sync(&self, fail: bool) -> PyResult<()> {
        self.require_fake()?.set_fail_device_sync(fail);
        Ok(())
    }

    fn fake_set_supports_host_func(&self, supported: bool) -> PyResult<()> {
        self.require_fake()?.set_supports_host_func(supported);
        Ok(())
    }

    fn fake_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.require_fake()?.stats();
        let d = PyDict::new(py);
        d.set_item("h2d_calls", st.h2d_calls)?;
        d.set_item("h2d_bytes", st.h2d_bytes)?;
        d.set_item("events_created", st.events_created)?;
        d.set_item("events_destroyed", st.events_destroyed)?;
        d.set_item("events_recorded", st.events_recorded)?;
        d.set_item("stream_waits", st.stream_waits)?;
        d.set_item("event_syncs", st.event_syncs)?;
        d.set_item("stream_syncs", st.stream_syncs)?;
        d.set_item("stream_queries", st.stream_queries)?;
        d.set_item("device_syncs", st.device_syncs)?;
        d.set_item("registered_regions", st.registered_regions)?;
        d.set_item("mapped_allocs", st.mapped_allocs)?;
        d.set_item("mapped_frees", st.mapped_frees)?;
        d.set_item("live_mapped_allocs", st.live_mapped_allocs)?;
        d.set_item("enabled_peer_pairs", st.enabled_peer_pairs)?;
        d.set_item("host_func_calls", st.host_func_calls)?;
        Ok(d)
    }
}

#[pyclass(name = "MappedHostBuffer")]
struct PyMappedHostBuffer {
    inner: MappedHostBuffer,
}

#[pymethods]
impl PyMappedHostBuffer {
    #[getter]
    fn size(&self) -> usize {
        self.inner.size()
    }

    #[getter]
    fn host_ptr(&self) -> usize {
        self.inner.host_ptr()
    }

    #[getter]
    fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }

    fn device_pointer(&self, device_id: i32) -> PyResult<usize> {
        self.inner.device_pointer(device_id).map_err(to_py_err)
    }

    fn zero(&self) -> PyResult<()> {
        self.inner.zero().map_err(to_py_err)
    }

    fn close(&self) -> PyResult<()> {
        self.inner.close().map_err(to_py_err)
    }
}

/// RAII teardown guard that synchronizes all participating devices before
/// releasing retained buffers and control tensors, leaking them instead of
/// risking GPU use-after-free if synchronization fails during `Drop`.
#[pyclass(name = "DeviceSyncGuard")]
struct PyDeviceSyncGuard {
    runtime: Arc<dyn GpuRuntime>,
    device_ids: Vec<i32>,
    keep_alive: Mutex<Vec<Py<PyAny>>>,
    closed: AtomicBool,
}

impl PyDeviceSyncGuard {
    fn sync_all_devices(runtime: &dyn GpuRuntime, device_ids: &[i32]) -> Result<(), LoaderError> {
        let mut first_err: Option<LoaderError> = None;
        for &dev_id in device_ids {
            if let Err(err) = runtime.device_synchronize(dev_id)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn take_keep_alive(&self) -> Vec<Py<PyAny>> {
        let mut guard = self
            .keep_alive
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
    }
}

impl Drop for PyDeviceSyncGuard {
    fn drop(&mut self) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let runtime = Arc::clone(&self.runtime);
        let device_ids = std::mem::take(&mut self.device_ids);
        let res =
            run_detached_if_attached(move || Self::sync_all_devices(runtime.as_ref(), &device_ids));
        let objs = self.take_keep_alive();
        if res.is_ok() {
            drop(objs);
        } else {
            // Tier-1 leak-over-UAF: GPU quiescence could not be established on Drop,
            // so retain backing buffers and mailbox control tensors alive rather than
            // letting MappedHostBuffer::drop or PyTorch recycle active GPU memory.
            std::mem::forget(objs);
        }
    }
}

#[pymethods]
impl PyDeviceSyncGuard {
    #[new]
    fn new(runtime: &PyGpuRuntime, device_ids: Vec<i32>, keep_alive: Vec<Py<PyAny>>) -> Self {
        Self {
            runtime: Arc::clone(&runtime.inner),
            device_ids,
            keep_alive: Mutex::new(keep_alive),
            closed: AtomicBool::new(false),
        }
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        let runtime = Arc::clone(&self.runtime);
        let device_ids = self.device_ids.clone();
        py.detach(move || Self::sync_all_devices(runtime.as_ref(), &device_ids))
            .map_err(to_py_err)?;
        self.closed.store(true, Ordering::Release);
        drop(self.take_keep_alive());
        Ok(())
    }
}

struct WeightGuardState {
    owned_wids: HashSet<u64>,
    pending_tickets: HashMap<u64, u64>,
    pinned_targets: HashMap<usize, (u64, Py<PyAny>)>,
}

/// RAII teardown guard for `ModelLoader` that owns pending DMA ticket tracking
/// + destination buffer retention and unregisters private `WeightStore` entries
/// deterministically on `Drop` without Python `__del__` hooks.
#[pyclass(name = "WeightGuard")]
struct PyWeightGuard {
    store: Arc<WeightStore>,
    device_id: Option<i32>,
    state: Mutex<WeightGuardState>,
}

impl PyWeightGuard {
    fn sync_all_tickets(store: &WeightStore, device_id: Option<i32>, tickets: &[u64]) -> bool {
        let mut all_ok = true;
        for &tk in tickets {
            if store.sync_ticket(device_id, tk).is_err() {
                all_ok = false;
            }
        }
        all_ok
    }

    fn unregister_all(store: &WeightStore, wids: &[u64]) {
        for &wid in wids {
            let _ = store.unregister_weight(WeightId(wid));
        }
    }
}

impl Drop for PyWeightGuard {
    fn drop(&mut self) {
        let (tickets, wids, pinned) = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let tickets: Vec<u64> = st.pending_tickets.drain().map(|(_, tk)| tk).collect();
            let wids: Vec<u64> = st.owned_wids.drain().collect();
            let pinned: Vec<Py<PyAny>> =
                st.pinned_targets.drain().map(|(_, (_, obj))| obj).collect();
            (tickets, wids, pinned)
        };
        if tickets.is_empty() && wids.is_empty() {
            drop(pinned);
            return;
        }

        let sync_ok = if tickets.is_empty() {
            true
        } else {
            let store = Arc::clone(&self.store);
            let device_id = self.device_id;
            run_detached_if_attached(move || {
                Self::sync_all_tickets(store.as_ref(), device_id, &tickets)
            })
        };

        if !sync_ok {
            // Tier-1 leak-over-UAF: ticket sync failed (e.g., during graph capture), so keep
            // both source pinned RAM (`WeightStore`) and destination GPU buffers alive, and
            // skip unregistering weights that may still be in flight.
            std::mem::forget(Arc::clone(&self.store));
            std::mem::forget(pinned);
            return;
        }

        drop(pinned);
        if !wids.is_empty() {
            let store = Arc::clone(&self.store);
            run_detached_if_attached(move || Self::unregister_all(store.as_ref(), &wids));
        }
    }
}

#[pymethods]
impl PyWeightGuard {
    #[new]
    #[pyo3(signature = (store, device_id = None))]
    fn new(store: &PyWeightStore, device_id: Option<i32>) -> Self {
        Self {
            store: Arc::clone(&store.inner),
            device_id,
            state: Mutex::new(WeightGuardState {
                owned_wids: HashSet::new(),
                pending_tickets: HashMap::new(),
                pinned_targets: HashMap::new(),
            }),
        }
    }

    fn track_wids(&self, wids: Vec<u64>) {
        if wids.is_empty() {
            return;
        }
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.owned_wids.extend(wids);
    }

    fn untrack_wids(&self, wids: Vec<u64>) {
        if wids.is_empty() {
            return;
        }
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for wid in wids {
            st.owned_wids.remove(&wid);
        }
    }

    fn has_pending_tickets(&self) -> bool {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !st.pending_tickets.is_empty()
    }

    fn pending_tickets(&self) -> Vec<(u64, u64)> {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.pending_tickets.iter().map(|(&s, &t)| (s, t)).collect()
    }

    #[pyo3(signature = (stream, ticket, keep_alive = None))]
    fn record_ticket(&self, stream: u64, ticket: u64, keep_alive: Option<Vec<Py<PyAny>>>) {
        if ticket == 0 {
            return;
        }
        let watermark = self.store.completed_watermark(self.device_id);
        let mut dropped: Vec<Py<PyAny>> = Vec::new();
        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = st.pending_tickets.entry(stream).or_insert(0);
            if ticket > *entry {
                *entry = ticket;
            }
            // Prune targets whose DMA ticket is already behind the completed watermark
            // so ephemeral adapter staging buffers never accumulate during streaming.
            if watermark > 0 {
                let completed_ptrs: Vec<usize> = st
                    .pinned_targets
                    .iter()
                    .filter_map(|(&ptr, &(tk, _))| (tk <= watermark).then_some(ptr))
                    .collect();
                for ptr in completed_ptrs {
                    if let Some((_, obj)) = st.pinned_targets.remove(&ptr) {
                        dropped.push(obj);
                    }
                }
            }
            if let Some(objs) = keep_alive {
                for obj in objs {
                    let ptr = obj.as_ptr() as usize;
                    match st.pinned_targets.get_mut(&ptr) {
                        Some((tk, _)) => {
                            if ticket > *tk {
                                *tk = ticket;
                            }
                            dropped.push(obj);
                        }
                        None => {
                            st.pinned_targets.insert(ptr, (ticket, obj));
                        }
                    }
                }
            }
        }
        drop(dropped);
    }

    fn clear_ticket(&self, stream: u64, ticket: u64) {
        let dropped: Vec<Py<PyAny>> = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if st.pending_tickets.get(&stream).copied().unwrap_or(0) <= ticket {
                st.pending_tickets.remove(&stream);
            }
            if st.pending_tickets.is_empty() {
                st.pinned_targets.drain().map(|(_, (_, obj))| obj).collect()
            } else {
                Vec::new()
            }
        };
        drop(dropped);
    }
}

// --- WeightStore ------------------------------------------------------------

#[pyclass(name = "WeightStore")]
#[derive(Clone)]
struct PyWeightStore {
    inner: Arc<WeightStore>,
}

#[pymethods]
impl PyWeightStore {
    #[new]
    #[pyo3(signature = (
        runtime,
        max_pinned_bytes = None,
        max_pageable_bytes = None,
        chunk_bytes = DEFAULT_CHUNK_BYTES,
        num_io_buffers = DEFAULT_NUM_IO_BUFFERS,
        io_buffer_bytes = DEFAULT_IO_BUFFER_BYTES,
        direct_io = true
    ))]
    fn new(
        runtime: &PyGpuRuntime,
        max_pinned_bytes: Option<usize>,
        max_pageable_bytes: Option<usize>,
        chunk_bytes: usize,
        num_io_buffers: usize,
        io_buffer_bytes: usize,
        direct_io: bool,
    ) -> PyResult<Self> {
        let (def_pin, def_page) = default_ram_budgets();
        let cfg = WeightStoreConfig {
            max_pinned_bytes: max_pinned_bytes.unwrap_or(def_pin),
            max_pageable_bytes: max_pageable_bytes.unwrap_or(def_page),
            chunk_bytes,
            num_io_buffers,
            io_buffer_bytes,
            direct_io,
        };
        let inner = WeightStore::new(runtime.inner.clone(), cfg).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn register_file_slice(&self, slice: &PyTensorSlice) -> PyResult<u64> {
        let nbytes = usize::try_from(slice.inner.nbytes)
            .map_err(|_| PyValueError::new_err("slice nbytes exceeds addressable memory"))?;
        match slice.inner.segments.as_ref() {
            [] => Err(PyValueError::new_err("empty TensorSlice segments")),
            [only] => self
                .inner
                .register_weight(WeightBacking::File {
                    fp: Arc::clone(&only.fp),
                    layout: only.layout.clone(),
                    nbytes,
                })
                .map(|id| id.0)
                .map_err(to_py_err),
            segs => {
                let mut fields = Vec::with_capacity(segs.len());
                push_slice_segments(&mut fields, 0, nbytes, &slice.inner)?;
                self.inner
                    .register_weight(WeightBacking::PackedRecord {
                        record_stride: nbytes,
                        fields,
                    })
                    .map(|id| id.0)
                    .map_err(to_py_err)
            }
        }
    }

    fn register_cpu_ptr(&self, py: Python<'_>, ptr: usize, nbytes: usize) -> PyResult<u64> {
        validate_host_ptr_range(ptr, nbytes)?;
        let host = self.inner.clone();
        py.detach(move || {
            let data = if nbytes == 0 {
                Vec::new()
            } else {
                // SAFETY: `validate_host_ptr_range` checked non-null, non-wrapping, and `<= isize::MAX`;
                // Python caller passes `data_ptr()` and `nbytes` of a live contiguous CPU tensor.
                unsafe { std::slice::from_raw_parts(ptr as *const u8, nbytes) }.to_vec()
            };
            host.register_weight(WeightBacking::Memory(Arc::new(data)))
                .map(|id| id.0)
        })
        .map_err(to_py_err)
    }

    /// Register a 1-DMA packed record.
    ///
    /// `file_fields`: list of `(record_offset, slice)`.
    /// `mem_fields`: list of `(record_offset, bytes)`.
    fn register_packed_record(
        &self,
        record_stride: usize,
        file_fields: Vec<(usize, PyRef<'_, PyTensorSlice>)>,
        mem_fields: Vec<(usize, Vec<u8>)>,
    ) -> PyResult<u64> {
        let mut fields = Vec::with_capacity(file_fields.len() + mem_fields.len());
        for (record_offset, sl) in file_fields {
            let nbytes = usize::try_from(sl.inner.nbytes).map_err(|_| {
                PyValueError::new_err("packed field nbytes exceeds addressable memory")
            })?;
            let end = record_offset
                .checked_add(nbytes)
                .ok_or_else(|| PyValueError::new_err("packed field exceeds record_stride"))?;
            push_slice_segments(&mut fields, record_offset, end, &sl.inner)?;
        }
        for (record_offset, data) in mem_fields {
            let nbytes = data.len();
            fields.push(PackedField {
                record_offset,
                nbytes,
                source: PackedFieldSource::Memory(Arc::new(data)),
            });
        }
        self.inner
            .register_weight(WeightBacking::PackedRecord {
                record_stride,
                fields,
            })
            .map(|id| id.0)
            .map_err(to_py_err)
    }

    fn unregister_weight(&self, py: Python<'_>, weight_id: u64) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.unregister_weight(WeightId(weight_id)))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (weight_ids, dst_gpu_ptrs, stream, device_id = None))]
    fn transfer_batch_to_gpu(
        &self,
        py: Python<'_>,
        weight_ids: Vec<u64>,
        dst_gpu_ptrs: Vec<usize>,
        stream: usize,
        device_id: Option<i32>,
    ) -> PyResult<u64> {
        let host = self.inner.clone();
        let wids: Vec<WeightId> = weight_ids.into_iter().map(WeightId).collect();
        // SAFETY: Python caller passes live destination GPU allocations of sufficient size
        // for each weight in `wids` and a valid stream handle belonging to `device_id`.
        py.detach(move || unsafe {
            host.transfer_batch_to_gpu(&wids, &dst_gpu_ptrs, StreamHandle(stream), device_id)
        })
        .map_err(to_py_err)
    }

    fn cool_weights(&self, py: Python<'_>, weight_ids: Vec<u64>) {
        let host = self.inner.clone();
        let wids: Vec<WeightId> = weight_ids.into_iter().map(WeightId).collect();
        py.detach(move || host.cool_weights(&wids));
    }

    fn reserve_pinned_for(&self, py: Python<'_>, weight_ids: Vec<u64>) {
        let host = self.inner.clone();
        let wids: Vec<WeightId> = weight_ids.into_iter().map(WeightId).collect();
        py.detach(move || host.reserve_pinned_for(&wids));
    }

    fn weight_nbytes(&self, weight_id: u64) -> PyResult<usize> {
        self.inner
            .weight_nbytes(WeightId(weight_id))
            .map_err(to_py_err)
    }

    fn read_cpu_region(
        &self,
        py: Python<'_>,
        weight_ids: Vec<u64>,
        dst_offsets: Vec<usize>,
        dst_ptr: usize,
        dst_nbytes: usize,
    ) -> PyResult<()> {
        let targets = zip_weight_targets(weight_ids, dst_offsets)?;
        validate_host_ptr_range(dst_ptr, dst_nbytes)?;
        let host = self.inner.clone();
        py.detach(move || {
            // SAFETY: Caller passes a valid, initialized, exclusively writable contiguous
            // CPU buffer of `dst_nbytes <= isize::MAX` kept alive across this synchronous
            // call, and `read_cpu_region` validates every target bound and disjointness.
            let dst = unsafe { host_slice_mut(dst_ptr, dst_nbytes) };
            host.read_cpu_region(dst, &targets)
        })
        .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (weight_ids, dst_offsets, dst_gpu, dst_nbytes, stream, device_id = None))]
    fn transfer_region_to_gpu(
        &self,
        py: Python<'_>,
        weight_ids: Vec<u64>,
        dst_offsets: Vec<usize>,
        dst_gpu: usize,
        dst_nbytes: usize,
        stream: usize,
        device_id: Option<i32>,
    ) -> PyResult<u64> {
        let targets = zip_weight_targets(weight_ids, dst_offsets)?;
        let host = self.inner.clone();
        // SAFETY: Python caller passes a live contiguous destination GPU region `[dst_gpu, dst_gpu + dst_nbytes)`
        // and a valid stream handle on `device_id`; `transfer_region_to_gpu` validates target bounds and disjointness.
        py.detach(move || unsafe {
            host.transfer_region_to_gpu(
                dst_gpu,
                dst_nbytes,
                &targets,
                StreamHandle(stream),
                device_id,
            )
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (ticket, device_id = None))]
    fn sync_ticket(&self, py: Python<'_>, ticket: u64, device_id: Option<i32>) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.sync_ticket(device_id, ticket))
            .map_err(to_py_err)
    }

    fn set_budgets(
        &self,
        py: Python<'_>,
        max_pinned_bytes: usize,
        max_pageable_bytes: usize,
    ) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.set_budgets(max_pinned_bytes, max_pageable_bytes))
            .map_err(to_py_err)
    }

    fn clear_idle(&self, py: Python<'_>) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.clear_idle()).map_err(to_py_err)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("pinned_used_bytes", st.pinned_used_bytes)?;
        d.set_item("pinned_reserved_bytes", st.pinned_reserved_bytes)?;
        d.set_item("pageable_used_bytes", st.pageable_used_bytes)?;
        d.set_item("pageable_reserved_bytes", st.pageable_reserved_bytes)?;
        d.set_item("io_buffer_reserved_bytes", st.io_buffer_reserved_bytes)?;
        d.set_item("max_pinned_bytes", st.max_pinned_bytes)?;
        d.set_item("max_pageable_bytes", st.max_pageable_bytes)?;
        d.set_item("num_pinned_entries", st.num_pinned_entries)?;
        d.set_item("num_pageable_entries", st.num_pageable_entries)?;
        d.set_item("pinned_hits", st.pinned_hits)?;
        d.set_item("pageable_hits", st.pageable_hits)?;
        d.set_item("disk_reads", st.disk_reads)?;
        d.set_item("promotions", st.promotions)?;
        d.set_item("demotions", st.demotions)?;
        Ok(d)
    }
}

fn push_slice_segments(
    fields: &mut Vec<PackedField>,
    start_offset: usize,
    limit_offset: usize,
    slice: &TensorSlice,
) -> PyResult<()> {
    let mut cursor = start_offset;
    for seg in slice.segments.iter() {
        let seg_bytes = usize::try_from(seg.nbytes)
            .map_err(|_| PyValueError::new_err("slice nbytes exceeds addressable memory"))?;
        let next = cursor
            .checked_add(seg_bytes)
            .ok_or_else(|| PyValueError::new_err("packed segment offset overflowed"))?;
        if next > limit_offset {
            return Err(PyValueError::new_err("packed segment exceeds field nbytes"));
        }
        fields.push(PackedField {
            record_offset: cursor,
            nbytes: seg_bytes,
            source: PackedFieldSource::File {
                fp: Arc::clone(&seg.fp),
                layout: seg.layout.clone(),
                nbytes: seg_bytes,
            },
        });
        cursor = next;
    }
    Ok(())
}

fn copy_indices_from_ptr(indices_ptr: usize, num_indices: usize) -> PyResult<Vec<i64>> {
    if num_indices == 0 {
        return Ok(Vec::new());
    }
    let byte_len = num_indices
        .checked_mul(std::mem::size_of::<i64>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("indices byte size overflowed isize::MAX"))?;
    if indices_ptr == 0
        || !indices_ptr.is_multiple_of(std::mem::align_of::<i64>())
        || indices_ptr.checked_add(byte_len).is_none()
    {
        return Err(PyValueError::new_err(
            "indices_ptr must be non-null, 8-byte aligned, and non-wrapping",
        ));
    }
    // SAFETY: Caller passes a valid contiguous CPU `int64[num_indices]` tensor alive on the
    // Python stack; alignment, non-nullness, and `<= isize::MAX` bounds are verified above.
    let src = unsafe { std::slice::from_raw_parts(indices_ptr as *const i64, num_indices) };
    let mut out = Vec::new();
    out.try_reserve_exact(num_indices)
        .map_err(|_| PyValueError::new_err("indices buffer allocation failed"))?;
    out.extend_from_slice(src);
    Ok(out)
}

fn zip_weight_targets(
    weight_ids: Vec<u64>,
    dst_offsets: Vec<usize>,
) -> PyResult<Vec<(WeightId, usize)>> {
    if weight_ids.len() != dst_offsets.len() {
        return Err(PyValueError::new_err(
            "weight_ids and dst_offsets must have the same length",
        ));
    }
    Ok(weight_ids
        .into_iter()
        .zip(dst_offsets)
        .map(|(w, off)| (WeightId(w), off))
        .collect())
}

fn validate_host_ptr_range(ptr: usize, nbytes: usize) -> PyResult<()> {
    if nbytes > isize::MAX as usize {
        return Err(PyValueError::new_err("nbytes exceeds isize::MAX"));
    }
    if nbytes > 0 && (ptr == 0 || ptr.checked_add(nbytes).is_none()) {
        return Err(PyValueError::new_err(
            "pointer must be non-null and non-wrapping",
        ));
    }
    Ok(())
}

/// Construct a mutable byte slice from a validated non-null, non-wrapping raw host pointer.
///
/// # Safety
/// If `nbytes > 0`, `ptr` must point to a valid, initialized, exclusively writable contiguous
/// host buffer of `nbytes <= isize::MAX` bytes for lifetime `'a`.
unsafe fn host_slice_mut<'a>(ptr: usize, nbytes: usize) -> &'a mut [u8] {
    if nbytes == 0 {
        &mut []
    } else {
        // SAFETY: Preconditions guaranteed by caller.
        unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, nbytes) }
    }
}

// --- RowStore ---------------------------------------------------------------

#[pyclass(name = "RowStore")]
struct PyRowStore {
    inner: Arc<RowStore>,
}

#[pymethods]
impl PyRowStore {
    #[new]
    #[pyo3(signature = (tables, direct_io = true, cache_bytes = 0))]
    fn new(
        py: Python<'_>,
        tables: Vec<Vec<Py<PyTensorSlice>>>,
        direct_io: bool,
        cache_bytes: usize,
    ) -> PyResult<Self> {
        let resolved: Vec<Vec<TensorSlice>> = tables
            .into_iter()
            .map(|fields| {
                fields
                    .into_iter()
                    .map(|sl| sl.borrow(py).inner.clone())
                    .collect()
            })
            .collect();
        let cfg = RowStoreConfig {
            direct_io,
            cache_bytes,
        };
        let inner = py
            .detach(move || RowStore::new(resolved, cfg))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_packed_i64(
        &self,
        py: Python<'_>,
        table_id: usize,
        indices_ptr: usize,
        num_indices: usize,
        dst_ptr: usize,
        dst_nbytes: usize,
        field_dst_offs: Vec<usize>,
    ) -> PyResult<()> {
        validate_host_ptr_range(dst_ptr, dst_nbytes)?;
        let indices = copy_indices_from_ptr(indices_ptr, num_indices)?;
        let store = self.inner.clone();
        py.detach(move || {
            // SAFETY: `validate_host_ptr_range` checked non-null, non-wrapping, `<= isize::MAX`;
            // caller keeps the initialized contiguous CPU buffer alive across this call.
            let dst = unsafe { host_slice_mut(dst_ptr, dst_nbytes) };
            store.gather_packed_i64(table_id, &indices, dst, &field_dst_offs)
        })
        .map_err(to_py_err)
    }

    fn clear_idle(&self, py: Python<'_>) -> PyResult<()> {
        let store = self.inner.clone();
        py.detach(move || store.clear_idle()).map_err(to_py_err)
    }

    fn close(&self, py: Python<'_>) {
        let store = self.inner.clone();
        py.detach(move || store.close());
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let store = self.inner.clone();
        let st = py.detach(move || store.stats());
        let d = PyDict::new(py);
        d.set_item("num_tables", st.num_tables)?;
        d.set_item("num_open_files", st.num_open_files)?;
        d.set_item("max_cached_rows", st.cache.max_cached_rows)?;
        d.set_item("num_cached_rows", st.cache.num_cached_rows)?;
        d.set_item("cache_hits", st.cache.hits)?;
        d.set_item("cache_misses", st.cache.misses)?;
        d.set_item("cache_evictions", st.cache.evictions)?;
        d.set_item("disk_reads", st.disk_reads)?;
        d.set_item("io_ops", st.io_ops)?;
        d.set_item("deduped_rows", st.deduped_rows)?;
        d.set_item("closed", st.closed)?;
        Ok(d)
    }
}

// --- Unified CUDA/HIP Graph Host-Node Stager --------------------------------

type PyIndexedTableArg = (Vec<u64>, usize, (usize, usize), (usize, usize));

#[pyclass(name = "GraphStager")]
struct PyGraphStager {
    inner: Arc<GraphStager>,
    keep_alive: Mutex<(HashSet<usize>, Vec<Py<PyAny>>)>,
}

impl PyGraphStager {
    fn retain(&self, objs: Vec<Py<PyAny>>) {
        if self.inner.is_synced() {
            return;
        }
        let mut guard = self
            .keep_alive
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.inner.is_synced() {
            return;
        }
        for obj in objs {
            if guard.0.insert(obj.as_ptr() as usize) {
                guard.1.push(obj);
            }
        }
    }

    fn release_keep_alive(&self) {
        let dropped = {
            let mut guard = self
                .keep_alive
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.0.clear();
            std::mem::take(&mut guard.1)
        };
        drop(dropped);
    }
}

impl Drop for PyGraphStager {
    fn drop(&mut self) {
        if self.inner.is_synced() {
            return;
        }
        let stager = Arc::clone(&self.inner);
        let res = run_detached_if_attached(move || stager.close());
        if res.is_err() {
            // Tier-1 leak-over-UAF: if GPU sync failed on Drop, retain stager + buffers.
            std::mem::forget(Arc::clone(&self.inner));
            let leaked = {
                let mut guard = self
                    .keep_alive
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.0.clear();
                std::mem::take(&mut guard.1)
            };
            std::mem::forget(leaked);
        }
    }
}

#[pymethods]
impl PyGraphStager {
    #[new]
    #[pyo3(signature = (store, device_id = None))]
    fn new(store: &PyWeightStore, device_id: Option<i32>) -> PyResult<Self> {
        let inner = GraphStager::new(Arc::clone(&store.inner), device_id).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
            keep_alive: Mutex::new((HashSet::new(), Vec::new())),
        })
    }

    #[getter]
    fn device_id(&self) -> i32 {
        self.inner.device_id()
    }

    #[getter]
    fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }

    #[allow(clippy::too_many_arguments)]
    fn register_indexed(
        &self,
        num_items: usize,
        miss_items_ptr: usize,
        miss_items_len: usize,
        num_misses_ptr: usize,
        tables: Vec<PyIndexedTableArg>,
        keep_alive: Vec<Py<PyAny>>,
    ) -> PyResult<usize> {
        let specs = tables
            .into_iter()
            .map(
                |(wids, bounce_stride, (ptr0, ptr1), (nbytes0, nbytes1))| IndexedTableSpec {
                    wids: wids.into_iter().map(WeightId).collect(),
                    bounce_stride,
                    stage_buffers: [
                        HostBufferSpan {
                            ptr: ptr0 as *mut u8,
                            nbytes: nbytes0,
                        },
                        HostBufferSpan {
                            ptr: ptr1 as *mut u8,
                            nbytes: nbytes1,
                        },
                    ],
                },
            )
            .collect();
        // SAFETY: Python caller passes initialized backing pinned/host tensors in `keep_alive`,
        // retained inside `PyGraphStager` until `close()` synchronizes GPU work and drains callbacks.
        let gid = unsafe {
            self.inner
                .register_indexed(
                    num_items,
                    miss_items_ptr as *const i32,
                    miss_items_len,
                    num_misses_ptr as *const i32,
                    specs,
                )
                .map_err(to_py_err)?
        };
        self.retain(keep_alive);
        Ok(gid)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_indexed_chunk(
        &self,
        py: Python<'_>,
        stream: usize,
        host_stream: usize,
        group_id: usize,
        chunk_idx: usize,
        miss_start: usize,
        miss_len: usize,
    ) -> PyResult<()> {
        let stager = Arc::clone(&self.inner);
        // SAFETY: Python caller passes valid streams on `device_id` and keeps captured graphs idle before close.
        py.detach(move || unsafe {
            stager.stage_indexed_chunk(
                StreamHandle(stream),
                StreamHandle(host_stream),
                group_id,
                chunk_idx,
                miss_start,
                miss_len,
            )
        })
        .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_batch(
        &self,
        py: Python<'_>,
        stream: usize,
        host_stream: usize,
        weight_ids: Vec<u64>,
        dst_gpu_ptrs: Vec<usize>,
        stage_ptrs: (usize, usize),
        stage_nbytes: (usize, usize),
        keep_alive: Vec<Py<PyAny>>,
    ) -> PyResult<()> {
        if self.inner.is_closed() {
            return Err(PyRuntimeError::new_err("GraphStager is closed"));
        }
        // Retain staging buffers BEFORE detaching GIL so concurrent `close()` (while GPU sync is
        // still pending or failed) or partial mid-loop failures can never drop them prematurely.
        self.retain(keep_alive);
        let stager = Arc::clone(&self.inner);
        let wids: Vec<WeightId> = weight_ids.into_iter().map(WeightId).collect();
        // SAFETY: Staging buffers are retained on `PyGraphStager` until `close()` succeeds (or
        // leaked on sync failure in `Drop`); caller passes live GPU destination pointers.
        py.detach(move || unsafe {
            let stage_buffers = [
                HostBufferSpan {
                    ptr: stage_ptrs.0 as *mut u8,
                    nbytes: stage_nbytes.0,
                },
                HostBufferSpan {
                    ptr: stage_ptrs.1 as *mut u8,
                    nbytes: stage_nbytes.1,
                },
            ];
            stager.stage_batch(
                StreamHandle(stream),
                StreamHandle(host_stream),
                &wids,
                &dst_gpu_ptrs,
                stage_buffers,
            )
        })
        .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_table(
        &self,
        py: Python<'_>,
        stream: usize,
        host_stream: usize,
        row_store: &PyRowStore,
        table_id: usize,
        ids_ptr: usize,
        ids_is_i32: bool,
        ids_owned_cpu: bool,
        num_rows: usize,
        dst_gpu_ptrs: Vec<usize>,
        single_dma_nbytes: Option<usize>,
        stage_ptrs: (usize, usize),
        stage_nbytes: (usize, usize),
        keep_alive: Vec<Py<PyAny>>,
    ) -> PyResult<()> {
        if self.inner.is_closed() {
            return Err(PyRuntimeError::new_err("GraphStager is closed"));
        }
        let row_store = Arc::clone(&row_store.inner);
        let ids_source = if ids_owned_cpu {
            if ids_is_i32 {
                return Err(PyValueError::new_err(
                    "ids_owned_cpu=True requires int64 ids (ids_is_i32=False)",
                ));
            }
            let raw_ids = copy_indices_from_ptr(ids_ptr, num_rows)?;
            let validated = row_store
                .validate_i64_indices(table_id, &raw_ids)
                .map_err(to_py_err)?;
            TableIdsSource::Owned(Arc::from(validated))
        } else {
            TableIdsSource::HostPtr {
                ptr: ids_ptr as *const u8,
                is_i32: ids_is_i32,
            }
        };
        // Retain staging buffers (and `ids_host` / captured slots when applicable) BEFORE detaching.
        self.retain(keep_alive);
        let stager = Arc::clone(&self.inner);
        // SAFETY: `stage_buffers` (and `HostPtr` `ids_ptr` / captured slots) are retained in `keep_alive`
        // until `close()` synchronizes GPU work and drains callbacks; `dst_gpu_ptrs` are live.
        py.detach(move || unsafe {
            let stage_buffers = [
                HostBufferSpan {
                    ptr: stage_ptrs.0 as *mut u8,
                    nbytes: stage_nbytes.0,
                },
                HostBufferSpan {
                    ptr: stage_ptrs.1 as *mut u8,
                    nbytes: stage_nbytes.1,
                },
            ];
            stager.stage_table(
                StreamHandle(stream),
                StreamHandle(host_stream),
                row_store,
                table_id,
                ids_source,
                num_rows,
                &dst_gpu_ptrs,
                single_dma_nbytes,
                stage_buffers,
            )
        })
        .map_err(to_py_err)
    }

    fn check_error(&self) -> PyResult<()> {
        self.inner.check_error().map_err(to_py_err)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let stager = Arc::clone(&self.inner);
        let res = py.detach(move || stager.close());
        if res.is_ok() {
            self.release_keep_alive();
        }
        res.map_err(to_py_err)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CheckpointError", m.py().get_type::<CheckpointError>())?;
    m.add_function(wrap_pyfunction!(py_default_ram_budgets, m)?)?;
    m.add_class::<PySliceIdentity>()?;
    m.add_class::<PyTensorSlice>()?;
    m.add_class::<PySafetensorsIndex>()?;
    m.add_class::<PyGpuRuntime>()?;
    m.add_class::<PyMappedHostBuffer>()?;
    m.add_class::<PyDeviceSyncGuard>()?;
    m.add_class::<PyWeightStore>()?;
    m.add_class::<PyWeightGuard>()?;
    m.add_class::<PyGraphStager>()?;
    m.add_class::<PyRowStore>()?;
    Ok(())
}
