use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

use piper_loader_core::{
    DEFAULT_RING_CAPACITY, DEFAULT_STAGING_BYTES, DynamicGpuRuntime, FakeGpuRuntime, GatherJob,
    GpuBackendKind, GpuRuntime, HostStore, HostStoreConfig, IndexedFileTensor,
    IndexedFileTensorConfig, LoaderError, MappedHostBuffer, MappedHostLease, PackedField,
    PackedFieldSource, SafetensorsIndex, SlabLoadArgs, SlabPool, SliceLayout, StreamHandle,
    TensorSlice, TicketRing, WeightBacking, WeightId, default_host_budgets,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

create_exception!(piper_loader._core, CheckpointError, PyRuntimeError);

type PyWaveTuple = (Vec<(u32, u32)>, Vec<u32>);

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

#[pyfunction]
fn py_default_host_budgets() -> (usize, usize) {
    default_host_budgets()
}

// --- SafetensorsIndex & TensorSlice -----------------------------------------

#[pyclass(name = "SliceLayoutKey", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PySliceLayoutKey {
    layout: SliceLayout,
    nbytes: u64,
}

#[pyclass(name = "TensorSlice", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PyTensorSlice {
    inner: TensorSlice,
}

#[pymethods]
impl PyTensorSlice {
    #[getter]
    fn file_id(&self) -> u32 {
        self.inner.file_id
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
    fn elem_bytes(&self) -> usize {
        self.inner.dtype.elem_bytes()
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

    fn layout_key(&self) -> PySliceLayoutKey {
        PySliceLayoutKey {
            layout: self.inner.layout.clone(),
            nbytes: self.inner.nbytes,
        }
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

    /// Stable OS file identity tuple `(identity_hi, identity_lo, len, modified_ns)`
    /// for deduplicating `FileSlice` registrations without relying on Python `id()`.
    fn file_identity(&self, file_id: u32) -> PyResult<(u64, u64, u64, i128)> {
        let fp = self
            .inner
            .file(file_id)
            .ok_or_else(|| PyValueError::new_err("invalid file_id for SafetensorsIndex"))?;
        Ok((fp.identity_hi, fp.identity_lo, fp.len, fp.modified_ns))
    }

    #[pyo3(signature = (slice, max_bytes = None))]
    fn read_bytes<'py>(
        &self,
        py: Python<'py>,
        slice: &PyTensorSlice,
        max_bytes: Option<u64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let idx = self.inner.clone();
        let sl = slice.inner.clone();
        let data = py
            .detach(move || idx.read_slice_bytes_bounded(&sl, max_bytes))
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &data))
    }
}

// --- GpuRuntime & TicketRing ------------------------------------------------

#[pyclass(name = "GpuRuntime")]
#[derive(Clone)]
struct PyGpuRuntime {
    inner: Arc<dyn GpuRuntime>,
    fake: Option<Arc<FakeGpuRuntime>>,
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
        let buf = MappedHostBuffer::alloc(self.inner.clone(), size).map_err(to_py_err)?;
        Ok(PyMappedHostBuffer {
            inner: Arc::new(buf),
        })
    }

    fn fake_set_auto_ready(&self, auto_ready: bool) -> PyResult<()> {
        let f = self
            .fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))?;
        f.set_auto_ready(auto_ready);
        Ok(())
    }

    fn fake_set_capturing(&self, capturing: bool) -> PyResult<()> {
        let f = self
            .fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))?;
        f.set_capturing(capturing);
        Ok(())
    }

    fn fake_set_peer_access(
        &self,
        device_id: i32,
        peer_device_id: i32,
        can_access: bool,
    ) -> PyResult<()> {
        let f = self
            .fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))?;
        f.set_peer_access(device_id, peer_device_id, can_access);
        Ok(())
    }

    fn fake_set_fail_host_register(&self, fail: bool) -> PyResult<()> {
        let f = self
            .fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))?;
        f.set_fail_host_register(fail);
        Ok(())
    }

    fn fake_set_fail_enable_peer(&self, fail: bool) -> PyResult<()> {
        let f = self
            .fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))?;
        f.set_fail_enable_peer(fail);
        Ok(())
    }

    fn fake_set_fail_device_sync(&self, fail: bool) -> PyResult<()> {
        let f = self
            .fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))?;
        f.set_fail_device_sync(fail);
        Ok(())
    }

    fn fake_set_fail_h2d_on_call(&self, call_index: u64) -> PyResult<()> {
        let f = self
            .fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))?;
        f.set_fail_h2d_on_call(call_index);
        Ok(())
    }

    fn fake_complete_all_events(&self) -> PyResult<()> {
        let f = self
            .fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))?;
        f.complete_all_events();
        Ok(())
    }

    fn fake_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let f = self
            .fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))?;
        let st = f.stats();
        let d = PyDict::new(py);
        d.set_item("h2d_calls", st.h2d_calls)?;
        d.set_item("h2d_bytes", st.h2d_bytes)?;
        d.set_item("d2d_calls", st.d2d_calls)?;
        d.set_item("d2h_calls", st.d2h_calls)?;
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
        Ok(d)
    }
}

// --- DLPack zero-copy export for MappedHostBuffer ---------------------------

const DL_DEVICE_CPU: i32 = 1;
const DL_DEVICE_CUDA: i32 = 2;
const DL_DEVICE_ROCM: i32 = 10;
const DL_DTYPE_UINT: u8 = 1;

#[repr(C)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

#[repr(C)]
struct DlpackManaged {
    managed: DLManagedTensor,
    shape: i64,
    _lease: MappedHostLease,
}

unsafe extern "C" fn dlpack_deleter(ptr: *mut DLManagedTensor) {
    if !ptr.is_null() {
        // SAFETY: `managed` is the first field of `#[repr(C)] struct DlpackManaged`, allocated
        // via `Box::into_raw` in `PyDlpackView::__dlpack__`, and released at most once.
        drop(unsafe { Box::from_raw(ptr.cast::<DlpackManaged>()) });
    }
}

unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut pyo3::ffi::PyObject) {
    // SAFETY: `capsule` is a valid Python capsule passed by CPython during finalization.
    // `PyCapsule_IsValid` never sets a Python exception and returns 0 once consumed (`"used_dltensor"`).
    if unsafe { pyo3::ffi::PyCapsule_IsValid(capsule, c"dltensor".as_ptr()) } == 0 {
        return;
    }
    // SAFETY: Capsule was verified valid with name `"dltensor"`.
    let ptr = unsafe { pyo3::ffi::PyCapsule_GetPointer(capsule, c"dltensor".as_ptr()) };
    if ptr.is_null() {
        // SAFETY: Defensive hygiene so `tp_dealloc` never exits with an active Python error.
        unsafe { pyo3::ffi::PyErr_Clear() };
        return;
    }
    let managed = ptr.cast::<DLManagedTensor>();
    // SAFETY: Unconsumed `"dltensor"` capsule still owns `managed` and its deleter.
    if let Some(deleter) = unsafe { (*managed).deleter } {
        unsafe { deleter(managed) };
    }
}

#[pyclass(name = "DlpackView")]
struct PyDlpackView {
    buf: Arc<MappedHostBuffer>,
    device_type: i32,
    device_id: i32,
}

#[pymethods]
impl PyDlpackView {
    fn __dlpack_device__(&self) -> (i32, i32) {
        (self.device_type, self.device_id)
    }

    #[pyo3(signature = (stream = None, max_version = None, dl_device = None, copy = None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<Bound<'py, PyAny>>,
        max_version: Option<Bound<'py, PyAny>>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = (stream, max_version);
        if copy == Some(true) {
            return Err(PyValueError::new_err(
                "MappedHostBuffer DLPack export is zero-copy only (copy=True unsupported)",
            ));
        }
        if let Some(target) = dl_device
            && target != (self.device_type, self.device_id)
        {
            return Err(PyValueError::new_err(format!(
                "DLPack device mismatch: requested {target:?}, buffer exported on ({}, {})",
                self.device_type, self.device_id
            )));
        }

        let lease = self.buf.lease(Some(self.device_id)).map_err(to_py_err)?;
        let data_ptr = lease.data_ptr();
        let size = i64::try_from(lease.size())
            .map_err(|_| PyValueError::new_err("DLPack buffer size exceeds i64::MAX"))?;

        let raw = Box::into_raw(Box::new(DlpackManaged {
            managed: DLManagedTensor {
                dl_tensor: DLTensor {
                    data: data_ptr as *mut c_void,
                    device: DLDevice {
                        device_type: self.device_type,
                        device_id: self.device_id,
                    },
                    ndim: 1,
                    dtype: DLDataType {
                        code: DL_DTYPE_UINT,
                        bits: 8,
                        lanes: 1,
                    },
                    shape: std::ptr::null_mut(),
                    strides: std::ptr::null_mut(),
                    byte_offset: 0,
                },
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(dlpack_deleter),
            },
            shape: size,
            _lease: lease,
        }));
        // SAFETY: `raw` is a fresh unique raw pointer from `Box::into_raw`; deriving
        // `&raw mut (*raw).shape` from `raw` preserves full Stacked Borrows provenance.
        unsafe {
            (*raw).managed.dl_tensor.shape = &raw mut (*raw).shape;
        }
        let managed = raw.cast::<DLManagedTensor>();

        // SAFETY: `managed` is owned by the capsule until consumed or finalized by
        // `dlpack_capsule_destructor`.
        let cap_ptr = unsafe {
            pyo3::ffi::PyCapsule_New(
                managed.cast::<c_void>(),
                c"dltensor".as_ptr(),
                Some(dlpack_capsule_destructor),
            )
        };
        if cap_ptr.is_null() {
            // SAFETY: Capsule creation failed, so reclaim `managed` and drop `_lease`.
            unsafe { dlpack_deleter(managed) };
            return Err(PyErr::fetch(py));
        }
        // SAFETY: `cap_ptr` is a newly created owned Python object reference.
        Ok(unsafe { Bound::from_owned_ptr(py, cap_ptr) })
    }
}

#[pyclass(name = "MappedHostBuffer")]
struct PyMappedHostBuffer {
    inner: Arc<MappedHostBuffer>,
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

    #[getter]
    fn lease_count(&self) -> usize {
        self.inner.lease_count()
    }

    fn device_pointer(&self, device_id: i32) -> PyResult<usize> {
        self.inner.device_pointer(device_id).map_err(to_py_err)
    }

    /// Export this mapped host buffer as a 1-D contiguous `uint8[size]` DLPack view.
    fn as_dlpack(&self, device_id: i32) -> PyResult<PyDlpackView> {
        if device_id < 0 {
            return Err(PyValueError::new_err(format!(
                "device_id must be >= 0, got {device_id}"
            )));
        }
        let (device_type, resolved_dev) = match self.inner.backend() {
            GpuBackendKind::Cuda => (DL_DEVICE_CUDA, device_id),
            GpuBackendKind::Hip => (DL_DEVICE_ROCM, device_id),
            GpuBackendKind::Fake => (DL_DEVICE_CPU, 0),
        };
        Ok(PyDlpackView {
            buf: Arc::clone(&self.inner),
            device_type,
            device_id: resolved_dev,
        })
    }

    fn zero(&self) -> PyResult<()> {
        self.inner.zero().map_err(to_py_err)
    }

    fn close(&self) -> PyResult<()> {
        self.inner.close().map_err(to_py_err)
    }
}

#[pyclass(name = "TicketRing")]
#[derive(Clone)]
struct PyTicketRing {
    inner: Arc<TicketRing>,
}

#[pymethods]
impl PyTicketRing {
    #[new]
    #[pyo3(signature = (runtime, capacity = DEFAULT_RING_CAPACITY, device_id = None))]
    fn new(runtime: &PyGpuRuntime, capacity: usize, device_id: Option<i32>) -> PyResult<Self> {
        let inner = TicketRing::new_on_device(runtime.inner.clone(), capacity, device_id)
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn device_id(&self) -> Option<i32> {
        self.inner.device_id()
    }

    fn stamp(&self, stream: usize) -> PyResult<u64> {
        self.inner.stamp(StreamHandle(stream)).map_err(to_py_err)
    }

    fn wait_on_stream(&self, stream: usize, ticket: u64) -> PyResult<()> {
        self.inner
            .wait_on_stream(StreamHandle(stream), ticket)
            .map_err(to_py_err)
    }

    fn sync_host(&self, py: Python<'_>, ticket: u64) -> PyResult<()> {
        let ring = self.inner.clone();
        py.detach(move || ring.sync_host(ticket)).map_err(to_py_err)
    }

    fn sync_all(&self, py: Python<'_>) -> PyResult<()> {
        let ring = self.inner.clone();
        py.detach(move || ring.sync_all()).map_err(to_py_err)
    }

    fn is_complete(&self, ticket: u64) -> PyResult<bool> {
        self.inner.is_complete(ticket).map_err(to_py_err)
    }
}

// --- HostStore --------------------------------------------------------------

#[pyclass(name = "HostStore")]
#[derive(Clone)]
struct PyHostStore {
    inner: Arc<HostStore>,
}

#[pymethods]
impl PyHostStore {
    #[new]
    #[pyo3(signature = (
        runtime,
        max_pinned_bytes = None,
        max_private_bytes = None,
        slab_bytes = 64 * 1024 * 1024,
        bounce_slots = 4,
        bounce_slot_bytes = 4 * 1024 * 1024,
        enable_direct_io = true
    ))]
    fn new(
        runtime: &PyGpuRuntime,
        max_pinned_bytes: Option<usize>,
        max_private_bytes: Option<usize>,
        slab_bytes: usize,
        bounce_slots: usize,
        bounce_slot_bytes: usize,
        enable_direct_io: bool,
    ) -> PyResult<Self> {
        let (def_pin, def_priv) = default_host_budgets();
        let cfg = HostStoreConfig {
            max_pinned_bytes: max_pinned_bytes.unwrap_or(def_pin),
            max_private_bytes: max_private_bytes.unwrap_or(def_priv),
            slab_bytes,
            bounce_slots,
            bounce_slot_bytes,
            enable_direct_io,
        };
        let inner = HostStore::new(runtime.inner.clone(), cfg).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn register_file_slice(
        &self,
        index: &PySafetensorsIndex,
        slice: &PyTensorSlice,
    ) -> PyResult<u64> {
        let fp = index
            .inner
            .file(slice.inner.file_id)
            .ok_or_else(|| PyValueError::new_err("invalid file_id for SafetensorsIndex"))?;
        let nbytes = usize::try_from(slice.inner.nbytes)
            .map_err(|_| PyValueError::new_err("slice nbytes exceeds addressable memory"))?;
        let id = self.inner.register_weight(WeightBacking::File {
            fp: Arc::new(fp.clone()),
            layout: slice.inner.layout.clone(),
            nbytes,
        });
        Ok(id.0)
    }

    fn register_bytes(&self, data: &[u8]) -> u64 {
        self.inner
            .register_weight(WeightBacking::Memory(Arc::new(data.to_vec())))
            .0
    }

    fn register_cpu_ptr(&self, py: Python<'_>, ptr: usize, nbytes: usize) -> u64 {
        let host = self.inner.clone();
        py.detach(move || {
            let data = if nbytes == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(ptr as *const u8, nbytes) }.to_vec()
            };
            host.register_weight(WeightBacking::Memory(Arc::new(data)))
                .0
        })
    }

    /// Register a 1-DMA packed slab record.
    ///
    /// `file_fields`: list of `(record_offset, index, slice)`.
    /// `mem_fields`: list of `(record_offset, bytes)`.
    fn register_packed_record(
        &self,
        record_stride: usize,
        file_fields: Vec<(
            usize,
            PyRef<'_, PySafetensorsIndex>,
            PyRef<'_, PyTensorSlice>,
        )>,
        mem_fields: Vec<(usize, Vec<u8>)>,
    ) -> PyResult<u64> {
        let mut fields = Vec::with_capacity(file_fields.len() + mem_fields.len());
        for (record_offset, idx, sl) in file_fields {
            let nbytes = usize::try_from(sl.inner.nbytes).map_err(|_| {
                PyValueError::new_err("packed field nbytes exceeds addressable memory")
            })?;
            if record_offset
                .checked_add(nbytes)
                .is_none_or(|end| end > record_stride)
            {
                return Err(PyValueError::new_err("packed field exceeds record_stride"));
            }
            let fp = idx
                .inner
                .file(sl.inner.file_id)
                .ok_or_else(|| PyValueError::new_err("invalid file_id in packed field"))?;
            fields.push(PackedField {
                record_offset,
                nbytes,
                source: PackedFieldSource::File {
                    fp: Arc::new(fp.clone()),
                    layout: sl.inner.layout.clone(),
                    nbytes,
                },
            });
        }
        for (record_offset, data) in mem_fields {
            let nbytes = data.len();
            if record_offset
                .checked_add(nbytes)
                .is_none_or(|end| end > record_stride)
            {
                return Err(PyValueError::new_err(
                    "packed memory field exceeds record_stride",
                ));
            }
            fields.push(PackedField {
                record_offset,
                nbytes,
                source: PackedFieldSource::Memory(Arc::new(data)),
            });
        }
        Ok(self
            .inner
            .register_weight(WeightBacking::PackedRecord {
                record_stride,
                fields,
            })
            .0)
    }

    fn unregister_weight(&self, py: Python<'_>, weight_id: u64) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.unregister_weight(WeightId(weight_id)))
            .map_err(to_py_err)
    }

    fn read_cpu_bytes<'py>(
        &self,
        py: Python<'py>,
        weight_id: u64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let host = self.inner.clone();
        let data = py
            .detach(move || host.read_cpu_bytes(WeightId(weight_id)))
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &data))
    }

    #[pyo3(signature = (weight_id, dst_ptr, stream, tickets, cache_in_ram = true))]
    fn transfer_to_gpu(
        &self,
        py: Python<'_>,
        weight_id: u64,
        dst_ptr: usize,
        stream: usize,
        tickets: &PyTicketRing,
        cache_in_ram: bool,
    ) -> PyResult<u64> {
        let host = self.inner.clone();
        let ring = tickets.inner.clone();
        py.detach(move || unsafe {
            host.transfer_to_gpu(
                WeightId(weight_id),
                dst_ptr,
                StreamHandle(stream),
                &ring,
                cache_in_ram,
            )
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (weight_ids, dst_ptrs, stream, tickets, cache_in_ram = true))]
    fn transfer_batch(
        &self,
        py: Python<'_>,
        weight_ids: Vec<u64>,
        dst_ptrs: Vec<usize>,
        stream: usize,
        tickets: &PyTicketRing,
        cache_in_ram: bool,
    ) -> PyResult<u64> {
        let host = self.inner.clone();
        let ring = tickets.inner.clone();
        let wids: Vec<WeightId> = weight_ids.into_iter().map(WeightId).collect();
        py.detach(move || unsafe {
            host.transfer_batch(&wids, &dst_ptrs, StreamHandle(stream), &ring, cache_in_ram)
        })
        .map_err(to_py_err)
    }

    fn set_budgets(
        &self,
        py: Python<'_>,
        max_pinned_bytes: usize,
        max_private_bytes: usize,
    ) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.set_budgets(max_pinned_bytes, max_private_bytes))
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
        d.set_item("mapped_pinned_bytes", st.mapped_pinned_bytes)?;
        d.set_item("private_used_bytes", st.private_used_bytes)?;
        d.set_item("private_reserved_bytes", st.private_reserved_bytes)?;
        d.set_item("bounce_bytes", st.bounce_bytes)?;
        d.set_item("max_pinned_bytes", st.max_pinned_bytes)?;
        d.set_item("max_private_bytes", st.max_private_bytes)?;
        d.set_item("tier2a_entries", st.tier2a_entries)?;
        d.set_item("tier2b_entries", st.tier2b_entries)?;
        d.set_item("tier2a_hits", st.tier2a_hits)?;
        d.set_item("tier2b_hits", st.tier2b_hits)?;
        d.set_item("disk_reads", st.disk_reads)?;
        d.set_item("promotions", st.promotions)?;
        d.set_item("demotions", st.demotions)?;
        Ok(d)
    }
}

// --- SlabPool ---------------------------------------------------------------

#[pyclass(name = "SlabPool")]
struct PySlabPool {
    inner: Arc<SlabPool>,
}

#[pymethods]
impl PySlabPool {
    #[new]
    #[pyo3(signature = (host, tickets, record_stride, num_offset_tables = 0))]
    fn new(
        host: &PyHostStore,
        tickets: &PyTicketRing,
        record_stride: usize,
        num_offset_tables: usize,
    ) -> PyResult<Self> {
        let inner = SlabPool::new_with_offsets(
            host.inner.clone(),
            tickets.inner.clone(),
            record_stride,
            num_offset_tables,
        )
        .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[pyo3(signature = (group_id, item_weights, payload_weights = None, sub_offsets = None))]
    fn register_group(
        &self,
        group_id: u32,
        item_weights: Vec<u64>,
        payload_weights: Option<Vec<u64>>,
        sub_offsets: Option<Vec<Vec<usize>>>,
    ) -> PyResult<()> {
        let weights = item_weights.into_iter().map(WeightId).collect();
        let payloads = payload_weights.map(|v| v.into_iter().map(WeightId).collect());
        self.inner
            .register_group_split(group_id, weights, payloads, sub_offsets)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (max_slots = None, vram_budget = None, scratch_slots = 0))]
    fn plan<'py>(
        &self,
        py: Python<'py>,
        max_slots: Option<usize>,
        vram_budget: Option<usize>,
        scratch_slots: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let s = self
            .inner
            .plan(max_slots, vram_budget, scratch_slots)
            .map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("plan_id", s.plan_id)?;
        d.set_item("vram_slots", s.vram_slots)?;
        d.set_item("host_slots", s.host_slots)?;
        d.set_item("scratch_slots", s.scratch_slots)?;
        d.set_item("is_hybrid", s.is_hybrid)?;
        d.set_item("initial_vram_items", s.initial_vram_items)?;
        d.set_item("vram_payload_bytes", s.vram_payload_bytes)?;
        d.set_item("host_payload_offset", s.host_payload_offset)?;
        d.set_item("host_payload_bytes", s.host_payload_bytes)?;
        d.set_item("scratch_payload_bytes", s.scratch_payload_bytes)?;
        d.set_item("total_vram_bytes", s.total_vram_bytes)?;
        d.set_item("total_mapped_host_bytes", s.total_mapped_host_bytes)?;
        Ok(d)
    }

    #[pyo3(signature = (
        plan_id,
        slab_ptr,
        scratch_ptr,
        gpu_vram_maps_ptr,
        gpu_host_maps_ptr,
        gpu_hit_counts_ptr,
        copy_stream,
        vram_payload_ptr = 0,
        scratch_payload_ptr = 0,
        gpu_vram_offsets_ptr = 0,
        gpu_host_offsets_ptr = 0,
        gpu_scratch_offsets_ptr = 0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn load(
        &self,
        py: Python<'_>,
        plan_id: u64,
        slab_ptr: usize,
        scratch_ptr: usize,
        gpu_vram_maps_ptr: usize,
        gpu_host_maps_ptr: usize,
        gpu_hit_counts_ptr: usize,
        copy_stream: usize,
        vram_payload_ptr: usize,
        scratch_payload_ptr: usize,
        gpu_vram_offsets_ptr: usize,
        gpu_host_offsets_ptr: usize,
        gpu_scratch_offsets_ptr: usize,
    ) -> PyResult<Option<PyMappedHostBuffer>> {
        let pool = self.inner.clone();
        let host_buf = py
            .detach(move || {
                pool.load(SlabLoadArgs {
                    plan_id,
                    slab_ptr,
                    scratch_ptr,
                    gpu_vram_maps_ptr,
                    gpu_host_maps_ptr,
                    gpu_hit_counts_ptr,
                    copy_stream: StreamHandle(copy_stream),
                    vram_payload_ptr,
                    scratch_payload_ptr,
                    gpu_vram_offsets_ptr,
                    gpu_host_offsets_ptr,
                    gpu_scratch_offsets_ptr,
                })
            })
            .map_err(to_py_err)?;
        Ok(host_buf.map(|inner| PyMappedHostBuffer { inner }))
    }

    #[pyo3(signature = (quiesce_streams = Vec::new()))]
    fn unload(&self, py: Python<'_>, quiesce_streams: Vec<usize>) -> PyResult<()> {
        let pool = self.inner.clone();
        let streams: Vec<StreamHandle> = quiesce_streams.into_iter().map(StreamHandle).collect();
        py.detach(move || pool.unload(&streams)).map_err(to_py_err)
    }

    fn begin_session(&self) -> PyResult<()> {
        self.inner.begin_session().map_err(to_py_err)
    }

    fn end_session(&self, compute_stream: usize) -> PyResult<u64> {
        self.inner
            .end_session(StreamHandle(compute_stream))
            .map_err(to_py_err)
    }

    fn promote(
        &self,
        py: Python<'_>,
        max_promotions: usize,
        copy_stream: usize,
        compute_stream: usize,
    ) -> PyResult<usize> {
        let pool = self.inner.clone();
        py.detach(move || {
            pool.promote(
                max_promotions,
                StreamHandle(copy_stream),
                StreamHandle(compute_stream),
            )
        })
        .map_err(to_py_err)
    }

    fn rebalance(
        &self,
        py: Python<'_>,
        max_pages: usize,
        min_gain_ratio: f32,
        copy_stream: usize,
        compute_stream: usize,
    ) -> PyResult<usize> {
        let pool = self.inner.clone();
        py.detach(move || {
            pool.rebalance(
                max_pages,
                min_gain_ratio,
                StreamHandle(copy_stream),
                StreamHandle(compute_stream),
            )
        })
        .map_err(to_py_err)
    }

    fn marginal_gain_per_mb(&self) -> f64 {
        self.inner.marginal_gain_per_mb()
    }

    fn marginal_loss_per_mb(&self) -> f64 {
        self.inner.marginal_loss_per_mb()
    }

    fn acquire_vram_hits(&self, group_id: u32, active_item_ids: Vec<u32>) -> PyResult<PyWaveTuple> {
        let res = self
            .inner
            .acquire_vram_hits(group_id, &active_item_ids)
            .map_err(to_py_err)?;
        Ok((res.pairs, res.remaining))
    }

    fn stage_scratch(
        &self,
        py: Python<'_>,
        group_id: u32,
        item_ids: Vec<u32>,
        copy_stream: usize,
        compute_stream: usize,
    ) -> PyResult<PyWaveTuple> {
        let pool = self.inner.clone();
        let res = py
            .detach(move || {
                pool.stage_scratch(
                    group_id,
                    &item_ids,
                    StreamHandle(copy_stream),
                    StreamHandle(compute_stream),
                )
            })
            .map_err(to_py_err)?;
        Ok((res.pairs, res.remaining))
    }

    fn release_scratch(&self, slot_ids: Vec<u32>, compute_stream: usize) -> PyResult<u64> {
        self.inner
            .release_scratch(&slot_ids, StreamHandle(compute_stream))
            .map_err(to_py_err)
    }

    fn pin_items(&self, group_id: u32, item_ids: Vec<u32>) -> PyResult<usize> {
        self.inner.pin_items(group_id, &item_ids).map_err(to_py_err)
    }

    fn unpin_items(&self, group_id: u32, item_ids: Vec<u32>) -> PyResult<usize> {
        self.inner
            .unpin_items(group_id, &item_ids)
            .map_err(to_py_err)
    }

    fn vram_slot_map(&self, group_id: u32) -> PyResult<Vec<i32>> {
        self.inner.vram_slot_map(group_id).map_err(to_py_err)
    }

    fn host_slot_map(&self, group_id: u32) -> PyResult<Vec<i32>> {
        self.inner.host_slot_map(group_id).map_err(to_py_err)
    }

    fn is_idle(&self) -> bool {
        self.inner.is_idle()
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("max_slots", st.max_slots)?;
        d.set_item("host_slots", st.host_slots)?;
        d.set_item("scratch_slots", st.scratch_slots)?;
        d.set_item("resident_slots", st.resident_slots)?;
        d.set_item("pinned_slots", st.pinned_slots)?;
        d.set_item("active_sessions", st.active_sessions)?;
        d.set_item("poisoned", st.poisoned)?;
        d.set_item("hits", st.hits)?;
        d.set_item("misses", st.misses)?;
        d.set_item("evictions", st.evictions)?;
        d.set_item("promotions", st.promotions)?;
        d.set_item("rebalances", st.rebalances)?;
        d.set_item("scratch_waves", st.scratch_waves)?;
        d.set_item("vram_payload_bytes", st.vram_payload_bytes)?;
        d.set_item("host_payload_bytes", st.host_payload_bytes)?;
        d.set_item("page_bytes", st.page_bytes)?;
        d.set_item("num_size_classes", st.num_size_classes)?;
        Ok(d)
    }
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

fn validate_dst_ptr(dst_ptr: usize, dst_nbytes: usize) -> PyResult<()> {
    if dst_nbytes > isize::MAX as usize {
        return Err(PyValueError::new_err("dst_nbytes exceeds isize::MAX"));
    }
    if dst_nbytes > 0 && (dst_ptr == 0 || dst_ptr.checked_add(dst_nbytes).is_none()) {
        return Err(PyValueError::new_err(
            "dst_ptr must be non-null and non-wrapping",
        ));
    }
    Ok(())
}

// --- IndexedFileTensor ------------------------------------------------------

#[pyclass(name = "GatherJob")]
struct PyGatherJob {
    inner: Arc<GatherJob>,
}

#[pyclass(name = "IndexedFileTensor")]
struct PyIndexedFileTensor {
    inner: Arc<IndexedFileTensor>,
}

#[pymethods]
impl PyIndexedFileTensor {
    #[new]
    #[pyo3(signature = (
        shards,
        tickets = None,
        direct_io = true,
        cache_bytes = 0,
        staging_bytes = DEFAULT_STAGING_BYTES
    ))]
    fn new(
        py: Python<'_>,
        shards: Vec<(Py<PySafetensorsIndex>, Py<PyTensorSlice>)>,
        tickets: Option<&PyTicketRing>,
        direct_io: bool,
        cache_bytes: usize,
        staging_bytes: usize,
    ) -> PyResult<Self> {
        let mut resolved = Vec::with_capacity(shards.len());
        for (idx_obj, sl_obj) in shards {
            let idx = idx_obj.borrow(py);
            let sl = sl_obj.borrow(py);
            let fp = idx
                .inner
                .file(sl.inner.file_id)
                .ok_or_else(|| {
                    PyValueError::new_err(format!("invalid file_id {}", sl.inner.file_id))
                })?
                .clone();
            resolved.push((fp, sl.inner.clone()));
        }
        let ring = tickets.map(|t| t.inner.clone());
        let cfg = IndexedFileTensorConfig {
            direct_io,
            cache_bytes,
            staging_bytes,
        };
        let inner = py
            .detach(move || IndexedFileTensor::new(resolved, ring, cfg))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().torch_name()
    }

    #[getter]
    fn row_bytes(&self) -> usize {
        self.inner.row_bytes()
    }

    #[getter]
    fn staging_rows(&self) -> usize {
        self.inner.staging_rows()
    }

    fn index_select_cpu(
        &self,
        py: Python<'_>,
        indices_ptr: usize,
        num_indices: usize,
        dst_ptr: usize,
        dst_nbytes: usize,
    ) -> PyResult<()> {
        validate_dst_ptr(dst_ptr, dst_nbytes)?;
        let indices = copy_indices_from_ptr(indices_ptr, num_indices)?;
        let table = self.inner.clone();
        py.detach(move || {
            // SAFETY: `dst_ptr` points to a valid writable contiguous CPU tensor of
            // `dst_nbytes <= isize::MAX` kept alive across this synchronous call, and
            // `indices` was already copied into a separate `Vec<i64>` (no aliasing UB).
            let dst = if dst_nbytes == 0 {
                &mut []
            } else {
                unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_nbytes) }
            };
            table.index_select_cpu(&indices, dst)
        })
        .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn index_select_async(
        &self,
        py: Python<'_>,
        indices_ptr: usize,
        num_indices: usize,
        dst_ptr: usize,
        dst_nbytes: usize,
        copy_stream: usize,
        compute_stream: usize,
    ) -> PyResult<Option<PyGatherJob>> {
        validate_dst_ptr(dst_ptr, dst_nbytes)?;
        let indices = copy_indices_from_ptr(indices_ptr, num_indices)?;
        let table = self.inner.clone();
        let job = py
            .detach(move || {
                // SAFETY: `dst_ptr` points to the target tensor kept alive by Python `GatherTicket`
                // until `wait()`/`abandon()`/`close()` completes.
                unsafe {
                    table.index_select_async(
                        &indices,
                        dst_ptr,
                        dst_nbytes,
                        StreamHandle(copy_stream),
                        StreamHandle(compute_stream),
                    )
                }
            })
            .map_err(to_py_err)?;
        Ok(job.map(|inner| PyGatherJob { inner }))
    }

    fn wait(&self, py: Python<'_>, job: &PyGatherJob, compute_stream: usize) -> PyResult<()> {
        let table = self.inner.clone();
        let job = Arc::clone(&job.inner);
        py.detach(move || table.wait(&job, StreamHandle(compute_stream)))
            .map_err(to_py_err)
    }

    fn abandon(&self, py: Python<'_>, job: &PyGatherJob) -> PyResult<()> {
        let table = self.inner.clone();
        let job = Arc::clone(&job.inner);
        py.detach(move || table.abandon(&job)).map_err(to_py_err)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let table = self.inner.clone();
        py.detach(move || table.close()).map_err(to_py_err)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let table = self.inner.clone();
        let st = py.detach(move || table.stats());
        let d = PyDict::new(py);
        d.set_item("total_rows", st.total_rows)?;
        d.set_item("row_bytes", st.row_bytes)?;
        d.set_item("open_files", st.open_files)?;
        d.set_item("cache_capacity_rows", st.cache.capacity_rows)?;
        d.set_item("cache_cached_rows", st.cache.cached_rows)?;
        d.set_item("cache_hits", st.cache.hits)?;
        d.set_item("cache_misses", st.cache.misses)?;
        d.set_item("cache_evictions", st.cache.evictions)?;
        d.set_item("disk_reads", st.disk_reads)?;
        d.set_item("deduped_rows", st.deduped_rows)?;
        d.set_item("closed", st.closed)?;
        Ok(d)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CheckpointError", m.py().get_type::<CheckpointError>())?;
    m.add_function(wrap_pyfunction!(py_default_host_budgets, m)?)?;
    m.add_class::<PySliceLayoutKey>()?;
    m.add_class::<PyTensorSlice>()?;
    m.add_class::<PySafetensorsIndex>()?;
    m.add_class::<PyGpuRuntime>()?;
    m.add_class::<PyDlpackView>()?;
    m.add_class::<PyMappedHostBuffer>()?;
    m.add_class::<PyTicketRing>()?;
    m.add_class::<PyHostStore>()?;
    m.add_class::<PySlabPool>()?;
    m.add_class::<PyGatherJob>()?;
    m.add_class::<PyIndexedFileTensor>()?;
    Ok(())
}
