use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use piper_loader_core::{
    DEFAULT_BOUNCE_SLOT_BYTES, DEFAULT_BOUNCE_SLOTS, DEFAULT_RING_CAPACITY, DEFAULT_SLAB_BYTES,
    DEFAULT_STAGING_BYTES, DynamicGpuRuntime, FakeGpuRuntime, GatherJob, GpuBackendKind,
    GpuRuntime, GraphStager, HostBufferSpan, HostStore, HostStoreConfig, IndexedFileTensor,
    IndexedFileTensorConfig, IndexedTableSpec, LoaderError, MappedHostBuffer, PackedField,
    PackedFieldSource, SafetensorsIndex, SliceLayout, StreamHandle, TensorSlice, TicketRing,
    WeightBacking, WeightId, default_host_budgets,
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

#[pyfunction]
fn py_default_host_budgets() -> (usize, usize) {
    default_host_budgets()
}

// --- SafetensorsIndex & TensorSlice -----------------------------------------

#[pyclass(name = "SliceLayoutKey", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PySliceLayoutKey {
    entries: Vec<(SliceLayout, u64)>,
}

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
            entries: self
                .inner
                .segments
                .iter()
                .map(|seg| (seg.layout.clone(), seg.nbytes))
                .collect(),
        }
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

// --- GpuRuntime & TicketRing ------------------------------------------------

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

    fn fake_set_fail_host_func(&self, fail: bool) -> PyResult<()> {
        self.require_fake()?.set_fail_host_func(fail);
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
        max_pageable_bytes = None,
        slab_bytes = DEFAULT_SLAB_BYTES,
        bounce_slots = DEFAULT_BOUNCE_SLOTS,
        bounce_slot_bytes = DEFAULT_BOUNCE_SLOT_BYTES,
        direct_io = true
    ))]
    fn new(
        runtime: &PyGpuRuntime,
        max_pinned_bytes: Option<usize>,
        max_pageable_bytes: Option<usize>,
        slab_bytes: usize,
        bounce_slots: usize,
        bounce_slot_bytes: usize,
        direct_io: bool,
    ) -> PyResult<Self> {
        let (def_pin, def_page) = default_host_budgets();
        let cfg = HostStoreConfig {
            max_pinned_bytes: max_pinned_bytes.unwrap_or(def_pin),
            max_pageable_bytes: max_pageable_bytes.unwrap_or(def_page),
            slab_bytes,
            bounce_slots,
            bounce_slot_bytes,
            direct_io,
        };
        let inner = HostStore::new(runtime.inner.clone(), cfg).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn register_file_slice(&self, slice: &PyTensorSlice) -> PyResult<u64> {
        let nbytes = usize::try_from(slice.inner.nbytes)
            .map_err(|_| PyValueError::new_err("slice nbytes exceeds addressable memory"))?;
        if nbytes > isize::MAX as usize {
            return Err(PyValueError::new_err("slice nbytes exceeds isize::MAX"));
        }
        match slice.inner.segments.as_ref() {
            [] => Err(PyValueError::new_err("empty TensorSlice segments")),
            [only] => {
                let id = self.inner.register_weight(WeightBacking::File {
                    fp: Arc::clone(&only.fp),
                    layout: only.layout.clone(),
                    nbytes,
                });
                Ok(id.0)
            }
            segs => {
                let mut fields = Vec::with_capacity(segs.len());
                let mut cursor = 0usize;
                for seg in segs {
                    let seg_bytes = usize::try_from(seg.nbytes).map_err(|_| {
                        PyValueError::new_err("slice nbytes exceeds addressable memory")
                    })?;
                    let next = cursor
                        .checked_add(seg_bytes)
                        .ok_or_else(|| PyValueError::new_err("packed segment offset overflowed"))?;
                    if next > nbytes {
                        return Err(PyValueError::new_err("packed segment exceeds slice nbytes"));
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
                let id = self.inner.register_weight(WeightBacking::PackedRecord {
                    record_stride: nbytes,
                    fields,
                });
                Ok(id.0)
            }
        }
    }

    fn register_cpu_ptr(&self, py: Python<'_>, ptr: usize, nbytes: usize) -> PyResult<u64> {
        validate_host_ptr_range(ptr, nbytes)?;
        let host = self.inner.clone();
        Ok(py.detach(move || {
            let data = if nbytes == 0 {
                Vec::new()
            } else {
                // SAFETY: `validate_host_ptr_range` checked non-null, non-wrapping, and `<= isize::MAX`;
                // Python caller passes `data_ptr()` and `nbytes` of a live contiguous CPU tensor.
                unsafe { std::slice::from_raw_parts(ptr as *const u8, nbytes) }.to_vec()
            };
            host.register_weight(WeightBacking::Memory(Arc::new(data)))
                .0
        }))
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
        if record_stride > isize::MAX as usize {
            return Err(PyValueError::new_err("record_stride exceeds isize::MAX"));
        }
        let mut fields = Vec::with_capacity(file_fields.len() + mem_fields.len());
        for (record_offset, sl) in file_fields {
            let nbytes = usize::try_from(sl.inner.nbytes).map_err(|_| {
                PyValueError::new_err("packed field nbytes exceeds addressable memory")
            })?;
            if record_offset
                .checked_add(nbytes)
                .is_none_or(|end| end > record_stride)
            {
                return Err(PyValueError::new_err("packed field exceeds record_stride"));
            }
            let mut cursor = record_offset;
            for seg in sl.inner.segments.iter() {
                let seg_bytes = usize::try_from(seg.nbytes).map_err(|_| {
                    PyValueError::new_err("packed field nbytes exceeds addressable memory")
                })?;
                let next = cursor
                    .checked_add(seg_bytes)
                    .ok_or_else(|| PyValueError::new_err("packed field exceeds record_stride"))?;
                if next > record_offset + nbytes {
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

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (weight_id, dst_gpu, dst_nbytes, stream, tickets, cache_in_ram = true))]
    fn transfer_to_gpu(
        &self,
        py: Python<'_>,
        weight_id: u64,
        dst_gpu: usize,
        dst_nbytes: usize,
        stream: usize,
        tickets: &PyTicketRing,
        cache_in_ram: bool,
    ) -> PyResult<u64> {
        let host = self.inner.clone();
        let ring = tickets.inner.clone();
        let wid = WeightId(weight_id);
        py.detach(move || {
            let required = host.weight_nbytes(wid)?;
            if dst_nbytes < required {
                return Err(LoaderError::InvalidArgument(format!(
                    "destination buffer ({dst_nbytes}B) is smaller than weight ({required}B)"
                )));
            }
            // SAFETY: Python caller passes a live destination GPU allocation of `dst_nbytes`
            // bytes (`>= required` verified above) and a valid stream handle on `tickets`'s device.
            unsafe { host.transfer_to_gpu(wid, dst_gpu, StreamHandle(stream), &ring, cache_in_ram) }
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (weight_ids, dst_gpu_ptrs, stream, tickets, cache_in_ram = true))]
    fn transfer_batch_to_gpu(
        &self,
        py: Python<'_>,
        weight_ids: Vec<u64>,
        dst_gpu_ptrs: Vec<usize>,
        stream: usize,
        tickets: &PyTicketRing,
        cache_in_ram: bool,
    ) -> PyResult<u64> {
        let host = self.inner.clone();
        let ring = tickets.inner.clone();
        let wids: Vec<WeightId> = weight_ids.into_iter().map(WeightId).collect();
        // SAFETY: Python caller passes live destination GPU allocations of sufficient size
        // for each weight in `wids` and a valid stream handle belonging to `tickets`'s device.
        py.detach(move || unsafe {
            host.transfer_batch_to_gpu(
                &wids,
                &dst_gpu_ptrs,
                StreamHandle(stream),
                &ring,
                cache_in_ram,
            )
        })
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
            // SAFETY: `dst_ptr` points to a valid writable contiguous CPU buffer of
            // `dst_nbytes <= isize::MAX` kept alive across this synchronous call, and
            // `read_cpu_region` validates every target bound and disjointness.
            let dst = unsafe { host_slice_mut(dst_ptr, dst_nbytes) };
            host.read_cpu_region(dst, &targets)
        })
        .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (weight_ids, dst_offsets, dst_gpu, dst_nbytes, stream, tickets, cache_in_ram = true))]
    fn transfer_region_to_gpu(
        &self,
        py: Python<'_>,
        weight_ids: Vec<u64>,
        dst_offsets: Vec<usize>,
        dst_gpu: usize,
        dst_nbytes: usize,
        stream: usize,
        tickets: &PyTicketRing,
        cache_in_ram: bool,
    ) -> PyResult<u64> {
        let targets = zip_weight_targets(weight_ids, dst_offsets)?;
        let host = self.inner.clone();
        let ring = tickets.inner.clone();
        // SAFETY: Python caller passes a live contiguous destination GPU region `[dst_gpu, dst_gpu + dst_nbytes)`
        // and a valid stream handle; `transfer_region_to_gpu` validates target bounds and disjointness.
        py.detach(move || unsafe {
            host.transfer_region_to_gpu(
                dst_gpu,
                dst_nbytes,
                &targets,
                StreamHandle(stream),
                &ring,
                cache_in_ram,
            )
        })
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
        d.set_item("bounce_bytes", st.bounce_bytes)?;
        d.set_item("max_pinned_bytes", st.max_pinned_bytes)?;
        d.set_item("max_pageable_bytes", st.max_pageable_bytes)?;
        d.set_item("pinned_entries", st.pinned_entries)?;
        d.set_item("pageable_entries", st.pageable_entries)?;
        d.set_item("pinned_hits", st.pinned_hits)?;
        d.set_item("pageable_hits", st.pageable_hits)?;
        d.set_item("disk_reads", st.disk_reads)?;
        d.set_item("promotions", st.promotions)?;
        d.set_item("demotions", st.demotions)?;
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

fn zip_and_validate_ptr_ranges(
    ptrs: Vec<usize>,
    nbytes_list: Vec<usize>,
) -> PyResult<Vec<(usize, usize)>> {
    if ptrs.len() != nbytes_list.len() {
        return Err(PyValueError::new_err(
            "dst_ptrs and dst_nbytes must have the same length",
        ));
    }
    let mut out = Vec::with_capacity(ptrs.len());
    let mut spans = Vec::with_capacity(ptrs.len());
    for (ptr, nbytes) in ptrs.into_iter().zip(nbytes_list) {
        validate_host_ptr_range(ptr, nbytes)?;
        if nbytes > 0 {
            spans.push((ptr, ptr + nbytes));
        }
        out.push((ptr, nbytes));
    }
    spans.sort_unstable_by_key(|&(start, _)| start);
    for pair in spans.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(PyValueError::new_err(
                "overlapping destination field buffers",
            ));
        }
    }
    Ok(out)
}

/// Construct a mutable byte slice from a validated non-null, non-wrapping raw host pointer.
///
/// # Safety
/// If `nbytes > 0`, `ptr` must point to a valid, exclusively writable contiguous host buffer of
/// `nbytes <= isize::MAX` bytes for lifetime `'a`.
unsafe fn host_slice_mut<'a>(ptr: usize, nbytes: usize) -> &'a mut [u8] {
    if nbytes == 0 {
        &mut []
    } else {
        // SAFETY: Preconditions guaranteed by caller.
        unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, nbytes) }
    }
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
        fields,
        tickets = None,
        direct_io = true,
        cache_bytes = 0,
        staging_bytes = DEFAULT_STAGING_BYTES
    ))]
    fn new(
        py: Python<'_>,
        fields: Vec<Vec<Py<PyTensorSlice>>>,
        tickets: Option<&PyTicketRing>,
        direct_io: bool,
        cache_bytes: usize,
        staging_bytes: usize,
    ) -> PyResult<Self> {
        let resolved_fields: Vec<Vec<TensorSlice>> = fields
            .into_iter()
            .map(|shards| {
                shards
                    .into_iter()
                    .map(|sl| sl.borrow(py).inner.clone())
                    .collect()
            })
            .collect();
        let ring = tickets.map(|t| t.inner.clone());
        let cfg = IndexedFileTensorConfig {
            direct_io,
            cache_bytes,
            staging_bytes,
        };
        let inner = py
            .detach(move || IndexedFileTensor::new_fields(resolved_fields, ring, cfg))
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

    fn index_select_cpu_fields(
        &self,
        py: Python<'_>,
        indices_ptr: usize,
        num_indices: usize,
        dst_ptrs: Vec<usize>,
        dst_nbytes: Vec<usize>,
    ) -> PyResult<()> {
        let ranges = zip_and_validate_ptr_ranges(dst_ptrs, dst_nbytes)?;
        let indices = copy_indices_from_ptr(indices_ptr, num_indices)?;
        let table = self.inner.clone();
        py.detach(move || {
            // SAFETY: `ranges` were validated non-null, non-wrapping, `<= isize::MAX`, and
            // pairwise disjoint above; caller keeps all backing CPU tensors alive across this
            // synchronous call, and `indices` was already copied into a separate `Vec<i64>`.
            let mut slices: Vec<&mut [u8]> = ranges
                .iter()
                .map(|&(ptr, nbytes)| unsafe { host_slice_mut(ptr, nbytes) })
                .collect();
            table.index_select_cpu_fields(&indices, &mut slices)
        })
        .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn index_select_async_fields(
        &self,
        py: Python<'_>,
        indices_ptr: usize,
        num_indices: usize,
        dst_ptrs: Vec<usize>,
        dst_nbytes: Vec<usize>,
        single_dma_nbytes: Option<usize>,
        copy_stream: usize,
        compute_stream: usize,
    ) -> PyResult<Option<PyGatherJob>> {
        let ranges = zip_and_validate_ptr_ranges(dst_ptrs, dst_nbytes)?;
        if let Some(nbytes) = single_dma_nbytes
            && let Some(&(base_ptr, _)) = ranges.first()
        {
            validate_host_ptr_range(base_ptr, nbytes)?;
        }
        let indices = copy_indices_from_ptr(indices_ptr, num_indices)?;
        let table = self.inner.clone();
        let job = py
            .detach(move || {
                // SAFETY: Each pointer in `ranges` (and `[base_ptr..+single_dma_nbytes)` if
                // set) points to target tensor storage kept alive by Python `GatherTicket`
                // until `wait()`/`abandon()`/`close()` completes.
                unsafe {
                    table.index_select_async_fields(
                        &indices,
                        &ranges,
                        single_dma_nbytes,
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

    fn clear_idle(&self, py: Python<'_>) -> PyResult<()> {
        let table = self.inner.clone();
        py.detach(move || table.clear_idle()).map_err(to_py_err)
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
        let res = Python::try_attach(|py| py.detach(move || stager.close()))
            .unwrap_or_else(|| self.inner.close());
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
    #[pyo3(signature = (host, device_id = None))]
    fn new(host: &PyHostStore, device_id: Option<i32>) -> PyResult<Self> {
        let inner = GraphStager::new(Arc::clone(&host.inner), device_id).map_err(to_py_err)?;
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
                    bounce_slots: [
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
        bounce_ptrs: (usize, usize),
        bounce_nbytes: (usize, usize),
        keep_alive: Vec<Py<PyAny>>,
    ) -> PyResult<()> {
        if self.inner.is_closed() {
            return Err(PyRuntimeError::new_err("GraphStager is closed"));
        }
        // Retain bounce buffers BEFORE detaching GIL so concurrent `close()` (while GPU sync is
        // still pending or failed) or partial mid-loop failures can never drop them prematurely.
        self.retain(keep_alive);
        let stager = Arc::clone(&self.inner);
        let wids: Vec<WeightId> = weight_ids.into_iter().map(WeightId).collect();
        // SAFETY: Bounce buffers are retained on `PyGraphStager` until `close()` succeeds (or
        // leaked on sync failure in `Drop`); caller passes live GPU destination pointers.
        py.detach(move || unsafe {
            let bounce = [
                HostBufferSpan {
                    ptr: bounce_ptrs.0 as *mut u8,
                    nbytes: bounce_nbytes.0,
                },
                HostBufferSpan {
                    ptr: bounce_ptrs.1 as *mut u8,
                    nbytes: bounce_nbytes.1,
                },
            ];
            stager.stage_batch(
                StreamHandle(stream),
                StreamHandle(host_stream),
                &wids,
                &dst_gpu_ptrs,
                bounce,
            )
        })
        .map_err(to_py_err)
    }

    fn check_error(&self) -> PyResult<()> {
        self.inner.check_error().map_err(to_py_err)
    }

    fn take_error(&self) -> Option<String> {
        self.inner.take_error()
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
    m.add_function(wrap_pyfunction!(py_default_host_budgets, m)?)?;
    m.add_class::<PySliceLayoutKey>()?;
    m.add_class::<PySliceIdentity>()?;
    m.add_class::<PyTensorSlice>()?;
    m.add_class::<PySafetensorsIndex>()?;
    m.add_class::<PyGpuRuntime>()?;
    m.add_class::<PyMappedHostBuffer>()?;
    m.add_class::<PyTicketRing>()?;
    m.add_class::<PyHostStore>()?;
    m.add_class::<PyGraphStager>()?;
    m.add_class::<PyGatherJob>()?;
    m.add_class::<PyIndexedFileTensor>()?;
    Ok(())
}
