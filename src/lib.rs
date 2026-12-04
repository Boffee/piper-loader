use std::collections::BTreeMap;
use std::sync::Arc;

use piper_loader_core::{
    BlockStreamer, DEFAULT_RING_CAPACITY, DynamicGpuRuntime, ExpertPool, ExpertPoolConfig,
    FakeGpuRuntime, GpuBackendKind, GpuRuntime, HostStore, HostStoreConfig, LoaderError,
    MappedHostBuffer, PackedField, PackedFieldSource, PolicyKind, ResidentStore, SafetensorsIndex,
    StreamHandle, TensorSlice, TicketRing, UnitDef, UnitSlotDef, WeightBacking, WeightId,
    default_host_budgets,
};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

type PyWaveTuple = (Vec<(u32, u32)>, bool, bool, Vec<u32>);

fn to_py_err(err: LoaderError) -> PyErr {
    match err {
        LoaderError::Io(e) => PyOSError::new_err(e.to_string()),
        LoaderError::InvalidArgument(msg) => PyValueError::new_err(msg),
        LoaderError::Checkpoint(msg)
        | LoaderError::Gpu(msg)
        | LoaderError::State(msg)
        | LoaderError::Capacity(msg) => PyRuntimeError::new_err(msg),
    }
}

#[pyfunction]
fn py_default_host_budgets() -> (usize, usize) {
    default_host_budgets()
}

// --- SafetensorsIndex & TensorSlice -----------------------------------------

#[pyclass(name = "TensorSlice", frozen)]
#[derive(Clone)]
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
        self.inner.offset
    }

    #[getter]
    fn nbytes(&self) -> u64 {
        self.inner.nbytes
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

    fn narrow_dim0(&self, start: usize, length: usize) -> PyResult<Self> {
        self.inner
            .narrow_dim0(start, length)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }

    fn split_dim0(&self, sizes: Vec<usize>) -> PyResult<Vec<Self>> {
        self.inner
            .split_dim0(&sizes)
            .map(|v| v.into_iter().map(|inner| Self { inner }).collect())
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

    fn read_bytes<'py>(
        &self,
        py: Python<'py>,
        slice: &PyTensorSlice,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let idx = self.inner.clone();
        let sl = slice.inner.clone();
        let data = py
            .detach(move || idx.read_slice_bytes(&sl))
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
        Ok(PyMappedHostBuffer { inner: buf })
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
        let id = self.inner.register_weight(WeightBacking::File {
            fp: Arc::new(fp.clone()),
            offset: slice.inner.offset,
            nbytes: slice.inner.nbytes as usize,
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

    /// Register a 1-DMA packed expert record.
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
            let nbytes = sl.inner.nbytes as usize;
            if record_offset + nbytes > record_stride {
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
                    file_offset: sl.inner.offset,
                    nbytes,
                },
            });
        }
        for (record_offset, data) in mem_fields {
            let nbytes = data.len();
            if record_offset + nbytes > record_stride {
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

// --- ResidentStore ----------------------------------------------------------

#[pyclass(name = "ResidentStore")]
struct PyResidentStore {
    inner: Arc<ResidentStore>,
}

#[pymethods]
impl PyResidentStore {
    #[new]
    fn new(host: &PyHostStore, tickets: &PyTicketRing) -> Self {
        Self {
            inner: Arc::new(ResidentStore::new(
                host.inner.clone(),
                tickets.inner.clone(),
            )),
        }
    }

    #[pyo3(signature = (items, stream, cache_in_ram = true))]
    fn load_and_sync(
        &self,
        py: Python<'_>,
        items: Vec<(u64, usize)>,
        stream: usize,
        cache_in_ram: bool,
    ) -> PyResult<()> {
        let store = self.inner.clone();
        let pairs: Vec<(WeightId, usize)> =
            items.into_iter().map(|(w, p)| (WeightId(w), p)).collect();
        py.detach(move || unsafe {
            store.load_and_sync(&pairs, StreamHandle(stream), cache_in_ram)
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (items, stream, cache_in_ram = true))]
    fn load_async(
        &self,
        py: Python<'_>,
        items: Vec<(u64, usize)>,
        stream: usize,
        cache_in_ram: bool,
    ) -> PyResult<u64> {
        let store = self.inner.clone();
        let pairs: Vec<(WeightId, usize)> =
            items.into_iter().map(|(w, p)| (WeightId(w), p)).collect();
        py.detach(move || unsafe { store.load_async(&pairs, StreamHandle(stream), cache_in_ram) })
            .map_err(to_py_err)
    }

    fn sync_ticket(&self, py: Python<'_>, ticket: u64) -> PyResult<()> {
        let store = self.inner.clone();
        py.detach(move || store.sync_ticket(ticket))
            .map_err(to_py_err)
    }
}

// --- BlockStreamer ----------------------------------------------------------

#[pyclass(name = "BlockStreamer")]
struct PyBlockStreamer {
    inner: Arc<BlockStreamer>,
}

#[pymethods]
impl PyBlockStreamer {
    #[new]
    fn new(host: &PyHostStore, tickets: &PyTicketRing) -> Self {
        Self {
            inner: Arc::new(BlockStreamer::new(
                host.inner.clone(),
                tickets.inner.clone(),
            )),
        }
    }

    fn register_unit(
        &self,
        unit_id: u32,
        layout_sig: u64,
        weights: Vec<u64>,
        nbytes: usize,
    ) -> PyResult<()> {
        self.inner
            .register_unit(UnitDef {
                unit_id,
                layout_sig,
                weights: weights.into_iter().map(WeightId).collect(),
                nbytes,
            })
            .map_err(to_py_err)
    }

    fn register_slot(
        &self,
        slot_id: u32,
        layout_sig: u64,
        dst_ptrs: Vec<usize>,
        nbytes: usize,
    ) -> PyResult<()> {
        self.inner
            .register_slot(UnitSlotDef {
                slot_id,
                layout_sig,
                dst_ptrs,
                nbytes,
            })
            .map_err(to_py_err)
    }

    #[pyo3(signature = (unit_id, adapter_epoch, compute_stream, copy_stream, cache_in_ram = true))]
    fn enter_unit(
        &self,
        py: Python<'_>,
        unit_id: u32,
        adapter_epoch: u64,
        compute_stream: usize,
        copy_stream: usize,
        cache_in_ram: bool,
    ) -> PyResult<(u32, bool, bool)> {
        let s = self.inner.clone();
        let acq = py
            .detach(move || {
                s.enter_unit(
                    unit_id,
                    adapter_epoch,
                    StreamHandle(compute_stream),
                    StreamHandle(copy_stream),
                    cache_in_ram,
                )
            })
            .map_err(to_py_err)?;
        Ok((acq.slot_id, acq.cache_hit, acq.needs_finish_staging))
    }

    #[pyo3(signature = (unit_id, adapter_epoch, copy_stream, cache_in_ram = true))]
    fn prefetch_unit(
        &self,
        py: Python<'_>,
        unit_id: u32,
        adapter_epoch: u64,
        copy_stream: usize,
        cache_in_ram: bool,
    ) -> PyResult<Option<(u32, bool, bool)>> {
        let s = self.inner.clone();
        let res = py
            .detach(move || {
                s.prefetch_unit(
                    unit_id,
                    adapter_epoch,
                    StreamHandle(copy_stream),
                    cache_in_ram,
                )
            })
            .map_err(to_py_err)?;
        Ok(res.map(|a| (a.slot_id, a.cache_hit, a.needs_finish_staging)))
    }

    #[pyo3(signature = (slot_id, copy_stream, compute_stream = None))]
    fn finish_staging(
        &self,
        slot_id: u32,
        copy_stream: usize,
        compute_stream: Option<usize>,
    ) -> PyResult<u64> {
        self.inner
            .finish_staging(
                slot_id,
                StreamHandle(copy_stream),
                compute_stream.map(StreamHandle),
            )
            .map_err(to_py_err)
    }

    fn abort_staging(&self, slot_id: u32, copy_stream: usize) -> PyResult<()> {
        self.inner
            .abort_staging(slot_id, StreamHandle(copy_stream))
            .map_err(to_py_err)
    }

    fn exit_unit(&self, slot_id: u32, compute_stream: usize) -> PyResult<u64> {
        self.inner
            .exit_unit(slot_id, StreamHandle(compute_stream))
            .map_err(to_py_err)
    }

    fn reset_slots(&self, py: Python<'_>) -> PyResult<()> {
        let s = self.inner.clone();
        py.detach(move || s.reset_slots()).map_err(to_py_err)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("hits", st.hits)?;
        d.set_item("misses", st.misses)?;
        d.set_item("prefetches", st.prefetches)?;
        d.set_item("evictions", st.evictions)?;
        Ok(d)
    }
}

// --- ExpertPool -------------------------------------------------------------

#[pyclass(name = "ExpertPool")]
struct PyExpertPool {
    inner: Arc<ExpertPool>,
}

#[pymethods]
impl PyExpertPool {
    #[new]
    #[pyo3(signature = (
        host,
        tickets,
        record_stride,
        slab_ptr,
        max_slots,
        scratch_ptr = 0,
        scratch_slots = 0,
        policy = "s3_fifo"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        host: &PyHostStore,
        tickets: &PyTicketRing,
        record_stride: usize,
        slab_ptr: usize,
        max_slots: usize,
        scratch_ptr: usize,
        scratch_slots: usize,
        policy: &str,
    ) -> PyResult<Self> {
        let pol = PolicyKind::parse(policy).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown policy {policy:?}; expected 's3_fifo', 'w_tinylfu', or 'lru'"
            ))
        })?;
        let inner = ExpertPool::new(
            host.inner.clone(),
            tickets.inner.clone(),
            ExpertPoolConfig {
                record_stride,
                slab_ptr,
                max_slots,
                scratch_ptr,
                scratch_slots,
                policy: pol,
            },
        )
        .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[pyo3(signature = (group_id, expert_weights, gpu_slot_map_ptr = 0))]
    fn register_group(
        &self,
        group_id: u32,
        expert_weights: Vec<u64>,
        gpu_slot_map_ptr: usize,
    ) -> PyResult<()> {
        let weights = expert_weights.into_iter().map(WeightId).collect();
        self.inner
            .register_group(group_id, weights, gpu_slot_map_ptr)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (group_ids = Vec::new()))]
    fn is_all_resident(&self, group_ids: Vec<u32>) -> bool {
        self.inner.is_all_resident(&group_ids)
    }

    #[pyo3(signature = (group_ids, copy_stream, cache_in_ram = true))]
    fn begin_resident_session(
        &self,
        py: Python<'_>,
        group_ids: Vec<u32>,
        copy_stream: usize,
        cache_in_ram: bool,
    ) -> PyResult<()> {
        let pool = self.inner.clone();
        py.detach(move || {
            pool.begin_resident_session(&group_ids, StreamHandle(copy_stream), cache_in_ram)
        })
        .map_err(to_py_err)
    }

    fn end_resident_session(&self, compute_stream: usize) -> PyResult<u64> {
        self.inner
            .end_resident_session(StreamHandle(compute_stream))
            .map_err(to_py_err)
    }

    fn pin_experts(&self, group_id: u32, expert_ids: Vec<u32>) -> PyResult<usize> {
        self.inner
            .pin_experts(group_id, &expert_ids)
            .map_err(to_py_err)
    }

    fn unpin_experts(&self, group_id: u32, expert_ids: Vec<u32>) -> PyResult<usize> {
        self.inner
            .unpin_experts(group_id, &expert_ids)
            .map_err(to_py_err)
    }

    fn host_slot_map(&self, group_id: u32) -> PyResult<Vec<i32>> {
        self.inner.host_slot_map(group_id).map_err(to_py_err)
    }

    #[pyo3(signature = (group_id, active_expert_ids, compute_stream, record_stats = true))]
    fn acquire_hits(
        &self,
        py: Python<'_>,
        group_id: u32,
        active_expert_ids: Vec<u32>,
        compute_stream: usize,
        record_stats: bool,
    ) -> PyResult<PyWaveTuple> {
        let pool = self.inner.clone();
        let res = py
            .detach(move || {
                pool.acquire_hits(
                    group_id,
                    &active_expert_ids,
                    StreamHandle(compute_stream),
                    record_stats,
                )
            })
            .map_err(to_py_err)?;
        Ok((
            res.pairs,
            res.in_scratch,
            res.all_resident_fast_path,
            res.remaining_misses,
        ))
    }

    #[pyo3(signature = (group_id, miss_expert_ids, copy_stream, compute_stream, bypass = false, record_stats = true))]
    #[allow(clippy::too_many_arguments)]
    fn stage_misses(
        &self,
        py: Python<'_>,
        group_id: u32,
        miss_expert_ids: Vec<u32>,
        copy_stream: usize,
        compute_stream: usize,
        bypass: bool,
        record_stats: bool,
    ) -> PyResult<PyWaveTuple> {
        let pool = self.inner.clone();
        let res = py
            .detach(move || {
                pool.stage_misses(
                    group_id,
                    &miss_expert_ids,
                    StreamHandle(copy_stream),
                    StreamHandle(compute_stream),
                    bypass,
                    record_stats,
                )
            })
            .map_err(to_py_err)?;
        Ok((
            res.pairs,
            res.in_scratch,
            res.all_resident_fast_path,
            res.remaining_misses,
        ))
    }

    fn release_wave(
        &self,
        slot_ids: Vec<u32>,
        in_scratch: bool,
        compute_stream: usize,
    ) -> PyResult<u64> {
        self.inner
            .release_wave(&slot_ids, in_scratch, StreamHandle(compute_stream))
            .map_err(to_py_err)
    }

    fn prefetch(
        &self,
        py: Python<'_>,
        group_id: u32,
        expert_ids: Vec<u32>,
        copy_stream: usize,
    ) -> PyResult<usize> {
        let pool = self.inner.clone();
        py.detach(move || pool.prefetch(group_id, &expert_ids, StreamHandle(copy_stream)))
            .map_err(to_py_err)
    }

    fn resize(
        &self,
        py: Python<'_>,
        new_slab_ptr: usize,
        new_max_slots: usize,
        new_scratch_ptr: usize,
        new_scratch_slots: usize,
        copy_stream: usize,
    ) -> PyResult<()> {
        let pool = self.inner.clone();
        py.detach(move || {
            pool.resize(
                new_slab_ptr,
                new_max_slots,
                new_scratch_ptr,
                new_scratch_slots,
                StreamHandle(copy_stream),
            )
        })
        .map_err(to_py_err)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("max_slots", st.max_slots)?;
        d.set_item("scratch_slots", st.scratch_slots)?;
        d.set_item("resident_slots", st.resident_slots)?;
        d.set_item("pinned_slots", st.pinned_slots)?;
        d.set_item("resident_locked", st.resident_locked)?;
        d.set_item("hits", st.hits)?;
        d.set_item("misses", st.misses)?;
        d.set_item("evictions", st.evictions)?;
        d.set_item("fast_path_waves", st.fast_path_waves)?;
        d.set_item("scratch_waves", st.scratch_waves)?;
        Ok(d)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_default_host_budgets, m)?)?;
    m.add_class::<PyTensorSlice>()?;
    m.add_class::<PySafetensorsIndex>()?;
    m.add_class::<PyGpuRuntime>()?;
    m.add_class::<PyMappedHostBuffer>()?;
    m.add_class::<PyTicketRing>()?;
    m.add_class::<PyHostStore>()?;
    m.add_class::<PyResidentStore>()?;
    m.add_class::<PyBlockStreamer>()?;
    m.add_class::<PyExpertPool>()?;
    Ok(())
}
