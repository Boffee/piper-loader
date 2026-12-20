//! PyO3 bindings for `HostStore` and `HostStateMap`.

use std::sync::Arc;

use piper_loader_core::{
    DEFAULT_CHUNK_BYTES, DEFAULT_IO_BUFFER_BYTES, DEFAULT_NUM_IO_BUFFERS, EntryBacking, EntryId,
    HostStateMap, HostStore, HostStoreConfig, LoaderError, PackedField, PackedFieldSource,
    StreamHandle, TensorSlice, default_ram_budgets,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::gpu::PyGpuRuntime;
use crate::safetensors::PyTensorSlice;
use crate::{host_slice_mut, host_slice_ref, to_py_err, validate_host_ptr_range};

#[pyclass(name = "HostStore")]
#[derive(Clone)]
pub(crate) struct PyHostStore {
    pub(crate) inner: Arc<HostStore>,
}

#[pymethods]
impl PyHostStore {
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
        let cfg = HostStoreConfig {
            max_pinned_bytes: max_pinned_bytes.unwrap_or(def_pin),
            max_pageable_bytes: max_pageable_bytes.unwrap_or(def_page),
            chunk_bytes,
            num_io_buffers,
            io_buffer_bytes,
            direct_io,
        };
        let inner = HostStore::new(runtime.inner.clone(), cfg).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn register_file_slice(&self, tensor_slice: &PyTensorSlice) -> PyResult<u64> {
        let nbytes = usize::try_from(tensor_slice.inner.nbytes)
            .map_err(|_| PyValueError::new_err("slice nbytes exceeds addressable memory"))?;
        match tensor_slice.inner.segments.as_ref() {
            [] => Err(PyValueError::new_err("empty TensorSlice segments")),
            [only] => self
                .inner
                .register_entry(EntryBacking::File {
                    fp: Arc::clone(&only.fp),
                    layout: only.layout.clone(),
                    nbytes,
                })
                .map(|id| id.0)
                .map_err(to_py_err),
            segs => {
                let mut fields = Vec::with_capacity(segs.len());
                push_slice_segments(&mut fields, 0, nbytes, &tensor_slice.inner)?;
                self.inner
                    .register_entry(EntryBacking::PackedRecord {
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
            // SAFETY: `validate_host_ptr_range` checked non-null, non-wrapping, and `<= isize::MAX`;
            // Python caller passes `data_ptr()` and `nbytes` of a live contiguous CPU tensor.
            let data = unsafe { host_slice_ref(ptr, nbytes) }.to_vec();
            host.register_entry(EntryBacking::Memory(Arc::new(data)))
                .map(|id| id.0)
        })
        .map_err(to_py_err)
    }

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
            .register_entry(EntryBacking::PackedRecord {
                record_stride,
                fields,
            })
            .map(|id| id.0)
            .map_err(to_py_err)
    }

    fn unregister_entry(&self, py: Python<'_>, entry_id: u64) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.unregister_entry(EntryId(entry_id)))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (entry_ids, dst_gpu_ptrs, stream, device_id = None))]
    fn transfer_batch_to_gpu(
        &self,
        py: Python<'_>,
        entry_ids: Vec<u64>,
        dst_gpu_ptrs: Vec<usize>,
        stream: usize,
        device_id: Option<i32>,
    ) -> PyResult<u64> {
        let host = self.inner.clone();
        let ids: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        // SAFETY: Python caller passes live destination GPU allocations of sufficient size
        // for each entry in `ids` and a valid stream handle belonging to `device_id`.
        py.detach(move || unsafe {
            host.transfer_batch_to_gpu(&ids, &dst_gpu_ptrs, StreamHandle(stream), device_id)
        })
        .map_err(to_py_err)
    }

    fn cool_entries(&self, py: Python<'_>, entry_ids: Vec<u64>) {
        let host = self.inner.clone();
        let ids: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        py.detach(move || host.cool_entries(&ids));
    }

    fn reserve_pinned_for(&self, py: Python<'_>, entry_ids: Vec<u64>) {
        let host = self.inner.clone();
        let ids: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        py.detach(move || host.reserve_pinned_for(&ids));
    }

    fn entry_nbytes(&self, entry_id: u64) -> PyResult<usize> {
        self.inner
            .entry_nbytes(EntryId(entry_id))
            .map_err(to_py_err)
    }

    fn read_cpu_region(
        &self,
        py: Python<'_>,
        entry_ids: Vec<u64>,
        dst_offsets: Vec<usize>,
        dst_ptr: usize,
        dst_nbytes: usize,
    ) -> PyResult<()> {
        let targets = zip_entry_targets(entry_ids, dst_offsets)?;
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
    #[pyo3(signature = (entry_ids, dst_offsets, dst_gpu, dst_nbytes, stream, device_id = None))]
    fn transfer_region_to_gpu(
        &self,
        py: Python<'_>,
        entry_ids: Vec<u64>,
        dst_offsets: Vec<usize>,
        dst_gpu: usize,
        dst_nbytes: usize,
        stream: usize,
        device_id: Option<i32>,
    ) -> PyResult<u64> {
        let targets = zip_entry_targets(entry_ids, dst_offsets)?;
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
        d.set_item("state_used_bytes", st.state_used_bytes)?;
        d.set_item("io_buffer_reserved_bytes", st.io_buffer_reserved_bytes)?;
        d.set_item("max_pinned_bytes", st.max_pinned_bytes)?;
        d.set_item("max_pageable_bytes", st.max_pageable_bytes)?;
        d.set_item("num_pinned_entries", st.num_pinned_entries)?;
        d.set_item("num_pageable_entries", st.num_pageable_entries)?;
        d.set_item("num_state_entries", st.num_state_entries)?;
        d.set_item("pinned_hits", st.pinned_hits)?;
        d.set_item("pageable_hits", st.pageable_hits)?;
        d.set_item("disk_reads", st.disk_reads)?;
        d.set_item("promotions", st.promotions)?;
        d.set_item("demotions", st.demotions)?;
        Ok(d)
    }
}

// --- HostStateMap (RAII exclusive state directory) --------------------------

#[pyclass(name = "HostStateMap")]
pub(crate) struct PyHostStateMap {
    pub(crate) inner: Arc<HostStateMap>,
}

#[pymethods]
impl PyHostStateMap {
    #[new]
    fn new(store: &PyHostStore, max_entries: usize, entry_bytes: usize) -> PyResult<Self> {
        let inner = HostStateMap::new(Arc::clone(&store.inner), max_entries, entry_bytes)
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn max_entries(&self) -> usize {
        self.inner.max_entries()
    }

    #[getter]
    fn entry_bytes(&self) -> usize {
        self.inner.entry_bytes()
    }

    #[getter]
    fn num_entries(&self) -> usize {
        self.inner.num_entries()
    }

    #[getter]
    fn ram_bytes(&self) -> usize {
        self.inner.ram_bytes()
    }

    fn live_item_ids(&self) -> Vec<usize> {
        self.inner.live_item_ids()
    }

    fn set_pinned_reservation(&self, py: Python<'_>, count: usize) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.set_pinned_reservation(count));
    }

    #[pyo3(signature = (item_ids, ptr, nbytes, cooled = false))]
    fn put_batch_ptr(
        &self,
        py: Python<'_>,
        item_ids: Vec<usize>,
        ptr: usize,
        nbytes: usize,
        cooled: bool,
    ) -> PyResult<Vec<usize>> {
        let entry_bytes = self.inner.entry_bytes();
        validate_state_batch(entry_bytes, item_ids.len(), ptr, nbytes, "put_batch_ptr")?;
        let map = Arc::clone(&self.inner);
        py.detach(move || -> Result<Vec<usize>, LoaderError> {
            // SAFETY: `validate_state_batch` verified bounds; caller keeps CPU buffer alive.
            let buf = unsafe { host_slice_ref(ptr, nbytes) };
            let mut newly_inserted = Vec::new();
            for (idx, item_id) in item_ids.into_iter().enumerate() {
                let off = idx * entry_bytes;
                match map.put_bytes(item_id, &buf[off..off + entry_bytes], cooled) {
                    Ok(true) => newly_inserted.push(item_id),
                    Ok(false) => {}
                    Err(err) => {
                        map.delete_items(&newly_inserted);
                        return Err(err);
                    }
                }
            }
            Ok(newly_inserted)
        })
        .map_err(to_py_err)
    }

    fn read_batch_ptr(
        &self,
        py: Python<'_>,
        item_ids: Vec<usize>,
        dst_ptr: usize,
        dst_nbytes: usize,
    ) -> PyResult<Vec<bool>> {
        let entry_bytes = self.inner.entry_bytes();
        validate_state_batch(
            entry_bytes,
            item_ids.len(),
            dst_ptr,
            dst_nbytes,
            "read_batch_ptr",
        )?;
        let map = Arc::clone(&self.inner);
        py.detach(move || -> Result<Vec<bool>, LoaderError> {
            // SAFETY: `validate_state_batch` verified bounds; caller keeps CPU buffer alive.
            let buf = unsafe { host_slice_mut(dst_ptr, dst_nbytes) };
            let mut present = Vec::with_capacity(item_ids.len());
            for (idx, item_id) in item_ids.into_iter().enumerate() {
                let off = idx * entry_bytes;
                present.push(map.read_bytes_into(item_id, &mut buf[off..off + entry_bytes])?);
            }
            Ok(present)
        })
        .map_err(to_py_err)
    }

    fn delete_items(&self, py: Python<'_>, item_ids: Vec<usize>) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.delete_items(&item_ids));
    }

    fn cool_all(&self, py: Python<'_>) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.cool_all());
    }

    fn clear(&self, py: Python<'_>) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.clear());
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

fn zip_entry_targets(
    entry_ids: Vec<u64>,
    dst_offsets: Vec<usize>,
) -> PyResult<Vec<(EntryId, usize)>> {
    if entry_ids.len() != dst_offsets.len() {
        return Err(PyValueError::new_err(
            "entry_ids and dst_offsets must have the same length",
        ));
    }
    Ok(entry_ids
        .into_iter()
        .zip(dst_offsets)
        .map(|(w, off)| (EntryId(w), off))
        .collect())
}

fn validate_state_batch(
    entry_bytes: usize,
    num_items: usize,
    ptr: usize,
    nbytes: usize,
    op: &str,
) -> PyResult<()> {
    let expected = num_items
        .checked_mul(entry_bytes)
        .ok_or_else(|| PyValueError::new_err("batch byte length overflow"))?;
    if nbytes != expected {
        return Err(PyValueError::new_err(format!(
            "{op} nbytes ({nbytes}) != len(item_ids) * entry_bytes ({expected})"
        )));
    }
    validate_host_ptr_range(ptr, nbytes)
}
