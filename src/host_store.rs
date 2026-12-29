//! PyO3 bindings for `HostStore` and `HostStateMap`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use piper_loader_core::{
    DEFAULT_CHUNK_BYTES, DEFAULT_IO_BUFFER_BYTES, DEFAULT_NUM_IO_BUFFERS, EntryBacking, EntryId,
    FileTensor, HostStateMap, HostStore, HostStoreConfig, LoaderError, PackedField,
    PackedFieldSource, StreamHandle, resolve_default_ram_budgets,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::gpu::PyGpuRuntime;
use crate::safetensors::PyFileTensor;
use crate::{slice_host, slice_host_mut, to_python_error, validate_host_pointer_range};

#[pyclass(name = "HostStore")]
#[derive(Clone)]
pub(crate) struct PyHostStore {
    pub(crate) inner: Arc<HostStore>,
}

impl PyHostStore {
    fn run_gpu_transfer<R: Send>(
        &self,
        py: Python<'_>,
        cancel: Option<&PyCancelFlag>,
        operation: impl FnOnce(&HostStore, Option<&AtomicBool>, &AtomicBool) -> Result<R, LoaderError>
        + Send,
    ) -> PyResult<R> {
        let host = Arc::clone(&self.inner);
        let cancel_flag = cancel.map(|flag| Arc::clone(&flag.cancelled));
        let (result, sync_failed) = py.detach(move || {
            let sync_failed = AtomicBool::new(false);
            let res = operation(&host, cancel_flag.as_deref(), &sync_failed);
            (res, sync_failed.load(Ordering::Acquire))
        });
        if sync_failed {
            if let Some(flag) = cancel {
                flag.synchronize_failed.store(true, Ordering::Release);
            }
            // Tier-1 leak-over-UAF: fallback stream synchronization failed so the GPU may still
            // reference `HostStore` pinned or bounce memory.
            std::mem::forget(Arc::clone(&self.inner));
        }
        result.map_err(to_python_error)
    }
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
        let (default_pinned, default_pageable) = resolve_default_ram_budgets();
        let config = HostStoreConfig {
            max_pinned_bytes: max_pinned_bytes.unwrap_or(default_pinned),
            max_pageable_bytes: max_pageable_bytes.unwrap_or(default_pageable),
            chunk_bytes,
            num_io_buffers,
            io_buffer_bytes,
            direct_io,
        };
        let inner = HostStore::new(runtime.inner.clone(), config).map_err(to_python_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn register_file_tensor(&self, file_tensor: &PyFileTensor) -> PyResult<u64> {
        let nbytes = usize::try_from(file_tensor.inner.nbytes)
            .map_err(|_| PyValueError::new_err("file tensor nbytes exceeds addressable memory"))?;
        match file_tensor.inner.segments.as_ref() {
            [] => Err(PyValueError::new_err("empty FileTensor segments")),
            [only] => self
                .inner
                .register_entry(EntryBacking::File {
                    fingerprint: Arc::clone(&only.fingerprint),
                    layout: only.layout.clone(),
                    nbytes,
                })
                .map(|id| id.0)
                .map_err(to_python_error),
            segments => {
                let mut fields = Vec::with_capacity(segments.len());
                push_tensor_segments(&mut fields, 0, nbytes, &file_tensor.inner)?;
                self.inner
                    .register_entry(EntryBacking::PackedRecord {
                        record_stride_bytes: nbytes,
                        fields,
                    })
                    .map(|id| id.0)
                    .map_err(to_python_error)
            }
        }
    }

    fn register_cpu_pointer(
        &self,
        py: Python<'_>,
        pointer: usize,
        size_bytes: usize,
    ) -> PyResult<u64> {
        validate_host_pointer_range(pointer, size_bytes)?;
        let host = self.inner.clone();
        py.detach(move || {
            // SAFETY: `validate_host_pointer_range` checked non-null, non-wrapping, and `<= isize::MAX`;
            // Python caller passes `data_ptr()` and `nbytes` of a live contiguous CPU tensor.
            let data = unsafe { slice_host(pointer, size_bytes) }.to_vec();
            host.register_entry(EntryBacking::Memory(Arc::new(data)))
                .map(|id| id.0)
        })
        .map_err(to_python_error)
    }

    fn register_packed_record(
        &self,
        record_stride_bytes: usize,
        file_fields: Vec<(usize, PyRef<'_, PyFileTensor>)>,
        memory_fields: Vec<(usize, Vec<u8>)>,
    ) -> PyResult<u64> {
        let mut fields = Vec::with_capacity(file_fields.len() + memory_fields.len());
        for (record_offset, file_tensor) in file_fields {
            let nbytes = usize::try_from(file_tensor.inner.nbytes).map_err(|_| {
                PyValueError::new_err("packed field nbytes exceeds addressable memory")
            })?;
            let end = record_offset
                .checked_add(nbytes)
                .ok_or_else(|| PyValueError::new_err("packed field exceeds record_stride_bytes"))?;
            push_tensor_segments(&mut fields, record_offset, end, &file_tensor.inner)?;
        }
        for (record_offset, data) in memory_fields {
            let nbytes = data.len();
            fields.push(PackedField {
                record_offset,
                nbytes,
                source: PackedFieldSource::Memory(Arc::new(data)),
            });
        }
        self.inner
            .register_entry(EntryBacking::PackedRecord {
                record_stride_bytes,
                fields,
            })
            .map(|id| id.0)
            .map_err(to_python_error)
    }

    fn unregister_entry(&self, py: Python<'_>, entry_id: u64) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.unregister_entry(EntryId(entry_id)))
            .map_err(to_python_error)
    }

    #[pyo3(signature = (entry_ids, destination_gpu_pointers, stream, device_id = None, cancel = None))]
    fn transfer_batch_to_gpu(
        &self,
        py: Python<'_>,
        entry_ids: Vec<u64>,
        destination_gpu_pointers: Vec<usize>,
        stream: usize,
        device_id: Option<i32>,
        cancel: Option<&PyCancelFlag>,
    ) -> PyResult<u64> {
        let ids: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        self.run_gpu_transfer(py, cancel, move |host, cancel_flag, sync_failed| {
            // SAFETY: Python caller passes live destination GPU allocations of sufficient size
            // for each entry in `ids` and a valid stream handle belonging to `device_id`.
            unsafe {
                host.transfer_batch_to_gpu_with_cancel(
                    &ids,
                    &destination_gpu_pointers,
                    StreamHandle(stream),
                    device_id,
                    cancel_flag,
                    Some(sync_failed),
                )
            }
        })
    }

    #[pyo3(signature = (entry_ids, destination_gpu_pointers, stream, device_id = None))]
    fn try_transfer_pinned_batch_to_gpu(
        &self,
        py: Python<'_>,
        entry_ids: Vec<u64>,
        destination_gpu_pointers: Vec<usize>,
        stream: usize,
        device_id: Option<i32>,
    ) -> PyResult<Option<u64>> {
        let ids: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        self.run_gpu_transfer(py, None, move |host, _, sync_failed| {
            // SAFETY: Python caller passes live destination GPU allocations of sufficient size
            // for each entry in `ids` and a valid stream handle belonging to `device_id`.
            unsafe {
                host.try_transfer_pinned_batch_to_gpu(
                    &ids,
                    &destination_gpu_pointers,
                    StreamHandle(stream),
                    device_id,
                    Some(sync_failed),
                )
            }
        })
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

    fn get_entry_bytes(&self, entry_id: u64) -> PyResult<usize> {
        self.inner
            .get_entry_bytes(EntryId(entry_id))
            .map_err(to_python_error)
    }

    fn read_cpu_region(
        &self,
        py: Python<'_>,
        entry_ids: Vec<u64>,
        destination_offsets: Vec<usize>,
        destination_pointer: usize,
        destination_bytes: usize,
    ) -> PyResult<()> {
        let targets = build_entry_targets(entry_ids, destination_offsets)?;
        validate_host_pointer_range(destination_pointer, destination_bytes)?;
        let host = self.inner.clone();
        py.detach(move || {
            // SAFETY: Caller passes a valid, initialized, exclusively writable contiguous
            // CPU buffer of `destination_bytes <= isize::MAX` kept alive across this synchronous
            // call, and `read_cpu_region` validates every target bound and disjointness.
            let destination = unsafe { slice_host_mut(destination_pointer, destination_bytes) };
            host.read_cpu_region(destination, &targets)
        })
        .map_err(to_python_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (entry_ids, destination_offsets, destination_gpu_pointer, destination_bytes, stream, device_id = None))]
    fn transfer_region_to_gpu(
        &self,
        py: Python<'_>,
        entry_ids: Vec<u64>,
        destination_offsets: Vec<usize>,
        destination_gpu_pointer: usize,
        destination_bytes: usize,
        stream: usize,
        device_id: Option<i32>,
    ) -> PyResult<u64> {
        let targets = build_entry_targets(entry_ids, destination_offsets)?;
        let host = self.inner.clone();
        // SAFETY: Python caller passes a live contiguous destination GPU region
        // `[destination_gpu_pointer, destination_gpu_pointer + destination_bytes)` and a valid
        // stream handle on `device_id`; `transfer_region_to_gpu` validates bounds and disjointness.
        py.detach(move || unsafe {
            host.transfer_region_to_gpu(
                destination_gpu_pointer,
                destination_bytes,
                &targets,
                StreamHandle(stream),
                device_id,
            )
        })
        .map_err(to_python_error)
    }

    #[pyo3(signature = (ticket, device_id = None))]
    fn synchronize_ticket(
        &self,
        py: Python<'_>,
        ticket: u64,
        device_id: Option<i32>,
    ) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.synchronize_ticket(ticket, device_id))
            .map_err(to_python_error)
    }

    fn set_budgets(
        &self,
        py: Python<'_>,
        max_pinned_bytes: usize,
        max_pageable_bytes: usize,
    ) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.set_budgets(max_pinned_bytes, max_pageable_bytes))
            .map_err(to_python_error)
    }

    fn clear_idle(&self, py: Python<'_>) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.clear_idle())
            .map_err(to_python_error)
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = self.inner.stats();
        let dict = PyDict::new(py);
        dict.set_item("pinned_used_bytes", stats.pinned_used_bytes)?;
        dict.set_item("pinned_reserved_bytes", stats.pinned_reserved_bytes)?;
        dict.set_item("pageable_used_bytes", stats.pageable_used_bytes)?;
        dict.set_item("pageable_reserved_bytes", stats.pageable_reserved_bytes)?;
        dict.set_item("state_used_bytes", stats.state_used_bytes)?;
        dict.set_item("io_buffer_reserved_bytes", stats.io_buffer_reserved_bytes)?;
        dict.set_item("max_pinned_bytes", stats.max_pinned_bytes)?;
        dict.set_item("max_pageable_bytes", stats.max_pageable_bytes)?;
        dict.set_item("num_pinned_entries", stats.num_pinned_entries)?;
        dict.set_item("num_pageable_entries", stats.num_pageable_entries)?;
        dict.set_item("num_state_entries", stats.num_state_entries)?;
        dict.set_item("pinned_hits", stats.pinned_hits)?;
        dict.set_item("pageable_hits", stats.pageable_hits)?;
        dict.set_item("disk_reads", stats.disk_reads)?;
        dict.set_item("promotions", stats.promotions)?;
        dict.set_item("demotions", stats.demotions)?;
        Ok(dict)
    }
}

// --- CancelFlag (cooperative cancellation & sync-failure signal) ------------

/// Cooperative cancellation signal passed to `HostStore.transfer_batch_to_gpu()`.
#[pyclass(name = "CancelFlag")]
pub(crate) struct PyCancelFlag {
    cancelled: Arc<AtomicBool>,
    synchronize_failed: AtomicBool,
}

#[pymethods]
impl PyCancelFlag {
    #[new]
    fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            synchronize_failed: AtomicBool::new(false),
        }
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[getter]
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    #[getter]
    fn synchronize_failed(&self) -> bool {
        self.synchronize_failed.load(Ordering::Acquire)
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
            .map_err(to_python_error)?;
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

    fn collect_live_ids(&self) -> Vec<usize> {
        self.inner.live_ids()
    }

    fn set_pinned_reservation(&self, py: Python<'_>, num_entries: usize) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.set_pinned_reservation(num_entries));
    }

    #[pyo3(signature = (ids, pointer, source_bytes, cooled = false))]
    fn put_batch_pointer(
        &self,
        py: Python<'_>,
        ids: Vec<usize>,
        pointer: usize,
        source_bytes: usize,
        cooled: bool,
    ) -> PyResult<Vec<usize>> {
        let entry_bytes = self.inner.entry_bytes();
        validate_state_batch(
            entry_bytes,
            ids.len(),
            pointer,
            source_bytes,
            "put_batch_pointer",
        )?;
        let map = Arc::clone(&self.inner);
        py.detach(move || -> Result<Vec<usize>, LoaderError> {
            // SAFETY: `validate_state_batch` verified bounds; caller keeps CPU buffer alive.
            let buffer = unsafe { slice_host(pointer, source_bytes) };
            map.put_batch(&ids, buffer, cooled)
        })
        .map_err(to_python_error)
    }

    fn read_batch_pointer(
        &self,
        py: Python<'_>,
        ids: Vec<usize>,
        destination_pointer: usize,
        destination_bytes: usize,
    ) -> PyResult<Vec<bool>> {
        let entry_bytes = self.inner.entry_bytes();
        validate_state_batch(
            entry_bytes,
            ids.len(),
            destination_pointer,
            destination_bytes,
            "read_batch_pointer",
        )?;
        let map = Arc::clone(&self.inner);
        py.detach(move || -> Result<Vec<bool>, LoaderError> {
            // SAFETY: `validate_state_batch` verified bounds; caller keeps CPU buffer alive.
            let buffer = unsafe { slice_host_mut(destination_pointer, destination_bytes) };
            map.read_batch_into(&ids, buffer)
        })
        .map_err(to_python_error)
    }

    fn delete(&self, py: Python<'_>, ids: Vec<usize>) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.delete(&ids));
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

fn push_tensor_segments(
    fields: &mut Vec<PackedField>,
    start_offset: usize,
    limit_offset: usize,
    tensor: &FileTensor,
) -> PyResult<()> {
    let mut cursor = start_offset;
    for segment in tensor.segments.iter() {
        let segment_bytes = usize::try_from(segment.nbytes)
            .map_err(|_| PyValueError::new_err("file tensor nbytes exceeds addressable memory"))?;
        let next = cursor
            .checked_add(segment_bytes)
            .ok_or_else(|| PyValueError::new_err("packed segment offset overflowed"))?;
        if next > limit_offset {
            return Err(PyValueError::new_err("packed segment exceeds field nbytes"));
        }
        fields.push(PackedField {
            record_offset: cursor,
            nbytes: segment_bytes,
            source: PackedFieldSource::File {
                fingerprint: Arc::clone(&segment.fingerprint),
                layout: segment.layout.clone(),
                nbytes: segment_bytes,
            },
        });
        cursor = next;
    }
    Ok(())
}

fn build_entry_targets(
    entry_ids: Vec<u64>,
    destination_offsets: Vec<usize>,
) -> PyResult<Vec<(EntryId, usize)>> {
    if entry_ids.len() != destination_offsets.len() {
        return Err(PyValueError::new_err(
            "entry_ids and destination_offsets must have the same length",
        ));
    }
    Ok(entry_ids
        .into_iter()
        .zip(destination_offsets)
        .map(|(entry_id, offset)| (EntryId(entry_id), offset))
        .collect())
}

fn validate_state_batch(
    entry_bytes: usize,
    num_entries: usize,
    pointer: usize,
    size_bytes: usize,
    operation: &str,
) -> PyResult<()> {
    let expected = num_entries
        .checked_mul(entry_bytes)
        .ok_or_else(|| PyValueError::new_err("batch byte length overflow"))?;
    if size_bytes != expected {
        return Err(PyValueError::new_err(format!(
            "{operation} size_bytes ({size_bytes}) != len(ids) * entry_bytes ({expected})"
        )));
    }
    validate_host_pointer_range(pointer, size_bytes)
}
