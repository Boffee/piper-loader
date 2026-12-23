//! PyO3 bindings for `RowStore`.

use std::sync::Arc;

use piper_loader_core::{FileTensor, RowStore, RowStoreConfig};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::safetensors::PyFileTensor;
use crate::{slice_host_mut, to_python_error, validate_host_pointer_range};

#[pyclass(name = "RowStore")]
pub(crate) struct PyRowStore {
    pub(crate) inner: Arc<RowStore>,
}

#[pymethods]
impl PyRowStore {
    #[new]
    #[pyo3(signature = (tables, direct_io = true, max_cache_bytes = 0))]
    fn new(
        py: Python<'_>,
        tables: Vec<Vec<Py<PyFileTensor>>>,
        direct_io: bool,
        max_cache_bytes: usize,
    ) -> PyResult<Self> {
        let resolved: Vec<Vec<FileTensor>> = tables
            .into_iter()
            .map(|fields| {
                fields
                    .into_iter()
                    .map(|slice| slice.borrow(py).inner.clone())
                    .collect()
            })
            .collect();
        let config = RowStoreConfig {
            direct_io,
            max_cache_bytes,
        };
        let inner = py
            .detach(move || RowStore::new(resolved, config))
            .map_err(to_python_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_packed_i64(
        &self,
        py: Python<'_>,
        table_id: usize,
        indices_pointer: usize,
        num_indices: usize,
        destination_pointer: usize,
        destination_bytes: usize,
        field_destination_offsets: Vec<usize>,
    ) -> PyResult<()> {
        validate_host_pointer_range(destination_pointer, destination_bytes)?;
        let indices = copy_indices_from_pointer(indices_pointer, num_indices)?;
        let store = self.inner.clone();
        py.detach(move || {
            // SAFETY: `validate_host_pointer_range` checked non-null, non-wrapping, `<= isize::MAX`;
            // caller keeps the initialized contiguous CPU buffer alive across this call.
            let destination = unsafe { slice_host_mut(destination_pointer, destination_bytes) };
            store.gather_packed_i64(table_id, &indices, destination, &field_destination_offsets)
        })
        .map_err(to_python_error)
    }

    fn clear_idle(&self, py: Python<'_>) -> PyResult<()> {
        let store = self.inner.clone();
        py.detach(move || store.clear_idle())
            .map_err(to_python_error)
    }

    fn close(&self, py: Python<'_>) {
        let store = self.inner.clone();
        py.detach(move || store.close());
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let store = self.inner.clone();
        let stats = py.detach(move || store.stats());
        let dict = PyDict::new(py);
        dict.set_item("num_tables", stats.num_tables)?;
        dict.set_item("num_open_files", stats.num_open_files)?;
        dict.set_item("max_cached_rows", stats.cache.max_cached_rows)?;
        dict.set_item("num_cached_rows", stats.cache.num_cached_rows)?;
        dict.set_item("cache_hits", stats.cache.hits)?;
        dict.set_item("cache_misses", stats.cache.misses)?;
        dict.set_item("cache_evictions", stats.cache.evictions)?;
        dict.set_item("disk_reads", stats.disk_reads)?;
        dict.set_item("io_operations", stats.io_operations)?;
        dict.set_item("deduplicated_rows", stats.deduplicated_rows)?;
        dict.set_item("is_closed", stats.is_closed)?;
        Ok(dict)
    }
}

fn copy_indices_from_pointer(indices_pointer: usize, num_indices: usize) -> PyResult<Vec<i64>> {
    if num_indices == 0 {
        return Ok(Vec::new());
    }
    let byte_length = num_indices
        .checked_mul(std::mem::size_of::<i64>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("indices byte size overflowed isize::MAX"))?;
    if indices_pointer == 0
        || !indices_pointer.is_multiple_of(std::mem::align_of::<i64>())
        || indices_pointer.checked_add(byte_length).is_none()
    {
        return Err(PyValueError::new_err(
            "indices_pointer must be non-null, 8-byte aligned, and non-wrapping",
        ));
    }
    // SAFETY: Caller passes a valid contiguous CPU `int64[num_indices]` tensor alive on the
    // Python stack; alignment, non-nullness, and `<= isize::MAX` bounds are verified above.
    let source = unsafe { std::slice::from_raw_parts(indices_pointer as *const i64, num_indices) };
    let mut output = Vec::new();
    output
        .try_reserve_exact(num_indices)
        .map_err(|_| PyValueError::new_err("indices buffer allocation failed"))?;
    output.extend_from_slice(source);
    Ok(output)
}
