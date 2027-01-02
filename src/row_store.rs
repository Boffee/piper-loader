//! PyO3 bindings for `RowStore`.

use std::sync::Arc;

use piper_loader_core::{FileTensor, RowStore, RowStoreConfig};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::safetensors::PyFileTensor;
use crate::{to_python_error, validate_host_pointer_range};

#[pyclass(name = "RowStore", frozen)]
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
                    .map(|tensor| tensor.get().inner.clone())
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
        validate_i64_indices_disjoint(
            indices_pointer,
            num_indices,
            destination_pointer,
            destination_bytes,
        )?;
        let store = Arc::clone(&self.inner);
        py.detach(move || {
            let indices = if num_indices == 0 {
                &[]
            } else {
                // SAFETY: Non-null, 8-byte alignment, `<= isize::MAX` bounds, and strict
                // non-overlap with `destination` are verified above; caller keeps the contiguous
                // CPU `int64` tensor alive on the Python stack across this synchronous call.
                unsafe { std::slice::from_raw_parts(indices_pointer as *const i64, num_indices) }
            };
            // SAFETY: `validate_host_pointer_range` and `validate_i64_indices_disjoint` checked
            // non-null (when `destination_bytes > 0`), non-wrapping, `<= isize::MAX`, and strict
            // non-overlap with `indices`; caller keeps the exclusively writable contiguous CPU
            // buffer alive across this synchronous call, and `gather_packed_i64_raw` validates
            // table/index/offset/disjointness invariants before touching destination memory.
            unsafe {
                store.gather_packed_i64_raw(
                    table_id,
                    indices,
                    destination_pointer as *mut u8,
                    destination_bytes,
                    &field_destination_offsets,
                )
            }
        })
        .map_err(to_python_error)
    }

    fn clear_idle(&self, py: Python<'_>) -> PyResult<()> {
        let store = Arc::clone(&self.inner);
        py.detach(move || store.clear_idle())
            .map_err(to_python_error)
    }

    fn close(&self, py: Python<'_>) {
        let store = Arc::clone(&self.inner);
        py.detach(move || store.close());
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let stats = self.inner.stats();
        PyTuple::new(
            py,
            [
                stats.num_tables as u64,
                stats.num_open_files as u64,
                stats.cache.max_cached_rows as u64,
                stats.cache.num_cached_rows as u64,
                stats.cache.hits,
                stats.cache.misses,
                stats.cache.evictions,
                stats.disk_reads,
                stats.io_operations,
                stats.deduplicated_rows,
            ],
        )
    }
}

fn validate_i64_indices_disjoint(
    indices_pointer: usize,
    num_indices: usize,
    destination_pointer: usize,
    destination_bytes: usize,
) -> PyResult<()> {
    if num_indices == 0 {
        return Ok(());
    }
    let indices_bytes = num_indices
        .checked_mul(std::mem::size_of::<i64>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("indices byte size overflowed isize::MAX"))?;
    let Some(indices_end) = indices_pointer.checked_add(indices_bytes) else {
        return Err(PyValueError::new_err(
            "indices_pointer must be non-null, 8-byte aligned, and non-wrapping",
        ));
    };
    if indices_pointer == 0 || !indices_pointer.is_multiple_of(std::mem::align_of::<i64>()) {
        return Err(PyValueError::new_err(
            "indices_pointer must be non-null, 8-byte aligned, and non-wrapping",
        ));
    }
    if destination_bytes > 0 {
        let destination_end = destination_pointer + destination_bytes;
        if indices_pointer < destination_end && destination_pointer < indices_end {
            return Err(PyValueError::new_err(
                "indices and destination buffers must not overlap",
            ));
        }
    }
    Ok(())
}
