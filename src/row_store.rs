//! PyO3 bindings for `RowStore`.

use std::sync::Arc;

use piper_loader_core::{FileTensor, RowStore, RowStoreConfig};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::safetensors::PyFileTensor;
use crate::{host_slice_mut, to_py_err, validate_host_ptr_range};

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
                    .map(|sl| sl.borrow(py).inner.clone())
                    .collect()
            })
            .collect();
        let cfg = RowStoreConfig {
            direct_io,
            max_cache_bytes,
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
        dst_bytes: usize,
        field_dst_offsets: Vec<usize>,
    ) -> PyResult<()> {
        validate_host_ptr_range(dst_ptr, dst_bytes)?;
        let indices = copy_indices_from_ptr(indices_ptr, num_indices)?;
        let store = self.inner.clone();
        py.detach(move || {
            // SAFETY: `validate_host_ptr_range` checked non-null, non-wrapping, `<= isize::MAX`;
            // caller keeps the initialized contiguous CPU buffer alive across this call.
            let dst = unsafe { host_slice_mut(dst_ptr, dst_bytes) };
            store.gather_packed_i64(table_id, &indices, dst, &field_dst_offsets)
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
        d.set_item("is_closed", st.is_closed)?;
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
