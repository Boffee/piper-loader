//! PyO3 bindings for `SafetensorsIndex`, `FileTensor`, and `FileTensorIdentity`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use piper_loader_core::{FileTensor, SafetensorsIndex, SliceLayout};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::to_python_error;

type FileIdentityTuple = (u64, u64, u64, i128);

#[pyclass(name = "FileTensorIdentity", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct PyFileTensorIdentity {
    entries: Vec<(FileIdentityTuple, SliceLayout, u64)>,
}

#[pyclass(name = "FileTensor", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct PyFileTensor {
    pub(crate) inner: FileTensor,
}

#[pymethods]
impl PyFileTensor {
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
        self.inner.dtype.to_torch_name()
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape.clone()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.shape.len()
    }

    #[getter]
    fn num_elements(&self) -> usize {
        self.inner.numel()
    }

    /// Canonical segment-level identity for deduplicating file tensors across indices/files.
    #[getter]
    fn identity(&self) -> PyFileTensorIdentity {
        PyFileTensorIdentity {
            entries: self
                .inner
                .segments
                .iter()
                .map(|segment| {
                    (
                        (
                            segment.fingerprint.identity_high,
                            segment.fingerprint.identity_low,
                            segment.fingerprint.size_bytes,
                            segment.fingerprint.modified_nanoseconds,
                        ),
                        segment.layout.clone(),
                        segment.nbytes,
                    )
                })
                .collect(),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (parts, dim = 0))]
    fn cat(parts: Vec<PyRef<'_, PyFileTensor>>, dim: isize) -> PyResult<Self> {
        let refs: Vec<&FileTensor> = parts.iter().map(|tensor| &tensor.inner).collect();
        FileTensor::cat(&refs, dim)
            .map(|inner| Self { inner })
            .map_err(to_python_error)
    }

    #[pyo3(signature = (max_bytes = None))]
    fn read_bytes<'py>(
        &self,
        py: Python<'py>,
        max_bytes: Option<u64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let slice = self.inner.clone();
        let data = py
            .detach(move || slice.read_bytes_limited(max_bytes))
            .map_err(to_python_error)?;
        Ok(PyBytes::new(py, &data))
    }

    fn reshape(&self, shape: Vec<isize>) -> PyResult<Self> {
        self.inner
            .reshape(&shape)
            .map(|inner| Self { inner })
            .map_err(to_python_error)
    }

    fn narrow(&self, dim: isize, start: usize, length: usize) -> PyResult<Self> {
        self.inner
            .narrow(dim, start, length)
            .map(|inner| Self { inner })
            .map_err(to_python_error)
    }

    #[pyo3(signature = (sizes, dim = 0))]
    fn split(&self, sizes: Vec<usize>, dim: isize) -> PyResult<Vec<Self>> {
        self.inner
            .split(&sizes, dim)
            .map(|parts| parts.into_iter().map(|inner| Self { inner }).collect())
            .map_err(to_python_error)
    }

    fn slice_contiguous_elements(&self, offset: usize, shape: Vec<usize>) -> PyResult<Self> {
        self.inner
            .slice_contiguous_elements(offset, shape)
            .map(|inner| Self { inner })
            .map_err(to_python_error)
    }

    fn slice_strided_elements(
        &self,
        offset: usize,
        chunk: usize,
        stride: usize,
        num_chunks: usize,
        shape: Vec<usize>,
    ) -> PyResult<Self> {
        self.inner
            .slice_strided_elements(offset, chunk, stride, num_chunks, shape)
            .map(|inner| Self { inner })
            .map_err(to_python_error)
    }

    fn slice_gather_elements(
        &self,
        offsets: Vec<i64>,
        lengths: Vec<i64>,
        shape: Vec<usize>,
    ) -> PyResult<Self> {
        self.inner
            .slice_gather_elements(&offsets, &lengths, shape)
            .map(|inner| Self { inner })
            .map_err(to_python_error)
    }
}

#[pyclass(name = "SafetensorsIndex")]
pub(crate) struct PySafetensorsIndex {
    inner: Arc<SafetensorsIndex>,
}

#[pymethods]
impl PySafetensorsIndex {
    #[staticmethod]
    #[pyo3(signature = (path, allow_external_symlinks = true))]
    fn open(py: Python<'_>, path: &str, allow_external_symlinks: bool) -> PyResult<Self> {
        let owned_path = path.to_owned();
        let inner = py
            .detach(move || SafetensorsIndex::open(owned_path, allow_external_symlinks))
            .map_err(to_python_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn collect_keys(&self) -> Vec<String> {
        self.inner.keys().map(str::to_owned).collect()
    }

    #[getter]
    fn metadata(&self) -> BTreeMap<String, String> {
        self.inner.metadata().clone()
    }

    #[getter]
    fn shard_metadata(&self) -> Vec<(PathBuf, BTreeMap<String, String>)> {
        self.inner
            .files()
            .iter()
            .zip(self.inner.shard_metadata())
            .map(|(fingerprint, metadata)| (fingerprint.path.clone(), metadata.clone()))
            .collect()
    }

    fn get(&self, name: &str) -> Option<PyFileTensor> {
        self.inner
            .get(name)
            .cloned()
            .map(|inner| PyFileTensor { inner })
    }
}
