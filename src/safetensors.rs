//! PyO3 bindings for `SafetensorsIndex`, `FileTensor`, and `FileTensorIdentity`.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;

use piper_loader_core::{FileSegment, FileTensor, SafetensorsIndex};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::{to_python_error, validate_host_pointer_range};

/// Zero-copy OS-identity key for `FileTensor` deduplication and tied-weight equivalence.
///
/// Compares OS file identity `(identity_high, identity_low, size_bytes, modified_nanoseconds)`
/// plus `(layout, nbytes)` per segment while ignoring filesystem path spellings/symlinks.
#[pyclass(name = "FileTensorIdentity", frozen, eq, hash)]
#[derive(Clone)]
pub(crate) struct PyFileTensorIdentity {
    segments: Arc<[FileSegment]>,
}

impl PartialEq for PyFileTensorIdentity {
    fn eq(&self, other: &Self) -> bool {
        if Arc::ptr_eq(&self.segments, &other.segments) {
            return true;
        }
        self.segments.len() == other.segments.len()
            && self
                .segments
                .iter()
                .zip(other.segments.iter())
                .all(|(lhs, rhs)| {
                    lhs.fingerprint.identity_high == rhs.fingerprint.identity_high
                        && lhs.fingerprint.identity_low == rhs.fingerprint.identity_low
                        && lhs.fingerprint.size_bytes == rhs.fingerprint.size_bytes
                        && lhs.fingerprint.modified_nanoseconds
                            == rhs.fingerprint.modified_nanoseconds
                        && lhs.nbytes == rhs.nbytes
                        && lhs.layout == rhs.layout
                })
    }
}

impl Eq for PyFileTensorIdentity {}

impl Hash for PyFileTensorIdentity {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.segments.len().hash(state);
        for segment in self.segments.iter() {
            segment.fingerprint.identity_high.hash(state);
            segment.fingerprint.identity_low.hash(state);
            segment.fingerprint.size_bytes.hash(state);
            segment.fingerprint.modified_nanoseconds.hash(state);
            segment.layout.hash(state);
            segment.nbytes.hash(state);
        }
    }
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

    fn numel(&self) -> usize {
        self.inner.numel()
    }

    /// Canonical segment-level OS identity for tied-weight/meta-cache equivalence.
    #[getter]
    fn identity(&self) -> PyFileTensorIdentity {
        PyFileTensorIdentity {
            segments: Arc::clone(&self.inner.segments),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (tensors, dim = 0))]
    fn cat(tensors: Vec<PyRef<'_, PyFileTensor>>, dim: isize) -> PyResult<Self> {
        let refs: Vec<&FileTensor> = tensors.iter().map(|tensor| &tensor.inner).collect();
        FileTensor::cat(&refs, dim)
            .map(|inner| Self { inner })
            .map_err(to_python_error)
    }

    #[staticmethod]
    #[pyo3(signature = (tensors, dim = 0))]
    fn stack(tensors: Vec<PyRef<'_, PyFileTensor>>, dim: isize) -> PyResult<Self> {
        let refs: Vec<&FileTensor> = tensors.iter().map(|tensor| &tensor.inner).collect();
        FileTensor::stack(&refs, dim)
            .map(|inner| Self { inner })
            .map_err(to_python_error)
    }

    #[pyo3(signature = (max_bytes = None))]
    fn read_bytes<'py>(
        &self,
        py: Python<'py>,
        max_bytes: Option<u64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let tensor = self.inner.clone();
        let data = py
            .detach(move || tensor.read_bytes_limited(max_bytes))
            .map_err(to_python_error)?;
        Ok(PyBytes::new(py, &data))
    }

    #[pyo3(signature = (pointer, size_bytes, max_bytes = None))]
    fn read_into_pointer(
        &self,
        py: Python<'_>,
        pointer: usize,
        size_bytes: usize,
        max_bytes: Option<u64>,
    ) -> PyResult<()> {
        validate_host_pointer_range(pointer, size_bytes)?;
        let tensor = self.inner.clone();
        py.detach(move || {
            // SAFETY: `validate_host_pointer_range` checked non-null (when `size_bytes > 0`),
            // non-wrapping, and `<= isize::MAX`; caller keeps the exclusively writable contiguous
            // CPU buffer alive across this synchronous call, and `read_into_raw` validates
            // `max_bytes` and exact length before zero-initializing and writing to memory.
            unsafe { tensor.read_into_raw(pointer as *mut u8, size_bytes, max_bytes) }
        })
        .map_err(to_python_error)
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

    #[pyo3(signature = (dim = 0))]
    fn unbind(&self, dim: isize) -> PyResult<Vec<Self>> {
        self.inner
            .unbind(dim)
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
        run: usize,
        stride: usize,
        num_runs: usize,
        shape: Vec<usize>,
    ) -> PyResult<Self> {
        self.inner
            .slice_strided_elements(offset, run, stride, num_runs, shape)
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

#[pyclass(name = "SafetensorsIndex", frozen)]
pub(crate) struct PySafetensorsIndex {
    inner: SafetensorsIndex,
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
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn keys(&self) -> Vec<String> {
        self.inner.keys().map(str::to_owned).collect()
    }

    fn collect_entries(&self) -> Vec<(String, PyFileTensor)> {
        self.inner
            .iter()
            .map(|(name, tensor)| {
                (
                    name.to_owned(),
                    PyFileTensor {
                        inner: tensor.clone(),
                    },
                )
            })
            .collect()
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
