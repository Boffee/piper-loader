//! PyO3 Python extension module (`piper_loader._core`) exposing the Rust core
//! (`piper-loader-core`) with GIL-released I/O and RAII teardown guards.

mod gpu;
mod guards;
mod host_store;
mod mailbox;
mod row_store;
mod safetensors;

use piper_loader_core::{LoaderError, default_ram_budgets as core_default_ram_budgets};
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::gpu::{PyGpuRuntime, PyMappedHostBuffer};
use crate::guards::{PyDeviceSyncGuard, PyEntryGuard};
use crate::host_store::{PyHostStateMap, PyHostStore};
use crate::mailbox::PyMailboxStager;
use crate::row_store::PyRowStore;
use crate::safetensors::{PyFileTensor, PyFileTensorIdentity, PySafetensorsIndex};

create_exception!(piper_loader._core, CheckpointError, PyRuntimeError);

pub(crate) fn to_py_err(err: LoaderError) -> PyErr {
    match err {
        LoaderError::Io(e) => PyErr::from(e),
        LoaderError::InvalidArgument(msg) => PyValueError::new_err(msg),
        LoaderError::Checkpoint(msg) => CheckpointError::new_err(msg),
        LoaderError::Gpu(msg) | LoaderError::State(msg) | LoaderError::Capacity(msg) => {
            PyRuntimeError::new_err(msg)
        }
    }
}

/// Run `f` with the GIL detached when the Python runtime is attached (e.g. normal
/// `Drop`), falling back to running `f` inline during late `Py_FinalizeEx` teardown.
pub(crate) fn run_detached_if_attached<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let mut slot = Some(f);
    Python::try_attach(|py| {
        let func = slot.take().expect("closure invoked once");
        py.detach(func)
    })
    .unwrap_or_else(|| (slot.take().expect("closure invoked once"))())
}

pub(crate) fn validate_host_ptr_range(ptr: usize, size_bytes: usize) -> PyResult<()> {
    if size_bytes > isize::MAX as usize {
        return Err(PyValueError::new_err("size_bytes exceeds isize::MAX"));
    }
    if size_bytes > 0 && (ptr == 0 || ptr.checked_add(size_bytes).is_none()) {
        return Err(PyValueError::new_err(
            "pointer must be non-null and non-wrapping",
        ));
    }
    Ok(())
}

/// Construct a shared byte slice from a validated non-null, non-wrapping raw host pointer.
///
/// # Safety
/// If `size_bytes > 0`, `ptr` must point to a valid, initialized, readable contiguous host buffer
/// of `size_bytes <= isize::MAX` bytes for lifetime `'a`.
pub(crate) unsafe fn host_slice_ref<'a>(ptr: usize, size_bytes: usize) -> &'a [u8] {
    if size_bytes == 0 {
        &[]
    } else {
        // SAFETY: Preconditions guaranteed by caller.
        unsafe { std::slice::from_raw_parts(ptr as *const u8, size_bytes) }
    }
}

/// Construct a mutable byte slice from a validated non-null, non-wrapping raw host pointer.
///
/// # Safety
/// If `size_bytes > 0`, `ptr` must point to a valid, initialized, exclusively writable contiguous
/// host buffer of `size_bytes <= isize::MAX` bytes for lifetime `'a`.
pub(crate) unsafe fn host_slice_mut<'a>(ptr: usize, size_bytes: usize) -> &'a mut [u8] {
    if size_bytes == 0 {
        &mut []
    } else {
        // SAFETY: Preconditions guaranteed by caller.
        unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, size_bytes) }
    }
}

#[pyfunction]
fn default_ram_budgets() -> (usize, usize) {
    core_default_ram_budgets()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CheckpointError", m.py().get_type::<CheckpointError>())?;
    m.add_function(wrap_pyfunction!(default_ram_budgets, m)?)?;
    m.add_class::<PyFileTensorIdentity>()?;
    m.add_class::<PyFileTensor>()?;
    m.add_class::<PySafetensorsIndex>()?;
    m.add_class::<PyGpuRuntime>()?;
    m.add_class::<PyMappedHostBuffer>()?;
    m.add_class::<PyDeviceSyncGuard>()?;
    m.add_class::<PyHostStore>()?;
    m.add_class::<PyHostStateMap>()?;
    m.add_class::<PyEntryGuard>()?;
    m.add_class::<PyMailboxStager>()?;
    m.add_class::<PyRowStore>()?;
    Ok(())
}
