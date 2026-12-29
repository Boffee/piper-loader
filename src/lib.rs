//! PyO3 Python extension module (`piper_loader._core`) exposing the Rust core
//! (`piper-loader-core`) with GIL-released I/O and RAII teardown guards.

mod gpu;
mod guards;
mod host_store;
mod mailbox;
mod row_store;
mod safetensors;

use piper_loader_core::{
    LoaderError, resolve_default_ram_budgets as core_resolve_default_ram_budgets,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::gpu::{PyGpuRuntime, PyMappedHostBuffer};
use crate::guards::{PyDeviceSynchronizeGuard, PyEntryGuard};
use crate::host_store::{PyHostPrefetch, PyHostStateMap, PyHostStore};
use crate::mailbox::PyMailboxStager;
use crate::row_store::PyRowStore;
use crate::safetensors::{PyFileTensor, PyFileTensorIdentity, PySafetensorsIndex};

create_exception!(piper_loader._core, CheckpointError, PyRuntimeError);

pub(crate) fn to_python_error(error: LoaderError) -> PyErr {
    match error {
        LoaderError::Io(io_error) => PyErr::from(io_error),
        LoaderError::InvalidArgument(message) => PyValueError::new_err(message),
        LoaderError::Checkpoint(message) => CheckpointError::new_err(message),
        LoaderError::Gpu(message)
        | LoaderError::State(message)
        | LoaderError::Capacity(message) => PyRuntimeError::new_err(message),
    }
}

/// Run `callback` with the GIL detached when the Python runtime is attached (e.g. normal
/// `Drop`), falling back to running `callback` inline during late `Py_FinalizeEx` teardown.
pub(crate) fn run_detached_if_attached<R: Send>(callback: impl FnOnce() -> R + Send) -> R {
    let mut slot = Some(callback);
    Python::try_attach(|py| {
        let task = slot.take().expect("closure invoked once");
        py.detach(task)
    })
    .unwrap_or_else(|| (slot.take().expect("closure invoked once"))())
}

pub(crate) fn validate_host_pointer_range(pointer: usize, size_bytes: usize) -> PyResult<()> {
    if size_bytes > isize::MAX as usize {
        return Err(PyValueError::new_err("size_bytes exceeds isize::MAX"));
    }
    if size_bytes > 0 && (pointer == 0 || pointer.checked_add(size_bytes).is_none()) {
        return Err(PyValueError::new_err(
            "pointer must be non-null and non-wrapping",
        ));
    }
    Ok(())
}

/// Construct a shared byte slice from a validated non-null, non-wrapping raw host pointer.
///
/// # Safety
/// If `size_bytes > 0`, `pointer` must point to a valid, initialized, readable contiguous host
/// buffer of `size_bytes <= isize::MAX` bytes for lifetime `'a`.
pub(crate) unsafe fn slice_host<'a>(pointer: usize, size_bytes: usize) -> &'a [u8] {
    if size_bytes == 0 {
        &[]
    } else {
        // SAFETY: Preconditions guaranteed by caller.
        unsafe { std::slice::from_raw_parts(pointer as *const u8, size_bytes) }
    }
}

/// Construct a mutable byte slice from a validated non-null, non-wrapping raw host pointer.
///
/// # Safety
/// If `size_bytes > 0`, `pointer` must point to a valid, initialized, exclusively writable
/// contiguous host buffer of `size_bytes <= isize::MAX` bytes for lifetime `'a`.
pub(crate) unsafe fn slice_host_mut<'a>(pointer: usize, size_bytes: usize) -> &'a mut [u8] {
    if size_bytes == 0 {
        &mut []
    } else {
        // SAFETY: Preconditions guaranteed by caller.
        unsafe { std::slice::from_raw_parts_mut(pointer as *mut u8, size_bytes) }
    }
}

#[pyfunction]
fn resolve_default_ram_budgets() -> (usize, usize) {
    core_resolve_default_ram_budgets()
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("CheckpointError", module.py().get_type::<CheckpointError>())?;
    module.add_function(wrap_pyfunction!(resolve_default_ram_budgets, module)?)?;
    module.add_class::<PyFileTensorIdentity>()?;
    module.add_class::<PyFileTensor>()?;
    module.add_class::<PySafetensorsIndex>()?;
    module.add_class::<PyGpuRuntime>()?;
    module.add_class::<PyMappedHostBuffer>()?;
    module.add_class::<PyDeviceSynchronizeGuard>()?;
    module.add_class::<PyHostStore>()?;
    module.add_class::<PyHostPrefetch>()?;
    module.add_class::<PyHostStateMap>()?;
    module.add_class::<PyEntryGuard>()?;
    module.add_class::<PyMailboxStager>()?;
    module.add_class::<PyRowStore>()?;
    Ok(())
}
