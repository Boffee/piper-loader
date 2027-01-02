//! Rust RAII teardown guard (`DeviceSynchronizeGuard`) providing leak-over-UAF
//! safety for unclosed Python facades without `__del__` hooks.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;
use piper_loader_core::{GpuRuntime, LoaderError};
use pyo3::prelude::*;

use crate::gpu::PyGpuRuntime;
use crate::{drop_python_objects_if_attached, run_detached_if_attached, to_python_error};

/// RAII teardown guard that synchronizes all participating devices before
/// releasing retained buffers and control tensors, leaking them instead of
/// risking GPU use-after-free if synchronization fails during `Drop`.
#[pyclass(name = "DeviceSynchronizeGuard", frozen)]
pub(crate) struct PyDeviceSynchronizeGuard {
    runtime: Arc<dyn GpuRuntime>,
    device_ids: Vec<i32>,
    keep_alive: Mutex<Vec<Py<PyAny>>>,
    closed: AtomicBool,
}

impl PyDeviceSynchronizeGuard {
    fn synchronize_all_devices(
        runtime: &dyn GpuRuntime,
        device_ids: &[i32],
    ) -> Result<(), LoaderError> {
        let mut first_error: Option<LoaderError> = None;
        for &device_id in device_ids {
            if let Err(error) = runtime.synchronize_device(device_id)
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn take_keep_alive(&self) -> Vec<Py<PyAny>> {
        std::mem::take(&mut *self.keep_alive.lock())
    }
}

impl Drop for PyDeviceSynchronizeGuard {
    fn drop(&mut self) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let runtime = Arc::clone(&self.runtime);
        let device_ids = std::mem::take(&mut self.device_ids);
        let result = run_detached_if_attached(move || {
            Self::synchronize_all_devices(runtime.as_ref(), &device_ids)
        });
        let objects = self.take_keep_alive();
        if result.is_ok() {
            drop_python_objects_if_attached(objects);
        } else {
            // Tier-1 leak-over-UAF: GPU quiescence could not be established on Drop,
            // so retain backing buffers and mailbox control tensors alive rather than
            // letting MappedHostBuffer::drop or PyTorch recycle active GPU memory.
            std::mem::forget(objects);
        }
    }
}

#[pymethods]
impl PyDeviceSynchronizeGuard {
    #[new]
    fn new(runtime: &PyGpuRuntime, device_ids: Vec<i32>, keep_alive: Vec<Py<PyAny>>) -> Self {
        Self {
            runtime: Arc::clone(&runtime.inner),
            device_ids,
            keep_alive: Mutex::new(keep_alive),
            closed: AtomicBool::new(false),
        }
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        let runtime = Arc::clone(&self.runtime);
        let device_ids = self.device_ids.clone();
        py.detach(move || Self::synchronize_all_devices(runtime.as_ref(), &device_ids))
            .map_err(to_python_error)?;
        self.closed.store(true, Ordering::Release);
        drop(self.take_keep_alive());
        Ok(())
    }
}
