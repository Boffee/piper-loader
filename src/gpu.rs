//! PyO3 bindings for `GpuRuntime` and `MappedHostBuffer`.

use std::sync::Arc;

use piper_loader_core::{
    DynamicGpuRuntime, FakeGpuRuntime, GpuBackendKind, GpuRuntime, MappedHostBuffer, StreamHandle,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::to_python_error;

#[pyclass(name = "GpuRuntime", frozen)]
#[derive(Clone)]
pub(crate) struct PyGpuRuntime {
    pub(crate) inner: Arc<dyn GpuRuntime>,
    fake: Option<Arc<FakeGpuRuntime>>,
}

impl PyGpuRuntime {
    fn require_fake(&self) -> PyResult<&Arc<FakeGpuRuntime>> {
        self.fake
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("not a FakeGpuRuntime"))
    }
}

#[pymethods]
impl PyGpuRuntime {
    #[staticmethod]
    fn create_auto() -> PyResult<Self> {
        let runtime = DynamicGpuRuntime::create_auto().map_err(to_python_error)?;
        Ok(Self {
            inner: Arc::new(runtime),
            fake: None,
        })
    }

    #[staticmethod]
    fn create_cuda() -> PyResult<Self> {
        let runtime = DynamicGpuRuntime::create_cuda().map_err(to_python_error)?;
        Ok(Self {
            inner: Arc::new(runtime),
            fake: None,
        })
    }

    #[staticmethod]
    fn create_hip() -> PyResult<Self> {
        let runtime = DynamicGpuRuntime::create_hip().map_err(to_python_error)?;
        Ok(Self {
            inner: Arc::new(runtime),
            fake: None,
        })
    }

    #[staticmethod]
    fn create_fake() -> Self {
        let fake_runtime = Arc::new(FakeGpuRuntime::new());
        Self {
            inner: fake_runtime.clone(),
            fake: Some(fake_runtime),
        }
    }

    #[getter]
    fn backend(&self) -> &'static str {
        match self.inner.backend() {
            GpuBackendKind::Cuda => "cuda",
            GpuBackendKind::Hip => "hip",
            GpuBackendKind::Fake => "fake",
        }
    }

    fn is_stream_capturing(&self, stream: usize) -> PyResult<bool> {
        self.inner
            .is_stream_capturing(StreamHandle(stream))
            .map_err(to_python_error)
    }

    fn is_stream_complete(&self, stream: usize) -> PyResult<bool> {
        self.inner
            .is_stream_complete(StreamHandle(stream))
            .map_err(to_python_error)
    }

    fn synchronize_device(&self, py: Python<'_>, device_id: i32) -> PyResult<()> {
        let runtime = self.inner.clone();
        py.detach(move || runtime.synchronize_device(device_id))
            .map_err(to_python_error)
    }

    fn can_access_peer(&self, device_id: i32, peer_device_id: i32) -> PyResult<bool> {
        self.inner
            .can_access_peer(device_id, peer_device_id)
            .map_err(to_python_error)
    }

    fn enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> PyResult<()> {
        self.inner
            .enable_peer_access(device_id, peer_device_id)
            .map_err(to_python_error)
    }

    fn allocate_mapped_host(&self, size_bytes: usize) -> PyResult<PyMappedHostBuffer> {
        let inner =
            MappedHostBuffer::allocate(self.inner.clone(), size_bytes).map_err(to_python_error)?;
        Ok(PyMappedHostBuffer { inner })
    }

    fn set_fake_capturing(&self, capturing: bool) -> PyResult<()> {
        self.require_fake()?.set_capturing(capturing);
        Ok(())
    }

    fn set_fake_peer_access(
        &self,
        device_id: i32,
        peer_device_id: i32,
        can_access: bool,
    ) -> PyResult<()> {
        self.require_fake()?
            .set_peer_access(device_id, peer_device_id, can_access);
        Ok(())
    }

    fn set_fake_fail_enable_peer(&self, fail: bool) -> PyResult<()> {
        self.require_fake()?.set_fail_enable_peer(fail);
        Ok(())
    }

    fn set_fake_fail_device_synchronize(&self, fail: bool) -> PyResult<()> {
        self.require_fake()?.set_fail_device_synchronize(fail);
        Ok(())
    }

    fn set_fake_fail_register_mapped_host(&self, fail: bool) -> PyResult<()> {
        self.require_fake()?.set_fail_register_mapped_host(fail);
        Ok(())
    }

    fn get_fake_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = self.require_fake()?.stats();
        let dict = PyDict::new(py);
        dict.set_item("h2d_calls", stats.h2d_calls)?;
        dict.set_item("h2d_bytes", stats.h2d_bytes)?;
        dict.set_item("events_created", stats.events_created)?;
        dict.set_item("events_destroyed", stats.events_destroyed)?;
        dict.set_item("events_recorded", stats.events_recorded)?;
        dict.set_item("event_queries", stats.event_queries)?;
        dict.set_item("stream_waits", stats.stream_waits)?;
        dict.set_item("event_synchronizations", stats.event_synchronizations)?;
        dict.set_item("stream_synchronizations", stats.stream_synchronizations)?;
        dict.set_item("stream_queries", stats.stream_queries)?;
        dict.set_item("device_synchronizations", stats.device_synchronizations)?;
        dict.set_item("host_register_calls", stats.host_register_calls)?;
        dict.set_item("host_unregister_calls", stats.host_unregister_calls)?;
        dict.set_item("registered_regions", stats.registered_regions)?;
        dict.set_item("mapped_allocations", stats.mapped_allocations)?;
        dict.set_item("mapped_frees", stats.mapped_frees)?;
        dict.set_item("live_mapped_allocations", stats.live_mapped_allocations)?;
        dict.set_item("enabled_peer_pairs", stats.enabled_peer_pairs)?;
        dict.set_item("capture_epochs", stats.capture_epochs)?;
        Ok(dict)
    }
}

#[pyclass(name = "MappedHostBuffer", frozen)]
pub(crate) struct PyMappedHostBuffer {
    inner: MappedHostBuffer,
}

#[pymethods]
impl PyMappedHostBuffer {
    #[getter]
    fn size_bytes(&self) -> usize {
        self.inner.size_bytes()
    }

    #[getter]
    fn host_pointer(&self) -> usize {
        self.inner.host_pointer()
    }

    #[getter]
    fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }

    fn get_device_pointer(&self, device_id: i32) -> PyResult<usize> {
        self.inner
            .get_device_pointer(device_id)
            .map_err(to_python_error)
    }

    fn zero(&self) -> PyResult<()> {
        self.inner.zero().map_err(to_python_error)
    }

    fn close(&self) -> PyResult<()> {
        self.inner.close().map_err(to_python_error)
    }
}
