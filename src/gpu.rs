//! PyO3 bindings for `GpuRuntime` and `MappedHostBuffer`.

use std::sync::Arc;

use piper_loader_core::{
    DynamicGpuRuntime, FakeGpuRuntime, GpuBackendKind, GpuRuntime, MappedHostBuffer, StreamHandle,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::to_py_err;

#[pyclass(name = "GpuRuntime")]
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
    fn auto() -> PyResult<Self> {
        let rt = DynamicGpuRuntime::load_auto().map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(rt),
            fake: None,
        })
    }

    #[staticmethod]
    fn cuda() -> PyResult<Self> {
        let rt = DynamicGpuRuntime::load_cuda().map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(rt),
            fake: None,
        })
    }

    #[staticmethod]
    fn hip() -> PyResult<Self> {
        let rt = DynamicGpuRuntime::load_hip().map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(rt),
            fake: None,
        })
    }

    #[staticmethod]
    fn fake() -> Self {
        let f = Arc::new(FakeGpuRuntime::new());
        Self {
            inner: f.clone(),
            fake: Some(f),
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
            .map_err(to_py_err)
    }

    fn is_stream_complete(&self, stream: usize) -> PyResult<bool> {
        self.inner
            .is_stream_complete(StreamHandle(stream))
            .map_err(to_py_err)
    }

    fn device_synchronize(&self, py: Python<'_>, device_id: i32) -> PyResult<()> {
        let rt = self.inner.clone();
        py.detach(move || rt.device_synchronize(device_id))
            .map_err(to_py_err)
    }

    fn device_can_access_peer(&self, device_id: i32, peer_device_id: i32) -> PyResult<bool> {
        self.inner
            .device_can_access_peer(device_id, peer_device_id)
            .map_err(to_py_err)
    }

    fn device_enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> PyResult<()> {
        self.inner
            .device_enable_peer_access(device_id, peer_device_id)
            .map_err(to_py_err)
    }

    fn alloc_mapped_host(&self, size_bytes: usize) -> PyResult<PyMappedHostBuffer> {
        let inner = MappedHostBuffer::alloc(self.inner.clone(), size_bytes).map_err(to_py_err)?;
        Ok(PyMappedHostBuffer { inner })
    }

    fn fake_set_capturing(&self, capturing: bool) -> PyResult<()> {
        self.require_fake()?.set_capturing(capturing);
        Ok(())
    }

    fn fake_set_peer_access(
        &self,
        device_id: i32,
        peer_device_id: i32,
        can_access: bool,
    ) -> PyResult<()> {
        self.require_fake()?
            .set_peer_access(device_id, peer_device_id, can_access);
        Ok(())
    }

    fn fake_set_fail_enable_peer(&self, fail: bool) -> PyResult<()> {
        self.require_fake()?.set_fail_enable_peer(fail);
        Ok(())
    }

    fn fake_set_fail_device_sync(&self, fail: bool) -> PyResult<()> {
        self.require_fake()?.set_fail_device_sync(fail);
        Ok(())
    }

    fn fake_set_fail_host_register_mapped(&self, fail: bool) -> PyResult<()> {
        self.require_fake()?.set_fail_host_register_mapped(fail);
        Ok(())
    }

    fn fake_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.require_fake()?.stats();
        let d = PyDict::new(py);
        d.set_item("h2d_calls", st.h2d_calls)?;
        d.set_item("h2d_bytes", st.h2d_bytes)?;
        d.set_item("events_created", st.events_created)?;
        d.set_item("events_destroyed", st.events_destroyed)?;
        d.set_item("events_recorded", st.events_recorded)?;
        d.set_item("stream_waits", st.stream_waits)?;
        d.set_item("event_syncs", st.event_syncs)?;
        d.set_item("stream_syncs", st.stream_syncs)?;
        d.set_item("stream_queries", st.stream_queries)?;
        d.set_item("device_syncs", st.device_syncs)?;
        d.set_item("registered_regions", st.registered_regions)?;
        d.set_item("mapped_allocs", st.mapped_allocs)?;
        d.set_item("mapped_frees", st.mapped_frees)?;
        d.set_item("live_mapped_allocs", st.live_mapped_allocs)?;
        d.set_item("enabled_peer_pairs", st.enabled_peer_pairs)?;
        Ok(d)
    }
}

#[pyclass(name = "MappedHostBuffer")]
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
    fn host_ptr(&self) -> usize {
        self.inner.host_ptr()
    }

    #[getter]
    fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }

    fn device_ptr(&self, device_id: i32) -> PyResult<usize> {
        self.inner.device_ptr(device_id).map_err(to_py_err)
    }

    fn zero(&self) -> PyResult<()> {
        self.inner.zero().map_err(to_py_err)
    }

    fn close(&self) -> PyResult<()> {
        self.inner.close().map_err(to_py_err)
    }
}
