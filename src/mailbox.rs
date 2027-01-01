//! PyO3 bindings for the bidirectional host-mailbox stager (`MailboxStager`).

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use piper_loader_core::{
    EntryId, LoaderError, MailboxConfig, MailboxStager, MailboxTargetSpec, WeightSlabSpec,
    WeightSpan,
};
use pyo3::prelude::*;

use crate::gpu::PyGpuRuntime;
use crate::host_store::{PyHostStateMap, PyHostStore};
use crate::row_store::PyRowStore;
use crate::{run_detached_if_attached, to_python_error, validate_host_pointer_range};

#[derive(FromPyObject)]
enum PyWeightSlab {
    Entries(Vec<u64>),
    Spans(Vec<Vec<(u64, usize, usize, usize)>>),
}

#[pyclass(name = "MailboxStager")]
pub(crate) struct PyMailboxStager {
    inner: Arc<MailboxStager>,
    close_succeeded: AtomicBool,
    keep_alive: Mutex<(HashSet<usize>, Vec<Py<PyAny>>)>,
}

impl PyMailboxStager {
    fn retain_objects(&self, objects: Vec<Py<PyAny>>) {
        if self.inner.is_closed() {
            return;
        }
        let mut guard = self
            .keep_alive
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.inner.is_closed() {
            return;
        }
        for object in objects {
            if guard.0.insert(object.as_ptr() as usize) {
                guard.1.push(object);
            }
        }
    }

    fn release_keep_alive(&self) {
        let dropped = {
            let mut guard = self
                .keep_alive
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.0.clear();
            std::mem::take(&mut guard.1)
        };
        drop(dropped);
    }

    fn leak_keep_alive_on_synchronize_failure(&self) {
        // Tier-1 leak-over-UAF: GPU sync failed, so retain stager + all retained GPU tensors.
        std::mem::forget(Arc::clone(&self.inner));
        let leaked = {
            let mut guard = self
                .keep_alive
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.0.clear();
            std::mem::take(&mut guard.1)
        };
        std::mem::forget(leaked);
    }

    fn finish_close(&self, result: Result<(), LoaderError>) -> PyResult<()> {
        if result.is_ok() {
            self.close_succeeded.store(true, Ordering::Release);
            self.release_keep_alive();
        } else {
            self.leak_keep_alive_on_synchronize_failure();
        }
        result.map_err(to_python_error)
    }
}

impl Drop for PyMailboxStager {
    fn drop(&mut self) {
        if self.close_succeeded.load(Ordering::Acquire) {
            return;
        }
        let stager = Arc::clone(&self.inner);
        let _ = self.finish_close(run_detached_if_attached(move || stager.close()));
    }
}

#[pymethods]
impl PyMailboxStager {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        runtime,
        num_slots,
        max_entries,
        max_slabs,
        max_slab_bytes,
        max_bounce_entries,
        enable_evict = false,
        device_id = None,
        store = None
    ))]
    fn new(
        py: Python<'_>,
        runtime: &PyGpuRuntime,
        num_slots: usize,
        max_entries: usize,
        max_slabs: usize,
        max_slab_bytes: Vec<usize>,
        max_bounce_entries: usize,
        enable_evict: bool,
        device_id: Option<i32>,
        store: Option<&PyHostStore>,
    ) -> PyResult<Self> {
        let resolved_runtime = Arc::clone(&runtime.inner);
        let host = store.map(|host_store| Arc::clone(&host_store.inner));
        let config = MailboxConfig {
            num_slots,
            max_entries,
            max_slabs,
            max_slab_bytes,
            max_bounce_entries,
            enable_evict,
        };
        let inner = py
            .detach(move || MailboxStager::new(resolved_runtime, host, device_id, config))
            .map_err(to_python_error)?;
        Ok(Self {
            inner: Arc::new(inner),
            close_succeeded: AtomicBool::new(false),
            keep_alive: Mutex::new((HashSet::new(), Vec::new())),
        })
    }

    #[getter]
    fn ring_device_pointer(&self) -> u64 {
        self.inner.ring_device_pointer()
    }

    #[getter]
    fn device_id(&self) -> i32 {
        self.inner.device_id()
    }

    #[getter]
    fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }

    fn retain(&self, objects: Vec<Py<PyAny>>) {
        self.retain_objects(objects);
    }

    #[pyo3(signature = (slabs, slab_slot_bytes, keep_alive = None))]
    fn register_weight_slabs(
        &self,
        slabs: Vec<PyWeightSlab>,
        slab_slot_bytes: Vec<usize>,
        keep_alive: Option<Vec<Py<PyAny>>>,
    ) -> PyResult<i32> {
        if slabs.len() != slab_slot_bytes.len() {
            return Err(to_python_error(LoaderError::InvalidArgument(format!(
                "WeightSlabs slabs len ({}) != slab_slot_bytes len ({})",
                slabs.len(),
                slab_slot_bytes.len()
            ))));
        }
        let specs: Vec<WeightSlabSpec> = slabs
            .into_iter()
            .zip(slab_slot_bytes)
            .map(|(slab, slot_bytes)| match slab {
                PyWeightSlab::Entries(entry_ids) => WeightSlabSpec::Entries {
                    slot_bytes,
                    entry_ids: entry_ids.into_iter().map(EntryId).collect(),
                },
                PyWeightSlab::Spans(entry_spans) => WeightSlabSpec::Spans {
                    slot_bytes,
                    entry_spans: entry_spans
                        .into_iter()
                        .map(|spans| {
                            spans
                                .into_iter()
                                .map(
                                    |(entry_id, source_offset, destination_offset, size_bytes)| {
                                        WeightSpan {
                                            entry_id: EntryId(entry_id),
                                            source_offset,
                                            destination_offset,
                                            size_bytes,
                                        }
                                    },
                                )
                                .collect()
                        })
                        .collect(),
                },
            })
            .collect();
        let tag = self
            .inner
            .register_target(MailboxTargetSpec::WeightSlabs { slabs: specs })
            .map_err(to_python_error)?;
        if let Some(objects) = keep_alive {
            self.retain_objects(objects);
        }
        Ok(tag)
    }

    #[pyo3(signature = (row_store, table_ids, field_row_bytes, keep_alive = None))]
    fn register_row_table(
        &self,
        row_store: &PyRowStore,
        table_ids: Vec<usize>,
        field_row_bytes: Vec<usize>,
        keep_alive: Option<Vec<Py<PyAny>>>,
    ) -> PyResult<i32> {
        let tag = self
            .inner
            .register_target(MailboxTargetSpec::RowTable {
                row_store: Arc::clone(&row_store.inner),
                table_ids,
                field_row_bytes,
            })
            .map_err(to_python_error)?;
        if let Some(objects) = keep_alive {
            self.retain_objects(objects);
        }
        Ok(tag)
    }

    #[pyo3(signature = (state_map, keep_alive = None))]
    fn register_exclusive_state(
        &self,
        state_map: &PyHostStateMap,
        keep_alive: Option<Vec<Py<PyAny>>>,
    ) -> PyResult<i32> {
        let tag = self
            .inner
            .register_target(MailboxTargetSpec::ExclusiveState {
                state_map: Arc::clone(&state_map.inner),
            })
            .map_err(to_python_error)?;
        if let Some(objects) = keep_alive {
            self.retain_objects(objects);
        }
        Ok(tag)
    }

    #[allow(clippy::too_many_arguments)]
    fn simulate_gpu_exchange(
        &self,
        py: Python<'_>,
        tag: i32,
        fetch_entries: Vec<i32>,
        evict_entries: Vec<i32>,
        promoted_flags: Vec<u8>,
        slab_copy_bytes: Vec<usize>,
        fetch_destination_pointers: Vec<Vec<usize>>,
        evict_source_pointers: Vec<Vec<usize>>,
    ) -> PyResult<()> {
        for (slab_index, &copy_bytes) in slab_copy_bytes.iter().enumerate() {
            if let Some(destinations) = fetch_destination_pointers.get(slab_index) {
                for &pointer in destinations {
                    if pointer != 0 {
                        validate_host_pointer_range(pointer, copy_bytes)?;
                    }
                }
            }
            if let Some(sources) = evict_source_pointers.get(slab_index) {
                for &pointer in sources {
                    if pointer != 0 {
                        validate_host_pointer_range(pointer, copy_bytes)?;
                    }
                }
            }
        }
        let stager = Arc::clone(&self.inner);
        // SAFETY: Validated non-wrapping CPU pointers on `FakeGpuRuntime`; caller keeps
        // destination/source buffers alive across this synchronous call.
        py.detach(move || unsafe {
            stager.simulate_gpu_exchange(
                tag,
                &fetch_entries,
                &evict_entries,
                &promoted_flags,
                &slab_copy_bytes,
                &fetch_destination_pointers,
                &evict_source_pointers,
            )
        })
        .map_err(to_python_error)
    }

    fn validate_status(&self) -> PyResult<()> {
        self.inner.validate_status().map_err(to_python_error)
    }

    fn drain(&self, py: Python<'_>) -> PyResult<()> {
        let stager = Arc::clone(&self.inner);
        py.detach(move || stager.drain()).map_err(to_python_error)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let stager = Arc::clone(&self.inner);
        self.finish_close(py.detach(move || stager.close()))
    }
}
