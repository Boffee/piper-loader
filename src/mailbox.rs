//! PyO3 bindings for the bidirectional host-mailbox stager (`MailboxStager`).

use std::collections::HashSet;
use std::sync::Arc;

use parking_lot::Mutex;
use piper_loader_core::{
    EntryId, EntrySpan, LoaderError, MailboxConfig, MailboxStager, MailboxTargetSpec,
    WeightSlabSpec,
};
use pyo3::prelude::*;

use crate::gpu::PyGpuRuntime;
use crate::host_store::{PyEntryGuard, PyHostStateMap, PyHostStore};
use crate::row_store::PyRowStore;
use crate::{
    drop_python_objects_if_attached, run_detached_if_attached, to_python_error,
    validate_host_pointer_range,
};

#[derive(FromPyObject)]
enum PyWeightSlab {
    Entries(Vec<u64>),
    Spans(Vec<Vec<(u64, usize, usize, usize)>>),
}

enum KeepAliveState {
    Open {
        seen: HashSet<usize>,
        objects: Vec<Py<PyAny>>,
    },
    Closed,
    Leaked,
}

#[pyclass(name = "MailboxStager", frozen)]
pub(crate) struct PyMailboxStager {
    inner: Arc<MailboxStager>,
    keep_alive: Mutex<KeepAliveState>,
}

impl PyMailboxStager {
    fn retain_objects(&self, objects: Vec<Py<PyAny>>) {
        if objects.is_empty() {
            return;
        }
        let mut duplicates = Vec::new();
        let mut guard = self.keep_alive.lock();
        match &mut *guard {
            KeepAliveState::Open {
                seen,
                objects: retained,
            } => {
                for object in objects {
                    if seen.insert(object.as_ptr() as usize) {
                        retained.push(object);
                    } else {
                        duplicates.push(object);
                    }
                }
                drop(guard);
                drop(duplicates);
            }
            KeepAliveState::Closed => {
                drop(guard);
                drop(objects);
            }
            KeepAliveState::Leaked => {
                drop(guard);
                // Tier-1 leak-over-UAF: GPU sync already failed on this stager, so leak newly
                // handed-off objects rather than freeing buffers the GPU may still read.
                std::mem::forget(objects);
            }
        }
    }

    fn finish_close(&self, result: Result<(), LoaderError>) -> PyResult<()> {
        let (transitioned_to_leaked, objects) = {
            let mut guard = self.keep_alive.lock();
            match (&*guard, &result) {
                (KeepAliveState::Closed, Ok(())) | (KeepAliveState::Leaked, _) => {
                    (false, Vec::new())
                }
                (_, Ok(())) => {
                    let previous = std::mem::replace(&mut *guard, KeepAliveState::Closed);
                    let objects = match previous {
                        KeepAliveState::Open { objects, .. } => objects,
                        KeepAliveState::Closed | KeepAliveState::Leaked => Vec::new(),
                    };
                    (false, objects)
                }
                (_, Err(_)) => {
                    let previous = std::mem::replace(&mut *guard, KeepAliveState::Leaked);
                    let objects = match previous {
                        KeepAliveState::Open { objects, .. } => objects,
                        KeepAliveState::Closed | KeepAliveState::Leaked => Vec::new(),
                    };
                    (true, objects)
                }
            }
        };
        if transitioned_to_leaked {
            // Tier-1 leak-over-UAF: GPU sync failed, so poison any retained EntryGuard (clearing
            // owned_ids so subsequent adapter/model teardown cannot unregister leaked entries)
            // and leak the stager + retained GPU tensors once.
            Python::try_attach(|py| {
                for object in &objects {
                    if let Ok(entry_guard) = object.bind(py).cast::<PyEntryGuard>() {
                        entry_guard.get().leak_guard();
                    }
                }
            });
            std::mem::forget(Arc::clone(&self.inner));
            std::mem::forget(objects);
        } else {
            drop_python_objects_if_attached(objects);
        }
        result.map_err(to_python_error)
    }
}

impl Drop for PyMailboxStager {
    fn drop(&mut self) {
        if !matches!(*self.keep_alive.get_mut(), KeepAliveState::Open { .. }) {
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
            keep_alive: Mutex::new(KeepAliveState::Open {
                seen: HashSet::new(),
                objects: Vec::new(),
            }),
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
                                        EntrySpan {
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
