//! PyO3 bindings for the bidirectional host-mailbox stager (`MailboxStager`).

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use piper_loader_core::{EntryId, LoaderError, MailboxConfig, MailboxStager, MailboxTargetSpec};
use pyo3::prelude::*;

use crate::host_store::{PyHostStateMap, PyHostStore};
use crate::row_store::PyRowStore;
use crate::{run_detached_if_attached, to_py_err, validate_host_ptr_range};

#[pyclass(name = "MailboxStager")]
pub(crate) struct PyMailboxStager {
    inner: Arc<MailboxStager>,
    close_succeeded: AtomicBool,
    keep_alive: Mutex<(HashSet<usize>, Vec<Py<PyAny>>)>,
}

impl PyMailboxStager {
    fn retain_objs(&self, objs: Vec<Py<PyAny>>) {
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
        for obj in objs {
            if guard.0.insert(obj.as_ptr() as usize) {
                guard.1.push(obj);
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

    fn leak_keep_alive_on_sync_failure(&self) {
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

    fn finish_close(&self, res: Result<(), LoaderError>) -> PyResult<()> {
        if res.is_ok() {
            self.close_succeeded.store(true, Ordering::Release);
            self.release_keep_alive();
        } else {
            self.leak_keep_alive_on_sync_failure();
        }
        res.map_err(to_py_err)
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
        store,
        num_slots,
        max_items,
        max_slabs,
        max_slab_bytes,
        max_bounce_items,
        enable_evict = false,
        device_id = None
    ))]
    fn new(
        py: Python<'_>,
        store: &PyHostStore,
        num_slots: usize,
        max_items: usize,
        max_slabs: usize,
        max_slab_bytes: Vec<usize>,
        max_bounce_items: usize,
        enable_evict: bool,
        device_id: Option<i32>,
    ) -> PyResult<Self> {
        let host = Arc::clone(&store.inner);
        let cfg = MailboxConfig {
            num_slots,
            max_items,
            max_slabs,
            max_slab_bytes,
            max_bounce_items,
            enable_evict,
        };
        let inner = py
            .detach(move || MailboxStager::new(host, device_id, cfg))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
            close_succeeded: AtomicBool::new(false),
            keep_alive: Mutex::new((HashSet::new(), Vec::new())),
        })
    }

    #[getter]
    fn ring_device_ptr(&self) -> u64 {
        self.inner.ring_device_ptr()
    }

    #[getter]
    fn device_id(&self) -> i32 {
        self.inner.device_id()
    }

    #[getter]
    fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }

    fn retain(&self, objs: Vec<Py<PyAny>>) {
        self.retain_objs(objs);
    }

    #[pyo3(signature = (slab_entry_ids, slab_slot_bytes, keep_alive = None))]
    fn register_indexed_entries(
        &self,
        slab_entry_ids: Vec<Vec<u64>>,
        slab_slot_bytes: Vec<usize>,
        keep_alive: Option<Vec<Py<PyAny>>>,
    ) -> PyResult<i32> {
        let converted: Vec<Vec<EntryId>> = slab_entry_ids
            .into_iter()
            .map(|v| v.into_iter().map(EntryId).collect())
            .collect();
        let tag = self
            .inner
            .register_target(MailboxTargetSpec::IndexedEntries {
                slab_entry_ids: converted,
                slab_slot_bytes,
            })
            .map_err(to_py_err)?;
        if let Some(objs) = keep_alive {
            self.retain_objs(objs);
        }
        Ok(tag)
    }

    #[pyo3(signature = (segment_bytes, segments, keep_alive = None))]
    fn register_segmented_batch(
        &self,
        segment_bytes: usize,
        segments: Vec<(u64, usize, usize)>,
        keep_alive: Option<Vec<Py<PyAny>>>,
    ) -> PyResult<i32> {
        let specs: Vec<(EntryId, usize, usize)> = segments
            .into_iter()
            .map(|(eid, src_off, len)| (EntryId(eid), src_off, len))
            .collect();
        let tag = self
            .inner
            .register_target(MailboxTargetSpec::SegmentedBatch {
                segment_bytes,
                segments: specs,
            })
            .map_err(to_py_err)?;
        if let Some(objs) = keep_alive {
            self.retain_objs(objs);
        }
        Ok(tag)
    }

    #[pyo3(signature = (row_store, table_id, field_row_bytes, keep_alive = None))]
    fn register_row_table(
        &self,
        row_store: &PyRowStore,
        table_id: usize,
        field_row_bytes: Vec<usize>,
        keep_alive: Option<Vec<Py<PyAny>>>,
    ) -> PyResult<i32> {
        let tag = self
            .inner
            .register_target(MailboxTargetSpec::RowTable {
                row_store: Arc::clone(&row_store.inner),
                table_id,
                field_row_bytes,
            })
            .map_err(to_py_err)?;
        if let Some(objs) = keep_alive {
            self.retain_objs(objs);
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
            .map_err(to_py_err)?;
        if let Some(objs) = keep_alive {
            self.retain_objs(objs);
        }
        Ok(tag)
    }

    #[allow(clippy::too_many_arguments)]
    fn simulate_gpu_exchange(
        &self,
        py: Python<'_>,
        tag: i32,
        fetch_items: Vec<i32>,
        evict_items: Vec<i32>,
        promoted_mask: (u64, u64, u64, u64),
        slab_copy_bytes: Vec<usize>,
        fetch_dst_ptrs: Vec<Vec<usize>>,
        evict_src_ptrs: Vec<Vec<usize>>,
    ) -> PyResult<()> {
        for (s, &copy_bytes) in slab_copy_bytes.iter().enumerate() {
            if let Some(dsts) = fetch_dst_ptrs.get(s) {
                for &p in dsts {
                    if p != 0 {
                        validate_host_ptr_range(p, copy_bytes)?;
                    }
                }
            }
            if let Some(srcs) = evict_src_ptrs.get(s) {
                for &p in srcs {
                    if p != 0 {
                        validate_host_ptr_range(p, copy_bytes)?;
                    }
                }
            }
        }
        let stager = Arc::clone(&self.inner);
        let mask = [
            promoted_mask.0,
            promoted_mask.1,
            promoted_mask.2,
            promoted_mask.3,
        ];
        // SAFETY: Validated non-wrapping CPU pointers on `FakeGpuRuntime`; caller keeps
        // destination/source buffers alive across this synchronous call.
        py.detach(move || unsafe {
            stager.simulate_gpu_exchange(
                tag,
                &fetch_items,
                &evict_items,
                mask,
                &slab_copy_bytes,
                &fetch_dst_ptrs,
                &evict_src_ptrs,
            )
        })
        .map_err(to_py_err)
    }

    fn check_error(&self) -> PyResult<()> {
        self.inner.check_error().map_err(to_py_err)
    }

    fn drain(&self, py: Python<'_>) -> PyResult<()> {
        let stager = Arc::clone(&self.inner);
        py.detach(move || stager.drain()).map_err(to_py_err)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let stager = Arc::clone(&self.inner);
        self.finish_close(py.detach(move || stager.close()))
    }
}
