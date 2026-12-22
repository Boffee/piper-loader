//! Rust RAII teardown guards (`DeviceSyncGuard`, `EntryGuard`) providing
//! leak-over-UAF safety for unclosed Python facades without `__del__` hooks.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use piper_loader_core::{EntryId, GpuRuntime, HostStore, LoaderError};
use pyo3::prelude::*;

use crate::gpu::PyGpuRuntime;
use crate::host_store::PyHostStore;
use crate::{run_detached_if_attached, to_py_err};

/// RAII teardown guard that synchronizes all participating devices before
/// releasing retained buffers and control tensors, leaking them instead of
/// risking GPU use-after-free if synchronization fails during `Drop`.
#[pyclass(name = "DeviceSyncGuard")]
pub(crate) struct PyDeviceSyncGuard {
    runtime: Arc<dyn GpuRuntime>,
    device_ids: Vec<i32>,
    keep_alive: Mutex<Vec<Py<PyAny>>>,
    closed: AtomicBool,
}

impl PyDeviceSyncGuard {
    fn sync_all_devices(runtime: &dyn GpuRuntime, device_ids: &[i32]) -> Result<(), LoaderError> {
        let mut first_err: Option<LoaderError> = None;
        for &dev_id in device_ids {
            if let Err(err) = runtime.device_synchronize(dev_id)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn take_keep_alive(&self) -> Vec<Py<PyAny>> {
        let mut guard = self
            .keep_alive
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
    }
}

impl Drop for PyDeviceSyncGuard {
    fn drop(&mut self) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let runtime = Arc::clone(&self.runtime);
        let device_ids = std::mem::take(&mut self.device_ids);
        let res =
            run_detached_if_attached(move || Self::sync_all_devices(runtime.as_ref(), &device_ids));
        let objs = self.take_keep_alive();
        if res.is_ok() {
            drop(objs);
        } else {
            // Tier-1 leak-over-UAF: GPU quiescence could not be established on Drop,
            // so retain backing buffers and mailbox control tensors alive rather than
            // letting MappedHostBuffer::drop or PyTorch recycle active GPU memory.
            std::mem::forget(objs);
        }
    }
}

#[pymethods]
impl PyDeviceSyncGuard {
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
        py.detach(move || Self::sync_all_devices(runtime.as_ref(), &device_ids))
            .map_err(to_py_err)?;
        self.closed.store(true, Ordering::Release);
        drop(self.take_keep_alive());
        Ok(())
    }
}

struct EntryGuardState {
    owned_ids: HashSet<u64>,
    pending_tickets: HashMap<u64, u64>,
    retained_targets: HashMap<usize, (u64, Py<PyAny>)>,
}

/// RAII teardown guard for `ModelLoader` that owns pending DMA ticket tracking
/// + destination buffer retention and unregisters private `HostStore` entries
/// deterministically on `Drop` without Python `__del__` hooks.
#[pyclass(name = "EntryGuard")]
pub(crate) struct PyEntryGuard {
    store: Arc<HostStore>,
    device_id: Option<i32>,
    state: Mutex<EntryGuardState>,
}

impl PyEntryGuard {
    fn sync_all_tickets(store: &HostStore, device_id: Option<i32>, tickets: &[u64]) -> bool {
        let mut all_ok = true;
        for &tk in tickets {
            if store.sync_ticket(tk, device_id).is_err() {
                all_ok = false;
            }
        }
        all_ok
    }

    fn unregister_ids(store: &HostStore, ids: &[u64]) -> (Vec<u64>, Option<LoaderError>) {
        let mut failed = Vec::new();
        let mut first_err: Option<LoaderError> = None;
        for &id in ids {
            if let Err(err) = store.unregister_entry(EntryId(id)) {
                failed.push(id);
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        (failed, first_err)
    }

    fn unregister_selected(&self, py: Python<'_>, filter: Option<Vec<u64>>) -> PyResult<()> {
        if filter.as_ref().is_some_and(Vec::is_empty) {
            return Ok(());
        }
        let ids: Vec<u64> = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !st.pending_tickets.is_empty() {
                return Err(to_py_err(LoaderError::State(
                    "cannot unregister owned entries while GPU DMA tickets are still pending"
                        .into(),
                )));
            }
            match filter {
                Some(req) => req
                    .into_iter()
                    .filter(|entry_id| st.owned_ids.remove(entry_id))
                    .collect(),
                None => st.owned_ids.drain().collect(),
            }
        };
        if ids.is_empty() {
            return Ok(());
        }
        let store = Arc::clone(&self.store);
        let (failed, first_err) = py.detach(move || Self::unregister_ids(store.as_ref(), &ids));
        if !failed.is_empty() {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.owned_ids.extend(failed);
        }
        match first_err {
            Some(err) => Err(to_py_err(err)),
            None => Ok(()),
        }
    }
}

impl Drop for PyEntryGuard {
    fn drop(&mut self) {
        let (tickets, ids, retained) = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let tickets: Vec<u64> = st.pending_tickets.drain().map(|(_, tk)| tk).collect();
            let ids: Vec<u64> = st.owned_ids.drain().collect();
            let retained: Vec<Py<PyAny>> = st
                .retained_targets
                .drain()
                .map(|(_, (_, obj))| obj)
                .collect();
            (tickets, ids, retained)
        };
        if tickets.is_empty() && ids.is_empty() {
            drop(retained);
            return;
        }

        let sync_ok = if tickets.is_empty() {
            true
        } else {
            let store = Arc::clone(&self.store);
            let device_id = self.device_id;
            run_detached_if_attached(move || {
                Self::sync_all_tickets(store.as_ref(), device_id, &tickets)
            })
        };

        if !sync_ok {
            // Tier-1 leak-over-UAF: ticket sync failed (e.g., during graph capture), so keep
            // both source pinned RAM (`HostStore`) and destination GPU buffers alive, and
            // skip unregistering entries that may still be in flight.
            std::mem::forget(Arc::clone(&self.store));
            std::mem::forget(retained);
            return;
        }

        drop(retained);
        if !ids.is_empty() {
            let store = Arc::clone(&self.store);
            let (_, first_err) =
                run_detached_if_attached(move || Self::unregister_ids(store.as_ref(), &ids));
            if first_err.is_some() {
                // Tier-1 leak-over-UAF: unregister_entry failed a lease sync, so retain
                // `HostStore` chunks rather than risking freeing memory under active DMA.
                std::mem::forget(Arc::clone(&self.store));
            }
        }
    }
}

#[pymethods]
impl PyEntryGuard {
    #[new]
    #[pyo3(signature = (store, device_id = None))]
    fn new(store: &PyHostStore, device_id: Option<i32>) -> Self {
        Self {
            store: Arc::clone(&store.inner),
            device_id,
            state: Mutex::new(EntryGuardState {
                owned_ids: HashSet::new(),
                pending_tickets: HashMap::new(),
                retained_targets: HashMap::new(),
            }),
        }
    }

    fn track_entries(&self, entry_ids: Vec<u64>) {
        if entry_ids.is_empty() {
            return;
        }
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.owned_ids.extend(entry_ids);
    }

    fn unregister_entries(&self, py: Python<'_>, entry_ids: Vec<u64>) -> PyResult<()> {
        self.unregister_selected(py, Some(entry_ids))
    }

    fn unregister_all(&self, py: Python<'_>) -> PyResult<()> {
        self.unregister_selected(py, None)
    }

    fn leak(&self) {
        let (had_entries_or_tickets, retained) = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let had = !st.owned_ids.is_empty() || !st.pending_tickets.is_empty();
            st.owned_ids.clear();
            st.pending_tickets.clear();
            let retained: Vec<Py<PyAny>> = st
                .retained_targets
                .drain()
                .map(|(_, (_, obj))| obj)
                .collect();
            (had, retained)
        };
        if had_entries_or_tickets || !retained.is_empty() {
            // Tier-1 leak-over-UAF: GPU quiescence failed during explicit teardown, so disarm
            // `Drop` and retain `HostStore` + destination buffers rather than deadlocking on
            // leaked `EntryReadLease`s or freeing memory under active GPU work.
            std::mem::forget(Arc::clone(&self.store));
            std::mem::forget(retained);
        }
    }

    fn has_pending_tickets(&self) -> bool {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !st.pending_tickets.is_empty()
    }

    fn pending_tickets(&self) -> Vec<(u64, u64)> {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.pending_tickets.iter().map(|(&s, &t)| (s, t)).collect()
    }

    #[pyo3(signature = (stream, ticket, keep_alive = None))]
    fn record_ticket(&self, stream: u64, ticket: u64, keep_alive: Option<Vec<Py<PyAny>>>) {
        if ticket == 0 {
            return;
        }
        let watermark = self.store.completed_watermark(self.device_id);
        let mut dropped: Vec<Py<PyAny>> = Vec::new();
        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = st.pending_tickets.entry(stream).or_insert(0);
            if ticket > *entry {
                *entry = ticket;
            }
            if watermark > 0 {
                let completed_ptrs: Vec<usize> = st
                    .retained_targets
                    .iter()
                    .filter_map(|(&ptr, &(tk, _))| (tk <= watermark).then_some(ptr))
                    .collect();
                for ptr in completed_ptrs {
                    if let Some((_, obj)) = st.retained_targets.remove(&ptr) {
                        dropped.push(obj);
                    }
                }
            }
            if let Some(objs) = keep_alive {
                for obj in objs {
                    let ptr = obj.as_ptr() as usize;
                    match st.retained_targets.get_mut(&ptr) {
                        Some((tk, _)) => {
                            if ticket > *tk {
                                *tk = ticket;
                            }
                            dropped.push(obj);
                        }
                        None => {
                            st.retained_targets.insert(ptr, (ticket, obj));
                        }
                    }
                }
            }
        }
        drop(dropped);
    }

    fn clear_ticket(&self, stream: u64, ticket: u64) {
        let dropped: Vec<Py<PyAny>> = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if st.pending_tickets.get(&stream).copied().unwrap_or(0) <= ticket {
                st.pending_tickets.remove(&stream);
            }
            if st.pending_tickets.is_empty() {
                st.retained_targets
                    .drain()
                    .map(|(_, (_, obj))| obj)
                    .collect()
            } else {
                Vec::new()
            }
        };
        drop(dropped);
    }
}
