//! Rust RAII teardown guards (`DeviceSynchronizeGuard`, `EntryGuard`) providing
//! leak-over-UAF safety for unclosed Python facades without `__del__` hooks.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use piper_loader_core::{EntryId, GpuRuntime, HostStore, LoaderError};
use pyo3::prelude::*;

use crate::gpu::PyGpuRuntime;
use crate::host_store::PyHostStore;
use crate::{run_detached_if_attached, to_python_error};

/// RAII teardown guard that synchronizes all participating devices before
/// releasing retained buffers and control tensors, leaking them instead of
/// risking GPU use-after-free if synchronization fails during `Drop`.
#[pyclass(name = "DeviceSynchronizeGuard")]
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
        let mut guard = self
            .keep_alive
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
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
            drop(objects);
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
    tier_group_id: u64,
    state: Mutex<EntryGuardState>,
}

impl PyEntryGuard {
    fn synchronize_all_tickets(store: &HostStore, device_id: Option<i32>, tickets: &[u64]) -> bool {
        let mut all_ok = true;
        for &ticket in tickets {
            if store.synchronize_ticket(ticket, device_id).is_err() {
                all_ok = false;
            }
        }
        all_ok
    }

    fn unregister_ids(store: &HostStore, ids: &[u64]) -> (Vec<u64>, Option<LoaderError>) {
        let mut failed = Vec::new();
        let mut first_error: Option<LoaderError> = None;
        for &id in ids {
            if let Err(error) = store.unregister_entry(EntryId(id)) {
                failed.push(id);
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
        (failed, first_error)
    }

    fn unregister_selected(&self, py: Python<'_>, filter: Option<Vec<u64>>) -> PyResult<()> {
        if filter.as_ref().is_some_and(Vec::is_empty) {
            return Ok(());
        }
        let ids: Vec<u64> = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !state.pending_tickets.is_empty() {
                return Err(to_python_error(LoaderError::State(
                    "cannot unregister owned entries while GPU DMA tickets are still pending"
                        .into(),
                )));
            }
            match filter {
                Some(requested) => requested
                    .into_iter()
                    .filter(|entry_id| state.owned_ids.remove(entry_id))
                    .collect(),
                None => state.owned_ids.drain().collect(),
            }
        };
        if ids.is_empty() {
            return Ok(());
        }
        let store = Arc::clone(&self.store);
        let (failed, first_error) = py.detach(move || Self::unregister_ids(store.as_ref(), &ids));
        if !failed.is_empty() {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.owned_ids.extend(failed);
        }
        match first_error {
            Some(error) => Err(to_python_error(error)),
            None => Ok(()),
        }
    }
}

impl Drop for PyEntryGuard {
    fn drop(&mut self) {
        let store = Arc::clone(&self.store);
        let owner_id = self.tier_group_id;
        run_detached_if_attached(move || store.clear_tier_groups(owner_id));
        let (tickets, ids, retained) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let tickets: Vec<u64> = state
                .pending_tickets
                .drain()
                .map(|(_, ticket)| ticket)
                .collect();
            let ids: Vec<u64> = state.owned_ids.drain().collect();
            let retained: Vec<Py<PyAny>> = state
                .retained_targets
                .drain()
                .map(|(_, (_, object))| object)
                .collect();
            (tickets, ids, retained)
        };
        if tickets.is_empty() && ids.is_empty() {
            drop(retained);
            return;
        }

        let synchronize_ok = if tickets.is_empty() {
            true
        } else {
            let store = Arc::clone(&self.store);
            let device_id = self.device_id;
            run_detached_if_attached(move || {
                Self::synchronize_all_tickets(store.as_ref(), device_id, &tickets)
            })
        };

        if !synchronize_ok {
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
            let (_, first_error) =
                run_detached_if_attached(move || Self::unregister_ids(store.as_ref(), &ids));
            if first_error.is_some() {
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
    fn new(py: Python<'_>, store: &PyHostStore, device_id: Option<i32>) -> Self {
        let inner = Arc::clone(&store.inner);
        let tier_group_id = py.detach(move || inner.allocate_tier_group_id());
        Self {
            store: Arc::clone(&store.inner),
            device_id,
            tier_group_id,
            state: Mutex::new(EntryGuardState {
                owned_ids: HashSet::new(),
                pending_tickets: HashMap::new(),
                retained_targets: HashMap::new(),
            }),
        }
    }

    #[pyo3(signature = (groups, prefetch_bytes = 0, num_prefetch_groups = 0))]
    fn set_tier_groups(
        &self,
        py: Python<'_>,
        groups: Vec<Vec<u64>>,
        prefetch_bytes: usize,
        num_prefetch_groups: usize,
    ) {
        let store = Arc::clone(&self.store);
        let owner_id = self.tier_group_id;
        let mapped: Vec<Vec<EntryId>> = groups
            .into_iter()
            .map(|group| group.into_iter().map(EntryId).collect())
            .collect();
        py.detach(move || {
            store.set_tier_groups(owner_id, mapped, prefetch_bytes, num_prefetch_groups)
        });
    }

    fn clear_tier_groups(&self, py: Python<'_>) {
        let store = Arc::clone(&self.store);
        let owner_id = self.tier_group_id;
        py.detach(move || store.clear_tier_groups(owner_id));
    }

    fn prefetch_entry_groups(&self, py: Python<'_>, groups: Vec<Vec<u64>>, max_bytes: usize) {
        let store = Arc::clone(&self.store);
        let owner_id = self.tier_group_id;
        let device_id = self.device_id;
        if groups.is_empty() {
            py.detach(move || store.clear_prefetch(owner_id));
            return;
        }
        let mapped: Vec<Vec<EntryId>> = groups
            .into_iter()
            .map(|group| group.into_iter().map(EntryId).collect())
            .collect();
        py.detach(move || store.prefetch_entry_groups(owner_id, &mapped, max_bytes, device_id));
    }

    fn clear_prefetch(&self, py: Python<'_>) {
        let store = Arc::clone(&self.store);
        let owner_id = self.tier_group_id;
        py.detach(move || store.clear_prefetch(owner_id));
    }

    fn track_entries(&self, entry_ids: Vec<u64>) {
        if entry_ids.is_empty() {
            return;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.owned_ids.extend(entry_ids);
    }

    fn unregister_entries(&self, py: Python<'_>, entry_ids: Vec<u64>) -> PyResult<()> {
        self.unregister_selected(py, Some(entry_ids))
    }

    fn unregister_all(&self, py: Python<'_>) -> PyResult<()> {
        self.clear_tier_groups(py);
        self.unregister_selected(py, None)
    }

    fn leak(&self, py: Python<'_>) {
        self.clear_tier_groups(py);
        let (had_entries_or_tickets, retained) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let had = !state.owned_ids.is_empty() || !state.pending_tickets.is_empty();
            state.owned_ids.clear();
            state.pending_tickets.clear();
            let retained: Vec<Py<PyAny>> = state
                .retained_targets
                .drain()
                .map(|(_, (_, object))| object)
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
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !state.pending_tickets.is_empty()
    }

    fn collect_pending_tickets(&self) -> Vec<(u64, u64)> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .pending_tickets
            .iter()
            .map(|(&stream, &ticket)| (stream, ticket))
            .collect()
    }

    #[pyo3(signature = (stream, ticket, keep_alive = None))]
    fn record_ticket(&self, stream: u64, ticket: u64, keep_alive: Option<Vec<Py<PyAny>>>) {
        if ticket == 0 {
            return;
        }
        let watermark = self.store.get_completed_watermark(self.device_id);
        let mut dropped: Vec<Py<PyAny>> = Vec::new();
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = state.pending_tickets.entry(stream).or_insert(0);
            if ticket > *entry {
                *entry = ticket;
            }
            if watermark > 0 {
                let completed_pointers: Vec<usize> = state
                    .retained_targets
                    .iter()
                    .filter_map(|(&pointer, &(pending_ticket, _))| {
                        (pending_ticket <= watermark).then_some(pointer)
                    })
                    .collect();
                for pointer in completed_pointers {
                    if let Some((_, object)) = state.retained_targets.remove(&pointer) {
                        dropped.push(object);
                    }
                }
            }
            if let Some(objects) = keep_alive {
                for object in objects {
                    let pointer = object.as_ptr() as usize;
                    match state.retained_targets.get_mut(&pointer) {
                        Some((pending_ticket, _)) => {
                            if ticket > *pending_ticket {
                                *pending_ticket = ticket;
                            }
                            dropped.push(object);
                        }
                        None => {
                            state.retained_targets.insert(pointer, (ticket, object));
                        }
                    }
                }
            }
        }
        drop(dropped);
    }

    fn clear_ticket(&self, stream: u64, ticket: u64) {
        let dropped: Vec<Py<PyAny>> = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.pending_tickets.get(&stream).copied().unwrap_or(0) <= ticket {
                state.pending_tickets.remove(&stream);
            }
            if state.pending_tickets.is_empty() {
                state
                    .retained_targets
                    .drain()
                    .map(|(_, (_, object))| object)
                    .collect()
            } else {
                Vec::new()
            }
        };
        drop(dropped);
    }
}
