//! PyO3 bindings for `HostStore`, `EntryGuard`, and `HostStateMap`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;
use piper_loader_core::{
    DEFAULT_CHUNK_BYTES, EntryBacking, EntryId, HostStateMap, HostStore, HostStoreConfig,
    LoaderError, PackedField, PackedFieldSource, StreamHandle, resolve_default_ram_budgets,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::gpu::PyGpuRuntime;
use crate::safetensors::PyFileTensor;
use crate::{
    drop_python_objects_if_attached, run_detached_if_attached, slice_host, to_python_error,
    validate_host_pointer_range,
};

#[pyclass(name = "HostStore", frozen)]
#[derive(Clone)]
pub(crate) struct PyHostStore {
    pub(crate) inner: Arc<HostStore>,
}

#[pymethods]
impl PyHostStore {
    #[new]
    #[pyo3(signature = (
        runtime,
        max_pinned_bytes = None,
        max_pageable_bytes = None,
        chunk_bytes = DEFAULT_CHUNK_BYTES,
        direct_io = true
    ))]
    fn new(
        runtime: &PyGpuRuntime,
        max_pinned_bytes: Option<usize>,
        max_pageable_bytes: Option<usize>,
        chunk_bytes: usize,
        direct_io: bool,
    ) -> PyResult<Self> {
        let (default_pinned, default_pageable) = resolve_default_ram_budgets();
        let config = HostStoreConfig {
            max_pinned_bytes: max_pinned_bytes.unwrap_or(default_pinned),
            max_pageable_bytes: max_pageable_bytes.unwrap_or(default_pageable),
            chunk_bytes,
            direct_io,
        };
        let inner = HostStore::new(runtime.inner.clone(), config).map_err(to_python_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[pyo3(signature = (file_tensor, deduplicate = false))]
    fn register_file_tensor(&self, file_tensor: &PyFileTensor, deduplicate: bool) -> PyResult<u64> {
        self.inner
            .register_file_tensor(&file_tensor.inner, deduplicate)
            .map(|id| id.0)
            .map_err(to_python_error)
    }

    fn register_cpu_pointer(
        &self,
        py: Python<'_>,
        pointer: usize,
        size_bytes: usize,
    ) -> PyResult<u64> {
        validate_host_pointer_range(pointer, size_bytes)?;
        let host = self.inner.clone();
        py.detach(move || {
            // SAFETY: `validate_host_pointer_range` checked non-null, non-wrapping, and `<= isize::MAX`;
            // Python caller passes `data_ptr()` and `nbytes` of a live contiguous CPU tensor.
            let data = unsafe { slice_host(pointer, size_bytes) }.to_vec();
            host.register_entry(EntryBacking::Memory(Arc::new(data)))
                .map(|id| id.0)
        })
        .map_err(to_python_error)
    }

    fn register_packed_record(
        &self,
        py: Python<'_>,
        record_stride_bytes: usize,
        file_fields: Vec<(usize, PyRef<'_, PyFileTensor>)>,
        memory_fields: Vec<(usize, usize, usize)>,
    ) -> PyResult<u64> {
        if record_stride_bytes > isize::MAX as usize {
            return Err(PyValueError::new_err(format!(
                "entry byte size ({record_stride_bytes}) exceeds isize::MAX"
            )));
        }
        for &(record_offset, pointer, size_bytes) in &memory_fields {
            validate_host_pointer_range(pointer, size_bytes)?;
            let end = record_offset
                .checked_add(size_bytes)
                .ok_or_else(|| PyValueError::new_err("packed field offset + nbytes overflowed"))?;
            if end > record_stride_bytes {
                return Err(PyValueError::new_err(format!(
                    "packed field range [{record_offset}..{end}) exceeds record_stride_bytes {record_stride_bytes}"
                )));
            }
        }
        let mut fields = Vec::with_capacity(file_fields.len() + memory_fields.len());
        for (record_offset, file_tensor) in file_fields {
            let nbytes = usize::try_from(file_tensor.inner.nbytes).map_err(|_| {
                PyValueError::new_err("packed field nbytes exceeds addressable memory")
            })?;
            let limit_offset = record_offset
                .checked_add(nbytes)
                .ok_or_else(|| PyValueError::new_err("packed field exceeds record_stride_bytes"))?;
            if limit_offset > record_stride_bytes {
                return Err(PyValueError::new_err(format!(
                    "packed field range [{record_offset}..{limit_offset}) exceeds record_stride_bytes {record_stride_bytes}"
                )));
            }
            let mut cursor = record_offset;
            for segment in file_tensor.inner.segments.iter() {
                let segment_bytes = usize::try_from(segment.nbytes).map_err(|_| {
                    PyValueError::new_err("file tensor nbytes exceeds addressable memory")
                })?;
                let next = cursor
                    .checked_add(segment_bytes)
                    .ok_or_else(|| PyValueError::new_err("packed segment offset overflowed"))?;
                if next > limit_offset {
                    return Err(PyValueError::new_err("packed segment exceeds field nbytes"));
                }
                fields.push(PackedField {
                    record_offset: cursor,
                    nbytes: segment_bytes,
                    source: PackedFieldSource::File {
                        fingerprint: Arc::clone(&segment.fingerprint),
                        layout: segment.layout.clone(),
                        nbytes: segment_bytes,
                    },
                });
                cursor = next;
            }
        }
        let host = Arc::clone(&self.inner);
        py.detach(move || {
            for (record_offset, pointer, size_bytes) in memory_fields {
                // SAFETY: `validate_host_pointer_range` checked non-null, non-wrapping, and
                // `<= isize::MAX`; Python caller keeps every contiguous CPU source tensor alive
                // in a local list across this synchronous call.
                let data = unsafe { slice_host(pointer, size_bytes) }.to_vec();
                fields.push(PackedField {
                    record_offset,
                    nbytes: size_bytes,
                    source: PackedFieldSource::Memory(Arc::new(data)),
                });
            }
            host.register_entry(EntryBacking::PackedRecord {
                record_stride_bytes,
                fields,
            })
            .map(|id| id.0)
        })
        .map_err(to_python_error)
    }

    fn unregister_entry(&self, py: Python<'_>, entry_id: u64) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.unregister_entry(EntryId(entry_id)))
            .map_err(to_python_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        entry_ids,
        destination_gpu_pointers,
        stream,
        device_id = None,
        pinned_only = false,
        guard = None,
        keep_alive = None,
        synchronize = false
    ))]
    fn transfer_batch_to_gpu(
        &self,
        py: Python<'_>,
        entry_ids: Vec<u64>,
        destination_gpu_pointers: Vec<usize>,
        stream: usize,
        device_id: Option<i32>,
        pinned_only: bool,
        guard: Option<&PyEntryGuard>,
        keep_alive: Option<Vec<Py<PyAny>>>,
        synchronize: bool,
    ) -> PyResult<Option<u64>> {
        let resolved_device = self
            .inner
            .resolve_device_id(device_id)
            .map_err(to_python_error)?;
        if let Some(entry_guard) = guard {
            entry_guard.validate_owner(&self.inner, resolved_device)?;
        } else if !synchronize
            && keep_alive
                .as_ref()
                .is_some_and(|objects| !objects.is_empty())
        {
            return Err(PyValueError::new_err(
                "keep_alive on an async transfer_batch_to_gpu requires a guard",
            ));
        }
        let host = Arc::clone(&self.inner);
        let ids: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        let (result, sync_failed, post_sync) = py.detach(move || {
            let sync_failed = AtomicBool::new(false);
            // SAFETY: Python caller passes live destination GPU allocations of sufficient size
            // for each entry in `ids` and a valid stream handle belonging to `resolved_device`.
            let res = unsafe {
                host.transfer_batch_to_gpu_checked(
                    &ids,
                    &destination_gpu_pointers,
                    StreamHandle(stream),
                    Some(resolved_device),
                    Some(&sync_failed),
                    pinned_only,
                )
            };
            let post_sync = if synchronize
                && let Ok(Some(ticket)) = res
                && ticket > 0
            {
                Some(host.synchronize_ticket(ticket, Some(resolved_device)))
            } else {
                None
            };
            (res, sync_failed.load(Ordering::Acquire), post_sync)
        });
        if sync_failed {
            // Tier-1 leak-over-UAF: fallback stream synchronization failed so the GPU may still
            // reference `HostStore` pinned/staging memory and caller destination buffers.
            if let Some(entry_guard) = guard {
                entry_guard.leak_guard();
            }
            std::mem::forget(Arc::clone(&self.inner));
            if let Some(objects) = keep_alive {
                std::mem::forget(objects);
            }
            return result.map_err(to_python_error);
        }
        match (result, post_sync) {
            (Ok(Some(ticket)), Some(Ok(()))) => {
                if let Some(entry_guard) = guard {
                    entry_guard.clear_completed_stream(resolved_device, stream as u64, ticket);
                }
                Ok(Some(0))
            }
            (Ok(Some(ticket)), Some(Err(sync_error))) => {
                // Tier-1 leak-over-UAF: H2D DMA was submitted with `ticket`, so either anchor it
                // atomically on `guard` or leak backing + destinations before returning the error.
                if let Some(entry_guard) = guard {
                    entry_guard.record_ticket_inner(
                        resolved_device,
                        stream as u64,
                        ticket,
                        keep_alive,
                    );
                } else {
                    std::mem::forget(Arc::clone(&self.inner));
                    if let Some(objects) = keep_alive {
                        std::mem::forget(objects);
                    }
                }
                Err(to_python_error(sync_error))
            }
            (Ok(Some(ticket)), None) => {
                if ticket > 0
                    && let Some(entry_guard) = guard
                {
                    entry_guard.record_ticket_inner(
                        resolved_device,
                        stream as u64,
                        ticket,
                        keep_alive,
                    );
                }
                Ok(Some(ticket))
            }
            (other, _) => other.map_err(to_python_error),
        }
    }

    fn is_all_pinned(&self, py: Python<'_>, entry_ids: Vec<u64>) -> bool {
        let host = Arc::clone(&self.inner);
        let ids: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        py.detach(move || host.is_all_pinned(&ids))
    }

    fn cool_entries(&self, py: Python<'_>, entry_ids: Vec<u64>) {
        let host = self.inner.clone();
        let ids: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        py.detach(move || host.cool_entries(&ids));
    }

    fn reserve_pinned_for(&self, py: Python<'_>, entry_ids: Vec<u64>) {
        let host = self.inner.clone();
        let ids: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        py.detach(move || host.reserve_pinned_for(&ids));
    }

    fn get_entry_bytes(&self, entry_id: u64) -> PyResult<usize> {
        self.inner
            .get_entry_bytes(EntryId(entry_id))
            .map_err(to_python_error)
    }

    fn read_cpu_region(
        &self,
        py: Python<'_>,
        entry_ids: Vec<u64>,
        destination_offsets: Vec<usize>,
        destination_pointer: usize,
        destination_bytes: usize,
    ) -> PyResult<()> {
        let targets = build_entry_targets(entry_ids, destination_offsets)?;
        validate_host_pointer_range(destination_pointer, destination_bytes)?;
        let host = self.inner.clone();
        py.detach(move || {
            // SAFETY: `validate_host_pointer_range` checked non-null (when `destination_bytes > 0`),
            // non-wrapping, and `<= isize::MAX`; caller keeps the exclusively writable contiguous
            // CPU buffer alive across this synchronous call, and `read_cpu_region_raw` validates
            // every target bound and disjointness before writing only each target sub-range.
            unsafe {
                host.read_cpu_region_raw(
                    destination_pointer as *mut u8,
                    destination_bytes,
                    &targets,
                )
            }
        })
        .map_err(to_python_error)
    }

    #[pyo3(signature = (ticket, device_id = None))]
    fn synchronize_ticket(
        &self,
        py: Python<'_>,
        ticket: u64,
        device_id: Option<i32>,
    ) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.synchronize_ticket(ticket, device_id))
            .map_err(to_python_error)
    }

    fn set_budgets(
        &self,
        py: Python<'_>,
        max_pinned_bytes: usize,
        max_pageable_bytes: usize,
    ) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.set_budgets(max_pinned_bytes, max_pageable_bytes))
            .map_err(to_python_error)
    }

    fn clear_idle(&self, py: Python<'_>) -> PyResult<()> {
        let host = self.inner.clone();
        py.detach(move || host.clear_idle())
            .map_err(to_python_error)
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let stats = self.inner.stats();
        PyTuple::new(
            py,
            [
                stats.pinned_used_bytes as u64,
                stats.pinned_reserved_bytes as u64,
                stats.pageable_used_bytes as u64,
                stats.pageable_reserved_bytes as u64,
                stats.max_pinned_bytes as u64,
                stats.max_pageable_bytes as u64,
                stats.num_pinned_entries as u64,
                stats.num_pageable_entries as u64,
                stats.pinned_hits,
                stats.pageable_hits,
                stats.disk_reads,
                stats.promotions,
                stats.demotions,
            ],
        )
    }
}

// --- EntryGuard (RAII DMA ticket + private HostStore entry teardown) --------

#[derive(Default)]
struct StreamPending {
    max_ticket: u64,
    retained: VecDeque<(u64, Vec<Py<PyAny>>)>,
}

impl StreamPending {
    fn push_retained(&mut self, ticket: u64, objects: Vec<Py<PyAny>>) {
        if objects.is_empty() {
            return;
        }
        match self.retained.back_mut() {
            Some((last_ticket, last_objects)) if *last_ticket == ticket => {
                last_objects.extend(objects);
            }
            Some((last_ticket, _)) if *last_ticket < ticket => {
                self.retained.push_back((ticket, objects));
            }
            None => {
                self.retained.push_back((ticket, objects));
            }
            _ => {
                // Out-of-order `py.detach` return on the same `(device_id, stream)`: keep
                // `retained` sorted ascending by ticket so `prune_up_to` pops every completed
                // prefix accurately.
                let index = self
                    .retained
                    .partition_point(|(batch_ticket, _)| *batch_ticket < ticket);
                if let Some((existing_ticket, existing_objects)) = self.retained.get_mut(index)
                    && *existing_ticket == ticket
                {
                    existing_objects.extend(objects);
                } else {
                    self.retained.insert(index, (ticket, objects));
                }
            }
        }
    }

    fn prune_up_to(&mut self, ticket: u64, dropped: &mut Vec<Py<PyAny>>) {
        while self
            .retained
            .front()
            .is_some_and(|(batch_ticket, _)| *batch_ticket <= ticket)
        {
            if let Some((_, objects)) = self.retained.pop_front() {
                dropped.extend(objects);
            }
        }
    }

    fn drain_all(&mut self, output: &mut Vec<Py<PyAny>>) {
        for (_, objects) in std::mem::take(&mut self.retained) {
            output.extend(objects);
        }
    }
}

struct EntryGuardState {
    owned_ids: HashSet<u64>,
    streams: HashMap<(i32, u64), StreamPending>,
}

/// RAII teardown guard for `ModelLoader` that owns pending DMA ticket tracking
/// + destination buffer retention and unregisters private `HostStore` entries
/// deterministically on `Drop` without Python `__del__` hooks.
#[pyclass(name = "EntryGuard", frozen)]
pub(crate) struct PyEntryGuard {
    store: Arc<HostStore>,
    device_id: Option<i32>,
    tier_group_id: u64,
    state: Mutex<EntryGuardState>,
}

impl PyEntryGuard {
    fn validate_owner(&self, store: &Arc<HostStore>, resolved_device: i32) -> PyResult<()> {
        if !Arc::ptr_eq(&self.store, store) {
            return Err(PyValueError::new_err(
                "guard does not belong to this HostStore",
            ));
        }
        if let Some(expected) = self.device_id
            && expected != resolved_device
        {
            return Err(PyValueError::new_err(format!(
                "guard device_id ({expected}) != transfer device_id ({resolved_device})"
            )));
        }
        Ok(())
    }

    fn prune_watermark_locked(
        streams: &mut HashMap<(i32, u64), StreamPending>,
        device_id: i32,
        watermark: u64,
        dropped: &mut Vec<Py<PyAny>>,
    ) {
        if watermark == 0 {
            return;
        }
        streams.retain(|&(entry_device, _), pending| {
            if entry_device != device_id {
                return true;
            }
            if pending.max_ticket <= watermark {
                pending.drain_all(dropped);
                false
            } else {
                pending.prune_up_to(watermark, dropped);
                true
            }
        });
    }

    fn prune_all_completed_watermarks(&self) {
        let devices: Vec<i32> = {
            let state = self.state.lock();
            if state.streams.is_empty() {
                return;
            }
            let mut devices: Vec<i32> = state
                .streams
                .keys()
                .map(|&(device_id, _)| device_id)
                .collect();
            devices.sort_unstable();
            devices.dedup();
            devices
        };
        let watermarks: Vec<(i32, u64)> = devices
            .into_iter()
            .filter_map(|device_id| {
                let watermark = self.store.get_completed_watermark(Some(device_id));
                (watermark > 0).then_some((device_id, watermark))
            })
            .collect();
        if watermarks.is_empty() {
            return;
        }
        let mut dropped: Vec<Py<PyAny>> = Vec::new();
        {
            let mut state = self.state.lock();
            for (device_id, watermark) in watermarks {
                Self::prune_watermark_locked(
                    &mut state.streams,
                    device_id,
                    watermark,
                    &mut dropped,
                );
            }
        }
        drop(dropped);
    }

    fn record_ticket_inner(
        &self,
        device_id: i32,
        stream: u64,
        ticket: u64,
        keep_alive: Option<Vec<Py<PyAny>>>,
    ) {
        if ticket == 0 {
            return;
        }
        let watermark = self.store.get_completed_watermark(Some(device_id));
        let mut dropped: Vec<Py<PyAny>> = Vec::new();
        {
            let mut state = self.state.lock();
            Self::prune_watermark_locked(&mut state.streams, device_id, watermark, &mut dropped);
            if ticket > watermark {
                let entry = state.streams.entry((device_id, stream)).or_default();
                if ticket > entry.max_ticket {
                    entry.max_ticket = ticket;
                }
                if let Some(objects) = keep_alive {
                    entry.push_retained(ticket, objects);
                }
            }
        }
        // Both `dropped` and any un-moved `keep_alive` (when `ticket <= watermark`) drop strictly
        // outside `self.state.lock()`.
        drop(dropped);
    }

    fn clear_completed_stream(&self, device_id: i32, stream: u64, ticket: u64) {
        if ticket == 0 {
            return;
        }
        let watermark = self.store.get_completed_watermark(Some(device_id));
        let mut dropped: Vec<Py<PyAny>> = Vec::new();
        {
            let mut state = self.state.lock();
            Self::clear_stream_up_to(
                &mut state.streams,
                (device_id, stream),
                ticket,
                &mut dropped,
            );
            Self::prune_watermark_locked(&mut state.streams, device_id, watermark, &mut dropped);
        }
        drop(dropped);
    }

    fn clear_stream_up_to(
        streams: &mut HashMap<(i32, u64), StreamPending>,
        key: (i32, u64),
        ticket: u64,
        dropped: &mut Vec<Py<PyAny>>,
    ) {
        let remove_stream = streams
            .get(&key)
            .is_some_and(|pending| pending.max_ticket <= ticket);
        if remove_stream {
            if let Some(mut pending) = streams.remove(&key) {
                pending.drain_all(dropped);
            }
        } else if let Some(pending) = streams.get_mut(&key) {
            pending.prune_up_to(ticket, dropped);
        }
    }

    fn synchronize_all_tickets(store: &HostStore, tickets: &[(i32, u64)]) -> bool {
        let mut all_ok = true;
        for &(device_id, ticket) in tickets {
            if store.synchronize_ticket(ticket, Some(device_id)).is_err() {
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

    pub(crate) fn leak_guard(&self) {
        let store = Arc::clone(&self.store);
        let owner_id = self.tier_group_id;
        run_detached_if_attached(move || store.clear_tier_groups(owner_id));
        let (had_entries_or_tickets, retained) = {
            let mut state = self.state.lock();
            let had = !state.owned_ids.is_empty() || !state.streams.is_empty();
            state.owned_ids.clear();
            let mut retained = Vec::new();
            for (_, mut pending) in state.streams.drain() {
                pending.drain_all(&mut retained);
            }
            (had, retained)
        };
        if had_entries_or_tickets || !retained.is_empty() {
            // Tier-1 leak-over-UAF: GPU quiescence failed during teardown, so disarm `Drop`
            // and retain `HostStore` + destination buffers rather than deadlocking on leaked
            // `EntryReadLease`s or freeing memory under active GPU work.
            std::mem::forget(Arc::clone(&self.store));
            std::mem::forget(retained);
        }
    }

    fn unregister_selected(&self, py: Python<'_>, filter: Option<Vec<u64>>) -> PyResult<()> {
        if filter.as_ref().is_some_and(Vec::is_empty) {
            return Ok(());
        }
        self.prune_all_completed_watermarks();
        let ids: Vec<u64> = {
            let mut state = self.state.lock();
            if !state.streams.is_empty() {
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
            self.state.lock().owned_ids.extend(failed);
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
            let mut state = self.state.lock();
            let mut tickets = Vec::with_capacity(state.streams.len());
            let mut retained = Vec::new();
            for ((device_id, _), mut pending) in state.streams.drain() {
                tickets.push((device_id, pending.max_ticket));
                pending.drain_all(&mut retained);
            }
            let ids: Vec<u64> = state.owned_ids.drain().collect();
            (tickets, ids, retained)
        };
        if tickets.is_empty() && ids.is_empty() {
            drop_python_objects_if_attached(retained);
            return;
        }

        let synchronize_ok = if tickets.is_empty() {
            true
        } else {
            let store = Arc::clone(&self.store);
            run_detached_if_attached(move || {
                Self::synchronize_all_tickets(store.as_ref(), &tickets)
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

        drop_python_objects_if_attached(retained);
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
    fn new(py: Python<'_>, store: &PyHostStore, device_id: Option<i32>) -> PyResult<Self> {
        if let Some(device) = device_id
            && device < 0
        {
            return Err(PyValueError::new_err(format!(
                "device_id must be >= 0, got {device}"
            )));
        }
        let inner = Arc::clone(&store.inner);
        let tier_group_id = py.detach(move || inner.allocate_tier_group_id());
        Ok(Self {
            store: Arc::clone(&store.inner),
            device_id,
            tier_group_id,
            state: Mutex::new(EntryGuardState {
                owned_ids: HashSet::new(),
                streams: HashMap::new(),
            }),
        })
    }

    #[pyo3(signature = (groups, num_prefetch_groups = 0))]
    fn set_tier_groups(&self, py: Python<'_>, groups: Vec<Vec<u64>>, num_prefetch_groups: usize) {
        let store = Arc::clone(&self.store);
        let owner_id = self.tier_group_id;
        let mapped: Vec<Vec<EntryId>> = groups
            .into_iter()
            .map(|group| group.into_iter().map(EntryId).collect())
            .collect();
        py.detach(move || store.set_tier_groups(owner_id, mapped, num_prefetch_groups));
    }

    fn clear_tier_groups(&self, py: Python<'_>) {
        let store = Arc::clone(&self.store);
        let owner_id = self.tier_group_id;
        py.detach(move || store.clear_tier_groups(owner_id));
    }

    fn prefetch_entries(&self, py: Python<'_>, entry_ids: Vec<u64>) {
        let store = Arc::clone(&self.store);
        let owner_id = self.tier_group_id;
        let device_id = self.device_id;
        if entry_ids.is_empty() {
            py.detach(move || store.clear_prefetch(owner_id));
            return;
        }
        let mapped: Vec<EntryId> = entry_ids.into_iter().map(EntryId).collect();
        py.detach(move || store.prefetch_entries(owner_id, &mapped, device_id));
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
        self.state.lock().owned_ids.extend(entry_ids);
    }

    fn unregister_entries(&self, py: Python<'_>, entry_ids: Vec<u64>) -> PyResult<()> {
        self.unregister_selected(py, Some(entry_ids))
    }

    fn unregister_all(&self, py: Python<'_>) -> PyResult<()> {
        self.clear_tier_groups(py);
        self.unregister_selected(py, None)
    }

    fn leak(&self) {
        self.leak_guard();
    }

    fn has_pending_tickets(&self) -> bool {
        self.prune_all_completed_watermarks();
        !self.state.lock().streams.is_empty()
    }

    fn drain_tickets(&self, py: Python<'_>) -> PyResult<()> {
        self.prune_all_completed_watermarks();
        let pending: Vec<((i32, u64), u64)> = {
            let state = self.state.lock();
            if state.streams.is_empty() {
                return Ok(());
            }
            state
                .streams
                .iter()
                .map(|(&key, stream_pending)| (key, stream_pending.max_ticket))
                .collect()
        };
        let store = Arc::clone(&self.store);
        let (succeeded, first_error) = py.detach(move || {
            let mut succeeded = Vec::with_capacity(pending.len());
            let mut first_error: Option<LoaderError> = None;
            for ((device_id, stream), ticket) in pending {
                match store.synchronize_ticket(ticket, Some(device_id)) {
                    Ok(()) => succeeded.push(((device_id, stream), ticket)),
                    Err(error) if first_error.is_none() => first_error = Some(error),
                    Err(_) => {}
                }
            }
            (succeeded, first_error)
        });
        if !succeeded.is_empty() {
            let mut dropped = Vec::new();
            {
                let mut state = self.state.lock();
                for (key, ticket) in succeeded {
                    Self::clear_stream_up_to(&mut state.streams, key, ticket, &mut dropped);
                }
            }
            drop(dropped);
        }
        match first_error {
            Some(error) => Err(to_python_error(error)),
            None => Ok(()),
        }
    }
}

// --- HostStateMap (RAII exclusive state directory) --------------------------

#[pyclass(name = "HostStateMap", frozen)]
pub(crate) struct PyHostStateMap {
    pub(crate) inner: Arc<HostStateMap>,
}

#[pymethods]
impl PyHostStateMap {
    #[new]
    #[pyo3(signature = (
        runtime,
        max_entries,
        entry_bytes,
        max_pinned_bytes = None,
        max_pageable_bytes = None
    ))]
    fn new(
        runtime: Option<&PyGpuRuntime>,
        max_entries: usize,
        entry_bytes: usize,
        max_pinned_bytes: Option<usize>,
        max_pageable_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let resolved_runtime = runtime.map(|rt| Arc::clone(&rt.inner));
        let inner = HostStateMap::new(
            resolved_runtime,
            max_entries,
            entry_bytes,
            max_pinned_bytes,
            max_pageable_bytes,
        )
        .map_err(to_python_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn max_entries(&self) -> usize {
        self.inner.max_entries()
    }

    #[getter]
    fn entry_bytes(&self) -> usize {
        self.inner.entry_bytes()
    }

    #[getter]
    fn num_entries(&self) -> usize {
        self.inner.num_entries()
    }

    #[getter]
    fn ram_bytes(&self) -> usize {
        self.inner.ram_bytes()
    }

    #[getter]
    fn pinned_ram_bytes(&self) -> usize {
        self.inner.pinned_ram_bytes()
    }

    #[getter]
    fn pageable_ram_bytes(&self) -> usize {
        self.inner.pageable_ram_bytes()
    }

    fn live_ids(&self) -> Vec<usize> {
        self.inner.live_ids()
    }

    fn reserve_pinned(&self, py: Python<'_>, num_entries: usize) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.reserve_pinned(num_entries));
    }

    fn release_pinned(&self, py: Python<'_>) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.release_pinned());
    }

    #[pyo3(signature = (ids, pointer, source_bytes, pageable = false))]
    fn put_batch_pointer(
        &self,
        py: Python<'_>,
        ids: Vec<usize>,
        pointer: usize,
        source_bytes: usize,
        pageable: bool,
    ) -> PyResult<Vec<usize>> {
        let entry_bytes = self.inner.entry_bytes();
        validate_state_batch(
            entry_bytes,
            ids.len(),
            pointer,
            source_bytes,
            "put_batch_pointer",
        )?;
        let map = Arc::clone(&self.inner);
        py.detach(move || -> Result<Vec<usize>, LoaderError> {
            // SAFETY: `validate_state_batch` verified bounds; caller keeps CPU buffer alive.
            let buffer = unsafe { slice_host(pointer, source_bytes) };
            map.put_batch(&ids, buffer, pageable)
        })
        .map_err(to_python_error)
    }

    fn read_batch_pointer(
        &self,
        py: Python<'_>,
        ids: Vec<usize>,
        destination_pointer: usize,
        destination_bytes: usize,
    ) -> PyResult<Vec<bool>> {
        let entry_bytes = self.inner.entry_bytes();
        validate_state_batch(
            entry_bytes,
            ids.len(),
            destination_pointer,
            destination_bytes,
            "read_batch_pointer",
        )?;
        let map = Arc::clone(&self.inner);
        py.detach(move || -> Result<Vec<bool>, LoaderError> {
            // SAFETY: `validate_state_batch` verified non-null (when `destination_bytes > 0`),
            // non-wrapping, `<= isize::MAX`, and exact byte length; caller keeps the exclusively
            // writable contiguous CPU buffer alive across this synchronous call, and
            // `read_batch_into_raw` writes via raw `*mut u8` without materializing `&mut [u8]`.
            unsafe {
                map.read_batch_into_raw(&ids, destination_pointer as *mut u8, destination_bytes)
            }
        })
        .map_err(to_python_error)
    }

    fn delete(&self, py: Python<'_>, ids: Vec<usize>) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.delete(&ids));
    }

    fn clear(&self, py: Python<'_>) {
        let map = Arc::clone(&self.inner);
        py.detach(move || map.clear());
    }
}

fn build_entry_targets(
    entry_ids: Vec<u64>,
    destination_offsets: Vec<usize>,
) -> PyResult<Vec<(EntryId, usize)>> {
    if entry_ids.len() != destination_offsets.len() {
        return Err(PyValueError::new_err(
            "entry_ids and destination_offsets must have the same length",
        ));
    }
    Ok(entry_ids
        .into_iter()
        .zip(destination_offsets)
        .map(|(entry_id, offset)| (EntryId(entry_id), offset))
        .collect())
}

fn validate_state_batch(
    entry_bytes: usize,
    num_entries: usize,
    pointer: usize,
    size_bytes: usize,
    operation: &str,
) -> PyResult<()> {
    let expected = num_entries
        .checked_mul(entry_bytes)
        .ok_or_else(|| PyValueError::new_err("batch byte length overflow"))?;
    if size_bytes != expected {
        return Err(PyValueError::new_err(format!(
            "{operation} size_bytes ({size_bytes}) != len(ids) * entry_bytes ({expected})"
        )));
    }
    validate_host_pointer_range(pointer, size_bytes)
}
