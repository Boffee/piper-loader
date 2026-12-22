//! RAII-owned exclusive state directory (`HostStateMap`) for `StateCache`.

use std::sync::Arc;

use parking_lot::Mutex;

use super::{EntryId, HostStore};
use crate::error::{LoaderError, Result};

/// RAII-owned exclusive mapping `entry_id -> Option<EntryId>` for one `StateCache`.
///
/// Survives across `MailboxStager` close/reopen (`unload(preserve=True)` -> `load()`),
/// tracks exact logical host RAM usage (`count_live * entry_bytes`), owns this cache's
/// cumulative pinned-chunk reservation on `HostStore`, and deterministically deletes all
/// owned `HostStore` state entries and reservations on `Drop` (eliminating Python `__del__`).
pub struct HostStateMap {
    pub(in crate::host_store) store: Arc<HostStore>,
    pub(in crate::host_store) res_id: u64,
    pub(in crate::host_store) max_entries: usize,
    pub(in crate::host_store) entry_bytes: usize,
    pub(in crate::host_store) entries: Mutex<Vec<Option<EntryId>>>,
}

impl HostStateMap {
    pub fn new(store: Arc<HostStore>, max_entries: usize, entry_bytes: usize) -> Result<Self> {
        if max_entries == 0 || max_entries > i32::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "HostStateMap max_entries ({max_entries}) must be in 1..={}",
                i32::MAX
            )));
        }
        if entry_bytes == 0 || !entry_bytes.is_multiple_of(4) {
            return Err(LoaderError::InvalidArgument(format!(
                "HostStateMap entry_bytes ({entry_bytes}) must be a positive multiple of 4"
            )));
        }
        let res_id = store.alloc_state_res_id();
        Ok(Self {
            store,
            res_id,
            max_entries,
            entry_bytes,
            entries: Mutex::new(vec![None; max_entries]),
        })
    }

    #[must_use]
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[must_use]
    pub const fn entry_bytes(&self) -> usize {
        self.entry_bytes
    }

    /// Declare how many entries this map may spill into `HostStore` while loaded in offloaded
    /// mode (`0` releases the reservation), cumulatively growing pinned chunks across all active
    /// `HostStateMap`s sharing `HostStore` so mailbox workers never OOM while budget remains.
    pub fn set_pinned_reservation(&self, num_entries: usize) {
        let clamped = num_entries.min(self.max_entries);
        self.store
            .set_state_reservation(self.res_id, self.entry_bytes, clamped);
    }

    #[must_use]
    pub fn num_entries(&self) -> usize {
        self.entries.lock().iter().filter(|e| e.is_some()).count()
    }

    #[must_use]
    pub fn ram_bytes(&self) -> usize {
        self.num_entries().saturating_mul(self.entry_bytes)
    }

    #[must_use]
    pub fn live_ids(&self) -> Vec<usize> {
        self.entries
            .lock()
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.is_some().then_some(i))
            .collect()
    }

    fn validate_entry_buf(&self, entry_id: usize, buf_len: usize, label: &str) -> Result<()> {
        if entry_id >= self.max_entries {
            return Err(LoaderError::InvalidArgument(format!(
                "state entry_id {entry_id} out of range [0, {})",
                self.max_entries
            )));
        }
        if buf_len != self.entry_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "state {label} length ({buf_len}B) != entry_bytes ({}B)",
                self.entry_bytes
            )));
        }
        Ok(())
    }

    /// Insert or overwrite `entry_id`'s host copy in `HostStore` (step-boundary operation).
    /// Returns `Ok(true)` if a new entry was inserted, or `Ok(false)` if an existing entry
    /// was overwritten in place.
    pub fn put_bytes(&self, entry_id: usize, data: &[u8], cooled: bool) -> Result<bool> {
        self.validate_entry_buf(entry_id, data.len(), "payload")?;
        let existing = self.entries.lock()[entry_id];
        if let Some(eid) = existing {
            self.store.overwrite_state(eid, data, cooled)?;
            return Ok(false);
        }
        let new_id = self.store.insert_state_owned(data, cooled, self.res_id)?;
        let replaced = {
            let mut guard = self.entries.lock();
            guard[entry_id].replace(new_id)
        };
        if let Some(old) = replaced {
            self.store.delete_states_nonblocking(&[old]);
            return Ok(false);
        }
        Ok(true)
    }

    /// Non-destructively read `entry_id`'s host copy into `dst`.
    /// Returns `Ok(false)` if `entry_id` is not present in `HostStore`.
    pub fn read_bytes_into(&self, entry_id: usize, dst: &mut [u8]) -> Result<bool> {
        self.validate_entry_buf(entry_id, dst.len(), "destination")?;
        let Some(eid) = self.entries.lock()[entry_id] else {
            return Ok(false);
        };
        self.store.read_state_into(eid, dst)?;
        Ok(true)
    }

    /// Delete specific logical entry IDs from this map and `HostStore`.
    pub fn delete(&self, ids: &[usize]) {
        let mut to_delete: Vec<EntryId> = Vec::new();
        {
            let mut guard = self.entries.lock();
            for &entry_id in ids {
                if let Some(slot) = guard.get_mut(entry_id)
                    && let Some(eid) = slot.take()
                {
                    to_delete.push(eid);
                }
            }
        }
        self.store.delete_states_nonblocking(&to_delete);
    }

    /// Cool all live entries owned by this map (`freq = 0`) without moving bytes.
    pub fn cool_all(&self) {
        let ids: Vec<EntryId> = self.entries.lock().iter().flatten().copied().collect();
        if !ids.is_empty() {
            self.store.cool_entries(&ids);
        }
    }

    /// Delete all live entries owned by this map from `HostStore`.
    pub fn clear(&self) {
        let ids: Vec<EntryId> = {
            let mut guard = self.entries.lock();
            let mut out = Vec::new();
            for slot in guard.iter_mut() {
                if let Some(eid) = slot.take() {
                    out.push(eid);
                }
            }
            out
        };
        self.store.delete_states_nonblocking(&ids);
    }
}

impl Drop for HostStateMap {
    fn drop(&mut self) {
        self.store.clear_state_reservation(self.res_id);
        self.clear();
    }
}
