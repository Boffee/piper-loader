//! RAII-owned exclusive state directory (`HostStateMap`) for `StateCache`.

use std::sync::Arc;

use parking_lot::Mutex;

use super::super::{EntryId, HostStore};
use crate::error::{LoaderError, Result};

/// RAII-owned exclusive mapping `item_id -> Option<EntryId>` for one `StateCache`.
///
/// Survives across `MailboxStager` close/reopen (`unload(preserve=True)` -> `load()`),
/// tracks exact logical host RAM usage (`count_live * entry_bytes`), and deterministically
/// deletes all owned `HostStore` state entries on `Drop` (eliminating Python `__del__`).
pub struct HostStateMap {
    pub(super) store: Arc<HostStore>,
    pub(super) max_entries: usize,
    pub(super) entry_bytes: usize,
    pub(super) entries: Mutex<Vec<Option<EntryId>>>,
}

impl HostStateMap {
    pub fn new(store: Arc<HostStore>, max_entries: usize, entry_bytes: usize) -> Result<Self> {
        if max_entries == 0 {
            return Err(LoaderError::InvalidArgument(
                "HostStateMap max_entries must be > 0".into(),
            ));
        }
        if entry_bytes == 0 || !entry_bytes.is_multiple_of(4) {
            return Err(LoaderError::InvalidArgument(format!(
                "HostStateMap entry_bytes ({entry_bytes}) must be a positive multiple of 4"
            )));
        }
        Ok(Self {
            store,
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

    #[must_use]
    pub fn num_entries(&self) -> usize {
        self.entries.lock().iter().filter(|e| e.is_some()).count()
    }

    #[must_use]
    pub fn ram_bytes(&self) -> usize {
        self.num_entries().saturating_mul(self.entry_bytes)
    }

    #[must_use]
    pub fn live_item_ids(&self) -> Vec<usize> {
        self.entries
            .lock()
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.is_some().then_some(i))
            .collect()
    }

    fn validate_item_buf(&self, item_id: usize, buf_len: usize, label: &str) -> Result<()> {
        if item_id >= self.max_entries {
            return Err(LoaderError::InvalidArgument(format!(
                "state item_id {item_id} out of range [0, {})",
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

    /// Insert or overwrite `item_id`'s host copy in `HostStore` (step-boundary operation).
    /// Returns `Ok(true)` if a new entry was inserted, or `Ok(false)` if an existing entry
    /// was overwritten in place.
    pub fn put_bytes(&self, item_id: usize, data: &[u8], cooled: bool) -> Result<bool> {
        self.validate_item_buf(item_id, data.len(), "payload")?;
        let existing = self.entries.lock()[item_id];
        if let Some(eid) = existing {
            self.store.overwrite_state(eid, data, cooled)?;
            return Ok(false);
        }
        let new_id = self.store.insert_state(data, cooled)?;
        let replaced = {
            let mut guard = self.entries.lock();
            guard[item_id].replace(new_id)
        };
        if let Some(old) = replaced {
            let _ = self.store.delete_state(old);
            return Ok(false);
        }
        Ok(true)
    }

    /// Non-destructively read `item_id`'s host copy into `dst`.
    /// Returns `Ok(false)` if `item_id` is not present in `HostStore`.
    pub fn read_bytes_into(&self, item_id: usize, dst: &mut [u8]) -> Result<bool> {
        self.validate_item_buf(item_id, dst.len(), "destination")?;
        let Some(eid) = self.entries.lock()[item_id] else {
            return Ok(false);
        };
        self.store.read_state_into(eid, dst)?;
        Ok(true)
    }

    /// Read `item_id`'s host copy into `dst` and delete it from `HostStore` (exclusive restore).
    /// Returns `Ok(false)` if `item_id` is not present in `HostStore`.
    pub fn take_bytes_into(&self, item_id: usize, dst: &mut [u8]) -> Result<bool> {
        self.validate_item_buf(item_id, dst.len(), "destination")?;
        let Some(eid) = self.entries.lock()[item_id] else {
            return Ok(false);
        };
        self.store.read_state_into(eid, dst)?;
        let removed = {
            let mut guard = self.entries.lock();
            if guard[item_id] == Some(eid) {
                guard[item_id].take()
            } else {
                None
            }
        };
        if let Some(rem) = removed {
            self.store.delete_state(rem)?;
        }
        Ok(true)
    }

    /// Delete specific logical item IDs from this map and `HostStore` (e.g. rollback on partial save).
    pub fn delete_items(&self, item_ids: &[usize]) {
        let mut to_delete: Vec<EntryId> = Vec::new();
        {
            let mut guard = self.entries.lock();
            for &item_id in item_ids {
                if let Some(slot) = guard.get_mut(item_id)
                    && let Some(eid) = slot.take()
                {
                    to_delete.push(eid);
                }
            }
        }
        for eid in to_delete {
            let _ = self.store.delete_state(eid);
        }
    }

    /// Cool all live entries owned by this map (`freq = 0`) without moving bytes.
    pub fn cool_all(&self) {
        let ids: Vec<EntryId> = self.entries.lock().iter().flatten().copied().collect();
        if !ids.is_empty() {
            self.store.cool_entries(&ids);
        }
    }

    /// Delete all live entries owned by this map from `HostStore`.
    pub fn clear(&self) -> Result<()> {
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
        let mut first_err: Option<LoaderError> = None;
        for eid in ids {
            if let Err(e) = self.store.delete_state(eid)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for HostStateMap {
    fn drop(&mut self) {
        let _ = self.clear();
    }
}
