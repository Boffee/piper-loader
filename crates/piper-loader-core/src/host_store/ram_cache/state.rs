//! Mutable, non-discardable `EntryBacking::State` lifecycle and direct
//! zero-copy D2H write reservation for [`RamCache`].

use super::chunk_arena::ChunkSpan;
use super::eviction::EvictionPolicy;
use super::{CacheStep, RamCache, RamTier};
use crate::error::{LoaderError, Result};
use crate::host_memory::checked_align_span;
use crate::host_store::{EntryId, RegisteredEntry};

impl RamCache {
    /// Insert a new mutable, non-discardable `EntryBacking::State` entry into `pinned`
    /// or `pageable` RAM using the 2-pass mandatory state allocator (Pass 1 frequency-gated;
    /// Pass 2 evicts coldest idle discardable weights before returning `LoaderError::Capacity`).
    pub(in crate::host_store) fn insert_state(
        &mut self,
        data: &[u8],
        cooled: bool,
        state_owner: u64,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<EntryId>> {
        let nbytes = data.len();
        if nbytes == 0 {
            return Err(LoaderError::InvalidArgument(
                "state entry must be non-empty".into(),
            ));
        }
        if nbytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "state entry byte size ({nbytes}) exceeds isize::MAX"
            )));
        }
        let initial_frequency = u8::from(!cooled);
        let (tier, span) = match self.allocate_for_state(
            nbytes,
            initial_frequency,
            allow_new_pinned,
            gpu_api_allowed,
            exclude,
        )? {
            CacheStep::NeedPinnedChunk(capacity) => {
                return Ok(CacheStep::NeedPinnedChunk(capacity));
            }
            CacheStep::Done((tier, span)) => (tier, span),
        };
        let id = self.register(RegisteredEntry::create_state(
            nbytes,
            initial_frequency,
            state_owner,
        ));
        self.write_cached_slice(id, tier, span, data);
        Ok(CacheStep::Done(id))
    }

    /// Overwrite an existing idle `State` entry in place without reallocating its span.
    pub(in crate::host_store) fn overwrite_state(
        &mut self,
        id: EntryId,
        data: &[u8],
        cooled: bool,
        gpu_api_allowed: bool,
    ) -> Result<()> {
        let expected = match self.registry.get(&id) {
            Some(registered) if registered.is_state() => registered.nbytes(),
            Some(_) => {
                return Err(LoaderError::InvalidArgument(format!(
                    "EntryId {} is not a mutable state entry",
                    id.0
                )));
            }
            None => {
                return Err(LoaderError::InvalidArgument(format!(
                    "unknown EntryId {}",
                    id.0
                )));
            }
        };
        if data.len() != expected {
            return Err(LoaderError::InvalidArgument(format!(
                "state overwrite length ({}B) != registered length ({expected}B)",
                data.len()
            )));
        }
        let (tier, span) = {
            let entry = self.cached.get_mut(&id).ok_or_else(|| {
                LoaderError::State(format!("state EntryId {} is missing from RamCache", id.0))
            })?;
            if entry.writing || !entry.is_idle_mode(gpu_api_allowed)? {
                return Err(LoaderError::State(format!(
                    "state EntryId {} is busy and cannot be overwritten",
                    id.0
                )));
            }
            (entry.tier, entry.span)
        };
        let destination_pointer = self.get_tier_mut(tier).arena.get_mut_pointer(span);
        // SAFETY: `&mut self` guarantees exclusive access to `span`, `entry` is idle,
        // and `span` holds at least `data.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), destination_pointer, data.len()) };
        if let Some(registered) = self.registry.get_mut(&id) {
            registered.frequency = if cooled {
                0
            } else {
                registered.frequency.max(1)
            };
        }
        self.touch_lru(id);
        Ok(())
    }

    /// Copy the current bytes of a live `State` entry into `destination` (CPU read path).
    pub(in crate::host_store) fn read_state_into(
        &mut self,
        id: EntryId,
        destination: &mut [u8],
    ) -> Result<()> {
        let expected = match self.registry.get(&id) {
            Some(registered) if registered.is_state() => registered.nbytes(),
            Some(_) => {
                return Err(LoaderError::InvalidArgument(format!(
                    "EntryId {} is not a mutable state entry",
                    id.0
                )));
            }
            None => {
                return Err(LoaderError::InvalidArgument(format!(
                    "unknown EntryId {}",
                    id.0
                )));
            }
        };
        if destination.len() != expected {
            return Err(LoaderError::InvalidArgument(format!(
                "state read buffer length ({}B) != registered length ({expected}B)",
                destination.len()
            )));
        }
        let (tier, span) = {
            let entry = self.cached.get_mut(&id).ok_or_else(|| {
                LoaderError::State(format!("state EntryId {} is missing from RamCache", id.0))
            })?;
            if entry.writing {
                return Err(LoaderError::State(format!(
                    "state EntryId {} has an uncommitted GPU write in flight",
                    id.0
                )));
            }
            (entry.tier, entry.span)
        };
        let source_pointer = self.get_tier(tier).arena.get_pointer(span);
        // SAFETY: `&mut self` keeps `span` live and immutable for `expected` bytes,
        // and `destination` is disjoint from `self`.
        unsafe {
            std::ptr::copy_nonoverlapping(source_pointer, destination.as_mut_ptr(), expected)
        };
        self.touch_lru(id);
        Ok(())
    }

    /// Reserve an existing mapped pinned span for direct zero-copy GPU D2H writes
    /// inside `MailboxStager` (zero GPU API calls, `allow_new_pinned = false`).
    ///
    /// The returned `EntryId` is held pinned with `active_readers = 1` until the caller
    /// calls either [`Self::commit_pinned_state_write`] (after `done_sequence`) or
    /// [`Self::abort_pinned_state_write`] (if D2H was never issued or after `synchronize_device`).
    pub(in crate::host_store) fn reserve_pinned_state_write(
        &mut self,
        nbytes: usize,
        state_owner: u64,
        exclude: &[EntryId],
    ) -> Result<Option<(EntryId, u64)>> {
        if nbytes == 0 || !self.pinned.arena.has_mapped_chunk() {
            return Ok(None);
        }
        let mut span = self.pinned.arena.try_allocate_existing_mapped(nbytes);
        if span.is_none() {
            let pass1 = EvictionPolicy {
                incoming_frequency: 1,
                allow_zero_tie: false,
                allow_new_chunk: false,
                gpu_api_allowed: false,
                ignore_frequency: false,
                discardable_only: false,
                exclude,
            };
            let pass2 = EvictionPolicy {
                ignore_frequency: true,
                discardable_only: true,
                ..pass1
            };
            for policy in [pass1, pass2] {
                if let CacheStep::Done(Some(candidate_span)) =
                    self.allocate_in_tier(RamTier::Pinned, nbytes, policy, None)?
                {
                    if self
                        .pinned
                        .arena
                        .get_mapped_device_pointer(candidate_span)
                        .is_some()
                    {
                        span = Some(candidate_span);
                        break;
                    }
                    self.pinned.arena.free(candidate_span);
                }
            }
        }
        let Some(span) = span else {
            return Ok(None);
        };
        let Some(device_pointer) = self.pinned.arena.get_mapped_device_pointer(span) else {
            self.pinned.arena.free(span);
            return Ok(None);
        };
        let tail = span.allocated_bytes().saturating_sub(nbytes);
        if tail > 0 {
            let destination_pointer = self.pinned.arena.get_mut_pointer(span);
            // SAFETY: `span` was freshly allocated from `self.pinned.arena` (exclusively
            // owned under `&mut self`) and `nbytes + tail == span.allocated_bytes()`.
            unsafe { std::ptr::write_bytes(destination_pointer.add(nbytes), 0, tail) };
        }
        let id = self.register(RegisteredEntry::create_state(nbytes, 1, state_owner));
        self.register_cached_span(id, RamTier::Pinned, span, nbytes, true);
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.writing = true;
        }
        self.acquire_reader(id);
        Ok(Some((id, device_pointer)))
    }

    /// Finalize a direct zero-copy D2H state write after GPU `done_sequence` completes.
    pub(in crate::host_store) fn commit_pinned_state_write(&mut self, id: EntryId) {
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.writing = false;
        }
        self.release_reader(id);
        self.touch_lru(id);
    }

    fn demote_deleted_state(&mut self, id: EntryId) {
        let mut untrack_bytes = 0usize;
        let mut drop_now = false;
        if let Some(entry) = self.cached.get_mut(&id) {
            if entry.is_state {
                entry.is_state = false;
                untrack_bytes = entry.span.allocated_bytes();
            }
            drop_now = entry.is_idle_no_gpu_api();
        }
        if untrack_bytes > 0 {
            self.untrack_state_accounting(untrack_bytes);
        }
        if drop_now {
            self.evict_cached(id);
        }
    }

    /// Abort and free a reserved zero-copy D2H state write (only safe before GPU
    /// receives the pointer or after `synchronize_device()`).
    pub(in crate::host_store) fn abort_pinned_state_write(&mut self, id: EntryId) {
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.writing = false;
        }
        self.release_reader(id);
        self.registry.remove(&id);
        self.demote_deleted_state(id);
    }

    /// Delete a `State` entry with zero GPU API calls (used by `MailboxStager` on
    /// `promoted_mask == 1` after releasing its `EntryReadLease`).
    ///
    /// Always removes `id` from `self.registry` once verified as `State` so any transiently
    /// non-idle entry immediately becomes unregistered/discardable (never leaking as a
    /// permanent non-discardable orphan) and is reclaimed once its lease completes.
    pub(in crate::host_store) fn delete_state_no_gpu_api(&mut self, id: EntryId) -> bool {
        let is_state = self
            .registry
            .get(&id)
            .is_some_and(RegisteredEntry::is_state);
        if !is_state {
            return false;
        }
        self.registry.remove(&id);
        self.demote_deleted_state(id);
        true
    }

    /// Two-pass mandatory allocator for non-discardable `State` entries:
    /// - Pass 1 (frequency-gated): `pinned` -> `pageable`.
    /// - Pass 2 (mandatory fallback): evict coldest idle discardable weights
    ///   (`pageable` first, then `pinned`, ignoring `beats_victim`).
    fn allocate_for_state(
        &mut self,
        nbytes: usize,
        incoming_frequency: u8,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<(RamTier, ChunkSpan)>> {
        let Some(aligned) = checked_align_span(nbytes) else {
            return Err(LoaderError::InvalidArgument(format!(
                "state entry byte size ({nbytes}) exceeds maximum aligned span"
            )));
        };
        let pinned_max = self.pinned.arena.max_bytes();
        let pageable_max = self.pageable.arena.max_bytes();
        if aligned > pinned_max && aligned > pageable_max {
            return Err(LoaderError::Capacity(format!(
                "state entry ({nbytes}B, aligned {aligned}B) exceeds HostStore tier budgets \
                 (max_pinned_bytes={pinned_max}, max_pageable_bytes={pageable_max})"
            )));
        }

        // Pass 1: frequency-gated `pinned` -> `pageable`.
        // Pass 2: mandatory fallback — coldest idle discardable weights (`pageable` -> `pinned`).
        let pinned_pass1 = EvictionPolicy {
            incoming_frequency,
            allow_zero_tie: false,
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            ignore_frequency: false,
            discardable_only: false,
            exclude,
        };
        let pageable_pass1 = EvictionPolicy {
            incoming_frequency,
            allow_zero_tie: incoming_frequency == 0,
            allow_new_chunk: true,
            gpu_api_allowed,
            ignore_frequency: false,
            discardable_only: true,
            exclude,
        };
        let attempts = [
            (RamTier::Pinned, pinned_pass1),
            (RamTier::Pageable, pageable_pass1),
            (
                RamTier::Pageable,
                EvictionPolicy {
                    ignore_frequency: true,
                    discardable_only: true,
                    ..pageable_pass1
                },
            ),
            (
                RamTier::Pinned,
                EvictionPolicy {
                    ignore_frequency: true,
                    discardable_only: true,
                    ..pinned_pass1
                },
            ),
        ];
        for (tier, policy) in attempts {
            match self.allocate_in_tier(tier, nbytes, policy, None)? {
                CacheStep::NeedPinnedChunk(capacity) => {
                    return Ok(CacheStep::NeedPinnedChunk(capacity));
                }
                CacheStep::Done(Some(span)) => return Ok(CacheStep::Done((tier, span))),
                CacheStep::Done(None) => {}
            }
        }

        Err(LoaderError::Capacity(format!(
            "HostStore capacity exhausted for {nbytes}B state entry \
             (pinned={}/{pinned_max}, pageable={}/{pageable_max}, state={})",
            self.pinned.arena.used_bytes(),
            self.pageable.arena.used_bytes(),
            self.state_used_bytes,
        )))
    }
}
