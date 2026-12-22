//! Mutable, non-discardable `EntryBacking::State` lifecycle and direct
//! zero-copy D2H write reservation for [`RamCache`].

use super::chunk_arena::ChunkSpan;
use super::eviction::EvictPolicy;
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
        let initial_freq = u8::from(!cooled);
        let (tier, span) = match self.alloc_for_state(
            nbytes,
            initial_freq,
            allow_new_pinned,
            gpu_api_allowed,
            exclude,
        )? {
            CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
            CacheStep::Done((tier, span)) => (tier, span),
        };
        let id = self.register(RegisteredEntry::new_state(
            nbytes,
            initial_freq,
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
            Some(reg) if reg.is_state() => reg.nbytes(),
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
        let dst_ptr = self.tier_mut(tier).arena.mut_ptr(span);
        // SAFETY: `&mut self` guarantees exclusive access to `span`, `entry` is idle,
        // and `span` holds at least `data.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, data.len()) };
        if let Some(reg) = self.registry.get_mut(&id) {
            reg.freq = if cooled { 0 } else { reg.freq.max(1) };
        }
        self.touch_lru(id);
        Ok(())
    }

    /// Copy the current bytes of a live `State` entry into `dst` (CPU read path).
    pub(in crate::host_store) fn read_state_into(
        &mut self,
        id: EntryId,
        dst: &mut [u8],
    ) -> Result<()> {
        let expected = match self.registry.get(&id) {
            Some(reg) if reg.is_state() => reg.nbytes(),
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
        if dst.len() != expected {
            return Err(LoaderError::InvalidArgument(format!(
                "state read buffer length ({}B) != registered length ({expected}B)",
                dst.len()
            )));
        }
        let (tier, span) = {
            let entry = self.cached.get(&id).ok_or_else(|| {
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
        let src_ptr = self.tier_ref(tier).arena.ptr(span);
        // SAFETY: `&mut self` keeps `span` live and immutable for `expected` bytes,
        // and `dst` is disjoint from `self`.
        unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), expected) };
        self.touch_lru(id);
        Ok(())
    }

    /// Reserve an existing mapped pinned span for direct zero-copy GPU D2H writes
    /// inside `MailboxStager` (zero GPU API calls, `allow_new_pinned = false`).
    ///
    /// The returned `EntryId` is held pinned with `active_readers = 1` until the caller
    /// calls either [`Self::commit_pinned_state_write`] (after `done_seq`) or
    /// [`Self::abort_pinned_state_write`] (if D2H was never issued or after `device_synchronize`).
    pub(in crate::host_store) fn reserve_pinned_state_write(
        &mut self,
        nbytes: usize,
        state_owner: u64,
        exclude: &[EntryId],
    ) -> Result<Option<(EntryId, u64)>> {
        if nbytes == 0 || !self.pinned.arena.has_mapped_chunk() {
            return Ok(None);
        }
        let mut span = self.pinned.arena.try_alloc_existing_mapped(nbytes);
        if span.is_none() {
            let pass1 = EvictPolicy {
                incoming_freq: 1,
                allow_zero_tie: false,
                allow_new_chunk: false,
                gpu_api_allowed: false,
                ignore_freq: false,
                discardable_only: false,
                exclude,
            };
            let pass2 = EvictPolicy {
                ignore_freq: true,
                discardable_only: true,
                ..pass1
            };
            for policy in [pass1, pass2] {
                if let CacheStep::Done(Some(sp)) =
                    self.alloc_in_tier(RamTier::Pinned, nbytes, policy, None)?
                {
                    if self.pinned.arena.mapped_device_ptr(sp).is_some() {
                        span = Some(sp);
                        break;
                    }
                    self.pinned.arena.free(sp);
                }
            }
        }
        let Some(span) = span else {
            return Ok(None);
        };
        let Some(dev_ptr) = self.pinned.arena.mapped_device_ptr(span) else {
            self.pinned.arena.free(span);
            return Ok(None);
        };
        let tail = span.alloc_len().saturating_sub(nbytes);
        if tail > 0 {
            let dst_ptr = self.pinned.arena.mut_ptr(span);
            // SAFETY: `span` was freshly allocated from `self.pinned.arena` (exclusively
            // owned under `&mut self`) and `nbytes + tail == span.alloc_len()`.
            unsafe { std::ptr::write_bytes(dst_ptr.add(nbytes), 0, tail) };
        }
        let id = self.register(RegisteredEntry::new_state(nbytes, 1, state_owner));
        self.register_cached_span(id, RamTier::Pinned, span, nbytes, true);
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.writing = true;
        }
        self.acquire_reader(id);
        Ok(Some((id, dev_ptr)))
    }

    /// Finalize a direct zero-copy D2H state write after GPU `done_seq` completes.
    pub(in crate::host_store) fn commit_pinned_state_write(&mut self, id: EntryId) {
        if let Some(entry) = self.cached.get_mut(&id) {
            entry.writing = false;
        }
        self.release_reader(id);
        self.touch_lru(id);
    }

    fn demote_deleted_state(&mut self, id: EntryId) {
        let mut untrack_len = 0usize;
        let mut drop_now = false;
        if let Some(entry) = self.cached.get_mut(&id) {
            if entry.is_state {
                entry.is_state = false;
                untrack_len = entry.span.alloc_len();
            }
            drop_now = entry.is_idle_no_gpu_api();
        }
        if untrack_len > 0 {
            self.untrack_state_accounting(untrack_len);
        }
        if drop_now {
            self.drop_cached(id);
        }
    }

    /// Abort and free a reserved zero-copy D2H state write (only safe before GPU
    /// receives the pointer or after `device_synchronize()`).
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
    fn alloc_for_state(
        &mut self,
        nbytes: usize,
        incoming_freq: u8,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<(RamTier, ChunkSpan)>> {
        let Some(aligned) = checked_align_span(nbytes) else {
            return Err(LoaderError::InvalidArgument(format!(
                "state entry byte size ({nbytes}) exceeds maximum aligned span"
            )));
        };
        let pin_max = self.pinned.arena.max_bytes();
        let page_max = self.pageable.arena.max_bytes();
        if aligned > pin_max && aligned > page_max {
            return Err(LoaderError::Capacity(format!(
                "state entry ({nbytes}B, aligned {aligned}B) exceeds HostStore tier budgets \
                 (max_pinned_bytes={pin_max}, max_pageable_bytes={page_max})"
            )));
        }

        // Pass 1: frequency-gated `pinned` -> `pageable`.
        // Pass 2: mandatory fallback — coldest idle discardable weights (`pageable` -> `pinned`).
        let pin_p1 = EvictPolicy {
            incoming_freq,
            allow_zero_tie: false,
            allow_new_chunk: allow_new_pinned && gpu_api_allowed,
            gpu_api_allowed,
            ignore_freq: false,
            discardable_only: false,
            exclude,
        };
        let page_p1 = EvictPolicy {
            incoming_freq,
            allow_zero_tie: incoming_freq == 0,
            allow_new_chunk: true,
            gpu_api_allowed,
            ignore_freq: false,
            discardable_only: true,
            exclude,
        };
        let attempts = [
            (RamTier::Pinned, pin_p1),
            (RamTier::Pageable, page_p1),
            (
                RamTier::Pageable,
                EvictPolicy {
                    ignore_freq: true,
                    discardable_only: true,
                    ..page_p1
                },
            ),
            (
                RamTier::Pinned,
                EvictPolicy {
                    ignore_freq: true,
                    discardable_only: true,
                    ..pin_p1
                },
            ),
        ];
        for (tier, policy) in attempts {
            match self.alloc_in_tier(tier, nbytes, policy, None)? {
                CacheStep::NeedPinnedChunk(cap) => return Ok(CacheStep::NeedPinnedChunk(cap)),
                CacheStep::Done(Some(span)) => return Ok(CacheStep::Done((tier, span))),
                CacheStep::Done(None) => {}
            }
        }

        Err(LoaderError::Capacity(format!(
            "HostStore capacity exhausted for {nbytes}B state entry \
             (pinned={}/{pin_max}, pageable={}/{page_max}, state={})",
            self.pinned.arena.used_bytes(),
            self.pageable.arena.used_bytes(),
            self.state_used_bytes,
        )))
    }
}
