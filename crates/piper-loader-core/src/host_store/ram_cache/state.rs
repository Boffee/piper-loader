//! Mutable, non-discardable `EntryBacking::State` slab allocation and access
//! primitives for [`RamCache`] (backing `HostStateMap` coarse state slabs).

use super::chunk_arena::ChunkSpan;
use super::eviction::EvictionPolicy;
use super::{CacheStep, RamCache, RamTier};
use crate::error::{LoaderError, Result};
use crate::host_memory::checked_align_span;
use crate::host_store::{EntryId, RegisteredEntry};

impl RamCache {
    /// Allocate an opaque mutable, non-discardable `EntryBacking::State` slab in `pinned`
    /// or `pageable` RAM using the 2-pass mandatory state allocator (Pass 1 frequency-gated;
    /// Pass 2 evicts coldest idle discardable weights before returning `LoaderError::Capacity`).
    ///
    /// Slabs are NOT zero-filled: `HostStateMap` only exposes sub-slots after writing them.
    pub(in crate::host_store) fn allocate_state_slab(
        &mut self,
        slab_bytes: usize,
        cooled: bool,
        state_owner: u64,
        allow_new_pinned: bool,
        gpu_api_allowed: bool,
        exclude: &[EntryId],
    ) -> Result<CacheStep<EntryId>> {
        if slab_bytes == 0 {
            return Err(LoaderError::InvalidArgument(
                "state slab must be non-empty".into(),
            ));
        }
        if slab_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(format!(
                "state slab byte size ({slab_bytes}) exceeds isize::MAX"
            )));
        }
        let initial_frequency = u8::from(!cooled);
        let (tier, span) = match self.allocate_for_state(
            slab_bytes,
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
        let id = self.register(RegisteredEntry::build_state(
            slab_bytes,
            initial_frequency,
            state_owner,
        ));
        self.register_cached_span(id, tier, span, slab_bytes, true);
        Ok(CacheStep::Done(id))
    }

    /// Allocate a mapped pinned state slab from already-reserved chunks inside `MailboxStager`
    /// (zero GPU API calls, `allow_new_pinned = false`, zero tail zero-fill).
    pub(in crate::host_store) fn allocate_mapped_pinned_state_slab(
        &mut self,
        slab_bytes: usize,
        state_owner: u64,
        exclude: &[EntryId],
    ) -> Result<Option<(EntryId, u64)>> {
        if slab_bytes == 0 || !self.pinned.arena.has_mapped_chunk() {
            return Ok(None);
        }
        let mut span = self.pinned.arena.try_allocate_existing_mapped(slab_bytes);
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
                    self.allocate_in_tier(RamTier::Pinned, slab_bytes, policy, None)?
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
        let id = self.register(RegisteredEntry::build_state(slab_bytes, 1, state_owner));
        self.register_cached_span(id, RamTier::Pinned, span, slab_bytes, true);
        Ok(Some((id, device_pointer)))
    }

    /// Whether at least one pinned chunk exposes a verified mapped GPU device pointer.
    #[inline]
    pub(in crate::host_store) fn has_mapped_pinned_chunk(&self) -> bool {
        self.pinned.arena.has_mapped_chunk()
    }

    /// Return the UVA mapped device base pointer if `id` is currently resident in a mapped
    /// pinned chunk (O(1), zero mutations).
    #[inline]
    pub(in crate::host_store) fn lookup_mapped_pinned_device_pointer(
        &self,
        id: EntryId,
    ) -> Option<u64> {
        let entry = self.cached.get(&id)?;
        (entry.tier == RamTier::Pinned)
            .then(|| self.pinned.arena.get_mapped_device_pointer(entry.span))
            .flatten()
    }

    fn require_state_slab_bytes(&self, id: EntryId) -> Result<usize> {
        match self.registry.get(&id) {
            Some(registered) if registered.is_state() => Ok(registered.nbytes()),
            Some(_) => Err(LoaderError::InvalidArgument(format!(
                "EntryId {} is not a mutable state slab",
                id.0
            ))),
            None => Err(LoaderError::InvalidArgument(format!(
                "unknown EntryId {}",
                id.0
            ))),
        }
    }

    /// Resolve a live state slab's readable host base pointer and byte length while holding
    /// `RamCache` lock, touching LRU once per slab.
    ///
    /// Pointer remains valid while `RamCache` stays locked without intervening allocations,
    /// evictions, or deletions.
    pub(in crate::host_store) fn resolve_readable_state_slab(
        &mut self,
        id: EntryId,
    ) -> Result<(*const u8, usize)> {
        let slab_bytes = self.require_state_slab_bytes(id)?;
        let (tier, span) = self
            .cached
            .get(&id)
            .map(|entry| (entry.tier, entry.span))
            .ok_or_else(|| {
                LoaderError::State(format!("state EntryId {} is missing from RamCache", id.0))
            })?;
        let base = self.get_tier(tier).arena.get_pointer(span);
        self.touch_lru(id);
        Ok((base, slab_bytes))
    }

    /// Resolve an idle state slab's writable host base pointer and byte length while holding
    /// `RamCache` lock, updating `frequency` (when `cooled` is `Some(_)`) and touching LRU once
    /// per slab.
    ///
    /// Pointer remains valid while `RamCache` stays locked without intervening allocations,
    /// evictions, or deletions.
    pub(in crate::host_store) fn resolve_writable_state_slab(
        &mut self,
        id: EntryId,
        cooled: Option<bool>,
        gpu_api_allowed: bool,
    ) -> Result<(*mut u8, usize)> {
        let slab_bytes = self.require_state_slab_bytes(id)?;
        let (tier, span) = {
            let entry = self.cached.get_mut(&id).ok_or_else(|| {
                LoaderError::State(format!("state EntryId {} is missing from RamCache", id.0))
            })?;
            if !entry.is_idle_mode(gpu_api_allowed)? {
                return Err(LoaderError::State(format!(
                    "state EntryId {} is busy and cannot be overwritten",
                    id.0
                )));
            }
            (entry.tier, entry.span)
        };
        let base = self.get_tier_mut(tier).arena.get_mut_pointer(span);
        if let Some(is_cooled) = cooled
            && let Some(registered) = self.registry.get_mut(&id)
        {
            registered.frequency = if is_cooled {
                0
            } else {
                registered.frequency.max(1)
            };
        }
        self.touch_lru(id);
        Ok((base, slab_bytes))
    }

    /// Delete a `State` slab with zero GPU API calls.
    ///
    /// Always removes `id` from `self.registry` once verified as `State` so any transiently
    /// non-idle slab immediately becomes unregistered/discardable (never leaking as a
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
        let drop_now = if let Some(entry) = self.cached.get_mut(&id) {
            entry.is_state = false;
            entry.is_idle_no_gpu_api()
        } else {
            false
        };
        if drop_now {
            self.evict_cached(id);
        }
        true
    }

    /// Two-pass mandatory allocator for non-discardable `State` slabs:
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
                "state slab byte size ({nbytes}) exceeds maximum aligned span"
            )));
        };
        let pinned_max = self.pinned.arena.max_bytes();
        let pageable_max = self.pageable.arena.max_bytes();
        if aligned > pinned_max && aligned > pageable_max {
            return Err(LoaderError::Capacity(format!(
                "state slab ({nbytes}B, aligned {aligned}B) exceeds HostStore tier budgets \
                 (max_pinned_bytes={pinned_max}, max_pageable_bytes={pageable_max})"
            )));
        }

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
            "HostStore capacity exhausted for {nbytes}B state slab \
             (pinned={}/{pinned_max}, pageable={}/{pageable_max}, state={})",
            self.pinned.arena.used_bytes(),
            self.pageable.arena.used_bytes(),
            self.state_used_bytes,
        )))
    }
}
