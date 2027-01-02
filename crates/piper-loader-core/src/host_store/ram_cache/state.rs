//! Internal storage, state-machine, accounting, and unpublished-span types for [`super::RamCache`].

use std::collections::VecDeque;
use std::sync::Arc;

use super::chunk_arena::{ChunkArena, ChunkSpan};
use crate::error::Result;
use crate::gpu_ffi::{PinnedHostRegion, StreamHandle};
use crate::host_memory::{AlignedRegion, resolve_aligned_size};
use crate::host_store::entry::{EntryId, PlacementHint, RegisteredEntry};
use crate::host_store::transfer_guard::TicketLease;
use crate::safetensors::FileTensorIdentity;
use crate::ticket_ring::TicketRing;

pub(in crate::host_store) const MAX_FREQUENCY: u8 = 7;
/// Priority buckets: `0` = rolling prefetch, `1..=8` = cached (`1 + frequency`).
pub(super) const PRIORITY_TABLE_LEN: usize = (MAX_FREQUENCY as usize) + 2;

pub(in crate::host_store) enum CacheStep<T> {
    Done(T),
    NeedPinnedChunk(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::host_store) enum RamTier {
    Pinned,
    Pageable,
}

#[cfg(test)]
pub(in crate::host_store) enum ReadOrBacking {
    Cached(Vec<u8>),
    Backing(RegisteredEntry),
}

pub(super) enum TierStorage {
    Pinned(ChunkSpan),
    Pageable(AlignedRegion),
}

impl TierStorage {
    #[inline]
    pub(super) const fn tier(&self) -> RamTier {
        match self {
            Self::Pinned(_) => RamTier::Pinned,
            Self::Pageable(_) => RamTier::Pageable,
        }
    }

    #[inline]
    pub(super) fn allocated_bytes(&self) -> usize {
        match self {
            Self::Pinned(span) => span.allocated_bytes(),
            Self::Pageable(region) => region.size_bytes(),
        }
    }
}

pub(super) struct CachedSpan {
    pub(super) storage: TierStorage,
    pub(super) nbytes: usize,
    pub(super) is_rolling_prefetch: bool,
    pub(super) in_flight: Vec<TicketLease>,
    pub(super) active_readers: u32,
    pub(super) leaked: bool,
    pub(super) lru_generation: u64,
}

impl CachedSpan {
    pub(super) fn new(
        storage: TierStorage,
        nbytes: usize,
        lru_generation: u64,
        is_rolling_prefetch: bool,
    ) -> Self {
        Self {
            storage,
            nbytes,
            is_rolling_prefetch,
            in_flight: Vec::new(),
            active_readers: 0,
            leaked: false,
            lru_generation,
        }
    }

    #[inline]
    pub(super) const fn tier(&self) -> RamTier {
        self.storage.tier()
    }

    #[inline]
    pub(super) fn allocated_bytes(&self) -> usize {
        self.storage.allocated_bytes()
    }

    pub(super) fn record_lease(
        &mut self,
        ring: &Arc<TicketRing>,
        stream: StreamHandle,
        ticket: u64,
    ) {
        if ticket == 0 {
            return;
        }
        if let Some(existing) = self.in_flight.iter_mut().find(|l| l.matches(ring, stream)) {
            existing.extend_ticket(ticket);
        } else {
            self.in_flight.push(TicketLease::new(ring, stream, ticket));
        }
        self.in_flight
            .retain(|l| l.matches(ring, stream) || !l.is_known_complete());
    }

    pub(super) fn is_idle(&mut self) -> Result<bool> {
        if self.active_readers > 0 || self.leaked {
            return Ok(false);
        }
        let mut i = 0;
        while i < self.in_flight.len() {
            if self.in_flight[i].is_complete()? {
                self.in_flight.swap_remove(i);
            } else {
                i += 1;
            }
        }
        Ok(self.in_flight.is_empty())
    }

    pub(super) fn is_idle_no_gpu_api(&mut self) -> bool {
        if self.active_readers > 0 || self.leaked {
            return false;
        }
        self.in_flight.retain(|l| !l.is_known_complete());
        self.in_flight.is_empty()
    }

    pub(super) fn is_idle_mode(&mut self, gpu_api_allowed: bool) -> Result<bool> {
        if gpu_api_allowed {
            self.is_idle()
        } else {
            Ok(self.is_idle_no_gpu_api())
        }
    }
}

pub(super) struct LiveEntry {
    pub(super) backing: RegisteredEntry,
    pub(super) placement: PlacementHint,
    pub(super) frequency: u8,
    pub(super) residency: Option<CachedSpan>,
    pub(super) dedup_key: Option<FileTensorIdentity>,
}

/// Unified per-entry state: `Live` (registered, optionally cached) vs `Unregistering`.
pub(super) enum EntryState {
    Live(LiveEntry),
    Unregistering(CachedSpan),
}

impl EntryState {
    #[inline]
    pub(super) fn live(&self) -> Option<&LiveEntry> {
        match self {
            Self::Live(entry) => Some(entry),
            Self::Unregistering(_) => None,
        }
    }

    #[inline]
    pub(super) fn live_mut(&mut self) -> Option<&mut LiveEntry> {
        match self {
            Self::Live(entry) => Some(entry),
            Self::Unregistering(_) => None,
        }
    }

    #[inline]
    pub(super) fn residency(&self) -> Option<&CachedSpan> {
        match self {
            Self::Live(entry) => entry.residency.as_ref(),
            Self::Unregistering(span) => Some(span),
        }
    }

    #[inline]
    pub(super) fn residency_mut(&mut self) -> Option<&mut CachedSpan> {
        match self {
            Self::Live(entry) => entry.residency.as_mut(),
            Self::Unregistering(span) => Some(span),
        }
    }

    /// Eviction priority bucket: `0` = rolling prefetch, `1..=8` = cached (`1 + frequency`).
    #[inline]
    pub(super) fn eviction_priority(&self) -> u8 {
        match self {
            Self::Live(entry) => match &entry.residency {
                Some(span) if span.is_rolling_prefetch => 0,
                _ => 1 + entry.frequency,
            },
            Self::Unregistering(span) => u8::from(!span.is_rolling_prefetch),
        }
    }
}

/// Lazy LRU queue + exact per-priority byte accounting (`0` = prefetch, `1..=8` = cached).
pub(super) struct TierAccounting {
    pub(super) lru: VecDeque<(EntryId, u64)>,
    pub(super) num_live: usize,
    pub(super) priority_bytes: [usize; PRIORITY_TABLE_LEN],
}

impl TierAccounting {
    pub(super) fn new() -> Self {
        Self {
            lru: VecDeque::new(),
            num_live: 0,
            priority_bytes: [0; PRIORITY_TABLE_LEN],
        }
    }

    pub(super) fn push_live(&mut self, id: EntryId, lru_gen: u64, bytes: usize, priority: u8) {
        self.lru.push_back((id, lru_gen));
        self.num_live += 1;
        self.priority_bytes[priority as usize] += bytes;
    }

    pub(super) fn remove_live(&mut self, bytes: usize, priority: u8) {
        self.num_live = self.num_live.saturating_sub(1);
        self.priority_bytes[priority as usize] =
            self.priority_bytes[priority as usize].saturating_sub(bytes);
    }

    pub(super) fn move_priority_bytes(&mut self, bytes: usize, old_priority: u8, new_priority: u8) {
        if old_priority != new_priority {
            self.priority_bytes[old_priority as usize] =
                self.priority_bytes[old_priority as usize].saturating_sub(bytes);
            self.priority_bytes[new_priority as usize] += bytes;
        }
    }

    #[inline]
    pub(super) fn eligible_bytes(&self, max_priority: u8) -> usize {
        self.priority_bytes[..=max_priority as usize].iter().sum()
    }

    pub(super) fn needs_compact(&self) -> bool {
        self.lru.len() > self.num_live.saturating_mul(2).max(64)
    }
}

pub(super) struct PinnedTier {
    pub(super) arena: ChunkArena,
    pub(super) accounting: TierAccounting,
    pub(super) retired: Vec<PinnedHostRegion>,
}

impl PinnedTier {
    pub(super) fn new(max_bytes: usize, aligned_chunk_bytes: usize) -> Self {
        Self {
            arena: ChunkArena::new(max_bytes, aligned_chunk_bytes),
            accounting: TierAccounting::new(),
            retired: Vec::new(),
        }
    }

    pub(super) fn trim_empty(&mut self) {
        self.arena.trim_empty_chunks(&mut self.retired);
    }
}

/// Byte-budgeted OS pageable tier backed by per-entry [`AlignedRegion`]s (zero fragmentation).
pub(super) struct PageableTier {
    pub(super) max_bytes: usize,
    pub(super) used_bytes: usize,
    pub(super) accounting: TierAccounting,
}

impl PageableTier {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            accounting: TierAccounting::new(),
        }
    }

    #[inline]
    pub(super) fn aligned_bytes_for(&self, nbytes: usize) -> Option<usize> {
        let (aligned, _) = resolve_aligned_size(nbytes).ok()?;
        (aligned <= self.max_bytes).then_some(aligned)
    }

    pub(super) fn try_allocate_within(
        &mut self,
        nbytes: usize,
        extra_headroom: usize,
    ) -> Result<Option<AlignedRegion>> {
        let Some(aligned) = self.aligned_bytes_for(nbytes) else {
            return Ok(None);
        };
        if self.used_bytes.saturating_add(aligned) > self.max_bytes.saturating_add(extra_headroom) {
            return Ok(None);
        }
        let region = AlignedRegion::allocate(nbytes)?;
        self.used_bytes += region.size_bytes();
        Ok(Some(region))
    }

    pub(super) fn release(&mut self, region: AlignedRegion) {
        self.used_bytes = self.used_bytes.saturating_sub(region.size_bytes());
        drop(region);
    }
}

/// Exclusively owned unpublished RAM span reserved for direct I/O outside `RamCache::lock()`.
pub(in crate::host_store) struct UnpublishedSpan {
    pub(in crate::host_store) id: EntryId,
    pub(super) storage: TierStorage,
    pub(in crate::host_store) nbytes: usize,
    pub(super) is_rolling_prefetch: bool,
    pub(in crate::host_store) destination: *mut u8,
    pub(in crate::host_store) registered: RegisteredEntry,
}

impl UnpublishedSpan {
    #[inline]
    pub(in crate::host_store) fn zero_alignment_tail(&self) {
        let tail = self.storage.allocated_bytes().saturating_sub(self.nbytes);
        if tail > 0 {
            // SAFETY: Exclusively owns `[0..allocated_bytes)` until committed or aborted.
            unsafe { std::ptr::write_bytes(self.destination.add(self.nbytes), 0, tail) };
        }
    }
}
