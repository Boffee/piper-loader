#[cfg(test)]
mod tests;

use std::alloc::{Layout, alloc_zeroed};
use std::collections::VecDeque;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;

use crate::error::{LoaderError, Result};

/// Bucket sentinel (`0` = empty; occupied buckets store `slot + 1` in `1..=u32::MAX - 1`),
/// allowing all backing arrays (`payload`, `keys`, `frequencies`, `buckets`, `ghost`) to be
/// demand-zero allocated via `alloc_zeroed` with zero upfront page-fault stall.
const EMPTY_SLOT: u32 = 0;
const MAX_CAPACITY: usize = (u32::MAX - 1) as usize;
const GHOST_WAYS: usize = 4;
const GHOST_HASH_SALT: u64 = 0x517c_c1b7_2722_0a95;
/// 10× lower bound on per-row metadata bytes (`22.6 B/row`): for `c >= 10`,
/// `keys(8) + frequencies(1) + queue(4) + buckets(>=6) + ghost(>=3.6)`; for `1 <= c < 10`,
/// the fixed `+16 B` queue headroom and `buckets >= 4` keep total metadata strictly `> 22.6c`.
const MIN_METADATA_BYTES_X10: u128 = 226;

/// Observable statistics for [`S3FifoRowCache`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RowCacheStats {
    pub max_cached_rows: usize,
    pub num_cached_rows: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

#[inline]
const fn hash_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
const fn probe_distance(home: usize, position: usize, length: usize) -> usize {
    if position >= home {
        position - home
    } else {
        length - home + position
    }
}

/// Split `capacity` into `(small_capacity, main_capacity)`: full-table (`capacity >= max_rows`)
/// and single-slot caches bypass Small + Ghost completely; partial caches use 10% Small / 90% Main.
const fn split_capacities(capacity: usize, max_rows: usize) -> (usize, usize) {
    if capacity < 2 || capacity >= max_rows {
        (0, capacity)
    } else {
        let small = if capacity / 10 > 0 { capacity / 10 } else { 1 };
        (small, capacity - small)
    }
}

/// Open-addressing bucket count (`<= 66.7%` load factor, always `>= capacity + 1` so an
/// `EMPTY_SLOT` sentinel always exists, with no power-of-2 doubling cliffs).
fn compute_num_buckets(capacity: usize) -> Option<usize> {
    if capacity == 0 {
        return Some(0);
    }
    Some(
        capacity
            .checked_mul(3)?
            .div_ceil(2)
            .max(capacity.checked_add(1)?)
            .max(4),
    )
}

/// 4-way set-associative Ghost FIFO capacity (in `u32` fingerprints, sized to `main_capacity`).
const fn compute_num_ghost_slots(small_capacity: usize, main_capacity: usize) -> Option<usize> {
    if small_capacity == 0 || main_capacity == 0 {
        Some(0)
    } else {
        main_capacity.div_ceil(GHOST_WAYS).checked_mul(GHOST_WAYS)
    }
}

/// Strict total host RAM footprint (row bytes + keys + frequencies + queues + flat bucket table
/// + optional 4-way ghost FIFO) for a cache holding `capacity` rows of `row_bytes` bytes each.
fn estimated_total_bytes(capacity: usize, row_bytes: usize, max_rows: usize) -> Option<usize> {
    if capacity == 0 {
        return Some(0);
    }
    let buckets = compute_num_buckets(capacity)?;
    let (small_capacity, main_capacity) = split_capacities(capacity, max_rows);
    let ghost_slots = compute_num_ghost_slots(small_capacity, main_capacity)?;
    let data = capacity.checked_mul(row_bytes)?;
    let keys = capacity.checked_mul(std::mem::size_of::<u64>())?;
    let queues = capacity
        .checked_add(4)?
        .checked_mul(std::mem::size_of::<u32>())?;
    let index = buckets.checked_mul(std::mem::size_of::<u32>())?;
    let ghost = ghost_slots.checked_mul(std::mem::size_of::<u32>())?;
    data.checked_add(keys)?
        .checked_add(capacity)?
        .checked_add(queues)?
        .checked_add(index)?
        .checked_add(ghost)
}

/// Marker for primitive integer types whose all-zero bit pattern is valid.
///
/// # Safety
/// Every all-zero byte sequence of length `size_of::<Self>()` must be a valid value of `Self`.
unsafe trait Zeroable: Copy {}
// SAFETY: All-zero bit patterns are valid values for `u8`, `u32`, and `u64`.
unsafe impl Zeroable for u8 {}
// SAFETY: All-zero bit patterns are valid values for `u8`, `u32`, and `u64`.
unsafe impl Zeroable for u32 {}
// SAFETY: All-zero bit patterns are valid values for `u8`, `u32`, and `u64`.
unsafe impl Zeroable for u64 {}

/// Fallibly allocate a zero-initialized `Vec<T>` via `std::alloc::alloc_zeroed` so large buffers
/// receive OS demand-zero anonymous pages without an upfront single-threaded `memset` stall.
fn try_zeroed_vec<T: Zeroable>(length: usize, label: &str) -> Result<Vec<T>> {
    const { assert!(std::mem::size_of::<T>() > 0) };
    if length == 0 {
        return Ok(Vec::new());
    }
    let fail = || LoaderError::InvalidArgument(format!("row cache {label} allocation failed"));
    let layout = Layout::array::<T>(length).map_err(|_| fail())?;
    // SAFETY: `layout.size() > 0` because `length > 0` and `size_of::<T>() > 0`.
    let raw = unsafe { alloc_zeroed(layout) }.cast::<T>();
    if raw.is_null() {
        return Err(fail());
    }
    // SAFETY: `raw` was allocated by the global allocator with `Layout::array::<T>(length)`
    // (`size <= isize::MAX`, exact alignment `align_of::<T>()`), and all `length` elements are
    // zero-initialized which is valid for `T: Zeroable`.
    Ok(unsafe { Vec::from_raw_parts(raw, length, length) })
}

fn try_deque(capacity: usize, label: &str) -> Result<VecDeque<u32>> {
    let mut queue = VecDeque::new();
    queue.try_reserve_exact(capacity).map_err(|_| {
        LoaderError::InvalidArgument(format!("row cache {label} allocation failed"))
    })?;
    Ok(queue)
}

struct RowCacheStorage {
    payload: Vec<u8>,
    keys: Vec<u64>,
    frequencies: Vec<u8>,
    buckets: Vec<u32>,
    ghost: Vec<u32>,
    small: VecDeque<u32>,
    main: VecDeque<u32>,
}

impl RowCacheStorage {
    fn try_new(
        row_bytes: usize,
        capacity: usize,
        small_capacity: usize,
        main_capacity: usize,
    ) -> Result<Self> {
        let num_buckets = compute_num_buckets(capacity).ok_or_else(|| {
            LoaderError::InvalidArgument("row cache bucket size overflowed".into())
        })?;
        let data_bytes = capacity
            .checked_mul(row_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("row cache data size overflowed".into()))?;
        let ghost_slots =
            compute_num_ghost_slots(small_capacity, main_capacity).ok_or_else(|| {
                LoaderError::InvalidArgument("row cache ghost size overflowed".into())
            })?;
        Ok(Self {
            payload: try_zeroed_vec(data_bytes, "payload")?,
            keys: try_zeroed_vec(capacity, "keys")?,
            frequencies: try_zeroed_vec(capacity, "frequencies")?,
            buckets: try_zeroed_vec(num_buckets, "index")?,
            ghost: try_zeroed_vec(ghost_slots, "ghost")?,
            small: if small_capacity == 0 {
                VecDeque::new()
            } else {
                try_deque(small_capacity.saturating_add(1), "small queue")?
            },
            main: try_deque(main_capacity.saturating_add(1), "main queue")?,
        })
    }

    #[inline]
    fn ghost_location(&self, key: u64, hash_seed: u64) -> Option<(usize, u32)> {
        let num_sets = self.ghost.len() / GHOST_WAYS;
        if num_sets == 0 {
            return None;
        }
        let h = hash_u64(key ^ hash_seed ^ GHOST_HASH_SALT);
        let set_index = (((h as u128) * (num_sets as u128)) >> 64) as usize;
        let low = h as u32;
        let fingerprint = if low == 0 { 1 } else { low };
        Some((set_index * GHOST_WAYS, fingerprint))
    }

    #[inline]
    fn insert_ghost(&mut self, key: u64, hash_seed: u64, evictions: u64) {
        const { assert!(GHOST_WAYS >= 2) };
        let Some((base, fingerprint)) = self.ghost_location(key, hash_seed) else {
            return;
        };
        let set = &mut self.ghost[base..base + GHOST_WAYS];
        if set.contains(&fingerprint) {
            return;
        }
        if let Some(empty) = set.iter_mut().find(|entry| **entry == 0) {
            *empty = fingerprint;
        } else {
            // Alternate full-set eviction between the oldest and second-oldest way via aperiodic
            // popcount parity so overloaded 4-way sets cannot lock in a cyclic FIFO Belady loop.
            let victim = ((fingerprint ^ evictions.count_ones()) & 1) as usize;
            set.copy_within(victim + 1..GHOST_WAYS, victim);
            set[GHOST_WAYS - 1] = fingerprint;
        }
    }

    #[inline]
    fn take_ghost(&mut self, key: u64, hash_seed: u64) -> bool {
        let Some((base, fingerprint)) = self.ghost_location(key, hash_seed) else {
            return false;
        };
        let set = &mut self.ghost[base..base + GHOST_WAYS];
        if let Some(position) = set.iter().position(|&entry| entry == fingerprint) {
            set.copy_within(position + 1..GHOST_WAYS, position);
            set[GHOST_WAYS - 1] = 0;
            true
        } else {
            false
        }
    }

    #[inline]
    fn bucket_index(&self, key: u64, hash_seed: u64) -> usize {
        let h = hash_u64(key ^ hash_seed);
        (((h as u128) * (self.buckets.len() as u128)) >> 64) as usize
    }

    #[inline]
    fn lookup(&self, key: u64, hash_seed: u64) -> Option<u32> {
        let length = self.buckets.len();
        let mut position = self.bucket_index(key, hash_seed);
        loop {
            let encoded = self.buckets[position];
            if encoded == EMPTY_SLOT {
                return None;
            }
            let slot = encoded - 1;
            if self.keys[slot as usize] == key {
                return Some(slot);
            }
            position += 1;
            if position == length {
                position = 0;
            }
        }
    }

    #[inline]
    fn insert_bucket(&mut self, key: u64, slot: u32, hash_seed: u64) {
        let length = self.buckets.len();
        let mut position = self.bucket_index(key, hash_seed);
        while self.buckets[position] != EMPTY_SLOT {
            position += 1;
            if position == length {
                position = 0;
            }
        }
        self.buckets[position] = slot + 1;
    }

    fn remove_bucket(&mut self, key: u64, hash_seed: u64) {
        let length = self.buckets.len();
        let mut position = self.bucket_index(key, hash_seed);
        loop {
            let encoded = self.buckets[position];
            if encoded == EMPTY_SLOT {
                return;
            }
            if self.keys[(encoded - 1) as usize] == key {
                break;
            }
            position += 1;
            if position == length {
                position = 0;
            }
        }

        // Backward-shift subsequent entries in the cluster to preserve linear-probing chains
        // with zero tombstones.
        let mut hole = position;
        let mut current = if hole + 1 == length { 0 } else { hole + 1 };
        loop {
            let encoded = self.buckets[current];
            if encoded == EMPTY_SLOT {
                self.buckets[hole] = EMPTY_SLOT;
                return;
            }
            let home = self.bucket_index(self.keys[(encoded - 1) as usize], hash_seed);
            if probe_distance(home, hole, length) < probe_distance(home, current, length) {
                self.buckets[hole] = encoded;
                hole = current;
            }
            current += 1;
            if current == length {
                current = 0;
            }
        }
    }

    fn evict_small(
        &mut self,
        hash_seed: u64,
        main_capacity: usize,
        filled: &mut usize,
        evictions: &mut u64,
    ) -> u32 {
        let slot = self.small.pop_front().expect("Small queue non-empty");
        let s = slot as usize;
        if self.frequencies[s] > 0 {
            self.frequencies[s] = 0;
            if self.main.len() == main_capacity {
                let evicted = self.evict_main(hash_seed, evictions);
                self.main.push_back(slot);
                return evicted;
            }
            self.main.push_back(slot);
            let fresh = *filled as u32;
            *filled += 1;
            return fresh;
        }
        let evicted_key = self.keys[s];
        self.remove_bucket(evicted_key, hash_seed);
        self.insert_ghost(evicted_key, hash_seed, *evictions);
        *evictions += 1;
        slot
    }

    fn evict_main(&mut self, hash_seed: u64, evictions: &mut u64) -> u32 {
        loop {
            let slot = self.main.pop_front().expect("Main queue non-empty");
            let s = slot as usize;
            if self.frequencies[s] > 0 {
                self.frequencies[s] -= 1;
                self.main.push_back(slot);
            } else {
                let evicted_key = self.keys[s];
                self.remove_bucket(evicted_key, hash_seed);
                *evictions += 1;
                return slot;
            }
        }
    }
}

/// Strictly RAM-bounded, demand-zero `O(1)` S3-FIFO fixed-stride row cache.
///
/// - **Small FIFO (10% of slots):** absorbs one-hit cold scans without touching Main while
///   keeping scan pollution minimal.
/// - **Main FIFO (90% of slots):** retains multi-hit hot rows using 2-bit counters (`0..=3`).
/// - **Ghost FIFO (4-way set-associative `u32` fingerprints, sized to Main):** remembers keys
///   evicted from Small with `freq == 0` so recurring working sets larger than Small promote into
///   Main on revisit instead of thrashing while Main sits empty (~3.6 B/row).
/// - **Compact flat index (`Vec<u32>`):** open-addressing linear probing with backward-shift
///   deletion (~6 B/row, zero tombstones, zero post-init allocations, ~22.6 B/row total overhead).
#[derive(Default)]
pub struct S3FifoRowCache {
    row_bytes: usize,
    capacity: usize,
    small_capacity: usize,
    main_capacity: usize,
    filled: usize,
    hash_seed: u64,
    storage: Option<RowCacheStorage>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl S3FifoRowCache {
    /// Create a row cache holding at most `max_rows` rows whose total RAM footprint
    /// (payload + metadata) fits in `max_bytes`.
    pub fn try_new(row_bytes: usize, max_bytes: usize, max_rows: usize) -> Result<Self> {
        let capacity_limit = MAX_CAPACITY.min(max_rows);
        if row_bytes == 0 || max_bytes == 0 || capacity_limit == 0 {
            return Ok(Self {
                row_bytes,
                ..Self::default()
            });
        }

        // If all `max_rows` fit without Small/Ghost (full-table cache), skip eviction overhead.
        let capacity = if max_rows <= MAX_CAPACITY
            && estimated_total_bytes(max_rows, row_bytes, max_rows)
                .is_some_and(|bytes| bytes <= max_bytes)
        {
            max_rows
        } else {
            // For partial caches (`c < max_rows`), `10 * estimated_total_bytes(c, r, max_rows) >
            // c * (10 * r + MIN_METADATA_BYTES_X10)` for all `c >= 1`, so this upper bound
            // reaches the exact maximum capacity in <= 2 steps.
            let mut candidate = usize::try_from(
                (max_bytes as u128 * 10) / (row_bytes as u128 * 10 + MIN_METADATA_BYTES_X10),
            )
            .unwrap_or(usize::MAX)
            .min(capacity_limit);
            while candidate > 0
                && estimated_total_bytes(candidate, row_bytes, max_rows)
                    .is_none_or(|b| b > max_bytes)
            {
                candidate -= 1;
            }
            candidate
        };
        if capacity == 0 {
            return Ok(Self {
                row_bytes,
                ..Self::default()
            });
        }

        let (small_capacity, main_capacity) = split_capacities(capacity, max_rows);
        let storage = RowCacheStorage::try_new(row_bytes, capacity, small_capacity, main_capacity)?;
        Ok(Self {
            row_bytes,
            capacity,
            small_capacity,
            main_capacity,
            filled: 0,
            hash_seed: RandomState::new().hash_one(0u64),
            storage: Some(storage),
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    /// Drop all cached rows and release backing host RAM back to the allocator.
    ///
    /// The cache retains its configured capacity and lazily re-allocates backing
    /// storage on the next [`Self::insert_with`].
    pub fn clear(&mut self) {
        self.filled = 0;
        self.storage = None;
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.capacity > 0
    }

    #[inline]
    pub fn get_slice(&mut self, key: u64) -> Option<&[u8]> {
        if self.capacity == 0 {
            return None;
        }
        let Some(storage) = self.storage.as_mut() else {
            self.misses += 1;
            return None;
        };
        if let Some(slot) = storage.lookup(key, self.hash_seed) {
            let s = slot as usize;
            storage.frequencies[s] = (storage.frequencies[s] + 1).min(3);
            let offset = s * self.row_bytes;
            self.hits += 1;
            Some(&storage.payload[offset..offset + self.row_bytes])
        } else {
            self.misses += 1;
            None
        }
    }

    #[cfg(test)]
    #[inline]
    fn get_copy(&mut self, key: u64, destination: &mut [u8]) -> bool {
        debug_assert_eq!(destination.len(), self.row_bytes);
        if let Some(source) = self.get_slice(key) {
            destination.copy_from_slice(source);
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    fn insert(&mut self, key: u64, source: &[u8]) {
        assert_eq!(source.len(), self.row_bytes);
        self.insert_with(key, |destination| destination.copy_from_slice(source));
    }

    pub fn insert_with(&mut self, key: u64, fill: impl FnOnce(&mut [u8])) {
        if self.capacity == 0 {
            return;
        }
        let storage = match self.storage.as_mut() {
            Some(storage) => storage,
            None => match RowCacheStorage::try_new(
                self.row_bytes,
                self.capacity,
                self.small_capacity,
                self.main_capacity,
            ) {
                Ok(storage) => self.storage.insert(storage),
                Err(_) => return,
            },
        };
        if let Some(slot) = storage.lookup(key, self.hash_seed) {
            let s = slot as usize;
            storage.frequencies[s] = (storage.frequencies[s] + 1).min(3);
            return;
        }

        // Invariants preserved by all branches:
        //   small.len() <= small_capacity, main.len() <= main_capacity,
        //   small.len() + main.len() == filled <= capacity.
        let into_main = self.small_capacity == 0 || storage.take_ghost(key, self.hash_seed);
        let slot = if into_main {
            if storage.main.len() < self.main_capacity {
                let fresh = self.filled as u32;
                self.filled += 1;
                fresh
            } else {
                storage.evict_main(self.hash_seed, &mut self.evictions)
            }
        } else if storage.small.len() < self.small_capacity {
            let fresh = self.filled as u32;
            self.filled += 1;
            fresh
        } else {
            storage.evict_small(
                self.hash_seed,
                self.main_capacity,
                &mut self.filled,
                &mut self.evictions,
            )
        };

        // Guard against a panicking `fill` leaving a popped/allocated slot orphaned.
        struct UnwindReset<'a>(&'a mut S3FifoRowCache);
        impl Drop for UnwindReset<'_> {
            fn drop(&mut self) {
                self.0.clear();
            }
        }
        let guard = UnwindReset(self);
        let s = slot as usize;
        let offset = s * guard.0.row_bytes;
        let row_bytes = guard.0.row_bytes;
        let storage = guard.0.storage.as_mut().expect("storage initialized");
        fill(&mut storage.payload[offset..offset + row_bytes]);
        storage.keys[s] = key;
        storage.frequencies[s] = 0;
        storage.insert_bucket(key, slot, guard.0.hash_seed);
        if into_main {
            storage.main.push_back(slot);
        } else {
            storage.small.push_back(slot);
        }
        std::mem::forget(guard);
    }

    #[must_use]
    pub fn stats(&self) -> RowCacheStats {
        RowCacheStats {
            max_cached_rows: self.capacity,
            num_cached_rows: self.filled,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}
