use std::alloc::{Layout, alloc_zeroed};
use std::collections::VecDeque;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;

use crate::error::{LoaderError, Result};

/// Bucket sentinel (`0` = empty; occupied buckets store `slot + 1` in `1..=u32::MAX - 1`),
/// allowing all backing arrays (`slab`, `keys`, `frequencies`, `buckets`) to be demand-zero
/// allocated via `alloc_zeroed` with zero upfront page-fault stall.
const EMPTY_SLOT: u32 = 0;
const MAX_CAPACITY: usize = (u32::MAX - 1) as usize;
/// Lower bound on fixed per-row metadata bytes: `keys(8) + frequencies(1) + queue(4) + buckets(>=6)`.
const MIN_METADATA_BYTES_PER_ROW: usize = 19;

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

/// 25% Small / 75% Main split for high RAM density on small rows.
const fn split_capacities(capacity: usize) -> (usize, usize) {
    if capacity < 2 {
        (0, capacity)
    } else {
        let small = if capacity / 4 > 0 { capacity / 4 } else { 1 };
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

/// Strict total host RAM footprint (payload slab + keys + frequencies + queues + flat bucket table)
/// for a cache holding `capacity` rows of `row_bytes` bytes each.
fn estimated_total_bytes(capacity: usize, row_bytes: usize) -> Option<usize> {
    if capacity == 0 {
        return Some(0);
    }
    let buckets = compute_num_buckets(capacity)?;
    let slab = capacity.checked_mul(row_bytes)?;
    let keys = capacity.checked_mul(std::mem::size_of::<u64>())?;
    let queues = capacity
        .checked_add(4)?
        .checked_mul(std::mem::size_of::<u32>())?;
    let index = buckets.checked_mul(std::mem::size_of::<u32>())?;
    slab.checked_add(keys)?
        .checked_add(capacity)?
        .checked_add(queues)?
        .checked_add(index)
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
    slab: Vec<u8>,
    keys: Vec<u64>,
    frequencies: Vec<u8>,
    buckets: Vec<u32>,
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
        let slab_bytes = capacity
            .checked_mul(row_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("row cache slab size overflowed".into()))?;
        Ok(Self {
            slab: try_zeroed_vec(slab_bytes, "slab")?,
            keys: try_zeroed_vec(capacity, "keys")?,
            frequencies: try_zeroed_vec(capacity, "frequencies")?,
            buckets: try_zeroed_vec(num_buckets, "index")?,
            small: if small_capacity == 0 {
                VecDeque::new()
            } else {
                try_deque(small_capacity.saturating_add(1), "small queue")?
            },
            main: try_deque(main_capacity.saturating_add(1), "main queue")?,
        })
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

/// Strictly RAM-bounded, demand-zero `O(1)` 2-queue S3-FIFO fixed-stride row cache.
///
/// - **Small FIFO (25% of slots):** absorbs one-hit cold scans without touching Main while
///   providing a wide in-RAM hit/promotion window for small quantized rows.
/// - **Main FIFO (75% of slots):** retains multi-hit hot rows using 2-bit counters (`0..=3`).
/// - **Compact flat index (`Vec<u32>`):** open-addressing linear probing with backward-shift
///   deletion (~6 B/row, zero tombstones, zero post-init allocations, ~19 B/row total overhead).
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

        // `estimated_total_bytes(c, r) > c * (r + MIN_METADATA_BYTES_PER_ROW)` for all `c >= 1`,
        // so this upper bound reaches the exact maximum capacity in <= 2 steps.
        let per_row_lower_bound = row_bytes.saturating_add(MIN_METADATA_BYTES_PER_ROW);
        let mut capacity = (max_bytes / per_row_lower_bound).min(capacity_limit);
        while capacity > 0
            && estimated_total_bytes(capacity, row_bytes).is_none_or(|b| b > max_bytes)
        {
            capacity -= 1;
        }
        if capacity == 0 {
            return Ok(Self {
                row_bytes,
                ..Self::default()
            });
        }

        let (small_capacity, main_capacity) = if capacity == max_rows {
            (0, capacity)
        } else {
            split_capacities(capacity)
        };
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
            Some(&storage.slab[offset..offset + self.row_bytes])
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

        // Invariants preserved by both branches:
        //   small.len() <= small_capacity, main.len() <= main_capacity,
        //   small.len() + main.len() == filled <= capacity.
        let slot = if self.small_capacity == 0 {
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
        fill(&mut storage.slab[offset..offset + row_bytes]);
        storage.keys[s] = key;
        storage.frequencies[s] = 0;
        storage.insert_bucket(key, slot, guard.0.hash_seed);
        if guard.0.small_capacity == 0 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::HashMap;

    fn row_data(key: u64, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| ((key.wrapping_mul(31) + i as u64) & 0xFF) as u8)
            .collect()
    }

    #[test]
    fn disabled_single_slot_budget_and_scan_resistance() {
        let mut off = S3FifoRowCache::try_new(16, 0, usize::MAX).unwrap();
        let mut buf = [0u8; 16];
        off.insert(0, &row_data(0, 16));
        assert!(!off.is_enabled() && !off.get_copy(0, &mut buf));

        // Zero max_rows cleanly disables caching; finite max_rows clamps capacity below budget.
        let zero_rows = S3FifoRowCache::try_new(128, 64 * 1024, 0).unwrap();
        assert!(!zero_rows.is_enabled());
        let clamped = S3FifoRowCache::try_new(128, 64 * 1024, 5).unwrap();
        assert_eq!(clamped.stats().max_cached_rows, 5);

        // Tiny budget smaller than 1 row + metadata disables cleanly instead of overshooting.
        let too_small = S3FifoRowCache::try_new(128, 128, usize::MAX).unwrap();
        assert!(!too_small.is_enabled());

        // Strict RAM budget: capacity is the exact maximum whose footprint fits in max_bytes,
        // and compact flat index uses <= 20 B/row metadata on 128-B rows (>85% payload density).
        let budget = 64 * 1024;
        let bounded = S3FifoRowCache::try_new(128, budget, usize::MAX).unwrap();
        let cap = bounded.stats().max_cached_rows;
        assert!(cap > 430);
        assert!(estimated_total_bytes(cap, 128).unwrap() <= budget);
        assert!(estimated_total_bytes(cap + 1, 128).unwrap() > budget);

        // Single-slot cache.
        let one_budget = estimated_total_bytes(1, 16).unwrap();
        let mut one = S3FifoRowCache::try_new(16, one_budget, usize::MAX).unwrap();
        assert_eq!(one.stats().max_cached_rows, 1);
        one.insert(7, &row_data(7, 16));
        assert!(one.get_copy(7, &mut buf) && buf == row_data(7, 16).as_slice());
        one.insert(8, &row_data(8, 16));
        assert!(!one.get_copy(7, &mut buf) && one.get_copy(8, &mut buf));

        // 12 slots -> small=3 (25%), main=9 (75%).
        let twelve_budget = estimated_total_bytes(12, 32).unwrap();
        let mut cache = S3FifoRowCache::try_new(32, twelve_budget, usize::MAX).unwrap();
        assert_eq!(cache.stats().max_cached_rows, 12);
        assert_eq!((cache.small_capacity, cache.main_capacity), (3, 9));

        let mut b32 = [0u8; 32];
        // Warmup under cold scan must keep small <= small_capacity (never bloat small to capacity).
        for k in 0..50u64 {
            cache.insert(k, &row_data(k, 32));
            let st = cache.storage.as_ref().unwrap();
            assert!(st.small.len() <= cache.small_capacity);
            assert!(st.main.len() <= cache.main_capacity);
        }
        assert_eq!(cache.storage.as_ref().unwrap().small.len(), 3);
        assert_eq!(cache.storage.as_ref().unwrap().main.len(), 0);

        // Promote 8 hot keys into Main via 2nd hits inside Small, then verify all 8 survive
        // an arbitrary 200-key one-hit cold scan.
        for k in 200..208u64 {
            cache.insert(k, &row_data(k, 32));
            assert!(cache.get_copy(k, &mut b32));
        }
        for k in 1000..1200u64 {
            assert!(!cache.get_copy(k, &mut b32));
            cache.insert(k, &row_data(k, 32));
            let st = cache.storage.as_ref().unwrap();
            assert!(st.small.len() <= cache.small_capacity);
            assert!(st.main.len() <= cache.main_capacity);
        }
        for k in 200..208u64 {
            assert!(
                cache.get_copy(k, &mut b32),
                "hot key {k} evicted by cold scan"
            );
            assert_eq!(b32, row_data(k, 32).as_slice());
        }
        assert_eq!(cache.stats().num_cached_rows, 11);
    }

    #[test]
    fn flat_bucket_table_backward_shift_stress_parity() {
        // Exercise heavy churn and wrap-around backward-shift deletes across small & medium sizes.
        let caps: &[usize] = if cfg!(miri) {
            &[1, 2, 5, 16]
        } else {
            &[1, 2, 3, 5, 16, 64]
        };
        for &target_cap in caps {
            let budget = estimated_total_bytes(target_cap, 16).unwrap();
            let mut cache = S3FifoRowCache::try_new(16, budget, usize::MAX).unwrap();
            assert_eq!(cache.stats().max_cached_rows, target_cap);
            let init_buckets_cap = cache.storage.as_ref().unwrap().buckets.capacity();
            let mut ref_data: HashMap<u64, Vec<u8>> = HashMap::new();
            let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ (target_cap as u64);
            let mut buf = [0u8; 16];

            let iters = if cfg!(miri) { 120 } else { 8_000 };
            for _ in 0..iters {
                rng = hash_u64(rng.wrapping_add(1));
                let key = rng % ((target_cap as u64) * 3 + 5);
                if cache.get_copy(key, &mut buf) {
                    assert_eq!(buf, ref_data[&key].as_slice());
                } else {
                    let row = row_data(key, 16);
                    cache.insert(key, &row);
                    ref_data.insert(key, row);
                }
            }
            // Verify zero post-init bucket reallocation and exact live-entry consistency.
            let st = cache.storage.as_ref().unwrap();
            assert_eq!(st.buckets.capacity(), init_buckets_cap);
            let occupied = st.buckets.iter().filter(|&&s| s != EMPTY_SLOT).count();
            assert_eq!(occupied, cache.stats().num_cached_rows);
            assert_eq!(st.small.len() + st.main.len(), occupied);
            for &slot in st.small.iter().chain(st.main.iter()) {
                let k = st.keys[slot as usize];
                assert_eq!(st.lookup(k, cache.hash_seed), Some(slot));
            }
        }
    }

    #[test]
    fn clear_releases_storage_and_repopulates_cleanly() {
        let mut disabled = S3FifoRowCache::try_new(16, 0, usize::MAX).unwrap();
        disabled.clear();
        assert!(!disabled.is_enabled());

        let budget = estimated_total_bytes(8, 32).unwrap();
        let mut cache = S3FifoRowCache::try_new(32, budget, usize::MAX).unwrap();
        let mut buf = [0u8; 32];
        // Hit each inserted key once so Small promotes hot entries into Main.
        for k in 0..6u64 {
            cache.insert(k, &row_data(k, 32));
            assert!(cache.get_copy(k, &mut buf) && buf == row_data(k, 32).as_slice());
        }
        assert_eq!(cache.stats().num_cached_rows, 6);

        cache.clear();
        assert_eq!(cache.stats().max_cached_rows, 8);
        assert_eq!(cache.stats().num_cached_rows, 0);
        assert!(cache.storage.is_none());
        let misses_before = cache.stats().misses;
        assert!(!cache.get_copy(3, &mut buf));
        assert_eq!(cache.stats().misses, misses_before + 1);

        // Idempotent second clear and lazy re-allocation on next insert.
        cache.clear();
        for k in 10..16u64 {
            cache.insert(k, &row_data(k, 32));
            assert!(cache.get_copy(k, &mut buf) && buf == row_data(k, 32).as_slice());
        }
        assert_eq!(cache.stats().num_cached_rows, 6);
        for k in 10..16u64 {
            assert!(cache.get_copy(k, &mut buf));
            assert_eq!(buf, row_data(k, 32).as_slice());
        }

        // A panic inside `insert_with` resets storage cleanly instead of corrupting invariants.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cache.insert_with(99, |_| panic!("boom"));
        }));
        assert!(panicked.is_err());
        assert_eq!(cache.stats().num_cached_rows, 0);
        assert!(cache.storage.is_none());
        cache.insert(42, &row_data(42, 32));
        assert!(cache.get_copy(42, &mut buf) && buf == row_data(42, 32).as_slice());
    }

    #[cfg_attr(miri, ignore = "large demand-zero virtual allocation benchmark")]
    #[test]
    fn large_row_cache_allocation_and_reload_stay_demand_zero_fast() {
        use std::time::Instant;

        const BUDGET: usize = 512 * 1024 * 1024;
        const ROW_BYTES: usize = 1024;

        let t0 = Instant::now();
        let mut cache = S3FifoRowCache::try_new(ROW_BYTES, BUDGET, usize::MAX).unwrap();
        let init_elapsed = t0.elapsed();
        assert!(cache.stats().max_cached_rows > 450_000);

        let mut buf = [0u8; ROW_BYTES];
        for key in 0..8u64 {
            let expected = row_data(key, ROW_BYTES);
            cache.insert(key, &expected);
            assert!(cache.get_copy(key, &mut buf) && buf == expected.as_slice());
        }

        cache.clear();
        let t1 = Instant::now();
        let expected0 = row_data(100, ROW_BYTES);
        cache.insert(100, &expected0);
        let reload_elapsed = t1.elapsed();
        assert!(cache.get_copy(100, &mut buf) && buf == expected0.as_slice());
        let max_ms = if cfg!(debug_assertions) { 200 } else { 50 };
        assert!(
            init_elapsed.as_millis() < max_ms && reload_elapsed.as_millis() < max_ms,
            "expected demand-zero < {max_ms}ms, got init={init_elapsed:?}, reload={reload_elapsed:?}"
        );
    }

    #[derive(Debug, Clone)]
    enum RowCacheOp {
        Get(u64),
        Insert { key: u64, verify_immediate: bool },
    }

    fn prop_row_payload(key: u64, row_bytes: usize) -> Vec<u8> {
        (0..row_bytes)
            .map(|i| {
                let mixed = key
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add((i as u64).wrapping_mul(31));
                ((mixed >> 8) ^ mixed) as u8
            })
            .collect()
    }

    const PROP_MAX_ROW_BYTES: usize = if cfg!(miri) { 16 } else { 48 };
    const PROP_MAX_OPS: usize = if cfg!(miri) { 48 } else { 140 };

    proptest::proptest! {
        #![proptest_config(crate::build_proptest_config(96, 4))]

        #[test]
        fn prop_s3_fifo_row_cache_preserves_bytes_and_capacity(
            row_bytes in 1usize..=PROP_MAX_ROW_BYTES,
            max_bytes in proptest::prop_oneof![
                proptest::prelude::Just(0usize),
                1usize..=256,
                257usize..=4096,
            ],
            key_space in 1u64..=32,
            ops in proptest::collection::vec(
                proptest::prop_oneof![
                    3 => (0u64..64).prop_map(RowCacheOp::Get),
                    2 => (0u64..64, proptest::prop_oneof![3 => proptest::prelude::Just(false), 1 => proptest::prelude::Just(true)])
                        .prop_map(|(key, verify_immediate)| RowCacheOp::Insert {
                            key,
                            verify_immediate,
                        }),
                ],
                1..=PROP_MAX_OPS,
            ),
        ) {
            let mut cache =
                S3FifoRowCache::try_new(row_bytes, max_bytes, key_space as usize).expect("try_new");
            let cap = cache.stats().max_cached_rows;
            proptest::prop_assert_eq!(cache.is_enabled(), cap > 0);
            let mut prev_evictions = 0u64;
            let mut prev_lookups = 0u64;
            let mut dst = vec![0u8; row_bytes];

            for op in ops {
                match op {
                    RowCacheOp::Get(raw) => {
                        let key = raw % key_space;
                        let hit = cache.get_copy(key, &mut dst);
                        if !cache.is_enabled() {
                            proptest::prop_assert!(!hit);
                        } else {
                            prev_lookups += 1;
                            if hit {
                                proptest::prop_assert_eq!(&dst, &prop_row_payload(key, row_bytes));
                            }
                        }
                    }
                    RowCacheOp::Insert {
                        key: raw,
                        verify_immediate,
                    } => {
                        let key = raw % key_space;
                        let before = cache.stats();
                        let expected = prop_row_payload(key, row_bytes);
                        cache.insert(key, &expected);
                        let after = cache.stats();
                        if cache.is_enabled() {
                            proptest::prop_assert!(after.num_cached_rows >= before.num_cached_rows);
                            if verify_immediate {
                                let hit = cache.get_copy(key, &mut dst);
                                prev_lookups += 1;
                                proptest::prop_assert!(hit);
                                proptest::prop_assert_eq!(&dst, &expected);
                            }
                        }
                    }
                }
                let st = cache.stats();
                proptest::prop_assert_eq!(st.max_cached_rows, cap);
                proptest::prop_assert!(st.num_cached_rows <= st.max_cached_rows);
                proptest::prop_assert!(st.evictions >= prev_evictions);
                prev_evictions = st.evictions;
                proptest::prop_assert_eq!(st.hits + st.misses, prev_lookups);
            }
        }
    }
}
