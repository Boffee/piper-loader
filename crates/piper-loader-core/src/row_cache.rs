use std::collections::VecDeque;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;

use crate::error::{LoaderError, Result};

const EMPTY_SLOT: u32 = u32::MAX;
const MAX_CAPACITY: usize = (u32::MAX - 1) as usize;

/// Observable statistics for [`S3FifoRowCache`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RowCacheStats {
    pub capacity_rows: usize,
    pub cached_rows: usize,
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
const fn probe_dist(home: usize, pos: usize, len: usize) -> usize {
    if pos >= home {
        pos - home
    } else {
        len - home + pos
    }
}

/// 25% Small / 75% Main split (no Ghost queue) for high RAM density on small rows.
const fn split_capacities(capacity: usize) -> (usize, usize) {
    if capacity < 2 {
        (0, capacity)
    } else {
        let small = if capacity / 4 > 0 { capacity / 4 } else { 1 };
        (small, capacity - small)
    }
}

/// Open-addressing bucket count (`<= 66.7%` load factor, always `>= cap + 1` so an
/// `EMPTY_SLOT` sentinel always exists, with no power-of-2 doubling cliffs).
fn bucket_count(cap: usize) -> Option<usize> {
    if cap == 0 {
        return Some(0);
    }
    Some(
        cap.checked_mul(3)?
            .div_ceil(2)
            .max(cap.checked_add(1)?)
            .max(4),
    )
}

/// Strict total host RAM footprint (payload slab + keys + freq + queues + flat bucket table)
/// for a cache holding `cap` rows of `row_bytes` bytes each.
fn estimated_total_bytes(cap: usize, row_bytes: usize) -> Option<usize> {
    if cap == 0 {
        return Some(0);
    }
    let (small_cap, main_cap) = split_capacities(cap);
    let buckets = bucket_count(cap)?;
    let slab = cap.checked_mul(row_bytes)?;
    let keys = cap.checked_mul(std::mem::size_of::<u64>())?;
    let freq = cap; // Vec<u8>
    let queues = small_cap
        .checked_add(main_cap)?
        .checked_add(4)?
        .checked_mul(std::mem::size_of::<u32>())?;
    let index = buckets.checked_mul(std::mem::size_of::<u32>())?;
    slab.checked_add(keys)?
        .checked_add(freq)?
        .checked_add(queues)?
        .checked_add(index)
}

/// Strictly RAM-bounded, zero-`unsafe` `O(1)` 2-queue S3-FIFO fixed-stride row cache.
///
/// - **Small FIFO (25% of slots):** absorbs one-hit cold scans without touching Main while
///   giving repeated rows a wide in-RAM hit/promotion window without Ghost-set overhead.
/// - **Main FIFO (75% of slots):** retains multi-hit hot rows using 2-bit counters (`0..=3`).
/// - **Compact flat index (`Vec<u32>`):** open-addressing linear probing with backward-shift
///   deletion (~6 B/row, zero tombstones, zero post-init allocations, ~19 B/row total overhead).
pub struct S3FifoRowCache {
    row_bytes: usize,
    capacity: usize,
    small_cap: usize,
    main_cap: usize,
    filled: usize,
    live_count: usize,
    hash_seed: u64,
    slab: Vec<u8>,
    keys: Vec<u64>,
    freq: Vec<u8>,
    buckets: Vec<u32>,
    small: VecDeque<u32>,
    main: VecDeque<u32>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl S3FifoRowCache {
    /// Create a row cache whose total RAM footprint (payload + metadata) fits in `max_bytes`.
    pub fn try_new(row_bytes: usize, max_bytes: usize) -> Result<Self> {
        if row_bytes == 0 || max_bytes == 0 {
            return Ok(Self::disabled(row_bytes));
        }

        // Binary-search the largest row count whose total footprint stays <= `max_bytes`.
        let mut lo = 0usize;
        let mut hi = (max_bytes / row_bytes).min(MAX_CAPACITY);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if estimated_total_bytes(mid, row_bytes).is_some_and(|b| b <= max_bytes) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let capacity = lo;
        if capacity == 0 {
            return Ok(Self::disabled(row_bytes));
        }

        let (small_cap, main_cap) = split_capacities(capacity);
        let num_buckets = bucket_count(capacity).ok_or_else(|| {
            LoaderError::InvalidArgument("row cache bucket size overflowed".into())
        })?;
        let slab_bytes = capacity
            .checked_mul(row_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("row cache slab size overflowed".into()))?;

        let mut slab = Vec::new();
        slab.try_reserve_exact(slab_bytes)
            .map_err(|_| LoaderError::InvalidArgument("row cache slab allocation failed".into()))?;
        slab.resize(slab_bytes, 0);

        let mut keys = Vec::new();
        keys.try_reserve_exact(capacity)
            .map_err(|_| LoaderError::InvalidArgument("row cache keys allocation failed".into()))?;
        keys.resize(capacity, 0);

        let mut freq = Vec::new();
        freq.try_reserve_exact(capacity)
            .map_err(|_| LoaderError::InvalidArgument("row cache freq allocation failed".into()))?;
        freq.resize(capacity, 0);

        let mut buckets = Vec::new();
        buckets.try_reserve_exact(num_buckets).map_err(|_| {
            LoaderError::InvalidArgument("row cache index allocation failed".into())
        })?;
        buckets.resize(num_buckets, EMPTY_SLOT);

        let mut small = VecDeque::new();
        small
            .try_reserve_exact(small_cap.saturating_add(1))
            .map_err(|_| {
                LoaderError::InvalidArgument("row cache small queue allocation failed".into())
            })?;

        let mut main = VecDeque::new();
        main.try_reserve_exact(main_cap.saturating_add(1))
            .map_err(|_| {
                LoaderError::InvalidArgument("row cache main queue allocation failed".into())
            })?;

        let hash_seed = RandomState::new().hash_one(0u64);

        Ok(Self {
            row_bytes,
            capacity,
            small_cap,
            main_cap,
            filled: 0,
            live_count: 0,
            hash_seed,
            slab,
            keys,
            freq,
            buckets,
            small,
            main,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    fn disabled(row_bytes: usize) -> Self {
        Self {
            row_bytes,
            capacity: 0,
            small_cap: 0,
            main_cap: 0,
            filled: 0,
            live_count: 0,
            hash_seed: 0,
            slab: Vec::new(),
            keys: Vec::new(),
            freq: Vec::new(),
            buckets: Vec::new(),
            small: VecDeque::new(),
            main: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.capacity > 0
    }

    #[inline]
    fn bucket_index(&self, key: u64) -> usize {
        let h = hash_u64(key ^ self.hash_seed);
        (((h as u128) * (self.buckets.len() as u128)) >> 64) as usize
    }

    #[inline]
    fn lookup(&self, key: u64) -> Option<u32> {
        let len = self.buckets.len();
        let mut pos = self.bucket_index(key);
        loop {
            let slot = self.buckets[pos];
            if slot == EMPTY_SLOT {
                return None;
            }
            if self.keys[slot as usize] == key {
                return Some(slot);
            }
            pos += 1;
            if pos == len {
                pos = 0;
            }
        }
    }

    #[inline]
    fn insert_bucket(&mut self, key: u64, slot: u32) {
        let len = self.buckets.len();
        let mut pos = self.bucket_index(key);
        while self.buckets[pos] != EMPTY_SLOT {
            pos += 1;
            if pos == len {
                pos = 0;
            }
        }
        self.buckets[pos] = slot;
        self.live_count += 1;
    }

    fn remove_bucket(&mut self, key: u64) {
        let len = self.buckets.len();
        let mut pos = self.bucket_index(key);
        loop {
            let slot = self.buckets[pos];
            if slot == EMPTY_SLOT {
                return;
            }
            if self.keys[slot as usize] == key {
                break;
            }
            pos += 1;
            if pos == len {
                pos = 0;
            }
        }
        self.live_count -= 1;

        // Backward-shift subsequent entries in the cluster to preserve linear-probing chains
        // with zero tombstones.
        let mut hole = pos;
        let mut cur = if hole + 1 == len { 0 } else { hole + 1 };
        loop {
            let slot = self.buckets[cur];
            if slot == EMPTY_SLOT {
                self.buckets[hole] = EMPTY_SLOT;
                return;
            }
            let home = self.bucket_index(self.keys[slot as usize]);
            if probe_dist(home, hole, len) < probe_dist(home, cur, len) {
                self.buckets[hole] = slot;
                hole = cur;
            }
            cur += 1;
            if cur == len {
                cur = 0;
            }
        }
    }

    #[inline]
    pub fn get_copy(&mut self, key: u64, dst: &mut [u8]) -> bool {
        debug_assert_eq!(dst.len(), self.row_bytes);
        if self.capacity == 0 {
            return false;
        }
        if let Some(slot) = self.lookup(key) {
            let s = slot as usize;
            self.freq[s] = (self.freq[s] + 1).min(3);
            let off = s * self.row_bytes;
            dst.copy_from_slice(&self.slab[off..off + self.row_bytes]);
            self.hits += 1;
            true
        } else {
            self.misses += 1;
            false
        }
    }

    pub fn insert(&mut self, key: u64, src: &[u8]) {
        debug_assert_eq!(src.len(), self.row_bytes);
        if self.capacity == 0 {
            return;
        }
        if let Some(slot) = self.lookup(key) {
            let s = slot as usize;
            self.freq[s] = (self.freq[s] + 1).min(3);
            return;
        }

        // Invariants preserved by both branches:
        //   small.len() <= small_cap, main.len() <= main_cap,
        //   small.len() + main.len() == filled == live_count <= capacity.
        let slot = if self.small_cap == 0 {
            if self.main.len() < self.main_cap {
                self.alloc_fresh_slot()
            } else {
                self.evict_main()
            }
        } else if self.small.len() < self.small_cap {
            self.alloc_fresh_slot()
        } else {
            self.evict_small()
        };

        let s = slot as usize;
        let off = s * self.row_bytes;
        self.slab[off..off + self.row_bytes].copy_from_slice(src);
        self.keys[s] = key;
        self.freq[s] = 0;
        self.insert_bucket(key, slot);
        if self.small_cap == 0 {
            self.main.push_back(slot);
        } else {
            self.small.push_back(slot);
        }
    }

    #[inline]
    fn alloc_fresh_slot(&mut self) -> u32 {
        debug_assert!(self.filled < self.capacity);
        let slot = self.filled as u32;
        self.filled += 1;
        slot
    }

    fn evict_small(&mut self) -> u32 {
        let slot = self.small.pop_front().expect("Small queue non-empty");
        let s = slot as usize;
        if self.freq[s] > 0 {
            self.freq[s] = 0;
            if self.main.len() == self.main_cap {
                let evicted = self.evict_main();
                self.main.push_back(slot);
                return evicted;
            }
            self.main.push_back(slot);
            return self.alloc_fresh_slot();
        }
        let evicted_key = self.keys[s];
        self.remove_bucket(evicted_key);
        self.evictions += 1;
        slot
    }

    fn evict_main(&mut self) -> u32 {
        loop {
            let slot = self.main.pop_front().expect("Main queue non-empty");
            let s = slot as usize;
            if self.freq[s] > 0 {
                self.freq[s] -= 1;
                self.main.push_back(slot);
            } else {
                let evicted_key = self.keys[s];
                self.remove_bucket(evicted_key);
                self.evictions += 1;
                return slot;
            }
        }
    }

    #[must_use]
    pub fn stats(&self) -> RowCacheStats {
        RowCacheStats {
            capacity_rows: self.capacity,
            cached_rows: self.live_count,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn row_data(key: u64, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| ((key.wrapping_mul(31) + i as u64) & 0xFF) as u8)
            .collect()
    }

    #[test]
    fn disabled_single_slot_budget_and_scan_resistance() {
        let mut off = S3FifoRowCache::try_new(16, 0).unwrap();
        let mut buf = [0u8; 16];
        off.insert(0, &row_data(0, 16));
        assert!(!off.is_enabled() && !off.get_copy(0, &mut buf));

        // Tiny budget smaller than 1 row + metadata disables cleanly instead of overshooting.
        let too_small = S3FifoRowCache::try_new(128, 128).unwrap();
        assert!(!too_small.is_enabled());

        // Strict RAM budget: total estimated memory for allocated capacity never exceeds max_bytes,
        // and compact flat index uses <= 20 B/row metadata on 128-B rows (>85% payload density).
        let budget = 64 * 1024;
        let bounded = S3FifoRowCache::try_new(128, budget).unwrap();
        let cap = bounded.stats().capacity_rows;
        assert!(cap > 430);
        assert!(estimated_total_bytes(cap, 128).unwrap() <= budget);

        // Single-slot cache.
        let one_budget = estimated_total_bytes(1, 16).unwrap();
        let mut one = S3FifoRowCache::try_new(16, one_budget).unwrap();
        assert_eq!(one.stats().capacity_rows, 1);
        one.insert(7, &row_data(7, 16));
        assert!(one.get_copy(7, &mut buf) && buf == row_data(7, 16).as_slice());
        one.insert(8, &row_data(8, 16));
        assert!(!one.get_copy(7, &mut buf) && one.get_copy(8, &mut buf));

        // 12 slots -> small=3 (25%), main=9 (75%).
        let twelve_budget = estimated_total_bytes(12, 32).unwrap();
        let mut cache = S3FifoRowCache::try_new(32, twelve_budget).unwrap();
        assert_eq!(cache.stats().capacity_rows, 12);
        assert_eq!((cache.small_cap, cache.main_cap), (3, 9));

        let mut b32 = [0u8; 32];
        // Warmup under cold scan must keep small <= small_cap (never bloat small to capacity).
        for k in 0..50u64 {
            cache.insert(k, &row_data(k, 32));
            assert!(cache.small.len() <= cache.small_cap);
            assert!(cache.main.len() <= cache.main_cap);
        }
        assert_eq!(cache.small.len(), 3);
        assert_eq!(cache.main.len(), 0);

        // Promote 8 hot keys into Main via 2nd hits inside Small, then verify all 8 survive
        // an arbitrary 200-key one-hit cold scan.
        for k in 200..208u64 {
            cache.insert(k, &row_data(k, 32));
            assert!(cache.get_copy(k, &mut b32));
        }
        for k in 1000..1200u64 {
            assert!(!cache.get_copy(k, &mut b32));
            cache.insert(k, &row_data(k, 32));
            assert!(cache.small.len() <= cache.small_cap);
            assert!(cache.main.len() <= cache.main_cap);
        }
        for k in 200..208u64 {
            assert!(
                cache.get_copy(k, &mut b32),
                "hot key {k} evicted by cold scan"
            );
            assert_eq!(b32, row_data(k, 32).as_slice());
        }
        assert_eq!(cache.stats().cached_rows, 11);
    }

    #[test]
    fn flat_bucket_table_backward_shift_stress_parity() {
        // Exercise heavy churn and wrap-around backward-shift deletes across small & medium sizes.
        for target_cap in [1usize, 2, 3, 5, 16, 64] {
            let budget = estimated_total_bytes(target_cap, 16).unwrap();
            let mut cache = S3FifoRowCache::try_new(16, budget).unwrap();
            assert_eq!(cache.stats().capacity_rows, target_cap);
            let init_buckets_cap = cache.buckets.capacity();
            let mut ref_data: HashMap<u64, Vec<u8>> = HashMap::new();
            let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ (target_cap as u64);
            let mut buf = [0u8; 16];

            for _ in 0..8_000 {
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
            assert_eq!(cache.buckets.capacity(), init_buckets_cap);
            let occupied = cache.buckets.iter().filter(|&&s| s != EMPTY_SLOT).count();
            assert_eq!(occupied, cache.stats().cached_rows);
            assert_eq!(cache.small.len() + cache.main.len(), occupied);
            for &slot in cache.small.iter().chain(cache.main.iter()) {
                let k = cache.keys[slot as usize];
                assert_eq!(cache.lookup(k), Some(slot));
            }
        }
    }
}
