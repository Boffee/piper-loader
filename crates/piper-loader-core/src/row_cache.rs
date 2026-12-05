use std::collections::{HashMap, HashSet, VecDeque};

use crate::error::{LoaderError, Result};

/// Observable statistics for [`S3FifoRowCache`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RowCacheStats {
    pub capacity_rows: usize,
    pub cached_rows: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

/// Conservative upper bound of SwissTable allocation for `cap` live entries of `entry_bytes`.
///
/// We reserve for `2 * cap` entries so `full_capacity >= 2 * cap`, guaranteeing `hashbrown`
/// satisfies `items <= full_capacity / 2` in steady state and exclusively performs zero-alloc
/// in-place tombstone rehashing instead of doubling the table. Includes 32 mirror control bytes.
fn swiss_table_bytes(cap: usize, entry_bytes: usize) -> Option<usize> {
    if cap == 0 {
        return Some(0);
    }
    let reserved = cap.checked_mul(2)?;
    let min_buckets = reserved.checked_mul(8)?.div_ceil(7).max(4);
    let buckets = min_buckets.checked_next_power_of_two()?;
    buckets
        .checked_mul(entry_bytes.checked_add(1)?)?
        .checked_add(32)
}

/// Conservative total host RAM estimate (slab payload + keys/freq/queues/maps/ghost)
/// for a cache holding `cap` rows of `row_bytes` bytes each.
fn estimated_total_bytes(cap: usize, row_bytes: usize) -> Option<usize> {
    if cap == 0 {
        return Some(0);
    }
    let (small_cap, main_cap, ghost_cap) = split_capacities(cap);
    let slab = cap.checked_mul(row_bytes)?;
    let keys = cap.checked_mul(std::mem::size_of::<u64>())?;
    let freq = cap; // Vec<u8>
    let queues = small_cap
        .saturating_add(main_cap)
        .saturating_add(2)
        .checked_mul(std::mem::size_of::<u32>())?;
    let index = swiss_table_bytes(cap, 16)?; // (u64, u32) padded to 16 B
    let ghost_order = ghost_cap
        .saturating_add(1)
        .checked_mul(std::mem::size_of::<u64>())?;
    let ghost_set = swiss_table_bytes(ghost_cap, std::mem::size_of::<u64>())?;

    slab.checked_add(keys)?
        .checked_add(freq)?
        .checked_add(queues)?
        .checked_add(index)?
        .checked_add(ghost_order)?
        .checked_add(ghost_set)
}

const fn split_capacities(capacity: usize) -> (usize, usize, usize) {
    if capacity < 2 {
        (0, capacity, 0)
    } else {
        let small = if capacity / 10 > 0 { capacity / 10 } else { 1 };
        let main = capacity - small;
        (small, main, main)
    }
}

/// Strictly bounded `O(1)` S3-FIFO fixed-stride row cache in userspace RAM.
///
/// - **Small FIFO (10% of slots):** absorbs one-hit cold scans without touching Main.
/// - **Main FIFO (90% of slots):** retains multi-hit hot rows using 2-bit counters (`0..=3`).
/// - **Ghost FIFO (`main_cap` keys):** tracks keys recently evicted from Small so
///   moderately hot rows with reuse distance in `(small_cap, capacity]` promote directly
///   into Main on their second lookup.
/// - **Strict RAM budget:** `max_bytes` bounds *total* memory (payload slab plus keys,
///   counters, queues, index, and ghost set), allocated fallibly so extreme budgets return
///   `Err` instead of aborting the process.
pub struct S3FifoRowCache {
    row_bytes: usize,
    capacity: usize,
    small_cap: usize,
    main_cap: usize,
    ghost_cap: usize,
    filled: usize,
    slab: Vec<u8>,
    keys: Vec<u64>,
    freq: Vec<u8>,
    index: HashMap<u64, u32>,
    small: VecDeque<u32>,
    main: VecDeque<u32>,
    ghost_order: VecDeque<u64>,
    ghost_set: HashSet<u64>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl S3FifoRowCache {
    /// Create a row cache whose total RAM footprint (payload + metadata) stays within `max_bytes`.
    pub fn try_new(row_bytes: usize, max_bytes: usize) -> Result<Self> {
        if row_bytes == 0 || max_bytes == 0 {
            return Ok(Self::disabled(row_bytes));
        }

        // Binary-search the largest row count whose total estimated footprint fits in `max_bytes`.
        let mut lo = 0usize;
        let mut hi = (max_bytes / row_bytes).min(u32::MAX as usize);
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

        let (small_cap, main_cap, ghost_cap) = split_capacities(capacity);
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

        let mut index = HashMap::new();
        index.try_reserve(capacity.saturating_mul(2)).map_err(|_| {
            LoaderError::InvalidArgument("row cache index allocation failed".into())
        })?;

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

        let mut ghost_order = VecDeque::new();
        ghost_order
            .try_reserve_exact(ghost_cap.saturating_add(1))
            .map_err(|_| {
                LoaderError::InvalidArgument("row cache ghost queue allocation failed".into())
            })?;

        let mut ghost_set = HashSet::new();
        ghost_set
            .try_reserve(ghost_cap.saturating_mul(2))
            .map_err(|_| {
                LoaderError::InvalidArgument("row cache ghost set allocation failed".into())
            })?;

        Ok(Self {
            row_bytes,
            capacity,
            small_cap,
            main_cap,
            ghost_cap,
            filled: 0,
            slab,
            keys,
            freq,
            index,
            small,
            main,
            ghost_order,
            ghost_set,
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
            ghost_cap: 0,
            filled: 0,
            slab: Vec::new(),
            keys: Vec::new(),
            freq: Vec::new(),
            index: HashMap::new(),
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost_order: VecDeque::new(),
            ghost_set: HashSet::new(),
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
    pub fn get_copy(&mut self, key: u64, dst: &mut [u8]) -> bool {
        debug_assert_eq!(dst.len(), self.row_bytes);
        if self.capacity == 0 {
            return false;
        }
        if let Some(&slot) = self.index.get(&key) {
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
        if let Some(&slot) = self.index.get(&key) {
            let s = slot as usize;
            self.freq[s] = (self.freq[s] + 1).min(3);
            return;
        }

        let in_ghost = self.ghost_set.contains(&key);
        let to_main = self.small_cap == 0 || in_ghost;

        // Invariants preserved by both branches:
        //   small.len() <= small_cap, main.len() <= main_cap,
        //   small.len() + main.len() == filled == index.len() <= capacity.
        let slot = if to_main {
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
        self.index.insert(key, slot);
        if to_main {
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

    fn record_ghost(&mut self, key: u64) {
        if self.ghost_cap == 0 || self.ghost_set.contains(&key) {
            return;
        }
        if self.ghost_order.len() >= self.ghost_cap
            && let Some(old) = self.ghost_order.pop_front()
        {
            self.ghost_set.remove(&old);
        }
        self.ghost_set.insert(key);
        self.ghost_order.push_back(key);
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
        self.index.remove(&evicted_key);
        self.record_ghost(evicted_key);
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
                self.index.remove(&evicted_key);
                self.evictions += 1;
                return slot;
            }
        }
    }

    #[must_use]
    pub fn stats(&self) -> RowCacheStats {
        RowCacheStats {
            capacity_rows: self.capacity,
            cached_rows: self.index.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_data(key: u64, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| ((key.wrapping_mul(31) + i as u64) & 0xFF) as u8)
            .collect()
    }

    #[test]
    fn disabled_single_slot_budget_and_ghost_promotion() {
        let mut off = S3FifoRowCache::try_new(16, 0).unwrap();
        let mut buf = [0u8; 16];
        off.insert(0, &row_data(0, 16));
        assert!(!off.is_enabled() && !off.get_copy(0, &mut buf));

        // Tiny budget smaller than row + metadata disables cleanly instead of overshooting.
        let too_small = S3FifoRowCache::try_new(128, 128).unwrap();
        assert!(!too_small.is_enabled());

        // Strict RAM budget: total estimated memory for allocated capacity never exceeds max_bytes.
        let budget = 64 * 1024;
        let bounded = S3FifoRowCache::try_new(128, budget).unwrap();
        let cap = bounded.stats().capacity_rows;
        assert!(cap > 0);
        assert!(estimated_total_bytes(cap, 128).unwrap() <= budget);

        // Single-slot cache.
        let one_budget = estimated_total_bytes(1, 16).unwrap();
        let mut one = S3FifoRowCache::try_new(16, one_budget).unwrap();
        assert_eq!(one.stats().capacity_rows, 1);
        one.insert(7, &row_data(7, 16));
        assert!(one.get_copy(7, &mut buf) && buf == row_data(7, 16).as_slice());
        one.insert(8, &row_data(8, 16));
        assert!(!one.get_copy(7, &mut buf) && one.get_copy(8, &mut buf));

        // 10 slots -> small=1, main=9, ghost=9.
        let ten_budget = estimated_total_bytes(10, 32).unwrap();
        let mut cache = S3FifoRowCache::try_new(32, ten_budget).unwrap();
        assert_eq!(cache.stats().capacity_rows, 10);
        assert_eq!(
            (cache.small_cap, cache.main_cap, cache.ghost_cap),
            (1, 9, 9)
        );

        let mut b32 = [0u8; 32];
        // Warmup under cold scan must keep small <= small_cap (never bloat small to capacity).
        for k in 0..50u64 {
            cache.insert(k, &row_data(k, 32));
            assert!(cache.small.len() <= cache.small_cap);
            assert!(cache.main.len() <= cache.main_cap);
        }
        assert_eq!(cache.small.len(), 1);
        assert_eq!(cache.main.len(), 0);

        // Ghost promotion: key 45 was evicted from Small into Ghost (reuse distance 5 > small_cap=1).
        // Re-inserting 45 promotes it straight into Main!
        assert!(!cache.get_copy(45, &mut b32));
        cache.insert(45, &row_data(45, 32));
        assert_eq!(cache.main.len(), 1);
        assert!(cache.get_copy(45, &mut b32));

        // Promote 7 more hot keys into Main, then verify all 8 survive a 150-key cold scan.
        for k in 200..207u64 {
            cache.insert(k, &row_data(k, 32));
            assert!(cache.get_copy(k, &mut b32)); // freq=1 in Small -> promotes on next Small eviction
        }
        for k in 1000..1150u64 {
            assert!(!cache.get_copy(k, &mut b32));
            cache.insert(k, &row_data(k, 32));
            assert!(cache.small.len() <= cache.small_cap);
            assert!(cache.main.len() <= cache.main_cap);
        }
        assert!(cache.get_copy(45, &mut b32));
        for k in 200..207u64 {
            assert!(
                cache.get_copy(k, &mut b32),
                "hot key {k} evicted by cold scan"
            );
        }

        // Steady-state churn must rehash in place with zero SwissTable capacity growth.
        let init_index_cap = cache.index.capacity();
        let init_ghost_cap = cache.ghost_set.capacity();
        for k in 10_000..15_000u64 {
            cache.insert(k, &row_data(k, 32));
        }
        assert_eq!(cache.index.capacity(), init_index_cap);
        assert_eq!(cache.ghost_set.capacity(), init_ghost_cap);
    }
}
