use std::collections::{HashMap, VecDeque};

/// Strictly bounded `O(1)` 2-queue S3-FIFO fixed-stride row cache in userspace RAM.
///
/// - **Small FIFO (10% of slots):** absorbs one-hit cold scans without touching Main.
/// - **Main FIFO (90% of slots):** retains multi-hit hot rows using 2-bit counters (`0..=3`).
#[derive(Debug, Clone, Copy, Default)]
pub struct RowCacheStats {
    pub capacity_rows: usize,
    pub cached_rows: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

pub struct S3FifoRowCache {
    row_bytes: usize,
    capacity: usize,
    small_cap: usize,
    main_cap: usize,
    filled: usize,
    slab: Vec<u8>,
    meta: Vec<(u64, u8)>, // (row_key, 2-bit freq 0..=3)
    index: HashMap<u64, u32>,
    small: VecDeque<u32>,
    main: VecDeque<u32>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl S3FifoRowCache {
    /// Create a row cache capped at `max_bytes` of row payload (`< row_bytes` disables it).
    #[must_use]
    pub fn new(row_bytes: usize, max_bytes: usize) -> Self {
        let capacity = max_bytes
            .checked_div(row_bytes)
            .unwrap_or(0)
            .min(u32::MAX as usize);
        let (small_cap, main_cap) = if capacity < 2 {
            (0, capacity)
        } else {
            let s = (capacity / 10).max(1);
            (s, capacity - s)
        };
        Self {
            row_bytes,
            capacity,
            small_cap,
            main_cap,
            filled: 0,
            slab: vec![0u8; capacity.checked_mul(row_bytes).expect("cache slab fits")],
            meta: vec![(0, 0); capacity],
            index: HashMap::with_capacity(capacity),
            small: VecDeque::with_capacity(small_cap.saturating_add(1)),
            main: VecDeque::with_capacity(main_cap.saturating_add(1)),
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
            self.meta[s].1 = (self.meta[s].1 + 1).min(3);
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
            self.meta[slot as usize].1 = (self.meta[slot as usize].1 + 1).min(3);
            return;
        }
        let slot = if self.filled < self.capacity {
            let s = self.filled as u32;
            self.filled += 1;
            s
        } else if self.small_cap > 0 && self.small.len() >= self.small_cap {
            self.evict_small()
        } else {
            self.evict_main()
        };

        let s = slot as usize;
        let off = s * self.row_bytes;
        self.slab[off..off + self.row_bytes].copy_from_slice(src);
        self.meta[s] = (key, 0);
        self.index.insert(key, slot);
        if self.small_cap == 0 {
            self.main.push_back(slot);
        } else {
            self.small.push_back(slot);
        }
    }

    fn evict_small(&mut self) -> u32 {
        while let Some(slot) = self.small.pop_front() {
            let (evicted_key, freq) = &mut self.meta[slot as usize];
            if *freq > 0 {
                *freq = 0;
                self.main.push_back(slot);
                if self.main.len() > self.main_cap {
                    return self.evict_main();
                }
            } else {
                let k = *evicted_key;
                self.index.remove(&k);
                self.evictions += 1;
                return slot;
            }
        }
        self.evict_main()
    }

    fn evict_main(&mut self) -> u32 {
        loop {
            let slot = self.main.pop_front().expect("Main queue non-empty");
            let (evicted_key, freq) = &mut self.meta[slot as usize];
            if *freq > 0 {
                *freq -= 1;
                self.main.push_back(slot);
            } else {
                let k = *evicted_key;
                self.index.remove(&k);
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
    fn disabled_single_slot_and_scan_resistance() {
        let mut off = S3FifoRowCache::new(16, 0);
        let mut buf = [0u8; 16];
        off.insert(0, &row_data(0, 16));
        assert!(!off.is_enabled() && !off.get_copy(0, &mut buf));

        let mut one = S3FifoRowCache::new(16, 16);
        one.insert(7, &row_data(7, 16));
        assert!(one.get_copy(7, &mut buf) && buf == row_data(7, 16).as_slice());
        one.insert(8, &row_data(8, 16));
        assert!(!one.get_copy(7, &mut buf) && one.get_copy(8, &mut buf));

        // 10 slots -> small=1, main=9. Hot rows survive an arbitrary one-hit cold scan.
        let mut cache = S3FifoRowCache::new(32, 320);
        let mut b32 = [0u8; 32];
        for k in 0..8u64 {
            cache.insert(k, &row_data(k, 32));
            assert!(cache.get_copy(k, &mut b32));
        }
        for k in 100..250u64 {
            assert!(!cache.get_copy(k, &mut b32));
            cache.insert(k, &row_data(k, 32));
        }
        assert_eq!(
            (0..8u64).filter(|&k| cache.get_copy(k, &mut b32)).count(),
            8
        );
        assert_eq!(cache.stats().cached_rows, 10);
    }
}
