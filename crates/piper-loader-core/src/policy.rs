use std::collections::HashMap;

/// Unique `(group_id, item_id)` key inside `SlabPool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ItemKey {
    pub group: u32,
    pub item: u32,
}

/// Built-in fast local eviction policies selectable at `SlabPool` creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyKind {
    S3Fifo,
    WTinyLfu,
    Lru,
}

impl PolicyKind {
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "s3_fifo" | "s3fifo" => Some(Self::S3Fifo),
            "w_tinylfu" | "wtinylfu" | "tinylfu" => Some(Self::WTinyLfu),
            "lru" => Some(Self::Lru),
            _ => None,
        }
    }
}

/// Pluggable sub-microsecond eviction/admission policy running inside Rust.
///
/// Higher-level model-aware strategies (cross-layer prediction, router lookahead,
/// static profiling hot sets) live in `piper-engine` and drive `SlabPool` via
/// `pin()`/`unpin()`.
pub trait EvictionPolicy: Send + Sync {
    fn on_access(&mut self, key: ItemKey, hit: bool);
    fn should_admit(&self, candidate: ItemKey, victim: ItemKey) -> bool;
    fn pick_victim(&self, candidates: &[(usize, ItemKey)]) -> Option<usize>;
    fn on_evict(&mut self, key: ItemKey);
    fn reset(&mut self);
}

#[must_use]
pub fn make_policy(kind: PolicyKind, capacity_hint: usize) -> Box<dyn EvictionPolicy> {
    match kind {
        PolicyKind::S3Fifo => Box::new(S3FifoPolicy::new()),
        PolicyKind::WTinyLfu => Box::new(WTinyLfuPolicy::new(capacity_hint)),
        PolicyKind::Lru => Box::new(LruPolicy::new()),
    }
}

// --- S3-FIFO / 2-bit scan-resistant frequency + recency policy --------------

#[derive(Default)]
pub struct S3FifoPolicy {
    clock: u64,
    // (2-bit frequency 0..=3, last_access_clock)
    state: HashMap<ItemKey, (u8, u64)>,
}

impl S3FifoPolicy {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl EvictionPolicy for S3FifoPolicy {
    fn on_access(&mut self, key: ItemKey, _hit: bool) {
        self.clock = self.clock.wrapping_add(1);
        let clk = self.clock;
        self.state
            .entry(key)
            .and_modify(|(freq, ts)| {
                *freq = (*freq).saturating_add(1).min(3);
                *ts = clk;
            })
            .or_insert((0, clk));
        // Periodic aging every 16k accesses prevents stale lock-in on domain shifts.
        if (clk & 0x3FFF) == 0 {
            for (freq, _) in self.state.values_mut() {
                *freq >>= 1;
            }
        }
    }

    fn should_admit(&self, candidate: ItemKey, victim: ItemKey) -> bool {
        let cand_freq = self.state.get(&candidate).map_or(0, |&(f, _)| f);
        let vic_freq = self.state.get(&victim).map_or(0, |&(f, _)| f);
        cand_freq >= vic_freq
    }

    fn pick_victim(&self, candidates: &[(usize, ItemKey)]) -> Option<usize> {
        candidates
            .iter()
            .min_by_key(|&&(_, k)| self.state.get(&k).copied().unwrap_or((0, 0)))
            .map(|&(slot_id, _)| slot_id)
    }

    fn on_evict(&mut self, key: ItemKey) {
        if let Some((freq, _)) = self.state.get_mut(&key) {
            *freq >>= 1;
        }
    }

    fn reset(&mut self) {
        self.clock = 0;
        self.state.clear();
    }
}

// --- W-TinyLFU (4-row 4-bit Count-Min Sketch + LRU tie-break) ---------------

const SEEDS: [u64; 4] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
];

pub struct WTinyLfuPolicy {
    mask: usize,
    rows: [Vec<u8>; 4],
    samples: usize,
    reset_threshold: usize,
    clock: u64,
    last_seen: HashMap<ItemKey, u64>,
}

impl WTinyLfuPolicy {
    #[must_use]
    pub fn new(capacity_hint: usize) -> Self {
        let target = (4 * capacity_hint.max(1)).max(64);
        let width = target.next_power_of_two().min(65_536);
        Self {
            mask: width - 1,
            rows: [
                vec![0; width],
                vec![0; width],
                vec![0; width],
                vec![0; width],
            ],
            samples: 0,
            reset_threshold: (10 * capacity_hint.max(1)).max(64),
            clock: 0,
            last_seen: HashMap::new(),
        }
    }

    #[inline]
    fn hash_idx(&self, key: ItemKey, seed: u64) -> usize {
        let base = ((key.group as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (key.item as u64 + 1);
        let mut h = base.wrapping_mul(seed);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (((h >> 32) ^ h) as usize) & self.mask
    }

    #[inline]
    fn estimate(&self, key: ItemKey) -> u8 {
        let mut min_v = 15u8;
        for (row, &seed) in self.rows.iter().zip(&SEEDS) {
            min_v = min_v.min(row[self.hash_idx(key, seed)]);
        }
        min_v
    }
}

impl EvictionPolicy for WTinyLfuPolicy {
    fn on_access(&mut self, key: ItemKey, _hit: bool) {
        self.clock = self.clock.wrapping_add(1);
        self.last_seen.insert(key, self.clock);
        let idxs = [
            self.hash_idx(key, SEEDS[0]),
            self.hash_idx(key, SEEDS[1]),
            self.hash_idx(key, SEEDS[2]),
            self.hash_idx(key, SEEDS[3]),
        ];
        for (row, idx) in self.rows.iter_mut().zip(idxs) {
            if row[idx] < 15 {
                row[idx] += 1;
            }
        }
        self.samples += 1;
        if self.samples >= self.reset_threshold {
            for row in &mut self.rows {
                for b in row.iter_mut() {
                    *b >>= 1;
                }
            }
            self.samples >>= 1;
        }
    }

    fn should_admit(&self, candidate: ItemKey, victim: ItemKey) -> bool {
        self.estimate(candidate) >= self.estimate(victim)
    }

    fn pick_victim(&self, candidates: &[(usize, ItemKey)]) -> Option<usize> {
        candidates
            .iter()
            .min_by_key(|&&(_, k)| {
                (
                    self.estimate(k),
                    self.last_seen.get(&k).copied().unwrap_or(0),
                )
            })
            .map(|&(slot_id, _)| slot_id)
    }

    fn on_evict(&mut self, key: ItemKey) {
        self.last_seen.remove(&key);
    }

    fn reset(&mut self) {
        for row in &mut self.rows {
            row.fill(0);
        }
        self.samples = 0;
        self.clock = 0;
        self.last_seen.clear();
    }
}

// --- Pure LRU baseline ------------------------------------------------------

#[derive(Default)]
pub struct LruPolicy {
    clock: u64,
    last_seen: HashMap<ItemKey, u64>,
}

impl LruPolicy {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl EvictionPolicy for LruPolicy {
    fn on_access(&mut self, key: ItemKey, _hit: bool) {
        self.clock = self.clock.wrapping_add(1);
        self.last_seen.insert(key, self.clock);
    }

    fn should_admit(&self, _candidate: ItemKey, _victim: ItemKey) -> bool {
        true
    }

    fn pick_victim(&self, candidates: &[(usize, ItemKey)]) -> Option<usize> {
        candidates
            .iter()
            .min_by_key(|&&(_, k)| self.last_seen.get(&k).copied().unwrap_or(0))
            .map(|&(slot_id, _)| slot_id)
    }

    fn on_evict(&mut self, key: ItemKey) {
        self.last_seen.remove(&key);
    }

    fn reset(&mut self) {
        self.clock = 0;
        self.last_seen.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s3fifo_and_wtinylfu_protect_hot_items_from_cold_scans() {
        let hot = ItemKey { group: 0, item: 1 };
        let cold = ItemKey { group: 0, item: 99 };
        for kind in [PolicyKind::S3Fifo, PolicyKind::WTinyLfu] {
            let mut pol = make_policy(kind, 16);
            for _ in 0..5 {
                pol.on_access(hot, true);
            }
            pol.on_access(cold, false);
            assert!(!pol.should_admit(cold, hot));
            assert_eq!(pol.pick_victim(&[(0, hot), (1, cold)]), Some(1));
        }
    }
}
