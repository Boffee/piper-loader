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
    // and compact flat index + 4-way ghost FIFO keeps >85% payload density on 128-B rows.
    let budget = 64 * 1024;
    let bounded = S3FifoRowCache::try_new(128, budget, usize::MAX).unwrap();
    let cap = bounded.stats().max_cached_rows;
    assert!(cap > 430);
    assert!(estimated_total_bytes(cap, 128, usize::MAX).unwrap() <= budget);
    assert!(estimated_total_bytes(cap + 1, 128, usize::MAX).unwrap() > budget);

    // Single-slot cache.
    let one_budget = estimated_total_bytes(1, 16, usize::MAX).unwrap();
    let mut one = S3FifoRowCache::try_new(16, one_budget, usize::MAX).unwrap();
    assert_eq!(one.stats().max_cached_rows, 1);
    one.insert(7, &row_data(7, 16));
    assert!(one.get_copy(7, &mut buf) && buf == row_data(7, 16).as_slice());
    one.insert(8, &row_data(8, 16));
    assert!(!one.get_copy(7, &mut buf) && one.get_copy(8, &mut buf));

    // 20 slots -> small=2 (10%), main=18 (90%).
    let twenty_budget = estimated_total_bytes(20, 32, usize::MAX).unwrap();
    let mut cache = S3FifoRowCache::try_new(32, twenty_budget, usize::MAX).unwrap();
    assert_eq!(cache.stats().max_cached_rows, 20);
    assert_eq!((cache.small_capacity, cache.main_capacity), (2, 18));

    let mut b32 = [0u8; 32];
    // Warmup under cold scan must keep small <= small_capacity (never bloat small to capacity).
    for k in 0..50u64 {
        cache.insert(k, &row_data(k, 32));
        let st = cache.storage.as_ref().unwrap();
        assert!(st.small.len() <= cache.small_capacity);
        assert!(st.main.len() <= cache.main_capacity);
    }
    assert_eq!(cache.storage.as_ref().unwrap().small.len(), 2);
    assert_eq!(cache.storage.as_ref().unwrap().main.len(), 0);

    // Promote 16 hot keys into Main via 2nd hits inside Small, then verify all 16 survive
    // an arbitrary 200-key one-hit cold scan (using >80% of cache for scan-protected hot keys).
    for k in 200..216u64 {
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
    for k in 200..216u64 {
        assert!(
            cache.get_copy(k, &mut b32),
            "hot key {k} evicted by cold scan"
        );
        assert_eq!(b32, row_data(k, 32).as_slice());
    }
    assert_eq!(cache.stats().num_cached_rows, 18);
}

#[test]
fn exact_ram_budget_bounds_and_ghost_edge_cases() {
    // Overflow-safe `usize::MAX` inputs and zero-ghost full-table / single-slot configurations.
    assert!(
        !S3FifoRowCache::try_new(usize::MAX, usize::MAX, usize::MAX)
            .unwrap()
            .is_enabled()
    );
    let clamped = S3FifoRowCache::try_new(128, 64 * 1024, 5).unwrap();
    assert_eq!((clamped.small_capacity, clamped.main_capacity), (0, 5));
    assert!(clamped.storage.as_ref().unwrap().ghost.is_empty());
    // Full-table budgets must not be charged Ghost metadata (small=0, ghost=0):
    // 100 rows * 32 B estimates 5116 B full-table (slab=3200, keys=800, freq=100, queues=416,
    // buckets=600, ghost=0), so 5116 B fits all 100 rows without eviction while 5115 B falls back
    // to a partial evicting cache with Ghost.
    let exact_full = estimated_total_bytes(100, 32, 100).unwrap();
    assert_eq!(exact_full, 5116);
    let full_table = S3FifoRowCache::try_new(32, exact_full, 100).unwrap();
    assert_eq!(full_table.stats().max_cached_rows, 100);
    assert_eq!(
        (full_table.small_capacity, full_table.main_capacity),
        (0, 100)
    );
    assert!(full_table.storage.as_ref().unwrap().ghost.is_empty());
    let just_below_full = S3FifoRowCache::try_new(32, exact_full - 1, 100).unwrap();
    assert!(just_below_full.stats().max_cached_rows < 100);
    assert!(just_below_full.small_capacity > 0);
    assert!(!just_below_full.storage.as_ref().unwrap().ghost.is_empty());
    let one = S3FifoRowCache::try_new(
        16,
        estimated_total_bytes(1, 16, usize::MAX).unwrap(),
        usize::MAX,
    )
    .unwrap();
    assert_eq!((one.small_capacity, one.main_capacity), (0, 1));
    assert!(one.storage.as_ref().unwrap().ghost.is_empty());

    // Exact RAM budget bound across small capacities and tiny rows (including 2-step decrement
    // boundaries such as row_bytes=1, max_bytes=75).
    for row_bytes in [1usize, 16, 128] {
        for expected_cap in 0usize..=64 {
            let max_bytes =
                estimated_total_bytes(expected_cap + 1, row_bytes, usize::MAX).unwrap() - 1;
            let exact = S3FifoRowCache::try_new(row_bytes, max_bytes, usize::MAX).unwrap();
            assert_eq!(
                exact.stats().max_cached_rows,
                expected_cap,
                "row_bytes={row_bytes}, max_bytes={max_bytes}"
            );
            assert!(
                estimated_total_bytes(expected_cap, row_bytes, usize::MAX).unwrap() <= max_bytes
            );
        }
    }

    // Two-slot cache (`small=1, main=1, ghost=4`): Ghost promotes an evicted Small key into Main
    // and consumes its fingerprint on revisit.
    let mut buf = [0u8; 16];
    let two_budget = estimated_total_bytes(2, 16, usize::MAX).unwrap();
    let mut two = S3FifoRowCache::try_new(16, two_budget, usize::MAX).unwrap();
    assert_eq!((two.small_capacity, two.main_capacity), (1, 1));
    assert_eq!(two.storage.as_ref().unwrap().ghost.len(), GHOST_WAYS);
    two.insert(10, &row_data(10, 16));
    two.insert(11, &row_data(11, 16)); // evicts key 10 from Small -> Ghost
    assert!(!two.get_copy(10, &mut buf) && two.get_copy(11, &mut buf));
    two.insert(10, &row_data(10, 16)); // Ghost hit -> promoted directly into Main
    assert_eq!(two.stats().num_cached_rows, 2);
    assert!(two.storage.as_ref().unwrap().ghost.iter().all(|&f| f == 0));
    assert!(two.get_copy(10, &mut buf) && buf == row_data(10, 16).as_slice());
    assert!(two.get_copy(11, &mut buf) && buf == row_data(11, 16).as_slice());
}

#[test]
fn cyclic_working_set_above_small_populates_main_via_ghost() {
    // 100 slots -> small=10 (10%), main=90 (90%). Pin seeds so fixed-pass assertions and
    // adversarial 4-way collision seeds (`0x36b9_7277_4606_6927`, `0xacc1_e5c1_2ae2_6654`) are
    // 100% deterministic instead of flaking under unlucky `RandomState` clustering.
    let budget = estimated_total_bytes(100, 32, usize::MAX).unwrap();
    for &(seed, working_set, passes) in &[
        (0x1234_5678_9abc_def0u64, 20u64, 4usize),
        (0x1234_5678_9abc_def0u64, 60u64, 4usize),
        (0x1234_5678_9abc_def0u64, 90u64, 5usize),
        (0x36b9_7277_4606_6927u64, 90u64, 7usize),
        (0xacc1_e5c1_2ae2_6654u64, 90u64, 8usize),
    ] {
        let mut cache = S3FifoRowCache::try_new(32, budget, usize::MAX).unwrap();
        cache.hash_seed = seed;
        assert_eq!(cache.stats().max_cached_rows, 100);
        assert_eq!((cache.small_capacity, cache.main_capacity), (10, 90));

        let mut buf = [0u8; 32];
        let mut final_pass_hits = 0u64;
        for _ in 0..passes {
            let hits_before = cache.stats().hits;
            for k in 0..working_set {
                if cache.get_copy(k, &mut buf) {
                    assert_eq!(buf, row_data(k, 32).as_slice());
                } else {
                    cache.insert(k, &row_data(k, 32));
                }
            }
            final_pass_hits = cache.stats().hits - hits_before;
        }
        assert_eq!(
            final_pass_hits, working_set,
            "seed={seed:#x}, working_set={working_set}, passes={passes}"
        );
        assert_eq!(
            cache.stats().num_cached_rows,
            working_set as usize,
            "seed={seed:#x}, working_set={working_set}: main queue stayed underutilized"
        );
    }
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
        let budget = estimated_total_bytes(target_cap, 16, usize::MAX).unwrap();
        let mut cache = S3FifoRowCache::try_new(16, budget, usize::MAX).unwrap();
        assert_eq!(cache.stats().max_cached_rows, target_cap);
        let init_caps = {
            let st = cache.storage.as_ref().unwrap();
            (
                st.buckets.capacity(),
                st.ghost.capacity(),
                st.small.capacity(),
                st.main.capacity(),
            )
        };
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
        // Verify zero post-init reallocations and exact live-entry / queue / ghost invariants.
        let st = cache.storage.as_ref().unwrap();
        assert_eq!(
            (
                st.buckets.capacity(),
                st.ghost.capacity(),
                st.small.capacity(),
                st.main.capacity(),
            ),
            init_caps
        );
        assert!(st.small.len() <= cache.small_capacity);
        assert!(st.main.len() <= cache.main_capacity);
        let (ghost_sets, ghost_remainder) = st.ghost.as_chunks::<GHOST_WAYS>();
        assert!(ghost_remainder.is_empty());
        for set in ghost_sets {
            // Non-zero fingerprints are always packed left before trailing zero sentinels.
            let first_zero = set.iter().position(|&f| f == 0).unwrap_or(GHOST_WAYS);
            assert!(set[first_zero..].iter().all(|&f| f == 0));
        }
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

    let budget = estimated_total_bytes(8, 32, usize::MAX).unwrap();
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
    assert!(cache.storage.as_ref().unwrap().ghost.len() > 400_000);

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
