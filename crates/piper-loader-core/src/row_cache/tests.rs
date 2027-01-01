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
fn cyclic_working_set_above_small_populates_main_via_ghost() {
    // 100 slots -> small=25, main=75. A cyclic working set larger than Small (60 rows, and
    // 90 rows) must promote into Main via the Ghost queue rather than thrashing at 0% hits
    // while 75% of RAM sits empty.
    for &(working_set, passes, min_final_pass_hits) in &[(60u64, 4, 58u64), (90u64, 5, 85u64)] {
        let budget = estimated_total_bytes(100, 32).unwrap();
        let mut cache = S3FifoRowCache::try_new(32, budget, usize::MAX).unwrap();
        assert_eq!(cache.stats().max_cached_rows, 100);
        assert_eq!((cache.small_capacity, cache.main_capacity), (25, 75));

        let mut buf = [0u8; 32];
        let mut final_pass_hits = 0u64;
        for pass in 0..passes {
            let hits_before = cache.stats().hits;
            for k in 0..working_set {
                if cache.get_copy(k, &mut buf) {
                    assert_eq!(buf, row_data(k, 32).as_slice());
                } else {
                    cache.insert(k, &row_data(k, 32));
                }
            }
            if pass + 1 == passes {
                final_pass_hits = cache.stats().hits - hits_before;
            }
        }
        assert!(
            final_pass_hits >= min_final_pass_hits,
            "working_set={working_set}: expected >= {min_final_pass_hits} hits on final pass, \
             got {final_pass_hits} (cached={})",
            cache.stats().num_cached_rows
        );
        assert!(
            cache.stats().num_cached_rows >= min_final_pass_hits as usize,
            "working_set={working_set}: main queue stayed underutilized (cached={})",
            cache.stats().num_cached_rows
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
