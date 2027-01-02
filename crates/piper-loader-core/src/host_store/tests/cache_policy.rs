use super::*;
use std::fs::File;
use std::io::Write;

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn pinned_demotes_to_pageable_and_promotes_back_without_disk_reread() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("blob.bin");
    let payload_a = vec![0x11u8; 4096];
    let payload_b = vec![0x22u8; 4096];
    let payload_c = vec![0x33u8; 4096];
    {
        let mut f = File::create(&p).unwrap();
        f.write_all(&payload_a).unwrap();
        f.write_all(&payload_b).unwrap();
        f.write_all(&payload_c).unwrap();
    }
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 8192,
            chunk_bytes: 4096,
            direct_io: true,
        },
    )
    .unwrap();

    let wa = store
        .register_entry(EntryBacking::File {
            fingerprint: fp.clone(),
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        })
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::File {
            fingerprint: fp.clone(),
            layout: SliceLayout::Contiguous { offset: 4096 },
            nbytes: 4096,
        })
        .unwrap();
    let wc = store
        .register_entry(EntryBacking::File {
            fingerprint: fp,
            layout: SliceLayout::Contiguous { offset: 8192 },
            nbytes: 4096,
        })
        .unwrap();

    let mut dst = vec![0u8; 4096];
    let s = StreamHandle(1);

    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(dst, payload_a);
    assert_eq!(store.stats().num_pinned_entries, 1);

    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().pinned_hits, 1);

    // Cool `wa` so `wb` (freq 1 > 0) demotes `wa` from pinned -> pageable on Step 1.
    store.cool_entries(&[wa]);
    transfer_into(&store, wb, &mut dst, s, None).unwrap();
    assert_eq!(dst, payload_b);
    assert_eq!(store.stats().demotions, 1);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 1);

    // Hitting `wa` from pageable incurs 0 disk reads; on the 3rd hit (`freq = 3 >= wb(1) + 2`),
    // `wa` promotes back to pinned and demotes `wb` to pageable.
    let reads_before = store.stats().disk_reads;
    for _ in 0..2 {
        transfer_into(&store, wa, &mut dst, s, None).unwrap();
        assert_eq!(dst, payload_a);
        assert_eq!(store.stats().promotions, 0);
    }
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(dst, payload_a);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(store.stats().pageable_hits, 3);
    assert_eq!(store.stats().promotions, 1);
    assert_eq!(store.stats().demotions, 2);

    // Cold `wc` (freq 1 < wa's freq 3) misses pinned and enters free pageable space directly.
    transfer_into(&store, wc, &mut dst, s, None).unwrap();
    assert_eq!(dst, payload_c);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 2);
}

#[test]
fn pageable_promotion_under_full_pageable_never_evicts_itself() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 4096,
            chunk_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    let wa = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xAA; 4096])))
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xBB; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    let s = StreamHandle(1);

    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    store.cool_entries(&[wa]);
    transfer_into(&store, wb, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 1);

    store.cool_entries(&[wb]);
    dst.fill(0);
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xAA; 4096]);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().pinned_used_bytes, 4096);
    // `wb` cleanly swaps into `wa`'s vacated pageable slot rather than being dropped.
    assert_eq!(store.stats().num_pageable_entries, 1);
    assert_eq!(store.stats().pageable_used_bytes, 4096);
    assert_eq!(store.read_cpu_bytes(wb).unwrap(), vec![0xBB; 4096]);
}

#[test]
fn alloc_with_eviction_trims_empty_slabs_for_oversized_weight() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    // Two 4096B slabs fill the 8192B cap; then an 8192B weight requires trimming them!
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 8192,
            max_pageable_bytes: 0,
            chunk_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    let s1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11; 4096])))
        .unwrap();
    let s2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22; 4096])))
        .unwrap();
    let big = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x99; 8192])))
        .unwrap();
    let mut dst4 = vec![0u8; 4096];
    let mut dst8 = vec![0u8; 8192];
    let s = StreamHandle(1);

    transfer_into(&store, s1, &mut dst4, s, None).unwrap();
    transfer_into(&store, s2, &mut dst4, s, None).unwrap();
    assert_eq!(store.stats().pinned_reserved_bytes, 8192);

    // `big` climbs past `s1`/`s2` (`freq = 3 >= 1 + 2`) on the 3rd touch, evicts s1+s2,
    // trims the empty 4096B slabs, and caches in a fresh 8192B slab!
    for _ in 0..3 {
        transfer_into(&store, big, &mut dst8, s, None).unwrap();
    }
    assert_eq!(dst8, vec![0x99; 8192]);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().pinned_used_bytes, 8192);
}

#[test]
fn pageable_promotion_is_deferred_while_active_reader_holds_pin() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 4096,
            chunk_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    let wa = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xAA; 4096])))
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xBB; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    let s = StreamHandle(1);

    // Put `wa` in pageable RAM by cooling `wa`, then loading `wb` (demotes `wa` to pageable).
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    store.cool_entries(&[wa]);
    transfer_into(&store, wb, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().num_pageable_entries, 1);

    // Cool `wb` so `wa` qualifies for immediate promotion, then hold an active `EntryReadLease`
    // on `wa` outside `cache`.
    store.cool_entries(&[wb]);
    let pin = {
        let mut g = store.cache.lock();
        EntryReadLease::acquire(&store.cache, &mut g, wa)
    };
    let promos_before = store.stats().promotions;
    dst.fill(0);
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    // Must bounce-stream without promoting or freeing `wa`'s pageable RAM span!
    assert_eq!(dst, vec![0xAA; 4096]);
    assert_eq!(store.stats().promotions, promos_before);
    assert_eq!(store.stats().num_pageable_entries, 1);

    // Once the active reader drops its pin, the next hit promotes cleanly.
    drop(pin);
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().promotions, promos_before + 1);
}

#[test]
fn cyclic_dense_loop_exceeding_pinned_has_zero_pinned_pageable_thrashing() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    // 3 blocks fit in pinned, 3 blocks fit in pageable; working set is 5 blocks (> pinned, <= total).
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 3 * SZ,
            max_pageable_bytes: 3 * SZ,
            chunk_bytes: 3 * SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let blocks: Vec<EntryId> = (0..5u8)
        .map(|i| {
            store
                .register_entry(EntryBacking::Memory(Arc::new(vec![0x10 + i; SZ])))
                .unwrap()
        })
        .collect();
    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];

    // Cycle 1: 3 blocks populate pinned, 2 blocks populate pageable.
    for (i, &eid) in blocks.iter().enumerate() {
        transfer_into(&store, eid, &mut dst, s, None).unwrap();
        assert_eq!(dst, vec![0x10 + i as u8; SZ]);
    }
    let st1 = store.stats();
    assert_eq!(st1.num_pinned_entries, 3);
    assert_eq!(st1.num_pageable_entries, 2);
    assert_eq!(st1.disk_reads, 5);
    assert_eq!(st1.promotions, 0);
    assert_eq!(st1.demotions, 0);

    // Additional full cycles (crossing 8x-budget periodic halving: 5 + 10*5 = 55 > 48 blocks):
    // must maintain 0 promotions, 0 demotions, and 0 new disk reads.
    let cycles = if cfg!(miri) { 10u64 } else { 25u64 };
    for _ in 0..cycles {
        for (i, &eid) in blocks.iter().enumerate() {
            transfer_into(&store, eid, &mut dst, s, None).unwrap();
            assert_eq!(dst[0], 0x10 + i as u8);
        }
    }
    let st_end = store.stats();
    assert_eq!(st_end.disk_reads, 5);
    assert_eq!(st_end.promotions, 0);
    assert_eq!(st_end.demotions, 0);
    assert_eq!(st_end.pinned_hits, cycles * 3);
    assert_eq!(st_end.pageable_hits, cycles * 2);
}

#[test]
fn cyclic_dense_loop_exceeding_total_ram_has_zero_disk_thrashing_across_decays() {
    const SZ: usize = 4096;
    // Test 5 (1.67x), 9 (3x), and 100 (33.3x >> 8x decay window!) blocks on 3-block RAM.
    // Under Miri, 28 (> 8 * 3 = 24) blocks x 2 cycles crosses the 8x decay window every cycle.
    let (block_counts, cycles): (&[usize], u64) = if cfg!(miri) {
        (&[5, 28], 2)
    } else {
        (&[5, 9, 100], 15)
    };
    for &num_blocks in block_counts {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 3 * SZ,
                max_pageable_bytes: 0,
                chunk_bytes: 3 * SZ,
                direct_io: false,
            },
        )
        .unwrap();

        let blocks: Vec<EntryId> = (0..num_blocks)
            .map(|i| {
                store
                    .register_entry(EntryBacking::Memory(Arc::new(vec![(i + 1) as u8; SZ])))
                    .unwrap()
            })
            .collect();
        let s = StreamHandle(1);
        let mut dst = vec![0u8; SZ];

        // Cycle 1 admits the first 3 blocks into pinned RAM.
        for &eid in &blocks {
            transfer_into(&store, eid, &mut dst, s, None).unwrap();
        }
        assert_eq!(store.stats().num_pinned_entries, 3);
        assert_eq!(store.stats().disk_reads, num_blocks as u64);

        // Subsequent cycles cross periodic halvings; cached blocks must NEVER be
        // evicted by equal-frequency cyclic siblings (exactly 3 pinned hits per cycle).
        for cycle in 1..=cycles {
            for (i, &eid) in blocks.iter().enumerate() {
                transfer_into(&store, eid, &mut dst, s, None).unwrap();
                assert_eq!(dst[0], (i + 1) as u8);
            }
            let st = store.stats();
            assert_eq!(
                st.pinned_hits,
                cycle * 3,
                "thrashing detected on cycle {cycle} for {num_blocks} blocks"
            );
            assert_eq!(
                st.disk_reads,
                num_blocks as u64 + cycle * (num_blocks as u64 - 3)
            );
        }
    }
}

#[test]
fn hot_moe_expert_climbs_and_promotes_and_periodic_decay_ages_out_stale_weights() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: 2 * SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let e0 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x10; SZ])))
        .unwrap();
    let e1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x20; SZ])))
        .unwrap();
    let e2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x30; SZ])))
        .unwrap();
    let e3 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x40; SZ])))
        .unwrap();
    let e_new = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x50; SZ])))
        .unwrap();
    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];

    // Fill pinned = [e0(1), e1(1)], pageable = [e2(1), e3(1)].
    for &w in &[e0, e1, e2, e3] {
        transfer_into(&store, w, &mut dst, s, None).unwrap();
    }
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().num_pageable_entries, 2);

    // 1. Hot expert `e2` climbs in pageable: hit 1 (`freq=2`) stays in pageable;
    //    hit 2 (`freq=3 >= e0(1) + 2`) promotes to pinned and demotes LRU `e0` to pageable.
    let reads_before = store.stats().disk_reads;
    transfer_into(&store, e2, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().promotions, 0);
    transfer_into(&store, e2, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().promotions, 1);
    assert_eq!(store.stats().demotions, 1);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(dst, vec![0x30; SZ]);

    // 2. Saturate pinned residents `[e1, e2]` to `MAX_FREQUENCY = 7`, then stop touching them.
    //    Without calling `cool_entries`, repeated reads of `e_new` trigger periodic halvings
    //    that age `[e1, e2]` down until `e_new` beats them and promotes into pinned RAM.
    for _ in 0..8 {
        transfer_into(&store, e1, &mut dst, s, None).unwrap();
        transfer_into(&store, e2, &mut dst, s, None).unwrap();
    }
    let mut admitted_pinned = false;
    for _ in 0..120 {
        let pinned_before = store.stats().pinned_hits;
        transfer_into(&store, e_new, &mut dst, s, None).unwrap();
        assert_eq!(dst, vec![0x50; SZ]);
        if store.stats().pinned_hits > pinned_before {
            admitted_pinned = true;
            break;
        }
    }
    assert!(
        admitted_pinned,
        "periodic halving must eventually age out stale saturated weights"
    );
}

#[test]
fn cool_entries_enables_step1_eviction_model_switch_and_pageable_lru_demotion() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: 2 * SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let mk = |byte: u8| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![byte; SZ])))
            .unwrap()
    };
    let (z0, z1) = (mk(0xA0), mk(0xA1));
    let (a0, a1) = (mk(0xB0), mk(0xB1));
    let (b0, b1) = (mk(0xC0), mk(0xC1));
    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];

    // Load Model Z -> pinned, then unload (cool).
    transfer_into(&store, z0, &mut dst, s, None).unwrap();
    transfer_into(&store, z1, &mut dst, s, None).unwrap();
    store.cool_entries(&[z0, z1]);

    // Load Model A -> Step 1 enters pinned, demoting cooled Z to pageable.
    transfer_into(&store, a0, &mut dst, s, None).unwrap();
    transfer_into(&store, a1, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().demotions, 2);
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().num_pageable_entries, 2);

    // Saturate Model A to freq = 7, then unload (cool).
    for _ in 0..8 {
        transfer_into(&store, a0, &mut dst, s, None).unwrap();
        transfer_into(&store, a1, &mut dst, s, None).unwrap();
    }
    store.cool_entries(&[a0, a1]);

    // Load Model B -> Step 1 enters pinned immediately, demoting cooled A into pageable
    // and evicting older cooled Z (`0 == 0` LRU tie-breaking on demotion).
    transfer_into(&store, b0, &mut dst, s, None).unwrap();
    transfer_into(&store, b1, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().demotions, 4);

    // B hits pinned with 0 disk reads; A hits pageable with 0 disk reads; Z misses to disk.
    let st_mid = store.stats();
    transfer_into(&store, b0, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xC0; SZ]);
    transfer_into(&store, b1, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xC1; SZ]);
    assert_eq!(store.stats().pinned_hits, st_mid.pinned_hits + 2);
    assert_eq!(store.stats().disk_reads, st_mid.disk_reads);

    let st_before_a = store.stats();
    transfer_into(&store, a0, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xB0; SZ]);
    transfer_into(&store, a1, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xB1; SZ]);
    assert_eq!(store.stats().pageable_hits, st_before_a.pageable_hits + 2);
    assert_eq!(store.stats().disk_reads, st_before_a.disk_reads);

    let st_before_z = store.stats();
    transfer_into(&store, z0, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xA0; SZ]);
    assert_eq!(store.stats().disk_reads, st_before_z.disk_reads + 1);
}

#[test]
fn fragmented_slab_eviction_does_not_destroy_cold_entries_when_contiguous_fit_impossible() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: 4 * SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let mk = |b: u8, len: usize| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; len])))
            .unwrap()
    };
    let (c0, h1, c2, h3) = (mk(0x01, SZ), mk(0x02, SZ), mk(0x03, SZ), mk(0x04, SZ));
    let w_big = mk(0x99, 2 * SZ);
    let s = StreamHandle(1);
    let mut one = vec![0u8; SZ];

    // Fill the single 4*SZ slab as [c0(cold), h1(hot), c2(cold), h3(hot)]:
    // total cold bytes = 2*SZ, but non-adjacent so no contiguous 2*SZ run can be formed!
    for &w in &[c0, h1, c2, h3] {
        transfer_into(&store, w, &mut one, s, None).unwrap();
    }
    for _ in 0..6 {
        transfer_into(&store, h1, &mut one, s, None).unwrap();
        transfer_into(&store, h3, &mut one, s, None).unwrap();
    }
    store.cool_entries(&[c0, c2]);

    // Both direct transfer AND Host-Node read of `w_big` (2*SZ) must preserve c0 and c2!
    let mut big_dst = vec![0u8; 2 * SZ];
    transfer_into(&store, w_big, &mut big_dst, s, None).unwrap();
    assert_eq!(big_dst, vec![0x99; 2 * SZ]);
    assert_eq!(
        store.stats().num_pinned_entries,
        4,
        "direct transfer must not evict non-adjacent cold entries when contiguous fit is impossible"
    );

    big_dst.fill(0);
    store
        .read_cpu_ranges(
            &mut big_dst,
            &[EntrySpan {
                entry_id: w_big,
                source_offset: 0,
                destination_offset: 0,
                size_bytes: 2 * SZ,
            }],
        )
        .unwrap();
    assert_eq!(big_dst, vec![0x99; 2 * SZ]);
    assert_eq!(
        store.stats().num_pinned_entries,
        4,
        "Host-Node read must not evict non-adjacent cold entries when contiguous fit is impossible"
    );

    // Once `h1` is also cooled, [c0, h1] ARE adjacent -> w_big evicts only [c0, h1], preserving c2 & h3!
    store.cool_entries(&[h1]);
    transfer_into(&store, w_big, &mut big_dst, s, None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 3); // w_big + c2 + h3
    assert_eq!(store.stats().pinned_used_bytes, 4 * SZ);
}

#[test]
fn strided_tier_groups_spread_pinned_pageable_disk_lock_cyclic_and_adapt_on_skew() {
    const SZ: usize = 4096;
    const LAYERS: usize = 4;
    const PER_LAYER: usize = 3;
    const TOTAL: usize = LAYERS * PER_LAYER;
    let gpu = Arc::new(FakeGpuRuntime::new());
    // 4 pinned + 4 pageable + 4 disk across 4 layers x 3 experts = 1 of each tier per layer!
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4 * SZ,
            max_pageable_bytes: 4 * SZ,
            chunk_bytes: 4 * SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let entries: Vec<EntryId> = (0..TOTAL)
        .map(|i| {
            store
                .register_entry(EntryBacking::Memory(Arc::new(vec![(0x20 + i) as u8; SZ])))
                .unwrap()
        })
        .collect();
    let owner = store.allocate_tier_group_id();
    store.set_tier_groups(owner, entries.iter().map(|&id| vec![id]).collect(), 0);
    // Pre-reserve pinned chunks so `read_cpu_ranges` (MailboxStager path) admits into pinned too.
    store.reserve_pinned_for(&entries);

    let mut dst = vec![0u8; SZ];
    // Step 1 via `read_cpu_ranges` (MailboxStager worker path) fills tiers in strided order.
    for (i, &id) in entries.iter().enumerate() {
        store
            .read_cpu_ranges(
                &mut dst,
                &[EntrySpan {
                    entry_id: id,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: SZ,
                }],
            )
            .unwrap();
        assert_eq!(dst[0], (0x20 + i) as u8);
    }

    let stats_step1 = store.stats();
    assert_eq!(stats_step1.num_pinned_entries, 4);
    assert_eq!(stats_step1.num_pageable_entries, 4);
    assert_eq!(stats_step1.disk_reads, TOTAL as u64);

    // Every single layer of 3 entries must have exactly 1 Pinned, 1 Pageable, and 1 Disk entry!
    let mut disk_ids = Vec::new();
    {
        let mut guard = store.cache.lock();
        for layer in 0..LAYERS {
            let (mut pinned, mut pageable, mut disk) = (0usize, 0usize, 0usize);
            for offset in 0..PER_LAYER {
                let id = entries[layer * PER_LAYER + offset];
                match guard.lookup_any_cached(id, false).map(|(tier, _)| tier) {
                    Some(ram_cache::RamTier::Pinned) => pinned += 1,
                    Some(ram_cache::RamTier::Pageable) => pageable += 1,
                    None => {
                        disk += 1;
                        disk_ids.push(id);
                    }
                }
            }
            assert_eq!(
                (pinned, pageable, disk),
                (1, 1, 1),
                "layer {layer} should be strided 1 Pinned / 1 Pageable / 1 Disk"
            );
        }
    }

    // Cyclic Steps 2..=12 (crossing 8x global decay) lock the strided tiers with 0 thrashing!
    let s = StreamHandle(1);
    let cycles = if cfg!(miri) { 3u64 } else { 10u64 };
    for cycle in 1..=cycles {
        for (i, &id) in entries.iter().enumerate() {
            transfer_into(&store, id, &mut dst, s, None).unwrap();
            assert_eq!(dst[0], (0x20 + i) as u8);
        }
        let st = store.stats();
        assert_eq!(st.pinned_hits, cycle * 4);
        assert_eq!(st.pageable_hits, cycle * 4);
        assert_eq!(st.disk_reads, TOTAL as u64 + cycle * 4);
        assert_eq!(st.promotions, 0);
        assert_eq!(st.demotions, 0);
    }

    // Adaptive sparse-skew override: repeatedly hitting a Disk-assigned entry climbs past
    // `frequency >= 2` (ignoring Step-1 hint) and promotes into Pinned RAM!
    let hot_disk = disk_ids[0];
    let mut promoted = false;
    for _ in 0..64 {
        transfer_into(&store, hot_disk, &mut dst, s, None).unwrap();
        if store.cache.lock().is_pinned_cached(hot_disk) {
            promoted = true;
            break;
        }
    }
    assert!(
        promoted,
        "hot sparse disk entry must override Step-1 strided hint and promote into Pinned RAM"
    );
    store.clear_tier_groups(owner);
}

#[test]
fn strided_tier_groups_handle_multi_owner_atomic_groups_and_mixed_sizes() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    // 4 * SZ pinned total, 0 pageable shared across 2 owners.
    let store = Arc::new(
        HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 4 * SZ,
                max_pageable_bytes: 0,
                chunk_bytes: 4 * SZ,
                direct_io: false,
            },
        )
        .unwrap(),
    );

    // Owner 0: 4 atomic 2-entry groups (fixed 4 KiB + payload 4 KiB = 8 KiB each -> 32 KiB total).
    // Mixed with Owner 1: 4 single 4 KiB entries (16 KiB total) -> combined 48 KiB vs 16 KiB pinned.
    let mk = |byte: u8, len: usize| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![byte; len])))
            .unwrap()
    };
    let owner0_groups: Vec<Vec<EntryId>> = (0..4u8)
        .map(|i| vec![mk(0x10 + i, SZ), mk(0x20 + i, SZ)])
        .collect();
    let owner1_groups: Vec<Vec<EntryId>> = (0..4u8).map(|i| vec![mk(0x30 + i, SZ)]).collect();

    let owner0 = store.allocate_tier_group_id();
    let owner1 = store.allocate_tier_group_id();
    store.set_tier_groups(owner0, owner0_groups.clone(), 0);
    store.set_tier_groups(owner1, owner1_groups.clone(), 0);

    // Step 1: access every entry of both owners; verify multi-entry groups stay atomic (never split!).
    let s = StreamHandle(1);
    let mut buf = vec![0u8; SZ];
    for group in owner0_groups.iter().chain(owner1_groups.iter()) {
        for &id in group {
            transfer_into(&store, id, &mut buf, s, None).unwrap();
        }
    }
    let st = store.stats();
    assert_eq!(st.pinned_used_bytes, 4 * SZ);
    {
        let guard = store.cache.lock();
        for group in &owner0_groups {
            assert_eq!(
                guard.is_pinned_cached(group[0]),
                guard.is_pinned_cached(group[1]),
                "multi-entry slice group must never split across Pinned and Disk"
            );
        }
    }

    // Clearing owner 1 and raising the pinned budget to 6 * SZ lets owner 0 re-stride cleanly
    // into the larger 6 * SZ pinned budget (3 of 4 8 KiB groups fit!).
    store.clear_tier_groups(owner1);
    store.set_budgets(6 * SZ, 0).unwrap();
    store.clear_idle().unwrap();
    for group in &owner0_groups {
        for &id in group {
            transfer_into(&store, id, &mut buf, s, None).unwrap();
        }
    }
    assert_eq!(store.stats().pinned_used_bytes, 6 * SZ);
    {
        let guard = store.cache.lock();
        let pinned_groups = owner0_groups
            .iter()
            .filter(|g| guard.is_pinned_cached(g[0]) && guard.is_pinned_cached(g[1]))
            .count();
        assert_eq!(pinned_groups, 3);
    }

    // Mixed group sizes [8K, 4K, 8K, 4K] (24K total) in 12K pinned budget must utilize 100% (12K).
    store.clear_tier_groups(owner0);
    store.clear_idle().unwrap();
    store.set_budgets(3 * SZ, 0).unwrap();
    let mixed = vec![
        vec![mk(0xA0, 2 * SZ)],
        vec![mk(0xA1, SZ)],
        vec![mk(0xA2, 2 * SZ)],
        vec![mk(0xA3, SZ)],
    ];
    let owner2 = store.allocate_tier_group_id();
    store.set_tier_groups(owner2, mixed.clone(), 0);
    let mut big_buf = vec![0u8; 2 * SZ];
    for group in &mixed {
        let id = group[0];
        let len = store.get_entry_bytes(id).unwrap();
        transfer_into(&store, id, &mut big_buf[..len], s, None).unwrap();
    }
    assert_eq!(store.stats().pinned_used_bytes, 3 * SZ);
    store.clear_tier_groups(owner2);
}

#[test]
fn strided_tier_groups_edge_cases_duplicates_zero_budgets_cooled_and_pinned_failure() {
    const SZ: usize = 4096;
    let s = StreamHandle(1);

    // 1. Overlapping/duplicate EntryIds across groups never clobber the earlier group's atomicity.
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        Arc::clone(&gpu) as Arc<dyn crate::gpu_ffi::GpuRuntime>,
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: 2 * SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let mk = |b: u8| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; SZ])))
            .unwrap()
    };
    let (e0, e1, e2, e3) = (mk(1), mk(2), mk(3), mk(4));
    let owner = store.allocate_tier_group_id();
    // Group 0 claims [e0, e1] (2*SZ); Group 1 repeats e1 alongside e2; Group 2 has [e3].
    store.set_tier_groups(owner, vec![vec![e0, e1], vec![e1, e2], vec![e3]], 0);
    let mut buf = vec![0u8; SZ];
    for id in [e0, e1, e2, e3] {
        transfer_into(&store, id, &mut buf, s, None).unwrap();
    }
    {
        let guard = store.cache.lock();
        assert_eq!(
            guard.is_pinned_cached(e0),
            guard.is_pinned_cached(e1),
            "duplicate EntryId in a later group must not split an earlier atomic group"
        );
    }
    assert_eq!(store.stats().pinned_used_bytes, 2 * SZ);

    // 2. Zero pinned + non-zero pageable strides cleanly into Pageable/Disk; zero/zero -> all Disk.
    store.clear_idle().unwrap();
    store.set_budgets(0, 2 * SZ).unwrap();
    for id in [e0, e1, e2, e3] {
        transfer_into(&store, id, &mut buf, s, None).unwrap();
    }
    assert_eq!(store.stats().pinned_used_bytes, 0);
    assert_eq!(store.stats().pageable_used_bytes, 2 * SZ);

    store.clear_idle().unwrap();
    store.set_budgets(0, 0).unwrap();
    for id in [e0, e1, e2, e3] {
        transfer_into(&store, id, &mut buf, s, None).unwrap();
    }
    assert_eq!(store.stats().pinned_used_bytes, 0);
    assert_eq!(store.stats().pageable_used_bytes, 0);

    // 3. Spilling Pinned into Pageable (without spilling to Disk) reclaims cooled Pinned entries
    //    (zero Step-1 demotion churn) while preserving cooled entries already in Pageable!
    store.clear_tier_groups(owner);
    store.set_budgets(2 * SZ, 4 * SZ).unwrap();
    let cooled_pin = mk(0xC0);
    let cooled_page = mk(0xC1);
    transfer_into(&store, cooled_pin, &mut buf, s, None).unwrap();
    store.cool_entries(&[cooled_pin]);
    // Place `cooled_page` directly into Pageable by temporarily zeroing pinned budget, then restore.
    store.set_budgets(0, 4 * SZ).unwrap();
    transfer_into(&store, cooled_page, &mut buf, s, None).unwrap();
    store.cool_entries(&[cooled_page]);
    store.set_budgets(2 * SZ, 4 * SZ).unwrap();
    transfer_into(&store, cooled_pin, &mut buf, s, None).unwrap();
    store.cool_entries(&[cooled_pin]);
    assert!(store.cache.lock().is_pinned_cached(cooled_pin));

    // 4*SZ total > 2*SZ pinned, <= 6*SZ total RAM (spills Pinned, does NOT spill Disk).
    store.set_tier_groups(owner, vec![vec![e0], vec![e1], vec![e2], vec![e3]], 0);
    {
        let mut guard = store.cache.lock();
        assert!(
            guard.lookup_any_cached(cooled_pin, false).is_none(),
            "cooled Pinned entry must be reclaimed when active groups spill Pinned"
        );
        assert_eq!(
            guard.lookup_any_cached(cooled_page, false).map(|(t, _)| t),
            Some(ram_cache::RamTier::Pageable),
            "cooled Pageable entry must stay warm when total RAM is not oversubscribed"
        );
    }
    let demotions_before = store.stats().demotions;
    for id in [e0, e1, e2, e3] {
        transfer_into(&store, id, &mut buf, s, None).unwrap();
    }
    assert_eq!(store.stats().demotions, demotions_before);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // 4. Pinned host registration failure (ROCm 50% TTM/GTT ceiling) mid-reserve latches
    //    `growth_ceiling` and automatically re-strides remaining entries into Pageable/Disk.
    store.clear_tier_groups(owner);
    store.clear_idle().unwrap();
    store.set_budgets(4 * SZ, 2 * SZ).unwrap();
    store.set_tier_groups(owner, vec![vec![e0], vec![e1], vec![e2], vec![e3]], 0);
    gpu.set_fail_host_register(true);
    store.reserve_pinned_for(&[e0, e1, e2, e3]);
    gpu.set_fail_host_register(false);
    // Effective pinned ceiling is now 0 -> 2 entries stride into Pageable, 2 stay on Disk.
    for id in [e0, e1, e2, e3] {
        transfer_into(&store, id, &mut buf, s, None).unwrap();
    }
    assert_eq!(store.stats().num_pinned_entries, 0);
    assert_eq!(store.stats().num_pageable_entries, 2);
    store.clear_tier_groups(owner);
}

#[test]
fn set_tier_groups_reclaims_cooled_resident_entries_when_pinned_oversubscribed() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    // Reproduce #142: pinned budget fits all offloaded entries (`spills_pinned == false`),
    // yet cooled VRAM-resident entries already occupy > 90% of pinned RAM so
    // `pinned_used + uncached_offloaded > max_pinned_bytes`.
    let num_resident = if cfg!(miri) { 6 } else { 64 };
    let num_offloaded = if cfg!(miri) { 4 } else { 40 };
    let max_pinned = (num_resident + 2) * SZ;
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: max_pinned,
            max_pageable_bytes: max_pinned,
            chunk_bytes: max_pinned,
            direct_io: false,
        },
    )
    .unwrap();
    let mk = |byte: u8| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![byte; SZ])))
            .unwrap()
    };
    let resident_ids: Vec<EntryId> = (0..num_resident).map(|i| mk(i as u8)).collect();
    let offloaded_ids: Vec<EntryId> = (0..num_offloaded)
        .map(|i| mk(0x80u8.wrapping_add(i as u8)))
        .collect();

    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];
    for &id in &resident_ids {
        transfer_into(&store, id, &mut dst, s, None).unwrap();
    }
    store.cool_entries(&resident_ids);
    assert_eq!(store.stats().num_pinned_entries, num_resident);
    let reserved_before = store.stats().pinned_reserved_bytes;

    // `offloaded` fits in `max_pinned` (`spills_pinned == false`), yet `resident + offloaded`
    // exceeds `max_pinned`: `set_tier_groups` must reclaim cooled non-target pinned entries
    // immediately while keeping pre-allocated pinned chunks warm.
    let owner = store.allocate_tier_group_id();
    store.set_tier_groups(owner, offloaded_ids.iter().map(|&id| vec![id]).collect(), 0);
    assert_eq!(
        store.stats().num_pinned_entries,
        0,
        "cooled VRAM-resident entries must be reclaimed when resident + offloaded exceeds pinned budget"
    );
    assert_eq!(
        store.stats().pinned_reserved_bytes,
        reserved_before,
        "empty pinned chunks should stay reserved for offloaded admission"
    );

    // Step 1 worker reads admit all offloaded entries directly into Pinned with 0 demotions!
    for &id in &offloaded_ids {
        store
            .read_cpu_ranges(
                &mut dst,
                &[EntrySpan {
                    entry_id: id,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: SZ,
                }],
            )
            .unwrap();
    }
    let st = store.stats();
    assert_eq!(st.num_pinned_entries, num_offloaded);
    assert_eq!(st.demotions, 0);

    // Reloading the same model cools offloaded entries, then re-applies the same tier groups:
    // cooled entries ALREADY in `claimed_pinned` must stay warm in Pinned (0 re-eviction!).
    store.cool_entries(&offloaded_ids);
    store.set_tier_groups(owner, offloaded_ids.iter().map(|&id| vec![id]).collect(), 0);
    assert_eq!(
        store.stats().num_pinned_entries,
        num_offloaded,
        "reloading the same offloaded tier groups must keep already-cached pinned entries warm"
    );
    store.clear_tier_groups(owner);
}

#[cfg_attr(miri, ignore = "wall-clock latency stress benchmark for Issue #142")]
#[test]
fn fragmented_variable_size_eviction_and_active_tier_rejection_stay_sub_second() {
    use std::time::Instant;

    const PAGE: usize = 4096;
    // 1. Fragmented single chunk: 1,536 cooled 4 KiB entries (6 MiB) in one chunk;
    //    admit a batch of 32 x 128 KiB entries with 256 excluded siblings so `plan_evictions`
    //    must coalesce 32 adjacent 4 KiB victims per admission across a heavily fragmented chunk.
    let gpu = Arc::new(FakeGpuRuntime::new());
    let num_small = 1536usize;
    let max_pinned = num_small * PAGE;
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: max_pinned,
            max_pageable_bytes: max_pinned,
            chunk_bytes: max_pinned,
            direct_io: false,
        },
    )
    .unwrap();
    let payload_4k = Arc::new(vec![0x11u8; PAGE]);
    let small_ids: Vec<EntryId> = (0..num_small)
        .map(|_| {
            store
                .register_entry(EntryBacking::Memory(Arc::clone(&payload_4k)))
                .unwrap()
        })
        .collect();
    store.reserve_pinned_for(&small_ids);
    let mut scratch_4k = vec![0u8; PAGE];
    for &id in &small_ids {
        store
            .read_cpu_ranges(
                &mut scratch_4k,
                &[EntrySpan {
                    entry_id: id,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: PAGE,
                }],
            )
            .unwrap();
    }
    store.cool_entries(&small_ids);
    assert_eq!(store.stats().num_pinned_entries, num_small);

    let payload_128k = Arc::new(vec![0x22u8; 32 * PAGE]);
    let big_ids: Vec<EntryId> = (0..32)
        .map(|_| {
            store
                .register_entry(EntryBacking::Memory(Arc::clone(&payload_128k)))
                .unwrap()
        })
        .collect();
    // Mix 32 big entries + 224 extra excluded entries into one worker batch (256-entry exclude).
    let mut ranges = Vec::with_capacity(256);
    let mut batch_buf = vec![0u8; 32 * 32 * PAGE + 224 * PAGE];
    let mut offset = 0usize;
    for &id in &big_ids {
        ranges.push(EntrySpan {
            entry_id: id,
            source_offset: 0,
            destination_offset: offset,
            size_bytes: 32 * PAGE,
        });
        offset += 32 * PAGE;
    }
    // Keep 224 non-adjacent small entries in the batch exclude set so eviction must skip them!
    for idx in 0..224 {
        let id = small_ids[idx * 6];
        ranges.push(EntrySpan {
            entry_id: id,
            source_offset: 0,
            destination_offset: offset,
            size_bytes: PAGE,
        });
        offset += PAGE;
    }

    let t0 = Instant::now();
    store.read_cpu_ranges(&mut batch_buf, &ranges).unwrap();
    let fragmented_elapsed = t0.elapsed();
    // Verify excluded batch siblings stayed pinned and all returned payloads match.
    for idx in 0..224 {
        assert!(store.cache.lock().is_pinned_cached(small_ids[idx * 6]));
    }
    assert!(batch_buf[..32 * 32 * PAGE].iter().all(|&b| b == 0x22));
    assert!(batch_buf[32 * 32 * PAGE..].iter().all(|&b| b == 0x11));

    // 2. Steady-state full active tier: 8,000 active `freq=1` entries filling Pinned,
    //    followed by 10 batches of 128 new `freq=1` entries (all must reject Pinned in O(1)!).
    let gpu2 = Arc::new(FakeGpuRuntime::new());
    let num_active = 8000usize;
    let store2 = HostStore::new(
        gpu2,
        HostStoreConfig {
            max_pinned_bytes: num_active * PAGE,
            max_pageable_bytes: 0,
            chunk_bytes: num_active * PAGE,
            direct_io: false,
        },
    )
    .unwrap();
    let active_ids: Vec<EntryId> = (0..num_active)
        .map(|_| {
            store2
                .register_entry(EntryBacking::Memory(Arc::clone(&payload_4k)))
                .unwrap()
        })
        .collect();
    store2.reserve_pinned_for(&active_ids);
    for &id in &active_ids {
        store2
            .read_cpu_ranges(
                &mut scratch_4k,
                &[EntrySpan {
                    entry_id: id,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: PAGE,
                }],
            )
            .unwrap();
    }
    let cold_ids: Vec<EntryId> = (0..1280)
        .map(|_| {
            store2
                .register_entry(EntryBacking::Memory(Arc::clone(&payload_4k)))
                .unwrap()
        })
        .collect();
    let mut cold_buf = vec![0u8; 128 * PAGE];
    let t1 = Instant::now();
    for chunk in cold_ids.chunks(128) {
        let cold_ranges: Vec<EntrySpan> = chunk
            .iter()
            .enumerate()
            .map(|(i, &id)| EntrySpan {
                entry_id: id,
                source_offset: 0,
                destination_offset: i * PAGE,
                size_bytes: PAGE,
            })
            .collect();
        store2.read_cpu_ranges(&mut cold_buf, &cold_ranges).unwrap();
    }
    let active_reject_elapsed = t1.elapsed();
    assert_eq!(store2.stats().num_pinned_entries, num_active);

    eprintln!(
        "Issue #142 bench: fragmented_evict={fragmented_elapsed:?}, active_reject={active_reject_elapsed:?}"
    );
    let max_ms = if cfg!(debug_assertions) { 1000 } else { 200 };
    assert!(
        fragmented_elapsed.as_millis() < max_ms,
        "fragmented variable-size eviction took {fragmented_elapsed:?} (expected < {max_ms}ms)"
    );
    assert!(
        active_reject_elapsed.as_millis() < max_ms,
        "active-tier rejection took {active_reject_elapsed:?} (expected < {max_ms}ms)"
    );
}

#[test]
fn trim_pageable_to_budget_enforces_cap_on_oversized_promotion_and_high_freq_victims() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    // Populate Pinned with two cooled 4096B entries (two 4096B chunks) and Pageable with one
    // 8192B entry `big` (`freq >= 1`).
    let s1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; SZ])))
        .unwrap();
    let s2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; SZ])))
        .unwrap();
    let big = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x99u8; 2 * SZ])))
        .unwrap();
    let s = StreamHandle(1);
    let mut dst4 = vec![0u8; SZ];
    let mut dst8 = vec![0u8; 2 * SZ];

    transfer_into(&store, s1, &mut dst4, s, None).unwrap();
    transfer_into(&store, s2, &mut dst4, s, None).unwrap();
    transfer_into(&store, big, &mut dst8, s, None).unwrap();
    store.cool_entries(&[s1, s2]);
    assert_eq!(store.stats().pinned_used_bytes, 2 * SZ);
    assert_eq!(store.stats().pageable_used_bytes, 2 * SZ);

    // Inject pinned allocation failure so Pass 1 demotes `s1` + `s2` into Pageable (temporarily
    // 16 KiB via `extra_pageable_headroom = 8 KiB`), trims empty 4 KiB pinned chunks, returns
    // `NeedPinnedChunk(8192)`, and calls `trim_pageable_to_budget(&[big])`: pageable RAM MUST
    // trim immediately back down to `<= max_pageable_bytes` (8 KiB), never staying at 16 KiB!
    gpu.set_fail_host_register(true);
    dst8.fill(0);
    transfer_into(&store, big, &mut dst8, s, None).unwrap();
    assert_eq!(dst8, vec![0x99u8; 2 * SZ]);
    let st = store.stats();
    assert!(
        st.pageable_used_bytes <= st.max_pageable_bytes,
        "pageable_used_bytes ({}) exceeded max_pageable_bytes ({})",
        st.pageable_used_bytes,
        st.max_pageable_bytes
    );
    assert_eq!(st.num_pageable_entries, 1);

    // Also verify high-frequency (`freq = 7`) non-excluded pageable entries are evicted when
    // trimming excess (not skipped by `max_beatable_frequency(7) == 5`).
    gpu.set_fail_host_register(false);
    store.clear_idle().unwrap();
    let h1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x33u8; SZ])))
        .unwrap();
    let h2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x44u8; SZ])))
        .unwrap();
    transfer_into(&store, h1, &mut dst4, s, None).unwrap();
    transfer_into(&store, h2, &mut dst4, s, None).unwrap();
    // Saturate `h1` and `h2` to `MAX_FREQUENCY = 7` in Pinned, place `big` in Pageable, then
    // cool only `h1`+`h2`? Better: put hot `h_page` (`freq = 7`) in Pageable and promote `big`
    // while `h1` (cooled) demotes into Pageable.
    let mut dst_small = vec![0u8; SZ];
    let p_hot = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x55u8; SZ])))
        .unwrap();
    let p_prom = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x66u8; SZ])))
        .unwrap();
    store.clear_idle().unwrap();
    // Fill Pinned with [h1(4K), h2(4K)] and Pageable with [p_hot(4K), p_prom(4K)].
    transfer_into(&store, h1, &mut dst_small, s, None).unwrap();
    transfer_into(&store, h2, &mut dst_small, s, None).unwrap();
    transfer_into(&store, p_hot, &mut dst_small, s, None).unwrap();
    transfer_into(&store, p_prom, &mut dst_small, s, None).unwrap();
    // Saturate `h1`, `h2` so `p_hot` stays in Pageable while climbing to `freq = 7`.
    for _ in 0..8 {
        transfer_into(&store, h1, &mut dst_small, s, None).unwrap();
        transfer_into(&store, h2, &mut dst_small, s, None).unwrap();
    }
    for _ in 0..8 {
        transfer_into(&store, p_hot, &mut dst_small, s, None).unwrap();
    }
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().num_pageable_entries, 2);
    // Cool `h1` + `h2`, set `max_pageable_bytes = SZ` while directly exercising
    // `trim_pageable_to_budget` via oversized `big` promotion failure, or directly invoke
    // `trim_pageable_to_budget` under `cache.lock()` with `freq = 7` pageable victims and
    // `excess > max_pageable_bytes`.
    {
        let mut guard = store.cache.lock();
        guard.set_pageable_max_bytes_for_test(0);
        guard.trim_pageable_to_budget(&[p_prom]);
    }
    let st_high = store.stats();
    assert_eq!(st_high.num_pageable_entries, 1);
    assert_eq!(st_high.pageable_used_bytes, SZ);
}

#[test]
fn duplicate_cold_disk_adaptive_entry_in_same_wave_reads_disk_once() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: SZ,
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let w_pinned = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; SZ])))
        .unwrap();
    let w_disk = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x77u8; SZ])))
        .unwrap();
    let owner = store.allocate_tier_group_id();
    // Strided planner assigns one group `Pinned` and the other `DiskAdaptive` (admits at freq >= 2).
    store.set_tier_groups(owner, vec![vec![w_pinned], vec![w_disk]], 0);
    let target_disk = {
        let guard = store.cache.lock();
        if guard.get_placement(w_disk).is_disk() {
            w_disk
        } else {
            w_pinned
        }
    };
    let expected_byte = if target_disk == w_disk {
        0x77u8
    } else {
        0x11u8
    };
    assert!(store.cache.lock().get_placement(target_disk).is_disk());

    // Send `[target_disk, target_disk]` in a single wave:
    // - Occurrence 0 sees `freq = 1` (`DiskAdaptive` -> unadmitted).
    // - Occurrence 1 sees `freq = 2` (`DiskAdaptive` -> reserved & admitted to Pinned!).
    // Re-checking `RamCache` before staging unadmitted entries must satisfy occurrence 0 from
    // RAM so `disk_reads` increments by 1 (not 2!).
    let mut dst0 = vec![0u8; SZ];
    let mut dst1 = vec![0u8; SZ];
    let reads_before = store.stats().disk_reads;
    // SAFETY: `dst0` and `dst1` are live disjoint writable CPU buffers on `FakeGpuRuntime`.
    unsafe {
        let tk = store
            .transfer_batch_to_gpu(
                &[target_disk, target_disk],
                &[dst0.as_mut_ptr() as usize, dst1.as_mut_ptr() as usize],
                StreamHandle(1),
                None,
            )
            .unwrap();
        store.synchronize_ticket(tk, None).unwrap();
    }
    assert_eq!(dst0, vec![expected_byte; SZ]);
    assert_eq!(dst1, vec![expected_byte; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before + 1);
    store.clear_tier_groups(owner);
}
