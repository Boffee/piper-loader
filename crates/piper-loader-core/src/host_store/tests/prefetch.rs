use std::sync::Arc;

use super::*;
use crate::host_store::entry::InitialTier;

fn register_file_entry(
    store: &HostStore,
    dir: &tempfile::TempDir,
    name: &str,
    byte_value: u8,
    size_bytes: usize,
) -> (EntryId, Vec<u8>) {
    let path = dir.path().join(name);
    let data = vec![byte_value; size_bytes];
    std::fs::write(&path, &data).unwrap();
    let fingerprint = Arc::new(FileFingerprint::from_path(&path).unwrap());
    let id = store
        .register_entry(EntryBacking::File {
            fingerprint,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: size_bytes,
        })
        .unwrap();
    (id, data)
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn prefetch_strided_headroom_preserves_persistent_ram_across_many_passes() {
    const SZ: usize = 16 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let runtime = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        runtime,
        HostStoreConfig {
            max_pinned_bytes: 3 * SZ, // 2 strided persistent seats + 1 rolling Disk headroom
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let mut entries = Vec::new();
    let mut payloads = Vec::new();
    for i in 0..6u8 {
        let (id, data) = register_file_entry(&store, &dir, &format!("blk_{i}.bin"), 10 + i, SZ);
        entries.push(id);
        payloads.push(data);
    }

    let owner = store.allocate_tier_group_id();
    let groups: Vec<Vec<EntryId>> = entries.iter().map(|&id| vec![id]).collect();
    store.set_tier_groups(owner, groups.clone(), SZ, groups.len());
    store.reserve_pinned_for(&entries);

    // All 3 pinned chunks must be pre-allocated (2 persistent + 1 rolling Disk headroom).
    assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);

    let (persistent_ids, disk_ids): (Vec<EntryId>, Vec<EntryId>) = {
        let guard = store.cache().lock();
        let mut persistent = Vec::new();
        let mut disk = Vec::new();
        for &id in &entries {
            match guard.get_initial_tier(id) {
                InitialTier::Pinned => persistent.push(id),
                InitialTier::Disk => disk.push(id),
                InitialTier::Pageable => panic!("unexpected pageable tier"),
            }
        }
        (persistent, disk)
    };
    assert_eq!(persistent_ids.len(), 2);
    assert_eq!(disk_ids.len(), 4);
    // Strided: persistent seats are NOT front-loaded [0, 1].
    assert_ne!(persistent_ids, vec![entries[0], entries[1]]);

    let stream = StreamHandle(1);
    let mut gpu_dst = vec![0u8; SZ];

    // Run 4 full passes: verifies Pass 1 warmup, automatic ephemeral H2D lease recycling
    // inside `prefetch_entry_groups` (no caller ticket sync!), and steady-state Passes 2-4
    // never clogging headroom or evicting persistent strided seats.
    for pass in 0..4usize {
        let reads_before_pass = store.stats().disk_reads;
        let mut last_ticket = 0u64;
        for (i, &id) in entries.iter().enumerate() {
            let ticket = transfer_into(&store, id, &mut gpu_dst, stream, Some(0)).unwrap();
            last_ticket = last_ticket.max(ticket);
            assert_eq!(gpu_dst, payloads[i], "pass {pass} block {i} mismatch");

            // `prefetch_entry_groups` scans past persistent RAM seats, automatically syncs
            // consumed ephemeral H2D leases for device 0, and prefetches the next Disk block.
            if i + 1 < entries.len() {
                let expected_next = entries[i + 1..]
                    .iter()
                    .copied()
                    .find(|&cand| !store.is_all_persistently_cached(&[cand]));
                let hits_before_prefetch = store.stats().pinned_hits;
                store.prefetch_entry_groups(owner, &groups[i + 1..], SZ, Some(0));
                store.wait_prefetch_idle();
                if let Some(next_id) = expected_next {
                    assert!(
                        store.is_all_cached(&[next_id]),
                        "pass {pass}: next non-persistent block {next_id:?} must land in pinned RAM"
                    );
                }
                assert_eq!(store.stats().pinned_hits, hits_before_prefetch);
            }
        }
        // Wait for last block ticket before next pass check.
        if last_ticket != 0 {
            store.synchronize_ticket(last_ticket, Some(0)).unwrap();
        }

        // Both persistent strided blocks must remain cached in pinned RAM after every pass.
        for &pid in &persistent_ids {
            assert!(
                store.cache().lock().is_pinned_cached(pid),
                "pass {pass}: persistent seat {pid:?} was evicted"
            );
            assert!(store.is_all_persistently_cached(&[pid]));
        }
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);
        if pass >= 1 {
            // Only the 4 Disk blocks (or 3 if the last ephemeral block carried over) should
            // trigger disk reads; persistent blocks incur 0 disk reads.
            let pass_reads = store.stats().disk_reads - reads_before_pass;
            assert!(
                pass_reads <= disk_ids.len() as u64,
                "pass {pass}: expected <= {} disk reads, got {pass_reads}",
                disk_ids.len()
            );
        }
    }
    // Every prefetched block across 4 passes hit pinned RAM.
    assert!(store.stats().pinned_hits >= 18);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn prefetch_single_block_pinned_budget_pageable_only_and_zero_budget() {
    const SZ: usize = 8 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let stream = StreamHandle(1);
    let mut gpu_dst = vec![0u8; SZ];

    // 1. Tight 1-block pinned budget (0 persistent seats, 1 rolling headroom chunk).
    let store_1 = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: SZ,
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let mut ids1 = Vec::new();
    let mut data1 = Vec::new();
    for i in 0..4u8 {
        let (id, data) = register_file_entry(&store_1, &dir, &format!("tight_{i}.bin"), 40 + i, SZ);
        ids1.push(id);
        data1.push(data);
    }
    let owner1 = store_1.allocate_tier_group_id();
    let groups1: Vec<Vec<EntryId>> = ids1.iter().map(|&id| vec![id]).collect();
    store_1.set_tier_groups(owner1, groups1.clone(), SZ, groups1.len());
    store_1.reserve_pinned_for(&ids1);
    assert_eq!(store_1.stats().pinned_reserved_bytes, SZ);

    for i in 0..ids1.len() {
        let _ = transfer_into(&store_1, ids1[i], &mut gpu_dst, stream, Some(0)).unwrap();
        assert_eq!(gpu_dst, data1[i]);
        if i + 1 < ids1.len() {
            store_1.prefetch_entry_groups(owner1, &groups1[i + 1..], SZ, Some(0));
            store_1.wait_prefetch_idle();
            assert!(store_1.is_all_cached(&[ids1[i + 1]]));
        }
    }
    assert_eq!(store_1.stats().pinned_hits, 3);
    assert_eq!(store_1.stats().pinned_reserved_bytes, SZ);

    // 2. Pageable-only budget (`max_pinned = 0`, `max_pageable = 2 * SZ`): 1 persistent + 1 rolling.
    let store_page = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 0,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let mut ids_p = Vec::new();
    let mut data_p = Vec::new();
    for i in 0..4u8 {
        let (id, data) =
            register_file_entry(&store_page, &dir, &format!("page_{i}.bin"), 80 + i, SZ);
        ids_p.push(id);
        data_p.push(data);
    }
    let owner_p = store_page.allocate_tier_group_id();
    let groups_p: Vec<Vec<EntryId>> = ids_p.iter().map(|&id| vec![id]).collect();
    store_page.set_tier_groups(owner_p, groups_p, SZ, ids_p.len());
    for i in 0..ids_p.len() {
        let _ = transfer_into(&store_page, ids_p[i], &mut gpu_dst, stream, Some(0)).unwrap();
        assert_eq!(gpu_dst, data_p[i]);
        if i + 1 < ids_p.len() {
            store_page.prefetch_entries(owner_p, vec![ids_p[i + 1]]);
            store_page.wait_prefetch_idle();
            assert!(store_page.is_all_cached(&[ids_p[i + 1]]));
        }
    }
    assert_eq!(store_page.stats().pinned_reserved_bytes, 0);
    assert!(store_page.stats().pageable_hits >= 3);

    // 3. Zero budget (`max_pinned = 0, max_pageable = 0`): clean no-op honoring contract.
    let store_0 = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 0,
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let (id0, data0) = register_file_entry(&store_0, &dir, "zero.bin", 99, SZ);
    let owner0 = store_0.allocate_tier_group_id();
    store_0.prefetch_entries(owner0, vec![id0]);
    store_0.wait_prefetch_idle();
    assert!(!store_0.is_all_cached(&[id0]));
    assert_eq!(store_0.stats().disk_reads, 0);
    let _ = transfer_into(&store_0, id0, &mut gpu_dst, stream, Some(0)).unwrap();
    assert_eq!(gpu_dst, data0);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn prefetch_multi_owner_isolation_in_flight_join_and_lifecycle_cleanup() {
    const SZ: usize = 8 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let runtime = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        runtime,
        HostStoreConfig {
            max_pinned_bytes: 6 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: 2 * SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let (a0, da0) = register_file_entry(&store, &dir, "a0.bin", 1, SZ);
    let (a1, _) = register_file_entry(&store, &dir, "a1.bin", 2, SZ);
    let (b0, db0) = register_file_entry(&store, &dir, "b0.bin", 3, SZ);
    let (b1, _) = register_file_entry(&store, &dir, "b1.bin", 4, SZ);
    store.reserve_pinned_for(&[a0, a1, b0, b1]);

    // Multi-owner isolation: owner_b submitting a hint must NOT cancel owner_a's pending hints.
    let owner_a = store.allocate_tier_group_id();
    let owner_b = store.allocate_tier_group_id();
    store.prefetch_entries(owner_a, vec![a0, a1]);
    store.prefetch_entries(owner_b, vec![b0, b1]);
    store.wait_prefetch_idle();
    assert!(store.is_all_cached(&[a0, a1, b0, b1]));

    // Verify exact payload transferred from prefetched pinned RAM.
    let mut dst = vec![0u8; SZ];
    let t_a = transfer_into(&store, a0, &mut dst, StreamHandle(1), Some(0)).unwrap();
    assert_eq!(dst, da0);
    let t_b = transfer_into(&store, b0, &mut dst, StreamHandle(2), Some(0)).unwrap();
    assert_eq!(dst, db0);
    store.synchronize_ticket(t_a, Some(0)).unwrap();
    store.synchronize_ticket(t_b, Some(0)).unwrap();

    // Corrupt/truncated file backing: background worker fails best-effort without poisoning
    // HostStore, and foreground transfer still surfaces the real checkpoint error.
    let bad_path = dir.path().join("truncated.bin");
    std::fs::write(&bad_path, vec![7u8; SZ]).unwrap();
    let bad_fp = Arc::new(FileFingerprint::from_path(&bad_path).unwrap());
    let bad_id = store
        .register_entry(EntryBacking::File {
            fingerprint: bad_fp,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: SZ,
        })
        .unwrap();
    std::fs::write(&bad_path, vec![7u8; SZ / 2]).unwrap();
    store.prefetch_entries(owner_a, vec![bad_id]);
    store.wait_prefetch_idle();
    assert!(!store.is_all_cached(&[bad_id]));
    assert!(transfer_into(&store, bad_id, &mut dst, StreamHandle(1), Some(0)).is_err());

    // Lifecycle barriers (`clear_prefetch`, `clear_idle`, `set_budgets`, `unregister_entry`, `Drop`).
    store.clear_prefetch(owner_a);
    store.clear_idle().unwrap();
    assert!(!store.is_all_cached(&[a0]));
    store.prefetch_entries(owner_a, vec![a0, a1]);
    store.set_budgets(0, 0).unwrap();
    assert_eq!(store.stats().pinned_reserved_bytes, 0);
    store.unregister_entry(a0).unwrap();
    drop(store);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn prefetch_concurrent_foreground_transfer_joins_in_flight_large_entry() {
    // 2 MiB file entry exercises chunked reading and foreground `wait_for_in_flight` join.
    const BIG: usize = 2 * 1024 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: BIG,
            max_pageable_bytes: 0,
            chunk_bytes: BIG,
            direct_io: false,
        },
    )
    .unwrap();
    let (big_id, expected) = register_file_entry(&store, &dir, "big.bin", 0x5A, BIG);
    store.reserve_pinned_for(&[big_id]);

    let owner = store.allocate_tier_group_id();
    store.prefetch_entries(owner, vec![big_id]);
    let mut dst = vec![0u8; BIG];
    let ticket = transfer_into(&store, big_id, &mut dst, StreamHandle(1), Some(0)).unwrap();
    assert_eq!(dst, expected);
    store.synchronize_ticket(ticket, Some(0)).unwrap();
    store.wait_prefetch_idle();
    // Regardless of whether worker won the race or foreground won, entry is cached cleanly
    // and never read twice if worker entered in_flight first.
    assert!(store.is_all_cached(&[big_id]));
    assert!(store.stats().disk_reads >= 1);
}

#[test]
fn prefetch_memory_sibling_span_disjointness_subpage_tail_and_drain_barriers() {
    // Pure EntryBacking::Memory test so Miri verifies PrefetchSpan raw-pointer writes
    // alongside concurrent sibling EntryReadLease reads in the SAME ChunkArena chunk.
    const UNALIGNED: usize = 5000; // rounds up to 8192B span with 3192B sub-page tail
    const ALIGNED: usize = 8192;
    let store = Arc::new(
        HostStore::new(
            Arc::new(FakeGpuRuntime::new()),
            HostStoreConfig {
                max_pinned_bytes: 2 * ALIGNED,
                max_pageable_bytes: 0,
                chunk_bytes: 2 * ALIGNED, // single chunk holds both sibling spans!
                direct_io: false,
            },
        )
        .unwrap(),
    );

    let payload_a = vec![0xA5u8; UNALIGNED];
    let payload_b = vec![0x5Au8; UNALIGNED];
    let id_a = store
        .register_entry(EntryBacking::Memory(Arc::new(payload_a.clone())))
        .unwrap();
    let id_b = store
        .register_entry(EntryBacking::Memory(Arc::new(payload_b.clone())))
        .unwrap();
    store.reserve_pinned_for(&[id_a, id_b]);

    let stream = StreamHandle(1);
    let mut dst_a = vec![0u8; UNALIGNED];
    let t_a = transfer_into(&store, id_a, &mut dst_a, stream, Some(0)).unwrap();
    assert_eq!(dst_a, payload_a);
    store.synchronize_ticket(t_a, Some(0)).unwrap();

    // Hold a live `EntryReadLease` on sibling `id_a` while prefetching `id_b` into the same
    // chunk and concurrently reading `id_a`'s raw bytes.
    let (lease_a, ptr_a) = {
        let mut guard = store.cache().lock();
        let (_, ptr) = guard.lookup_any_cached(id_a, false).unwrap();
        let lease = EntryReadLease::acquire(store.cache(), &mut guard, id_a);
        (lease, ptr)
    };
    let owner = store.allocate_tier_group_id();
    store.prefetch_entries(owner, vec![id_b]);
    // SAFETY: `lease_a` keeps `id_a`'s span live and immutable for `UNALIGNED` bytes.
    let read_a = unsafe { std::slice::from_raw_parts(ptr_a, UNALIGNED) };
    assert_eq!(read_a, payload_a.as_slice());
    store.wait_prefetch_idle();
    drop(lease_a);

    assert!(store.is_all_cached(&[id_a, id_b]));
    // Verify `id_b`'s payload AND zero-filled sub-page alignment tail [UNALIGNED..ALIGNED).
    {
        let mut guard = store.cache().lock();
        let (_, ptr_b) = guard.lookup_any_cached(id_b, false).unwrap();
        // SAFETY: Holding `cache.lock()` keeps `id_b`'s full aligned span live and readable.
        let full_b = unsafe { std::slice::from_raw_parts(ptr_b, ALIGNED) };
        assert_eq!(&full_b[..UNALIGNED], payload_b.as_slice());
        assert!(full_b[UNALIGNED..].iter().all(|&byte| byte == 0));
    }

    // Drain barrier under concurrent submissions: `set_budgets(0, 0)` must finish with
    // zero reserved/used bytes and zero published entries.
    let bg_store = Arc::clone(&store);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let bg_stop = Arc::clone(&stop);
    let spammer = std::thread::spawn(move || {
        let other_owner = bg_store.allocate_tier_group_id();
        while !bg_stop.load(std::sync::atomic::Ordering::Acquire) {
            bg_store.prefetch_entries(other_owner, vec![id_a, id_b]);
            std::thread::yield_now();
        }
        bg_store.clear_prefetch(other_owner);
    });
    store.set_budgets(0, 0).unwrap();
    let st = store.stats();
    assert_eq!(st.pinned_reserved_bytes, 0);
    assert_eq!(st.pinned_used_bytes, 0);
    assert_eq!(st.num_pinned_entries, 0);
    stop.store(true, std::sync::atomic::Ordering::Release);
    spammer.join().unwrap();

    store.unregister_entry(id_a).unwrap();
    store.unregister_entry(id_b).unwrap();
}

#[test]
fn prefetch_entry_groups_respects_nonuniform_byte_window_and_clears_stale() {
    const SZ: usize = 4096;
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 16 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let mk = |b: u8, n: usize| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; n])))
            .unwrap()
    };
    let small0 = mk(1, SZ);
    let small1 = mk(2, SZ);
    let small2 = mk(3, SZ);
    let big = mk(4, 4 * SZ);
    store.reserve_pinned_for(&[small0, small1, small2, big]);
    let owner = store.allocate_tier_group_id();

    // Non-uniform [1*SZ, 4*SZ] with max_bytes = 4*SZ: adding `big` would total 5*SZ > 4*SZ,
    // so only `small0` is prefetched (never overflowing the rolling headroom).
    store.prefetch_entry_groups(owner, &[vec![small0], vec![big]], 4 * SZ, Some(0));
    store.wait_prefetch_idle();
    assert!(store.is_all_cached(&[small0]));
    assert!(!store.is_all_cached(&[big]));

    // Uniform small groups [1*SZ, 1*SZ, 1*SZ] with max_bytes = 2*SZ: packs first 2 groups only.
    store.clear_idle().unwrap();
    store.reserve_pinned_for(&[small0, small1, small2, big]);
    store.prefetch_entry_groups(
        owner,
        &[vec![small0], vec![small1], vec![small2]],
        2 * SZ,
        Some(0),
    );
    store.wait_prefetch_idle();
    assert!(store.is_all_cached(&[small0, small1]));
    assert!(!store.is_all_cached(&[small2]));

    // Single group exceeding max_bytes still prefetches (always >= 1 group).
    store.clear_idle().unwrap();
    store.reserve_pinned_for(&[small0, small1, small2, big]);
    store.prefetch_entry_groups(owner, &[vec![big]], 2 * SZ, Some(0));
    store.wait_prefetch_idle();
    assert!(store.is_all_cached(&[big]));
}

#[test]
fn ephemeral_prefetch_never_evicts_unconsumed_or_reload_warmed_persistent_entries() {
    const SZ: usize = 4096;
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ, // 1 persistent seat + 1 rolling headroom
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let mk = |b: u8| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; SZ])))
            .unwrap()
    };
    let entries = [mk(1), mk(2), mk(3)];
    let owner = store.allocate_tier_group_id();
    let groups: Vec<Vec<EntryId>> = entries.iter().map(|&id| vec![id]).collect();
    store.set_tier_groups(owner, groups.clone(), SZ, groups.len());
    store.reserve_pinned_for(&entries);

    let (persistent, disk): (Vec<_>, Vec<_>) = {
        let guard = store.cache().lock();
        entries
            .into_iter()
            .partition(|&id| guard.get_initial_tier(id) == InitialTier::Pinned)
    };
    assert_eq!(persistent.len(), 1);
    assert_eq!(disk.len(), 2);
    let p0 = persistent[0];
    let (d0, d1) = (disk[0], disk[1]);

    // 1. Prefetch persistent `p0` before foreground ever accesses it (`cached_frequency == 0`,
    //    `ephemeral == false`), then cycle both Disk entries `d0` and `d1` through headroom:
    //    `d1` MUST recycle `d0` (ephemeral) and NEVER evict unconsumed persistent `p0`!
    store.prefetch_entries(owner, vec![p0]);
    store.wait_prefetch_idle();
    assert!(store.is_all_persistently_cached(&[p0]));

    store.prefetch_entries(owner, vec![d0]);
    store.wait_prefetch_idle();
    assert!(store.is_all_cached(&[p0, d0]));

    store.prefetch_entries(owner, vec![d1]);
    store.wait_prefetch_idle();
    assert!(
        store.is_all_persistently_cached(&[p0]),
        "ephemeral prefetch must never evict unconsumed persistent entry with freq=0"
    );
    assert!(store.is_all_cached(&[d1]));

    // 2. Access `p0`, then cool + re-apply `set_tier_groups` (simulating `unload()` -> `load()`
    //    keeping `p0` warm with `cached_frequency == 0`). Ephemeral prefetch of `d0` must still
    //    preserve reload-warmed `p0`.
    let mut dst = vec![0u8; SZ];
    let t = transfer_into(&store, p0, &mut dst, StreamHandle(1), Some(0)).unwrap();
    store.synchronize_ticket(t, Some(0)).unwrap();
    store.cool_entries(&entries);
    store.set_tier_groups(owner, groups, SZ, entries.len());
    assert!(store.is_all_persistently_cached(&[p0]));

    store.prefetch_entries(owner, vec![d0]);
    store.wait_prefetch_idle();
    assert!(
        store.is_all_persistently_cached(&[p0]),
        "ephemeral prefetch must never evict reload-warmed persistent entry"
    );
    assert!(store.is_all_cached(&[d0]));
}

#[test]
fn reserve_pinned_skips_oversized_unpinnable_disk_group() {
    const SZ: usize = 4096;
    // Budget fits 1 persistent 4 KiB group + 1 rolling 8 KiB Disk group = 12 KiB,
    // while a giant 16 KiB single-tensor Disk group exceeds `max_pinned_bytes`.
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 3 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: 2 * SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let mk = |b: u8, n: usize| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; n])))
            .unwrap()
    };
    let small0 = mk(1, SZ);
    let small1 = mk(2, SZ);
    let medium = mk(3, 2 * SZ);
    let giant = mk(4, 4 * SZ);

    // 1. All-Disk case (`giant` 16 KiB > 12 KiB budget alongside pinnable `medium` 8 KiB):
    //    skipping un-pinnable `giant` must still pre-allocate 8 KiB pinned headroom for `medium`.
    let owner = store.allocate_tier_group_id();
    store.set_tier_groups(owner, vec![vec![giant], vec![medium]], 2 * SZ, 2);
    store.reserve_pinned_for(&[giant, medium]);
    assert_eq!(store.stats().pinned_reserved_bytes, 2 * SZ);

    // 2. Mixed persistent + Disk case: 1 persistent `small` seat (4 KiB) + `medium` Disk
    //    headroom (8 KiB) = 12 KiB total, even with `giant` present in the plan.
    store.clear_idle().unwrap();
    store.set_tier_groups(
        owner,
        vec![
            vec![small0],
            vec![small1],
            vec![small0],
            vec![giant],
            vec![medium],
        ],
        2 * SZ,
        5,
    );
    store.reserve_pinned_for(&[small0, small1, giant, medium]);
    // At least `medium` (2*SZ) is reserved; if a `small` seat is persistent, all 3*SZ is reserved.
    let persistent_small = {
        let guard = store.cache().lock();
        usize::from(guard.get_initial_tier(small0) == InitialTier::Pinned)
            + usize::from(guard.get_initial_tier(small1) == InitialTier::Pinned)
    };
    assert_eq!(
        store.stats().pinned_reserved_bytes,
        (2 + persistent_small) * SZ
    );
}

#[test]
fn hybrid_block_and_slice_tier_groups_keep_adaptive_slice_promotion() {
    const SZ: usize = 4096;
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ, // 1 persistent seat + 1 rolling block headroom
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let mk = |b: u8| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; SZ])))
            .unwrap()
    };
    let blocks = [mk(1), mk(2)];
    let slices = [mk(3), mk(4)];
    let all = [blocks[0], blocks[1], slices[0], slices[1]];
    let owner = store.allocate_tier_group_id();
    // First 2 groups are prefetched blocks (`num_prefetch_groups = 2`); trailing 2 are MoE slices.
    store.set_tier_groups(
        owner,
        vec![
            vec![blocks[0]],
            vec![blocks[1]],
            vec![slices[0]],
            vec![slices[1]],
        ],
        SZ,
        2,
    );
    store.reserve_pinned_for(&all);

    let disk_slice = {
        let guard = store.cache().lock();
        slices
            .into_iter()
            .find(|&id| guard.get_initial_tier(id) == InitialTier::Disk)
            .expect("at least one slice assigned Disk under 2*SZ budget")
    };
    let disk_block = {
        let guard = store.cache().lock();
        blocks
            .into_iter()
            .find(|&id| guard.get_initial_tier(id) == InitialTier::Disk)
            .expect("at least one block assigned Disk under 2*SZ budget")
    };

    // Disk block stays non-sticky (`ephemeral_disk`) even after 3 accesses, whereas a hot Disk
    // slice (`freq >= 3`) organically promotes into persistent pinned RAM!
    let mut dst = vec![0u8; SZ];
    let stream = StreamHandle(1);
    for _ in 0..3 {
        let t = transfer_into(&store, disk_block, &mut dst, stream, Some(0)).unwrap();
        store.synchronize_ticket(t, Some(0)).unwrap();
    }
    assert!(!store.is_all_persistently_cached(&[disk_block]));

    for _ in 0..3 {
        let t = transfer_into(&store, disk_slice, &mut dst, stream, Some(0)).unwrap();
        store.synchronize_ticket(t, Some(0)).unwrap();
    }
    assert!(store.is_all_persistently_cached(&[disk_slice]));
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn foreground_transfer_strips_pending_prefetch_and_never_double_reads() {
    // Regression test for Windows CI race: queuing `[b0, b1, b2]` into a tight 3-chunk pinned
    // budget and immediately transferring `b2` on the foreground thread must strip `b2` from
    // `owner.pending` so the worker never steals chunk #2 or double-reads `b2`.
    const SZ: usize = 64 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 3 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let (b0, d0) = register_file_entry(&store, &dir, "p0.bin", 11, SZ);
    let (b1, d1) = register_file_entry(&store, &dir, "p1.bin", 22, SZ);
    let (b2, d2) = register_file_entry(&store, &dir, "p2.bin", 33, SZ);
    store.reserve_pinned_for(&[b0, b1, b2]);
    let owner = store.allocate_tier_group_id();

    let mut dst = vec![0u8; SZ];
    let stream = StreamHandle(1);
    for _ in 0..8 {
        store.clear_idle().unwrap();
        store.reserve_pinned_for(&[b0, b1, b2]);
        let reads_start = store.stats().disk_reads;
        store.prefetch_entries(owner, vec![b0, b1, b2]);
        // Immediately transfer `b2` (last in pending queue) while `b0` is being read!
        let t2 = transfer_into(&store, b2, &mut dst, stream, Some(0)).unwrap();
        assert_eq!(dst, d2);
        let t1 = transfer_into(&store, b1, &mut dst, stream, Some(0)).unwrap();
        assert_eq!(dst, d1);
        let t0 = transfer_into(&store, b0, &mut dst, stream, Some(0)).unwrap();
        assert_eq!(dst, d0);
        store
            .synchronize_ticket(t0.max(t1).max(t2), Some(0))
            .unwrap();
        store.wait_prefetch_idle();
        assert!(store.is_all_cached(&[b0, b1, b2]));
        assert_eq!(
            store.stats().disk_reads - reads_start,
            3,
            "every entry must be read from disk at most once (zero duplicate worker reads)"
        );
    }
}
