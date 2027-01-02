use std::sync::Arc;

use super::*;
use crate::host_store::entry::PlacementHint;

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
fn prefetch_strided_capacity_preserves_cached_ram_across_many_passes() {
    const SZ: usize = 16 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let runtime = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        runtime,
        HostStoreConfig {
            max_pinned_bytes: 3 * SZ, // 2 strided cached blocks + 1 rolling Disk prefetch block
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
    store.set_tier_groups(owner, groups, entries.len());
    store.reserve_pinned_for(&entries);

    // All 3 pinned chunks must be pre-allocated (2 cached + 1 rolling Disk prefetch).
    assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);

    let (cached_ids, disk_ids): (Vec<EntryId>, Vec<EntryId>) = {
        let guard = store.cache().lock();
        let mut cached = Vec::new();
        let mut disk = Vec::new();
        for &id in &entries {
            match guard.get_placement(id) {
                PlacementHint::Pinned => cached.push(id),
                PlacementHint::DiskAdaptive | PlacementHint::DiskRolling => disk.push(id),
                PlacementHint::Pageable => panic!("unexpected pageable tier"),
            }
        }
        (cached, disk)
    };
    assert_eq!(cached_ids.len(), 2);
    assert_eq!(disk_ids.len(), 4);
    // Strided: cached blocks are NOT front-loaded [0, 1].
    assert_ne!(cached_ids, vec![entries[0], entries[1]]);

    let stream = StreamHandle(1);
    let mut gpu_dst = vec![0u8; SZ];

    // Run 4 full passes: verifies Pass 1 warmup, automatic prefetch H2D lease recycling
    // inside `prefetch_entries` (no caller ticket sync!), and steady-state Passes 2-4
    // never clogging prefetch capacity or evicting cached strided blocks.
    for pass in 0..4usize {
        let reads_before_pass = store.stats().disk_reads;
        let mut last_ticket = 0u64;
        for (i, &id) in entries.iter().enumerate() {
            let ticket = transfer_into(&store, id, &mut gpu_dst, stream, Some(0)).unwrap();
            last_ticket = last_ticket.max(ticket);
            assert_eq!(gpu_dst, payloads[i], "pass {pass} block {i} mismatch");

            // `prefetch_entries` scans past cached RAM blocks, automatically syncs
            // consumed prefetch H2D leases for device 0, and prefetches the next Disk block.
            if i + 1 < entries.len() {
                let expected_next = entries[i + 1..]
                    .iter()
                    .copied()
                    .find(|&cand| !store.is_all_cached(&[cand]));
                let hits_before_prefetch = store.stats().pinned_hits;
                store.prefetch_entries(owner, &entries[i + 1..], Some(0));
                store.wait_prefetch_idle();
                if let Some(next_id) = expected_next {
                    assert!(
                        store.is_all_in_ram(&[next_id]),
                        "pass {pass}: next non-cached block {next_id:?} must land in pinned RAM"
                    );
                }
                assert_eq!(store.stats().pinned_hits, hits_before_prefetch);
            }
        }
        // Wait for last block ticket before next pass check.
        if last_ticket != 0 {
            store.synchronize_ticket(last_ticket, Some(0)).unwrap();
        }

        // Both cached strided blocks must remain cached in pinned RAM after every pass.
        for &cid in &cached_ids {
            assert!(
                store.cache().lock().is_pinned_cached(cid),
                "pass {pass}: cached block {cid:?} was evicted"
            );
            assert!(store.is_all_cached(&[cid]));
        }
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);
        if pass >= 1 {
            // Only the 4 Disk blocks (or 3 if the last prefetched block carried over) should
            // trigger disk reads; cached blocks incur 0 disk reads.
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

    // 1. Tight 1-block pinned budget (0 cached blocks, 1 rolling prefetch chunk).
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
    store_1.set_tier_groups(owner1, groups1, ids1.len());
    store_1.reserve_pinned_for(&ids1);
    assert_eq!(store_1.stats().pinned_reserved_bytes, SZ);

    for i in 0..ids1.len() {
        let _ = transfer_into(&store_1, ids1[i], &mut gpu_dst, stream, Some(0)).unwrap();
        assert_eq!(gpu_dst, data1[i]);
        if i + 1 < ids1.len() {
            store_1.prefetch_entries(owner1, &ids1[i + 1..], Some(0));
            store_1.wait_prefetch_idle();
            assert!(store_1.is_all_in_ram(&[ids1[i + 1]]));
        }
    }
    assert_eq!(store_1.stats().pinned_hits, 3);
    assert_eq!(store_1.stats().pinned_reserved_bytes, SZ);

    // 2. Pageable-only budget (`max_pinned = 0`, `max_pageable = 2 * SZ`): 1 cached + 1 rolling.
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
    store_page.set_tier_groups(owner_p, groups_p, ids_p.len());
    for i in 0..ids_p.len() {
        let _ = transfer_into(&store_page, ids_p[i], &mut gpu_dst, stream, Some(0)).unwrap();
        assert_eq!(gpu_dst, data_p[i]);
        if i + 1 < ids_p.len() {
            store_page.prefetch_entries(owner_p, &ids_p[i + 1..], Some(0));
            store_page.wait_prefetch_idle();
            assert!(store_page.is_all_in_ram(&[ids_p[i + 1]]));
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
    store_0.prefetch_entries(owner0, &[id0], Some(0));
    store_0.wait_prefetch_idle();
    assert!(!store_0.is_all_in_ram(&[id0]));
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
    store.prefetch_entries(owner_a, &[a0, a1], Some(0));
    store.prefetch_entries(owner_b, &[b0, b1], Some(0));
    store.wait_prefetch_idle();
    assert!(store.is_all_in_ram(&[a0, a1, b0, b1]));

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
    store.prefetch_entries(owner_a, &[bad_id], Some(0));
    store.wait_prefetch_idle();
    assert!(!store.is_all_in_ram(&[bad_id]));
    assert!(transfer_into(&store, bad_id, &mut dst, StreamHandle(1), Some(0)).is_err());

    // Lifecycle barriers (`clear_prefetch`, `clear_idle`, `set_budgets`, `unregister_entry`, `Drop`).
    store.clear_prefetch(owner_a);
    store.clear_idle().unwrap();
    assert!(!store.is_all_in_ram(&[a0]));
    store.prefetch_entries(owner_a, &[a0, a1], Some(0));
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
    store.prefetch_entries(owner, &[big_id], Some(0));
    let mut dst = vec![0u8; BIG];
    let ticket = transfer_into(&store, big_id, &mut dst, StreamHandle(1), Some(0)).unwrap();
    assert_eq!(dst, expected);
    store.synchronize_ticket(ticket, Some(0)).unwrap();
    store.wait_prefetch_idle();
    // Regardless of whether worker won the race or foreground won, entry is cached cleanly
    // and never read twice if worker entered in_flight first.
    assert!(store.is_all_in_ram(&[big_id]));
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
    store.prefetch_entries(owner, &[id_b], Some(0));
    // SAFETY: `lease_a` keeps `id_a`'s span live and immutable for `UNALIGNED` bytes.
    let read_a = unsafe { std::slice::from_raw_parts(ptr_a, UNALIGNED) };
    assert_eq!(read_a, payload_a.as_slice());
    store.wait_prefetch_idle();
    drop(lease_a);

    assert!(store.is_all_in_ram(&[id_a, id_b]));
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
            bg_store.prefetch_entries(other_owner, &[id_a, id_b], Some(0));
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
fn prefetch_entries_packs_heterogeneous_blocks_and_protects_prefetched_prefix() {
    const SZ: usize = 4096;
    // Budget = 6 * SZ: fits 1 cached 3*SZ MoE block + 3*SZ rolling prefetch capacity.
    // Models heterogeneous `Attn (1*SZ)` + `MoE (3 x 1*SZ)` transitions where whole-block
    // cutoff previously stopped at Attn (1*SZ) and left MoE completely unread.
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 6 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let mk = |b: u8, n: usize| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; n])))
            .unwrap()
    };
    let blocks: Vec<Vec<EntryId>> = vec![
        vec![mk(1, SZ), mk(2, SZ), mk(3, SZ)],   // MoE 0 (3*SZ)
        vec![mk(4, SZ)],                         // Attn 1 (1*SZ)
        vec![mk(5, SZ), mk(6, SZ), mk(7, SZ)],   // MoE 2 (3*SZ)
        vec![mk(8, SZ)],                         // Attn 3 (1*SZ)
        vec![mk(9, SZ), mk(10, SZ), mk(11, SZ)], // MoE 4 (3*SZ)
    ];
    let all_ids: Vec<EntryId> = blocks.iter().flatten().copied().collect();
    let owner = store.allocate_tier_group_id();
    store.set_tier_groups(owner, blocks.clone(), blocks.len());
    store.reserve_pinned_for(&all_ids);

    // Find a Disk-tier Attn (1*SZ) and a Disk-tier MoE (3 x 1*SZ), plus a Cached-tier block.
    let (disk_attn, disk_moe, cached_block) = {
        let guard = store.cache().lock();
        let disk_attn = blocks
            .iter()
            .find(|g| g.len() == 1 && guard.get_placement(g[0]).is_disk())
            .cloned();
        let disk_moe = blocks
            .iter()
            .find(|g| g.len() == 3 && guard.get_placement(g[0]).is_disk())
            .cloned()
            .expect("at least one Disk-tier MoE block");
        let cached_block = blocks
            .iter()
            .find(|g| guard.get_placement(g[0]) == PlacementHint::Pinned)
            .cloned()
            .expect("at least one Cached-tier block");
        (disk_attn, disk_moe, cached_block)
    };

    // 1. Uncached cached-tier block followed by Disk MoE: cached-tier entries don't consume
    //    prefetch capacity, so BOTH the cached block and the full Disk MoE prefetch together!
    let mut seq = cached_block.clone();
    seq.extend_from_slice(&disk_moe);
    store.prefetch_entries(owner, &seq, Some(0));
    store.wait_prefetch_idle();
    assert!(store.is_all_cached(&cached_block));
    assert!(store.is_all_in_ram(&disk_moe));

    // 2. Disk Attn (1*SZ) + Disk MoE (3 x 1*SZ) in 3*SZ prefetch capacity: packs Attn + 2 of 3
    //    MoE tensors (full 3*SZ), rather than breaking after Attn!
    if let Some(attn) = disk_attn {
        // Clear only by cycling Disk entries: prefetch `[attn]` first to test already-prefetched
        // prefix case too!
        store.prefetch_entries(owner, &attn, Some(0));
        store.wait_prefetch_idle();
        assert!(store.is_all_in_ram(&attn));
        assert!(!store.is_all_cached(&attn));

        // Now prefetch `[attn, disk_moe...]`: `attn` is already in RAM as prefetch, yet
        // `prefetch_entries` must NOT cancel — it keeps `attn` protected and fills the remaining
        // 2*SZ of prefetch capacity with `disk_moe[0..2]`!
        let mut mixed = attn.clone();
        mixed.extend_from_slice(&disk_moe);
        store.prefetch_entries(owner, &mixed, Some(0));
        store.wait_prefetch_idle();
        assert!(store.is_all_in_ram(&attn));
        assert!(store.is_all_in_ram(&disk_moe[..2]));
        assert!(store.is_all_cached(&cached_block));
    }
}

#[test]
fn pinned_only_transfer_skips_cold_and_pageable_without_blocking_or_mutating_stats() {
    const SZ: usize = 4096;
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let payload_a = vec![0x11u8; SZ];
    let payload_b = vec![0x22u8; SZ];
    let id_a = store
        .register_entry(EntryBacking::Memory(Arc::new(payload_a.clone())))
        .unwrap();
    let id_b = store
        .register_entry(EntryBacking::Memory(Arc::new(payload_b.clone())))
        .unwrap();

    let mut dst_a = vec![0u8; SZ];
    let mut dst_b = vec![0u8; SZ];
    let stream = StreamHandle(1);
    let try_pinned = |ids: &[EntryId], dsts: &mut [&mut [u8]]| -> Option<u64> {
        let pointers: Vec<usize> = dsts.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
        // SAFETY: Every buffer in `dsts` is a live writable `SZ`-byte allocation matching `ids`
        // on fake device 0.
        unsafe { store.transfer_batch_to_gpu_checked(ids, &pointers, stream, Some(0), None, true) }
            .unwrap()
    };

    // 1. Cold entries: `is_all_pinned` is false and `pinned_only` returns Ok(None) with
    //    zero hits/reads and untouched destination buffers.
    assert!(!store.is_all_pinned(&[id_a]));
    let st0 = store.stats();
    assert_eq!(try_pinned(&[id_a], &mut [&mut dst_a]), None);
    assert_eq!(store.stats().pinned_hits, st0.pinned_hits);
    assert_eq!(store.stats().disk_reads, st0.disk_reads);
    assert_eq!(dst_a[0], 0);

    // 2. Warm `id_a` into Pinned, keep `id_b` cold: mixed batch returns Ok(None) atomically;
    //    single pinned `id_a` succeeds via async pinned DMA.
    let t = transfer_into(&store, id_a, &mut dst_a, stream, Some(0)).unwrap();
    store.synchronize_ticket(t, Some(0)).unwrap();
    assert!(store.is_all_pinned(&[id_a]));
    assert!(!store.is_all_pinned(&[id_a, id_b]));
    dst_a.fill(0);
    let hits_before = store.stats().pinned_hits;
    assert_eq!(
        try_pinned(&[id_a, id_b], &mut [&mut dst_a, &mut dst_b]),
        None
    );
    assert_eq!(store.stats().pinned_hits, hits_before);
    assert_eq!(dst_a[0], 0);

    let ok_ticket = try_pinned(&[id_a], &mut [&mut dst_a]).expect("pinned entry must transfer");
    store.synchronize_ticket(ok_ticket, Some(0)).unwrap();
    assert_eq!(dst_a, payload_a);
    assert_eq!(store.stats().pinned_hits, hits_before + 1);

    // 3. Demote `id_a` into Pageable (`set_budgets(0, 2*SZ)`): `is_all_pinned` is false and
    //    `pinned_only` returns Ok(None) without syncing or bumping pageable_hits.
    store.set_budgets(0, 2 * SZ).unwrap();
    assert!(store.is_all_in_ram(&[id_a]));
    assert!(!store.is_all_pinned(&[id_a]));
    let pg_before = store.stats().pageable_hits;
    assert_eq!(try_pinned(&[id_a], &mut [&mut dst_a]), None);
    assert_eq!(store.stats().pageable_hits, pg_before);
}

#[test]
fn prefetch_never_evicts_unconsumed_or_reload_warmed_cached_entries() {
    const SZ: usize = 4096;
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ, // 1 cached block + 1 rolling prefetch block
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
    store.set_tier_groups(owner, groups.clone(), groups.len());
    store.reserve_pinned_for(&entries);

    let (cached_ids, disk): (Vec<_>, Vec<_>) = {
        let guard = store.cache().lock();
        entries
            .into_iter()
            .partition(|&id| guard.get_placement(id) == PlacementHint::Pinned)
    };
    assert_eq!(cached_ids.len(), 1);
    assert_eq!(disk.len(), 2);
    let c0 = cached_ids[0];
    let (d0, d1) = (disk[0], disk[1]);

    // 1. Prefetch cached-tier `c0` before foreground ever accesses it (`cached_frequency == 0`,
    //    `is_prefetch == false`), then cycle both Disk entries `d0` and `d1` through prefetch
    //    capacity: `d1` MUST recycle `d0` (`is_prefetch`) and NEVER evict unconsumed `c0`!
    store.prefetch_entries(owner, &[c0], Some(0));
    store.wait_prefetch_idle();
    assert!(store.is_all_cached(&[c0]));

    store.prefetch_entries(owner, &[d0], Some(0));
    store.wait_prefetch_idle();
    assert!(store.is_all_in_ram(&[c0, d0]));

    store.prefetch_entries(owner, &[d1], Some(0));
    store.wait_prefetch_idle();
    assert!(
        store.is_all_cached(&[c0]),
        "prefetch must never evict unconsumed cached entry with freq=0"
    );
    assert!(store.is_all_in_ram(&[d1]));

    // 2. Access `c0`, then cool + re-apply `set_tier_groups` (simulating `unload()` -> `load()`
    //    keeping `c0` warm with `cached_frequency == 0`). Prefetch of `d0` must still preserve
    //    reload-warmed `c0`.
    let mut dst = vec![0u8; SZ];
    let t = transfer_into(&store, c0, &mut dst, StreamHandle(1), Some(0)).unwrap();
    store.synchronize_ticket(t, Some(0)).unwrap();
    store.cool_entries(&entries);
    store.set_tier_groups(owner, groups, entries.len());
    assert!(store.is_all_cached(&[c0]));

    store.prefetch_entries(owner, &[d0], Some(0));
    store.wait_prefetch_idle();
    assert!(
        store.is_all_cached(&[c0]),
        "prefetch must never evict reload-warmed cached entry"
    );
    assert!(store.is_all_in_ram(&[d0]));
}

#[test]
fn reserve_pinned_skips_oversized_unpinnable_disk_group() {
    const SZ: usize = 4096;
    // Budget fits 1 cached 4 KiB group + 1 rolling 8 KiB Disk group = 12 KiB,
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
    //    skipping un-pinnable `giant` must still pre-allocate 8 KiB pinned capacity for `medium`.
    let owner = store.allocate_tier_group_id();
    store.set_tier_groups(owner, vec![vec![giant], vec![medium]], 2);
    store.reserve_pinned_for(&[giant, medium]);
    assert_eq!(store.stats().pinned_reserved_bytes, 2 * SZ);

    // 2. Mixed cached + Disk case: 1 cached `small` block (4 KiB) + `medium` Disk prefetch
    //    (8 KiB) = 12 KiB total, even with `giant` present in the plan.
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
        5,
    );
    store.reserve_pinned_for(&[small0, small1, giant, medium]);
    // At least `medium` (2*SZ) is reserved; if a `small` block is cached, all 3*SZ is reserved.
    let cached_small = {
        let guard = store.cache().lock();
        usize::from(guard.get_placement(small0) == PlacementHint::Pinned)
            + usize::from(guard.get_placement(small1) == PlacementHint::Pinned)
    };
    assert_eq!(store.stats().pinned_reserved_bytes, (2 + cached_small) * SZ);
}

#[test]
fn hybrid_block_and_slice_tier_groups_keep_adaptive_slice_promotion() {
    const SZ: usize = 4096;
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ, // 1 cached block + 1 rolling block prefetch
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
        2,
    );
    store.reserve_pinned_for(&all);

    let disk_slice = {
        let guard = store.cache().lock();
        slices
            .into_iter()
            .find(|&id| guard.get_placement(id).is_disk())
            .expect("at least one slice planned Disk under 2*SZ budget")
    };
    let disk_block = {
        let guard = store.cache().lock();
        blocks
            .into_iter()
            .find(|&id| guard.get_placement(id).is_disk())
            .expect("at least one block planned Disk under 2*SZ budget")
    };

    // Disk block stays non-sticky (`is_prefetch_disk`) even after 3 accesses, whereas a hot Disk
    // slice (`freq >= 3`) organically promotes into cached pinned RAM!
    let mut dst = vec![0u8; SZ];
    let stream = StreamHandle(1);
    for _ in 0..3 {
        let t = transfer_into(&store, disk_block, &mut dst, stream, Some(0)).unwrap();
        store.synchronize_ticket(t, Some(0)).unwrap();
    }
    assert!(!store.is_all_cached(&[disk_block]));

    for _ in 0..3 {
        let t = transfer_into(&store, disk_slice, &mut dst, stream, Some(0)).unwrap();
        store.synchronize_ticket(t, Some(0)).unwrap();
    }
    assert!(store.is_all_cached(&[disk_slice]));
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
        store.prefetch_entries(owner, &[b0, b1, b2], Some(0));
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
        assert!(store.is_all_in_ram(&[b0, b1, b2]));
        assert_eq!(
            store.stats().disk_reads - reads_start,
            3,
            "every entry must be read from disk at most once (zero duplicate worker reads)"
        );
    }
}

#[test]
fn prefetch_capacity_avoids_pageable_spill_skips_oversized_and_handles_zero_byte_entries() {
    const SZ: usize = 4096;

    // 1. Pinned holds prefetch capacity (`max_pinned = 6*SZ`, `max_pageable = 4*SZ`): when the
    //    only 3*SZ block is planned Pinned (`planned_pinned = 3*SZ`) and only 1*SZ blocks are
    //    Disk, `reserve_pinned_for` reserves 4*SZ (`pinned_available = 1*SZ < planned_prefetch`).
    //    Prefetching multiple Disk 1*SZ blocks must pack 1*SZ into Pinned with ZERO pageable spill!
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 6 * SZ,
            max_pageable_bytes: 4 * SZ,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let mk = |s: &HostStore, b: u8, n: usize| {
        s.register_entry(EntryBacking::Memory(Arc::new(vec![b; n])))
            .unwrap()
    };
    let big = mk(&store, 1, 3 * SZ);
    let zero = mk(&store, 0, 0);
    let smalls: Vec<EntryId> = (0..8u8).map(|i| mk(&store, 10 + i, SZ)).collect();
    let mut groups = vec![vec![big, zero]];
    groups.extend(smalls.iter().map(|&id| vec![id]));
    let all_ids: Vec<EntryId> = groups.iter().flatten().copied().collect();
    let owner = store.allocate_tier_group_id();
    store.set_tier_groups(owner, groups, all_ids.len());
    store.reserve_pinned_for(&all_ids);

    // Zero-byte entries pass `is_all_pinned` and `transfer_batch_to_gpu_checked(..., true)`.
    assert!(store.is_all_pinned(&[zero]));
    assert_eq!(
        // SAFETY: zero-byte entry requires no GPU write target.
        unsafe {
            store.transfer_batch_to_gpu_checked(&[zero], &[0], StreamHandle(1), Some(0), None, true)
        }
        .unwrap(),
        Some(0)
    );

    let disk_smalls: Vec<EntryId> = {
        let guard = store.cache().lock();
        smalls
            .iter()
            .copied()
            .filter(|&id| guard.get_placement(id).is_disk())
            .collect()
    };
    assert!(disk_smalls.len() >= 3);
    store.prefetch_entries(owner, &disk_smalls, Some(0));
    store.wait_prefetch_idle();
    assert_eq!(
        store.stats().pageable_reserved_bytes,
        0,
        "Disk prefetch must not spill into OS pageable RSS when pinned holds prefetch capacity"
    );
    assert!(store.is_all_pinned(&[disk_smalls[0]]));

    // 2. Single-entry tier fit & oversized Disk tensor skip (`pinned = 4*SZ`, `pageable = 4*SZ`):
    //    `unfit` (6*SZ > max(4*SZ, 4*SZ)) cannot fit in either tier and must not claim prefetch
    //    capacity; `oversized_disk` (3*SZ > prefetch_capacity 2*SZ) is skipped without stalling or
    //    spilling into pageable, allowing the following fitting 2*SZ Disk entry to prefetch!
    let store2 = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 4 * SZ,
            max_pageable_bytes: 4 * SZ,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let unfit = mk(&store2, 1, 6 * SZ);
    let fit_a = mk(&store2, 2, 2 * SZ);
    let fit_b = mk(&store2, 3, 2 * SZ);
    let fit_c = mk(&store2, 4, 2 * SZ);
    let fit_d = mk(&store2, 5, 2 * SZ);
    let fit_e = mk(&store2, 6, 2 * SZ);
    let oversized_t = mk(&store2, 7, 3 * SZ);
    let pad_t = mk(&store2, 8, 4 * SZ);
    let tiny_t = mk(&store2, 9, 2 * SZ);
    let groups2 = vec![
        vec![unfit],
        vec![fit_a],
        vec![fit_b],
        vec![fit_c],
        vec![fit_d],
        vec![fit_e],
        vec![oversized_t, pad_t, tiny_t], // 9*SZ > 8*SZ total RAM; 3*SZ > 2*SZ prefetch_capacity
    ];
    let all2: Vec<EntryId> = groups2.iter().flatten().copied().collect();
    let owner2 = store2.allocate_tier_group_id();
    store2.set_tier_groups(owner2, groups2.clone(), groups2.len());
    store2.reserve_pinned_for(&all2);

    // `oversized_t` (3*SZ) + `tiny_t` (2*SZ) are Disk; `prefetch_capacity` is 2*SZ (pinned).
    // Queueing `[unfit, oversized_t, tiny_t]` must skip `unfit` and `oversized_t` and prefetch `tiny_t`!
    {
        let guard = store2.cache().lock();
        assert!(guard.get_placement(oversized_t).is_disk());
        assert!(guard.get_placement(tiny_t).is_disk());
    }
    store2.prefetch_entries(owner2, &[unfit, oversized_t, tiny_t], Some(0));
    store2.wait_prefetch_idle();
    assert!(!store2.is_all_in_ram(&[unfit]));
    assert!(!store2.is_all_in_ram(&[oversized_t]));
    assert!(store2.is_all_pinned(&[tiny_t]));
    assert_eq!(store2.stats().pageable_reserved_bytes, 0);
}

#[test]
fn prefetch_only_eviction_skips_cooled_lru_in_o1_when_zero_prefetch_bytes() {
    const SZ: usize = 4096;
    const NUM_COOLED: usize = 32;
    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: NUM_COOLED * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: NUM_COOLED * SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let cooled: Vec<EntryId> = (0..NUM_COOLED)
        .map(|i| {
            store
                .register_entry(EntryBacking::Memory(Arc::new(vec![(i as u8) + 1; SZ])))
                .unwrap()
        })
        .collect();
    let disk_candidate = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xFEu8; SZ])))
        .unwrap();

    let owner = store.allocate_tier_group_id();
    let mut groups: Vec<Vec<EntryId>> = cooled.iter().map(|&id| vec![id]).collect();
    groups.push(vec![disk_candidate]);
    store.set_tier_groups(owner, groups, NUM_COOLED + 1);
    let mut dst = vec![0u8; SZ];
    let stream = StreamHandle(1);
    // Warm `NUM_COOLED` non-disk entries to fill 100% of pinned RAM, leaving `disk_id` uncached.
    // Because `set_tier_groups` reserves 1 block for rolling prefetch when total > budget,
    // clear tier groups while warming all `NUM_COOLED` slots, then re-apply tier groups while all
    // `NUM_COOLED` entries have `freq == 1` (so `set_tier_groups` doesn't evict them), then cool!
    let disk_id = {
        let guard = store.cache().lock();
        cooled
            .iter()
            .copied()
            .chain(std::iter::once(disk_candidate))
            .find(|&id| guard.get_placement(id).is_disk())
            .expect("at least one DiskRolling entry when total > budget")
    };
    let all_non_disk: Vec<EntryId> = cooled
        .iter()
        .copied()
        .chain(std::iter::once(disk_candidate))
        .filter(|&id| id != disk_id)
        .collect();
    store.clear_tier_groups(owner);
    for &id in &all_non_disk {
        let t = transfer_into(&store, id, &mut dst, stream, Some(0)).unwrap();
        store.synchronize_ticket(t, Some(0)).unwrap();
    }
    assert_eq!(store.stats().num_pinned_entries, NUM_COOLED);
    let mut groups2: Vec<Vec<EntryId>> = cooled.iter().map(|&id| vec![id]).collect();
    groups2.push(vec![disk_candidate]);
    store.set_tier_groups(owner, groups2, NUM_COOLED + 1);
    store.cool_entries(&all_non_disk);
    assert_eq!(store.stats().num_pinned_entries, NUM_COOLED);
    assert!(!store.is_all_in_ram(&[disk_id]));

    let mut guard = store.cache().lock();
    guard.prefetch_eviction_lru_scans = 0;
    let span = guard
        .reserve_unpublished_span(disk_id, false, false, true, &[disk_id])
        .unwrap();
    assert!(
        matches!(span, crate::host_store::ram_cache::CacheStep::Done(None)),
        "no rolling prefetch span exists to evict"
    );
    assert_eq!(
        guard.prefetch_eviction_lru_scans, 0,
        "prefetch_only eviction must exit in O(1) when prefetch_bytes == 0 instead of scanning cooled LRU entries"
    );
}
