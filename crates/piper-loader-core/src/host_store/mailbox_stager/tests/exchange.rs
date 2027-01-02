use super::*;
use crate::gpu_ffi::StreamHandle;
use crate::host_store::{EntryBacking, EntrySpan, WeightSlabSpec};

#[test]
fn mailbox_indexed_weights_zero_copy_and_bounce_fallback() {
    let (rt, store) = make_store(64 * 1024, 64 * 1024);
    let p0 = vec![0xA1u8; 4096];
    let p1 = vec![0xB2u8; 4096];
    let id0 = store
        .register_entry(EntryBacking::Memory(Arc::new(p0.clone())))
        .unwrap();
    let id1 = store
        .register_entry(EntryBacking::Memory(Arc::new(p1.clone())))
        .unwrap();
    store.reserve_pinned_for(&[id0, id1]);

    let stager = MailboxStager::new(
        rt.clone(),
        Some(Arc::clone(&store)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 4,
            enable_evict: false,
        },
    )
    .unwrap();
    let tag = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Entries {
                slot_bytes: 4096,
                entry_ids: vec![id0, id1],
            }],
        })
        .unwrap();

    let mut dst0 = vec![0u8; 4096];
    let mut dst1 = vec![0u8; 4096];
    // SAFETY: `dst0` and `dst1` are live writable 4096-byte CPU buffers on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[0, 1],
                &[],
                &[],
                &[4096],
                &[vec![dst0.as_mut_ptr() as usize, dst1.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(dst0, p0);
    assert_eq!(dst1, p1);
    assert_eq!(store.stats().num_pinned_entries, 2);

    dst0.fill(0);
    dst1.fill(0);
    // SAFETY: `dst1` and `dst0` are live writable 4096-byte CPU buffers on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[1, -1, 0],
                &[],
                &[],
                &[4096],
                &[vec![
                    dst1.as_mut_ptr() as usize,
                    0,
                    dst0.as_mut_ptr() as usize,
                ]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(dst0, p0);
    assert_eq!(dst1, p1);
    assert_eq!(store.stats().pinned_hits, 2);

    rt.set_fail_register_mapped_host(true);
    let store2 = Arc::new(
        HostStore::new(
            rt.clone(),
            HostStoreConfig {
                max_pinned_bytes: 64 * 1024,
                max_pageable_bytes: 64 * 1024,
                chunk_bytes: 64 * 1024,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let id2 = store2
        .register_entry(EntryBacking::Memory(Arc::new(p0.clone())))
        .unwrap();
    store2.reserve_pinned_for(&[id2]);
    let stager2 = MailboxStager::new(
        rt.clone(),
        Some(Arc::clone(&store2)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 4,
            enable_evict: false,
        },
    )
    .unwrap();
    let tag2 = stager2
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Entries {
                slot_bytes: 4096,
                entry_ids: vec![id2],
            }],
        })
        .unwrap();
    dst0.fill(0);
    // SAFETY: `dst0` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
    unsafe {
        stager2
            .simulate_gpu_exchange(
                tag2,
                &[0],
                &[],
                &[],
                &[4096],
                &[vec![dst0.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(dst0, p0);
    stager2.close().unwrap();
    stager.close().unwrap();
}

#[test]
fn mailbox_exclusive_state_promoted_flags_and_1x_swap_ordering() {
    let rt = Arc::new(FakeGpuRuntime::new());
    rt.set_fail_register_mapped_host(true);

    // Standalone HostStateMap + standalone MailboxStager (store = None!).
    let state_map =
        Arc::new(HostStateMap::new(Some(rt.clone()), 8, 4096, Some(8192), Some(0)).unwrap());
    state_map.reserve_pinned(2);
    let v0 = vec![0x10u8; 4096];
    let v1 = vec![0x20u8; 4096];
    let v2 = vec![0x30u8; 4096];
    state_map.put_bytes(0, &v0, false).unwrap();
    state_map.put_bytes(1, &v1, false).unwrap();
    assert_eq!(state_map.ram_bytes(), 8192);
    assert_eq!(state_map.pinned_ram_bytes(), 8192);

    let stager = MailboxStager::new(
        rt.clone(),
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 4,
            enable_evict: true,
        },
    )
    .unwrap();
    // Standalone stager (store = None) rejects weight targets cleanly.
    assert!(
        stager
            .register_target(MailboxTargetSpec::WeightSlabs {
                slabs: vec![WeightSlabSpec::Entries {
                    slot_bytes: 4096,
                    entry_ids: vec![EntryId(1)],
                }],
            })
            .is_err()
    );
    let tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();

    let mut dst = vec![0u8; 4096];
    // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[1],
                &[],
                &[0],
                &[4096],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(dst, v1);
    assert_eq!(state_map.num_entries(), 2);

    dst.fill(0);
    // SAFETY: `dst` and `v2` are live 4096-byte CPU buffers on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[0],
                &[2],
                &[1],
                &[4096],
                &[vec![dst.as_mut_ptr() as usize]],
                &[vec![v2.as_ptr() as usize]],
            )
            .unwrap();
    }
    assert_eq!(dst, v0);
    assert_eq!(state_map.num_entries(), 2);
    assert_eq!(state_map.live_ids(), vec![1, 2]);
    let mut check2 = vec![0u8; 4096];
    assert!(state_map.read_bytes_into(2, &mut check2).unwrap());
    assert_eq!(check2, v2);
    state_map.delete(&[2]);
    assert_eq!(state_map.num_entries(), 1);

    stager.close().unwrap();
    drop(state_map);
    assert_eq!(rt.stats().registered_regions, 0);
}

#[test]
fn mailbox_exclusive_state_direct_mapped_d2h_and_chunked_batch() {
    let (rt, store) = make_store(64 * 1024, 0);
    let state_map =
        Arc::new(HostStateMap::new(Some(rt.clone()), 8, 4096, Some(64 * 1024), Some(0)).unwrap());
    state_map.reserve_pinned(4);
    let stager = MailboxStager::new(
        rt.clone(),
        Some(Arc::clone(&store)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 4,
            enable_evict: true,
        },
    )
    .unwrap();

    let state_tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();
    let v3 = vec![0x77u8; 4096];
    // SAFETY: `v3` is a live readable 4096-byte CPU buffer on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                state_tag,
                &[],
                &[3],
                &[],
                &[4096],
                &[],
                &[vec![v3.as_ptr() as usize]],
            )
            .unwrap();
    }
    assert_eq!(state_map.num_entries(), 1);
    assert_eq!(state_map.pinned_ram_bytes(), 16 * 1024);
    assert_eq!(store.stats().num_pinned_entries, 0);

    let mut dst = vec![0u8; 4096];
    // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                state_tag,
                &[3],
                &[],
                &[1],
                &[4096],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(dst, v3);
    assert_eq!(state_map.num_entries(), 0);

    let big = vec![0x5Au8; 6000];
    let big_id = store
        .register_entry(EntryBacking::Memory(Arc::new(big.clone())))
        .unwrap();
    let tail_extra = vec![0xA5u8; 512];
    let tail_extra_id = store
        .register_entry(EntryBacking::Memory(Arc::new(tail_extra.clone())))
        .unwrap();
    // Overlapping, out-of-bounds, oversized, or overflowing spans fail fast at registration.
    let span = |entry_id, source_offset, destination_offset, size_bytes| EntrySpan {
        entry_id,
        source_offset,
        destination_offset,
        size_bytes,
    };
    assert!(
        stager
            .register_target(MailboxTargetSpec::WeightSlabs {
                slabs: vec![WeightSlabSpec::Spans {
                    slot_bytes: 4096,
                    entry_spans: vec![vec![
                        span(big_id, 0, 0, 2048),
                        span(tail_extra_id, 0, 1024, 512),
                    ]],
                }],
            })
            .is_err()
    );
    assert!(
        stager
            .register_target(MailboxTargetSpec::WeightSlabs {
                slabs: vec![WeightSlabSpec::Spans {
                    slot_bytes: 4096,
                    entry_spans: vec![vec![span(big_id, 0, 3800, 512)]],
                }],
            })
            .is_err()
    );
    assert!(
        stager
            .register_target(MailboxTargetSpec::WeightSlabs {
                slabs: vec![WeightSlabSpec::Spans {
                    slot_bytes: 4096,
                    entry_spans: vec![vec![span(big_id, usize::MAX - 8, 0, 16)]],
                }],
            })
            .is_err()
    );
    assert!(
        stager
            .register_target(MailboxTargetSpec::WeightSlabs {
                slabs: vec![WeightSlabSpec::Spans {
                    slot_bytes: 4096,
                    entry_spans: vec![vec![span(tail_extra_id, 256, 0, 512)]],
                }],
            })
            .is_err()
    );
    assert!(
        stager
            .register_target(MailboxTargetSpec::WeightSlabs {
                slabs: vec![WeightSlabSpec::Entries {
                    slot_bytes: 4096,
                    entry_ids: vec![big_id],
                }],
            })
            .is_err()
    );
    let batch_tag = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Spans {
                slot_bytes: 4096,
                entry_spans: vec![
                    vec![span(big_id, 0, 0, 4096)],
                    // Multi-span segment with 64B inter-span gap and trailing zero-filled tail.
                    vec![
                        span(big_id, 4096, 0, 1904),
                        span(tail_extra_id, 0, 1968, 512),
                    ],
                ],
            }],
        })
        .unwrap();
    let mut c0 = vec![0xFFu8; 4096];
    let mut c1 = vec![0xFFu8; 4096];
    // SAFETY: `c0` and `c1` are live writable 4096-byte CPU buffers on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                batch_tag,
                &[0, 1],
                &[],
                &[],
                &[4096],
                &[vec![c0.as_mut_ptr() as usize, c1.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(c0, big[..4096]);
    assert_eq!(&c1[..1904], &big[4096..]);
    assert!(c1[1904..1968].iter().all(|&b| b == 0));
    assert_eq!(&c1[1968..2480], &tail_extra[..]);
    assert!(c1[2480..].iter().all(|&b| b == 0));

    stager.close().unwrap();
}

#[test]
fn mailbox_nack_error_does_not_hang_and_latches() {
    let (rt, store) = make_store(64 * 1024, 0);
    let stager = MailboxStager::new(
        rt,
        Some(Arc::clone(&store)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 4,
            enable_evict: false,
        },
    )
    .unwrap();

    let mut dst = vec![0u8; 4096];
    // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
    let err = unsafe {
        stager.simulate_gpu_exchange(
            999,
            &[0],
            &[],
            &[],
            &[4096],
            &[vec![dst.as_mut_ptr() as usize]],
            &[],
        )
    };
    assert!(err.is_err());
    assert!(stager.validate_status().is_err());

    // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
    let err2 = unsafe {
        stager.simulate_gpu_exchange(
            999,
            &[0],
            &[],
            &[],
            &[4096],
            &[vec![dst.as_mut_ptr() as usize]],
            &[],
        )
    };
    assert!(err2.is_err());
    stager.close().unwrap();
}

#[test]
fn mailbox_chunked_batch_mapped_counts_single_access_and_recycled_tail_is_zero() {
    let (rt, store) = make_store(32 * 1024, 0);
    // 1. Multi-chunk mapped pinned weight must only record ONE access (at src_off == 0),
    //    not N_chunks * entry_len decay bytes.
    let big = vec![0x42u8; 4 * 4096];
    let big_id = store
        .register_entry(EntryBacking::Memory(Arc::new(big.clone())))
        .unwrap();
    let mut scratch = vec![0u8; 4 * 4096];
    // SAFETY: `scratch` is a live writable buffer matching `big_id`.
    unsafe {
        store
            .transfer_batch_to_gpu(
                &[big_id],
                &[scratch.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
            )
            .unwrap();
    }
    store.synchronize_ticket(1, Some(0)).unwrap();
    let hits_before = store.stats().pinned_hits;

    let stager = MailboxStager::new(
        rt,
        Some(Arc::clone(&store)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 4,
            enable_evict: false,
        },
    )
    .unwrap();
    let tag = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Spans {
                slot_bytes: 4096,
                entry_spans: (0..4)
                    .map(|c| {
                        vec![EntrySpan {
                            entry_id: big_id,
                            source_offset: c * 4096,
                            destination_offset: 0,
                            size_bytes: 4096,
                        }]
                    })
                    .collect(),
            }],
        })
        .unwrap();
    let mut out = vec![0u8; 4 * 4096];
    let ptrs: Vec<usize> = (0..4)
        .map(|c| out.as_mut_ptr() as usize + c * 4096)
        .collect();
    // SAFETY: `ptrs` point into disjoint 4096-byte chunks of `out`.
    unsafe {
        stager
            .simulate_gpu_exchange(tag, &[0, 1, 2, 3], &[], &[], &[4096], &[ptrs], &[])
            .unwrap();
    }
    assert_eq!(out, big);
    assert_eq!(store.stats().pinned_hits, hits_before + 1);

    // 2. Recycled 4 KiB mapped span reused for a 1024-byte weight must zero-fill [1024..4096).
    let (rt2, store2) = make_store(4096, 0);
    let dirty = store2
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xFFu8; 4096])))
        .unwrap();
    let small = store2
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x5Au8; 1024])))
        .unwrap();
    let mut tmp4k = vec![0u8; 4096];
    // SAFETY: `tmp4k` is a live writable 4096-byte buffer.
    unsafe {
        let tk = store2
            .transfer_batch_to_gpu(
                &[dirty],
                &[tmp4k.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
            )
            .unwrap();
        store2.synchronize_ticket(tk, Some(0)).unwrap();
    }
    store2.unregister_entry(dirty).unwrap();
    let mut tmp1k = vec![0u8; 1024];
    // SAFETY: `tmp1k` is a live writable 1024-byte buffer.
    unsafe {
        let tk = store2
            .transfer_batch_to_gpu(
                &[small],
                &[tmp1k.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
            )
            .unwrap();
        store2.synchronize_ticket(tk, Some(0)).unwrap();
    }
    let stager2 = MailboxStager::new(
        rt2,
        Some(Arc::clone(&store2)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 4,
            enable_evict: false,
        },
    )
    .unwrap();
    let idx_tag = stager2
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Entries {
                slot_bytes: 4096,
                entry_ids: vec![small],
            }],
        })
        .unwrap();
    let mut dst4k = vec![0xAAu8; 4096];
    // SAFETY: `dst4k` is a live writable 4096-byte buffer.
    unsafe {
        stager2
            .simulate_gpu_exchange(
                idx_tag,
                &[0],
                &[],
                &[],
                &[4096],
                &[vec![dst4k.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(&dst4k[..1024], &[0x5Au8; 1024]);
    assert!(
        dst4k[1024..].iter().all(|&b| b == 0),
        "recycled mapped span leaked stale bytes into [entry_len..slot_bytes)"
    );
    stager2.close().unwrap();
    stager.close().unwrap();
}

#[test]
fn mailbox_exclusive_state_small_entries_pack_into_coarse_slabs_without_4k_waste() {
    // 24 * 2,176 B = 52,224 B (< 64 KiB). Without slab pooling, 4 KiB per-entry alignment
    // would need 96 KiB (> 64 KiB budget).
    const ENTRY_BYTES: usize = 2176;
    const NUM_ENTRIES: usize = 24;
    let rt = Arc::new(FakeGpuRuntime::new());
    let state_map = Arc::new(
        HostStateMap::new(
            Some(rt.clone()),
            NUM_ENTRIES,
            ENTRY_BYTES,
            Some(64 * 1024),
            Some(0),
        )
        .unwrap(),
    );
    state_map.reserve_pinned(NUM_ENTRIES);
    assert!(
        state_map.pinned_ram_bytes() <= 56 * 1024,
        "expected coarse slab reservation <= 56 KiB, got {}",
        state_map.pinned_ram_bytes()
    );

    let stager = MailboxStager::new(
        rt.clone(),
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 32,
            max_slabs: 1,
            max_slab_bytes: vec![ENTRY_BYTES],
            max_bounce_entries: 32,
            enable_evict: true,
        },
    )
    .unwrap();
    let tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();

    let payloads: Vec<Vec<u8>> = (0..NUM_ENTRIES)
        .map(|i| vec![(i as u8).wrapping_mul(17).wrapping_add(3); ENTRY_BYTES])
        .collect();
    let all_ids: Vec<i32> = (0..NUM_ENTRIES as i32).collect();
    let all_ptrs: Vec<usize> = payloads.iter().map(|p| p.as_ptr() as usize).collect();

    // Evict all 24 small entries into 1 coarse mapped pinned slab (< 64 KiB total).
    // SAFETY: Every pointer in `all_ptrs` points to a live readable `ENTRY_BYTES`-byte Vec.
    unsafe {
        stager
            .simulate_gpu_exchange(tag, &[], &all_ids, &[], &[ENTRY_BYTES], &[], &[all_ptrs])
            .unwrap();
    }
    assert_eq!(state_map.num_entries(), NUM_ENTRIES);
    assert_eq!(state_map.ram_bytes(), NUM_ENTRIES * ENTRY_BYTES);
    assert_eq!(
        state_map.num_live_chunks(),
        1,
        "24 small entries must pack into 1 coarse state chunk"
    );
    assert!(state_map.pinned_ram_bytes() <= 56 * 1024);

    // Promote first 12 entries while simultaneously evicting replacement bytes into their map.
    let mut fetched: Vec<Vec<u8>> = (0..12).map(|_| vec![0u8; ENTRY_BYTES]).collect();
    let fetch_ids: Vec<i32> = (0..12).collect();
    let fetch_ptrs: Vec<usize> = fetched
        .iter_mut()
        .map(|b| b.as_mut_ptr() as usize)
        .collect();
    let mut updated_first_half: Vec<Vec<u8>> = (0..12)
        .map(|i| vec![(i as u8).wrapping_add(0xA0); ENTRY_BYTES])
        .collect();
    // Swap entries 0..12 out (promoted) and verify exact contents, then re-evict updated bytes.
    let promoted_12 = [1u8; 12];
    // SAFETY: `fetch_ptrs` are live writable `ENTRY_BYTES`-byte buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &fetch_ids,
                &[],
                &promoted_12,
                &[ENTRY_BYTES],
                &[fetch_ptrs],
                &[],
            )
            .unwrap();
    }
    for i in 0..12 {
        assert_eq!(fetched[i], payloads[i]);
    }
    assert_eq!(state_map.num_entries(), 12);

    let reevict_ptrs: Vec<usize> = updated_first_half
        .iter()
        .map(|p| p.as_ptr() as usize)
        .collect();
    // SAFETY: `reevict_ptrs` are live readable `ENTRY_BYTES`-byte buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[],
                &fetch_ids,
                &[],
                &[ENTRY_BYTES],
                &[],
                &[reevict_ptrs],
            )
            .unwrap();
    }
    for (i, expected) in updated_first_half.iter_mut().enumerate() {
        let mut check = vec![0u8; ENTRY_BYTES];
        assert!(state_map.read_bytes_into(i, &mut check).unwrap());
        assert_eq!(&check, expected);
    }

    stager.close().unwrap();
    state_map.reserve_pinned(0);
    state_map.clear();
    assert_eq!(state_map.num_entries(), 0);
    assert_eq!(state_map.pinned_ram_bytes(), 0);
    assert_eq!(rt.stats().registered_regions, 0);
}

#[test]
fn mailbox_exclusive_state_non_mapped_pinned_release_and_reload_promotion() {
    // Non-mapped pinned driver (e.g. Portable-only / WDDM fallback): bounce-evicted entries
    // land in pre-reserved pinned slabs, `release_pinned()` moves them cleanly to pageable RAM,
    // and `reserve_pinned()` promotes them back into pinned RAM on reload!
    const ENTRY_BYTES: usize = 2048;
    const NUM_ENTRIES: usize = 8;
    let rt = Arc::new(FakeGpuRuntime::new());
    rt.set_fail_register_mapped_host(true);

    let state_map = Arc::new(
        HostStateMap::new(
            Some(rt.clone()),
            NUM_ENTRIES,
            ENTRY_BYTES,
            Some(16 * 1024),
            Some(32 * 1024),
        )
        .unwrap(),
    );
    state_map.reserve_pinned(NUM_ENTRIES);

    let stager = MailboxStager::new(
        rt.clone(),
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![ENTRY_BYTES],
            max_bounce_entries: 16,
            enable_evict: true,
        },
    )
    .unwrap();
    let tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();

    let payloads: Vec<Vec<u8>> = (0..NUM_ENTRIES)
        .map(|i| vec![(i as u8).wrapping_add(0x40); ENTRY_BYTES])
        .collect();
    let ids: Vec<i32> = (0..NUM_ENTRIES as i32).collect();
    let evict_ptrs: Vec<usize> = payloads.iter().map(|p| p.as_ptr() as usize).collect();

    // 1. Bounce-evict all 8 entries into the non-mapped pinned slab, then scratch-fetch them.
    // SAFETY: All pointers point to live `ENTRY_BYTES`-byte buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(tag, &[], &ids, &[], &[ENTRY_BYTES], &[], &[evict_ptrs])
            .unwrap();
    }
    assert_eq!(state_map.pinned_ram_bytes(), 16 * 1024);
    assert_eq!(state_map.pageable_ram_bytes(), 0);

    let mut fetched: Vec<Vec<u8>> = (0..NUM_ENTRIES).map(|_| vec![0u8; ENTRY_BYTES]).collect();
    let fetch_ptrs: Vec<usize> = fetched
        .iter_mut()
        .map(|b| b.as_mut_ptr() as usize)
        .collect();
    // SAFETY: All pointers point to live writable `ENTRY_BYTES`-byte buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(tag, &ids, &[], &[], &[ENTRY_BYTES], &[fetch_ptrs], &[])
            .unwrap();
    }
    for i in 0..NUM_ENTRIES {
        assert_eq!(fetched[i], payloads[i]);
    }

    // 2. Release pinned RAM (as in `unload(preserve=True)`) -> moves to pageable RAM, unpins all!
    state_map.release_pinned();
    assert_eq!(state_map.pinned_ram_bytes(), 0);
    assert_eq!(state_map.pageable_ram_bytes(), 16 * 1024);

    // 3. Reload offloaded (`reserve_pinned`) -> promotes back to pinned slab and drops pageable!
    state_map.reserve_pinned(NUM_ENTRIES);
    assert_eq!(state_map.pinned_ram_bytes(), 16 * 1024);
    assert_eq!(state_map.pageable_ram_bytes(), 0);
    let mut fetched2 = vec![0u8; ENTRY_BYTES];
    // SAFETY: `fetched2` is a live writable `ENTRY_BYTES`-byte buffer.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[0],
                &[],
                &[],
                &[ENTRY_BYTES],
                &[vec![fetched2.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(fetched2, payloads[0]);

    stager.close().unwrap();
    state_map.reserve_pinned(0);
    state_map.clear();
}

#[test]
fn mailbox_exclusive_state_2048_entries_single_doorbell_and_promoted_flags() {
    // Verify exact 64B-aligned wire layout matching `piper_kernels.cache.host_mailbox_specs`
    // at `max_entries = 2048` and exercise per-item `promoted_flags` past the old 256 limit.
    let l16 = compute_mailbox_slot_layout(16, 1);
    assert_eq!(
        (
            l16.offset_evict_entries,
            l16.offset_promoted_flags,
            l16.offset_source_pointers,
            l16.offset_destination_pointers,
            l16.slot_stride_bytes,
        ),
        (320, 384, 448, 576, 704)
    );
    let l2048 = compute_mailbox_slot_layout(2048, 1);
    assert_eq!(
        (
            l2048.offset_evict_entries,
            l2048.offset_promoted_flags,
            l2048.offset_source_pointers,
            l2048.offset_destination_pointers,
            l2048.slot_stride_bytes,
        ),
        (8448, 16640, 18688, 35072, 51456)
    );

    const ENTRY_BYTES: usize = 64;
    const NUM_ITEMS: usize = if cfg!(miri) { 300 } else { 2048 };
    let rt = Arc::new(FakeGpuRuntime::new());
    let state_map = Arc::new(
        HostStateMap::new(
            Some(rt.clone()),
            NUM_ITEMS,
            ENTRY_BYTES,
            Some(512 * 1024),
            Some(0),
        )
        .unwrap(),
    );
    state_map.reserve_pinned(NUM_ITEMS);

    let stager = MailboxStager::new(
        rt,
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 2048,
            max_slabs: 1,
            max_slab_bytes: vec![ENTRY_BYTES],
            max_bounce_entries: 2048,
            enable_evict: true,
        },
    )
    .unwrap();
    let tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();

    let payloads: Vec<u8> = (0..NUM_ITEMS)
        .flat_map(|i| std::iter::repeat_n(((i * 13 + 7) & 0xFF) as u8, ENTRY_BYTES))
        .collect();
    let ids: Vec<i32> = (0..NUM_ITEMS as i32).collect();
    let evict_ptrs: Vec<usize> = (0..NUM_ITEMS)
        .map(|i| payloads.as_ptr() as usize + i * ENTRY_BYTES)
        .collect();

    // Evict all NUM_ITEMS (> 256) in a single doorbell.
    // SAFETY: Every pointer in `evict_ptrs` points into live readable `payloads`.
    unsafe {
        stager
            .simulate_gpu_exchange(tag, &[], &ids, &[], &[ENTRY_BYTES], &[], &[evict_ptrs])
            .unwrap();
    }
    assert_eq!(state_map.num_entries(), NUM_ITEMS);

    // Fetch all NUM_ITEMS in one doorbell, promoting even indices (including > 256) and retaining odd.
    let mut fetched = vec![0u8; NUM_ITEMS * ENTRY_BYTES];
    let fetch_ptrs: Vec<usize> = (0..NUM_ITEMS)
        .map(|i| fetched.as_mut_ptr() as usize + i * ENTRY_BYTES)
        .collect();
    let flags: Vec<u8> = (0..NUM_ITEMS).map(|i| u8::from(i % 2 == 0)).collect();
    // SAFETY: Every pointer in `fetch_ptrs` points into live writable `fetched`.
    unsafe {
        stager
            .simulate_gpu_exchange(tag, &ids, &[], &flags, &[ENTRY_BYTES], &[fetch_ptrs], &[])
            .unwrap();
    }
    assert_eq!(fetched, payloads);
    assert_eq!(state_map.num_entries(), NUM_ITEMS / 2);
    let expected_retained: Vec<usize> = (0..NUM_ITEMS).filter(|i| i % 2 == 1).collect();
    assert_eq!(state_map.live_ids(), expected_retained);

    // Mismatched `promoted_flags` length (including non-empty flags with empty fetches) must fail
    // validation cleanly without latching an error.
    // SAFETY: Rejected before any pointer dereference.
    let bad = unsafe {
        stager.simulate_gpu_exchange(
            tag,
            &[1, 3],
            &[],
            &[1],
            &[ENTRY_BYTES],
            &[vec![fetched.as_mut_ptr() as usize; 2]],
            &[],
        )
    };
    assert!(bad.is_err());
    // SAFETY: Rejected before any pointer dereference.
    let bad_empty_fetch =
        unsafe { stager.simulate_gpu_exchange(tag, &[], &[], &[1], &[ENTRY_BYTES], &[], &[]) };
    assert!(bad_empty_fetch.is_err());
    assert!(stager.validate_status().is_ok());

    stager.close().unwrap();
    state_map.clear();
}

#[test]
fn mailbox_hip_backend_uses_zero_copy_mapped_pinned_for_weights_and_state() {
    use crate::gpu_ffi::{FakeGpuRuntime, MappedHostFault};

    let hip = Arc::new(FakeGpuRuntime::new());
    hip.set_can_register_mapped_host(false);
    let make_hip_store = |pinned_bytes: usize| {
        let cfg = HostStoreConfig {
            max_pinned_bytes: pinned_bytes,
            max_pageable_bytes: 0,
            chunk_bytes: 64 * 1024,
            direct_io: false,
        };
        Arc::new(HostStore::new(hip.clone(), cfg).unwrap())
    };
    let mailbox_cfg = |enable_evict| MailboxConfig {
        num_slots: 2,
        max_entries: 16,
        max_slabs: 1,
        max_slab_bytes: vec![4096],
        max_bounce_entries: 4,
        enable_evict,
    };
    let fetch_one = |stager: &MailboxStager, tag: i32, dst: &mut [u8]| {
        dst.fill(0);
        // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    tag,
                    &[0],
                    &[],
                    &[],
                    &[4096],
                    &[vec![dst.as_mut_ptr() as usize]],
                    &[],
                )
                .unwrap();
        }
    };

    let store = make_hip_store(128 * 1024);
    let weight = vec![0x5Au8; 4096];
    let weight_id = store
        .register_entry(EntryBacking::Memory(Arc::new(weight.clone())))
        .unwrap();
    store.reserve_pinned_for(&[weight_id]);
    assert_eq!(hip.stats().registered_regions, 0);

    let state_map =
        Arc::new(HostStateMap::new(Some(hip.clone()), 4, 4096, Some(64 * 1024), Some(0)).unwrap());
    state_map.reserve_pinned(4);
    let stager = MailboxStager::new(
        hip.clone(),
        Some(Arc::clone(&store)),
        Some(0),
        mailbox_cfg(true),
    )
    .unwrap();
    let weight_tag = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Entries {
                slot_bytes: 4096,
                entry_ids: vec![weight_id],
            }],
        })
        .unwrap();
    let state_tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();

    // Cold weight fetch admits into the coherent mapped chunk; second fetch hits zero-copy.
    let mut dst = vec![0u8; 4096];
    for _ in 0..2 {
        fetch_one(&stager, weight_tag, &mut dst);
        assert_eq!(dst, weight);
    }
    assert_eq!(store.stats().pinned_hits, 1);

    // ExclusiveState evict + fetch exercises direct mapped D2H/H2D slabs and promotion cleanup.
    let (s0, s1) = (vec![0x31u8; 4096], vec![0x72u8; 4096]);
    let (mut out0, mut out1) = (vec![0u8; 4096], vec![0u8; 4096]);
    // SAFETY: All four buffers are live 4096-byte CPU buffers on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                state_tag,
                &[],
                &[0, 1],
                &[],
                &[4096],
                &[],
                &[vec![s0.as_ptr() as usize, s1.as_ptr() as usize]],
            )
            .unwrap();
        stager
            .simulate_gpu_exchange(
                state_tag,
                &[0, 1],
                &[],
                &[1, 0],
                &[4096],
                &[vec![out0.as_mut_ptr() as usize, out1.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!((out0, out1, state_map.live_ids()), (s0, s1, vec![1]));
    assert_eq!(hip.stats().registered_regions, 0);

    stager.close().unwrap();
    state_map.reserve_pinned(0);
    state_map.clear();
    store.set_budgets(0, 0).unwrap();
    drop(store);
    assert_eq!(hip.stats().live_mapped_allocations, 0);
    assert_eq!(hip.stats().registered_regions, 0);

    // Fallback when `allocate_mapped_host` fails for a chunk: OS + Portable-only registration
    // lets `MailboxStager` cleanly fall back to coherent bounce staging.
    hip.set_mapped_host_fault(MappedHostFault::FailAllocate);
    let fallback_store = make_hip_store(64 * 1024);
    let fallback_id = fallback_store
        .register_entry(EntryBacking::Memory(Arc::new(weight.clone())))
        .unwrap();
    fallback_store.reserve_pinned_for(&[fallback_id]);
    assert_eq!(hip.stats().live_mapped_allocations, 0);
    assert_eq!(hip.stats().registered_regions, 1);

    hip.set_mapped_host_fault(MappedHostFault::None);
    let fallback_stager = MailboxStager::new(
        hip.clone(),
        Some(Arc::clone(&fallback_store)),
        Some(0),
        mailbox_cfg(false),
    )
    .unwrap();
    let fallback_tag = fallback_stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Entries {
                slot_bytes: 4096,
                entry_ids: vec![fallback_id],
            }],
        })
        .unwrap();
    for _ in 0..2 {
        fetch_one(&fallback_stager, fallback_tag, &mut dst);
        assert_eq!(dst, weight);
    }
    assert_eq!(fallback_store.stats().pinned_hits, 1);

    fallback_stager.close().unwrap();
    fallback_store.set_budgets(0, 0).unwrap();
    drop(fallback_store);
    assert_eq!(hip.stats().live_mapped_allocations, 0);
    assert_eq!(hip.stats().registered_regions, 0);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn mailbox_indexed_entries_multi_slab_file_backed_single_batch() {
    use std::io::Write;

    use crate::safetensors::{FileFingerprint, SliceLayout};

    let dir = tempfile::tempdir().unwrap();
    let shard_path = dir.path().join("moe_3slab.safetensors");
    let total_len = 2 * 1024 * 1024;
    let file_data: Vec<u8> = (0..total_len)
        .map(|i: usize| (((i.wrapping_mul(41)) ^ (i >> 8)) & 0xFF) as u8)
        .collect();
    std::fs::File::create(&shard_path)
        .unwrap()
        .write_all(&file_data)
        .unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&shard_path).unwrap());

    let rt = Arc::new(FakeGpuRuntime::new());
    let store = Arc::new(
        HostStore::new(
            rt.clone(),
            HostStoreConfig {
                max_pinned_bytes: 256 * 1024,
                max_pageable_bytes: 0,
                chunk_bytes: 256 * 1024,
                direct_io: true,
            },
        )
        .unwrap(),
    );

    // Three slabs per expert (e.g., gate_up, down, scales) at unaligned file offsets, plus a
    // shorter entry (padded with trailing zeros) and a zero-byte entry.
    let base = 4872usize;
    let slab_sizes = [300 * 1024usize, 150 * 1024, 1536];
    let slab_slot_bytes = [300 * 1024usize, 150 * 1024, 2048];
    let num_experts = 4usize;

    let mut slab_entry_ids: Vec<Vec<EntryId>> =
        (0..3).map(|_| Vec::with_capacity(num_experts)).collect();
    let mut expected_bytes: Vec<Vec<Vec<u8>>> =
        (0..3).map(|_| Vec::with_capacity(num_experts)).collect();
    let mut cursor = base;
    for slab in 0..3 {
        for expert in 0..num_experts {
            let len = if slab == 2 && expert == 3 {
                0
            } else {
                slab_sizes[slab]
            };
            let id = store
                .register_entry(EntryBacking::File {
                    fingerprint: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous {
                        offset: cursor as u64,
                    },
                    nbytes: len,
                })
                .unwrap();
            let mut padded = vec![0u8; slab_slot_bytes[slab]];
            padded[..len].copy_from_slice(&file_data[cursor..cursor + len]);
            slab_entry_ids[slab].push(id);
            expected_bytes[slab].push(padded);
            cursor += slab_sizes[slab];
        }
    }

    // Warm one small entry in pinned RAM so the single multi-slab exchange mixes zero-copy
    // MappedPinned hits, cold unaligned file reads, zero-byte entries, padded tails, and skips.
    let warm_scale = slab_entry_ids[2][0];
    store.reserve_pinned_for(&[warm_scale]);
    let mut warm_buf = vec![0u8; slab_sizes[2]];
    store
        .read_cpu_ranges(
            &mut warm_buf,
            &[crate::host_store::EntrySpan {
                entry_id: warm_scale,
                source_offset: 0,
                destination_offset: 0,
                size_bytes: slab_sizes[2],
            }],
        )
        .unwrap();

    let stager = MailboxStager::new(
        rt,
        Some(Arc::clone(&store)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 3,
            max_slab_bytes: slab_slot_bytes.to_vec(),
            max_bounce_entries: 8,
            enable_evict: false,
        },
    )
    .unwrap();
    let tag = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: slab_entry_ids
                .into_iter()
                .zip(slab_slot_bytes)
                .map(|(entry_ids, slot_bytes)| WeightSlabSpec::Entries {
                    slot_bytes,
                    entry_ids,
                })
                .collect(),
        })
        .unwrap();

    let fetch = [0i32, -1, 2, 3];
    let mut dsts: Vec<Vec<Vec<u8>>> = slab_slot_bytes
        .iter()
        .map(|&bytes| (0..fetch.len()).map(|_| vec![0xCCu8; bytes]).collect())
        .collect();
    let dst_ptrs: Vec<Vec<usize>> = dsts
        .iter_mut()
        .map(|slab_dsts| {
            slab_dsts
                .iter_mut()
                .enumerate()
                .map(|(i, buf)| {
                    if fetch[i] < 0 {
                        0
                    } else {
                        buf.as_mut_ptr() as usize
                    }
                })
                .collect()
        })
        .collect();

    // SAFETY: All non-zero destination pointers refer to live uniquely owned CPU buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(tag, &fetch, &[], &[], &slab_slot_bytes, &dst_ptrs, &[])
            .unwrap();
    }

    for slab in 0..3 {
        for (pos, &expert) in fetch.iter().enumerate() {
            if expert < 0 {
                assert!(dsts[slab][pos].iter().all(|&b| b == 0xCC));
            } else {
                assert_eq!(
                    dsts[slab][pos], expected_bytes[slab][expert as usize],
                    "mismatch at slab {slab} pos {pos} expert {expert}"
                );
            }
        }
    }
    stager.close().unwrap();
}

#[test]
fn mailbox_weight_slabs_shares_zero_slot_and_zero_copies_padded_tail_segment() {
    // 1. Multiple zero-byte entries in one doorbell share a single zero-fill bounce slot
    //    (succeeds even when `max_bounce_entries == 1` and 4 zero-byte entries are fetched!).
    let (rt, store) = make_store(16 * 1024, 0);
    let empty_id = store
        .register_entry(EntryBacking::Memory(Arc::new(Vec::new())))
        .unwrap();
    // 5 KiB entry -> chunk 0 = [0..4096), tail chunk 1 = [4096..5120) zero-padded through 8192!
    let mut payload = vec![0x3Cu8; 5120];
    payload[4096..].fill(0x7Du8);
    let tail_id = store
        .register_entry(EntryBacking::Memory(Arc::new(payload.clone())))
        .unwrap();
    let mut warm = vec![0u8; 5120];
    // SAFETY: `warm` is a live writable buffer matching `tail_id`.
    unsafe {
        let tk = store
            .transfer_batch_to_gpu(
                &[tail_id],
                &[warm.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
            )
            .unwrap();
        store.synchronize_ticket(tk, Some(0)).unwrap();
    }

    let stager = MailboxStager::new(
        rt,
        Some(Arc::clone(&store)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 1,
            enable_evict: false,
        },
    )
    .unwrap();
    let zero_tag = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Entries {
                slot_bytes: 4096,
                entry_ids: vec![empty_id, empty_id, empty_id, empty_id],
            }],
        })
        .unwrap();
    let mut zeros = vec![vec![0xFFu8; 4096]; 4];
    let zero_ptrs: Vec<usize> = zeros.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
    // SAFETY: `zero_ptrs` point to 4 disjoint live 4096-byte buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(
                zero_tag,
                &[0, 1, 2, 3],
                &[],
                &[],
                &[4096],
                &[zero_ptrs],
                &[],
            )
            .unwrap();
    }
    assert!(zeros.iter().all(|b| b.iter().all(|&x| x == 0)));

    // 2. Partial tail segment [4096..5120) inside a mapped 8 KiB ChunkArena span streams
    //    zero-copy UVA (needs 0 bounce slots -> succeeds with `max_bounce_entries == 1` even when
    //    fetching 2 segments in one doorbell!), with trailing [1024..4096) guaranteed zero.
    let seg_tag = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Spans {
                slot_bytes: 4096,
                entry_spans: vec![
                    vec![EntrySpan {
                        entry_id: tail_id,
                        source_offset: 0,
                        destination_offset: 0,
                        size_bytes: 4096,
                    }],
                    vec![EntrySpan {
                        entry_id: tail_id,
                        source_offset: 4096,
                        destination_offset: 0,
                        size_bytes: 1024,
                    }],
                ],
            }],
        })
        .unwrap();
    let hits_before = store.stats().pinned_hits;
    let mut seg0 = vec![0xAAu8; 4096];
    let mut seg1 = vec![0xAAu8; 4096];
    // SAFETY: `seg0` and `seg1` are disjoint live 4096-byte buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(
                seg_tag,
                &[0, 1],
                &[],
                &[],
                &[4096],
                &[vec![seg0.as_mut_ptr() as usize, seg1.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(seg0, payload[..4096]);
    assert_eq!(&seg1[..1024], &payload[4096..]);
    assert!(seg1[1024..].iter().all(|&x| x == 0));
    assert_eq!(store.stats().pinned_hits, hits_before + 1);
    stager.close().unwrap();
}

#[test]
fn mailbox_weight_slabs_validates_zero_length_spans_and_uva_boundaries() {
    let (rt, store) = make_store(16 * 1024, 0);
    // Warm and free a dirty 8 KiB span so `tail_id` (5120 B) recycles it with stale 0xFF bytes.
    let dirty8k = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xFFu8; 8192])))
        .unwrap();
    let mut tmp8k = vec![0u8; 8192];
    // SAFETY: `tmp8k` is a live writable 8192-byte buffer.
    unsafe {
        let tk = store
            .transfer_batch_to_gpu(
                &[dirty8k],
                &[tmp8k.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
            )
            .unwrap();
        store.synchronize_ticket(tk, Some(0)).unwrap();
    }
    store.unregister_entry(dirty8k).unwrap();

    let mut payload = vec![0x3Cu8; 5120];
    payload[4096..].fill(0x7Du8);
    let tail_id = store
        .register_entry(EntryBacking::Memory(Arc::new(payload.clone())))
        .unwrap();
    let neighbor_id = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xEEu8; 4096])))
        .unwrap();
    let mut warm_tail = vec![0u8; 5120];
    let mut warm_neighbor = vec![0u8; 4096];
    // SAFETY: `warm_tail` and `warm_neighbor` are live writable buffers matching their entries.
    unsafe {
        let tk = store
            .transfer_batch_to_gpu(
                &[tail_id, neighbor_id],
                &[
                    warm_tail.as_mut_ptr() as usize,
                    warm_neighbor.as_mut_ptr() as usize,
                ],
                StreamHandle(1),
                Some(0),
            )
            .unwrap();
        store.synchronize_ticket(tk, Some(0)).unwrap();
    }

    let stager = MailboxStager::new(
        rt,
        Some(Arc::clone(&store)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 2,
            enable_evict: false,
        },
    )
    .unwrap();
    let span = |entry_id, source_offset, destination_offset, size_bytes| EntrySpan {
        entry_id,
        source_offset,
        destination_offset,
        size_bytes,
    };

    // 1. Zero-length spans must still validate entry_id, source_offset, and destination_offset.
    for invalid in [
        span(EntryId(999_999), 0, 0, 0),
        span(tail_id, 5121, 0, 0),
        span(tail_id, 0, 4097, 0),
    ] {
        assert!(
            stager
                .register_target(MailboxTargetSpec::WeightSlabs {
                    slabs: vec![WeightSlabSpec::Spans {
                        slot_bytes: 4096,
                        entry_spans: vec![vec![invalid]],
                    }],
                })
                .is_err(),
            "invalid zero-length span {invalid:?} must fail registration"
        );
    }

    // 2. Valid zero-length spans + UVA over-read / stale-byte boundaries:
    //    - item 0: valid zero-length span alongside a recycled 8 KiB tail [4096..5120) -> zero-copy
    //    - item 1: non-tail prefix [0..1024) of 5120 B entry -> must NOT zero-copy or leak [1024..4096)
    //    - item 2: offset-shifted tail [4112..5120) where 4112 + 4096 = 8208 > 8192 -> must NOT
    //      over-read into adjacent `neighbor_id` (0xEE)
    let tag = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Spans {
                slot_bytes: 4096,
                entry_spans: vec![
                    vec![span(tail_id, 0, 0, 0), span(tail_id, 4096, 0, 1024)],
                    vec![span(tail_id, 0, 0, 1024)],
                    vec![span(tail_id, 4112, 0, 1008)],
                ],
            }],
        })
        .unwrap();
    let mut dsts = vec![vec![0xAAu8; 4096]; 3];
    let ptrs: Vec<usize> = dsts.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
    // SAFETY: `ptrs` point to 3 disjoint live writable 4096-byte buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(tag, &[0, 1, 2], &[], &[], &[4096], &[ptrs], &[])
            .unwrap();
    }
    assert_eq!(&dsts[0][..1024], &payload[4096..]);
    assert!(dsts[0][1024..].iter().all(|&b| b == 0));
    assert_eq!(&dsts[1][..1024], &payload[..1024]);
    assert!(dsts[1][1024..].iter().all(|&b| b == 0));
    assert_eq!(&dsts[2][..1008], &payload[4112..]);
    assert!(dsts[2][1008..].iter().all(|&b| b == 0));
    stager.close().unwrap();
}

#[test]
fn mailbox_weight_slabs_unregister_after_register_releases_sibling_leases() {
    let (rt, store) = make_store(16 * 1024, 0);
    let span = |entry_id, source_offset, destination_offset, size_bytes| EntrySpan {
        entry_id,
        source_offset,
        destination_offset,
        size_bytes,
    };

    // Unregister-after-register on both fast-path single-span and multi-span bounce paths
    // must NACK cleanly and release any sibling `EntryReadLease`s acquired earlier in the batch.
    for multi_span in [false, true] {
        let keep_id = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 4096])))
            .unwrap();
        let drop_id = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 4096])))
            .unwrap();
        let mut w0 = vec![0u8; 4096];
        let mut w1 = vec![0u8; 4096];
        // SAFETY: `w0` and `w1` are live writable 4096-byte buffers.
        unsafe {
            let tk = store
                .transfer_batch_to_gpu(
                    &[keep_id, drop_id],
                    &[w0.as_mut_ptr() as usize, w1.as_mut_ptr() as usize],
                    StreamHandle(1),
                    Some(0),
                )
                .unwrap();
            store.synchronize_ticket(tk, Some(0)).unwrap();
        }
        let s = MailboxStager::new(
            rt.clone(),
            Some(Arc::clone(&store)),
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_entries: 16,
                max_slabs: 1,
                max_slab_bytes: vec![4096],
                max_bounce_entries: 2,
                enable_evict: false,
            },
        )
        .unwrap();
        let entry_spans = if multi_span {
            vec![
                vec![span(keep_id, 0, 0, 4096)],
                vec![span(keep_id, 0, 0, 2048), span(drop_id, 0, 2048, 2048)],
            ]
        } else {
            vec![
                vec![span(keep_id, 0, 0, 4096)],
                vec![span(drop_id, 0, 0, 4096)],
            ]
        };
        let t = s
            .register_target(MailboxTargetSpec::WeightSlabs {
                slabs: vec![WeightSlabSpec::Spans {
                    slot_bytes: 4096,
                    entry_spans,
                }],
            })
            .unwrap();
        store.unregister_entry(drop_id).unwrap();
        let mut out0 = vec![0u8; 4096];
        let mut out1 = vec![0u8; 4096];
        // SAFETY: `out0` and `out1` are disjoint live writable 4096-byte buffers.
        let res = unsafe {
            s.simulate_gpu_exchange(
                t,
                &[0, 1],
                &[],
                &[],
                &[4096],
                &[vec![out0.as_mut_ptr() as usize, out1.as_mut_ptr() as usize]],
                &[],
            )
        };
        assert!(res.is_err());
        assert!(s.validate_status().is_err());
        // Sibling `keep_id` read lease must already be released before `s.close()` so
        // `unregister_entry(keep_id)` completes immediately without blocking.
        store.unregister_entry(keep_id).unwrap();
        s.close().unwrap();
    }
}

#[cfg(not(miri))]
struct RowTableFixture {
    _dir: tempfile::TempDir,
    row_store: Arc<crate::row_store::RowStore>,
    t0_f0: Vec<u8>,
    t0_f1: Vec<u8>,
    t1_f0: Vec<u8>,
    t1_f1: Vec<u8>,
}

#[cfg(not(miri))]
fn make_row_table_fixture() -> RowTableFixture {
    use crate::row_store::{RowStore, RowStoreConfig};
    use crate::safetensors::SafetensorsIndex;

    let dir = tempfile::tempdir().unwrap();
    let ckpt = dir.path().join("row_tables.safetensors");
    // Two tables, each with 2 fields: field 0 = 20B (32B aligned stride), field 1 = 8B (16B
    // aligned stride), 8 rows each.
    let (f0_rb, f1_rb, num_rows) = (20usize, 8usize, 8usize);
    let t0_f0: Vec<u8> = (0..num_rows * f0_rb)
        .map(|i| ((i * 3 + 1) & 0xFF) as u8)
        .collect();
    let t0_f1: Vec<u8> = (0..num_rows * f1_rb)
        .map(|i| ((i * 7 + 2) & 0xFF) as u8)
        .collect();
    let t1_f0: Vec<u8> = (0..num_rows * f0_rb)
        .map(|i| ((i * 5 + 9) & 0xFF) as u8)
        .collect();
    let t1_f1: Vec<u8> = (0..num_rows * f1_rb)
        .map(|i| ((i * 11 + 4) & 0xFF) as u8)
        .collect();

    let tensors: [(&str, &[usize], &[u8]); 4] = [
        ("t0_f0", &[num_rows, f0_rb], &t0_f0),
        ("t0_f1", &[num_rows, f1_rb], &t0_f1),
        ("t1_f0", &[num_rows, f0_rb], &t1_f0),
        ("t1_f1", &[num_rows, f1_rb], &t1_f1),
    ];
    let mut entries = Vec::new();
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let end = offset + data.len();
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"U8\",\"shape\":[{},{}],\"data_offsets\":[{offset},{end}]}}",
            shape[0], shape[1]
        ));
        offset = end;
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut blob = Vec::with_capacity(8 + header.len() + offset);
    blob.extend_from_slice(&(header.len() as u64).to_le_bytes());
    blob.extend_from_slice(header.as_bytes());
    for (_, _, data) in tensors {
        blob.extend_from_slice(data);
    }
    std::fs::write(&ckpt, blob).unwrap();

    let idx = SafetensorsIndex::open(&ckpt, false).unwrap();
    let row_store = Arc::new(
        RowStore::new(
            vec![
                vec![
                    idx.get("t0_f0").unwrap().clone(),
                    idx.get("t0_f1").unwrap().clone(),
                ],
                vec![
                    idx.get("t1_f0").unwrap().clone(),
                    idx.get("t1_f1").unwrap().clone(),
                ],
            ],
            RowStoreConfig {
                direct_io: false,
                max_cache_bytes: 64 * 1024,
            },
        )
        .unwrap(),
    );
    RowTableFixture {
        _dir: dir,
        row_store,
        t0_f0,
        t0_f1,
        t1_f0,
        t1_f1,
    }
}

#[cfg(not(miri))]
fn make_row_table_stager(rt: &Arc<FakeGpuRuntime>, max_bounce_entries: usize) -> MailboxStager {
    MailboxStager::new(
        rt.clone(),
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 2,
            max_slab_bytes: vec![32, 16],
            max_bounce_entries,
            enable_evict: false,
        },
    )
    .unwrap()
}

#[cfg(not(miri))]
#[test]
fn mailbox_row_table_single_and_multi_table_gather_and_dedup() {
    let RowTableFixture {
        _dir,
        row_store,
        t0_f0,
        t0_f1,
        t1_f0,
        t1_f1,
    } = make_row_table_fixture();
    let (f0_rb, f1_rb) = (20usize, 8usize);
    let rt = Arc::new(FakeGpuRuntime::new());
    let stager = make_row_table_stager(&rt, 6);

    // 1. Tag deduplication across identical `(row_store, table_ids, field_row_bytes)`.
    let tag_single = stager
        .register_target(MailboxTargetSpec::RowTable {
            row_store: Arc::clone(&row_store),
            table_ids: vec![0],
            field_row_bytes: vec![f0_rb, f1_rb],
        })
        .unwrap();
    let tag_single_dup = stager
        .register_target(MailboxTargetSpec::RowTable {
            row_store: Arc::clone(&row_store),
            table_ids: vec![0],
            field_row_bytes: vec![f0_rb, f1_rb],
        })
        .unwrap();
    assert_eq!(tag_single, tag_single_dup);
    let tag_multi = stager
        .register_target(MailboxTargetSpec::RowTable {
            row_store: Arc::clone(&row_store),
            table_ids: vec![0, 1],
            field_row_bytes: vec![f0_rb, f1_rb],
        })
        .unwrap();
    assert_ne!(tag_single, tag_multi);

    // 2. Single-table gather with negative skip entries and 16B alignment tail zeroing.
    let mut s0_a = vec![0xAAu8; 32];
    let mut s0_b = vec![0xAAu8; 32];
    let mut s1_a = vec![0xBBu8; 16];
    let mut s1_b = vec![0xBBu8; 16];
    // SAFETY: All destination pointers reference disjoint live writable buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag_single,
                &[2, -1, 5],
                &[],
                &[],
                &[32, 16],
                &[
                    vec![s0_a.as_mut_ptr() as usize, 0, s0_b.as_mut_ptr() as usize],
                    vec![s1_a.as_mut_ptr() as usize, 0, s1_b.as_mut_ptr() as usize],
                ],
                &[],
            )
            .unwrap();
    }
    assert_eq!(&s0_a[..f0_rb], &t0_f0[2 * f0_rb..3 * f0_rb]);
    assert_eq!(&s0_a[f0_rb..], &[0u8; 12]);
    assert_eq!(&s0_b[..f0_rb], &t0_f0[5 * f0_rb..6 * f0_rb]);
    assert_eq!(&s0_b[f0_rb..], &[0u8; 12]);
    assert_eq!(&s1_a[..f1_rb], &t0_f1[2 * f1_rb..3 * f1_rb]);
    assert_eq!(&s1_a[f1_rb..], &[0u8; 8]);
    assert_eq!(&s1_b[..f1_rb], &t0_f1[5 * f1_rb..6 * f1_rb]);
    assert_eq!(&s1_b[f1_rb..], &[0u8; 8]);

    // 3. Multi-table fused batch `[1, 4, 1, 4]` and all-negative skip batch `[-1, -1, -1, -1]`.
    let mut m0: Vec<Vec<u8>> = (0..4).map(|_| vec![0xEEu8; 32]).collect();
    let mut m1: Vec<Vec<u8>> = (0..4).map(|_| vec![0xEEu8; 16]).collect();
    let m0_ptrs: Vec<usize> = m0.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
    let m1_ptrs: Vec<usize> = m1.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
    // SAFETY: `m0_ptrs` and `m1_ptrs` point to disjoint live writable buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag_multi,
                &[1, 4, 1, 4],
                &[],
                &[],
                &[32, 16],
                &[m0_ptrs, m1_ptrs],
                &[],
            )
            .unwrap();
    }
    assert_eq!(&m0[0][..f0_rb], &t0_f0[f0_rb..2 * f0_rb]);
    assert_eq!(&m0[1][..f0_rb], &t0_f0[4 * f0_rb..5 * f0_rb]);
    assert_eq!(&m0[2][..f0_rb], &t1_f0[f0_rb..2 * f0_rb]);
    assert_eq!(&m0[3][..f0_rb], &t1_f0[4 * f0_rb..5 * f0_rb]);
    assert_eq!(&m1[0][..f1_rb], &t0_f1[f1_rb..2 * f1_rb]);
    assert_eq!(&m1[1][..f1_rb], &t0_f1[4 * f1_rb..5 * f1_rb]);
    assert_eq!(&m1[2][..f1_rb], &t1_f1[f1_rb..2 * f1_rb]);
    assert_eq!(&m1[3][..f1_rb], &t1_f1[4 * f1_rb..5 * f1_rb]);

    // SAFETY: All entries are negative skips so zero pointers are dereferenced.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag_multi,
                &[-1, -1, -1, -1],
                &[],
                &[],
                &[32, 16],
                &[vec![0; 4], vec![0; 4]],
                &[],
            )
            .unwrap();
    }
    stager.close().unwrap();
    row_store.close();
}

#[cfg(not(miri))]
#[test]
fn mailbox_row_table_rejects_invalid_requests() {
    let RowTableFixture {
        _dir, row_store, ..
    } = make_row_table_fixture();
    let (f0_rb, f1_rb) = (20usize, 8usize);
    let rt = Arc::new(FakeGpuRuntime::new());

    // Multi-table batch error cases: each latches NACK error cleanly on its own stager.
    let bad_multi_cases: &[(&str, &[i32], usize)] = &[
        ("non-multiple length", &[0, 1, 2], 6),
        ("mixed negative skip", &[0, -1, 0, -1], 6),
        ("non-identical repeated IDs", &[0, 1, 0, 2], 6),
        ("num_active > max_bounce_entries", &[0, 1, 2, 0, 1, 2], 4),
    ];
    for &(label, fetch_ids, max_bounce) in bad_multi_cases {
        let bad_stager = make_row_table_stager(&rt, max_bounce);
        let tag = bad_stager
            .register_target(MailboxTargetSpec::RowTable {
                row_store: Arc::clone(&row_store),
                table_ids: vec![0, 1],
                field_row_bytes: vec![f0_rb, f1_rb],
            })
            .unwrap();
        let mut d0: Vec<Vec<u8>> = (0..fetch_ids.len()).map(|_| vec![0u8; 32]).collect();
        let mut d1: Vec<Vec<u8>> = (0..fetch_ids.len()).map(|_| vec![0u8; 16]).collect();
        let p0: Vec<usize> = d0.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
        let p1: Vec<usize> = d1.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
        // SAFETY: All pointers reference disjoint live writable buffers.
        let err = unsafe {
            bad_stager.simulate_gpu_exchange(tag, fetch_ids, &[], &[], &[32, 16], &[p0, p1], &[])
        };
        assert!(err.is_err(), "expected RowTable rejection for {label}");
        assert!(bad_stager.validate_status().is_err());
        bad_stager.close().unwrap();
    }

    // Reject non-empty `evict_entries` on `RowTable`.
    let evict_stager = make_row_table_stager(&rt, 4);
    let tag = evict_stager
        .register_target(MailboxTargetSpec::RowTable {
            row_store: Arc::clone(&row_store),
            table_ids: vec![0],
            field_row_bytes: vec![f0_rb, f1_rb],
        })
        .unwrap();
    let evict_buf = [0u8; 32];
    let evict_buf1 = [0u8; 16];
    // SAFETY: `evict_buf` and `evict_buf1` are live readable CPU buffers.
    let err = unsafe {
        evict_stager.simulate_gpu_exchange(
            tag,
            &[],
            &[0],
            &[],
            &[32, 16],
            &[],
            &[
                vec![evict_buf.as_ptr() as usize],
                vec![evict_buf1.as_ptr() as usize],
            ],
        )
    };
    assert!(err.is_err(), "RowTable must reject evict_entries");
    evict_stager.close().unwrap();
    row_store.close();
}
