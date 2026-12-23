use super::*;
use crate::gpu_ffi::StreamHandle;
use crate::host_store::EntryBacking;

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
        Arc::clone(&store),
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
        .register_target(MailboxTargetSpec::IndexedEntries {
            slab_entry_ids: vec![vec![id0, id1]],
            slab_slot_bytes: vec![4096],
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
                [0; 4],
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
                [0; 4],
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
                num_io_buffers: 2,
                io_buffer_bytes: 16 * 1024,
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
        Arc::clone(&store2),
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
        .register_target(MailboxTargetSpec::IndexedEntries {
            slab_entry_ids: vec![vec![id2]],
            slab_slot_bytes: vec![4096],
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
                [0; 4],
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
fn mailbox_exclusive_state_promoted_mask_and_1x_swap_ordering() {
    let (rt, store) = make_store(8192, 0);
    rt.set_fail_register_mapped_host(true);

    let state_map = Arc::new(HostStateMap::new(Arc::clone(&store), 8, 4096).unwrap());
    state_map.set_pinned_reservation(2);
    let v0 = vec![0x10u8; 4096];
    let v1 = vec![0x20u8; 4096];
    let v2 = vec![0x30u8; 4096];
    state_map.put_bytes(0, &v0, false).unwrap();
    state_map.put_bytes(1, &v1, false).unwrap();
    assert_eq!(state_map.ram_bytes(), 8192);
    assert_eq!(store.stats().num_state_entries, 2);

    let stager = MailboxStager::new(
        Arc::clone(&store),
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
                [0, 0, 0, 0],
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
                [1, 0, 0, 0],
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
    assert_eq!(store.stats().num_state_entries, 0);
    assert_eq!(store.stats().state_used_bytes, 0);
}

#[test]
fn mailbox_exclusive_state_direct_mapped_d2h_and_chunked_batch() {
    let (_rt, store) = make_store(64 * 1024, 0);
    let state_map = Arc::new(HostStateMap::new(Arc::clone(&store), 8, 4096).unwrap());
    state_map.set_pinned_reservation(4);
    let stager = MailboxStager::new(
        Arc::clone(&store),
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
                [0; 4],
                &[4096],
                &[],
                &[vec![v3.as_ptr() as usize]],
            )
            .unwrap();
    }
    assert_eq!(state_map.num_entries(), 1);
    assert_eq!(store.stats().num_pinned_entries, 1);

    let mut dst = vec![0u8; 4096];
    // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                state_tag,
                &[3],
                &[],
                [1, 0, 0, 0],
                &[4096],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(dst, v3);
    assert_eq!(state_map.num_entries(), 0);
    assert_eq!(store.stats().pinned_hits, 1);

    let big = vec![0x5Au8; 6000];
    let big_id = store
        .register_entry(EntryBacking::Memory(Arc::new(big.clone())))
        .unwrap();
    let batch_tag = stager
        .register_target(MailboxTargetSpec::SegmentedBatch {
            segment_bytes: 4096,
            segments: vec![(big_id, 0, 4096), (big_id, 4096, 1904)],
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
                [0; 4],
                &[4096],
                &[vec![c0.as_mut_ptr() as usize, c1.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(c0, big[..4096]);
    assert_eq!(&c1[..1904], &big[4096..]);
    assert!(c1[1904..].iter().all(|&b| b == 0));

    stager.close().unwrap();
}

#[test]
fn mailbox_nack_error_does_not_hang_and_latches() {
    let (_rt, store) = make_store(64 * 1024, 0);
    let stager = MailboxStager::new(
        Arc::clone(&store),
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
            [0; 4],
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
            [0; 4],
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
    let (_rt, store) = make_store(32 * 1024, 0);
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
        Arc::clone(&store),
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
        .register_target(MailboxTargetSpec::SegmentedBatch {
            segment_bytes: 4096,
            segments: (0..4).map(|c| (big_id, c * 4096, 4096)).collect(),
        })
        .unwrap();
    let mut out = vec![0u8; 4 * 4096];
    let ptrs: Vec<usize> = (0..4)
        .map(|c| out.as_mut_ptr() as usize + c * 4096)
        .collect();
    // SAFETY: `ptrs` point into disjoint 4096-byte chunks of `out`.
    unsafe {
        stager
            .simulate_gpu_exchange(tag, &[0, 1, 2, 3], &[], [0; 4], &[4096], &[ptrs], &[])
            .unwrap();
    }
    assert_eq!(out, big);
    assert_eq!(store.stats().pinned_hits, hits_before + 1);

    // 2. Recycled 4 KiB mapped span reused for a 1024-byte weight must zero-fill [1024..4096).
    let (_rt2, store2) = make_store(4096, 0);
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
        Arc::clone(&store2),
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
        .register_target(MailboxTargetSpec::IndexedEntries {
            slab_entry_ids: vec![vec![small]],
            slab_slot_bytes: vec![4096],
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
                [0; 4],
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
