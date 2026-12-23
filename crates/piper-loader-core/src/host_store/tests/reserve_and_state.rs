use super::*;

#[test]
fn reserve_pinned_grows_bounded_slabs_respects_min_chunk_and_handles_failure_and_reclaim() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 4 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            num_io_buffers: 1,
            io_buffer_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![1u8; SZ])))
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![2u8; SZ])))
        .unwrap();
    let w_big = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![3u8; 3 * SZ])))
        .unwrap();

    // Small target grows only up to unique weights' bytes (deduping repeated IDs).
    store.reserve_pinned_for(&[w1, w1, w2]);
    assert_eq!(store.stats().pinned_reserved_bytes, 2 * SZ);
    assert_eq!(gpu.stats().registered_regions, 2);

    // clear_idle() reclaims empty pre-reserved slabs cleanly.
    store.clear_idle().unwrap();
    assert_eq!(store.stats().pinned_reserved_bytes, 0);
    assert_eq!(gpu.stats().registered_regions, 0);

    // Oversized weight allocates a single contiguous slab large enough to hold it.
    store.reserve_pinned_for(&[w_big]);
    assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);
    assert_eq!(gpu.stats().registered_regions, 1);
    store.clear_idle().unwrap();
    assert_eq!(gpu.stats().registered_regions, 0);

    // Best-effort under register_host failure: stops cleanly with 0 leaked regions.
    gpu.set_fail_host_register(true);
    store.reserve_pinned_for(&[w1, w2, w_big]);
    assert_eq!(store.stats().pinned_reserved_bytes, 0);
    assert_eq!(gpu.stats().registered_regions, 0);
    gpu.set_fail_host_register(false);

    // Many weights clamp safely to max_pinned_bytes without overflow or exceeding budget.
    let extra: Vec<EntryId> = (0..6u8)
        .map(|i| {
            store
                .register_entry(EntryBacking::Memory(Arc::new(vec![i + 10; SZ])))
                .unwrap()
        })
        .collect();
    store.reserve_pinned_for(&extra);
    assert_eq!(store.stats().pinned_reserved_bytes, 4 * SZ);
}

#[test]
fn reserve_pinned_accounts_for_active_models_avoids_tail_slivers_and_handles_oversized() {
    const SZ: usize = 4096;
    let s = StreamHandle(1);

    // 1. Multi-GPU / co-resident active model: Model B must grow on top of active Model A's slabs.
    {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 4 * SZ,
                max_pageable_bytes: 0,
                chunk_bytes: 2 * SZ,
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
                direct_io: false,
            },
        )
        .unwrap();
        let a0 = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x10; SZ])))
            .unwrap();
        let a1 = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x11; SZ])))
            .unwrap();
        let b0 = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x20; SZ])))
            .unwrap();
        let b1 = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x21; SZ])))
            .unwrap();

        let mut dst = vec![0u8; SZ];
        transfer_into(&store, a0, &mut dst, s, None).unwrap();
        transfer_into(&store, a1, &mut dst, s, None).unwrap();
        assert_eq!(store.stats().pinned_reserved_bytes, 2 * SZ);

        // Model A is active (freq=1); Model B reserving 2*SZ must grow to 4*SZ!
        store.reserve_pinned_for(&[b0, b1]);
        assert_eq!(store.stats().pinned_reserved_bytes, 4 * SZ);

        // Both B weights now admit via Host-Node callback without touching active A.
        let mut buf = vec![0u8; 2 * SZ];
        store
            .read_cpu_ranges(
                &mut buf,
                &[
                    CpuReadRange {
                        id: b0,
                        source_offset: 0,
                        destination_offset: 0,
                        size_bytes: SZ,
                    },
                    CpuReadRange {
                        id: b1,
                        source_offset: 0,
                        destination_offset: SZ,
                        size_bytes: SZ,
                    },
                ],
            )
            .unwrap();
        assert_eq!(store.stats().num_pinned_entries, 4);
    }

    // 2. Tail-sliver prevention: two 2*SZ weights with chunk_bytes=3*SZ must NOT create an
    //    unusable 1*SZ tail slab; both weights must fit into pre-reserved slabs via Host Node!
    {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 8 * SZ,
                max_pageable_bytes: 0,
                chunk_bytes: 3 * SZ,
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
                direct_io: false,
            },
        )
        .unwrap();
        let w0 = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0xA1; 2 * SZ])))
            .unwrap();
        let w1 = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0xA2; 2 * SZ])))
            .unwrap();
        store.reserve_pinned_for(&[w0, w1]);
        let mut buf = vec![0u8; 4 * SZ];
        store
            .read_cpu_ranges(
                &mut buf,
                &[
                    CpuReadRange {
                        id: w0,
                        source_offset: 0,
                        destination_offset: 0,
                        size_bytes: 2 * SZ,
                    },
                    CpuReadRange {
                        id: w1,
                        source_offset: 0,
                        destination_offset: 2 * SZ,
                        size_bytes: 2 * SZ,
                    },
                ],
            )
            .unwrap();
        assert_eq!(store.stats().num_pinned_entries, 2);
    }

    // 3. Oversized weight after smaller slabs: three SZ slabs already exist (3*SZ reserved),
    //    then a 3*SZ weight reserves -> must still allocate a contiguous 3*SZ slab!
    {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 8 * SZ,
                max_pageable_bytes: 0,
                chunk_bytes: SZ,
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
                direct_io: false,
            },
        )
        .unwrap();
        let smalls: Vec<EntryId> = (0..3u8)
            .map(|i| {
                store
                    .register_entry(EntryBacking::Memory(Arc::new(vec![i + 1; SZ])))
                    .unwrap()
            })
            .collect();
        store.reserve_pinned_for(&smalls);
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);

        let w_big = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0xEE; 3 * SZ])))
            .unwrap();
        store.reserve_pinned_for(&[w_big]);
        let mut buf = vec![0u8; 3 * SZ];
        store
            .read_cpu_ranges(
                &mut buf,
                &[CpuReadRange {
                    id: w_big,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: 3 * SZ,
                }],
            )
            .unwrap();
        assert_eq!(store.stats().num_pinned_entries, 1);
    }
}

#[test]
fn reserve_pinned_fragmented_slab_and_zero_budget_decay_bypass() {
    const SZ: usize = 4096;
    let s = StreamHandle(1);

    // 1. Fragmented slab: [cold 4K, active 4K, cold 4K, active 4K] has 8K total unlocked bytes
    //    but no contiguous 8K run -> reserving an 8K weight must grow a fresh 8K slab!
    {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 8 * SZ,
                max_pageable_bytes: 0,
                chunk_bytes: 4 * SZ,
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
                direct_io: false,
            },
        )
        .unwrap();
        let mk = |b: u8, len: usize| {
            store
                .register_entry(EntryBacking::Memory(Arc::new(vec![b; len])))
                .unwrap()
        };
        let (c0, a1, c2, a3) = (mk(1, SZ), mk(2, SZ), mk(3, SZ), mk(4, SZ));
        let mut one = vec![0u8; SZ];
        for &w in &[c0, a1, c2, a3] {
            transfer_into(&store, w, &mut one, s, None).unwrap();
        }
        store.cool_entries(&[c0, c2]);
        assert_eq!(store.stats().pinned_reserved_bytes, 4 * SZ);

        let w8 = mk(0x77, 2 * SZ);
        store.reserve_pinned_for(&[w8]);
        assert_eq!(store.stats().pinned_reserved_bytes, 6 * SZ);

        let mut buf = vec![0u8; 2 * SZ];
        store
            .read_cpu_ranges(
                &mut buf,
                &[CpuReadRange {
                    id: w8,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: 2 * SZ,
                }],
            )
            .unwrap();
        assert_eq!(store.stats().num_pinned_entries, 5);
    }

    // 5. Disabled RAM budgets (0, 0) bypass frequency maintenance cleanly without decaying/scanning.
    {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 0,
                max_pageable_bytes: 0,
                chunk_bytes: SZ,
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
                direct_io: false,
            },
        )
        .unwrap();
        let w = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x5A; SZ])))
            .unwrap();
        let mut dst = vec![0u8; SZ];
        transfer_into(&store, w, &mut dst, s, None).unwrap();
        assert_eq!(dst, vec![0x5A; SZ]);
        assert_eq!(store.cache.lock().record_access(w, SZ), 0);
    }
}

#[test]
fn reserve_pinned_reclaims_unusable_empty_slabs() {
    const SZ: usize = 4096;
    let make_store = || {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 3 * SZ,
                max_pageable_bytes: 0,
                chunk_bytes: SZ,
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
                direct_io: false,
            },
        )
        .unwrap();
        (gpu, store)
    };
    let mk = |store: &HostStore, b: u8, len: usize| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; len])))
            .unwrap()
    };

    // 1. Codex reproducer: 12 KiB budget full of three empty 4 KiB slabs -> reserving a 12 KiB
    //    weight trims the unusable empty slabs, unregisters them, allocates one 12 KiB slab,
    //    and lets a zero-GPU-API Host-Node read cache the 12 KiB weight.
    {
        let (gpu, store) = make_store();
        let smalls = [mk(&store, 1, SZ), mk(&store, 2, SZ), mk(&store, 3, SZ)];
        let big = mk(&store, 0xAB, 3 * SZ);

        store.reserve_pinned_for(&smalls);
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);
        assert_eq!(gpu.stats().host_register_calls, 3);
        assert_eq!(gpu.stats().host_unregister_calls, 0);

        store.reserve_pinned_for(&[big]);
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);
        assert_eq!(gpu.stats().host_unregister_calls, 3);
        assert_eq!(gpu.stats().host_register_calls, 4);

        let regs_before = gpu.stats().host_register_calls;
        let mut buf = vec![0u8; 3 * SZ];
        store
            .read_cpu_ranges(
                &mut buf,
                &[CpuReadRange {
                    id: big,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: 3 * SZ,
                }],
            )
            .unwrap();
        assert_eq!(buf, vec![0xAB; 3 * SZ]);
        assert_eq!(gpu.stats().host_register_calls, regs_before);
        assert_eq!(store.stats().num_pinned_entries, 1);
    }

    // 2. Partial-empty budget (0 < avail_aligned < need): two empty 4 KiB slabs + 4 KiB free
    //    headroom -> reserving `[12K, 4K]` directly replaces the empty slabs with one 12 KiB
    //    slab (zero intermediate 4K churn) and terminates without ping-ponging on the extra 4K.
    {
        let (gpu, store) = make_store();
        let smalls = [mk(&store, 1, SZ), mk(&store, 2, SZ)];
        let big = mk(&store, 0xCD, 3 * SZ);
        let extra = mk(&store, 0x88, SZ);

        store.reserve_pinned_for(&smalls);
        assert_eq!(store.stats().pinned_reserved_bytes, 2 * SZ);

        store.reserve_pinned_for(&[big, extra]);
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);
        assert_eq!(gpu.stats().host_unregister_calls, 2);
        assert_eq!(gpu.stats().host_register_calls, 3);
    }
}

#[test]
fn reserve_pinned_reclaims_cooled_slabs_respecting_active_and_inflight() {
    const SZ: usize = 4096;
    let s = StreamHandle(1);
    let make_store = |max_pageable_bytes: usize| {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 3 * SZ,
                max_pageable_bytes,
                chunk_bytes: SZ,
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
                direct_io: false,
            },
        )
        .unwrap();
        (gpu, store)
    };
    let mk = |store: &HostStore, b: u8, len: usize| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; len])))
            .unwrap()
    };

    // 1. Model switch (load A -> run A -> unload/cool A -> reserve B with larger weight):
    //    fully-cooled undersized slabs are demoted to pageable (preserving Model A in L2 RAM!)
    //    and replaced with a single 12 KiB pinned slab for Model B.
    {
        let (gpu, store) = make_store(3 * SZ);
        let model_a = [
            mk(&store, 0x11, SZ),
            mk(&store, 0x22, SZ),
            mk(&store, 0x33, SZ),
        ];
        let model_b = mk(&store, 0xEF, 3 * SZ);
        let mut one = vec![0u8; SZ];
        for &w in &model_a {
            transfer_into(&store, w, &mut one, s, None).unwrap();
        }
        assert_eq!(store.stats().num_pinned_entries, 3);
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);

        // Unload Model A (cool without explicit synchronize_ticket) and reserve Model B.
        store.cool_entries(&model_a);
        store.reserve_pinned_for(&[model_b]);
        let st = store.stats();
        assert_eq!(st.pinned_reserved_bytes, 3 * SZ);
        assert_eq!(st.num_pinned_entries, 0);
        assert_eq!(st.num_pageable_entries, 3);
        assert_eq!(st.demotions, 3);
        assert_eq!(gpu.stats().host_unregister_calls, 3);

        let mut buf = vec![0u8; 3 * SZ];
        store
            .read_cpu_ranges(
                &mut buf,
                &[CpuReadRange {
                    id: model_b,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: 3 * SZ,
                }],
            )
            .unwrap();
        assert_eq!(buf, vec![0xEF; 3 * SZ]);
        assert_eq!(store.stats().num_pinned_entries, 1);
    }

    // 2. Active-slab protection: when an active slab blocks fitting `big` even after trimming
    //    empty slabs, do NOT pointlessly trim empty slabs or disturb the active model.
    {
        let (gpu, store) = make_store(0);
        let active = mk(&store, 0x55, SZ);
        let unused = [mk(&store, 1, SZ), mk(&store, 2, SZ)];
        let big = mk(&store, 0x99, 3 * SZ);
        let mut one = vec![0u8; SZ];
        transfer_into(&store, active, &mut one, s, None).unwrap();
        store.reserve_pinned_for(&unused);
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);

        store.reserve_pinned_for(&[big]);
        assert_eq!(gpu.stats().host_unregister_calls, 0);
        assert_eq!(store.stats().num_pinned_entries, 1);
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);
    }

    // 3. DMA safety: a cooled undersized slab with an in-flight ticket is never evicted or
    //    unregistered until its ticket completes, then reclaims cleanly after sync.
    {
        let (gpu, store) = make_store(0);
        let a = mk(&store, 0x11, SZ);
        let unused = [mk(&store, 1, SZ), mk(&store, 2, SZ)];
        let big = mk(&store, 0xCC, 3 * SZ);
        let mut one = vec![0u8; SZ];
        gpu.set_auto_ready(false);
        let t = transfer_into(&store, a, &mut one, s, None).unwrap();
        store.reserve_pinned_for(&unused);
        store.cool_entries(&[a]);

        store.reserve_pinned_for(&[big]);
        assert_eq!(gpu.stats().host_unregister_calls, 0);
        assert_eq!(store.stats().num_pinned_entries, 1);

        store.synchronize_ticket(t, None).unwrap();
        store.reserve_pinned_for(&[big]);
        assert_eq!(gpu.stats().host_unregister_calls, 3);
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);
        assert_eq!(store.stats().num_pinned_entries, 0);
    }
}

#[test]
fn mutable_state_never_dropped_and_demotes_when_cooled_under_weight_pressure() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = Arc::new(
        HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 8192,
                max_pageable_bytes: 8192,
                chunk_bytes: 4096,
                num_io_buffers: 2,
                io_buffer_bytes: 4096,
                direct_io: false,
            },
        )
        .unwrap(),
    );

    // Direct registration of EntryBacking::State is rejected; state entries are owned by HostStateMap.
    assert!(
        store
            .register_entry(EntryBacking::State { nbytes: 4096 })
            .is_err()
    );

    let state_map = HostStateMap::new(Arc::clone(&store), 2, 4096).unwrap();
    let s1_data = vec![0xA1u8; 4096];
    let s2_data = vec![0xB2u8; 4096];
    state_map.put_bytes(0, &s1_data, false).unwrap();
    state_map.put_bytes(1, &s2_data, false).unwrap();
    assert_eq!(store.stats().num_state_entries, 2);
    assert_eq!(store.stats().state_used_bytes, 8192);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // Cool state entries (simulating `StateCache.unload(preserve=True)`) and stream active
    // diffusion weights -> state demotes pinned -> pageable with zero data loss!
    state_map.cool_all();
    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 4096])))
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 4096])))
        .unwrap();
    let w3 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x33u8; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    transfer_into(&store, w1, &mut dst, StreamHandle(1), None).unwrap();
    transfer_into(&store, w2, &mut dst, StreamHandle(1), None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().num_pageable_entries, 2);
    assert_eq!(store.stats().num_state_entries, 2);
    assert_eq!(store.stats().demotions, 2);

    // Streaming a 3rd hot weight MUST NOT drop state from pageable!
    for _ in 0..4 {
        transfer_into(&store, w3, &mut dst, StreamHandle(1), None).unwrap();
    }
    assert_eq!(store.stats().num_state_entries, 2);

    // `clear_idle()` and `set_budgets(0, 0)` MUST NEVER drop live state!
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_state_entries, 2);
    assert_eq!(store.stats().state_used_bytes, 8192);

    store.set_budgets(0, 0).unwrap();
    assert_eq!(store.stats().num_state_entries, 2);

    let mut out1 = vec![0u8; 4096];
    let mut out2 = vec![0u8; 4096];
    assert!(state_map.read_bytes_into(0, &mut out1).unwrap());
    assert!(state_map.read_bytes_into(1, &mut out2).unwrap());
    assert_eq!(out1, s1_data);
    assert_eq!(out2, s2_data);

    // Overwrite in place and delete cleanly.
    let s1_new = vec![0xF9u8; 4096];
    state_map.put_bytes(0, &s1_new, false).unwrap();
    assert!(state_map.read_bytes_into(0, &mut out1).unwrap());
    assert_eq!(out1, s1_new);
    state_map.delete(&[0, 1]);
    assert_eq!(store.stats().num_state_entries, 0);
    assert_eq!(store.stats().state_used_bytes, 0);
}

#[test]
fn mutable_state_linux_zero_pageable_evicts_hot_weights_and_errors_at_capacity() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = Arc::new(
        HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 8192,
                max_pageable_bytes: 0, // Linux default!
                chunk_bytes: 4096,
                num_io_buffers: 2,
                io_buffer_bytes: 4096,
                direct_io: false,
            },
        )
        .unwrap(),
    );

    // Fill pinned RAM with hot weights (freq = 7).
    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 4096])))
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    for _ in 0..8 {
        transfer_into(&store, w1, &mut dst, StreamHandle(1), None).unwrap();
        transfer_into(&store, w2, &mut dst, StreamHandle(1), None).unwrap();
    }
    assert_eq!(store.stats().num_pinned_entries, 2);

    // Mandatory state insertion (Pass 2) displaces even hot discardable weights!
    let state_map = HostStateMap::new(Arc::clone(&store), 3, 4096).unwrap();
    state_map.put_bytes(0, &vec![0xA0u8; 4096], false).unwrap();
    state_map.put_bytes(1, &vec![0xB0u8; 4096], true).unwrap();
    assert_eq!(store.stats().num_state_entries, 2);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // Now total RAM is 100% live state: a 3rd state entry returns LoaderError::Capacity
    // while leaving entries 0 and 1 intact!
    let err = state_map
        .put_bytes(2, &vec![0xC0u8; 4096], false)
        .unwrap_err();
    assert!(matches!(err, LoaderError::Capacity(_)));

    // Weights and `reserve_pinned_for` MUST NOT drop cooled state when max_pageable_bytes == 0!
    state_map.cool_all();
    let big = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x99u8; 8192])))
        .unwrap();
    store.reserve_pinned_for(&[big]);
    transfer_into(&store, w1, &mut dst, StreamHandle(1), None).unwrap();
    assert_eq!(store.stats().num_state_entries, 2);
    let mut check = vec![0u8; 4096];
    assert!(state_map.read_bytes_into(0, &mut check).unwrap());
    assert_eq!(check, vec![0xA0u8; 4096]);
    assert!(state_map.read_bytes_into(1, &mut check).unwrap());
    assert_eq!(check, vec![0xB0u8; 4096]);
}

#[test]
fn reserve_pinned_with_cooled_live_state_and_mixed_weights_does_not_livelock() {
    const SZ: usize = 4096;
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = Arc::new(
            HostStore::new(
                gpu,
                HostStoreConfig {
                    max_pinned_bytes: 4 * SZ,
                    max_pageable_bytes: SZ,
                    chunk_bytes: SZ,
                    num_io_buffers: 1,
                    io_buffer_bytes: SZ,
                    direct_io: false,
                },
            )
            .unwrap(),
        );
        let state_map = HostStateMap::new(Arc::clone(&store), 3, SZ).unwrap();
        state_map.put_bytes(0, &vec![0x11; SZ], true).unwrap();
        state_map.put_bytes(1, &vec![0x22; SZ], true).unwrap();
        state_map.put_bytes(2, &vec![0x33; SZ], true).unwrap();
        let w_big = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0xAA; 3 * SZ])))
            .unwrap();
        let w_small = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0xBB; SZ])))
            .unwrap();

        store.reserve_pinned_for(&[w_big, w_small]);

        let mut buf = vec![0u8; SZ];
        for (idx, byte) in [(0, 0x11), (1, 0x22), (2, 0x33)] {
            assert!(state_map.read_bytes_into(idx, &mut buf).unwrap());
            assert_eq!(buf, vec![byte; SZ]);
        }
        let _ = tx.send(());
    });
    assert!(
        rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok(),
        "reserve_pinned_for livelocked with cooled live state and mixed weight sizes"
    );
    handle.join().unwrap();
}

#[test]
fn reserve_pinned_does_not_thrash_smaller_slab_when_target_still_cannot_fit() {
    const K: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 6 * K, // 24 KiB
            max_pageable_bytes: 0,
            chunk_bytes: 3 * K, // 12 KiB
            num_io_buffers: 1,
            io_buffer_bytes: K,
            direct_io: false,
        },
    )
    .unwrap();
    // Chunk 0 (12 KiB): cooled discardable weight; Chunk 1 (12 KiB): active weight.
    let w_cool = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11; 3 * K])))
        .unwrap();
    let w_active = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22; 3 * K])))
        .unwrap();
    let mut dst12 = vec![0u8; 3 * K];
    transfer_into(&store, w_cool, &mut dst12, StreamHandle(1), None).unwrap();
    transfer_into(&store, w_active, &mut dst12, StreamHandle(1), None).unwrap();
    store.cool_entries(&[w_cool]);
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().pinned_reserved_bytes, 6 * K);

    // Request [16 KiB, 12 KiB, 8 KiB]: 12 KiB fits in-place in Chunk 0, and reclaiming
    // Chunk 0 (12 KiB) STILL cannot fit 16 KiB, so Chunk 0 must not be evicted/unpinned.
    let w16 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xAA; 4 * K])))
        .unwrap();
    let w12 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xBB; 3 * K])))
        .unwrap();
    let w8 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xCC; 2 * K])))
        .unwrap();
    store.reserve_pinned_for(&[w16, w12, w8]);

    assert_eq!(
        store.stats().num_pinned_entries,
        2,
        "cooled 12 KiB weight should not be evicted when 16 KiB target still cannot fit"
    );
    assert_eq!(store.stats().pinned_reserved_bytes, 6 * K);
}

#[test]
fn host_state_map_rejects_out_of_range_max_entries() {
    use crate::host_store::HostStateMap;

    let store = Arc::new(
        HostStore::new(Arc::new(FakeGpuRuntime::new()), HostStoreConfig::default())
            .expect("HostStore"),
    );
    for bad in [0usize, (i32::MAX as usize) + 1] {
        let err = match HostStateMap::new(Arc::clone(&store), bad, 64) {
            Ok(_) => panic!("max_entries={bad} should be rejected"),
            Err(err) => err,
        };
        assert!(
            matches!(err, LoaderError::InvalidArgument(_)),
            "expected InvalidArgument for max_entries={bad}, got {err:?}"
        );
    }
    let bad_bytes = HostStateMap::new(Arc::clone(&store), 4, (isize::MAX as usize) + 1);
    assert!(matches!(bad_bytes, Err(LoaderError::InvalidArgument(_))));
}

#[test]
fn host_state_map_put_batch_duplicates_oom_rollback_and_sub_slab_reservation() {
    use crate::host_store::HostStateMap;

    // 1. Duplicate new IDs & duplicate overwrites in one `put_batch`, plus partial OOM rollback.
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = Arc::new(
        HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 8192,
                max_pageable_bytes: 0,
                chunk_bytes: 4096,
                num_io_buffers: 1,
                io_buffer_bytes: 4096,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let map = HostStateMap::new(Arc::clone(&store), 4, 4096).unwrap();

    // Duplicate new ID `1` in one batch: last write wins, counts as 1 entry.
    let mut dup_data = vec![0xAAu8; 4096];
    dup_data.extend(std::iter::repeat_n(0xBBu8, 4096));
    let inserted = map.put_batch(&[1, 1], &dup_data, false).unwrap();
    assert_eq!(inserted, vec![1]);
    assert_eq!(map.num_entries(), 1);
    assert_eq!(store.stats().num_state_entries, 1);
    assert_eq!(store.stats().state_used_bytes, 4096);
    let mut check = vec![0u8; 4096];
    assert!(map.read_bytes_into(1, &mut check).unwrap());
    assert_eq!(check, vec![0xBBu8; 4096]);

    // Partial OOM rollback: budget only holds 1 more 4 KiB entry, asking for 2 new IDs must fail
    // cleanly without leaking the first allocated slab or mutating entry 1.
    let two_new = vec![0xCCu8; 2 * 4096];
    let err = map.put_batch(&[2, 3], &two_new, false).unwrap_err();
    assert!(matches!(err, LoaderError::Capacity(_)));
    assert_eq!(map.num_entries(), 1);
    assert_eq!(store.stats().num_state_entries, 1);
    assert_eq!(store.stats().state_used_bytes, 4096);
    assert_eq!(store.stats().pinned_used_bytes, 4096);
    assert!(map.read_bytes_into(1, &mut check).unwrap());
    assert_eq!(check, vec![0xBBu8; 4096]);
    assert!(!map.read_bytes_into(2, &mut check).unwrap());
    assert!(!map.read_bytes_into(3, &mut check).unwrap());

    // 2. Small `max_pinned_bytes` (< 1 MiB TARGET_STATE_SLAB_BYTES) with default 256 MiB
    //    `chunk_bytes` must still pre-reserve up to `max_pinned_bytes` (including after shrink).
    let store_small = Arc::new(
        HostStore::new(
            Arc::new(FakeGpuRuntime::new()),
            HostStoreConfig {
                max_pinned_bytes: 512 * 1024,
                max_pageable_bytes: 0,
                chunk_bytes: 256 * 1024 * 1024,
                num_io_buffers: 1,
                io_buffer_bytes: 4096,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let map_small = HostStateMap::new(Arc::clone(&store_small), 16, 64 * 1024).unwrap();
    map_small.set_pinned_reservation(16);
    assert_eq!(
        store_small.stats().pinned_reserved_bytes,
        512 * 1024,
        "reservation must clamp slab unit to max_pinned_bytes when chunk_bytes > max_pinned_bytes"
    );
    store_small.set_budgets(256 * 1024, 0).unwrap();
    assert_eq!(store_small.stats().pinned_reserved_bytes, 256 * 1024);
}
