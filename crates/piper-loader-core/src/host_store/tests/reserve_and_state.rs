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
                    EntrySpan {
                        entry_id: b0,
                        source_offset: 0,
                        destination_offset: 0,
                        size_bytes: SZ,
                    },
                    EntrySpan {
                        entry_id: b1,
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
                    EntrySpan {
                        entry_id: w0,
                        source_offset: 0,
                        destination_offset: 0,
                        size_bytes: 2 * SZ,
                    },
                    EntrySpan {
                        entry_id: w1,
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
                &[EntrySpan {
                    entry_id: w_big,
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
                &[EntrySpan {
                    entry_id: w8,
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
                &[EntrySpan {
                    entry_id: big,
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
                &[EntrySpan {
                    entry_id: model_b,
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
fn host_state_map_pinned_release_promote_and_cpu_only_pageable() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = gpu.clone();
    let state_map = HostStateMap::new(Some(rt), 2, 4096, Some(8192), Some(8192)).unwrap();
    let s1_data = vec![0xA1u8; 4096];
    let s2_data = vec![0xB2u8; 4096];
    state_map.put_bytes(0, &s1_data, false).unwrap();
    state_map.put_bytes(1, &s2_data, false).unwrap();
    assert_eq!(state_map.num_entries(), 2);
    assert_eq!(state_map.ram_bytes(), 8192);
    assert_eq!(state_map.pinned_ram_bytes(), 8192);
    assert_eq!(state_map.pageable_ram_bytes(), 0);

    // `release_pinned()` spills preserved state to pageable RAM and unpins all pinned slabs!
    state_map.release_pinned();
    assert_eq!(state_map.pinned_ram_bytes(), 0);
    assert_eq!(state_map.pageable_ram_bytes(), 8192);
    assert_eq!(gpu.stats().registered_regions, 0);

    let mut out1 = vec![0u8; 4096];
    let mut out2 = vec![0u8; 4096];
    assert!(state_map.read_bytes_into(0, &mut out1).unwrap());
    assert!(state_map.read_bytes_into(1, &mut out2).unwrap());
    assert_eq!(out1, s1_data);
    assert_eq!(out2, s2_data);

    // `reserve_pinned(2)` promotes preserved pageable entries back into pinned slabs!
    state_map.reserve_pinned(2);
    assert_eq!(state_map.pinned_ram_bytes(), 8192);
    assert_eq!(state_map.pageable_ram_bytes(), 0);
    assert!(state_map.read_bytes_into(0, &mut out1).unwrap());
    assert!(state_map.read_bytes_into(1, &mut out2).unwrap());
    assert_eq!(out1, s1_data);
    assert_eq!(out2, s2_data);

    // Overwrite in place and delete cleanly (while reserved, pinned slab stays warm; release frees it).
    let s1_new = vec![0xF9u8; 4096];
    state_map.put_bytes(0, &s1_new, false).unwrap();
    assert!(state_map.read_bytes_into(0, &mut out1).unwrap());
    assert_eq!(out1, s1_new);
    state_map.delete(&[0, 1]);
    assert_eq!(state_map.num_entries(), 0);
    assert_eq!(state_map.ram_bytes(), 0);
    assert_eq!(state_map.pinned_ram_bytes(), 8192);
    state_map.release_pinned();
    assert_eq!(state_map.pinned_ram_bytes(), 0);
    assert_eq!(gpu.stats().registered_regions, 0);

    // CPU-only (`runtime = None`) works cleanly using pageable slabs without any GPU driver!
    let cpu_map = HostStateMap::new(None, 2, 4096, None, None).unwrap();
    cpu_map.put_bytes(0, &s1_data, false).unwrap();
    assert_eq!(cpu_map.pinned_ram_bytes(), 0);
    assert_eq!(cpu_map.pageable_ram_bytes(), 4096);
    assert!(cpu_map.read_bytes_into(0, &mut out1).unwrap());
    assert_eq!(out1, s1_data);
    cpu_map.clear();
    assert_eq!(cpu_map.pageable_ram_bytes(), 0);
}

#[test]
fn host_state_map_zero_pageable_keeps_pinned_on_release_and_errors_at_capacity() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = gpu.clone();
    let state_map = HostStateMap::new(Some(rt), 3, 4096, Some(8192), Some(0)).unwrap();

    state_map.put_bytes(0, &vec![0xA0u8; 4096], false).unwrap();
    state_map.put_bytes(1, &vec![0xB0u8; 4096], true).unwrap();
    assert_eq!(state_map.num_entries(), 2);
    assert_eq!(state_map.pinned_ram_bytes(), 8192);
    assert_eq!(state_map.pageable_ram_bytes(), 0);

    // 3rd entry exceeds strict (8 KiB pinned, 0 pageable) budget -> Capacity error, data intact!
    let err = state_map
        .put_bytes(2, &vec![0xC0u8; 4096], false)
        .unwrap_err();
    assert!(matches!(err, LoaderError::Capacity(_)));

    // `release_pinned()` with `max_pageable_bytes == 0` MUST NEVER drop live pinned entries!
    state_map.release_pinned();
    assert_eq!(state_map.num_entries(), 2);
    assert_eq!(state_map.pinned_ram_bytes(), 8192);
    let mut check = vec![0u8; 4096];
    assert!(state_map.read_bytes_into(0, &mut check).unwrap());
    assert_eq!(check, vec![0xA0u8; 4096]);
    assert!(state_map.read_bytes_into(1, &mut check).unwrap());
    assert_eq!(check, vec![0xB0u8; 4096]);
    drop(state_map);
    assert_eq!(gpu.stats().registered_regions, 0);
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

    for bad in [0usize, (i32::MAX as usize) + 1] {
        let err = match HostStateMap::new(None, bad, 64, None, None) {
            Ok(_) => panic!("max_entries={bad} should be rejected"),
            Err(err) => err,
        };
        assert!(
            matches!(err, LoaderError::InvalidArgument(_)),
            "expected InvalidArgument for max_entries={bad}, got {err:?}"
        );
    }
    let bad_bytes = HostStateMap::new(None, 4, (isize::MAX as usize) + 1, None, None);
    assert!(matches!(bad_bytes, Err(LoaderError::InvalidArgument(_))));
}

#[test]
fn host_state_map_put_batch_duplicates_oom_rollback_and_sub_slab_reservation() {
    use crate::host_store::HostStateMap;

    // 1. Duplicate new IDs & duplicate overwrites in one `put_batch`, plus partial OOM rollback.
    let gpu = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = gpu.clone();
    let map = HostStateMap::new(Some(rt), 4, 4096, Some(8192), Some(0)).unwrap();

    // Duplicate new ID `1` in one batch: last write wins, counts as 1 entry.
    let mut dup_data = vec![0xAAu8; 4096];
    dup_data.extend(std::iter::repeat_n(0xBBu8, 4096));
    let inserted = map.put_batch(&[1, 1], &dup_data, false).unwrap();
    assert_eq!(inserted, vec![1]);
    assert_eq!(map.num_entries(), 1);
    assert_eq!(map.ram_bytes(), 4096);
    assert_eq!(map.pinned_ram_bytes(), 4096);
    let mut check = vec![0u8; 4096];
    assert!(map.read_bytes_into(1, &mut check).unwrap());
    assert_eq!(check, vec![0xBBu8; 4096]);

    // Partial OOM rollback: budget only holds 1 more 4 KiB entry, asking for 2 new IDs must fail
    // cleanly without leaking the first allocated slab or mutating entry 1.
    let two_new = vec![0xCCu8; 2 * 4096];
    let err = map.put_batch(&[2, 3], &two_new, false).unwrap_err();
    assert!(matches!(err, LoaderError::Capacity(_)));
    assert_eq!(map.num_entries(), 1);
    assert_eq!(map.ram_bytes(), 4096);
    assert_eq!(map.pinned_ram_bytes(), 4096);
    assert!(map.read_bytes_into(1, &mut check).unwrap());
    assert_eq!(check, vec![0xBBu8; 4096]);
    assert!(!map.read_bytes_into(2, &mut check).unwrap());
    assert!(!map.read_bytes_into(3, &mut check).unwrap());

    // 2. Small `max_pinned_bytes` (< 2 MiB TARGET_STATE_SLAB_BYTES) clamps cleanly.
    let rt2: Arc<dyn GpuRuntime> = Arc::new(FakeGpuRuntime::new());
    let map_small = HostStateMap::new(Some(rt2), 16, 64 * 1024, Some(512 * 1024), Some(0)).unwrap();
    map_small.reserve_pinned(16);
    assert_eq!(
        map_small.pinned_ram_bytes(),
        512 * 1024,
        "reservation must clamp pinned slabs cleanly to max_pinned_bytes"
    );
    map_small.reserve_pinned(0);
    assert_eq!(map_small.pinned_ram_bytes(), 0);

    // 3. Same-tier pinned compaction with an empty slab preceding multiple sparse live slabs must
    //    terminate in O(slabs) steps and pack live entries without ping-ponging into empty slabs.
    let gpu_compact = Arc::new(FakeGpuRuntime::new());
    let rt_compact: Arc<dyn GpuRuntime> = gpu_compact;
    let map_compact =
        HostStateMap::new(Some(rt_compact), 8, 2048, Some(16 * 1024), Some(0)).unwrap();
    // 3 separate 2-slot pinned slabs: [0, 1], [2, 3], [4, 5].
    for pair in [[0, 1], [2, 3], [4, 5]] {
        let mut payload = vec![0u8; 4096];
        payload[..2048].fill(pair[0] as u8 + 1);
        payload[2048..].fill(pair[1] as u8 + 1);
        map_compact.put_batch(&pair, &payload, false).unwrap();
    }
    // Empty slab 0 completely and leave 1 entry each in slabs 1 and 2, then delete in one call.
    map_compact.delete(&[0, 1, 2, 4]);
    assert_eq!(map_compact.num_entries(), 2);
    assert_eq!(map_compact.num_live_chunks(), 1);
    assert_eq!(map_compact.pinned_ram_bytes(), 4096);
    let mut out = vec![0u8; 4096];
    assert_eq!(
        map_compact.read_batch_into(&[3, 5], &mut out).unwrap(),
        vec![true, true]
    );
    assert_eq!(&out[..2048], &[4u8; 2048]);
    assert_eq!(&out[2048..], &[6u8; 2048]);
}

#[test]
fn host_state_map_uses_full_page_rounded_slab_capacity_and_defers_leased_delete() {
    use crate::host_store::HostStateMap;

    // 1. Sub-page entries inserted one at a time must utilize the full OS-page-rounded slab
    //    capacity (64 slots of 64B inside one 4 KiB pinned slab) instead of wasting 63 slots.
    let gpu = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = gpu.clone();
    let map = HostStateMap::new(Some(rt), 64, 64, Some(4096), Some(0)).unwrap();
    for i in 0..64usize {
        map.put_bytes(i, &[(i as u8).wrapping_add(1); 64], false)
            .unwrap();
    }
    assert_eq!(map.num_entries(), 64);
    assert_eq!(map.num_live_chunks(), 1);
    assert_eq!(map.pinned_ram_bytes(), 4096);
    let mut check = vec![0u8; 64];
    for i in 0..64usize {
        assert!(map.read_bytes_into(i, &mut check).unwrap());
        assert_eq!(check, vec![(i as u8).wrapping_add(1); 64]);
    }
    map.clear();
    assert_eq!(gpu.stats().registered_regions, 0);

    // 2. Deleting an entry on a leased pinned slab must NOT return its slot to `freed` until all
    //    leases on that slab drop to zero (preventing overlapping D2H reuse during an active read).
    let rt_leased: Arc<dyn GpuRuntime> = Arc::new(FakeGpuRuntime::new());
    let map_leased = HostStateMap::new(Some(rt_leased), 4, 4096, Some(8192), Some(0)).unwrap();
    map_leased.put_bytes(0, &[0x11u8; 4096], false).unwrap();
    let chunk_idx = map_leased.acquire_first_chunk_lease_for_test().unwrap() as usize;
    map_leased.delete(&[0]);
    assert_eq!(map_leased.num_entries(), 0);
    assert_eq!(
        map_leased.get_chunk_free_count_for_test(chunk_idx),
        Some(0),
        "deleted slot must stay unavailable while chunk has active_leases > 0"
    );
    map_leased.release_chunk_lease_for_test(chunk_idx);
    assert_eq!(
        map_leased.get_chunk_free_count_for_test(chunk_idx),
        Some(1),
        "deferred free slot must recycle once active_leases drops to 0"
    );
    map_leased.clear();
}

#[test]
fn host_state_map_chunk_migration_is_o_capacity_on_large_max_entries() {
    use crate::host_store::HostStateMap;

    let max_entries = if cfg!(miri) { 256 } else { 1_000_000 };
    let gpu = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = gpu;
    let map = HostStateMap::new(
        Some(rt),
        max_entries,
        4096,
        Some(16 * 4096),
        Some(16 * 4096),
    )
    .unwrap();

    let high_ids = [0usize, max_entries / 2, max_entries - 2, max_entries - 1];
    let mut payload = Vec::with_capacity(4 * 4096);
    for (idx, _) in high_ids.iter().enumerate() {
        payload.extend(std::iter::repeat_n((idx as u8) + 0x41, 4096));
    }
    map.put_batch(&high_ids, &payload, false).unwrap();

    #[cfg(not(miri))]
    let start = std::time::Instant::now();
    let rounds = if cfg!(miri) { 2 } else { 20 };
    for _ in 0..rounds {
        map.release_pinned();
        assert_eq!(map.pinned_ram_bytes(), 0);
        assert_eq!(map.num_entries(), 4);
        map.reserve_pinned(8);
        assert_eq!(map.pageable_ram_bytes(), 0);
        assert_eq!(map.num_entries(), 4);
    }
    #[cfg(not(miri))]
    let elapsed = start.elapsed();

    let mut out = vec![0u8; 4 * 4096];
    assert_eq!(
        map.read_batch_into(&high_ids, &mut out).unwrap(),
        vec![true; 4]
    );
    assert_eq!(out, payload);

    #[cfg(not(miri))]
    assert!(
        elapsed.as_millis() < 500,
        "O(capacity) migration took {elapsed:?} for max_entries={max_entries}"
    );
}

#[test]
fn host_state_map_read_batch_into_raw_accepts_uninit_and_validates_first() {
    use std::mem::MaybeUninit;

    use crate::host_store::HostStateMap;

    let map = HostStateMap::new(None, 8, 64, Some(0), Some(4096)).unwrap();
    let v1 = vec![0x31u8; 64];
    let v4 = vec![0x44u8; 64];
    map.put_bytes(1, &v1, true).unwrap();
    map.put_bytes(4, &v4, true).unwrap();

    // 1. Uninitialized destination (`MaybeUninit<u8>`): present slots are populated without
    //    materializing `&mut [u8]` over caller memory; absent slots stay untouched.
    let mut uninit: [MaybeUninit<u8>; 192] = [MaybeUninit::uninit(); 192];
    // SAFETY: `uninit` is exclusively writable for 192 bytes (`3 * 64`).
    let present = unsafe {
        map.read_batch_into_raw(&[1, 2, 4], uninit.as_mut_ptr().cast::<u8>(), uninit.len())
            .unwrap()
    };
    assert_eq!(present, vec![true, false, true]);
    // SAFETY: Slots 0 (`[0..64)`) and 2 (`[128..192)`) were written by `read_batch_into_raw`.
    unsafe {
        let s0: Vec<u8> = uninit[0..64].iter().map(|b| b.assume_init()).collect();
        let s2: Vec<u8> = uninit[128..192].iter().map(|b| b.assume_init()).collect();
        assert_eq!(s0, v1);
        assert_eq!(s2, v4);
    }

    // 2. Out-of-range entry_id and wrong destination byte length fail before touching memory.
    let mut sentinel = vec![0xC3u8; 128];
    // SAFETY: `sentinel` is a live writable 128-byte buffer.
    let err_oob =
        unsafe { map.read_batch_into_raw(&[1, 99], sentinel.as_mut_ptr(), sentinel.len()) };
    assert!(matches!(err_oob, Err(LoaderError::InvalidArgument(_))));
    // SAFETY: `sentinel` is a live writable 128-byte buffer.
    let err_len = unsafe { map.read_batch_into_raw(&[1], sentinel.as_mut_ptr(), sentinel.len()) };
    assert!(matches!(err_len, Err(LoaderError::InvalidArgument(_))));
    assert!(sentinel.iter().all(|&b| b == 0xC3));
}

#[test]
fn host_state_map_concurrent_put_delete_and_exchange_clear_epoch() {
    use std::thread;

    use crate::host_store::HostStateMap;
    use crate::host_store::state_map::{
        PendingStateExchange, StateBounceBuffer, StateExchangeScratch,
    };

    // 1. Concurrent `stage_exchange` + `clear()` + `commit_exchange` skips stale `bounce_evicts`.
    let gpu = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = gpu;
    let map = Arc::new(HostStateMap::new(Some(rt), 8, 64, Some(0), Some(4096)).unwrap());
    let old_val = vec![0xAAu8; 64];
    let new_val = vec![0xBBu8; 64];
    map.put_bytes(1, &old_val, true).unwrap();

    let mut bounce_fetch_buf = vec![0u8; 2 * 64];
    let mut bounce_evict_buf = vec![0u8; 2 * 64];
    let bounce_fetch = StateBounceBuffer {
        host_pointer: bounce_fetch_buf.as_mut_ptr() as usize,
        device_pointer: 0x1000,
        stride_bytes: 64,
        max_entries: 2,
    };
    let bounce_evict = StateBounceBuffer {
        host_pointer: bounce_evict_buf.as_mut_ptr() as usize,
        device_pointer: 0x2000,
        stride_bytes: 64,
        max_entries: 2,
    };
    let mut pending = PendingStateExchange::new();
    let mut scratch = StateExchangeScratch::new();
    let mut evict_dst = 0u64;
    map.stage_exchange(
        1,
        &[],
        &[1],
        bounce_fetch,
        Some(bounce_evict),
        &mut pending,
        &mut scratch,
        |_, _| {},
        |_, dst| evict_dst = dst,
    )
    .unwrap();
    assert_eq!(evict_dst, 0x2000);
    // Simulate GPU writing old_val into bounce slot 0.
    bounce_evict_buf[..64].copy_from_slice(&old_val);

    // Intervening `clear()` + fresh write to id=1 bumps `clear_epoch`.
    map.clear();
    map.put_bytes(1, &new_val, true).unwrap();

    // Committing the pre-clear exchange must NOT overwrite post-clear id=1 with stale bounce bytes.
    HostStateMap::commit_exchange(&mut pending, Some(bounce_evict)).unwrap();
    let mut out = vec![0u8; 64];
    assert!(map.read_bytes_into(1, &mut out).unwrap());
    assert_eq!(out, new_val);

    // 2. Concurrent `put_batch` + `delete` + `clear` stresses unified chunk-allocation retry loop.
    let shared = Arc::new(HostStateMap::new(None, 32, 256, Some(0), Some(16 * 1024)).unwrap());
    let iters = if cfg!(miri) { 8 } else { 200 };
    let writer = Arc::clone(&shared);
    let t1 = thread::spawn(move || {
        let payload = vec![0x5Au8; 4 * 256];
        for r in 0..iters {
            let base = (r * 4) % 28;
            let ids = [base, base + 1, base + 2, base + 3];
            writer.put_batch(&ids, &payload, true).unwrap();
        }
    });
    let deleter = Arc::clone(&shared);
    let t2 = thread::spawn(move || {
        for r in 0..iters {
            let base = (r * 3) % 28;
            deleter.delete(&[base, base + 1]);
            if r % 16 == 15 {
                deleter.clear();
            }
        }
    });
    t1.join().unwrap();
    t2.join().unwrap();
    shared.clear();
    assert_eq!(shared.num_entries(), 0);
    assert_eq!(shared.pageable_ram_bytes(), 0);
}
