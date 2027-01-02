use super::*;

#[test]
fn shared_host_store_protects_inflight_pinned_across_gpu_rings() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    gpu.set_device(0).unwrap();

    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 0,
            chunk_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    let wa = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11; 4096])))
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22; 4096])))
        .unwrap();
    let wc = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x33; 4096])))
        .unwrap();

    let mut dst0 = vec![0u8; 4096];
    let mut dst1 = vec![0u8; 4096];

    let t0 = transfer_into(&store, wa, &mut dst0, StreamHandle(10), Some(0)).unwrap();
    assert!(!store.is_ticket_complete(t0, Some(0)).unwrap());
    assert_eq!(store.stats().num_pinned_entries, 1);

    for _ in 0..3 {
        transfer_into(&store, wb, &mut dst1, StreamHandle(20), Some(1)).unwrap();
        assert_eq!(gpu.last_h2d_device(), 1);
        assert_eq!(gpu.get_device().unwrap(), 0);
    }
    assert_eq!(dst1, vec![0x22; 4096]);
    assert_eq!(store.stats().num_pinned_entries, 1);
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);

    let syncs_before = gpu.stats().event_synchronizations;
    // Use a distinct stream on device 0 so `wc`'s pageable sync does not implicitly complete
    // `wa`'s in-flight ticket `t0` on `StreamHandle(10)`.
    transfer_into(&store, wc, &mut dst0, StreamHandle(11), Some(0)).unwrap();
    assert!(gpu.stats().event_synchronizations > syncs_before);
    assert_eq!(dst0, vec![0x33; 4096]);
    assert!(!store.is_ticket_complete(t0, Some(0)).unwrap());

    let syncs_before_unreg = gpu.stats().event_synchronizations;
    store.unregister_entry(wa).unwrap();
    assert!(gpu.stats().event_synchronizations > syncs_before_unreg);
    assert!(store.is_ticket_complete(t0, Some(0)).unwrap());
    assert_eq!(store.stats().num_pinned_entries, 0);
}

#[test]
fn cached_weight_tracks_distinct_streams_on_same_ring() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 0,
            chunk_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    let wa = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x42; 4096])))
        .unwrap();
    let mut dst1 = vec![0u8; 4096];
    let mut dst2 = vec![0u8; 4096];
    let s1 = StreamHandle(10);
    let s2 = StreamHandle(20);

    transfer_into(&store, wa, &mut dst1, s1, None).unwrap();
    transfer_into(&store, wa, &mut dst2, s2, None).unwrap();
    gpu.synchronize_stream(s2).unwrap();
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);

    gpu.synchronize_stream(s1).unwrap();
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
}

#[test]
fn transfer_batch_to_gpu_copies_all_and_syncs_stream_on_partial_failure() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 16384,
            max_pageable_bytes: 0,
            chunk_bytes: 16384,
            direct_io: false,
        },
    )
    .unwrap();

    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11; 64])))
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22; 64])))
        .unwrap();
    let copy = StreamHandle(2);

    let mut d1 = vec![0u8; 64];
    let mut d2 = vec![0u8; 64];
    // SAFETY: `d1` and `d2` are live writable 64-byte CPU buffers passed to `FakeGpuRuntime`.
    let t = unsafe {
        store
            .transfer_batch_to_gpu(
                &[w1, w2],
                &[d1.as_mut_ptr() as usize, d2.as_mut_ptr() as usize],
                copy,
                None,
            )
            .unwrap()
    };
    assert!(t > 0);
    assert_eq!(d1, vec![0x11; 64]);
    assert_eq!(d2, vec![0x22; 64]);

    // Warm reload of both pinned RAM hits batches into a single TicketRing::stamp (not 2).
    d1.fill(0);
    d2.fill(0);
    let events_before = gpu.stats().events_recorded;
    // SAFETY: `d1` and `d2` are live writable 64-byte CPU buffers passed to `FakeGpuRuntime`.
    let t_warm = unsafe {
        store
            .transfer_batch_to_gpu(
                &[w1, w2],
                &[d1.as_mut_ptr() as usize, d2.as_mut_ptr() as usize],
                copy,
                None,
            )
            .unwrap()
    };
    assert!(t_warm > 0);
    assert_eq!(gpu.stats().events_recorded - events_before, 1);
    assert_eq!(d1, vec![0x11; 64]);
    assert_eq!(d2, vec![0x22; 64]);

    // Unknown EntryId fails fast before issuing any H2D DMA.
    let h2d_before = gpu.stats().h2d_calls;
    let syncs_before = gpu.stats().stream_synchronizations;
    // SAFETY: `d1` and `d2` are live writable 64-byte CPU buffers passed to `FakeGpuRuntime`.
    let res = unsafe {
        store.transfer_batch_to_gpu(
            &[w1, EntryId(999_999)],
            &[d1.as_mut_ptr() as usize, d2.as_mut_ptr() as usize],
            copy,
            None,
        )
    };
    assert!(matches!(res, Err(LoaderError::InvalidArgument(_))));
    assert_eq!(gpu.stats().h2d_calls, h2d_before);
    assert_eq!(gpu.stats().stream_synchronizations, syncs_before);

    // Mid-batch H2D failure after item 1 succeeds must synchronize `copy` before returning Err.
    gpu.set_fail_h2d_on_call(2);
    // SAFETY: `d1` and `d2` are live writable 64-byte CPU buffers passed to `FakeGpuRuntime`.
    let res = unsafe {
        store.transfer_batch_to_gpu(
            &[w1, w2],
            &[d1.as_mut_ptr() as usize, d2.as_mut_ptr() as usize],
            copy,
            None,
        )
    };
    assert!(matches!(res, Err(LoaderError::Gpu(_))));
    assert_eq!(gpu.stats().stream_synchronizations, syncs_before + 1);
}

#[test]
fn transfer_rejects_null_and_wrapping_gpu_pointers() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 8192,
            max_pageable_bytes: 0,
            chunk_bytes: 8192,
            direct_io: false,
        },
    )
    .unwrap();
    let w = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![1u8; 64])))
        .unwrap();
    let w_empty = store
        .register_entry(EntryBacking::Memory(Arc::new(Vec::new())))
        .unwrap();
    let s = StreamHandle(1);

    // SAFETY: `transfer_to_gpu` rejects null/wrapping `dst_gpu` before any DMA, and
    // zero-byte transfers never dereference `dst_gpu`.
    let (r_null, r_wrap, r_empty) = unsafe {
        (
            store.transfer_to_gpu(w, 0, s, None),
            store.transfer_to_gpu(w, usize::MAX - 8, s, None),
            store.transfer_to_gpu(w_empty, 0, s, None),
        )
    };
    assert!(matches!(r_null, Err(LoaderError::InvalidArgument(_))));
    assert!(matches!(r_wrap, Err(LoaderError::InvalidArgument(_))));
    assert_eq!(r_empty.unwrap(), 0);
    assert_eq!(gpu.stats().h2d_calls, 0);
}

#[test]
fn pinned_h2d_failure_after_cold_insert_promotion_and_batch_leaves_cache_reclaimable() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    const SZ: usize = 4096;
    // pinned RAM holds 1 entry (4 KiB), pageable RAM holds 2 entries (8 KiB).
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let wa = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11; SZ])))
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22; SZ])))
        .unwrap();
    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];

    // 1. H2D failure right after cold pinned RAM insert leaves intact, idle cached bytes.
    gpu.set_fail_h2d_on_call(1);
    let err = transfer_into(&store, wa, &mut dst, s, None).unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.read_cpu_bytes(wa).unwrap(), vec![0x11; SZ]);
    // Zero leaked EntryReadLeases -> clear_idle reclaims `wa` cleanly.
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);

    // 2. H2D failure right after pageable -> pinned promotion leaves intact, idle bytes.
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    store.cool_entries(&[wa]);
    transfer_into(&store, wb, &mut dst, s, None).unwrap(); // demotes `wa` to pageable RAM
    assert_eq!(store.stats().num_pageable_entries, 1);
    store.cool_entries(&[wb]);
    gpu.set_fail_h2d_on_call(1);
    let err = transfer_into(&store, wa, &mut dst, s, None).unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.read_cpu_bytes(wa).unwrap(), vec![0x11; SZ]);
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
    assert_eq!(store.stats().num_pageable_entries, 0);

    // 3. Mid-batch H2D failure in `transfer_batch_to_gpu` syncs stream and leaks zero pins.
    store.set_budgets(3 * SZ, 0).unwrap();
    let wc = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x33; SZ])))
        .unwrap();
    let mut b0 = vec![0u8; SZ];
    let mut b1 = vec![0u8; SZ];
    let mut b2 = vec![0u8; SZ];
    for (id, buf) in [(wa, &mut b0), (wb, &mut b1), (wc, &mut b2)] {
        let t = transfer_into(&store, id, buf, s, None).unwrap();
        store.synchronize_ticket(t, None).unwrap();
    }
    let syncs_before = gpu.stats().stream_synchronizations;
    gpu.set_fail_h2d_on_call(2);
    let ptrs = [
        b0.as_mut_ptr() as usize,
        b1.as_mut_ptr() as usize,
        b2.as_mut_ptr() as usize,
    ];
    // SAFETY: `ptrs` point to live writable `FakeGpuRuntime` buffers of `SZ` bytes.
    let err = unsafe { store.transfer_batch_to_gpu(&[wa, wb, wc], &ptrs, s, None) }.unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert!(gpu.stats().stream_synchronizations > syncs_before);
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
}

#[test]
fn host_store_owns_per_device_ticket_rings_monotonically_and_validates_device_id() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 16_384,
            max_pageable_bytes: 0,
            chunk_bytes: 16_384,
            direct_io: false,
        },
    )
    .unwrap();
    let w = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x5Au8; 128])))
        .unwrap();
    let w_empty = store
        .register_entry(EntryBacking::Memory(Arc::new(Vec::new())))
        .unwrap();
    let mut dst_a = vec![0u8; 128];
    let mut dst_b = vec![0u8; 128];
    let mut dst_dev1 = vec![0u8; 128];

    // Negative device_id is rejected everywhere, including empty/zero-byte/ticket=0 calls.
    assert!(matches!(
        store.get_ticket_ring(Some(-1)),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        store.synchronize_ticket(0, Some(-1)),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        store.is_ticket_complete(0, Some(-1)),
        Err(LoaderError::InvalidArgument(_))
    ));
    // SAFETY: `transfer_*` rejects `Some(-1)` before dereferencing pointers.
    unsafe {
        assert!(matches!(
            store.transfer_to_gpu(w_empty, 0, StreamHandle(1), Some(-1)),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert!(matches!(
            store.transfer_batch_to_gpu(&[], &[], StreamHandle(1), Some(-1)),
            Err(LoaderError::InvalidArgument(_))
        ));
    }

    // Per-device ring cache reuses the exact same ring per device, resolves `None` to active device,
    // and isolates distinct devices.
    gpu.set_device(0).unwrap();
    let r0_a = store.get_ticket_ring(Some(0)).unwrap();
    let r0_b = store.get_ticket_ring(Some(0)).unwrap();
    let r_none_0 = store.get_ticket_ring(None).unwrap();
    let r1 = store.get_ticket_ring(Some(1)).unwrap();
    gpu.set_device(1).unwrap();
    let r_none_1 = store.get_ticket_ring(None).unwrap();
    gpu.set_device(0).unwrap();
    assert!(Arc::ptr_eq(&r0_a, &r0_b));
    assert!(Arc::ptr_eq(&r0_a, &r_none_0));
    assert!(Arc::ptr_eq(&r1, &r_none_1));
    assert!(!Arc::ptr_eq(&r0_a, &r1));
    drop((r0_a, r0_b, r_none_0, r1, r_none_1));

    // Per-ticket sync completes only the targeted ticket, leaving sibling/other-device tickets pending.
    let t0_a = transfer_into(&store, w, &mut dst_a, StreamHandle(10), Some(0)).unwrap();
    let t0_b = transfer_into(&store, w, &mut dst_b, StreamHandle(11), Some(0)).unwrap();
    let t1 = transfer_into(&store, w, &mut dst_dev1, StreamHandle(20), Some(1)).unwrap();
    assert_eq!(t0_a, 1);
    assert_eq!(t0_b, 2);
    assert_eq!(t1, 1);

    // clear_idle() must preserve per-device rings so tickets stay monotonic and syncable.
    store.clear_idle().unwrap();
    store.synchronize_ticket(t0_a, Some(0)).unwrap();
    assert!(store.is_ticket_complete(t0_a, Some(0)).unwrap());
    assert!(!store.is_ticket_complete(t0_b, Some(0)).unwrap());
    assert!(!store.is_ticket_complete(t1, Some(1)).unwrap());

    let t0_c = transfer_into(&store, w, &mut dst_a, StreamHandle(10), Some(0)).unwrap();
    assert_eq!(t0_c, 3);

    // Dropping HostStore drains in-flight leases and destroys all created GPU events.
    drop(store);
    let st = gpu.stats();
    assert!(st.events_created > 0);
    assert_eq!(st.events_created, st.events_destroyed);
}

#[test]
fn unaligned_budget_never_overruns_and_overflow_slab_bytes_rejected() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    assert!(matches!(
        HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 8192,
                max_pageable_bytes: 0,
                chunk_bytes: usize::MAX,
                direct_io: false,
            },
        ),
        Err(LoaderError::InvalidArgument(_))
    ));

    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 6000, // unaligned: must reserve at most 4096B, never 8192B
            max_pageable_bytes: 6000,
            chunk_bytes: 16_384,
            direct_io: false,
        },
    )
    .unwrap();
    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![1u8; 2048])))
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![2u8; 2048])))
        .unwrap();
    let mut dst = vec![0u8; 2048];
    let s = StreamHandle(1);

    transfer_into(&store, w1, &mut dst, s, None).unwrap();
    transfer_into(&store, w2, &mut dst, s, None).unwrap(); // enters pageable directly (equal freq)
    let st = store.stats();
    assert!(st.pinned_reserved_bytes <= st.max_pinned_bytes);
    assert!(st.pageable_reserved_bytes <= st.max_pageable_bytes);
    assert_eq!(st.pinned_reserved_bytes, 4096);
    assert_eq!(st.pageable_reserved_bytes, 4096);
}

#[test]
fn read_cpu_bytes_rejects_unregistering_weight_while_pinned_reader_active() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 8192,
            max_pageable_bytes: 0,
            chunk_bytes: 8192,
            direct_io: false,
        },
    )
    .unwrap();
    let w = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x77u8; 1024])))
        .unwrap();
    let mut dst = vec![0u8; 1024];
    transfer_into(&store, w, &mut dst, StreamHandle(1), None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);

    // Hold a live EntryReadLease while unregister removes `w` from `registry`:
    // `cached` still retains the span until the pin drops, yet `read_cpu_bytes` must reject `w`.
    let pin = {
        let mut g = store.cache.lock();
        let p = EntryReadLease::acquire(&store.cache, &mut g, w);
        g.start_unregister(w);
        p
    };
    assert!(matches!(
        store.read_cpu_bytes(w),
        Err(LoaderError::InvalidArgument(_))
    ));
    drop(pin);
    store.unregister_entry(w).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
}

#[test]
fn driver_pinned_alloc_failure_latches_ceiling_until_budget_or_clear_reset() {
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

    let mk = |b: u8| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; SZ])))
            .unwrap()
    };
    let (w0, w1, w2, w3) = (mk(0x11), mk(0x22), mk(0x33), mk(0x44));
    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];

    // Pin 1 slab cleanly.
    transfer_into(&store, w0, &mut dst, s, None).unwrap();
    assert_eq!(gpu.stats().host_register_calls, 1);
    assert_eq!(store.stats().pinned_reserved_bytes, SZ);

    // Simulate OS/driver hitting pinned cap (e.g., Linux AMD ROCm 50% TTM/GTT limit).
    gpu.set_fail_host_register(true);
    transfer_into(&store, w1, &mut dst, s, None).unwrap();
    let regs_after_first_fail = gpu.stats().host_register_calls;
    assert_eq!(regs_after_first_fail, 2);

    // Subsequent misses must NOT keep retrying doomed register_host syscalls!
    for &w in &[w2, w3, w1, w2] {
        transfer_into(&store, w, &mut dst, s, None).unwrap();
    }
    assert_eq!(
        gpu.stats().host_register_calls,
        regs_after_first_fail,
        "latched driver pin ceiling must prevent repeated failed register_host calls"
    );

    // Existing pinned slab is still reused cleanly when `w0` cools (zero new register_host calls).
    store.cool_entries(&[w0]);
    transfer_into(&store, w1, &mut dst, s, None).unwrap();
    assert_eq!(gpu.stats().host_register_calls, regs_after_first_fail);
    assert_eq!(store.stats().num_pinned_entries, 1);

    // Once headroom returns and set_budgets() resets the ceiling, new slabs can grow again.
    gpu.set_fail_host_register(false);
    store.set_budgets(4 * SZ, 0).unwrap();
    transfer_into(&store, w2, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().pinned_reserved_bytes, 2 * SZ);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // Oversized allocation failure (`3*SZ > chunk_bytes`) latches strictly below `3*SZ`,
    // stopping retries for `3*SZ` without disabling normal `SZ` pinned slabs!
    store.clear_idle().unwrap();
    assert_eq!(store.stats().pinned_reserved_bytes, 0);
    let w_big = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x99; 3 * SZ])))
        .unwrap();
    let mut big_dst = vec![0u8; 3 * SZ];
    gpu.set_fail_host_register(true);
    transfer_into(&store, w_big, &mut big_dst, s, None).unwrap();
    gpu.set_fail_host_register(false);
    // Re-transferring `w_big` must NOT allocate a `3*SZ` pinned slab (0 pinned entries/reserved).
    transfer_into(&store, w_big, &mut big_dst, s, None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
    assert_eq!(store.stats().pinned_reserved_bytes, 0);
    let regs_steady = gpu.stats().host_register_calls;
    transfer_into(&store, w_big, &mut big_dst, s, None).unwrap();
    assert_eq!(gpu.stats().host_register_calls, regs_steady);
    // Normal `SZ` weights STILL allocate pinned slabs cleanly under the `< 3*SZ` ceiling.
    transfer_into(&store, w0, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().pinned_reserved_bytes, SZ);

    // Stale `record_pinned_allocation_failed` from before a concurrent `clear_idle()` is ignored.
    let (stale_epoch, stale_res) = store.cache.lock().pinned_growth_state();
    store.clear_idle().unwrap();
    store
        .cache
        .lock()
        .record_pinned_allocation_failed(stale_epoch, stale_res, SZ);
    transfer_into(&store, w0, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);
}

#[cfg_attr(miri, ignore = "requires OS file metadata and O_DIRECT syscalls")]
#[test]
fn register_file_tensor_deduplicates_atomically_and_reads_multi_segment_tensors() {
    use crate::safetensors::{DType, FileSegment, FileTensor};

    let dir = tempfile::tempdir().unwrap();
    let p0 = dir.path().join("seg0.bin");
    let p1 = dir.path().join("seg1.bin");
    let b0: Vec<u8> = (0..2048).map(|i| (i & 0xFF) as u8).collect();
    let b1: Vec<u8> = (0..2048).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    std::fs::write(&p0, &b0).unwrap();
    std::fs::write(&p1, &b1).unwrap();
    let fp0 = Arc::new(FileFingerprint::from_path(&p0).unwrap());
    let fp1 = Arc::new(FileFingerprint::from_path(&p1).unwrap());

    let tensor = FileTensor {
        shape: vec![4096],
        dtype: DType::U8,
        nbytes: 4096,
        segments: Arc::from([
            FileSegment {
                fingerprint: fp0,
                layout: SliceLayout::Contiguous { offset: 0 },
                nbytes: 2048,
            },
            FileSegment {
                fingerprint: fp1,
                layout: SliceLayout::Contiguous { offset: 0 },
                nbytes: 2048,
            },
        ]),
    };

    let store = HostStore::new(
        Arc::new(FakeGpuRuntime::new()),
        HostStoreConfig {
            max_pinned_bytes: 16 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * 1024,
            direct_io: false,
        },
    )
    .unwrap();

    let id1 = store.register_file_tensor(&tensor, true).unwrap();
    let id2 = store.register_file_tensor(&tensor, true).unwrap();
    assert_eq!(id1, id2, "deduplicate=true must return existing EntryId");

    let id_non_dedup = store.register_file_tensor(&tensor, false).unwrap();
    assert_ne!(
        id1, id_non_dedup,
        "deduplicate=false must allocate a fresh EntryId"
    );

    // Direct GPU transfer reads both segments seamlessly into pinned RAM.
    let mut dst = vec![0u8; 4096];
    let tk = transfer_into(&store, id1, &mut dst, StreamHandle(1), None).unwrap();
    store.synchronize_ticket(tk, None).unwrap();
    let mut expected = b0;
    expected.extend_from_slice(&b1);
    assert_eq!(dst, expected);

    // Unregister clears the dedup key so a subsequent dedup registration allocates a new ID.
    store.unregister_entry(id1).unwrap();
    let id3 = store.register_file_tensor(&tensor, true).unwrap();
    assert_ne!(id3, id1);
    assert_eq!(store.read_cpu_bytes(id3).unwrap(), expected);
}

#[test]
fn unregister_entry_wakes_via_condvar_when_active_reader_drops() {
    let store = Arc::new(
        HostStore::new(
            Arc::new(FakeGpuRuntime::new()),
            HostStoreConfig {
                max_pinned_bytes: 8192,
                max_pageable_bytes: 0,
                chunk_bytes: 8192,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let id = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xABu8; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    transfer_into(&store, id, &mut dst, StreamHandle(1), None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);

    let (tx, rx) = std::sync::mpsc::channel();
    let store_bg = Arc::clone(&store);
    let reader = std::thread::spawn(move || {
        let lease = {
            let mut guard = store_bg.cache.lock();
            EntryReadLease::acquire(&store_bg.cache, &mut guard, id)
        };
        tx.send(()).unwrap();
        // Wait until `unregister_entry` has transitioned `id` into `Unregistering`.
        loop {
            let transitioning = store_bg.get_entry_bytes(id).is_err();
            if transitioning {
                break;
            }
            std::thread::yield_now();
        }
        drop(lease);
    });

    rx.recv().unwrap();
    store.unregister_entry(id).unwrap();
    reader.join().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
}

#[cfg_attr(
    miri,
    ignore = "intentionally leaks backing cache memory on sync failure"
)]
#[test]
fn unregister_entry_returns_err_instead_of_deadlocking_after_leaked_read_lease() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 8192,
            max_pageable_bytes: 0,
            chunk_bytes: 8192,
            direct_io: false,
        },
    )
    .unwrap();
    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 4096])))
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 4096])))
        .unwrap();
    let mut dst1 = vec![0u8; 4096];
    let mut dst2 = vec![0u8; 4096];
    transfer_into(&store, w1, &mut dst1, StreamHandle(1), None).unwrap();
    transfer_into(&store, w2, &mut dst2, StreamHandle(1), None).unwrap();

    // Fail H2D on the 2nd item AND fail fallback synchronize_stream -> PinnedBatchGuard leaks leases.
    gpu.set_fail_h2d_on_call(2);
    gpu.set_fail_stream_synchronize(true);
    let sync_failed = std::sync::atomic::AtomicBool::new(false);
    let ptrs = [dst1.as_mut_ptr() as usize, dst2.as_mut_ptr() as usize];
    // SAFETY: `ptrs` target live writable 4096B buffers.
    let err = unsafe {
        store.transfer_batch_to_gpu_checked(
            &[w1, w2],
            &ptrs,
            StreamHandle(1),
            None,
            Some(&sync_failed),
            false,
        )
    }
    .unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert!(sync_failed.load(std::sync::atomic::Ordering::Acquire));

    // Subsequent unregister must wake/return Err(State) instead of deadlocking forever,
    // while keeping leaked spans anchored (never freed by clear_idle).
    let unreg_err = store.unregister_entry(w1).unwrap_err();
    assert!(
        matches!(unreg_err, LoaderError::State(_)),
        "expected State error for leaked lease, got {unreg_err:?}"
    );
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 2);
}
