use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use parking_lot::Mutex;

use super::*;

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn transfer_batch_admits_small_cold_entries_and_preserves_inter_tensor_sentinels() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("small_batch.bin");
    let data: Vec<u8> = (0..16 * 1024usize)
        .map(|i| (((i * 31) ^ (i >> 5)) & 0xFF) as u8)
        .collect();
    File::create(&path).unwrap().write_all(&data).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&path).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 64 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 32 * 1024,
            direct_io: true,
        },
    )
    .unwrap();

    let ids: Vec<EntryId> = (0..12usize)
        .map(|i| {
            store
                .register_entry(EntryBacking::File {
                    fingerprint: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous {
                        offset: (i * 512 + 13) as u64,
                    },
                    nbytes: 256,
                })
                .unwrap()
        })
        .collect();

    // Place each 256B tensor inside a 512B buffer surrounded by 0xA5 sentinels so any
    // accidental cross-tensor gap write would be caught immediately.
    let mut destinations: Vec<Vec<u8>> = (0..12).map(|_| vec![0xA5u8; 512]).collect();
    let pointers: Vec<usize> = destinations
        .iter_mut()
        .map(|buf| buf[128..384].as_mut_ptr() as usize)
        .collect();

    let events_before = gpu.stats().events_recorded;
    // SAFETY: Each pointer targets a live disjoint 256B slice inside `destinations`.
    let ticket = unsafe {
        store
            .transfer_batch_to_gpu(&ids, &pointers, StreamHandle(1), None)
            .unwrap()
    };
    store.synchronize_ticket(ticket, None).unwrap();
    // All 12 cold entries admit into pinned RAM and submit under 1 single TicketRing stamp.
    assert_eq!(gpu.stats().events_recorded - events_before, 1);
    assert_eq!(store.stats().num_pinned_entries, 12);

    for (i, buf) in destinations.iter().enumerate() {
        assert!(buf[..128].iter().all(|&b| b == 0xA5));
        assert!(buf[384..].iter().all(|&b| b == 0xA5));
        let off = i * 512 + 13;
        assert_eq!(&buf[128..384], &data[off..off + 256]);
    }
}

#[test]
fn try_transfer_pinned_batch_returns_none_on_miss_and_transfers_when_all_pinned() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 32 * 1024,
            max_pageable_bytes: 32 * 1024,
            chunk_bytes: 16 * 1024,
            direct_io: false,
        },
    )
    .unwrap();

    let payload_a = vec![0x33u8; 2048];
    let payload_b = vec![0x77u8; 2048];
    let id_a = store
        .register_entry(EntryBacking::Memory(Arc::new(payload_a.clone())))
        .unwrap();
    let id_b = store
        .register_entry(EntryBacking::Memory(Arc::new(payload_b.clone())))
        .unwrap();

    let mut dst_a = vec![0xAAu8; 2048];
    let mut dst_b = vec![0xBBu8; 2048];
    let pointers = [dst_a.as_mut_ptr() as usize, dst_b.as_mut_ptr() as usize];

    // Cold pass: returns Ok(None) with ZERO GPU calls, ZERO stat mutation, and untouched dst.
    let gpu_before = gpu.stats();
    // SAFETY: `dst_a` and `dst_b` are live writable 2048B buffers.
    let cold = unsafe {
        store
            .try_transfer_pinned_batch_to_gpu(
                &[id_a, id_b],
                &pointers,
                StreamHandle(2),
                Some(0),
                None,
            )
            .unwrap()
    };
    assert!(cold.is_none());
    assert_eq!(gpu.stats().h2d_calls, gpu_before.h2d_calls);
    assert_eq!(gpu.stats().events_recorded, gpu_before.events_recorded);
    assert_eq!(store.stats().pinned_hits, 0);
    assert_eq!(store.stats().disk_reads, 0);
    assert_eq!(dst_a, vec![0xAAu8; 2048]);
    assert_eq!(dst_b, vec![0xBBu8; 2048]);

    // Warm only `id_a` into pinned RAM: partial hit still returns Ok(None) with zero side effects.
    let mut warm_a = vec![0u8; 2048];
    transfer_into(&store, id_a, &mut warm_a, StreamHandle(2), Some(0)).unwrap();
    let hits_before = store.stats().pinned_hits;
    // SAFETY: `dst_a` and `dst_b` are live writable 2048B buffers.
    let partial = unsafe {
        store
            .try_transfer_pinned_batch_to_gpu(
                &[id_a, id_b],
                &pointers,
                StreamHandle(2),
                Some(0),
                None,
            )
            .unwrap()
    };
    assert!(partial.is_none());
    assert_eq!(store.stats().pinned_hits, hits_before);

    // Warm `id_b` as well: now both are pinned and try_transfer_pinned_batch_to_gpu succeeds!
    let mut warm_b = vec![0u8; 2048];
    transfer_into(&store, id_b, &mut warm_b, StreamHandle(2), Some(0)).unwrap();
    let events_before = gpu.stats().events_recorded;
    // SAFETY: `dst_a` and `dst_b` are live writable 2048B buffers.
    let ticket = unsafe {
        store
            .try_transfer_pinned_batch_to_gpu(
                &[id_a, id_b],
                &pointers,
                StreamHandle(2),
                Some(0),
                None,
            )
            .unwrap()
            .expect("expected Some(ticket) when all entries are pinned")
    };
    assert!(ticket > 0);
    assert_eq!(gpu.stats().events_recorded - events_before, 1);
    assert_eq!(dst_a, payload_a);
    assert_eq!(dst_b, payload_b);
    assert_eq!(store.stats().pinned_hits, hits_before + 2);

    // Empty batch returns Ok(Some(0)); unknown id or null pointer rejects with InvalidArgument.
    // SAFETY: Empty batch and error validation paths never dereference null pointers.
    unsafe {
        assert_eq!(
            store
                .try_transfer_pinned_batch_to_gpu(&[], &[], StreamHandle(2), Some(0), None)
                .unwrap(),
            Some(0)
        );
        assert!(matches!(
            store.try_transfer_pinned_batch_to_gpu(
                &[EntryId(999_999)],
                &[dst_a.as_mut_ptr() as usize],
                StreamHandle(2),
                Some(0),
                None,
            ),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert!(matches!(
            store.try_transfer_pinned_batch_to_gpu(&[id_a], &[0], StreamHandle(2), Some(0), None,),
            Err(LoaderError::InvalidArgument(_))
        ));
    }
}

#[cfg_attr(miri, ignore = "intentionally leaks active buffers on sync failure")]
#[test]
fn transfer_batch_reports_sync_failure_and_leaks_active_buffers() {
    let gpu = Arc::new(FakeGpuRuntime::new());

    // 1. Pageable staging path (`max_pinned_bytes = 0`): mid-batch H2D failure + stream sync
    //    failure signals `synchronize_failed` and leaks the staging Vec instead of UAFing it.
    let pageable_store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 0,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * 1024,
            direct_io: false,
        },
    )
    .unwrap();
    let a = pageable_store
        .register_entry(EntryBacking::Memory(Arc::new(vec![1u8; 64])))
        .unwrap();
    let b = pageable_store
        .register_entry(EntryBacking::Memory(Arc::new(vec![2u8; 64])))
        .unwrap();
    let mut da = vec![0u8; 64];
    let mut db = vec![0u8; 64];
    gpu.set_fail_h2d_on_call(2);
    gpu.set_fail_stream_synchronize(true);
    let sync_failed = AtomicBool::new(false);
    // SAFETY: `da` and `db` are live disjoint writable 64B buffers.
    let res = unsafe {
        pageable_store.transfer_batch_to_gpu_checked(
            &[a, b],
            &[da.as_mut_ptr() as usize, db.as_mut_ptr() as usize],
            StreamHandle(5),
            Some(0),
            Some(&sync_failed),
        )
    };
    assert!(matches!(res, Err(LoaderError::Gpu(_))));
    assert!(sync_failed.load(Ordering::Acquire));

    // 2. Pinned batch path: H2D failure + stream sync failure must keep `active_readers > 0` so
    //    `clear_idle()` cannot evict pinned spans while GPU DMA may still read them.
    gpu.set_fail_stream_synchronize(false);
    let pinned_store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 16 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * 1024,
            direct_io: false,
        },
    )
    .unwrap();
    let c = pinned_store
        .register_entry(EntryBacking::Memory(Arc::new(vec![3u8; 64])))
        .unwrap();
    let d = pinned_store
        .register_entry(EntryBacking::Memory(Arc::new(vec![4u8; 64])))
        .unwrap();
    let mut dc = vec![0u8; 64];
    let mut dd = vec![0u8; 64];
    let t_c = transfer_into(&pinned_store, c, &mut dc, StreamHandle(6), Some(0)).unwrap();
    let t_d = transfer_into(&pinned_store, d, &mut dd, StreamHandle(6), Some(0)).unwrap();
    pinned_store
        .synchronize_ticket(t_c.max(t_d), Some(0))
        .unwrap();
    assert_eq!(pinned_store.stats().num_pinned_entries, 2);

    gpu.set_fail_h2d_on_call(2);
    gpu.set_fail_stream_synchronize(true);
    let pinned_sync_failed = AtomicBool::new(false);
    // SAFETY: `dc` and `dd` are live writable 64B buffers.
    let pinned_res = unsafe {
        pinned_store.transfer_batch_to_gpu_checked(
            &[c, d],
            &[dc.as_mut_ptr() as usize, dd.as_mut_ptr() as usize],
            StreamHandle(6),
            Some(0),
            Some(&pinned_sync_failed),
        )
    };
    assert!(matches!(pinned_res, Err(LoaderError::Gpu(_))));
    assert!(pinned_sync_failed.load(Ordering::Acquire));

    gpu.set_fail_stream_synchronize(false);
    pinned_store.clear_idle().unwrap();
    assert_eq!(pinned_store.stats().num_pinned_entries, 2);

    // 3. Panic unwind on pageable H2D with failing stream sync must also signal
    //    `synchronize_failed` and leak the staging buffer / read lease via RAII.
    let unwind_store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 0,
            max_pageable_bytes: 4096,
            chunk_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();
    let p0 = unwind_store
        .register_entry(EntryBacking::Memory(Arc::new(vec![5u8; 64])))
        .unwrap();
    let p1 = unwind_store
        .register_entry(EntryBacking::Memory(Arc::new(vec![6u8; 64])))
        .unwrap();
    let mut dp0 = vec![0u8; 64];
    let mut dp1 = vec![0u8; 64];
    let call_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hook_count = Arc::clone(&call_count);
    gpu.set_h2d_hook(Some(Arc::new(move |_, _| {
        if hook_count.fetch_add(1, Ordering::AcqRel) == 1 {
            panic!("simulated H2D panic on second copy");
        }
    })));
    gpu.set_fail_stream_synchronize(true);
    let unwind_sync_failed = AtomicBool::new(false);
    let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `dp0` and `dp1` are live writable 64B buffers.
        unsafe {
            unwind_store.transfer_batch_to_gpu_checked(
                &[p0, p1],
                &[dp0.as_mut_ptr() as usize, dp1.as_mut_ptr() as usize],
                StreamHandle(7),
                Some(0),
                Some(&unwind_sync_failed),
            )
        }
    }));
    gpu.set_h2d_hook(None);
    gpu.set_fail_stream_synchronize(false);
    assert!(unwind_res.is_err());
    assert!(unwind_sync_failed.load(Ordering::Acquire));
}

#[test]
fn pageable_batch_never_merges_adjacent_destination_slices() {
    // Regression test (Miri-safe): two contiguous destination slices in a pageable batch must
    // still issue two distinct `copy_h2d_async` calls so distinct allocations that happen to be
    // adjacent in virtual memory never cross pointer-provenance or cudaMalloc boundaries.
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 0,
            max_pageable_bytes: 4096,
            chunk_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();
    let a = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 64])))
        .unwrap();
    let b = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 64])))
        .unwrap();
    let mut buf = [0u8; 128];
    let (left, right) = buf.split_at_mut(64);
    let h2d_before = gpu.stats().h2d_calls;
    let events_before = gpu.stats().events_recorded;
    // SAFETY: `left` and `right` are disjoint writable 64B buffers (split borrows with separate
    // Stacked Borrows tags; merging them into one 128B copy through `left` is UB under Miri!).
    let ticket = unsafe {
        store
            .transfer_batch_to_gpu(
                &[a, b],
                &[left.as_mut_ptr() as usize, right.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
            )
            .unwrap()
    };
    store.synchronize_ticket(ticket, Some(0)).unwrap();
    assert_eq!(gpu.stats().h2d_calls - h2d_before, 2);
    assert_eq!(gpu.stats().events_recorded - events_before, 1);
    assert_eq!(left, &[0x11u8; 64]);
    assert_eq!(right, &[0x22u8; 64]);
}

#[test]
fn reserve_pinned_with_limit_is_noop_at_zero_budget_and_preserves_latched_ceiling() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let zero_store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 0,
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let z = zero_store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xAB; SZ])))
        .unwrap();
    let stats_before = gpu.stats();
    zero_store.reserve_pinned_for(&[z], false);
    assert_eq!(
        gpu.stats().host_register_calls,
        stats_before.host_register_calls
    );
    assert_eq!(gpu.stats().event_queries, stats_before.event_queries);

    let capped_store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 4 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let w = capped_store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xCD; SZ])))
        .unwrap();
    gpu.set_fail_host_register(true);
    capped_store.reserve_pinned_for(&[w], true);
    let regs_after_fail = gpu.stats().host_register_calls;
    // Preserving the latched ceiling must skip doomed `register_host` retries.
    capped_store.reserve_pinned_for(&[w], false);
    assert_eq!(gpu.stats().host_register_calls, regs_after_fail);
    // Explicit reset (`reset_limit = true`) clears the ceiling and allows growth once unblocked.
    gpu.set_fail_host_register(false);
    capped_store.reserve_pinned_for(&[w], true);
    assert_eq!(capped_store.stats().pinned_reserved_bytes, SZ);
}

#[test]
fn transfer_batch_runs_distinct_devices_in_parallel() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = Arc::new(
        HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 32 * 1024,
                max_pageable_bytes: 0,
                chunk_bytes: 16 * 1024,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let id0 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x10; 256])))
        .unwrap();
    let id1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x20; 256])))
        .unwrap();

    // Two-party barrier inside H2D proves distinct devices run concurrently with proper DeviceGuard.
    let barrier = Arc::new(Barrier::new(2));
    let hook_barrier = Arc::clone(&barrier);
    let devices_seen = Arc::new(Mutex::new(Vec::new()));
    let hook_devices = Arc::clone(&devices_seen);
    gpu.set_h2d_hook(Some(Arc::new(move |device_id, _| {
        hook_devices.lock().push(device_id);
        hook_barrier.wait();
    })));

    let mut dst0 = vec![0u8; 256];
    let mut dst1 = vec![0u8; 256];
    let ptr0 = dst0.as_mut_ptr() as usize;
    let ptr1 = dst1.as_mut_ptr() as usize;
    let store0 = Arc::clone(&store);
    let store1 = Arc::clone(&store);

    let t0 = thread::spawn(move || {
        // SAFETY: `dst0` outlives `t0.join()`.
        unsafe { store0.transfer_batch_to_gpu(&[id0], &[ptr0], StreamHandle(1), Some(0)) }
    });
    let t1 = thread::spawn(move || {
        // SAFETY: `dst1` outlives `t1.join()`.
        unsafe { store1.transfer_batch_to_gpu(&[id1], &[ptr1], StreamHandle(2), Some(1)) }
    });
    t0.join().unwrap().unwrap();
    t1.join().unwrap().unwrap();
    assert_eq!(dst0, vec![0x10; 256]);
    assert_eq!(dst1, vec![0x20; 256]);
    let mut seen = devices_seen.lock().clone();
    seen.sort_unstable();
    assert_eq!(seen, vec![0, 1]);
}
