use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use parking_lot::Mutex;

use super::*;

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn transfer_batch_packs_small_cold_entries_and_preserves_inter_tensor_sentinels() {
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
            num_io_buffers: 2,
            io_buffer_bytes: 8192,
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
    // All 12 cold entries pack into one 8 KiB bounce slot -> 1 single TicketRing stamp!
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
fn host_prefetch_is_gpu_api_free_and_skips_warm_pinned_entries() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 32 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * 1024,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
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

    // Cold pass: starts background host read-ahead with ZERO GPU API calls.
    let stats_before = gpu.stats();
    let prefetch = store
        .start_host_prefetch(&[id_a, id_b])
        .unwrap()
        .expect("expected HostPrefetch on cold miss");
    assert!(!prefetch.is_closed());
    let stats_during = gpu.stats();
    assert_eq!(stats_during.h2d_calls, stats_before.h2d_calls);
    assert_eq!(stats_during.events_recorded, stats_before.events_recorded);
    assert_eq!(
        stats_during.stream_synchronizations,
        stats_before.stream_synchronizations
    );
    assert_eq!(
        stats_during.host_register_calls,
        stats_before.host_register_calls
    );

    let mut dst_a = vec![0u8; 2048];
    let mut dst_b = vec![0u8; 2048];
    let pointers = [dst_a.as_mut_ptr() as usize, dst_b.as_mut_ptr() as usize];
    // SAFETY: `dst_a` and `dst_b` are live writable 2048B buffers.
    let cold_ticket = unsafe {
        store
            .transfer_batch_to_gpu_with_prefetch(
                &[id_a, id_b],
                &pointers,
                StreamHandle(2),
                Some(0),
                Some(&prefetch),
                None,
            )
            .unwrap()
    };
    assert!(prefetch.is_closed());
    assert!(cold_ticket > 0);
    assert_eq!(dst_a, payload_a);
    assert_eq!(dst_b, payload_b);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // Warm pinned pass: returns None immediately without spawning any worker thread.
    assert!(store.start_host_prefetch(&[id_a, id_b]).unwrap().is_none());
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn host_prefetch_streams_oversized_uncached_entry_and_closes_without_gpu_calls() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("oversized.bin");
    let payload: Vec<u8> = (0..16 * 1024usize)
        .map(|i| ((i * 17 + 5) & 0xFF) as u8)
        .collect();
    File::create(&path).unwrap().write_all(&payload).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&path).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    // Pinned budget smaller than the 16 KiB entry forces 4 x 4 KiB uncached slices across a
    // channel of depth 2 (exercising backpressure and intra-entry streaming).
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 0,
            chunk_bytes: 4096,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: true,
        },
    )
    .unwrap();
    let id = store
        .register_entry(EntryBacking::File {
            fingerprint: fp,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: payload.len(),
        })
        .unwrap();

    // Closing an unconsumed HostPrefetch while parked on channel backpressure makes ZERO GPU calls.
    let unconsumed = store
        .start_host_prefetch(&[id])
        .unwrap()
        .expect("expected HostPrefetch");
    let stats_before = gpu.stats();
    unconsumed.close();
    assert!(unconsumed.is_closed());
    let stats_after = gpu.stats();
    assert_eq!(stats_after.h2d_calls, stats_before.h2d_calls);
    assert_eq!(
        stats_after.stream_synchronizations,
        stats_before.stream_synchronizations
    );
    assert_eq!(
        stats_after.event_synchronizations,
        stats_before.event_synchronizations
    );

    // Consuming a streamed oversized HostPrefetch transfers exact bytes across 4 slices.
    let prefetch = store
        .start_host_prefetch(&[id])
        .unwrap()
        .expect("expected HostPrefetch");
    let mut dst = vec![0u8; payload.len()];
    // SAFETY: `dst` is a live writable 16 KiB buffer.
    let ticket = unsafe {
        store
            .transfer_batch_to_gpu_with_prefetch(
                &[id],
                &[dst.as_mut_ptr() as usize],
                StreamHandle(3),
                Some(0),
                Some(&prefetch),
                None,
            )
            .unwrap()
    };
    store.synchronize_ticket(ticket, Some(0)).unwrap();
    assert_eq!(dst, payload);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn host_prefetch_admits_oversized_entry_with_exact_disk_read_stats() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("oversized_admit.bin");
    let payload: Vec<u8> = (0..16 * 1024usize)
        .map(|i| ((i * 29 + 3) & 0xFF) as u8)
        .collect();
    File::create(&path).unwrap().write_all(&payload).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&path).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    // `io_buffer_bytes = 4096` forces 4 streamed slices while `max_pinned_bytes = 64 KiB`
    // admits the assembled 16 KiB entry into pinned RAM.
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 64 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 32 * 1024,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: true,
        },
    )
    .unwrap();
    let id = store
        .register_entry(EntryBacking::File {
            fingerprint: fp,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: payload.len(),
        })
        .unwrap();

    let prefetch = store
        .start_host_prefetch(&[id])
        .unwrap()
        .expect("expected HostPrefetch");
    let mut dst = vec![0u8; payload.len()];
    // SAFETY: `dst` is a live writable 16 KiB buffer.
    let ticket = unsafe {
        store
            .transfer_batch_to_gpu_with_prefetch(
                &[id],
                &[dst.as_mut_ptr() as usize],
                StreamHandle(4),
                Some(0),
                Some(&prefetch),
                None,
            )
            .unwrap()
    };
    store.synchronize_ticket(ticket, Some(0)).unwrap();
    assert_eq!(dst, payload);
    let stats = store.stats();
    assert_eq!(stats.num_pinned_entries, 1);
    assert_eq!(stats.disk_reads, 1);
    assert_eq!(stats.pinned_hits, 0);
}

#[test]
fn host_prefetch_close_releases_cache_and_fallback_handles_closed_or_mismatched() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 16 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * 1024,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();
    let id_a = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 2048])))
        .unwrap();
    let id_b = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 2048])))
        .unwrap();
    let id_c = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x33u8; 2048])))
        .unwrap();

    // Passing a closed HostPrefetch or a mismatched HostPrefetch falls back cleanly.
    let closed_prefetch = store.start_host_prefetch(&[id_a]).unwrap().unwrap();
    closed_prefetch.close();
    let mismatched_prefetch = store.start_host_prefetch(&[id_c]).unwrap().unwrap();
    let mut dst_a = vec![0u8; 2048];
    let mut dst_b = vec![0u8; 2048];
    // SAFETY: `dst_a` and `dst_b` are live writable 2048B buffers.
    unsafe {
        store
            .transfer_batch_to_gpu_with_prefetch(
                &[id_a],
                &[dst_a.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
                Some(&closed_prefetch),
                None,
            )
            .unwrap();
        store
            .transfer_batch_to_gpu_with_prefetch(
                &[id_b],
                &[dst_b.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
                Some(&mismatched_prefetch),
                None,
            )
            .unwrap();
    }
    assert_eq!(dst_a, vec![0x11u8; 2048]);
    assert_eq!(dst_b, vec![0x22u8; 2048]);
    assert!(mismatched_prefetch.is_closed());
    assert_eq!(store.stats().num_pinned_entries, 2);

    // A closed HostPrefetch must not pin RamCache chunks alive after HostStore drops.
    let kept_closed = store.start_host_prefetch(&[id_c]).unwrap().unwrap();
    kept_closed.close();
    drop(store);
    let stats_after_store_drop = gpu.stats();
    assert!(stats_after_store_drop.host_register_calls >= 2);
    assert_eq!(
        stats_after_store_drop.host_unregister_calls, stats_after_store_drop.host_register_calls,
        "closed HostPrefetch retained RamCache pinned chunks after HostStore dropped"
    );
    drop((closed_prefetch, mismatched_prefetch, kept_closed));
}

#[cfg_attr(miri, ignore = "intentionally leaks active buffers on sync failure")]
#[test]
fn transfer_batch_reports_sync_failure_and_leaks_active_buffers() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 16 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * 1024,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();
    let a = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![1u8; 64])))
        .unwrap();
    let b = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![2u8; 64])))
        .unwrap();
    let mut da = vec![0u8; 64];
    let mut db = vec![0u8; 64];
    gpu.set_fail_h2d_on_call(2);
    gpu.set_fail_stream_synchronize(true);
    let sync_failed = AtomicBool::new(false);
    // SAFETY: `da` and `db` are live writable 64B buffers.
    let res = unsafe {
        store.transfer_batch_to_gpu_with_prefetch(
            &[a, b],
            &[da.as_mut_ptr() as usize, db.as_mut_ptr() as usize],
            StreamHandle(5),
            Some(0),
            None,
            Some(&sync_failed),
        )
    };
    assert!(matches!(res, Err(LoaderError::Gpu(_))));
    assert!(sync_failed.load(Ordering::Acquire));

    // After stream sync failure on a bounce slot, the poisoned bounce ring must stay non-idle.
    gpu.set_fail_stream_synchronize(false);
    let bounce_before = store.stats().io_buffer_reserved_bytes;
    store.clear_idle().unwrap();
    assert_eq!(store.stats().io_buffer_reserved_bytes, bounce_before);

    // Pinned batch H2D failure + stream sync failure must keep `active_readers > 0` so
    // `clear_idle()` cannot evict pinned spans while GPU DMA may still read them.
    let c = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![3u8; 64])))
        .unwrap();
    let d = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![4u8; 64])))
        .unwrap();
    let mut dc = vec![0u8; 64];
    let mut dd = vec![0u8; 64];
    let t_c = transfer_into(&store, c, &mut dc, StreamHandle(6), Some(0)).unwrap();
    let t_d = transfer_into(&store, d, &mut dd, StreamHandle(6), Some(0)).unwrap();
    store.synchronize_ticket(t_c.max(t_d), Some(0)).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 2);

    gpu.set_fail_h2d_on_call(2);
    gpu.set_fail_stream_synchronize(true);
    let pinned_sync_failed = AtomicBool::new(false);
    // SAFETY: `dc` and `dd` are live writable 64B buffers.
    let pinned_res = unsafe {
        store.transfer_batch_to_gpu_with_prefetch(
            &[c, d],
            &[dc.as_mut_ptr() as usize, dd.as_mut_ptr() as usize],
            StreamHandle(6),
            Some(0),
            None,
            Some(&pinned_sync_failed),
        )
    };
    assert!(matches!(pinned_res, Err(LoaderError::Gpu(_))));
    assert!(pinned_sync_failed.load(Ordering::Acquire));

    gpu.set_fail_stream_synchronize(false);
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 2);
}

#[test]
fn transfer_batch_with_prefetch_runs_distinct_devices_in_parallel() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = Arc::new(
        HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 32 * 1024,
                max_pageable_bytes: 0,
                chunk_bytes: 16 * 1024,
                num_io_buffers: 2,
                io_buffer_bytes: 4096,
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

    let p0 = store.start_host_prefetch(&[id0]).unwrap();
    let p1 = store.start_host_prefetch(&[id1]).unwrap();
    let mut dst0 = vec![0u8; 256];
    let mut dst1 = vec![0u8; 256];
    let ptr0 = dst0.as_mut_ptr() as usize;
    let ptr1 = dst1.as_mut_ptr() as usize;
    let store0 = Arc::clone(&store);
    let store1 = Arc::clone(&store);

    let t0 = thread::spawn(move || {
        // SAFETY: `dst0` outlives `t0.join()`.
        unsafe {
            store0.transfer_batch_to_gpu_with_prefetch(
                &[id0],
                &[ptr0],
                StreamHandle(1),
                Some(0),
                p0.as_ref(),
                None,
            )
        }
    });
    let t1 = thread::spawn(move || {
        // SAFETY: `dst1` outlives `t1.join()`.
        unsafe {
            store1.transfer_batch_to_gpu_with_prefetch(
                &[id1],
                &[ptr1],
                StreamHandle(2),
                Some(1),
                p1.as_ref(),
                None,
            )
        }
    });
    t0.join().unwrap().unwrap();
    t1.join().unwrap().unwrap();
    assert_eq!(dst0, vec![0x10; 256]);
    assert_eq!(dst1, vec![0x20; 256]);
    let mut seen = devices_seen.lock().clone();
    seen.sort_unstable();
    assert_eq!(seen, vec![0, 1]);
}

#[test]
fn host_prefetch_rejects_foreign_store_handle_without_corrupting_destination() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let config = HostStoreConfig {
        max_pinned_bytes: 16 * 1024,
        max_pageable_bytes: 0,
        chunk_bytes: 16 * 1024,
        num_io_buffers: 2,
        io_buffer_bytes: 4096,
        direct_io: false,
    };
    let store_a = HostStore::new(gpu.clone(), config.clone()).unwrap();
    let store_b = HostStore::new(gpu, config).unwrap();

    // Both stores assign EntryId(1) to same-sized entries with distinct payloads.
    let id_a = store_a
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xAAu8; 2048])))
        .unwrap();
    let id_b = store_b
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xBBu8; 2048])))
        .unwrap();
    assert_eq!(id_a, id_b);

    let prefetch_a = store_a.start_host_prefetch(&[id_a]).unwrap().unwrap();
    let mut dst_b = vec![0u8; 2048];
    // SAFETY: `dst_b` is a live writable 2048B buffer.
    let res = unsafe {
        store_b.transfer_batch_to_gpu_with_prefetch(
            &[id_b],
            &[dst_b.as_mut_ptr() as usize],
            StreamHandle(1),
            Some(0),
            Some(&prefetch_a),
            None,
        )
    };
    assert!(matches!(res, Err(LoaderError::InvalidArgument(_))));
    assert!(
        dst_b.iter().all(|&b| b == 0),
        "foreign HostPrefetch corrupted destination buffer"
    );
    assert_eq!(store_b.stats().num_pinned_entries, 0);
    assert!(
        !prefetch_a.is_closed(),
        "foreign transfer must not consume or close another store's HostPrefetch"
    );

    // Originating store can still consume its own handle cleanly.
    let mut dst_a = vec![0u8; 2048];
    // SAFETY: `dst_a` is a live writable 2048B buffer.
    unsafe {
        store_a
            .transfer_batch_to_gpu_with_prefetch(
                &[id_a],
                &[dst_a.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
                Some(&prefetch_a),
                None,
            )
            .unwrap();
    }
    assert_eq!(dst_a, vec![0xAAu8; 2048]);
    assert!(prefetch_a.is_closed());
}
