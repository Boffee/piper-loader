use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use parking_lot::{Condvar, Mutex};

use super::*;

struct TestGate {
    entered: Mutex<bool>,
    entered_cv: Condvar,
    released: Mutex<bool>,
    released_cv: Condvar,
}

impl TestGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            entered: Mutex::new(false),
            entered_cv: Condvar::new(),
            released: Mutex::new(false),
            released_cv: Condvar::new(),
        })
    }

    fn arrive_and_wait(&self) {
        {
            let mut flag = self.entered.lock();
            *flag = true;
            self.entered_cv.notify_all();
        }
        let mut open = self.released.lock();
        while !*open {
            self.released_cv.wait(&mut open);
        }
    }

    fn wait_entered(&self) {
        let mut flag = self.entered.lock();
        while !*flag {
            self.entered_cv.wait(&mut flag);
        }
    }

    fn release(&self) {
        let mut open = self.released.lock();
        *open = true;
        self.released_cv.notify_all();
    }
}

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
fn try_transfer_pinned_batch_returns_none_on_cold_and_ticket_on_warm_pinned() {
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

    let mut dst_a = vec![0u8; 2048];
    let mut dst_b = vec![0u8; 2048];
    let pointers = [dst_a.as_mut_ptr() as usize, dst_b.as_mut_ptr() as usize];

    // Cold pass: returns Ok(None) with zero H2D copies.
    let h2d_before = gpu.stats().h2d_calls;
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
    assert_eq!(cold, None);
    assert_eq!(gpu.stats().h2d_calls, h2d_before);

    // Populate pinned RAM via normal batch transfer.
    // SAFETY: `dst_a` and `dst_b` are live writable 2048B buffers.
    let cold_ticket = unsafe {
        store
            .transfer_batch_to_gpu(&[id_a, id_b], &pointers, StreamHandle(2), Some(0))
            .unwrap()
    };
    assert!(cold_ticket > 0);
    assert_eq!(dst_a, payload_a);
    assert_eq!(dst_b, payload_b);

    // Warm pinned pass: returns Ok(Some(ticket)) inline with zero disk reads.
    dst_a.fill(0);
    dst_b.fill(0);
    let reads_before = store.stats().disk_reads;
    // SAFETY: `dst_a` and `dst_b` are live writable 2048B buffers.
    let warm = unsafe {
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
    let warm_ticket = warm.expect("expected inline ticket on all-pinned warm pass");
    assert!(warm_ticket > cold_ticket);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(dst_a, payload_a);
    assert_eq!(dst_b, payload_b);
}

#[test]
fn transfer_batch_with_cancel_aborts_remaining_segments_and_syncs_stream() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    // Pinned budget smaller than the 16 KiB entry enables the 4 KiB IoBufferRing while rejecting
    // RAM admission, forcing 4 uncached 4 KiB bounce segments.
    let store = Arc::new(
        HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 4096,
                max_pageable_bytes: 0,
                chunk_bytes: 4096,
                num_io_buffers: 2,
                io_buffer_bytes: 4096,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let payload: Vec<u8> = (0..16 * 1024usize).map(|i| (i & 0xFF) as u8).collect();
    let id = store
        .register_entry(EntryBacking::Memory(Arc::new(payload)))
        .unwrap();

    let mut dst = vec![0u8; 16 * 1024];
    let dst_ptr = dst.as_mut_ptr() as usize;
    let gate = TestGate::new();
    let hook_gate = Arc::clone(&gate);
    let calls = Arc::new(AtomicUsize::new(0));
    let hook_calls = Arc::clone(&calls);
    gpu.set_h2d_hook(Some(Arc::new(move |_, _| {
        if hook_calls.fetch_add(1, Ordering::AcqRel) == 0 {
            hook_gate.arrive_and_wait();
        }
    })));

    let cancel = Arc::new(AtomicBool::new(false));
    let sync_failed = Arc::new(AtomicBool::new(false));
    let worker_store = Arc::clone(&store);
    let worker_cancel = Arc::clone(&cancel);
    let worker_sync_failed = Arc::clone(&sync_failed);
    let handle = thread::spawn(move || {
        // SAFETY: `dst` outlives `handle.join()`.
        unsafe {
            worker_store.transfer_batch_to_gpu_with_cancel(
                &[id],
                &[dst_ptr],
                StreamHandle(3),
                None,
                Some(worker_cancel.as_ref()),
                Some(worker_sync_failed.as_ref()),
            )
        }
    });

    gate.wait_entered();
    let syncs_before = gpu.stats().stream_synchronizations;
    cancel.store(true, Ordering::Release);
    gate.release();

    let err = handle.join().unwrap().unwrap_err();
    assert!(matches!(err, LoaderError::State(_)));
    assert!(!sync_failed.load(Ordering::Acquire));
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert!(gpu.stats().stream_synchronizations > syncs_before);
}

#[cfg_attr(
    miri,
    ignore = "intentionally leaks bounce/pinned spans on synchronize_stream failure (leak-over-UAF)"
)]
#[test]
fn transfer_batch_with_cancel_reports_sync_failure_and_leaks_active_buffers() {
    // 1. Cold bounce-ring batch: mid-batch H2D + stream sync failure poisons the bounce slot so
    //    `clear_idle()` never drops the bounce ring and subsequent writes never overwrite it.
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 16 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * 1024,
            num_io_buffers: 1,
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
    let ptrs = [da.as_mut_ptr() as usize, db.as_mut_ptr() as usize];
    gpu.set_fail_h2d_on_call(2);
    gpu.set_fail_stream_synchronize(true);
    let sync_failed = AtomicBool::new(false);
    // SAFETY: `da` and `db` are live writable 64B buffers.
    let res = unsafe {
        store.transfer_batch_to_gpu_with_cancel(
            &[a, b],
            &ptrs,
            StreamHandle(5),
            Some(0),
            None,
            Some(&sync_failed),
        )
    };
    assert!(matches!(res, Err(LoaderError::Gpu(_))));
    assert!(sync_failed.load(Ordering::Acquire));
    store.clear_idle().unwrap();
    assert!(store.stats().io_buffer_reserved_bytes > 0);
    gpu.set_fail_stream_synchronize(false);
    let c = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![3u8; 64])))
        .unwrap();
    // SAFETY: `da` is a live writable 64B buffer.
    let poisoned = unsafe {
        store.transfer_batch_to_gpu(&[c], &[da.as_mut_ptr() as usize], StreamHandle(5), Some(0))
    };
    assert!(matches!(poisoned, Err(LoaderError::State(_))));

    // 2. Warm pinned batch: mid-batch H2D + stream sync failure leaks remaining `EntryReadLease`s
    //    so `clear_idle()` never evicts or frees pinned spans under live DMA.
    let gpu2 = Arc::new(FakeGpuRuntime::new());
    let store2 = HostStore::new(
        gpu2.clone(),
        HostStoreConfig {
            max_pinned_bytes: 16 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * 1024,
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();
    let p1 = store2
        .register_entry(EntryBacking::Memory(Arc::new(vec![4u8; 64])))
        .unwrap();
    let p2 = store2
        .register_entry(EntryBacking::Memory(Arc::new(vec![5u8; 64])))
        .unwrap();
    // SAFETY: `da` and `db` are live writable 64B buffers.
    unsafe {
        store2
            .transfer_batch_to_gpu(&[p1, p2], &ptrs, StreamHandle(6), Some(0))
            .unwrap();
    }
    assert_eq!(store2.stats().num_pinned_entries, 2);
    gpu2.set_fail_h2d_on_call(2);
    gpu2.set_fail_stream_synchronize(true);
    let sync_failed2 = AtomicBool::new(false);
    // SAFETY: `da` and `db` are live writable 64B buffers.
    let res2 = unsafe {
        store2.try_transfer_pinned_batch_to_gpu(
            &[p1, p2],
            &ptrs,
            StreamHandle(6),
            Some(0),
            Some(&sync_failed2),
        )
    };
    assert!(matches!(res2, Err(LoaderError::Gpu(_))));
    assert!(sync_failed2.load(Ordering::Acquire));
    store2.clear_idle().unwrap();
    assert_eq!(store2.stats().num_pinned_entries, 2);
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
