use super::*;
use crate::gpu_ffi::StreamHandle;
use crate::host_store::EntryBacking;
use crate::host_store::ram_cache::EntryReadLease;

#[test]
fn mailbox_drain_bounds_and_non_idle_state_delete() {
    let (_rt, store) = make_store(64 * 1024, 0);
    let state_map = Arc::new(HostStateMap::new(Arc::clone(&store), 4, 4096).unwrap());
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
    // SAFETY: Validation rejects before any pointer dereference.
    let bad_size = unsafe {
        stager.simulate_gpu_exchange(
            tag,
            &[0],
            &[],
            [0; 4],
            &[8192],
            &[vec![dst.as_mut_ptr() as usize]],
            &[],
        )
    };
    assert!(bad_size.is_err());
    // SAFETY: Validation rejects before any pointer dereference.
    let bad_ptrs = unsafe {
        stager.simulate_gpu_exchange(tag, &[0, 1], &[], [0; 4], &[4096], &[vec![0]], &[])
    };
    assert!(bad_ptrs.is_err());
    assert!(stager.validate_status().is_ok());

    let payload = vec![0x3Cu8; 4096];
    assert!(state_map.put_bytes(0, &payload, false).unwrap());
    assert!(!state_map.put_bytes(0, &payload, false).unwrap());
    // SAFETY: `dst` is a live writable 4096-byte CPU buffer on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[0],
                &[],
                [1, 0, 0, 0],
                &[4096],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(dst, payload);
    stager.drain().unwrap();
    assert_eq!(state_map.num_entries(), 0);
    stager.close().unwrap();

    let map_non_idle = Arc::new(HostStateMap::new(Arc::clone(&store), 2, 4096).unwrap());
    map_non_idle.put_bytes(0, &payload, false).unwrap();
    let eid = map_non_idle.first_slab_entry_id().expect("live state slab");
    {
        let _pin;
        {
            let mut guard = store.cache().lock();
            _pin = EntryReadLease::acquire(store.cache(), &mut guard, eid);
        }
        map_non_idle.clear();
        assert_eq!(store.stats().num_state_entries, 0);
        assert_eq!(store.stats().state_used_bytes, 0);
    }
    store.clear_idle().unwrap();
    assert_eq!(store.stats().pinned_used_bytes, 0);
}

#[test]
fn mailbox_multi_state_maps_linux_zero_pageable_reserve_cumulatively() {
    let (_rt, store) = make_store(64 * 1024, 0);
    let map1 = Arc::new(HostStateMap::new(Arc::clone(&store), 2, 4096).unwrap());
    let map2 = Arc::new(HostStateMap::new(Arc::clone(&store), 2, 4096).unwrap());
    map1.set_pinned_reservation(2);
    map2.set_pinned_reservation(2);
    assert_eq!(store.stats().pinned_reserved_bytes, 4 * 4096);

    // `clear_idle()` must not drop pre-reserved empty slabs while maps hold live reservations.
    store.clear_idle().unwrap();
    assert_eq!(store.stats().pinned_reserved_bytes, 4 * 4096);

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
    let tag1 = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&map1),
        })
        .unwrap();
    let tag2 = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&map2),
        })
        .unwrap();

    let p1 = vec![0x11u8; 4096];
    let p2 = vec![0x22u8; 4096];
    // SAFETY: `p1` and `p2` are live 4096-byte CPU buffers on `FakeGpuRuntime`.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag1,
                &[],
                &[0, 1],
                [0; 4],
                &[4096],
                &[],
                &[vec![p1.as_ptr() as usize, p2.as_ptr() as usize]],
            )
            .unwrap();
        stager
            .simulate_gpu_exchange(
                tag2,
                &[],
                &[0, 1],
                [0; 4],
                &[4096],
                &[],
                &[vec![p1.as_ptr() as usize, p2.as_ptr() as usize]],
            )
            .unwrap();
    }
    assert_eq!(map1.num_entries(), 2);
    assert_eq!(map2.num_entries(), 2);
    stager.close().unwrap();

    // Dropping both maps releases both state entries and pinned reservations cleanly.
    drop(map1);
    drop(map2);
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_state_entries, 0);
    assert_eq!(store.stats().pinned_reserved_bytes, 0);
}

#[test]
fn state_reservation_edge_cases_budgets_multislab_reload_writing_and_leaked_clear() {
    // 1. `clear_idle` trims excess empty weight slabs while keeping active state reservation;
    //    `set_budgets` keeps/re-reserves active state slabs on Linux (`max_pageable_bytes=0`).
    let rt = Arc::new(FakeGpuRuntime::new());
    let store = Arc::new(
        HostStore::new(
            rt,
            HostStoreConfig {
                max_pinned_bytes: 128 * 1024,
                max_pageable_bytes: 0,
                chunk_bytes: 32 * 1024,
                num_io_buffers: 2,
                io_buffer_bytes: 4096,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let big_w = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 32 * 1024])))
        .unwrap();
    let mut tmp_w = vec![0u8; 32 * 1024];
    // SAFETY: `tmp_w` is a live writable buffer matching `big_w`.
    unsafe {
        let tk = store
            .transfer_batch_to_gpu(
                &[big_w],
                &[tmp_w.as_mut_ptr() as usize],
                StreamHandle(1),
                Some(0),
            )
            .unwrap();
        store.synchronize_ticket(tk, Some(0)).unwrap();
    }
    let map = Arc::new(HostStateMap::new(Arc::clone(&store), 2, 4096).unwrap());
    map.set_pinned_reservation(2); // allocates 8 KiB slab alongside 32 KiB weight slab
    assert!(store.stats().pinned_reserved_bytes >= 40 * 1024);

    // `clear_idle` drops the 32 KiB weight + trims the 32 KiB slab while keeping the 8 KiB state slab!
    store.clear_idle().unwrap();
    assert_eq!(store.stats().pinned_reserved_bytes, 8 * 1024);

    // `set_budgets` preserves / re-reserves active state slabs so worker eviction never OOMs.
    store.set_budgets(64 * 1024, 0).unwrap();
    assert!(store.stats().pinned_reserved_bytes >= 8 * 1024);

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
            state_map: Arc::clone(&map),
        })
        .unwrap();
    let p0 = vec![0xA1u8; 4096];
    let p1 = vec![0xB2u8; 4096];
    // SAFETY: `p0` and `p1` are live 4096-byte buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[],
                &[0, 1],
                [0; 4],
                &[4096],
                &[],
                &[vec![p0.as_ptr() as usize, p1.as_ptr() as usize]],
            )
            .unwrap();
    }
    assert_eq!(map.num_entries(), 2);
    stager.close().unwrap();

    // 2. Multi-slab undersized empty-slab reclaim: max_pinned=16 KiB, two empty 4 KiB slabs
    //    (headroom=8 KiB) + StateMap needing two 8 KiB entries trims BOTH 4 KiB slabs.
    let rt2 = Arc::new(FakeGpuRuntime::new());
    let store2 = Arc::new(
        HostStore::new(
            rt2,
            HostStoreConfig {
                max_pinned_bytes: 16 * 1024,
                max_pageable_bytes: 0,
                chunk_bytes: 8 * 1024,
                num_io_buffers: 2,
                io_buffer_bytes: 4096,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let s1 = store2
        .register_entry(EntryBacking::Memory(Arc::new(vec![1u8; 4096])))
        .unwrap();
    let s2 = store2
        .register_entry(EntryBacking::Memory(Arc::new(vec![2u8; 4096])))
        .unwrap();
    // Reserve two separate 4 KiB slabs, then unregister so both sit empty.
    store2.reserve_pinned_for(&[s1]);
    let mut b4 = vec![0u8; 4096];
    // SAFETY: `b4` is live writable 4 KiB.
    unsafe {
        let tk = store2
            .transfer_batch_to_gpu(&[s1], &[b4.as_mut_ptr() as usize], StreamHandle(1), Some(0))
            .unwrap();
        store2.synchronize_ticket(tk, Some(0)).unwrap();
    }
    store2.reserve_pinned_for(&[s2]);
    store2.unregister_entry(s1).unwrap();
    store2.unregister_entry(s2).unwrap();
    assert_eq!(store2.stats().pinned_reserved_bytes, 8 * 1024);

    let map2 = Arc::new(HostStateMap::new(Arc::clone(&store2), 2, 8 * 1024).unwrap());
    map2.set_pinned_reservation(2);
    assert_eq!(store2.stats().pinned_reserved_bytes, 16 * 1024);
    let stager2 = MailboxStager::new(
        Arc::clone(&store2),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![8 * 1024],
            max_bounce_entries: 4,
            enable_evict: true,
        },
    )
    .unwrap();
    let tag2 = stager2
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&map2),
        })
        .unwrap();
    let e0 = vec![0x33u8; 8 * 1024];
    let e1 = vec![0x44u8; 8 * 1024];
    // SAFETY: `e0` and `e1` are live 8 KiB buffers.
    unsafe {
        stager2
            .simulate_gpu_exchange(
                tag2,
                &[],
                &[0, 1],
                [0; 4],
                &[8 * 1024],
                &[],
                &[vec![e0.as_ptr() as usize, e1.as_ptr() as usize]],
            )
            .unwrap();
    }
    assert_eq!(map2.num_entries(), 2);
    stager2.close().unwrap();
}

#[test]
fn state_reload_compaction_and_leaked_clear_safety() {
    // 3. Reloaded cooled state entries with active reservation are NOT double-counted or demoted.
    let (_rt3, store3) = make_store(16 * 1024, 16 * 1024);
    let map3 = Arc::new(HostStateMap::new(Arc::clone(&store3), 4, 4096).unwrap());
    map3.put_bytes(0, &[0x7Au8; 4096], true).unwrap();
    map3.put_bytes(1, &[0x7Bu8; 4096], true).unwrap();
    map3.cool_all();
    // Reload with active reservation for all 4 entries -> must reserve 16 KiB (not 8 KiB!).
    map3.set_pinned_reservation(4);
    assert_eq!(store3.stats().pinned_reserved_bytes, 16 * 1024);
    assert_eq!(store3.stats().demotions, 0);

    // 4. Step-boundary sparse delete compacts multi-slab slack and frees emptied slabs.
    let (_rt4, store4) = make_store(128 * 1024, 0);
    let map4 = Arc::new(HostStateMap::new(Arc::clone(&store4), 8, 4096).unwrap());
    let mut batch_a = Vec::with_capacity(4 * 4096);
    let mut batch_b = Vec::with_capacity(4 * 4096);
    for i in 0..4u8 {
        batch_a.extend(std::iter::repeat_n(i + 1, 4096));
        batch_b.extend(std::iter::repeat_n(i + 5, 4096));
    }
    map4.put_batch(&[0, 1, 2, 3], &batch_a, false).unwrap();
    map4.put_batch(&[4, 5, 6, 7], &batch_b, false).unwrap();
    assert_eq!(map4.num_entries(), 8);
    assert_eq!(map4.num_live_slabs(), 2);
    assert_eq!(store4.stats().num_pinned_entries, 2);

    // Delete 2 entries from each 4-slot slab -> sparse compaction packs the 4 survivors into 1 slab!
    map4.delete(&[0, 2, 4, 6]);
    assert_eq!(map4.num_entries(), 4);
    assert_eq!(map4.num_live_slabs(), 1);
    assert_eq!(store4.stats().num_pinned_entries, 1);
    assert_eq!(store4.stats().num_state_entries, 4);
    assert_eq!(store4.stats().state_used_bytes, 16 * 1024);
    let mut check = vec![0u8; 4096];
    for (id, expected_byte) in [(1, 2u8), (3, 4u8), (5, 6u8), (7, 8u8)] {
        assert!(map4.read_bytes_into(id, &mut check).unwrap());
        assert_eq!(check, vec![expected_byte; 4096]);
    }
    map4.clear();

    // 5. `HostStateMap::clear()` never spin-hangs even if a slab has a leaked active reader.
    let (_rt5, store5) = make_store(8 * 1024, 0);
    let map5 = Arc::new(HostStateMap::new(Arc::clone(&store5), 2, 4096).unwrap());
    map5.put_bytes(0, &[0x55u8; 4096], false).unwrap();
    let eid = map5.first_slab_entry_id().expect("live state slab");
    let pin = {
        let mut guard = store5.cache().lock();
        EntryReadLease::acquire(store5.cache(), &mut guard, eid)
    };
    map5.clear();
    assert_eq!(map5.num_entries(), 0);
    assert_eq!(store5.stats().num_state_entries, 0);
    // Span remains pinned while reader is held (leak-over-UAF), then drops cleanly once released.
    assert_eq!(store5.stats().pinned_used_bytes, 4096);
    drop(pin);
    store5.clear_idle().unwrap();
    assert_eq!(store5.stats().pinned_used_bytes, 0);
}

struct GatedSyncRuntime {
    inner: Arc<FakeGpuRuntime>,
    entered: std::sync::Mutex<bool>,
    entered_cv: std::sync::Condvar,
    release: std::sync::Mutex<bool>,
    release_cv: std::sync::Condvar,
    sync_finished: AtomicBool,
}

impl GatedSyncRuntime {
    fn new(inner: Arc<FakeGpuRuntime>) -> Self {
        Self {
            inner,
            entered: std::sync::Mutex::new(false),
            entered_cv: std::sync::Condvar::new(),
            release: std::sync::Mutex::new(false),
            release_cv: std::sync::Condvar::new(),
            sync_finished: AtomicBool::new(false),
        }
    }
    fn wait_entered(&self) {
        let mut g = self.entered.lock().unwrap();
        while !*g {
            g = self.entered_cv.wait(g).unwrap();
        }
    }
    fn release_sync(&self) {
        let mut g = self.release.lock().unwrap();
        *g = true;
        self.release_cv.notify_all();
    }
}

impl GpuRuntime for GatedSyncRuntime {
    fn backend(&self) -> crate::gpu_ffi::GpuBackendKind {
        self.inner.backend()
    }
    unsafe fn register_host(&self, pointer: *mut u8, size_bytes: usize) -> Result<()> {
        // SAFETY: Delegates directly to `FakeGpuRuntime`.
        unsafe { self.inner.register_host(pointer, size_bytes) }
    }
    unsafe fn register_mapped_host(&self, pointer: *mut u8, size_bytes: usize) -> Result<bool> {
        // SAFETY: Delegates directly to `FakeGpuRuntime`.
        unsafe { self.inner.register_mapped_host(pointer, size_bytes) }
    }
    unsafe fn unregister_host(&self, pointer: *mut u8) -> Result<()> {
        // SAFETY: Delegates directly to `FakeGpuRuntime`.
        unsafe { self.inner.unregister_host(pointer) }
    }
    unsafe fn copy_h2d_async(
        &self,
        destination_gpu_pointer: usize,
        source_host_pointer: *const u8,
        size_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Delegates directly to `FakeGpuRuntime`.
        unsafe {
            self.inner.copy_h2d_async(
                destination_gpu_pointer,
                source_host_pointer,
                size_bytes,
                stream,
            )
        }
    }
    fn create_event(&self) -> Result<crate::gpu_ffi::EventHandle> {
        self.inner.create_event()
    }
    fn destroy_event(&self, event: crate::gpu_ffi::EventHandle) -> Result<()> {
        self.inner.destroy_event(event)
    }
    fn record_event(&self, event: crate::gpu_ffi::EventHandle, stream: StreamHandle) -> Result<()> {
        self.inner.record_event(event, stream)
    }
    fn is_event_complete(&self, event: crate::gpu_ffi::EventHandle) -> Result<bool> {
        self.inner.is_event_complete(event)
    }
    fn synchronize_event(&self, event: crate::gpu_ffi::EventHandle) -> Result<()> {
        self.inner.synchronize_event(event)
    }
    fn wait_stream_event(
        &self,
        stream: StreamHandle,
        event: crate::gpu_ffi::EventHandle,
    ) -> Result<()> {
        self.inner.wait_stream_event(stream, event)
    }
    fn synchronize_stream(&self, stream: StreamHandle) -> Result<()> {
        self.inner.synchronize_stream(stream)
    }
    fn is_stream_complete(&self, stream: StreamHandle) -> Result<bool> {
        self.inner.is_stream_complete(stream)
    }
    fn is_stream_capturing(&self, stream: StreamHandle) -> Result<bool> {
        self.inner.is_stream_capturing(stream)
    }
    fn get_device(&self) -> Result<i32> {
        self.inner.get_device()
    }
    fn set_device(&self, device_id: i32) -> Result<()> {
        self.inner.set_device(device_id)
    }
    fn synchronize_device(&self, device_id: i32) -> Result<()> {
        {
            let mut g = self.entered.lock().unwrap();
            *g = true;
            self.entered_cv.notify_all();
        }
        {
            let mut g = self.release.lock().unwrap();
            while !*g {
                g = self.release_cv.wait(g).unwrap();
            }
        }
        let res = self.inner.synchronize_device(device_id);
        self.sync_finished.store(true, Ordering::Release);
        res
    }
    fn can_access_peer(&self, device_id: i32, peer_device_id: i32) -> Result<bool> {
        self.inner.can_access_peer(device_id, peer_device_id)
    }
    fn enable_peer_access(&self, device_id: i32, peer_device_id: i32) -> Result<()> {
        self.inner.enable_peer_access(device_id, peer_device_id)
    }
    unsafe fn allocate_mapped_host(&self, size_bytes: usize) -> Result<*mut u8> {
        // SAFETY: Delegates directly to `FakeGpuRuntime`.
        unsafe { self.inner.allocate_mapped_host(size_bytes) }
    }
    unsafe fn free_mapped_host(&self, pointer: *mut u8, size_bytes: usize) -> Result<()> {
        // SAFETY: Delegates directly to `FakeGpuRuntime`.
        unsafe { self.inner.free_mapped_host(pointer, size_bytes) }
    }
    unsafe fn get_mapped_device_pointer(
        &self,
        host_pointer: *mut u8,
        device_id: i32,
    ) -> Result<usize> {
        // SAFETY: Delegates directly to `FakeGpuRuntime`.
        unsafe {
            self.inner
                .get_mapped_device_pointer(host_pointer, device_id)
        }
    }
}

fn assert_concurrent_close(fail_sync: bool) {
    let fake = Arc::new(FakeGpuRuntime::new());
    fake.set_fail_device_synchronize(fail_sync);
    let gated = Arc::new(GatedSyncRuntime::new(Arc::clone(&fake)));
    let rt: Arc<dyn GpuRuntime> = gated.clone();
    let store = Arc::new(
        HostStore::new(
            rt,
            HostStoreConfig {
                max_pinned_bytes: 16 * 1024,
                max_pageable_bytes: 0,
                chunk_bytes: 16 * 1024,
                num_io_buffers: 1,
                io_buffer_bytes: 4096,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let stager = Arc::new(
        MailboxStager::new(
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
        .unwrap(),
    );

    let s1 = Arc::clone(&stager);
    let t1 = thread::spawn(move || s1.close());
    gated.wait_entered();
    assert!(stager.is_closed());

    // Thread 2 calls `close()` while Thread 1 is blocked inside `synchronize_device`.
    let s2 = Arc::clone(&stager);
    let g2 = Arc::clone(&gated);
    let (b_started_tx, b_started_rx) = std::sync::mpsc::channel();
    let (b_done_tx, b_done_rx) = std::sync::mpsc::channel();
    let t2 = thread::spawn(move || {
        b_started_tx.send(()).unwrap();
        let res = s2.close();
        let saw_sync_done = g2.sync_finished.load(Ordering::Acquire);
        b_done_tx.send((res, saw_sync_done)).unwrap();
    });
    b_started_rx.recv().unwrap();
    // Thread 2 must still be waiting while `synchronize_device` is gated.
    assert!(matches!(
        b_done_rx.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));

    gated.release_sync();
    let r1 = t1.join().unwrap();
    let (r2, b_saw_sync_done) = b_done_rx.recv().unwrap();
    t2.join().unwrap();
    assert!(
        b_saw_sync_done,
        "concurrent close returned before synchronize_device finished"
    );

    if fail_sync {
        assert!(r1.is_err());
        assert!(r2.is_err(), "concurrent close must observe sync failure");
        assert!(
            stager.close().is_err(),
            "repeat close after failed sync must keep returning Err"
        );
        assert!(
            fake.stats().live_mapped_allocations > 0,
            "mapped buffers must remain leaked on sync failure"
        );
    } else {
        r1.unwrap();
        r2.unwrap();
        stager.close().unwrap();
        assert_eq!(fake.stats().live_mapped_allocations, 0);
    }
}

#[test]
fn mailbox_concurrent_close_waits_for_sync() {
    assert_concurrent_close(false);
}

#[cfg_attr(
    miri,
    ignore = "intentionally leaks mapped buffers on synchronize_device failure (leak-over-UAF)"
)]
#[test]
fn mailbox_concurrent_close_preserves_sync_failure_and_leaks() {
    assert_concurrent_close(true);
}

#[test]
fn mailbox_stage_exchange_error_rolls_back_in_flight_writes_and_new_slabs() {
    // 1 pinned 4 KiB chunk fits 1 direct-evict slot; 2nd + 3rd evicts fall back to bounce_evict
    // which only has max_bounce_entries=1, forcing a mid-staging error after direct slot #0 claimed
    // a brand-new mapped pinned slab with `in_flight_writes == 1`.
    const ENTRY_BYTES: usize = 4096;
    let (_rt, store) = make_store(ENTRY_BYTES, 0);
    let state_map = Arc::new(HostStateMap::new(Arc::clone(&store), 4, ENTRY_BYTES).unwrap());
    state_map.set_pinned_reservation(1);
    assert_eq!(store.stats().pinned_reserved_bytes, ENTRY_BYTES);

    let stager = MailboxStager::new(
        Arc::clone(&store),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![ENTRY_BYTES],
            max_bounce_entries: 1,
            enable_evict: true,
        },
    )
    .unwrap();
    let tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();

    let p0 = vec![0x11u8; ENTRY_BYTES];
    let p1 = vec![0x22u8; ENTRY_BYTES];
    let p2 = vec![0x33u8; ENTRY_BYTES];
    // SAFETY: All pointers point to live `ENTRY_BYTES`-byte buffers.
    let err = unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[],
                &[0, 1, 2],
                [0; 4],
                &[ENTRY_BYTES],
                &[],
                &[vec![
                    p0.as_ptr() as usize,
                    p1.as_ptr() as usize,
                    p2.as_ptr() as usize,
                ]],
            )
            .unwrap_err()
    };
    assert!(
        matches!(err, LoaderError::State(_)),
        "expected NACK error from bounce overflow, got {err:?}"
    );
    stager.close().unwrap();
    // `abort_exchange` must have released leases, decremented `in_flight_writes` back to 0,
    // and freed the newly allocated empty mapped slab.
    assert_eq!(state_map.total_in_flight_writes(), 0);
    assert_eq!(state_map.num_live_slabs(), 0);
    assert_eq!(state_map.num_entries(), 0);
    assert_eq!(store.stats().num_state_entries, 0);
    assert_eq!(store.stats().pinned_used_bytes, 0);
}
