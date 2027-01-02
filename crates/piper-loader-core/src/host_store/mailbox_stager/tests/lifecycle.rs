use super::*;
use crate::gpu_ffi::StreamHandle;

#[test]
fn mailbox_drain_bounds_and_non_idle_state_delete() {
    let rt = Arc::new(FakeGpuRuntime::new());
    let state_map =
        Arc::new(HostStateMap::new(Some(rt.clone()), 4, 4096, Some(64 * 1024), Some(0)).unwrap());
    let stager = MailboxStager::new(
        rt,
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
            &[],
            &[8192],
            &[vec![dst.as_mut_ptr() as usize]],
            &[],
        )
    };
    assert!(bad_size.is_err());
    // SAFETY: Validation rejects before any pointer dereference.
    let bad_ptrs =
        unsafe { stager.simulate_gpu_exchange(tag, &[0, 1], &[], &[], &[4096], &[vec![0]], &[]) };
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
                &[1],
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
}

#[test]
fn mailbox_multi_state_maps_independent_pinned_slabs_and_teardown() {
    let rt = Arc::new(FakeGpuRuntime::new());
    let map1 =
        Arc::new(HostStateMap::new(Some(rt.clone()), 2, 4096, Some(32 * 1024), Some(0)).unwrap());
    let map2 =
        Arc::new(HostStateMap::new(Some(rt.clone()), 2, 4096, Some(32 * 1024), Some(0)).unwrap());
    map1.reserve_pinned(2);
    map2.reserve_pinned(2);
    assert_eq!(map1.pinned_ram_bytes(), 2 * 4096);
    assert_eq!(map2.pinned_ram_bytes(), 2 * 4096);
    assert_eq!(rt.stats().registered_regions, 2);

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
                &[],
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
                &[],
                &[4096],
                &[],
                &[vec![p1.as_ptr() as usize, p2.as_ptr() as usize]],
            )
            .unwrap();
    }
    assert_eq!(map1.num_entries(), 2);
    assert_eq!(map2.num_entries(), 2);
    stager.close().unwrap();

    // Dropping both maps releases all pinned slabs cleanly.
    drop(map1);
    drop(map2);
    assert_eq!(rt.stats().registered_regions, 0);
}

#[test]
fn state_reload_compaction_and_leaked_clear_safety() {
    // 1. Reloaded preserved state in pageable slabs promotes to pinned on `reserve_pinned`.
    let rt3 = Arc::new(FakeGpuRuntime::new());
    let map3 = Arc::new(
        HostStateMap::new(Some(rt3.clone()), 4, 4096, Some(16 * 1024), Some(16 * 1024)).unwrap(),
    );
    map3.put_bytes(0, &[0x7Au8; 4096], true).unwrap();
    map3.put_bytes(1, &[0x7Bu8; 4096], true).unwrap();
    assert_eq!(map3.pinned_ram_bytes(), 0);
    assert_eq!(map3.pageable_ram_bytes(), 8192);
    map3.reserve_pinned(4);
    assert_eq!(map3.pinned_ram_bytes(), 16 * 1024);
    assert_eq!(map3.pageable_ram_bytes(), 0);

    // 2. Step-boundary sparse delete compacts multi-slab slack and frees emptied slabs.
    let rt4 = Arc::new(FakeGpuRuntime::new());
    let map4 =
        Arc::new(HostStateMap::new(Some(rt4.clone()), 8, 4096, Some(128 * 1024), Some(0)).unwrap());
    let mut batch_a = Vec::with_capacity(4 * 4096);
    let mut batch_b = Vec::with_capacity(4 * 4096);
    for i in 0..4u8 {
        batch_a.extend(std::iter::repeat_n(i + 1, 4096));
        batch_b.extend(std::iter::repeat_n(i + 5, 4096));
    }
    map4.put_batch(&[0, 1, 2, 3], &batch_a, false).unwrap();
    map4.put_batch(&[4, 5, 6, 7], &batch_b, false).unwrap();
    assert_eq!(map4.num_entries(), 8);
    assert_eq!(map4.num_live_chunks(), 2);

    // Delete 2 entries from each 4-slot slab -> sparse compaction packs the 4 survivors into 1 slab!
    map4.delete(&[0, 2, 4, 6]);
    assert_eq!(map4.num_entries(), 4);
    assert_eq!(map4.num_live_chunks(), 1);
    assert_eq!(map4.pinned_ram_bytes(), 16 * 1024);
    let mut check = vec![0u8; 4096];
    for (id, expected_byte) in [(1, 2u8), (3, 4u8), (5, 6u8), (7, 8u8)] {
        assert!(map4.read_bytes_into(id, &mut check).unwrap());
        assert_eq!(check, vec![expected_byte; 4096]);
    }
    map4.clear();
    assert_eq!(map4.pinned_ram_bytes(), 0);
}

#[cfg_attr(
    miri,
    ignore = "intentionally leaks leased slab on clear() (leak-over-UAF)"
)]
#[test]
fn state_map_clear_with_active_lease_leaks_rather_than_uaf() {
    let rt = Arc::new(FakeGpuRuntime::new());
    let map = Arc::new(HostStateMap::new(Some(rt.clone()), 2, 4096, Some(8192), Some(0)).unwrap());
    map.put_bytes(0, &[0x55u8; 4096], false).unwrap();
    assert!(map.acquire_first_chunk_lease_for_test().is_some());
    assert_eq!(rt.stats().registered_regions, 1);

    // `clear()` must never spin-hang AND must leak the leased pinned chunk rather than unpinning it.
    map.clear();
    assert_eq!(map.num_entries(), 0);
    assert_eq!(map.num_live_chunks(), 0);
    assert_eq!(rt.stats().registered_regions, 1);
}

struct GatedSyncRuntime {
    inner: Arc<FakeGpuRuntime>,
    entered: std::sync::Mutex<bool>,
    entered_cv: std::sync::Condvar,
    release: std::sync::Mutex<bool>,
    release_cv: std::sync::Condvar,
    sync_finished: AtomicBool,
    panic_once: AtomicBool,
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
            panic_once: AtomicBool::new(false),
        }
    }
    fn set_panic_once(&self, panic_once: bool) {
        self.panic_once.store(panic_once, Ordering::Release);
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
    fn allocate_pinned_host(
        self: Arc<Self>,
        size_bytes: usize,
    ) -> Result<crate::gpu_ffi::PinnedHostRegion> {
        self.inner.clone().allocate_pinned_host(size_bytes)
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
        if self.panic_once.swap(false, Ordering::AcqRel) {
            panic!("simulated synchronize_device panic");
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
    let stager = Arc::new(
        MailboxStager::new(
            rt,
            None,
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
    // 1 pinned 4 KiB slab fits 1 direct-evict slot; 2nd + 3rd evicts fall back to bounce_evict
    // which only has max_bounce_entries=1, forcing a mid-staging error after direct slot #0 claimed
    // a slot with `in_flight_writes == 1`.
    const ENTRY_BYTES: usize = 4096;
    let rt = Arc::new(FakeGpuRuntime::new());
    let state_map = Arc::new(
        HostStateMap::new(Some(rt.clone()), 4, ENTRY_BYTES, Some(ENTRY_BYTES), Some(0)).unwrap(),
    );
    state_map.reserve_pinned(1);
    assert_eq!(state_map.pinned_ram_bytes(), ENTRY_BYTES);

    let stager = MailboxStager::new(
        rt,
        None,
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
                &[],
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
    // `abort_exclusive_state` must have released slab leases and returned popped direct D2H slots.
    assert_eq!(state_map.total_in_flight_writes(), 0);
    assert_eq!(state_map.num_entries(), 0);
    state_map.reserve_pinned(0);
    assert_eq!(state_map.num_live_chunks(), 0);
    assert_eq!(state_map.pinned_ram_bytes(), 0);
}

#[test]
fn mailbox_exclusive_state_runtime_check_same_slab_swap_and_worker_subpage_packing() {
    let rt = Arc::new(FakeGpuRuntime::new());
    let other_rt = Arc::new(FakeGpuRuntime::new());
    let stager = MailboxStager::new(
        rt.clone(),
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![4096],
            max_bounce_entries: 2,
            enable_evict: true,
        },
    )
    .unwrap();

    // 1. Registering a HostStateMap backed by a DIFFERENT GpuRuntime must fail fast.
    let foreign_map =
        Arc::new(HostStateMap::new(Some(other_rt), 4, 64, Some(4096), Some(0)).unwrap());
    let foreign_err = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: foreign_map,
        })
        .unwrap_err();
    assert!(
        matches!(foreign_err, LoaderError::InvalidArgument(_)),
        "expected InvalidArgument for foreign GpuRuntime HostStateMap, got {foreign_err:?}"
    );

    // 2. CPU-only HostStateMap (runtime = None) registers cleanly and packs single-evict
    //    sub-page entries into one 4 KiB pageable slab (not 1 OS page per entry!).
    let cpu_map = Arc::new(HostStateMap::new(None, 8, 64, Some(0), Some(4096)).unwrap());
    let cpu_tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&cpu_map),
        })
        .unwrap();
    for i in 0..8usize {
        let payload = [(i as u8) + 0x20; 64];
        // SAFETY: `payload` is a live readable 64-byte CPU buffer.
        unsafe {
            stager
                .simulate_gpu_exchange(
                    cpu_tag,
                    &[],
                    &[i as i32],
                    &[],
                    &[64],
                    &[],
                    &[vec![payload.as_ptr() as usize]],
                )
                .unwrap();
        }
    }
    assert_eq!(cpu_map.num_entries(), 8);
    assert_eq!(cpu_map.num_live_chunks(), 1);
    assert_eq!(cpu_map.pageable_ram_bytes(), 4096);

    // 3. Simultaneous direct-mapped H2D fetch + direct-mapped D2H evict on ONE mapped pinned slab,
    //    plus multiple empty fetches sharing a single zero-filled bounce slot (exceeding max_bounce=2).
    let mapped_map =
        Arc::new(HostStateMap::new(Some(rt.clone()), 8, 64, Some(4096), Some(0)).unwrap());
    mapped_map.reserve_pinned(8);
    mapped_map.put_bytes(0, &[0xA1u8; 64], false).unwrap();
    mapped_map.put_bytes(1, &[0xB2u8; 64], false).unwrap();
    assert_eq!(mapped_map.num_live_chunks(), 1);
    let mapped_tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&mapped_map),
        })
        .unwrap();

    let mut out0 = vec![0xFFu8; 64];
    let mut z1 = vec![0xFFu8; 64];
    let mut z2 = vec![0xFFu8; 64];
    let mut z3 = vec![0xFFu8; 64];
    let evict2 = vec![0xC3u8; 64];
    let evict3 = vec![0xD4u8; 64];
    // SAFETY: All destination/source pointers refer to disjoint live 64-byte buffers.
    unsafe {
        stager
            .simulate_gpu_exchange(
                mapped_tag,
                &[0, 5, 6, 7],
                &[2, 3],
                &[1, 0, 0, 0],
                &[64],
                &[vec![
                    out0.as_mut_ptr() as usize,
                    z1.as_mut_ptr() as usize,
                    z2.as_mut_ptr() as usize,
                    z3.as_mut_ptr() as usize,
                ]],
                &[vec![evict2.as_ptr() as usize, evict3.as_ptr() as usize]],
            )
            .unwrap();
    }
    assert_eq!(out0, vec![0xA1u8; 64]);
    assert_eq!(z1, vec![0u8; 64]);
    assert_eq!(z2, vec![0u8; 64]);
    assert_eq!(z3, vec![0u8; 64]);
    assert_eq!(mapped_map.live_ids(), vec![1, 2, 3]);
    let mut verify = vec![0u8; 64];
    assert!(mapped_map.read_bytes_into(2, &mut verify).unwrap());
    assert_eq!(verify, evict2);
    assert!(mapped_map.read_bytes_into(3, &mut verify).unwrap());
    assert_eq!(verify, evict3);

    stager.close().unwrap();
}

#[cfg_attr(
    miri,
    ignore = "intentionally leaks leased slab on clear() (leak-over-UAF)"
)]
#[test]
fn mailbox_exclusive_state_clear_and_slab_reuse_during_inflight_exchange_avoids_aba() {
    use super::super::wire::{
        MAILBOX_OFFSET_ACK_SEQUENCE, MAILBOX_OFFSET_DONE_SEQUENCE, MAILBOX_OFFSET_FREE_GENERATION,
        MAILBOX_OFFSET_NUM_EVICT, MAILBOX_OFFSET_NUM_FETCH, MAILBOX_OFFSET_NUM_SLABS,
        MAILBOX_OFFSET_REQUEST_SEQUENCE, MAILBOX_OFFSET_STATUS, MAILBOX_OFFSET_TAG,
    };

    const ENTRY_BYTES: usize = 4096;
    let rt = Arc::new(FakeGpuRuntime::new());
    let state_map = Arc::new(
        HostStateMap::new(Some(rt.clone()), 4, ENTRY_BYTES, Some(16 * 1024), Some(0)).unwrap(),
    );
    state_map.reserve_pinned(2);

    let stager = MailboxStager::new(
        rt,
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![ENTRY_BYTES],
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

    // Manually ring slot 0 for a direct-mapped evict of entry 0 (occupying slab 0, slot 0).
    let slot = stager.shared.get_slot_view(0);
    // SAFETY: Exclusive GPU-side ownership of slot 0 until `request_sequence` Release.
    unsafe {
        *((slot.base + MAILBOX_OFFSET_NUM_FETCH) as *mut i32) = 0;
        *((slot.base + MAILBOX_OFFSET_NUM_EVICT) as *mut i32) = 1;
        *((slot.base + MAILBOX_OFFSET_NUM_SLABS) as *mut i32) = 1;
        *((slot.base + MAILBOX_OFFSET_TAG) as *mut i32) = tag;
        *((slot.base + slot.offset_evict_entries) as *mut i32) = 0;
    }
    slot.get_atomic_i64(MAILBOX_OFFSET_REQUEST_SEQUENCE)
        .store(1, Ordering::Release);
    while slot
        .get_atomic_i64(MAILBOX_OFFSET_ACK_SEQUENCE)
        .load(Ordering::Acquire)
        != 1
    {
        thread::yield_now();
    }
    assert_eq!(
        slot.get_atomic_i32(MAILBOX_OFFSET_STATUS)
            .load(Ordering::Relaxed),
        0
    );

    // While the exchange is in flight on slab 0, `clear()` detaches & leaks slab 0, and a new
    // slab is inserted into `slabs[0]` holding entry 1 with 0xBB bytes.
    state_map.clear();
    let fresh = vec![0xBBu8; ENTRY_BYTES];
    state_map.put_bytes(1, &fresh, false).unwrap();

    // Complete `done_sequence` so `finish_exclusive_state` runs against the replaced `slabs[0]`.
    slot.get_atomic_i64(MAILBOX_OFFSET_DONE_SEQUENCE)
        .store(1, Ordering::Release);
    while slot
        .get_atomic_i64(MAILBOX_OFFSET_FREE_GENERATION)
        .load(Ordering::Acquire)
        < 1
    {
        thread::yield_now();
    }

    stager.validate_status().unwrap();
    assert_eq!(state_map.live_ids(), vec![1]);
    let mut check = vec![0u8; ENTRY_BYTES];
    assert!(state_map.read_bytes_into(1, &mut check).unwrap());
    assert_eq!(check, fresh);
    assert_eq!(state_map.total_in_flight_writes(), 0);
    stager.close().unwrap();
}

#[test]
fn mailbox_fault_trailer_layout_and_idle_fault() {
    use super::super::wire::{
        MAILBOX_FAULT_ACK_TIMEOUT, MAILBOX_FAULT_ACTIVE_IN_FLIGHT, MAILBOX_FAULT_FREE_GEN_TIMEOUT,
        MAILBOX_FAULT_HOST_STATUS, MAILBOX_FAULT_INVALID_PENDING, MAILBOX_FAULT_SEQ_SHIFT,
        compute_mailbox_ring_bytes, compute_mailbox_slot_layout, parse_mailbox_fault,
    };

    // 1. Exact 64B fault trailer offsets matching `piper_kernels.cache.host_mailbox_specs`.
    let (_, _, _, _, stride_16) = compute_mailbox_slot_layout(16, 1);
    assert_eq!(compute_mailbox_ring_bytes(2, stride_16), Some((1408, 1472)));
    let (_, _, _, _, stride_2048) = compute_mailbox_slot_layout(2048, 1);
    assert_eq!(
        compute_mailbox_ring_bytes(2, stride_2048),
        Some((102_912, 102_976))
    );
    assert_eq!(parse_mailbox_fault(0), None);
    for (code, expected) in [
        (MAILBOX_FAULT_ACK_TIMEOUT, "ack_timeout"),
        (MAILBOX_FAULT_FREE_GEN_TIMEOUT, "free_gen_timeout"),
        (MAILBOX_FAULT_HOST_STATUS, "host_status"),
        (MAILBOX_FAULT_ACTIVE_IN_FLIGHT, "active_in_flight"),
        (MAILBOX_FAULT_INVALID_PENDING, "invalid_pending"),
        (99, "unknown"),
    ] {
        let msg = parse_mailbox_fault((7i64 << MAILBOX_FAULT_SEQ_SHIFT) | i64::from(code))
            .expect("nonzero fault");
        assert!(
            msg.contains(expected) && msg.contains("sequence=7"),
            "{msg}"
        );
    }

    // 2. Idle GPU fault (e.g. `invalid_pending` with zero requests issued) surfaces immediately
    //    via `validate_status()` and `drain()`, and persists after `close()`.
    let rt = Arc::new(FakeGpuRuntime::new());
    let stager_idle = MailboxStager::new(
        rt,
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![64],
            max_bounce_entries: 4,
            enable_evict: false,
        },
    )
    .unwrap();
    // SAFETY: `stager_idle` is open so its `ring_buffer` is live.
    unsafe {
        stager_idle.shared.get_fault_atomic().store(
            (1i64 << MAILBOX_FAULT_SEQ_SHIFT) | i64::from(MAILBOX_FAULT_INVALID_PENDING),
            Ordering::Release,
        );
    }
    let err_status = stager_idle.validate_status().unwrap_err().to_string();
    assert!(
        err_status.contains("invalid_pending") && err_status.contains("sequence=1"),
        "{err_status}"
    );
    let err_drain = stager_idle.drain().unwrap_err().to_string();
    assert!(err_drain.contains("invalid_pending"), "{err_drain}");
    stager_idle.close().unwrap();
    assert!(
        stager_idle
            .validate_status()
            .unwrap_err()
            .to_string()
            .contains("invalid_pending")
    );
}

#[test]
fn mailbox_fault_trailer_post_done_commit_and_ack_timeout_abort() {
    use super::super::wire::{
        MAILBOX_FAULT_ACK_TIMEOUT, MAILBOX_FAULT_FREE_GEN_TIMEOUT, MAILBOX_FAULT_SEQ_SHIFT,
        MAILBOX_OFFSET_ACK_SEQUENCE, MAILBOX_OFFSET_DONE_SEQUENCE, MAILBOX_OFFSET_FREE_GENERATION,
        MAILBOX_OFFSET_NUM_EVICT, MAILBOX_OFFSET_NUM_FETCH, MAILBOX_OFFSET_NUM_SLABS,
        MAILBOX_OFFSET_REQUEST_SEQUENCE, MAILBOX_OFFSET_STATUS, MAILBOX_OFFSET_TAG,
    };

    const ENTRY_BYTES: usize = 64;
    let rt = Arc::new(FakeGpuRuntime::new());
    // 1. Request N completes (`done_sequence == 1`) before request N + 1 faults:
    //    worker must commit N's `ExclusiveState` swap cleanly, latch N + 1's fault, and exit.
    let state_map =
        Arc::new(HostStateMap::new(Some(rt.clone()), 4, ENTRY_BYTES, Some(4096), Some(0)).unwrap());
    state_map.reserve_pinned(4);
    state_map
        .put_bytes(1, &[0xB1u8; ENTRY_BYTES], false)
        .unwrap();

    let stager_commit = MailboxStager::new(
        rt.clone(),
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![ENTRY_BYTES],
            max_bounce_entries: 4,
            enable_evict: true,
        },
    )
    .unwrap();
    let tag_commit = stager_commit
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();
    let slot0 = stager_commit.shared.get_slot_view(0);
    // SAFETY: Exclusive GPU-side ownership of slot 0 until `request_sequence` Release.
    unsafe {
        *((slot0.base + MAILBOX_OFFSET_NUM_FETCH) as *mut i32) = 1;
        *((slot0.base + MAILBOX_OFFSET_NUM_EVICT) as *mut i32) = 1;
        *((slot0.base + MAILBOX_OFFSET_NUM_SLABS) as *mut i32) = 1;
        *((slot0.base + MAILBOX_OFFSET_TAG) as *mut i32) = tag_commit;
        *((slot0.base + super::super::wire::MAILBOX_OFFSET_FETCH_ENTRIES) as *mut i32) = 1;
        *((slot0.base + slot0.offset_promoted_flags) as *mut u8) = 1;
        *((slot0.base + slot0.offset_evict_entries) as *mut i32) = 0;
    }
    slot0
        .get_atomic_i64(MAILBOX_OFFSET_REQUEST_SEQUENCE)
        .store(1, Ordering::Release);
    while slot0
        .get_atomic_i64(MAILBOX_OFFSET_ACK_SEQUENCE)
        .load(Ordering::Acquire)
        != 1
    {
        thread::yield_now();
    }
    assert_eq!(
        slot0
            .get_atomic_i32(MAILBOX_OFFSET_STATUS)
            .load(Ordering::Relaxed),
        0
    );
    // Write D2H payload for entry 0, publish `done_sequence = 1`, then immediately fault seq 2.
    // SAFETY: `destination_pointers[0]` is a live direct-mapped pinned slot on `FakeGpuRuntime`.
    unsafe {
        let dst_ptr = *((slot0.base + slot0.offset_destination_pointers) as *const u64) as *mut u8;
        std::ptr::write_bytes(dst_ptr, 0xC2, ENTRY_BYTES);
    }
    slot0
        .get_atomic_i64(MAILBOX_OFFSET_DONE_SEQUENCE)
        .store(1, Ordering::Release);
    // SAFETY: `stager_commit` is open so its `ring_buffer` is live.
    unsafe {
        stager_commit.shared.get_fault_atomic().store(
            (2i64 << MAILBOX_FAULT_SEQ_SHIFT) | i64::from(MAILBOX_FAULT_FREE_GEN_TIMEOUT),
            Ordering::Release,
        );
    }
    while slot0
        .get_atomic_i64(MAILBOX_OFFSET_FREE_GENERATION)
        .load(Ordering::Acquire)
        < 1
    {
        thread::yield_now();
    }
    let commit_err = stager_commit.drain().unwrap_err().to_string();
    assert!(
        commit_err.contains("free_gen_timeout") && commit_err.contains("sequence=2"),
        "{commit_err}"
    );
    stager_commit.close().unwrap();
    assert_eq!(state_map.live_ids(), vec![0]);
    let mut verify = vec![0u8; ENTRY_BYTES];
    assert!(state_map.read_bytes_into(0, &mut verify).unwrap());
    assert_eq!(verify, vec![0xC2u8; ENTRY_BYTES]);
    assert_eq!(state_map.total_in_flight_writes(), 0);

    // 4. Request N itself faults before `done_sequence` (`ack_timeout` race):
    //    `drain()` must NOT deadlock, and `close()` must release uncommitted direct D2H leases.
    let state_map2 =
        Arc::new(HostStateMap::new(Some(rt.clone()), 4, ENTRY_BYTES, Some(4096), Some(0)).unwrap());
    state_map2.reserve_pinned(2);
    let stager_timeout = MailboxStager::new(
        rt,
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![ENTRY_BYTES],
            max_bounce_entries: 4,
            enable_evict: true,
        },
    )
    .unwrap();
    let tag_timeout = stager_timeout
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map2),
        })
        .unwrap();
    let slot_t = stager_timeout.shared.get_slot_view(0);
    // SAFETY: Exclusive GPU-side ownership of slot 0 until `request_sequence` Release.
    unsafe {
        *((slot_t.base + MAILBOX_OFFSET_NUM_FETCH) as *mut i32) = 0;
        *((slot_t.base + MAILBOX_OFFSET_NUM_EVICT) as *mut i32) = 1;
        *((slot_t.base + MAILBOX_OFFSET_NUM_SLABS) as *mut i32) = 1;
        *((slot_t.base + MAILBOX_OFFSET_TAG) as *mut i32) = tag_timeout;
        *((slot_t.base + slot_t.offset_evict_entries) as *mut i32) = 0;
    }
    slot_t
        .get_atomic_i64(MAILBOX_OFFSET_REQUEST_SEQUENCE)
        .store(1, Ordering::Release);
    while slot_t
        .get_atomic_i64(MAILBOX_OFFSET_ACK_SEQUENCE)
        .load(Ordering::Acquire)
        != 1
    {
        thread::yield_now();
    }
    // Simulate GPU `ack_timeout` right as CPU published `ack_sequence` (`done_sequence` never set).
    // SAFETY: `stager_timeout` is open so its `ring_buffer` is live.
    unsafe {
        stager_timeout.shared.get_fault_atomic().store(
            (1i64 << MAILBOX_FAULT_SEQ_SHIFT) | i64::from(MAILBOX_FAULT_ACK_TIMEOUT),
            Ordering::Release,
        );
    }
    let timeout_err = stager_timeout.drain().unwrap_err().to_string();
    assert!(
        timeout_err.contains("ack_timeout") && timeout_err.contains("sequence=1"),
        "{timeout_err}"
    );
    stager_timeout.close().unwrap();
    assert_eq!(state_map2.num_entries(), 0);
    assert_eq!(state_map2.total_in_flight_writes(), 0);
}

#[test]
fn mailbox_drain_after_close_and_aborted_sim_never_deadlock() {
    use super::super::wire::{MAILBOX_FAULT_INVALID_PENDING, MAILBOX_FAULT_SEQ_SHIFT};

    let rt = Arc::new(FakeGpuRuntime::new());
    let cfg = MailboxConfig {
        num_slots: 2,
        max_entries: 16,
        max_slabs: 1,
        max_slab_bytes: vec![64],
        max_bounce_entries: 4,
        enable_evict: false,
    };

    // 1. `drain()` after clean `close()` must return `Ok(())` without deadlocking.
    let stager_clean = MailboxStager::new(rt.clone(), None, Some(0), cfg.clone()).unwrap();
    stager_clean.close().unwrap();
    stager_clean.drain().unwrap();

    // 2. `drain()` after `close()` with a GPU fault must return the latched fault without deadlocking.
    let stager_fault = MailboxStager::new(rt.clone(), None, Some(0), cfg.clone()).unwrap();
    // SAFETY: `stager_fault` is open so its ring buffer is live.
    unsafe {
        stager_fault.shared.get_fault_atomic().store(
            (3i64 << MAILBOX_FAULT_SEQ_SHIFT) | i64::from(MAILBOX_FAULT_INVALID_PENDING),
            Ordering::Release,
        );
    }
    stager_fault.close().unwrap();
    let err = stager_fault.drain().unwrap_err().to_string();
    assert!(
        err.contains("invalid_pending") && err.contains("sequence=3"),
        "{err}"
    );

    // 3. `simulate_gpu_exchange()` on an aborted (still-open) stager must return `Err` without deadlocking.
    let state_map =
        Arc::new(HostStateMap::new(Some(rt.clone()), 4, 64, Some(4096), Some(0)).unwrap());
    let stager_aborted = MailboxStager::new(rt, None, Some(0), cfg).unwrap();
    let tag = stager_aborted
        .register_target(MailboxTargetSpec::ExclusiveState { state_map })
        .unwrap();
    stager_aborted
        .shared
        .set_phase(super::super::worker::WorkerPhase::Aborting);
    let mut dst = [0u8; 64];
    // SAFETY: `dst` is a live 64-byte writable buffer on `FakeGpuRuntime`.
    let sim_err = unsafe {
        stager_aborted
            .simulate_gpu_exchange(
                tag,
                &[0],
                &[],
                &[],
                &[64],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap_err()
    };
    assert!(
        matches!(sim_err, LoaderError::State(_)),
        "expected State error on aborted stager, got {sim_err:?}"
    );
    stager_aborted.close().unwrap();
}

#[test]
fn mailbox_validate_status_does_not_block_on_close_sync() {
    use super::super::wire::{MAILBOX_FAULT_ACK_TIMEOUT, MAILBOX_FAULT_SEQ_SHIFT};

    let fake = Arc::new(FakeGpuRuntime::new());
    let gated = Arc::new(GatedSyncRuntime::new(Arc::clone(&fake)));
    let rt: Arc<dyn GpuRuntime> = gated.clone();
    let stager = Arc::new(
        MailboxStager::new(
            rt,
            None,
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_entries: 16,
                max_slabs: 1,
                max_slab_bytes: vec![64],
                max_bounce_entries: 4,
                enable_evict: false,
            },
        )
        .unwrap(),
    );

    let closer = Arc::clone(&stager);
    let handle = thread::spawn(move || closer.close());
    gated.wait_entered();
    assert!(stager.is_closed());

    // `validate_status()` must stay zero-GPU-sync and never block behind `close()`'s sync.
    stager.validate_status().unwrap();
    // SAFETY: `close()` keeps mapped buffers live until after `synchronize_device()` returns.
    unsafe {
        stager.shared.get_fault_atomic().store(
            (5i64 << MAILBOX_FAULT_SEQ_SHIFT) | i64::from(MAILBOX_FAULT_ACK_TIMEOUT),
            Ordering::Release,
        );
    }
    let live_err = stager.validate_status().unwrap_err().to_string();
    assert!(
        live_err.contains("ack_timeout") && live_err.contains("sequence=5"),
        "{live_err}"
    );

    gated.release_sync();
    handle.join().unwrap().unwrap();
    assert_eq!(fake.stats().live_mapped_allocations, 0);
    let post_close_err = stager.drain().unwrap_err().to_string();
    assert!(
        post_close_err.contains("ack_timeout") && post_close_err.contains("sequence=5"),
        "{post_close_err}"
    );
}

#[cfg_attr(
    miri,
    ignore = "intentionally leaks mapped buffers on synchronize_device failure (leak-over-UAF)"
)]
#[test]
fn mailbox_drain_after_failed_close_never_deadlock() {
    let fake = Arc::new(FakeGpuRuntime::new());
    fake.set_fail_device_synchronize(true);
    let stager = MailboxStager::new(
        fake.clone(),
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![64],
            max_bounce_entries: 4,
            enable_evict: false,
        },
    )
    .unwrap();
    assert!(stager.close().is_err());
    stager.drain().unwrap();
    assert!(fake.stats().live_mapped_allocations > 0);
}

#[cfg_attr(
    miri,
    ignore = "intentionally leaks mapped buffers on synchronize_device panic (leak-over-UAF)"
)]
#[test]
fn mailbox_close_sync_panic_joins_worker_leaks_buffers_and_latches_error() {
    let fake = Arc::new(FakeGpuRuntime::new());
    let gated = Arc::new(GatedSyncRuntime::new(Arc::clone(&fake)));
    gated.set_panic_once(true);
    let rt: Arc<dyn GpuRuntime> = gated.clone();
    let stager = Arc::new(
        MailboxStager::new(
            rt,
            None,
            Some(0),
            MailboxConfig {
                num_slots: 2,
                max_entries: 16,
                max_slabs: 1,
                max_slab_bytes: vec![64],
                max_bounce_entries: 4,
                enable_evict: false,
            },
        )
        .unwrap(),
    );

    let s1 = Arc::clone(&stager);
    let t1 = thread::spawn(move || s1.close());
    gated.wait_entered();

    // Thread 2 blocks inside `OnceLock` while Thread 1 is in `synchronize_device()`.
    let s2 = Arc::clone(&stager);
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let t2 = thread::spawn(move || {
        started_tx.send(()).unwrap();
        s2.close()
    });
    started_rx.recv().unwrap();
    gated.release_sync();

    let r1 = t1
        .join()
        .expect("close() must catch synchronize_device panic");
    let r2 = t2
        .join()
        .expect("concurrent close() must not panic or retry on detached worker");
    assert!(
        matches!(&r1, Err(LoaderError::Gpu(msg)) if msg.contains("panicked")),
        "{r1:?}"
    );
    assert!(
        matches!(&r2, Err(LoaderError::Gpu(msg)) if msg.contains("panicked")),
        "{r2:?}"
    );
    assert!(matches!(stager.close(), Err(LoaderError::Gpu(_))));
    assert!(stager.shared.is_stopped());
    assert!(stager.shared.is_leaked());
    // Worker thread was joined (dropped its `Arc<SharedState>`), leaving only `stager.shared`
    // plus the single leaked `Arc::clone(&self.shared)` from leak-over-UAF.
    assert_eq!(Arc::strong_count(&stager.shared), 2);
    assert!(
        fake.stats().live_mapped_allocations > 0,
        "mapped buffers must remain leaked when synchronize_device panics"
    );
    stager.drain().unwrap();
}

#[test]
fn mailbox_target_dedup_and_lock_free_snapshot_refresh() {
    use crate::host_store::EntryBacking;

    let gpu = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = gpu;
    let store = Arc::new(
        HostStore::new(
            Arc::clone(&rt),
            HostStoreConfig {
                max_pinned_bytes: 64 * 1024,
                max_pageable_bytes: 0,
                chunk_bytes: 64 * 1024,
                direct_io: false,
            },
        )
        .unwrap(),
    );
    let w0 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 64])))
        .unwrap();
    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 64])))
        .unwrap();
    let state_map =
        Arc::new(HostStateMap::new(Some(Arc::clone(&rt)), 4, 64, Some(4096), Some(0)).unwrap());
    let stager = MailboxStager::new(
        Arc::clone(&rt),
        Some(Arc::clone(&store)),
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![64],
            max_bounce_entries: 4,
            enable_evict: true,
        },
    )
    .unwrap();

    // Registering identical targets reuses existing tags instead of growing unboundedly.
    let tag_w0_a = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Entries {
                slot_bytes: 64,
                entry_ids: vec![w0],
            }],
        })
        .unwrap();
    let tag_w0_b = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Entries {
                slot_bytes: 64,
                entry_ids: vec![w0],
            }],
        })
        .unwrap();
    assert_eq!(tag_w0_a, tag_w0_b);

    let tag_state_a = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();
    let tag_state_b = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();
    assert_eq!(tag_state_a, tag_state_b);
    assert_ne!(tag_w0_a, tag_state_a);
    assert_eq!(stager.shared.get_targets_snapshot().len(), 2);

    // Serve a doorbell on tag 1 so the worker caches the 2-target snapshot.
    let mut dst = [0u8; 64];
    // SAFETY: `dst` is a live writable 64B buffer.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag_w0_a,
                &[0],
                &[],
                &[],
                &[64],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(dst, [0x11u8; 64]);

    // Register a brand-new distinct tag 3 while worker is running -> worker refreshes snapshot.
    let tag_w1 = stager
        .register_target(MailboxTargetSpec::WeightSlabs {
            slabs: vec![WeightSlabSpec::Entries {
                slot_bytes: 64,
                entry_ids: vec![w1],
            }],
        })
        .unwrap();
    assert_eq!(tag_w1, 3);
    dst.fill(0);
    // SAFETY: `dst` is a live writable 64B buffer.
    unsafe {
        stager
            .simulate_gpu_exchange(
                tag_w1,
                &[0],
                &[],
                &[],
                &[64],
                &[vec![dst.as_mut_ptr() as usize]],
                &[],
            )
            .unwrap();
    }
    assert_eq!(dst, [0x22u8; 64]);
    stager.close().unwrap();
}

#[test]
fn mailbox_bounce_evict_prechecks_capacity_atomically_before_mutating() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = gpu;
    // Budget fits at most 1 entry of 4096B in pageable RAM and 0 in pinned RAM.
    let state_map =
        Arc::new(HostStateMap::new(Some(Arc::clone(&rt)), 4, 4096, Some(0), Some(4096)).unwrap());
    let stager = MailboxStager::new(
        rt,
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
    let tag = stager
        .register_target(MailboxTargetSpec::ExclusiveState {
            state_map: Arc::clone(&state_map),
        })
        .unwrap();

    // Evicting 2 new entries when budget only fits 1 must fail atomically with 0 entries written.
    let src0 = [0xAAu8; 4096];
    let src1 = [0xBBu8; 4096];
    // SAFETY: `src0` and `src1` are live readable 4096B buffers.
    let err = unsafe {
        stager
            .simulate_gpu_exchange(
                tag,
                &[],
                &[0, 1],
                &[],
                &[4096],
                &[],
                &[vec![src0.as_ptr() as usize, src1.as_ptr() as usize]],
            )
            .unwrap_err()
    };
    assert!(
        err.to_string().contains("capacity exhausted"),
        "expected capacity error, got {err}"
    );
    assert_eq!(
        state_map.num_entries(),
        0,
        "bounce-evict capacity pre-check must prevent partial mutations"
    );
    assert_eq!(state_map.total_in_flight_writes(), 0);
    stager.close().unwrap();
}

#[test]
fn mailbox_bounce_evict_clear_during_inflight_exchange_does_not_resurrect_stale_entries() {
    use super::super::wire::{
        MAILBOX_OFFSET_ACK_SEQUENCE, MAILBOX_OFFSET_DONE_SEQUENCE, MAILBOX_OFFSET_FREE_GENERATION,
        MAILBOX_OFFSET_NUM_EVICT, MAILBOX_OFFSET_NUM_FETCH, MAILBOX_OFFSET_NUM_SLABS,
        MAILBOX_OFFSET_REQUEST_SEQUENCE, MAILBOX_OFFSET_STATUS, MAILBOX_OFFSET_TAG,
    };

    const ENTRY_BYTES: usize = 4096;
    let rt = Arc::new(FakeGpuRuntime::new());
    // Zero pinned budget forces all evicts through bounce_evict -> pageable chunks.
    let state_map = Arc::new(
        HostStateMap::new(Some(rt.clone()), 4, ENTRY_BYTES, Some(0), Some(16384)).unwrap(),
    );
    let stager = MailboxStager::new(
        rt,
        None,
        Some(0),
        MailboxConfig {
            num_slots: 2,
            max_entries: 16,
            max_slabs: 1,
            max_slab_bytes: vec![ENTRY_BYTES],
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

    let slot = stager.shared.get_slot_view(0);
    // SAFETY: Exclusive GPU-side ownership of slot 0 until `request_sequence` Release.
    unsafe {
        *((slot.base + MAILBOX_OFFSET_NUM_FETCH) as *mut i32) = 0;
        *((slot.base + MAILBOX_OFFSET_NUM_EVICT) as *mut i32) = 1;
        *((slot.base + MAILBOX_OFFSET_NUM_SLABS) as *mut i32) = 1;
        *((slot.base + MAILBOX_OFFSET_TAG) as *mut i32) = tag;
        *((slot.base + slot.offset_evict_entries) as *mut i32) = 0;
    }
    slot.get_atomic_i64(MAILBOX_OFFSET_REQUEST_SEQUENCE)
        .store(1, Ordering::Release);
    while slot
        .get_atomic_i64(MAILBOX_OFFSET_ACK_SEQUENCE)
        .load(Ordering::Acquire)
        != 1
    {
        thread::yield_now();
    }
    assert_eq!(
        slot.get_atomic_i32(MAILBOX_OFFSET_STATUS)
            .load(Ordering::Relaxed),
        0
    );

    // Concurrent clear() before done_sequence must prevent bounce_evicts from resurrecting entry 0.
    state_map.clear();
    let fresh = vec![0xCCu8; ENTRY_BYTES];
    state_map.put_bytes(2, &fresh, true).unwrap();

    slot.get_atomic_i64(MAILBOX_OFFSET_DONE_SEQUENCE)
        .store(1, Ordering::Release);
    while slot
        .get_atomic_i64(MAILBOX_OFFSET_FREE_GENERATION)
        .load(Ordering::Acquire)
        < 1
    {
        thread::yield_now();
    }

    stager.validate_status().unwrap();
    assert_eq!(state_map.live_ids(), vec![2]);
    stager.close().unwrap();
}
