use super::*;

#[test]
fn mapped_host_buffer_allocate_zero_device_pointer_and_raii_drop() {
    let fake = Arc::new(FakeGpuRuntime::new());
    let runtime: Arc<dyn GpuRuntime> = fake.clone();

    {
        let buffer = MappedHostBuffer::allocate(runtime.clone(), 4096).expect("allocate");
        assert_eq!(buffer.size_bytes(), 4096);
        assert!(!buffer.is_closed());
        assert_eq!(buffer.host_pointer() % MAPPED_HOST_ALIGNMENT, 0);
        let device0 = buffer.get_device_pointer(0).expect("device0");
        let device1 = buffer.get_device_pointer(1).expect("device1");
        assert_eq!(device0, buffer.host_pointer());
        assert_eq!(device1, buffer.host_pointer());

        // Write non-zero bytes and verify zero() clears them.
        // SAFETY: `buffer` is a live 4096-byte `MappedHostBuffer` owned exclusively by this test.
        unsafe {
            std::ptr::write_bytes(buffer.host_pointer() as *mut u8, 0xAB, 64);
            assert_eq!(*(buffer.host_pointer() as *const u8), 0xAB);
        }
        buffer.zero().expect("zero");
        // SAFETY: `buffer` is still open and exclusively owned by this test.
        unsafe {
            assert_eq!(*(buffer.host_pointer() as *const u8), 0);
        }

        assert_eq!(fake.stats().live_mapped_allocations, 1);
        buffer.close().expect("close");
        // Double close is idempotent.
        buffer.close().expect("second close");
        assert!(buffer.is_closed());
        assert!(buffer.get_device_pointer(0).is_err());
        assert!(buffer.zero().is_err());
    }

    let stats = fake.stats();
    assert_eq!(stats.mapped_allocations, 1);
    assert_eq!(stats.mapped_frees, 1);
    assert_eq!(stats.live_mapped_allocations, 0);

    // Verify Drop frees without explicit close().
    {
        let _buffer = MappedHostBuffer::allocate(runtime, 512).expect("allocate2");
        assert_eq!(fake.stats().live_mapped_allocations, 1);
    }
    assert_eq!(fake.stats().live_mapped_allocations, 0);
    assert_eq!(fake.stats().mapped_frees, 2);
}

#[test]
fn fake_peer_access_and_is_stream_complete() {
    let fake = FakeGpuRuntime::new();
    assert!(!fake.can_access_peer(0, 1).expect("can_access"));
    assert!(fake.enable_peer_access(0, 1).is_err());

    fake.set_peer_access(0, 1, true);
    assert!(fake.can_access_peer(0, 1).expect("can_access"));
    fake.enable_peer_access(0, 1).expect("enable");
    // Idempotent second enable.
    fake.enable_peer_access(0, 1).expect("enable2");
    assert_eq!(fake.stats().enabled_peer_pairs, 1);

    fake.set_fail_enable_peer(true);
    assert!(fake.enable_peer_access(0, 1).is_err());

    assert!(fake.is_stream_complete(StreamHandle(0)).expect("query"));
    assert_eq!(fake.stats().stream_queries, 1);
}

#[test]
fn fake_register_mapped_host_and_fallback() {
    let fake = FakeGpuRuntime::new();
    let mut buffer = vec![0u8; 4096];
    let pointer = buffer.as_mut_ptr();
    // SAFETY: `buffer` is a live allocation on this stack frame; unregistered before return.
    unsafe {
        assert!(fake.register_host(pointer, 4096).expect("mapped"));
        assert_eq!(
            fake.get_mapped_device_pointer(pointer, 0)
                .expect("device_pointer"),
            pointer as usize
        );
        fake.unregister_host(pointer).expect("unregister");
        assert!(fake.get_mapped_device_pointer(pointer, 0).is_err());

        fake.set_fail_register_mapped_host(true);
        assert!(!fake.register_host(pointer, 4096).expect("fallback"));
        assert!(fake.get_mapped_device_pointer(pointer, 0).is_err());
        fake.unregister_host(pointer).expect("unregister2");
    }
    assert_eq!(fake.stats().registered_regions, 0);
}

fn make_hip_like_runtime() -> Arc<FakeGpuRuntime> {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_can_register_mapped_host(false);
    gpu
}

#[test]
fn pinned_host_region_hip_allocates_zeroed_coherent_mapped_and_frees_on_device() {
    let hip = make_hip_like_runtime();
    hip.set_mapped_host_fault(MappedHostFault::PrefillGarbage);
    hip.set_device(1).expect("set device 1");
    let mut region = hip
        .clone()
        .allocate_pinned_host(8192)
        .expect("allocate hip");
    let page = crate::host_memory::get_os_page_bytes().max(4096);
    assert_eq!(region.as_pointer() as usize % page, 0);
    assert_eq!(
        region.mapped_device_pointer(),
        Some(region.as_pointer() as u64)
    );
    assert_eq!(hip.stats().live_mapped_allocations, 1);
    assert_eq!(hip.stats().registered_regions, 0);
    // SAFETY: `region` owns a live `size_bytes()` allocation that must be zero-initialized.
    let bytes = unsafe { std::slice::from_raw_parts(region.as_pointer(), region.size_bytes()) };
    assert!(bytes.iter().all(|&b| b == 0));

    hip.set_device(0).expect("set device 0");
    region.close().expect("close hip region");
    region.close().expect("idempotent close");
    assert_eq!(region.size_bytes(), 0);
    assert_eq!(hip.last_free_mapped_device(), 1);
    assert_eq!(hip.get_device().expect("restored device"), 0);
    assert_eq!(hip.stats().live_mapped_allocations, 0);
    assert_eq!(hip.stats().host_unregister_calls, 0);
}

#[test]
fn pinned_host_region_hip_fallbacks_and_non_uva_handling() {
    let hip = make_hip_like_runtime();
    let page = crate::host_memory::get_os_page_bytes().max(4096);

    // 1. allocate_mapped_host failure -> fallback to OS + Portable-only registration.
    hip.set_mapped_host_fault(MappedHostFault::FailAllocate);
    {
        let region = hip
            .clone()
            .allocate_pinned_host(4096)
            .expect("fallback err");
        assert_eq!(region.mapped_device_pointer(), None);
        assert_eq!(hip.stats().live_mapped_allocations, 0);
        assert_eq!(hip.stats().registered_regions, 1);
    }
    assert_eq!(hip.stats().registered_regions, 0);

    // 2. Null pointer -> fallback cleanly without freeing null.
    hip.set_mapped_host_fault(MappedHostFault::ReturnNull);
    {
        let region = hip
            .clone()
            .allocate_pinned_host(4096)
            .expect("fallback null");
        assert_eq!(region.mapped_device_pointer(), None);
        assert_eq!(hip.free_mapped_attempts(), 0);
        assert_eq!(hip.stats().registered_regions, 1);
    }

    // 3. Misaligned pointer -> freed immediately (no leak), fallback to OS + Portable-only.
    hip.set_mapped_host_fault(MappedHostFault::Misaligned);
    {
        let region = hip
            .clone()
            .allocate_pinned_host(4096)
            .expect("fallback align");
        assert_eq!(region.as_pointer() as usize % page, 0);
        assert_eq!(region.mapped_device_pointer(), None);
        assert_eq!(hip.stats().live_mapped_allocations, 0);
        assert_eq!(hip.stats().mapped_frees, 1);
        assert_eq!(hip.stats().registered_regions, 1);
    }

    // 4. Non-UVA mapped pointer -> retains AllocatedMapped with mapped_device_pointer() == None.
    hip.set_mapped_host_fault(MappedHostFault::NonUva);
    {
        let region = hip.clone().allocate_pinned_host(4096).expect("non-uva");
        assert_eq!(region.mapped_device_pointer(), None);
        assert_eq!(hip.stats().live_mapped_allocations, 1);
        assert_eq!(hip.stats().registered_regions, 0);
    }
    assert_eq!(hip.stats().live_mapped_allocations, 0);
}

#[cfg_attr(
    miri,
    ignore = "intentionally leaks allocation on free_mapped_host failure"
)]
#[test]
fn pinned_host_region_hip_no_double_free_on_free_mapped_failure() {
    let hip = make_hip_like_runtime();
    hip.set_device(1).expect("set device 1");
    let mut region = hip.clone().allocate_pinned_host(4096).expect("allocate");
    hip.set_device(0).expect("set device 0");
    hip.set_mapped_host_fault(MappedHostFault::FailFree);
    assert!(matches!(region.close(), Err(LoaderError::Gpu(_))));
    assert!(region.as_pointer().is_null());
    assert_eq!(region.size_bytes(), 0);
    assert_eq!(hip.last_free_mapped_device(), 1);
    assert_eq!(hip.get_device().expect("restored device"), 0);
    assert_eq!(hip.free_mapped_attempts(), 1);
    drop(region);
    assert_eq!(hip.free_mapped_attempts(), 1);
}

#[test]
fn pinned_host_region_os_registration_errors_and_device_restore() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    assert!(matches!(
        gpu.clone().allocate_pinned_host(0),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        gpu.clone().allocate_pinned_host(usize::MAX),
        Err(LoaderError::InvalidArgument(_))
    ));
    gpu.set_fail_host_register(true);
    assert!(matches!(
        gpu.clone().allocate_pinned_host(4096),
        Err(LoaderError::Gpu(_))
    ));
    assert_eq!(gpu.stats().registered_regions, 0);
    gpu.set_fail_host_register(false);

    gpu.set_device(1).expect("set device 1");
    let mut region = gpu
        .clone()
        .allocate_pinned_host(8192)
        .expect("allocate on device 1");
    assert_eq!(region.as_pointer() as usize % 4096, 0);
    assert_eq!(
        region.mapped_device_pointer(),
        Some(region.as_pointer() as u64)
    );
    assert_eq!(gpu.stats().registered_regions, 1);
    // SAFETY: `region` owns a live `size_bytes()` allocation uniquely borrowed here.
    unsafe {
        std::ptr::write_bytes(region.as_mut_pointer(), 0xAB, region.size_bytes());
        assert_eq!(*region.as_pointer(), 0xAB);
    }

    gpu.set_device(0).expect("set device 0");
    region.close().expect("close");
    region.close().expect("idempotent close");
    assert_eq!(region.size_bytes(), 0);
    assert_eq!(gpu.last_unregister_device(), 1);
    assert_eq!(gpu.get_device().expect("get device"), 0);
    assert_eq!(gpu.stats().registered_regions, 0);
}

#[cfg_attr(
    miri,
    ignore = "intentionally retains mapping on unregister_host failure"
)]
#[test]
fn pinned_host_region_retains_mapping_on_unregister_failure() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let mut region_fail = gpu.clone().allocate_pinned_host(4096).expect("allocate");
    gpu.set_fail_host_unregister(true);
    assert!(matches!(region_fail.close(), Err(LoaderError::Gpu(_))));
    assert!(region_fail.as_pointer().is_null());
    assert_eq!(region_fail.size_bytes(), 0);
    gpu.set_fail_host_unregister(false);
    drop(region_fail);
    assert_eq!(gpu.stats().registered_regions, 1);
}

#[test]
fn mapped_host_buffer_concurrent_zero_device_pointer_and_close_is_race_free() {
    let fake = Arc::new(FakeGpuRuntime::new());
    let runtime: Arc<dyn GpuRuntime> = fake.clone();
    assert!(MappedHostBuffer::allocate(runtime.clone(), 0).is_err());
    assert!(MappedHostBuffer::allocate(runtime.clone(), (isize::MAX as usize) + 1).is_err());

    let rounds = if cfg!(miri) { 6usize } else { 32 };
    let buffer_bytes = if cfg!(miri) { 4096usize } else { 16 * 1024 };
    let inner_iters = if cfg!(miri) { 6usize } else { 16 };
    for _ in 0..rounds {
        let buffer =
            Arc::new(MappedHostBuffer::allocate(runtime.clone(), buffer_bytes).expect("allocate"));
        let barrier = Arc::new(std::sync::Barrier::new(4));

        let mut handles = Vec::new();
        for thread_index in 0..3 {
            let shared = buffer.clone();
            let bar = barrier.clone();
            handles.push(std::thread::spawn(move || {
                bar.wait();
                for _ in 0..inner_iters {
                    if thread_index == 0 {
                        let _ = shared.zero();
                    } else if thread_index == 1 {
                        let _ = shared.get_device_pointer(0);
                    } else {
                        let _ = shared.close();
                    }
                }
            }));
        }
        barrier.wait();
        let _ = buffer.close();
        for handle in handles {
            handle.join().expect("thread join");
        }
        assert!(buffer.is_closed());
    }
    assert_eq!(fake.stats().live_mapped_allocations, 0);
    assert_eq!(fake.stats().mapped_allocations, fake.stats().mapped_frees);
}

#[test]
fn fake_default_stream_zero_is_isolated_per_device() {
    let fake = FakeGpuRuntime::new();
    fake.set_auto_ready(false);

    fake.set_device(0).expect("set device 0");
    let event0 = fake.create_event().expect("create event 0");
    fake.record_event(event0, StreamHandle(0))
        .expect("record event 0 on default stream");

    fake.set_device(1).expect("set device 1");
    let event1 = fake.create_event().expect("create event 1");
    fake.record_event(event1, StreamHandle(0))
        .expect("record event 1 on default stream");

    // Synchronizing default stream on device 0 must only complete device 0's work.
    fake.set_device(0).expect("switch to device 0");
    assert!(
        !fake
            .is_stream_complete(StreamHandle(0))
            .expect("query dev0")
    );
    fake.synchronize_stream(StreamHandle(0))
        .expect("sync dev0 default stream");
    assert!(fake.is_event_complete(event0).expect("event0 complete"));
    assert!(
        !fake
            .is_event_complete(event1)
            .expect("event1 still pending"),
        "device 0 default stream sync must not complete device 1's default stream event"
    );
    assert!(
        fake.is_stream_complete(StreamHandle(0))
            .expect("dev0 stream complete"),
        "device 0 default stream must report complete even while device 1 has pending work"
    );

    // Device 1's default stream must still be pending until synchronized on device 1.
    fake.set_device(1).expect("switch to device 1");
    assert!(
        !fake
            .is_stream_complete(StreamHandle(0))
            .expect("query dev1"),
        "device 1 default stream must still be pending"
    );
    fake.synchronize_stream(StreamHandle(0))
        .expect("sync dev1 default stream");
    assert!(fake.is_event_complete(event1).expect("event1 complete"));
    assert!(fake.is_stream_complete(StreamHandle(0)).expect("dev1 done"));

    fake.destroy_event(event0).expect("destroy event0");
    fake.destroy_event(event1).expect("destroy event1");
}

#[test]
fn mapped_host_buffer_close_and_drop_restore_allocating_device_context() {
    let fake = Arc::new(FakeGpuRuntime::new());
    let runtime: Arc<dyn GpuRuntime> = fake.clone();

    fake.set_device(1).expect("set device 1");
    let buffer_explicit = MappedHostBuffer::allocate(runtime.clone(), 4096).expect("alloc 1");
    let buffer_drop = MappedHostBuffer::allocate(runtime, 4096).expect("alloc 2");

    // Closing from a different active device must switch to device 1 for free and restore device 0.
    fake.set_device(0).expect("set device 0");
    buffer_explicit.close().expect("close explicit");
    assert_eq!(fake.last_free_mapped_device(), 1);
    assert_eq!(fake.get_device().expect("device restored"), 0);

    // Dropping on a separate thread (defaulting to device 0) must also free on device 1.
    let fake_for_thread = Arc::clone(&fake);
    std::thread::spawn(move || {
        fake_for_thread.set_device(2).expect("set thread device 2");
        drop(buffer_drop);
        assert_eq!(fake_for_thread.get_device().expect("thread restored"), 2);
    })
    .join()
    .expect("join drop thread");
    assert_eq!(fake.last_free_mapped_device(), 1);
    assert_eq!(fake.stats().live_mapped_allocations, 0);
}

#[test]
fn fake_gpu_capture_epochs_increments_on_false_to_true_transitions_only() {
    let fake = FakeGpuRuntime::new();
    assert_eq!(fake.stats().capture_epochs, 0);
    assert!(!fake.is_stream_capturing(StreamHandle(0)).unwrap());

    // false -> false does not increment.
    fake.set_capturing(false);
    assert_eq!(fake.stats().capture_epochs, 0);

    // false -> true increments to 1.
    fake.set_capturing(true);
    assert!(fake.is_stream_capturing(StreamHandle(0)).unwrap());
    assert_eq!(fake.stats().capture_epochs, 1);

    // true -> true is idempotent.
    fake.set_capturing(true);
    assert_eq!(fake.stats().capture_epochs, 1);

    // true -> false does not increment.
    fake.set_capturing(false);
    assert!(!fake.is_stream_capturing(StreamHandle(0)).unwrap());
    assert_eq!(fake.stats().capture_epochs, 1);

    // Second capture (false -> true) increments to 2.
    fake.set_capturing(true);
    assert_eq!(fake.stats().capture_epochs, 2);
}

#[test]
fn mapped_host_buffer_rejects_and_frees_misaligned_allocation() {
    let fake = Arc::new(FakeGpuRuntime::new());
    let runtime: Arc<dyn GpuRuntime> = fake.clone();
    fake.set_mapped_host_fault(MappedHostFault::Misaligned);
    let Err(err) = MappedHostBuffer::allocate(runtime, 4096) else {
        panic!("misaligned mapped host buffer must fail");
    };
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert_eq!(fake.stats().live_mapped_allocations, 0);
    assert_eq!(fake.stats().mapped_allocations, fake.stats().mapped_frees);
}
