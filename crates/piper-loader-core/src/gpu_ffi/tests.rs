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
        assert!(fake.register_mapped_host(pointer, 4096).expect("mapped"));
        assert_eq!(
            fake.get_mapped_device_pointer(pointer, 0)
                .expect("device_pointer"),
            pointer as usize
        );
        fake.unregister_host(pointer).expect("unregister");
        assert!(fake.get_mapped_device_pointer(pointer, 0).is_err());

        fake.set_fail_register_mapped_host(true);
        assert!(!fake.register_mapped_host(pointer, 4096).expect("fallback"));
        assert!(fake.get_mapped_device_pointer(pointer, 0).is_err());
        fake.unregister_host(pointer).expect("unregister2");
    }
    assert_eq!(fake.stats().registered_regions, 0);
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
