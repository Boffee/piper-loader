use super::*;

#[test]
fn mapped_host_buffer_alloc_zero_devptr_and_raii_drop() {
    let fake = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = fake.clone();

    {
        let buf = MappedHostBuffer::alloc(rt.clone(), 4096).expect("alloc");
        assert_eq!(buf.size(), 4096);
        assert!(!buf.is_closed());
        assert_eq!(buf.host_ptr() % MAPPED_HOST_ALIGNMENT, 0);
        let dev0 = buf.device_pointer(0).expect("dev0");
        let dev1 = buf.device_pointer(1).expect("dev1");
        assert_eq!(dev0, buf.host_ptr());
        assert_eq!(dev1, buf.host_ptr());

        // Write non-zero bytes and verify zero() clears them.
        // SAFETY: `buf` is a live 4096-byte `MappedHostBuffer` owned exclusively by this test.
        unsafe {
            std::ptr::write_bytes(buf.host_ptr() as *mut u8, 0xAB, 64);
            assert_eq!(*(buf.host_ptr() as *const u8), 0xAB);
        }
        buf.zero().expect("zero");
        // SAFETY: `buf` is still open and exclusively owned by this test.
        unsafe {
            assert_eq!(*(buf.host_ptr() as *const u8), 0);
        }

        assert_eq!(fake.stats().live_mapped_allocs, 1);
        buf.close().expect("close");
        // Double close is idempotent.
        buf.close().expect("second close");
        assert!(buf.is_closed());
        assert!(buf.device_pointer(0).is_err());
        assert!(buf.zero().is_err());
    }

    let st = fake.stats();
    assert_eq!(st.mapped_allocs, 1);
    assert_eq!(st.mapped_frees, 1);
    assert_eq!(st.live_mapped_allocs, 0);

    // Verify Drop frees without explicit close().
    {
        let _buf = MappedHostBuffer::alloc(rt, 512).expect("alloc2");
        assert_eq!(fake.stats().live_mapped_allocs, 1);
    }
    assert_eq!(fake.stats().live_mapped_allocs, 0);
    assert_eq!(fake.stats().mapped_frees, 2);
}

#[test]
fn fake_peer_access_and_stream_query() {
    let fake = FakeGpuRuntime::new();
    assert!(!fake.device_can_access_peer(0, 1).expect("can_access"));
    assert!(fake.device_enable_peer_access(0, 1).is_err());

    fake.set_peer_access(0, 1, true);
    assert!(fake.device_can_access_peer(0, 1).expect("can_access"));
    fake.device_enable_peer_access(0, 1).expect("enable");
    // Idempotent second enable.
    fake.device_enable_peer_access(0, 1).expect("enable2");
    assert_eq!(fake.stats().enabled_peer_pairs, 1);

    fake.set_fail_enable_peer(true);
    assert!(fake.device_enable_peer_access(0, 1).is_err());

    assert!(fake.stream_query(StreamHandle(0)).expect("query"));
    assert_eq!(fake.stats().stream_queries, 1);
}

#[test]
fn fake_host_register_mapped_and_fallback() {
    let fake = FakeGpuRuntime::new();
    let mut buf = vec![0u8; 4096];
    let ptr = buf.as_mut_ptr();
    // SAFETY: `buf` is a live allocation on this stack frame; unregistered before return.
    unsafe {
        assert!(fake.host_register_mapped(ptr, 4096).expect("mapped"));
        assert_eq!(
            fake.host_get_device_pointer(ptr, 0).expect("devptr"),
            ptr as usize
        );
        fake.host_unregister(ptr).expect("unreg");
        assert!(fake.host_get_device_pointer(ptr, 0).is_err());

        fake.set_fail_host_register_mapped(true);
        assert!(!fake.host_register_mapped(ptr, 4096).expect("fallback"));
        assert!(fake.host_get_device_pointer(ptr, 0).is_err());
        fake.host_unregister(ptr).expect("unreg2");
    }
    assert_eq!(fake.stats().registered_regions, 0);
}

#[test]
fn mapped_host_buffer_concurrent_zero_devptr_and_close_is_race_free() {
    let fake = Arc::new(FakeGpuRuntime::new());
    let rt: Arc<dyn GpuRuntime> = fake.clone();
    assert!(MappedHostBuffer::alloc(rt.clone(), 0).is_err());
    assert!(MappedHostBuffer::alloc(rt.clone(), (isize::MAX as usize) + 1).is_err());

    let rounds = if cfg!(miri) { 6usize } else { 32 };
    let buf_bytes = if cfg!(miri) { 4096usize } else { 16 * 1024 };
    let inner_iters = if cfg!(miri) { 6usize } else { 16 };
    for _ in 0..rounds {
        let buf = Arc::new(MappedHostBuffer::alloc(rt.clone(), buf_bytes).expect("alloc"));
        let barrier = Arc::new(std::sync::Barrier::new(4));

        let mut handles = Vec::new();
        for tid in 0..3 {
            let b = buf.clone();
            let bar = barrier.clone();
            handles.push(std::thread::spawn(move || {
                bar.wait();
                for _ in 0..inner_iters {
                    if tid == 0 {
                        let _ = b.zero();
                    } else if tid == 1 {
                        let _ = b.device_pointer(0);
                    } else {
                        let _ = b.close();
                    }
                }
            }));
        }
        barrier.wait();
        let _ = buf.close();
        for h in handles {
            h.join().expect("thread join");
        }
        assert!(buf.is_closed());
    }
    assert_eq!(fake.stats().live_mapped_allocs, 0);
    assert_eq!(fake.stats().mapped_allocs, fake.stats().mapped_frees);
}
