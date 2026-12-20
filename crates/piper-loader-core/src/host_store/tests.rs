use super::*;
use crate::gpu_ffi::FakeGpuRuntime;
use std::fs::File;
use std::io::Write;

fn transfer_into(
    store: &HostStore,
    id: EntryId,
    dst: &mut [u8],
    stream: StreamHandle,
    device_id: Option<i32>,
) -> Result<u64> {
    // SAFETY: `dst` is a live writable CPU slice passed to `FakeGpuRuntime` in tests.
    unsafe { store.transfer_to_gpu(id, dst.as_mut_ptr() as usize, stream, device_id) }
}

fn transfer_region_into(
    store: &HostStore,
    dst: &mut [u8],
    targets: &[(EntryId, usize)],
    stream: StreamHandle,
    device_id: Option<i32>,
) -> Result<u64> {
    // SAFETY: `dst` is a live writable CPU slice of `dst.len()` bytes passed to `FakeGpuRuntime`.
    unsafe {
        store.transfer_region_to_gpu(
            dst.as_mut_ptr() as usize,
            dst.len(),
            targets,
            stream,
            device_id,
        )
    }
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn pinned_demotes_to_pageable_and_promotes_back_without_disk_reread() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("blob.bin");
    let payload_a = vec![0x11u8; 4096];
    let payload_b = vec![0x22u8; 4096];
    let payload_c = vec![0x33u8; 4096];
    {
        let mut f = File::create(&p).unwrap();
        f.write_all(&payload_a).unwrap();
        f.write_all(&payload_b).unwrap();
        f.write_all(&payload_c).unwrap();
    }
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 8192,
            chunk_bytes: 4096,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: true,
        },
    )
    .unwrap();

    let wa = store
        .register_entry(EntryBacking::File {
            fp: fp.clone(),
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        })
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::File {
            fp: fp.clone(),
            layout: SliceLayout::Contiguous { offset: 4096 },
            nbytes: 4096,
        })
        .unwrap();
    let wc = store
        .register_entry(EntryBacking::File {
            fp,
            layout: SliceLayout::Contiguous { offset: 8192 },
            nbytes: 4096,
        })
        .unwrap();

    let mut dst = vec![0u8; 4096];
    let s = StreamHandle(1);

    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(dst, payload_a);
    assert_eq!(store.stats().num_pinned_entries, 1);

    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().pinned_hits, 1);

    // Cool `wa` so `wb` (freq 1 > 0) demotes `wa` from pinned -> pageable on Step 1.
    store.cool_entries(&[wa]);
    transfer_into(&store, wb, &mut dst, s, None).unwrap();
    assert_eq!(dst, payload_b);
    assert_eq!(store.stats().demotions, 1);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 1);

    // Hitting `wa` from pageable incurs 0 disk reads; on the 3rd hit (`freq = 3 >= wb(1) + 2`),
    // `wa` promotes back to pinned and demotes `wb` to pageable.
    let reads_before = store.stats().disk_reads;
    for _ in 0..2 {
        transfer_into(&store, wa, &mut dst, s, None).unwrap();
        assert_eq!(dst, payload_a);
        assert_eq!(store.stats().promotions, 0);
    }
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(dst, payload_a);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(store.stats().pageable_hits, 3);
    assert_eq!(store.stats().promotions, 1);
    assert_eq!(store.stats().demotions, 2);

    // Cold `wc` (freq 1 < wa's freq 3) misses pinned and enters free pageable space directly.
    transfer_into(&store, wc, &mut dst, s, None).unwrap();
    assert_eq!(dst, payload_c);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 2);
}

#[test]
fn packed_record_assembles_fields_into_single_dma() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 16384,
            max_pageable_bytes: 0,
            chunk_bytes: 16384,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    let rec_id = store
        .register_entry(EntryBacking::PackedRecord {
            record_stride: 128,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 16,
                    source: PackedFieldSource::Memory(Arc::new(vec![0xAA; 16])),
                },
                PackedField {
                    record_offset: 64,
                    nbytes: 32,
                    source: PackedFieldSource::Memory(Arc::new(vec![0xBB; 32])),
                },
            ],
        })
        .unwrap();

    let mut dst = vec![0u8; 128];
    let before = gpu.stats().h2d_calls;
    transfer_into(&store, rec_id, &mut dst, StreamHandle(1), None).unwrap();
    assert_eq!(gpu.stats().h2d_calls - before, 1);
    assert_eq!(&dst[0..16], &[0xAA; 16]);
    assert_eq!(&dst[64..96], &[0xBB; 32]);
}

#[test]
fn shared_host_store_protects_inflight_pinned_and_bounce_across_gpu_rings() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    gpu.set_device(0).unwrap();

    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 0,
            chunk_bytes: 4096,
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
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
    assert!(!store.is_ticket_complete(Some(0), t0).unwrap());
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
    assert!(store.stats().io_buffer_reserved_bytes > 0);

    let syncs_before = gpu.stats().event_syncs;
    transfer_into(&store, wc, &mut dst0, StreamHandle(10), Some(0)).unwrap();
    assert!(gpu.stats().event_syncs > syncs_before);
    assert_eq!(dst0, vec![0x33; 4096]);

    let syncs_before_unreg = gpu.stats().event_syncs;
    store.unregister_entry(wa).unwrap();
    assert!(gpu.stats().event_syncs > syncs_before_unreg);
    assert!(store.is_ticket_complete(Some(0), t0).unwrap());
    assert_eq!(store.stats().num_pinned_entries, 0);
}

#[test]
fn pageable_promotion_under_full_pageable_never_evicts_itself() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 4096,
            chunk_bytes: 4096,
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    let wa = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xAA; 4096])))
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xBB; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    let s = StreamHandle(1);

    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    store.cool_entries(&[wa]);
    transfer_into(&store, wb, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 1);

    store.cool_entries(&[wb]);
    dst.fill(0);
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xAA; 4096]);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().pinned_used_bytes, 4096);
    // `wb` cleanly swaps into `wa`'s vacated pageable slot rather than being dropped.
    assert_eq!(store.stats().num_pageable_entries, 1);
    assert_eq!(store.stats().pageable_used_bytes, 4096);
    assert_eq!(store.read_cpu_bytes(wb).unwrap(), vec![0xBB; 4096]);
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
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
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
    gpu.stream_synchronize(s2).unwrap();
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);

    gpu.stream_synchronize(s1).unwrap();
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
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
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

    // Failure on item 2 must synchronize `copy` so item 1's DMA finishes before returning Err.
    let syncs_before = gpu.stats().stream_syncs;
    // SAFETY: `d1` and `d2` are live writable 64-byte CPU buffers passed to `FakeGpuRuntime`.
    let res = unsafe {
        store.transfer_batch_to_gpu(
            &[w1, EntryId(999_999)],
            &[d1.as_mut_ptr() as usize, d2.as_mut_ptr() as usize],
            copy,
            None,
        )
    };
    assert!(res.is_err());
    assert_eq!(gpu.stats().stream_syncs, syncs_before + 1);
}

#[test]
fn alloc_with_eviction_trims_empty_slabs_for_oversized_weight() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    // Two 4096B slabs fill the 8192B cap; then an 8192B weight requires trimming them!
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 8192,
            max_pageable_bytes: 0,
            chunk_bytes: 4096,
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    let s1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11; 4096])))
        .unwrap();
    let s2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22; 4096])))
        .unwrap();
    let big = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x99; 8192])))
        .unwrap();
    let mut dst4 = vec![0u8; 4096];
    let mut dst8 = vec![0u8; 8192];
    let s = StreamHandle(1);

    transfer_into(&store, s1, &mut dst4, s, None).unwrap();
    transfer_into(&store, s2, &mut dst4, s, None).unwrap();
    assert_eq!(store.stats().pinned_reserved_bytes, 8192);

    // `big` climbs past `s1`/`s2` (`freq = 3 >= 1 + 2`) on the 3rd touch, evicts s1+s2,
    // trims the empty 4096B slabs, and caches in a fresh 8192B slab!
    for _ in 0..3 {
        transfer_into(&store, big, &mut dst8, s, None).unwrap();
    }
    assert_eq!(dst8, vec![0x99; 8192]);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().pinned_used_bytes, 8192);
}

#[test]
fn pageable_promotion_is_deferred_while_active_reader_holds_pin() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 4096,
            chunk_bytes: 4096,
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    let wa = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xAA; 4096])))
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xBB; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    let s = StreamHandle(1);

    // Put `wa` in pageable RAM by cooling `wa`, then loading `wb` (demotes `wa` to pageable).
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    store.cool_entries(&[wa]);
    transfer_into(&store, wb, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().num_pageable_entries, 1);

    // Cool `wb` so `wa` qualifies for immediate promotion, then hold an active `EntryReadPin`
    // on `wa` outside `cache`.
    store.cool_entries(&[wb]);
    let pin = {
        let mut g = store.cache.lock();
        EntryReadPin::acquire(&store.cache, &mut g, wa)
    };
    let promos_before = store.stats().promotions;
    dst.fill(0);
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    // Must bounce-stream without promoting or freeing `wa`'s pageable RAM span!
    assert_eq!(dst, vec![0xAA; 4096]);
    assert_eq!(store.stats().promotions, promos_before);
    assert_eq!(store.stats().num_pageable_entries, 1);

    // Once the active reader drops its pin, the next hit promotes cleanly.
    drop(pin);
    transfer_into(&store, wa, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().promotions, promos_before + 1);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn strided_and_gather_file_weights_and_packed_records_transfer_in_one_dma() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("matrix.bin");
    // 8 rows × 16 bytes (128 bytes total)
    let data: Vec<u8> = (0u8..128).collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 32768,
            max_pageable_bytes: 0,
            chunk_bytes: 32768,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: true,
        },
    )
    .unwrap();

    // Columns [4..12) across 8 rows (8 × 8 = 64B).
    let strided_layout = SliceLayout::strided_2d(4, 8, 16, 8);
    let w_strided = store
        .register_entry(EntryBacking::File {
            fp: fp.clone(),
            layout: strided_layout.clone(),
            nbytes: 64,
        })
        .unwrap();
    let gather_layout = SliceLayout::gather(0, [(1, 5), (22, 7), (99, 4)]);
    let w_gather = store
        .register_entry(EntryBacking::File {
            fp: fp.clone(),
            layout: gather_layout.clone(),
            nbytes: 16,
        })
        .unwrap();
    let w_packed = store
        .register_entry(EntryBacking::PackedRecord {
            record_stride: 128,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 64,
                    source: PackedFieldSource::File {
                        fp: fp.clone(),
                        layout: strided_layout,
                        nbytes: 64,
                    },
                },
                PackedField {
                    record_offset: 64,
                    nbytes: 16,
                    source: PackedFieldSource::File {
                        fp,
                        layout: gather_layout,
                        nbytes: 16,
                    },
                },
            ],
        })
        .unwrap();

    let mut exp_strided = Vec::new();
    for r in 0..8 {
        exp_strided.extend_from_slice(&data[r * 16 + 4..r * 16 + 12]);
    }
    let mut exp_gather = Vec::new();
    exp_gather.extend_from_slice(&data[1..6]);
    exp_gather.extend_from_slice(&data[22..29]);
    exp_gather.extend_from_slice(&data[99..103]);

    let s = StreamHandle(1);

    // Cached strided transfer -> compacted into pinned RAM, 1 contiguous H2D DMA.
    let mut dst_s = vec![0u8; 64];
    let h2d_before = gpu.stats().h2d_calls;
    transfer_into(&store, w_strided, &mut dst_s, s, None).unwrap();
    assert_eq!(gpu.stats().h2d_calls - h2d_before, 1);
    assert_eq!(dst_s, exp_strided);

    // Gather layout -> compacted into pinned RAM, 1 contiguous H2D DMA.
    let mut dst_g = vec![0u8; 16];
    let h2d_before = gpu.stats().h2d_calls;
    transfer_into(&store, w_gather, &mut dst_g, s, None).unwrap();
    assert_eq!(gpu.stats().h2d_calls - h2d_before, 1);
    assert_eq!(dst_g, exp_gather);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // PackedRecord combining strided + gather fields -> 1 contiguous H2D DMA.
    let mut dst_p = vec![0u8; 128];
    let h2d_before = gpu.stats().h2d_calls;
    transfer_into(&store, w_packed, &mut dst_p, s, None).unwrap();
    assert_eq!(gpu.stats().h2d_calls - h2d_before, 1);
    assert_eq!(&dst_p[0..64], &exp_strided[..]);
    assert_eq!(&dst_p[64..80], &exp_gather[..]);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn uncached_strided_and_gather_stream_incrementally_across_bounce_slots() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("multi_bounce.bin");
    // 40 rows × 512B = 20,480B; strided slice of 250B/row = 10,000B (> 2 × 4096B bounce slots,
    // cutting across row boundaries at byte 4096 and byte 8192!).
    let data: Vec<u8> = (0..20_480usize)
        .map(|i| (((i * 29) ^ (i >> 5)) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    let strided = SliceLayout::strided_2d(100, 250, 512, 40);
    let mut exp_strided = Vec::with_capacity(10_000);
    for r in 0..40 {
        exp_strided.extend_from_slice(&data[100 + r * 512..350 + r * 512]);
    }

    // Gather of 3 variable-length spans totaling 9,500B (> 2 × 4096B bounce slots).
    let g_spans = [(50u64, 3000usize), (6000, 3500), (14_000, 3000)];
    let gather = SliceLayout::gather(0, g_spans);
    let mut exp_gather = Vec::with_capacity(9500);
    for (off, len) in g_spans {
        exp_gather.extend_from_slice(&data[off as usize..off as usize + len]);
    }

    for max_pinned in [8192usize, 0usize] {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: max_pinned,
                max_pageable_bytes: 0,
                chunk_bytes: 4096,
                num_io_buffers: 2,
                io_buffer_bytes: 4096,
                direct_io: true,
            },
        )
        .unwrap();

        let ws = store
            .register_entry(EntryBacking::File {
                fp: fp.clone(),
                layout: strided.clone(),
                nbytes: 10_000,
            })
            .unwrap();
        let wg = store
            .register_entry(EntryBacking::File {
                fp: fp.clone(),
                layout: gather.clone(),
                nbytes: 9500,
            })
            .unwrap();
        let s = StreamHandle(1);

        let mut dst_s = vec![0u8; 10_000];
        let before = gpu.stats().h2d_calls;
        transfer_into(&store, ws, &mut dst_s, s, None).unwrap();
        assert_eq!(dst_s, exp_strided);
        assert_eq!(gpu.stats().h2d_calls - before, 3); // ceil(10000 / 4096) incremental chunks

        let mut dst_g = vec![0u8; 9500];
        let before = gpu.stats().h2d_calls;
        transfer_into(&store, wg, &mut dst_g, s, None).unwrap();
        assert_eq!(dst_g, exp_gather);
        assert_eq!(gpu.stats().h2d_calls - before, 3); // ceil(9500 / 4096) incremental chunks
        assert_eq!(store.stats().num_pinned_entries, 0);
    }
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn bulk_gpu_region_coalesces_preserves_pinned_gaps_wddm_and_oversized() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("bulk.bin");
    let data: Vec<u8> = (0..128 * 1024usize)
        .map(|i| (((i * 23) ^ (i >> 6)) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    for max_pinned in [256 * 1024usize, 0usize] {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: max_pinned,
                max_pageable_bytes: 256 * 1024,
                chunk_bytes: 64 * 1024,
                num_io_buffers: 4,
                io_buffer_bytes: 8192,
                direct_io: true,
            },
        )
        .unwrap();

        // Register 32 small PackedRecords (each 128B: 40B file + 24B pad + 32B memory + 32B pad),
        // 1 pinned cached item in the middle, and 1 oversized (> 8192B) item.
        let mut w_small = Vec::new();
        for i in 0..32usize {
            let off = (i * 256 + 17) as u64;
            let mem = vec![0x80u8.wrapping_add(i as u8); 32];
            let w = store
                .register_entry(EntryBacking::PackedRecord {
                    record_stride: 128,
                    fields: vec![
                        PackedField {
                            record_offset: 0,
                            nbytes: 40,
                            source: PackedFieldSource::File {
                                fp: Arc::clone(&fp),
                                layout: SliceLayout::Contiguous { offset: off },
                                nbytes: 40,
                            },
                        },
                        PackedField {
                            record_offset: 64,
                            nbytes: 32,
                            source: PackedFieldSource::Memory(Arc::new(mem)),
                        },
                    ],
                })
                .unwrap();
            w_small.push(w);
        }
        let w_pinned = store
            .register_entry(EntryBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 40_000 },
                nbytes: 256,
            })
            .unwrap();
        let w_big = store
            .register_entry(EntryBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 50_000 },
                nbytes: 12_000, // > 8192B bounce slot
            })
            .unwrap();

        let s = StreamHandle(1);
        // Warm `w_pinned` into pinned RAM (or pageable RAM when max_pinned == 0).
        let mut warm_buf = vec![0u8; 256];
        transfer_into(&store, w_pinned, &mut warm_buf, s, None).unwrap();

        // Layout inside one contiguous GPU region with:
        // - items 0..16 placed with 32B alignment gaps (coalesced into 1 H2D!)
        // - w_pinned placed right after item 15 (must NOT be overwritten by neighbor coalescing!)
        // - items 16..32 placed right after w_pinned (coalesced into 1 H2D!)
        // - a large 80 KiB untouched gap (> MAX_GPU_COALESCE_GAP) filled with sentinel 0xCC
        // - w_big (> bounce slot) at the end
        let mut targets = Vec::new();
        let mut off = 0usize;
        for &w in &w_small[..16] {
            targets.push((w, off));
            off += 128 + 32; // 32B inter-item padding gap
        }
        let pinned_off = off;
        targets.push((w_pinned, pinned_off));
        off += 256;
        let after_pinned_off = off;
        for &w in &w_small[16..] {
            targets.push((w, off));
            off += 128;
        }
        let big_gap_start = off;
        let big_gap_len = MAX_GPU_COALESCE_GAP + 16_384;
        let big_off = big_gap_start + big_gap_len;
        targets.push((w_big, big_off));
        let total_region = big_off + 12_000;

        // Pass targets in reverse order to verify internal sorting by offset.
        targets.reverse();

        // Pre-fill region with sentinel 0xCC to prove small gaps & packed padding are zeroed
        // while the > 64 KiB large gap stays untouched!
        let mut gpu_region = vec![0xCCu8; total_region];
        let h2d_before = gpu.stats().h2d_calls;
        let t = transfer_region_into(&store, &mut gpu_region, &targets, s, None).unwrap();
        store.sync_ticket(None, t).unwrap();
        let h2d_used = gpu.stats().h2d_calls - h2d_before;
        // 34 items total -> coalesced to <= 6 H2D calls (not 34)!
        assert!(
            h2d_used <= 6,
            "expected <= 6 coalesced H2D calls, got {h2d_used}"
        );
        if max_pinned == 0 {
            assert_eq!(store.stats().io_buffer_reserved_bytes, 0);
        }

        // Verify every small packed item + zeroed internal/inter-item padding.
        for i in 0..16usize {
            let base = i * 160;
            let file_off = i * 256 + 17;
            assert_eq!(&gpu_region[base..base + 40], &data[file_off..file_off + 40]);
            assert_eq!(&gpu_region[base + 40..base + 64], &[0u8; 24]);
            assert_eq!(
                &gpu_region[base + 64..base + 96],
                &vec![0x80u8.wrapping_add(i as u8); 32][..]
            );
            assert_eq!(&gpu_region[base + 96..base + 128], &[0u8; 32]);
            if i + 1 < 16 {
                assert_eq!(&gpu_region[base + 128..base + 160], &[0u8; 32]);
            }
        }
        // Verify pinned middle item was NOT clobbered!
        assert_eq!(
            &gpu_region[pinned_off..pinned_off + 256],
            &data[40_000..40_256]
        );
        for i in 16..32usize {
            let base = after_pinned_off + (i - 16) * 128;
            let file_off = i * 256 + 17;
            assert_eq!(&gpu_region[base..base + 40], &data[file_off..file_off + 40]);
            assert_eq!(&gpu_region[base + 40..base + 64], &[0u8; 24]);
            assert_eq!(
                &gpu_region[base + 64..base + 96],
                &vec![0x80u8.wrapping_add(i as u8); 32][..]
            );
            assert_eq!(&gpu_region[base + 96..base + 128], &[0u8; 32]);
        }
        // Large > 64 KiB gap must remain untouched (sentinel 0xCC).
        assert!(
            gpu_region[big_gap_start..big_off]
                .iter()
                .all(|&b| b == 0xCC)
        );
        // Oversized item matches exactly.
        assert_eq!(
            &gpu_region[big_off..big_off + 12_000],
            &data[50_000..62_000]
        );
    }
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn bulk_host_and_gpu_reject_invalid_and_sync_stream_on_partial_failure() {
    let dir = tempfile::tempdir().unwrap();
    let p_ok = dir.path().join("ok.bin");
    let p_bad = dir.path().join("bad.bin");
    File::create(&p_ok)
        .unwrap()
        .write_all(&vec![0x11u8; 8192])
        .unwrap();
    File::create(&p_bad)
        .unwrap()
        .write_all(&vec![0x22u8; 8192])
        .unwrap();
    let fp_ok = Arc::new(FileFingerprint::from_path(&p_ok).unwrap());
    let fp_bad = Arc::new(FileFingerprint::from_path(&p_bad).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 64 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 64 * 1024,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: true,
        },
    )
    .unwrap();

    let w1 = store
        .register_entry(EntryBacking::File {
            fp: fp_ok,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        })
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::File {
            fp: fp_bad,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        })
        .unwrap();

    let mut buf = vec![0u8; 8192];
    // Overlapping targets rejected before touching disk or GPU.
    assert!(matches!(
        store.read_cpu_region(&mut buf, &[(w1, 0), (w2, 2048)]),
        Err(LoaderError::InvalidArgument(_))
    ));
    let h2d_before = gpu.stats().h2d_calls;
    let err = transfer_region_into(
        &store,
        &mut buf,
        &[(w1, 0), (w2, 2048)],
        StreamHandle(1),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));
    assert_eq!(gpu.stats().h2d_calls, h2d_before);

    // Unknown EntryId rejected before DMA.
    let err = transfer_region_into(
        &store,
        &mut buf,
        &[(EntryId(999_999), 0)],
        StreamHandle(1),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));

    // Mutate second file so chunk 0 (4096B = full bounce slot) succeeds H2D and chunk 1 fails:
    // must return CheckpointError AND synchronize the stream!
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(&p_bad)
        .unwrap();
    f.set_len(128).unwrap();
    drop(f);

    let syncs_before = gpu.stats().stream_syncs;
    let err = transfer_region_into(
        &store,
        &mut buf,
        &[(w1, 0), (w2, 4096)],
        StreamHandle(1),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
    assert!(gpu.stats().stream_syncs > syncs_before);

    // Pure pinned-hit bulk transfer must NOT eagerly allocate IoBufferRing.
    let gpu2 = Arc::new(FakeGpuRuntime::new());
    let store2 = HostStore::new(
        gpu2.clone(),
        HostStoreConfig {
            max_pinned_bytes: 64 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 64 * 1024,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: true,
        },
    )
    .unwrap();
    let w_hot = store2
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x77u8; 256])))
        .unwrap();
    let mut tmp = vec![0u8; 256];
    transfer_into(&store2, w_hot, &mut tmp, StreamHandle(1), None).unwrap();
    assert_eq!(store2.stats().io_buffer_reserved_bytes, 0);
    let mut dst_hot = vec![0u8; 256];
    transfer_region_into(&store2, &mut dst_hot, &[(w_hot, 0)], StreamHandle(1), None).unwrap();
    assert_eq!(dst_hot, vec![0x77u8; 256]);
    assert_eq!(store2.stats().io_buffer_reserved_bytes, 0);

    // Overflowing IoBufferRing config must fail cleanly with InvalidArgument (never wrap).
    let store_ovf = HostStore::new(
        gpu2.clone(),
        HostStoreConfig {
            max_pinned_bytes: 64 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 64 * 1024,
            num_io_buffers: 4,
            io_buffer_bytes: (isize::MAX as usize) / 2,
            direct_io: false,
        },
    )
    .unwrap();
    let w_ovf = store_ovf
        .register_entry(EntryBacking::Memory(Arc::new(vec![1u8; 64])))
        .unwrap();
    let err = transfer_region_into(
        &store_ovf,
        &mut dst_hot,
        &[(w_ovf, 0)],
        StreamHandle(1),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));
}

#[test]
fn bulk_gpu_region_caches_in_ram_batches_pinned_stamps_and_promotes_pageable() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let num_items = MAX_PINNED_DMA_BATCH + 6; // 70 items -> spans 2 batched pinned RAM stamps
    let slot_bytes = 4096usize;
    let stride = if cfg!(miri) { 64usize } else { slot_bytes };
    let io_buffer_bytes = if cfg!(miri) { 4096 } else { 16 * 1024 };
    let rival_count = if cfg!(miri) { 4 } else { num_items };
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: num_items * slot_bytes,
            max_pageable_bytes: num_items * slot_bytes,
            chunk_bytes: 64 * 1024,
            num_io_buffers: 2,
            io_buffer_bytes,
            direct_io: false,
        },
    )
    .unwrap();

    let payloads: Vec<Vec<u8>> = (0..num_items)
        .map(|i| vec![(i as u8).wrapping_mul(7).wrapping_add(1); stride])
        .collect();
    let ids: Vec<EntryId> = payloads
        .iter()
        .map(|p| {
            store
                .register_entry(EntryBacking::Memory(Arc::new(p.clone())))
                .unwrap()
        })
        .collect();
    let targets: Vec<(EntryId, usize)> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i * stride))
        .collect();
    let mut expected = Vec::with_capacity(num_items * stride);
    for p in &payloads {
        expected.extend_from_slice(p);
    }

    let s = StreamHandle(1);
    let mut dst = vec![0u8; num_items * stride];

    // 1. Cold load admits all 70 items into pinned RAM.
    let t = transfer_region_into(&store, &mut dst, &targets, s, None).unwrap();
    store.sync_ticket(None, t).unwrap();
    assert_eq!(dst, expected);
    let st1 = store.stats();
    assert_eq!(st1.num_pinned_entries, num_items);
    assert_eq!(st1.num_pageable_entries, 0);
    assert_eq!(st1.disk_reads, num_items as u64);

    // 2. Warm reload hits pinned RAM with 0 new disk_reads and batched TicketRing stamps (2, not 70!).
    dst.fill(0);
    let events_before = gpu.stats().events_recorded;
    let t = transfer_region_into(&store, &mut dst, &targets, s, None).unwrap();
    store.sync_ticket(None, t).unwrap();
    assert_eq!(dst, expected);
    let st2 = store.stats();
    assert_eq!(st2.disk_reads, st1.disk_reads);
    assert_eq!(st2.pinned_hits, num_items as u64);
    assert_eq!(gpu.stats().events_recorded - events_before, 2);

    // 3. Cool `ids[..rival_count]` (simulating model unload); competing model weights demote them
    //    from pinned -> pageable; cooling rival and reloading `ids` serves from pageable (0
    //    disk_reads) and promotes them back to pinned RAM.
    store.cool_entries(&ids[..rival_count]);
    let rival_ids: Vec<EntryId> = (0..rival_count)
        .map(|i| {
            store
                .register_entry(EntryBacking::Memory(Arc::new(vec![
                    0xF0u8.wrapping_sub(
                        i as u8
                    );
                    stride
                ])))
                .unwrap()
        })
        .collect();
    let mut rival_dst = vec![0u8; stride];
    for &rid in &rival_ids {
        let rt = transfer_into(&store, rid, &mut rival_dst, s, None).unwrap();
        store.sync_ticket(None, rt).unwrap();
    }
    let st_after_rival = store.stats();
    assert_eq!(st_after_rival.demotions, rival_count as u64);
    assert_eq!(st_after_rival.num_pageable_entries, rival_count);

    store.cool_entries(&rival_ids);
    dst.fill(0);
    let t = transfer_region_into(&store, &mut dst, &targets, s, None).unwrap();
    store.sync_ticket(None, t).unwrap();
    assert_eq!(dst, expected);
    let st3 = store.stats();
    assert_eq!(st3.disk_reads, st_after_rival.disk_reads);
    assert_eq!(st3.pageable_hits, rival_count as u64);
    assert_eq!(st3.promotions, rival_count as u64);
    assert_eq!(st3.num_pinned_entries, num_items);

    // 4. Mid-batch H2D failure in transfer_pinned_region_run syncs stream and leaks zero pins.
    let syncs_before = gpu.stats().stream_syncs;
    gpu.set_fail_h2d_on_call(4);
    let err = transfer_region_into(&store, &mut dst, &targets, s, None).unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert!(gpu.stats().stream_syncs > syncs_before);
    // Zero leaked active_readers pins -> clear_idle() reclaims every cached entry!
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
    assert_eq!(store.stats().num_pageable_entries, 0);
}

#[test]
fn bulk_gpu_region_protects_pageable_siblings_and_frequency_gates_misses() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    const SZ: usize = 4096;
    // pinned RAM fits 2 items (8 KiB), pageable RAM fits 2 items (8 KiB).
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: 2 * SZ,
            num_io_buffers: 2,
            io_buffer_bytes: 4 * SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let w0 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x10; SZ])))
        .unwrap();
    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x20; SZ])))
        .unwrap();
    let h0 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xA0; SZ])))
        .unwrap();
    let h1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xB0; SZ])))
        .unwrap();
    let cold = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xCC; SZ])))
        .unwrap();
    let s = StreamHandle(1);
    let mut one = vec![0u8; SZ];

    // Fill pinned RAM with [h0, h1] (freq 1) and pageable RAM with [w0, w1] (freq 1).
    transfer_into(&store, h0, &mut one, s, None).unwrap();
    transfer_into(&store, h1, &mut one, s, None).unwrap();
    transfer_into(&store, w0, &mut one, s, None).unwrap();
    transfer_into(&store, w1, &mut one, s, None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().num_pageable_entries, 2);

    // 1. Frequency gating on bulk miss when both tiers hold active (freq=1) entries:
    //    1st and 2nd touches (`freq=1, 2 < 1 + 2`) stay out of RAM; 3rd touch (`freq=3`) admits!
    let mut cold_dst = vec![0u8; SZ];
    let reads_before = store.stats().disk_reads;
    for attempt in 1..=2 {
        transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, None).unwrap();
        assert_eq!(cold_dst, vec![0xCC; SZ]);
        assert_eq!(store.stats().disk_reads, reads_before + attempt);
    }
    cold_dst.fill(0);
    transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, None).unwrap();
    assert_eq!(cold_dst, vec![0xCC; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before + 3);
    // Subsequent load of `cold` hits pinned RAM with 0 new disk reads.
    cold_dst.fill(0);
    transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, None).unwrap();
    assert_eq!(cold_dst, vec![0xCC; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before + 3);

    // 2. Within-batch sibling protection: cool pinned entries `[h1, cold]` so `[w0, w1]`
    //    both qualify for promotion under 100% full pinned + pageable; promoting `w0` must NOT
    //    evict sibling `w1` from pageable before `w1` promotes -> 0 disk reads and both promote!
    store.cool_entries(&[h0, h1, cold]);
    let mut two = vec![0u8; 2 * SZ];
    let promos_before = store.stats().promotions;
    let reads_before = store.stats().disk_reads;
    transfer_region_into(&store, &mut two, &[(w0, 0), (w1, SZ)], s, None).unwrap();
    assert_eq!(&two[..SZ], &[0x10; SZ]);
    assert_eq!(&two[SZ..], &[0x20; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(store.stats().promotions, promos_before + 2);
    assert_eq!(store.stats().num_pinned_entries, 2);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn bulk_gpu_region_caches_file_oversized_and_wddm_pageable() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("region_cache.bin");
    let data: Vec<u8> = (0..64 * 1024usize)
        .map(|i| (((i * 37) ^ (i >> 4)) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    for max_pinned in [128 * 1024usize, 0usize] {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: max_pinned,
                max_pageable_bytes: 128 * 1024,
                chunk_bytes: 64 * 1024,
                num_io_buffers: 2,
                io_buffer_bytes: 8192,
                direct_io: true,
            },
        )
        .unwrap();

        let w0 = store
            .register_entry(EntryBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 0 },
                nbytes: 2048,
            })
            .unwrap();
        let w1 = store
            .register_entry(EntryBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 4096 },
                nbytes: 2048,
            })
            .unwrap();
        let w_big = store
            .register_entry(EntryBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 16_384 },
                nbytes: 12_288, // > 8192B bounce slot
            })
            .unwrap();
        let targets = [(w0, 0), (w1, 2048 + 64), (w_big, 8192)];
        let mut region = vec![0xAAu8; 8192 + 12_288];
        let s = StreamHandle(1);

        let t1 = transfer_region_into(&store, &mut region, &targets, s, None).unwrap();
        store.sync_ticket(None, t1).unwrap();
        let st1 = store.stats();
        assert_eq!(st1.disk_reads, 3);
        if max_pinned > 0 {
            assert_eq!(st1.num_pinned_entries, 3);
            assert_eq!(st1.num_pageable_entries, 0);
        } else {
            assert_eq!(st1.num_pinned_entries, 0);
            assert_eq!(st1.num_pageable_entries, 3);
            assert_eq!(st1.io_buffer_reserved_bytes, 0);
        }

        region.fill(0x55);
        let t2 = transfer_region_into(&store, &mut region, &targets, s, None).unwrap();
        store.sync_ticket(None, t2).unwrap();
        let st2 = store.stats();
        assert_eq!(st2.disk_reads, 3); // 0 re-reads on warm reload
        if max_pinned > 0 {
            assert_eq!(st2.pinned_hits, 3);
        } else {
            assert_eq!(st2.pageable_hits, 3);
        }
        assert_eq!(&region[0..2048], &data[0..2048]);
        assert_eq!(&region[2112..4160], &data[4096..6144]);
        assert_eq!(&region[8192..8192 + 12_288], &data[16_384..16_384 + 12_288]);
    }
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
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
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
    let (r_null, r_wrap, r_empty, r_reg_empty, r_reg_null) = unsafe {
        (
            store.transfer_to_gpu(w, 0, s, None),
            store.transfer_to_gpu(w, usize::MAX - 8, s, None),
            store.transfer_to_gpu(w_empty, 0, s, None),
            store.transfer_region_to_gpu(0, 0, &[(w_empty, 0)], s, None),
            store.transfer_region_to_gpu(0, 64, &[(w, 0)], s, None),
        )
    };
    assert!(matches!(r_null, Err(LoaderError::InvalidArgument(_))));
    assert!(matches!(r_wrap, Err(LoaderError::InvalidArgument(_))));
    assert_eq!(r_empty.unwrap(), 0);
    assert_eq!(r_reg_empty.unwrap(), 0);
    assert!(matches!(r_reg_null, Err(LoaderError::InvalidArgument(_))));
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
            num_io_buffers: 2,
            io_buffer_bytes: 2 * SZ,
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
    // Zero leaked EntryReadPins -> clear_idle reclaims `wa` cleanly.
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
        store.sync_ticket(None, t).unwrap();
    }
    let syncs_before = gpu.stats().stream_syncs;
    gpu.set_fail_h2d_on_call(2);
    let ptrs = [
        b0.as_mut_ptr() as usize,
        b1.as_mut_ptr() as usize,
        b2.as_mut_ptr() as usize,
    ];
    // SAFETY: `ptrs` point to live writable `FakeGpuRuntime` buffers of `SZ` bytes.
    let err = unsafe { store.transfer_batch_to_gpu(&[wa, wb, wc], &ptrs, s, None) }.unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert!(gpu.stats().stream_syncs > syncs_before);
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
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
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
        store.ticket_ring(Some(-1)),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        store.sync_ticket(Some(-1), 0),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        store.is_ticket_complete(Some(-1), 0),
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
        assert!(matches!(
            store.transfer_region_to_gpu(0, 0, &[], StreamHandle(1), Some(-1)),
            Err(LoaderError::InvalidArgument(_))
        ));
    }

    // Per-device ring cache reuses the exact same ring per device, resolves `None` to active device,
    // and isolates distinct devices.
    gpu.set_device(0).unwrap();
    let r0_a = store.ticket_ring(Some(0)).unwrap();
    let r0_b = store.ticket_ring(Some(0)).unwrap();
    let r_none_0 = store.ticket_ring(None).unwrap();
    let r1 = store.ticket_ring(Some(1)).unwrap();
    gpu.set_device(1).unwrap();
    let r_none_1 = store.ticket_ring(None).unwrap();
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
    store.sync_ticket(Some(0), t0_a).unwrap();
    assert!(store.is_ticket_complete(Some(0), t0_a).unwrap());
    assert!(!store.is_ticket_complete(Some(0), t0_b).unwrap());
    assert!(!store.is_ticket_complete(Some(1), t1).unwrap());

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
                num_io_buffers: 1,
                io_buffer_bytes: 4096,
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
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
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
            num_io_buffers: 1,
            io_buffer_bytes: 4096,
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

    // Hold a live EntryReadPin while unregister removes `w` from `registry`:
    // `cached` still retains the span until the pin drops, yet `read_cpu_bytes` must reject `w`.
    let pin = {
        let mut g = store.cache.lock();
        let p = EntryReadPin::acquire(&store.cache, &mut g, w);
        g.begin_unregister(w);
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

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn uncached_packed_record_streams_incrementally_across_bounce_slots() {
    let dir = tempfile::tempdir().unwrap();
    let f1_bytes: Vec<u8> = (0..5000usize).map(|i| ((i * 7 + 3) % 251) as u8).collect();
    let f2_bytes: Vec<u8> = (0..4500usize)
        .map(|i| ((i * 13 + 11) % 241) as u8)
        .collect();
    let p1 = dir.path().join("s1.bin");
    let p2 = dir.path().join("s2.bin");
    std::fs::write(&p1, &f1_bytes).unwrap();
    std::fs::write(&p2, &f2_bytes).unwrap();
    let fp1 = Arc::new(FileFingerprint::from_path(&p1).unwrap());
    let fp2 = Arc::new(FileFingerprint::from_path(&p2).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4096,
            max_pageable_bytes: 0,
            chunk_bytes: 4096,
            num_io_buffers: 2,
            io_buffer_bytes: 2048,
            direct_io: false,
        },
    )
    .unwrap();

    // 1. Tight-cover multi-file concatenation (9500B > 4096B RAM budget, > 2048B bounce slot).
    let concat_id = store
        .register_entry(EntryBacking::PackedRecord {
            record_stride: 9500,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 5000,
                    source: PackedFieldSource::File {
                        fp: Arc::clone(&fp1),
                        layout: SliceLayout::Contiguous { offset: 0 },
                        nbytes: 5000,
                    },
                },
                PackedField {
                    record_offset: 5000,
                    nbytes: 4500,
                    source: PackedFieldSource::File {
                        fp: Arc::clone(&fp2),
                        layout: SliceLayout::Contiguous { offset: 0 },
                        nbytes: 4500,
                    },
                },
            ],
        })
        .unwrap();
    let mut dst = vec![0xAAu8; 9500];
    let tk = transfer_into(&store, concat_id, &mut dst, StreamHandle(1), None).unwrap();
    store.sync_ticket(None, tk).unwrap();
    assert_eq!(&dst[..5000], &f1_bytes[..]);
    assert_eq!(&dst[5000..], &f2_bytes[..]);
    assert_eq!(store.stats().num_pinned_entries, 0);

    // 2. Padded record with zeroed gap and in-memory tail spanning bounce boundaries.
    let mem_tail: Vec<u8> = (0..1000usize).map(|i| ((i * 5 + 1) % 256) as u8).collect();
    let padded_id = store
        .register_entry(EntryBacking::PackedRecord {
            record_stride: 6000,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 3000,
                    source: PackedFieldSource::File {
                        fp: Arc::clone(&fp1),
                        layout: SliceLayout::Contiguous { offset: 100 },
                        nbytes: 3000,
                    },
                },
                PackedField {
                    record_offset: 4000,
                    nbytes: 1000,
                    source: PackedFieldSource::Memory(Arc::new(mem_tail.clone())),
                },
            ],
        })
        .unwrap();
    let mut dst2 = vec![0xCCu8; 6000];
    let tk2 = transfer_into(&store, padded_id, &mut dst2, StreamHandle(1), None).unwrap();
    store.sync_ticket(None, tk2).unwrap();
    assert_eq!(&dst2[..3000], &f1_bytes[100..3100]);
    assert!(dst2[3000..4000].iter().all(|&b| b == 0));
    assert_eq!(&dst2[4000..5000], &mem_tail[..]);
    assert!(dst2[5000..].iter().all(|&b| b == 0));
    assert_eq!(store.stats().num_pinned_entries, 0);

    // 3. Invalid PackedRecord definitions fail fast at registration before any transfer.
    assert!(matches!(
        store.register_entry(EntryBacking::PackedRecord {
            record_stride: 6000,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 3000,
                    source: PackedFieldSource::File {
                        fp: Arc::clone(&fp1),
                        layout: SliceLayout::Contiguous { offset: 0 },
                        nbytes: 3000,
                    },
                },
                PackedField {
                    record_offset: 2500,
                    nbytes: 1000,
                    source: PackedFieldSource::Memory(Arc::new(mem_tail.clone())),
                },
            ],
        }),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        store.register_entry(EntryBacking::PackedRecord {
            record_stride: 512,
            fields: vec![PackedField {
                record_offset: 400,
                nbytes: 200,
                source: PackedFieldSource::Memory(Arc::new(vec![0u8; 200])),
            }],
        }),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        store.register_entry(EntryBacking::PackedRecord {
            record_stride: 512,
            fields: vec![PackedField {
                record_offset: 0,
                nbytes: 64,
                source: PackedFieldSource::Memory(Arc::new(mem_tail)),
            }],
        }),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        store.register_entry(EntryBacking::PackedRecord {
            record_stride: (isize::MAX as usize) + 1,
            fields: vec![],
        }),
        Err(LoaderError::InvalidArgument(_))
    ));
}

#[test]
fn cyclic_dense_loop_exceeding_pinned_has_zero_pinned_pageable_thrashing() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    // 3 blocks fit in pinned, 3 blocks fit in pageable; working set is 5 blocks (> pinned, <= total).
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 3 * SZ,
            max_pageable_bytes: 3 * SZ,
            chunk_bytes: 3 * SZ,
            num_io_buffers: 2,
            io_buffer_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let blocks: Vec<EntryId> = (0..5u8)
        .map(|i| {
            store
                .register_entry(EntryBacking::Memory(Arc::new(vec![0x10 + i; SZ])))
                .unwrap()
        })
        .collect();
    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];

    // Cycle 1: 3 blocks populate pinned, 2 blocks populate pageable.
    for (i, &wid) in blocks.iter().enumerate() {
        transfer_into(&store, wid, &mut dst, s, None).unwrap();
        assert_eq!(dst, vec![0x10 + i as u8; SZ]);
    }
    let st1 = store.stats();
    assert_eq!(st1.num_pinned_entries, 3);
    assert_eq!(st1.num_pageable_entries, 2);
    assert_eq!(st1.disk_reads, 5);
    assert_eq!(st1.promotions, 0);
    assert_eq!(st1.demotions, 0);

    // Additional full cycles (crossing 8x-budget periodic halving: 5 + 10*5 = 55 > 48 blocks):
    // must maintain 0 promotions, 0 demotions, and 0 new disk reads.
    let cycles = if cfg!(miri) { 10u64 } else { 25u64 };
    for _ in 0..cycles {
        for (i, &wid) in blocks.iter().enumerate() {
            transfer_into(&store, wid, &mut dst, s, None).unwrap();
            assert_eq!(dst[0], 0x10 + i as u8);
        }
    }
    let st_end = store.stats();
    assert_eq!(st_end.disk_reads, 5);
    assert_eq!(st_end.promotions, 0);
    assert_eq!(st_end.demotions, 0);
    assert_eq!(st_end.pinned_hits, cycles * 3);
    assert_eq!(st_end.pageable_hits, cycles * 2);
}

#[test]
fn cyclic_dense_loop_exceeding_total_ram_has_zero_disk_thrashing_across_decays() {
    const SZ: usize = 4096;
    // Test 5 (1.67x), 9 (3x), and 100 (33.3x >> 8x decay window!) blocks on 3-block RAM.
    // Under Miri, 28 (> 8 * 3 = 24) blocks x 3 cycles crosses the 8x decay window every cycle.
    let (block_counts, cycles): (&[usize], u64) = if cfg!(miri) {
        (&[5, 28], 3)
    } else {
        (&[5, 9, 100], 15)
    };
    for &num_blocks in block_counts {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 3 * SZ,
                max_pageable_bytes: 0,
                chunk_bytes: 3 * SZ,
                num_io_buffers: 2,
                io_buffer_bytes: SZ,
                direct_io: false,
            },
        )
        .unwrap();

        let blocks: Vec<EntryId> = (0..num_blocks)
            .map(|i| {
                store
                    .register_entry(EntryBacking::Memory(Arc::new(vec![(i + 1) as u8; SZ])))
                    .unwrap()
            })
            .collect();
        let s = StreamHandle(1);
        let mut dst = vec![0u8; SZ];

        // Cycle 1 admits the first 3 blocks into pinned RAM.
        for &wid in &blocks {
            transfer_into(&store, wid, &mut dst, s, None).unwrap();
        }
        assert_eq!(store.stats().num_pinned_entries, 3);
        assert_eq!(store.stats().disk_reads, num_blocks as u64);

        // Subsequent cycles cross periodic halvings; cached blocks must NEVER be
        // evicted by equal-frequency cyclic siblings (exactly 3 pinned hits per cycle).
        for cycle in 1..=cycles {
            for (i, &wid) in blocks.iter().enumerate() {
                transfer_into(&store, wid, &mut dst, s, None).unwrap();
                assert_eq!(dst[0], (i + 1) as u8);
            }
            let st = store.stats();
            assert_eq!(
                st.pinned_hits,
                cycle * 3,
                "thrashing detected on cycle {cycle} for {num_blocks} blocks"
            );
            assert_eq!(
                st.disk_reads,
                num_blocks as u64 + cycle * (num_blocks as u64 - 3)
            );
        }
    }
}

#[test]
fn hot_moe_expert_climbs_and_promotes_and_periodic_decay_ages_out_stale_weights() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: 2 * SZ,
            num_io_buffers: 2,
            io_buffer_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let e0 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x10; SZ])))
        .unwrap();
    let e1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x20; SZ])))
        .unwrap();
    let e2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x30; SZ])))
        .unwrap();
    let e3 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x40; SZ])))
        .unwrap();
    let e_new = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x50; SZ])))
        .unwrap();
    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];

    // Fill pinned = [e0(1), e1(1)], pageable = [e2(1), e3(1)].
    for &w in &[e0, e1, e2, e3] {
        transfer_into(&store, w, &mut dst, s, None).unwrap();
    }
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().num_pageable_entries, 2);

    // 1. Hot expert `e2` climbs in pageable: hit 1 (`freq=2`) stays in pageable;
    //    hit 2 (`freq=3 >= e0(1) + 2`) promotes to pinned and demotes LRU `e0` to pageable.
    let reads_before = store.stats().disk_reads;
    transfer_into(&store, e2, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().promotions, 0);
    transfer_into(&store, e2, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().promotions, 1);
    assert_eq!(store.stats().demotions, 1);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(dst, vec![0x30; SZ]);

    // 2. Saturate pinned residents `[e1, e2]` to `MAX_FREQ = 7`, then stop touching them.
    //    Without calling `cool_entries`, repeated reads of `e_new` trigger periodic halvings
    //    that age `[e1, e2]` down until `e_new` beats them and promotes into pinned RAM.
    for _ in 0..8 {
        transfer_into(&store, e1, &mut dst, s, None).unwrap();
        transfer_into(&store, e2, &mut dst, s, None).unwrap();
    }
    let mut admitted_pinned = false;
    for _ in 0..120 {
        let pinned_before = store.stats().pinned_hits;
        transfer_into(&store, e_new, &mut dst, s, None).unwrap();
        assert_eq!(dst, vec![0x50; SZ]);
        if store.stats().pinned_hits > pinned_before {
            admitted_pinned = true;
            break;
        }
    }
    assert!(
        admitted_pinned,
        "periodic halving must eventually age out stale saturated weights"
    );
}

#[test]
fn cool_entries_enables_step1_eviction_model_switch_and_pageable_lru_demotion() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: 2 * SZ,
            num_io_buffers: 2,
            io_buffer_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let mk = |byte: u8| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![byte; SZ])))
            .unwrap()
    };
    let (z0, z1) = (mk(0xA0), mk(0xA1));
    let (a0, a1) = (mk(0xB0), mk(0xB1));
    let (b0, b1) = (mk(0xC0), mk(0xC1));
    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];

    // Load Model Z -> pinned, then unload (cool).
    transfer_into(&store, z0, &mut dst, s, None).unwrap();
    transfer_into(&store, z1, &mut dst, s, None).unwrap();
    store.cool_entries(&[z0, z1]);

    // Load Model A -> Step 1 enters pinned, demoting cooled Z to pageable.
    transfer_into(&store, a0, &mut dst, s, None).unwrap();
    transfer_into(&store, a1, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().demotions, 2);
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().num_pageable_entries, 2);

    // Saturate Model A to freq = 7, then unload (cool).
    for _ in 0..8 {
        transfer_into(&store, a0, &mut dst, s, None).unwrap();
        transfer_into(&store, a1, &mut dst, s, None).unwrap();
    }
    store.cool_entries(&[a0, a1]);

    // Load Model B -> Step 1 enters pinned immediately, demoting cooled A into pageable
    // and evicting older cooled Z (`0 == 0` LRU tie-breaking on demotion).
    transfer_into(&store, b0, &mut dst, s, None).unwrap();
    transfer_into(&store, b1, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().demotions, 4);

    // B hits pinned with 0 disk reads; A hits pageable with 0 disk reads; Z misses to disk.
    let st_mid = store.stats();
    transfer_into(&store, b0, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xC0; SZ]);
    transfer_into(&store, b1, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xC1; SZ]);
    assert_eq!(store.stats().pinned_hits, st_mid.pinned_hits + 2);
    assert_eq!(store.stats().disk_reads, st_mid.disk_reads);

    let st_before_a = store.stats();
    transfer_into(&store, a0, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xB0; SZ]);
    transfer_into(&store, a1, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xB1; SZ]);
    assert_eq!(store.stats().pageable_hits, st_before_a.pageable_hits + 2);
    assert_eq!(store.stats().disk_reads, st_before_a.disk_reads);

    let st_before_z = store.stats();
    transfer_into(&store, z0, &mut dst, s, None).unwrap();
    assert_eq!(dst, vec![0xA0; SZ]);
    assert_eq!(store.stats().disk_reads, st_before_z.disk_reads + 1);
}

#[test]
fn graph_stager_host_callback_admits_into_reserved_pinned_and_pageable_with_zero_gpu_api_calls() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: 2 * SZ,
            num_io_buffers: 2,
            io_buffer_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let mk = |byte: u8| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![byte; SZ])))
            .unwrap()
    };
    // Pre-reserve the full 2-slot pinned slab before entering capture/Host-Node mode.
    let w_done = mk(0x01);
    let w_inflight = mk(0x02);
    store.reserve_pinned_for(&[w_done, w_inflight]);
    assert_eq!(store.stats().pinned_reserved_bytes, 2 * SZ);
    assert_eq!(gpu.stats().registered_regions, 1);

    let w_new1 = mk(0x11);
    let w_new2 = mk(0x22);
    let w_new3 = mk(0x33);
    let w_climb = mk(0x44);

    let s = StreamHandle(1);
    let mut gpu_dst1 = vec![0u8; SZ];
    let mut gpu_dst2 = vec![0u8; SZ];
    // Put w_done (synced -> known complete) and w_inflight (still pending!) in pinned, cool both.
    let t_done = transfer_into(&store, w_done, &mut gpu_dst1, s, None).unwrap();
    store.sync_ticket(None, t_done).unwrap();
    let _t_inflight = transfer_into(&store, w_inflight, &mut gpu_dst2, s, None).unwrap();
    store.cool_entries(&[w_done, w_inflight]);

    // Snapshot every GPU API counter; Host-Node `read_cpu_ranges` must invoke ZERO GPU APIs.
    let before = gpu.stats();

    // 1. Read w_new1, w_new2, w_new3 via Host-Node callback path:
    //    - w_new1 evicts completed cooled `w_done` into the pre-reserved pinned slab (demoting
    //      `w_done` to pageable) without touching in-flight `w_inflight`!
    //    - w_new2 enters free pageable slot.
    //    - w_new3 evicts cooled `w_done` (`freq=0`) in pageable and enters pageable.
    let mut batch_buf = vec![0u8; 3 * SZ];
    store
        .read_cpu_ranges(
            &mut batch_buf,
            &[
                CpuReadRange {
                    id: w_new1,
                    src_offset: 0,
                    dst_offset: 0,
                    len: SZ,
                },
                CpuReadRange {
                    id: w_new2,
                    src_offset: 0,
                    dst_offset: SZ,
                    len: SZ,
                },
                CpuReadRange {
                    id: w_new3,
                    src_offset: 0,
                    dst_offset: 2 * SZ,
                    len: SZ,
                },
            ],
        )
        .unwrap();
    assert_eq!(&batch_buf[0..SZ], &[0x11; SZ]);
    assert_eq!(&batch_buf[SZ..2 * SZ], &[0x22; SZ]);
    assert_eq!(&batch_buf[2 * SZ..3 * SZ], &[0x33; SZ]);
    assert_eq!(store.stats().num_pinned_entries, 2); // w_inflight + w_new1
    assert_eq!(store.stats().num_pageable_entries, 2); // w_new2 + w_new3

    // 2. Replay w_new1 via `read_cpu_ranges` -> hits pinned RAM with 0 new disk reads!
    let reads_before = store.stats().disk_reads;
    let pin_hits_before = store.stats().pinned_hits;
    let mut one_buf = vec![0u8; SZ];
    store
        .read_cpu_ranges(
            &mut one_buf,
            &[CpuReadRange {
                id: w_new1,
                src_offset: 0,
                dst_offset: 0,
                len: SZ,
            }],
        )
        .unwrap();
    assert_eq!(one_buf, vec![0x11; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(store.stats().pinned_hits, pin_hits_before + 1);

    // 3. Rejected misses still increment `freq` on every Host-Node read:
    //    `w_climb` misses twice (`freq=1, 2 < 1+2`), then admits on the 3rd read (`freq=3`)
    //    and hits RAM with 0 disk reads on the 4th read!
    for _ in 0..3 {
        one_buf.fill(0);
        store
            .read_cpu_ranges(
                &mut one_buf,
                &[CpuReadRange {
                    id: w_climb,
                    src_offset: 0,
                    dst_offset: 0,
                    len: SZ,
                }],
            )
            .unwrap();
        assert_eq!(one_buf, vec![0x44; SZ]);
    }
    let reads_after_admit = store.stats().disk_reads;
    one_buf.fill(0);
    store
        .read_cpu_ranges(
            &mut one_buf,
            &[CpuReadRange {
                id: w_climb,
                src_offset: 0,
                dst_offset: 0,
                len: SZ,
            }],
        )
        .unwrap();
    assert_eq!(one_buf, vec![0x44; SZ]);
    assert_eq!(store.stats().disk_reads, reads_after_admit);

    // Verify ZERO GPU API calls across all Host-Node operations above!
    let after = gpu.stats();
    assert_eq!(after.host_register_calls, before.host_register_calls);
    assert_eq!(after.host_unregister_calls, before.host_unregister_calls);
    assert_eq!(after.event_queries, before.event_queries);
    assert_eq!(after.event_syncs, before.event_syncs);
    assert_eq!(after.stream_syncs, before.stream_syncs);
    assert_eq!(after.stream_queries, before.stream_queries);
    assert_eq!(after.h2d_calls, before.h2d_calls);
    assert_eq!(after.events_created, before.events_created);
    assert_eq!(after.events_destroyed, before.events_destroyed);
    assert_eq!(after.registered_regions, before.registered_regions);
}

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
            num_io_buffers: 1,
            io_buffer_bytes: SZ,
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

    // Best-effort under host_register failure: stops cleanly with 0 leaked regions.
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
fn multi_ticket_batch_sync_and_budget_shrink_preserve_host_node_eviction_and_bounds() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: 2 * SZ,
            num_io_buffers: 2,
            io_buffer_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let mk = |byte: u8| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![byte; SZ])))
            .unwrap()
    };
    let (w0, w1, w2, w3) = (mk(0x11), mk(0x22), mk(0x33), mk(0x44));
    let s = StreamHandle(1);

    // 1. Multi-ticket cold batch stamps tickets 1 and 2 on stream `s` and returns only `last_ticket` (2).
    //    Syncing only `last_ticket` must complete BOTH tickets via stream FIFO so `cool_entries` +
    //    Host-Node `read_cpu_ranges` can evict both `w0` and `w1` with ZERO GPU API calls!
    let mut d0 = vec![0u8; SZ];
    let mut d1 = vec![0u8; SZ];
    // SAFETY: `d0` and `d1` are live writable CPU buffers passed to `FakeGpuRuntime`.
    let last_tk = unsafe {
        store
            .transfer_batch_to_gpu(
                &[w0, w1],
                &[d0.as_mut_ptr() as usize, d1.as_mut_ptr() as usize],
                s,
                None,
            )
            .unwrap()
    };
    assert_eq!(last_tk, 2);
    store.sync_ticket(None, last_tk).unwrap();
    store.cool_entries(&[w0, w1]);

    let before = gpu.stats();
    let mut host_buf = vec![0u8; 2 * SZ];
    store
        .read_cpu_ranges(
            &mut host_buf,
            &[
                CpuReadRange {
                    id: w2,
                    src_offset: 0,
                    dst_offset: 0,
                    len: SZ,
                },
                CpuReadRange {
                    id: w3,
                    src_offset: 0,
                    dst_offset: SZ,
                    len: SZ,
                },
            ],
        )
        .unwrap();
    assert_eq!(&host_buf[..SZ], &[0x33; SZ]);
    assert_eq!(&host_buf[SZ..], &[0x44; SZ]);
    let after = gpu.stats();
    assert_eq!(after.event_queries, before.event_queries);
    assert_eq!(after.host_register_calls, before.host_register_calls);
    assert_eq!(after.host_unregister_calls, before.host_unregister_calls);

    // Verify both `w2` and `w3` actually admitted into pinned RAM (0 disk reads on replay!).
    let reads_before = store.stats().disk_reads;
    host_buf.fill(0);
    store
        .read_cpu_ranges(
            &mut host_buf,
            &[
                CpuReadRange {
                    id: w2,
                    src_offset: 0,
                    dst_offset: 0,
                    len: SZ,
                },
                CpuReadRange {
                    id: w3,
                    src_offset: 0,
                    dst_offset: SZ,
                    len: SZ,
                },
            ],
        )
        .unwrap();
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // 2. Shrinking `max_pinned_bytes` from 2*SZ -> SZ while an active `EntryReadPin` retains
    //    the 2*SZ slab must NEVER allow new allocations to exceed `used_bytes <= max_pinned_bytes`.
    let pin = {
        let mut g = store.cache.lock();
        EntryReadPin::acquire(&store.cache, &mut g, w2)
    };
    store.set_budgets(SZ, 0).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1); // w3 evicted, w2 pinned by active reader
    assert_eq!(store.stats().pinned_used_bytes, SZ);
    assert_eq!(store.stats().pinned_reserved_bytes, 2 * SZ); // oversized slab retained

    // Reading `w0` via Host-Node callback must NOT bypass `used_bytes <= max_pinned_bytes`
    // by filling the free half of the retained 2*SZ slab!
    let mut b0 = vec![0u8; SZ];
    store
        .read_cpu_ranges(
            &mut b0,
            &[CpuReadRange {
                id: w0,
                src_offset: 0,
                dst_offset: 0,
                len: SZ,
            }],
        )
        .unwrap();
    assert!(
        store.stats().pinned_used_bytes <= store.stats().max_pinned_bytes,
        "used_bytes {} exceeded shrunk max_pinned_bytes {}",
        store.stats().pinned_used_bytes,
        store.stats().max_pinned_bytes
    );
    drop(pin);
}

#[test]
fn host_callback_partial_chunked_read_admits_full_weight_with_zero_gpu_apis() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 4 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: 4 * SZ,
            num_io_buffers: 2,
            io_buffer_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    // 3 * SZ weight read in 3 SZ-sized chunks (simulating chunked mailbox staging on >4 MiB weights).
    let payload: Vec<u8> = (0..3 * SZ).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    let w_big = store
        .register_entry(EntryBacking::Memory(Arc::new(payload.clone())))
        .unwrap();
    store.reserve_pinned_for(&[w_big]);
    assert!(store.stats().pinned_reserved_bytes >= 3 * SZ);

    let before = gpu.stats();
    let mut chunk_buf = vec![0u8; SZ];
    // Pass 1: chunk 0 (src_offset=0, len=SZ < 3*SZ) admits the full weight; chunks 1 and 2 hit RAM
    // without double-counting logical hits (src_offset > 0).
    for c in 0..3usize {
        chunk_buf.fill(0);
        store
            .read_cpu_ranges(
                &mut chunk_buf,
                &[CpuReadRange {
                    id: w_big,
                    src_offset: c * SZ,
                    dst_offset: 0,
                    len: SZ,
                }],
            )
            .unwrap();
        assert_eq!(&chunk_buf[..], &payload[c * SZ..(c + 1) * SZ]);
    }
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().disk_reads, 1);
    assert_eq!(store.stats().pinned_hits, 0);

    // Pass 2: all 3 chunks hit pinned RAM with 0 new disk reads and 1 logical pinned hit!
    for c in 0..3usize {
        chunk_buf.fill(0);
        store
            .read_cpu_ranges(
                &mut chunk_buf,
                &[CpuReadRange {
                    id: w_big,
                    src_offset: c * SZ,
                    dst_offset: 0,
                    len: SZ,
                }],
            )
            .unwrap();
        assert_eq!(&chunk_buf[..], &payload[c * SZ..(c + 1) * SZ]);
    }
    assert_eq!(store.stats().disk_reads, 1);
    assert_eq!(store.stats().pinned_hits, 1);

    // Batched multi-chunk read (like BounceBatch on >1 MiB weights): sibling chunks coalesce
    // into a single full-weight admission read (1 disk_read, not 3!) and 1 logical hit on replay.
    store.cool_entries(&[w_big]);
    let payload2: Vec<u8> = (0..3 * SZ).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
    let w_batched = store
        .register_entry(EntryBacking::Memory(Arc::new(payload2.clone())))
        .unwrap();
    let mut batch_buf = vec![0u8; 3 * SZ];
    let ranges: Vec<CpuReadRange> = (0..3usize)
        .map(|c| CpuReadRange {
            id: w_batched,
            src_offset: c * SZ,
            dst_offset: c * SZ,
            len: SZ,
        })
        .collect();
    store.read_cpu_ranges(&mut batch_buf, &ranges).unwrap();
    assert_eq!(batch_buf, payload2);
    assert_eq!(store.stats().disk_reads, 2);
    assert_eq!(store.stats().pinned_hits, 1);

    batch_buf.fill(0);
    store.read_cpu_ranges(&mut batch_buf, &ranges).unwrap();
    assert_eq!(batch_buf, payload2);
    assert_eq!(store.stats().disk_reads, 2);
    assert_eq!(store.stats().pinned_hits, 2);

    // Zero GPU API calls throughout Host-Node reads.
    let after = gpu.stats();
    assert_eq!(after.host_register_calls, before.host_register_calls);
    assert_eq!(after.host_unregister_calls, before.host_unregister_calls);
    assert_eq!(after.event_queries, before.event_queries);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn host_callback_file_partial_chunked_read_climbs_and_admits_full_weight() {
    const SZ: usize = 4096;
    let dir = tempfile::tempdir().unwrap();
    let p_a = dir.path().join("a.bin");
    let p_b = dir.path().join("b.bin");
    let data_a: Vec<u8> = (0..3 * SZ).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
    let data_b: Vec<u8> = (0..3 * SZ).map(|i| ((i * 43 + 11) & 0xFF) as u8).collect();
    std::fs::write(&p_a, &data_a).unwrap();
    std::fs::write(&p_b, &data_b).unwrap();
    let fp_a = Arc::new(FileFingerprint::from_path(&p_a).unwrap());
    let fp_b = Arc::new(FileFingerprint::from_path(&p_b).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    // Holds exactly one 3*SZ weight in pinned RAM (0 pageable).
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 3 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: 3 * SZ,
            num_io_buffers: 2,
            io_buffer_bytes: SZ,
            direct_io: true,
        },
    )
    .unwrap();
    let wa = store
        .register_entry(EntryBacking::File {
            fp: fp_a,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 3 * SZ,
        })
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::File {
            fp: fp_b,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 3 * SZ,
        })
        .unwrap();
    store.reserve_pinned_for(&[wa]);

    let before = gpu.stats();
    let read_all_chunks = |wid: EntryId, expected: &[u8]| {
        let mut buf = vec![0u8; SZ];
        for c in 0..3usize {
            buf.fill(0);
            store
                .read_cpu_ranges(
                    &mut buf,
                    &[CpuReadRange {
                        id: wid,
                        src_offset: c * SZ,
                        dst_offset: 0,
                        len: SZ,
                    }],
                )
                .unwrap();
            assert_eq!(&buf[..], &expected[c * SZ..(c + 1) * SZ]);
        }
    };

    // Pass 1 on `wa`: chunk 0 reads full File backing and admits to pinned; chunks 1..2 hit RAM.
    read_all_chunks(wa, &data_a);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().disk_reads, 1);

    // `wb` misses at freq=1, 2 (< wa(1) + 2) without evicting `wa`, then climbs to freq=3 and
    // admits full file payload on pass 3 chunk 0 so pass 4 hits RAM with 0 new disk reads!
    read_all_chunks(wb, &data_b);
    read_all_chunks(wb, &data_b);
    let reads_before_admit = store.stats().disk_reads;
    read_all_chunks(wb, &data_b); // pass 3: freq=3 -> admits on chunk 0 (+1 disk read), chunks 1..2 hit!
    assert_eq!(store.stats().disk_reads, reads_before_admit + 1);
    read_all_chunks(wb, &data_b); // pass 4: 0 disk reads!
    assert_eq!(store.stats().disk_reads, reads_before_admit + 1);

    let after = gpu.stats();
    assert_eq!(after.host_register_calls, before.host_register_calls);
    assert_eq!(after.host_unregister_calls, before.host_unregister_calls);
    assert_eq!(after.event_queries, before.event_queries);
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
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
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
                    CpuReadRange {
                        id: b0,
                        src_offset: 0,
                        dst_offset: 0,
                        len: SZ,
                    },
                    CpuReadRange {
                        id: b1,
                        src_offset: 0,
                        dst_offset: SZ,
                        len: SZ,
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
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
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
                    CpuReadRange {
                        id: w0,
                        src_offset: 0,
                        dst_offset: 0,
                        len: 2 * SZ,
                    },
                    CpuReadRange {
                        id: w1,
                        src_offset: 0,
                        dst_offset: 2 * SZ,
                        len: 2 * SZ,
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
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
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
                &[CpuReadRange {
                    id: w_big,
                    src_offset: 0,
                    dst_offset: 0,
                    len: 3 * SZ,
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
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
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
                &[CpuReadRange {
                    id: w8,
                    src_offset: 0,
                    dst_offset: 0,
                    len: 2 * SZ,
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
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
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
fn fragmented_slab_eviction_does_not_destroy_cold_entries_when_contiguous_fit_impossible() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 4 * SZ,
            max_pageable_bytes: 0,
            chunk_bytes: 4 * SZ,
            num_io_buffers: 2,
            io_buffer_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();

    let mk = |b: u8, len: usize| {
        store
            .register_entry(EntryBacking::Memory(Arc::new(vec![b; len])))
            .unwrap()
    };
    let (c0, h1, c2, h3) = (mk(0x01, SZ), mk(0x02, SZ), mk(0x03, SZ), mk(0x04, SZ));
    let w_big = mk(0x99, 2 * SZ);
    let s = StreamHandle(1);
    let mut one = vec![0u8; SZ];

    // Fill the single 4*SZ slab as [c0(cold), h1(hot), c2(cold), h3(hot)]:
    // total cold bytes = 2*SZ, but non-adjacent so no contiguous 2*SZ run can be formed!
    for &w in &[c0, h1, c2, h3] {
        transfer_into(&store, w, &mut one, s, None).unwrap();
    }
    for _ in 0..6 {
        transfer_into(&store, h1, &mut one, s, None).unwrap();
        transfer_into(&store, h3, &mut one, s, None).unwrap();
    }
    store.cool_entries(&[c0, c2]);

    // Both direct transfer AND Host-Node read of `w_big` (2*SZ) must preserve c0 and c2!
    let mut big_dst = vec![0u8; 2 * SZ];
    transfer_into(&store, w_big, &mut big_dst, s, None).unwrap();
    assert_eq!(big_dst, vec![0x99; 2 * SZ]);
    assert_eq!(
        store.stats().num_pinned_entries,
        4,
        "direct transfer must not evict non-adjacent cold entries when contiguous fit is impossible"
    );

    big_dst.fill(0);
    store
        .read_cpu_ranges(
            &mut big_dst,
            &[CpuReadRange {
                id: w_big,
                src_offset: 0,
                dst_offset: 0,
                len: 2 * SZ,
            }],
        )
        .unwrap();
    assert_eq!(big_dst, vec![0x99; 2 * SZ]);
    assert_eq!(
        store.stats().num_pinned_entries,
        4,
        "Host-Node read must not evict non-adjacent cold entries when contiguous fit is impossible"
    );

    // Once `h1` is also cooled, [c0, h1] ARE adjacent -> w_big evicts only [c0, h1], preserving c2 & h3!
    store.cool_entries(&[h1]);
    transfer_into(&store, w_big, &mut big_dst, s, None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 3); // w_big + c2 + h3
    assert_eq!(store.stats().pinned_used_bytes, 4 * SZ);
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
            num_io_buffers: 2,
            io_buffer_bytes: SZ,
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

    // Subsequent misses must NOT keep retrying doomed host_register syscalls!
    for &w in &[w2, w3, w1, w2] {
        transfer_into(&store, w, &mut dst, s, None).unwrap();
    }
    assert_eq!(
        gpu.stats().host_register_calls,
        regs_after_first_fail,
        "latched driver pin ceiling must prevent repeated failed host_register calls"
    );

    // Existing pinned slab is still reused cleanly when `w0` cools (zero new host_register calls).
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

    // Stale `note_pinned_alloc_failed` from before a concurrent `clear_idle()` is ignored.
    let (_, stale_epoch, stale_res) = store.cache.lock().pinned_growth_state();
    store.clear_idle().unwrap();
    store
        .cache
        .lock()
        .note_pinned_alloc_failed(stale_epoch, stale_res, SZ);
    transfer_into(&store, w0, &mut dst, s, None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);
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
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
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
                &[CpuReadRange {
                    id: big,
                    src_offset: 0,
                    dst_offset: 0,
                    len: 3 * SZ,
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
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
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

        // Unload Model A (cool without explicit sync_ticket) and reserve Model B.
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
                &[CpuReadRange {
                    id: model_b,
                    src_offset: 0,
                    dst_offset: 0,
                    len: 3 * SZ,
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

        store.sync_ticket(None, t).unwrap();
        store.reserve_pinned_for(&[big]);
        assert_eq!(gpu.stats().host_unregister_calls, 3);
        assert_eq!(store.stats().pinned_reserved_bytes, 3 * SZ);
        assert_eq!(store.stats().num_pinned_entries, 0);
    }
}

#[test]
fn mutable_state_never_dropped_and_demotes_when_cooled_under_weight_pressure() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 8192,
            max_pageable_bytes: 8192,
            chunk_bytes: 4096,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    // Direct registration of EntryBacking::State is rejected; must use insert_state.
    assert!(
        store
            .register_entry(EntryBacking::State { nbytes: 4096 })
            .is_err()
    );

    let s1_data = vec![0xA1u8; 4096];
    let s2_data = vec![0xB2u8; 4096];
    let s1 = store.insert_state(&s1_data, false).unwrap();
    let s2 = store.insert_state(&s2_data, false).unwrap();
    assert_eq!(store.stats().num_state_entries, 2);
    assert_eq!(store.stats().state_used_bytes, 8192);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // Cool state entries (simulating `StateCache.unload(preserve=True)`) and stream active
    // diffusion weights -> state demotes pinned -> pageable with zero data loss!
    store.cool_entries(&[s1, s2]);
    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 4096])))
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 4096])))
        .unwrap();
    let w3 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x33u8; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    transfer_into(&store, w1, &mut dst, StreamHandle(1), None).unwrap();
    transfer_into(&store, w2, &mut dst, StreamHandle(1), None).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().num_pageable_entries, 2);
    assert_eq!(store.stats().num_state_entries, 2);
    assert_eq!(store.stats().demotions, 2);

    // Streaming a 3rd hot weight MUST NOT drop state from pageable!
    for _ in 0..4 {
        transfer_into(&store, w3, &mut dst, StreamHandle(1), None).unwrap();
    }
    assert_eq!(store.stats().num_state_entries, 2);

    // `clear_idle()` and `set_budgets(0, 0)` MUST NEVER drop live state!
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_state_entries, 2);
    assert_eq!(store.stats().state_used_bytes, 8192);

    store.set_budgets(0, 0).unwrap();
    assert_eq!(store.stats().num_state_entries, 2);

    let mut out1 = vec![0u8; 4096];
    let mut out2 = vec![0u8; 4096];
    store.read_state_into(s1, &mut out1).unwrap();
    store.read_state_into(s2, &mut out2).unwrap();
    assert_eq!(out1, s1_data);
    assert_eq!(out2, s2_data);

    // Overwrite in place and delete cleanly.
    let s1_new = vec![0xF9u8; 4096];
    store.overwrite_state(s1, &s1_new, false).unwrap();
    store.read_state_into(s1, &mut out1).unwrap();
    assert_eq!(out1, s1_new);
    store.delete_state(s1).unwrap();
    store.delete_state(s2).unwrap();
    assert_eq!(store.stats().num_state_entries, 0);
    assert_eq!(store.stats().state_used_bytes, 0);
}

#[test]
fn mutable_state_linux_zero_pageable_evicts_hot_weights_and_errors_at_capacity() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 8192,
            max_pageable_bytes: 0, // Linux default!
            chunk_bytes: 4096,
            num_io_buffers: 2,
            io_buffer_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();

    // Fill pinned RAM with hot weights (freq = 7).
    let w1 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 4096])))
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    for _ in 0..8 {
        transfer_into(&store, w1, &mut dst, StreamHandle(1), None).unwrap();
        transfer_into(&store, w2, &mut dst, StreamHandle(1), None).unwrap();
    }
    assert_eq!(store.stats().num_pinned_entries, 2);

    // Mandatory state insertion (Pass 2) displaces even hot discardable weights!
    let s1 = store.insert_state(&vec![0xA0u8; 4096], false).unwrap();
    let s2 = store.insert_state(&vec![0xB0u8; 4096], true).unwrap();
    assert_eq!(store.stats().num_state_entries, 2);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // Now total RAM is 100% live state: a 3rd state entry returns LoaderError::Capacity
    // while leaving s1 and s2 intact!
    let err = store.insert_state(&vec![0xC0u8; 4096], false).unwrap_err();
    assert!(matches!(err, LoaderError::Capacity(_)));

    // Weights and `reserve_pinned_for` MUST NOT drop cooled state when max_pageable_bytes == 0!
    store.cool_entries(&[s1, s2]);
    let big = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x99u8; 8192])))
        .unwrap();
    store.reserve_pinned_for(&[big]);
    transfer_into(&store, w1, &mut dst, StreamHandle(1), None).unwrap();
    assert_eq!(store.stats().num_state_entries, 2);
    let mut check = vec![0u8; 4096];
    store.read_state_into(s1, &mut check).unwrap();
    assert_eq!(check, vec![0xA0u8; 4096]);
    store.read_state_into(s2, &mut check).unwrap();
    assert_eq!(check, vec![0xB0u8; 4096]);
}

#[test]
fn reserve_pinned_with_cooled_live_state_and_mixed_weights_does_not_livelock() {
    const SZ: usize = 4096;
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = HostStore::new(
            gpu,
            HostStoreConfig {
                max_pinned_bytes: 4 * SZ,
                max_pageable_bytes: SZ,
                chunk_bytes: SZ,
                num_io_buffers: 1,
                io_buffer_bytes: SZ,
                direct_io: false,
            },
        )
        .unwrap();
        let s0 = store.insert_state(&vec![0x11; SZ], true).unwrap();
        let s1 = store.insert_state(&vec![0x22; SZ], true).unwrap();
        let s2 = store.insert_state(&vec![0x33; SZ], true).unwrap();
        let w_big = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0xAA; 3 * SZ])))
            .unwrap();
        let w_small = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0xBB; SZ])))
            .unwrap();

        store.reserve_pinned_for(&[w_big, w_small]);

        let mut buf = vec![0u8; SZ];
        for (sid, byte) in [(s0, 0x11), (s1, 0x22), (s2, 0x33)] {
            store.read_state_into(sid, &mut buf).unwrap();
            assert_eq!(buf, vec![byte; SZ]);
        }
        let _ = tx.send(());
    });
    assert!(
        rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok(),
        "reserve_pinned_for livelocked with cooled live state and mixed weight sizes"
    );
    handle.join().unwrap();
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
            num_io_buffers: 1,
            io_buffer_bytes: K,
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
