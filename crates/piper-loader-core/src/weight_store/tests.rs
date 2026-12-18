use super::*;
use crate::gpu_ffi::FakeGpuRuntime;
use std::fs::File;
use std::io::Write;

fn transfer_into(
    store: &WeightStore,
    id: WeightId,
    dst: &mut [u8],
    stream: StreamHandle,
    device_id: Option<i32>,
    cache_in_ram: bool,
) -> Result<u64> {
    // SAFETY: `dst` is a live writable CPU slice passed to `FakeGpuRuntime` in tests.
    unsafe {
        store.transfer_to_gpu(
            id,
            dst.as_mut_ptr() as usize,
            stream,
            device_id,
            cache_in_ram,
        )
    }
}

fn transfer_region_into(
    store: &WeightStore,
    dst: &mut [u8],
    targets: &[(WeightId, usize)],
    stream: StreamHandle,
    device_id: Option<i32>,
    cache_in_ram: bool,
) -> Result<u64> {
    // SAFETY: `dst` is a live writable CPU slice of `dst.len()` bytes passed to `FakeGpuRuntime`.
    unsafe {
        store.transfer_region_to_gpu(
            dst.as_mut_ptr() as usize,
            dst.len(),
            targets,
            stream,
            device_id,
            cache_in_ram,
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
    let store = WeightStore::new(
        gpu,
        WeightStoreConfig {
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
        .register_weight(WeightBacking::File {
            fp: fp.clone(),
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        })
        .unwrap();
    let wb = store
        .register_weight(WeightBacking::File {
            fp: fp.clone(),
            layout: SliceLayout::Contiguous { offset: 4096 },
            nbytes: 4096,
        })
        .unwrap();
    let wc = store
        .register_weight(WeightBacking::File {
            fp,
            layout: SliceLayout::Contiguous { offset: 8192 },
            nbytes: 4096,
        })
        .unwrap();

    let mut dst = vec![0u8; 4096];
    let s = StreamHandle(1);

    transfer_into(&store, wa, &mut dst, s, None, true).unwrap();
    assert_eq!(dst, payload_a);
    assert_eq!(store.stats().num_pinned_entries, 1);

    transfer_into(&store, wa, &mut dst, s, None, true).unwrap();
    assert_eq!(store.stats().pinned_hits, 1);

    transfer_into(&store, wb, &mut dst, s, None, true).unwrap();
    assert_eq!(dst, payload_b);
    assert_eq!(store.stats().demotions, 1);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 1);

    let reads_before = store.stats().disk_reads;
    transfer_into(&store, wa, &mut dst, s, None, true).unwrap();
    assert_eq!(dst, payload_a);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(store.stats().pageable_hits, 1);
    assert_eq!(store.stats().promotions, 1);

    transfer_into(&store, wc, &mut dst, s, None, false).unwrap();
    assert_eq!(dst, payload_c);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 1);
}

#[test]
fn packed_record_assembles_fields_into_single_dma() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::PackedRecord {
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
    transfer_into(&store, rec_id, &mut dst, StreamHandle(1), None, true).unwrap();
    assert_eq!(gpu.stats().h2d_calls - before, 1);
    assert_eq!(&dst[0..16], &[0xAA; 16]);
    assert_eq!(&dst[64..96], &[0xBB; 32]);
}

#[test]
fn shared_host_store_protects_inflight_pinned_and_bounce_across_gpu_rings() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    gpu.set_device(0).unwrap();

    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x11; 4096])))
        .unwrap();
    let wb = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x22; 4096])))
        .unwrap();
    let wc = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x33; 4096])))
        .unwrap();

    let mut dst0 = vec![0u8; 4096];
    let mut dst1 = vec![0u8; 4096];

    let t0 = transfer_into(&store, wa, &mut dst0, StreamHandle(10), Some(0), true).unwrap();
    assert!(!store.is_ticket_complete(Some(0), t0).unwrap());
    assert_eq!(store.stats().num_pinned_entries, 1);

    for _ in 0..2 {
        transfer_into(&store, wb, &mut dst1, StreamHandle(20), Some(1), true).unwrap();
        assert_eq!(gpu.last_h2d_device(), 1);
        assert_eq!(gpu.get_device().unwrap(), 0);
    }
    assert_eq!(dst1, vec![0x22; 4096]);
    assert_eq!(store.stats().num_pinned_entries, 1);
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert!(store.stats().io_buffer_reserved_bytes > 0);

    let syncs_before = gpu.stats().event_syncs;
    transfer_into(&store, wc, &mut dst0, StreamHandle(10), Some(0), false).unwrap();
    assert!(gpu.stats().event_syncs > syncs_before);
    assert_eq!(dst0, vec![0x33; 4096]);

    let syncs_before_unreg = gpu.stats().event_syncs;
    store.unregister_weight(wa).unwrap();
    assert!(gpu.stats().event_syncs > syncs_before_unreg);
    assert!(store.is_ticket_complete(Some(0), t0).unwrap());
    assert_eq!(store.stats().num_pinned_entries, 0);
}

#[test]
fn pageable_promotion_under_full_pageable_never_evicts_itself() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = WeightStore::new(
        gpu,
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0xAA; 4096])))
        .unwrap();
    let wb = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0xBB; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    let s = StreamHandle(1);

    transfer_into(&store, wa, &mut dst, s, None, true).unwrap();
    transfer_into(&store, wb, &mut dst, s, None, true).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 1);

    dst.fill(0);
    transfer_into(&store, wa, &mut dst, s, None, true).unwrap();
    assert_eq!(dst, vec![0xAA; 4096]);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().pinned_used_bytes, 4096);
    assert_eq!(store.stats().pageable_used_bytes, 0);
}

#[test]
fn cached_weight_tracks_distinct_streams_on_same_ring() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x42; 4096])))
        .unwrap();
    let mut dst1 = vec![0u8; 4096];
    let mut dst2 = vec![0u8; 4096];
    let s1 = StreamHandle(10);
    let s2 = StreamHandle(20);

    transfer_into(&store, wa, &mut dst1, s1, None, true).unwrap();
    transfer_into(&store, wa, &mut dst2, s2, None, true).unwrap();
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
    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x11; 64])))
        .unwrap();
    let w2 = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x22; 64])))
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
                true,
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
                true,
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
            &[w1, WeightId(999_999)],
            &[d1.as_mut_ptr() as usize, d2.as_mut_ptr() as usize],
            copy,
            None,
            true,
        )
    };
    assert!(res.is_err());
    assert_eq!(gpu.stats().stream_syncs, syncs_before + 1);
}

#[test]
fn alloc_with_eviction_trims_empty_slabs_for_oversized_weight() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    // Two 4096B slabs fill the 8192B cap; then an 8192B weight requires trimming them!
    let store = WeightStore::new(
        gpu,
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x11; 4096])))
        .unwrap();
    let s2 = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x22; 4096])))
        .unwrap();
    let big = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x99; 8192])))
        .unwrap();
    let mut dst4 = vec![0u8; 4096];
    let mut dst8 = vec![0u8; 8192];
    let s = StreamHandle(1);

    transfer_into(&store, s1, &mut dst4, s, None, true).unwrap();
    transfer_into(&store, s2, &mut dst4, s, None, true).unwrap();
    assert_eq!(store.stats().pinned_reserved_bytes, 8192);

    // Two touches pass 2-hit scan resistance; on the 2nd touch, `big` evicts s1+s2,
    // trims the empty 4096B slabs, and caches in a fresh 8192B slab!
    for _ in 0..2 {
        transfer_into(&store, big, &mut dst8, s, None, true).unwrap();
    }
    assert_eq!(dst8, vec![0x99; 8192]);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().pinned_used_bytes, 8192);
}

#[test]
fn pageable_promotion_is_deferred_while_active_reader_holds_pin() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = WeightStore::new(
        gpu,
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0xAA; 4096])))
        .unwrap();
    let wb = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0xBB; 4096])))
        .unwrap();
    let mut dst = vec![0u8; 4096];
    let s = StreamHandle(1);

    // Put `wa` in pageable RAM by loading `wa`, then `wb` (demotes `wa` to pageable RAM).
    transfer_into(&store, wa, &mut dst, s, None, true).unwrap();
    transfer_into(&store, wb, &mut dst, s, None, true).unwrap();
    assert_eq!(store.stats().num_pageable_entries, 1);

    // Simulate an active pageable RAM bounce reader holding `EntryReadPin` outside `cache`.
    let pin = {
        let mut g = store.cache.lock();
        EntryReadPin::acquire(&store.cache, &mut g, wa)
    };
    let promos_before = store.stats().promotions;
    dst.fill(0);
    transfer_into(&store, wa, &mut dst, s, None, true).unwrap();
    // Must bounce-stream without promoting or freeing `wa`'s pageable RAM span!
    assert_eq!(dst, vec![0xAA; 4096]);
    assert_eq!(store.stats().promotions, promos_before);
    assert_eq!(store.stats().num_pageable_entries, 1);

    // Once the active reader drops its pin, the next cached hit promotes cleanly.
    drop(pin);
    transfer_into(&store, wa, &mut dst, s, None, true).unwrap();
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
    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::File {
            fp: fp.clone(),
            layout: strided_layout.clone(),
            nbytes: 64,
        })
        .unwrap();
    let gather_layout = SliceLayout::gather(0, [(1, 5), (22, 7), (99, 4)]);
    let w_gather = store
        .register_weight(WeightBacking::File {
            fp: fp.clone(),
            layout: gather_layout.clone(),
            nbytes: 16,
        })
        .unwrap();
    let w_packed = store
        .register_weight(WeightBacking::PackedRecord {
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
    transfer_into(&store, w_strided, &mut dst_s, s, None, true).unwrap();
    assert_eq!(gpu.stats().h2d_calls - h2d_before, 1);
    assert_eq!(dst_s, exp_strided);

    // Uncached bounce transfer on gather layout -> exact bytes, does not populate pinned RAM.
    let mut dst_g = vec![0u8; 16];
    transfer_into(&store, w_gather, &mut dst_g, s, None, false).unwrap();
    assert_eq!(dst_g, exp_gather);
    assert_eq!(store.stats().num_pinned_entries, 1);

    // PackedRecord combining strided + gather fields -> 1 contiguous H2D DMA.
    let mut dst_p = vec![0u8; 128];
    let h2d_before = gpu.stats().h2d_calls;
    transfer_into(&store, w_packed, &mut dst_p, s, None, true).unwrap();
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
        let store = WeightStore::new(
            gpu.clone(),
            WeightStoreConfig {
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
            .register_weight(WeightBacking::File {
                fp: fp.clone(),
                layout: strided.clone(),
                nbytes: 10_000,
            })
            .unwrap();
        let wg = store
            .register_weight(WeightBacking::File {
                fp: fp.clone(),
                layout: gather.clone(),
                nbytes: 9500,
            })
            .unwrap();
        let s = StreamHandle(1);

        let mut dst_s = vec![0u8; 10_000];
        let before = gpu.stats().h2d_calls;
        transfer_into(&store, ws, &mut dst_s, s, None, false).unwrap();
        assert_eq!(dst_s, exp_strided);
        assert_eq!(gpu.stats().h2d_calls - before, 3); // ceil(10000 / 4096) incremental chunks

        let mut dst_g = vec![0u8; 9500];
        let before = gpu.stats().h2d_calls;
        transfer_into(&store, wg, &mut dst_g, s, None, false).unwrap();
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
        let store = WeightStore::new(
            gpu.clone(),
            WeightStoreConfig {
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
                .register_weight(WeightBacking::PackedRecord {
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
            .register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 40_000 },
                nbytes: 256,
            })
            .unwrap();
        let w_big = store
            .register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 50_000 },
                nbytes: 12_000, // > 8192B bounce slot
            })
            .unwrap();

        let s = StreamHandle(1);
        // Warm `w_pinned` into pinned RAM (or pageable RAM when max_pinned == 0).
        let mut warm_buf = vec![0u8; 256];
        transfer_into(&store, w_pinned, &mut warm_buf, s, None, true).unwrap();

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
        let t = transfer_region_into(&store, &mut gpu_region, &targets, s, None, false).unwrap();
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
    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::File {
            fp: fp_ok,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        })
        .unwrap();
    let w2 = store
        .register_weight(WeightBacking::File {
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
        false,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));
    assert_eq!(gpu.stats().h2d_calls, h2d_before);

    // Unknown WeightId rejected before DMA.
    let err = transfer_region_into(
        &store,
        &mut buf,
        &[(WeightId(999_999), 0)],
        StreamHandle(1),
        None,
        false,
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
        false,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
    assert!(gpu.stats().stream_syncs > syncs_before);

    // Pure Tier-2a bulk transfer must NOT eagerly allocate IoBufferRing.
    let gpu2 = Arc::new(FakeGpuRuntime::new());
    let store2 = WeightStore::new(
        gpu2.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x77u8; 256])))
        .unwrap();
    let mut tmp = vec![0u8; 256];
    transfer_into(&store2, w_hot, &mut tmp, StreamHandle(1), None, true).unwrap();
    assert_eq!(store2.stats().io_buffer_reserved_bytes, 0);
    let mut dst_hot = vec![0u8; 256];
    transfer_region_into(
        &store2,
        &mut dst_hot,
        &[(w_hot, 0)],
        StreamHandle(1),
        None,
        false,
    )
    .unwrap();
    assert_eq!(dst_hot, vec![0x77u8; 256]);
    assert_eq!(store2.stats().io_buffer_reserved_bytes, 0);

    // Overflowing IoBufferRing config must fail cleanly with InvalidArgument (never wrap).
    let store_ovf = WeightStore::new(
        gpu2.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![1u8; 64])))
        .unwrap();
    let err = transfer_region_into(
        &store_ovf,
        &mut dst_hot,
        &[(w_ovf, 0)],
        StreamHandle(1),
        None,
        false,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));
}

#[test]
fn bulk_gpu_region_caches_in_ram_batches_pinned_stamps_and_promotes_pageable() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let num_items = MAX_PINNED_DMA_BATCH + 6; // 70 items -> spans 2 batched pinned RAM stamps
    let stride = 4096usize;
    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
            max_pinned_bytes: num_items * stride,
            max_pageable_bytes: num_items * stride,
            chunk_bytes: 64 * 1024,
            num_io_buffers: 2,
            io_buffer_bytes: 16 * 1024,
            direct_io: false,
        },
    )
    .unwrap();

    let payloads: Vec<Vec<u8>> = (0..num_items)
        .map(|i| vec![(i as u8).wrapping_mul(7).wrapping_add(1); stride])
        .collect();
    let ids: Vec<WeightId> = payloads
        .iter()
        .map(|p| {
            store
                .register_weight(WeightBacking::Memory(Arc::new(p.clone())))
                .unwrap()
        })
        .collect();
    let targets: Vec<(WeightId, usize)> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i * stride))
        .collect();
    let expected: Vec<u8> = payloads.iter().flatten().copied().collect();

    let s = StreamHandle(1);
    let mut dst = vec![0u8; num_items * stride];

    // 1. Cold load with cache_in_ram=true admits all 70 items into pinned RAM.
    let t = transfer_region_into(&store, &mut dst, &targets, s, None, true).unwrap();
    store.sync_ticket(None, t).unwrap();
    assert_eq!(dst, expected);
    let st1 = store.stats();
    assert_eq!(st1.num_pinned_entries, num_items);
    assert_eq!(st1.num_pageable_entries, 0);
    assert_eq!(st1.disk_reads, num_items as u64);

    // 2. Warm reload hits pinned RAM with 0 new disk_reads and batched TicketRing stamps (2, not 70!).
    dst.fill(0);
    let events_before = gpu.stats().events_recorded;
    let t = transfer_region_into(&store, &mut dst, &targets, s, None, true).unwrap();
    store.sync_ticket(None, t).unwrap();
    assert_eq!(dst, expected);
    let st2 = store.stats();
    assert_eq!(st2.disk_reads, st1.disk_reads);
    assert_eq!(st2.pinned_hits, num_items as u64);
    assert_eq!(gpu.stats().events_recorded - events_before, 2);

    // 3. Competing model weights demote region items from pinned -> pageable; reloading with
    //    cache_in_ram=true serves from pageable RAM (0 disk_reads) and promotes back to pinned RAM.
    let rival_ids: Vec<WeightId> = (0..num_items)
        .map(|i| {
            store
                .register_weight(WeightBacking::Memory(Arc::new(vec![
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
        let rt = transfer_into(&store, rid, &mut rival_dst, s, None, true).unwrap();
        store.sync_ticket(None, rt).unwrap();
    }
    let st_after_rival = store.stats();
    assert!(st_after_rival.demotions > 0);
    assert!(st_after_rival.num_pageable_entries > 0);

    dst.fill(0);
    let t = transfer_region_into(&store, &mut dst, &targets, s, None, true).unwrap();
    store.sync_ticket(None, t).unwrap();
    assert_eq!(dst, expected);
    let st3 = store.stats();
    assert_eq!(st3.disk_reads, st_after_rival.disk_reads);
    assert!(st3.pageable_hits > 0);
    assert!(st3.promotions > 0);
    assert_eq!(st3.num_pinned_entries, num_items);

    // 4. Mid-batch H2D failure in transfer_pinned_region_run syncs stream and leaks zero pins.
    let syncs_before = gpu.stats().stream_syncs;
    gpu.set_fail_h2d_on_call(4);
    let err = transfer_region_into(&store, &mut dst, &targets, s, None, true).unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert!(gpu.stats().stream_syncs > syncs_before);
    // Zero leaked active_readers pins -> clear_idle() reclaims every cached entry!
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
    assert_eq!(store.stats().num_pageable_entries, 0);
}

#[test]
fn bulk_gpu_region_protects_pageable_siblings_scan_resistance_and_uncached_pageable() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    const SZ: usize = 4096;
    // pinned RAM fits 2 items (8 KiB), pageable RAM fits 2 items (8 KiB).
    let store = WeightStore::new(
        gpu,
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x10; SZ])))
        .unwrap();
    let w1 = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x20; SZ])))
        .unwrap();
    let h0 = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0xA0; SZ])))
        .unwrap();
    let h1 = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0xB0; SZ])))
        .unwrap();
    let cold = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0xCC; SZ])))
        .unwrap();
    let s = StreamHandle(1);
    let mut one = vec![0u8; SZ];

    // Fill pageable RAM with [w0, w1] and pinned RAM with [h0, h1].
    transfer_into(&store, w0, &mut one, s, None, true).unwrap();
    transfer_into(&store, w1, &mut one, s, None, true).unwrap();
    transfer_into(&store, h0, &mut one, s, None, true).unwrap();
    transfer_into(&store, h1, &mut one, s, None, true).unwrap();
    assert_eq!(store.stats().num_pinned_entries, 2);
    assert_eq!(store.stats().num_pageable_entries, 2);

    // 1. 2-hit scan resistance on bulk miss when both tiers are full: 1st miss stays out of RAM.
    let mut cold_dst = vec![0u8; SZ];
    let reads_before = store.stats().disk_reads;
    transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, None, true).unwrap();
    assert_eq!(cold_dst, vec![0xCC; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before + 1);
    // `cold` was not admitted (still in `seen_once`), so a second read with cache_in_ram=false
    // still reads from disk (and does not promote pageable RAM entries).
    transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, None, false).unwrap();
    assert_eq!(store.stats().disk_reads, reads_before + 2);

    // 2. cache_in_ram=false on pageable RAM hits serves from pageable RAM without promoting.
    let mut two = vec![0u8; 2 * SZ];
    let promos_before = store.stats().promotions;
    let pageable_before = store.stats().pageable_hits;
    let reads_before = store.stats().disk_reads;
    transfer_region_into(&store, &mut two, &[(w0, 0), (w1, SZ)], s, None, false).unwrap();
    assert_eq!(&two[..SZ], &[0x10; SZ]);
    assert_eq!(&two[SZ..], &[0x20; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(store.stats().pageable_hits, pageable_before + 2);
    assert_eq!(store.stats().promotions, promos_before);

    // 3. Within-batch sibling protection: promoting [w0, w1] together under 100% full
    //    pinned + pageable must NOT evict sibling `w1` before promoting it -> both promote!
    two.fill(0);
    let promos_before = store.stats().promotions;
    transfer_region_into(&store, &mut two, &[(w0, 0), (w1, SZ)], s, None, true).unwrap();
    assert_eq!(&two[..SZ], &[0x10; SZ]);
    assert_eq!(&two[SZ..], &[0x20; SZ]);
    assert_eq!(store.stats().promotions, promos_before + 2);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // 4. 2nd hit on `cold` (now in `seen_once`) admits into pinned RAM via bulk region transfer.
    cold_dst.fill(0);
    let reads_before = store.stats().disk_reads;
    transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, None, true).unwrap();
    assert_eq!(cold_dst, vec![0xCC; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before + 1);
    // Subsequent load of `cold` hits pinned RAM with 0 new disk reads.
    cold_dst.fill(0);
    transfer_region_into(&store, &mut cold_dst, &[(cold, 0)], s, None, true).unwrap();
    assert_eq!(cold_dst, vec![0xCC; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before + 1);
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
        let store = WeightStore::new(
            gpu.clone(),
            WeightStoreConfig {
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
            .register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 0 },
                nbytes: 2048,
            })
            .unwrap();
        let w1 = store
            .register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 4096 },
                nbytes: 2048,
            })
            .unwrap();
        let w_big = store
            .register_weight(WeightBacking::File {
                fp: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 16_384 },
                nbytes: 12_288, // > 8192B bounce slot
            })
            .unwrap();
        let targets = [(w0, 0), (w1, 2048 + 64), (w_big, 8192)];
        let mut region = vec![0xAAu8; 8192 + 12_288];
        let s = StreamHandle(1);

        let t1 = transfer_region_into(&store, &mut region, &targets, s, None, true).unwrap();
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
        let t2 = transfer_region_into(&store, &mut region, &targets, s, None, true).unwrap();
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
    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![1u8; 64])))
        .unwrap();
    let w_empty = store
        .register_weight(WeightBacking::Memory(Arc::new(Vec::new())))
        .unwrap();
    let s = StreamHandle(1);

    // SAFETY: `transfer_to_gpu` rejects null/wrapping `dst_gpu` before any DMA, and
    // zero-byte transfers never dereference `dst_gpu`.
    let (r_null, r_wrap, r_empty, r_reg_empty, r_reg_null) = unsafe {
        (
            store.transfer_to_gpu(w, 0, s, None, true),
            store.transfer_to_gpu(w, usize::MAX - 8, s, None, true),
            store.transfer_to_gpu(w_empty, 0, s, None, true),
            store.transfer_region_to_gpu(0, 0, &[(w_empty, 0)], s, None, true),
            store.transfer_region_to_gpu(0, 64, &[(w, 0)], s, None, true),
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
    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x11; SZ])))
        .unwrap();
    let wb = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x22; SZ])))
        .unwrap();
    let s = StreamHandle(1);
    let mut dst = vec![0u8; SZ];

    // 1. H2D failure right after cold pinned RAM insert leaves intact, idle cached bytes.
    gpu.set_fail_h2d_on_call(1);
    let err = transfer_into(&store, wa, &mut dst, s, None, true).unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.read_cpu_bytes(wa).unwrap(), vec![0x11; SZ]);
    // Zero leaked EntryReadPins -> clear_idle reclaims `wa` cleanly.
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);

    // 2. H2D failure right after pageable -> pinned promotion leaves intact, idle bytes.
    transfer_into(&store, wa, &mut dst, s, None, true).unwrap();
    transfer_into(&store, wb, &mut dst, s, None, true).unwrap(); // demotes `wa` to pageable RAM
    assert_eq!(store.stats().num_pageable_entries, 1);
    gpu.set_fail_h2d_on_call(1);
    let err = transfer_into(&store, wa, &mut dst, s, None, true).unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.read_cpu_bytes(wa).unwrap(), vec![0x11; SZ]);
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
    assert_eq!(store.stats().num_pageable_entries, 0);

    // 3. Mid-batch H2D failure in `transfer_batch_to_gpu` syncs stream and leaks zero pins.
    store.set_budgets(3 * SZ, 0).unwrap();
    let wc = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x33; SZ])))
        .unwrap();
    let mut b0 = vec![0u8; SZ];
    let mut b1 = vec![0u8; SZ];
    let mut b2 = vec![0u8; SZ];
    for (id, buf) in [(wa, &mut b0), (wb, &mut b1), (wc, &mut b2)] {
        let t = transfer_into(&store, id, buf, s, None, true).unwrap();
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
    let err =
        unsafe { store.transfer_batch_to_gpu(&[wa, wb, wc], &ptrs, s, None, true) }.unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert!(gpu.stats().stream_syncs > syncs_before);
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
}

#[test]
fn host_store_owns_per_device_ticket_rings_monotonically_and_validates_device_id() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    let store = WeightStore::new(
        gpu.clone(),
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x5Au8; 128])))
        .unwrap();
    let w_empty = store
        .register_weight(WeightBacking::Memory(Arc::new(Vec::new())))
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
            store.transfer_to_gpu(w_empty, 0, StreamHandle(1), Some(-1), true),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert!(matches!(
            store.transfer_batch_to_gpu(&[], &[], StreamHandle(1), Some(-1), true),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert!(matches!(
            store.transfer_region_to_gpu(0, 0, &[], StreamHandle(1), Some(-1), true),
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
    let t0_a = transfer_into(&store, w, &mut dst_a, StreamHandle(10), Some(0), true).unwrap();
    let t0_b = transfer_into(&store, w, &mut dst_b, StreamHandle(11), Some(0), true).unwrap();
    let t1 = transfer_into(&store, w, &mut dst_dev1, StreamHandle(20), Some(1), true).unwrap();
    assert_eq!(t0_a, 1);
    assert_eq!(t0_b, 2);
    assert_eq!(t1, 1);

    // clear_idle() must preserve per-device rings so tickets stay monotonic and syncable.
    store.clear_idle().unwrap();
    store.sync_ticket(Some(0), t0_a).unwrap();
    assert!(store.is_ticket_complete(Some(0), t0_a).unwrap());
    assert!(!store.is_ticket_complete(Some(0), t0_b).unwrap());
    assert!(!store.is_ticket_complete(Some(1), t1).unwrap());

    let t0_c = transfer_into(&store, w, &mut dst_a, StreamHandle(10), Some(0), true).unwrap();
    assert_eq!(t0_c, 3);

    // Dropping WeightStore drains in-flight leases and destroys all created GPU events.
    drop(store);
    let st = gpu.stats();
    assert!(st.events_created > 0);
    assert_eq!(st.events_created, st.events_destroyed);
}

#[test]
fn unaligned_budget_never_overruns_and_overflow_slab_bytes_rejected() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    assert!(matches!(
        WeightStore::new(
            gpu.clone(),
            WeightStoreConfig {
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

    let store = WeightStore::new(
        gpu,
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![1u8; 2048])))
        .unwrap();
    let w2 = store
        .register_weight(WeightBacking::Memory(Arc::new(vec![2u8; 2048])))
        .unwrap();
    let mut dst = vec![0u8; 2048];
    let s = StreamHandle(1);

    transfer_into(&store, w1, &mut dst, s, None, true).unwrap();
    transfer_into(&store, w2, &mut dst, s, None, true).unwrap(); // demotes w1 to pageable
    let st = store.stats();
    assert!(st.pinned_reserved_bytes <= st.max_pinned_bytes);
    assert!(st.pageable_reserved_bytes <= st.max_pageable_bytes);
    assert_eq!(st.pinned_reserved_bytes, 4096);
    assert_eq!(st.pageable_reserved_bytes, 4096);
}

#[test]
fn read_cpu_bytes_rejects_unregistering_weight_while_pinned_reader_active() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = WeightStore::new(
        gpu,
        WeightStoreConfig {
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
        .register_weight(WeightBacking::Memory(Arc::new(vec![0x77u8; 1024])))
        .unwrap();
    let mut dst = vec![0u8; 1024];
    transfer_into(&store, w, &mut dst, StreamHandle(1), None, true).unwrap();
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
    store.unregister_weight(w).unwrap();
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
    let store = WeightStore::new(
        gpu,
        WeightStoreConfig {
            max_pinned_bytes: 8192,
            max_pageable_bytes: 0,
            chunk_bytes: 8192,
            num_io_buffers: 2,
            io_buffer_bytes: 2048,
            direct_io: false,
        },
    )
    .unwrap();

    // 1. Tight-cover multi-file concatenation (9500B > 2048B bounce slot).
    let concat_id = store
        .register_weight(WeightBacking::PackedRecord {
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
    let tk = transfer_into(&store, concat_id, &mut dst, StreamHandle(1), None, false).unwrap();
    store.sync_ticket(None, tk).unwrap();
    assert_eq!(&dst[..5000], &f1_bytes[..]);
    assert_eq!(&dst[5000..], &f2_bytes[..]);
    assert_eq!(store.stats().num_pinned_entries, 0);

    // 2. Padded record with zeroed gap and in-memory tail spanning bounce boundaries.
    let mem_tail: Vec<u8> = (0..1000usize).map(|i| ((i * 5 + 1) % 256) as u8).collect();
    let padded_id = store
        .register_weight(WeightBacking::PackedRecord {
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
    let tk2 = transfer_into(&store, padded_id, &mut dst2, StreamHandle(1), None, false).unwrap();
    store.sync_ticket(None, tk2).unwrap();
    assert_eq!(&dst2[..3000], &f1_bytes[100..3100]);
    assert!(dst2[3000..4000].iter().all(|&b| b == 0));
    assert_eq!(&dst2[4000..5000], &mem_tail[..]);
    assert!(dst2[5000..].iter().all(|&b| b == 0));

    // 3. Invalid PackedRecord definitions fail fast at registration before any transfer.
    assert!(matches!(
        store.register_weight(WeightBacking::PackedRecord {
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
        store.register_weight(WeightBacking::PackedRecord {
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
        store.register_weight(WeightBacking::PackedRecord {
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
        store.register_weight(WeightBacking::PackedRecord {
            record_stride: (isize::MAX as usize) + 1,
            fields: vec![],
        }),
        Err(LoaderError::InvalidArgument(_))
    ));
}
