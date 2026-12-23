use super::*;
use std::fs::File;
use std::io::Write;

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
                    record_stride_bytes: 128,
                    fields: vec![
                        PackedField {
                            record_offset: 0,
                            nbytes: 40,
                            source: PackedFieldSource::File {
                                fingerprint: Arc::clone(&fp),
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
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 40_000 },
                nbytes: 256,
            })
            .unwrap();
        let w_big = store
            .register_entry(EntryBacking::File {
                fingerprint: Arc::clone(&fp),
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
        store.synchronize_ticket(t, None).unwrap();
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
            fingerprint: fp_ok,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 4096,
        })
        .unwrap();
    let w2 = store
        .register_entry(EntryBacking::File {
            fingerprint: fp_bad,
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

    let syncs_before = gpu.stats().stream_synchronizations;
    let err = transfer_region_into(
        &store,
        &mut buf,
        &[(w1, 0), (w2, 4096)],
        StreamHandle(1),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
    assert!(gpu.stats().stream_synchronizations > syncs_before);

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
    store.synchronize_ticket(t, None).unwrap();
    assert_eq!(dst, expected);
    let st1 = store.stats();
    assert_eq!(st1.num_pinned_entries, num_items);
    assert_eq!(st1.num_pageable_entries, 0);
    assert_eq!(st1.disk_reads, num_items as u64);

    // 2. Warm reload hits pinned RAM with 0 new disk_reads and batched TicketRing stamps (2, not 70!).
    dst.fill(0);
    let events_before = gpu.stats().events_recorded;
    let t = transfer_region_into(&store, &mut dst, &targets, s, None).unwrap();
    store.synchronize_ticket(t, None).unwrap();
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
        store.synchronize_ticket(rt, None).unwrap();
    }
    let st_after_rival = store.stats();
    assert_eq!(st_after_rival.demotions, rival_count as u64);
    assert_eq!(st_after_rival.num_pageable_entries, rival_count);

    store.cool_entries(&rival_ids);
    dst.fill(0);
    let t = transfer_region_into(&store, &mut dst, &targets, s, None).unwrap();
    store.synchronize_ticket(t, None).unwrap();
    assert_eq!(dst, expected);
    let st3 = store.stats();
    assert_eq!(st3.disk_reads, st_after_rival.disk_reads);
    assert_eq!(st3.pageable_hits, rival_count as u64);
    assert_eq!(st3.promotions, rival_count as u64);
    assert_eq!(st3.num_pinned_entries, num_items);

    // 4. Mid-batch H2D failure in transfer_pinned_region_run syncs stream and leaks zero pins.
    let syncs_before = gpu.stats().stream_synchronizations;
    gpu.set_fail_h2d_on_call(4);
    let err = transfer_region_into(&store, &mut dst, &targets, s, None).unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert!(gpu.stats().stream_synchronizations > syncs_before);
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
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 0 },
                nbytes: 2048,
            })
            .unwrap();
        let w1 = store
            .register_entry(EntryBacking::File {
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 4096 },
                nbytes: 2048,
            })
            .unwrap();
        let w_big = store
            .register_entry(EntryBacking::File {
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 16_384 },
                nbytes: 12_288, // > 8192B bounce slot
            })
            .unwrap();
        let targets = [(w0, 0), (w1, 2048 + 64), (w_big, 8192)];
        let mut region = vec![0xAAu8; 8192 + 12_288];
        let s = StreamHandle(1);

        let t1 = transfer_region_into(&store, &mut region, &targets, s, None).unwrap();
        store.synchronize_ticket(t1, None).unwrap();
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
        store.synchronize_ticket(t2, None).unwrap();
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
