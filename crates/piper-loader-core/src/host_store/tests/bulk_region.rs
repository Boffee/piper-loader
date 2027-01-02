use super::*;
use std::fs::File;
use std::io::Write;

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn bulk_gpu_batch_preserves_gaps_and_batches_pageable_stamp() {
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
                direct_io: true,
            },
        )
        .unwrap();

        // Register 32 small PackedRecords (each 128B: 40B file + 24B pad + 32B memory + 32B pad),
        // 1 cached item in the middle, and 1 larger item.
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
                nbytes: 12_000,
            })
            .unwrap();

        let s = StreamHandle(1);
        // Warm `w_pinned` into pinned RAM (or pageable RAM when max_pinned == 0).
        let mut warm_buf = vec![0u8; 256];
        transfer_into(&store, w_pinned, &mut warm_buf, s, None).unwrap();

        // Layout inside one GPU region with:
        // - items 0..16 placed contiguously (coalesced into 1 H2D when pageable)
        // - w_pinned right after item 15
        // - items 16..32 placed contiguously right after w_pinned
        // - an 80 KiB untouched gap filled with sentinel 0xCC
        // - w_big at the end
        let mut targets = Vec::new();
        let mut off = 0usize;
        for &w in &w_small[..16] {
            targets.push((w, off));
            off += 128;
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
        let big_off = big_gap_start + 80 * 1024;
        targets.push((w_big, big_off));
        let total_region = big_off + 12_000;

        let mut gpu_region = vec![0xCCu8; total_region];
        let events_before = gpu.stats().events_recorded;
        let h2d_before = gpu.stats().h2d_calls;
        let t = transfer_offsets_into(&store, &mut gpu_region, &targets, s, None).unwrap();
        store.synchronize_ticket(t, None).unwrap();
        let events_used = gpu.stats().events_recorded - events_before;
        let h2d_used = gpu.stats().h2d_calls - h2d_before;
        if max_pinned == 0 {
            // Every pageable entry keeps its own validated H2D range (never merging across
            // arbitrary destination pointers), while sharing a single TicketRing stamp.
            assert_eq!(h2d_used, targets.len() as u64);
            assert_eq!(
                events_used, 1,
                "expected 1 shared pageable TicketRing stamp, got {events_used}"
            );
        }

        // Verify every small packed item + zeroed internal padding.
        for i in 0..16usize {
            let base = i * 128;
            let file_off = i * 256 + 17;
            assert_eq!(&gpu_region[base..base + 40], &data[file_off..file_off + 40]);
            assert_eq!(&gpu_region[base + 40..base + 64], &[0u8; 24]);
            assert_eq!(
                &gpu_region[base + 64..base + 96],
                &vec![0x80u8.wrapping_add(i as u8); 32][..]
            );
            assert_eq!(&gpu_region[base + 96..base + 128], &[0u8; 32]);
        }
        // Verify pinned middle item was NOT clobbered.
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
        // Untouched gap must remain sentinel 0xCC.
        assert!(
            gpu_region[big_gap_start..big_off]
                .iter()
                .all(|&b| b == 0xCC)
        );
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
    // Overlapping CPU region targets rejected before touching disk.
    assert!(matches!(
        store.read_cpu_region(&mut buf, &[(w1, 0), (w2, 2048)]),
        Err(LoaderError::InvalidArgument(_))
    ));

    // Unknown EntryId rejected before DMA.
    let h2d_before = gpu.stats().h2d_calls;
    let err = transfer_offsets_into(
        &store,
        &mut buf,
        &[(EntryId(999_999), 0)],
        StreamHandle(1),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));
    assert_eq!(gpu.stats().h2d_calls, h2d_before);

    // Warm w1 into pinned RAM, then truncate w2's file so w1 succeeds H2D and w2 fails
    // disk read: must return CheckpointError AND synchronize the stream!
    let mut warm = vec![0u8; 4096];
    let t = transfer_into(&store, w1, &mut warm, StreamHandle(1), None).unwrap();
    store.synchronize_ticket(t, None).unwrap();

    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(&p_bad)
        .unwrap();
    f.set_len(128).unwrap();
    drop(f);

    let syncs_before = gpu.stats().stream_synchronizations;
    let err = transfer_offsets_into(
        &store,
        &mut buf,
        &[(w1, 0), (w2, 4096)],
        StreamHandle(1),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
    assert!(gpu.stats().stream_synchronizations > syncs_before);
}

#[cfg_attr(
    miri,
    ignore = "allocates >16 MiB staging buffers and uses OS file syscalls"
)]
#[test]
fn multi_batch_cold_pinned_admission_syncs_stream_when_later_batch_fails() {
    let dir = tempfile::tempdir().unwrap();
    let p_ok = dir.path().join("ok_9m.bin");
    let p_bad = dir.path().join("bad_9m.bin");
    let p_big = dir.path().join("big_17m.bin");
    const NINE_MIB: usize = 9 * 1024 * 1024;
    const SEVENTEEN_MIB: usize = 17 * 1024 * 1024;
    File::create(&p_ok)
        .unwrap()
        .write_all(&vec![0x11u8; NINE_MIB])
        .unwrap();
    File::create(&p_bad)
        .unwrap()
        .write_all(&vec![0x22u8; NINE_MIB])
        .unwrap();
    File::create(&p_big)
        .unwrap()
        .write_all(&vec![0x33u8; SEVENTEEN_MIB])
        .unwrap();
    let fp_ok = Arc::new(FileFingerprint::from_path(&p_ok).unwrap());
    let fp_bad = Arc::new(FileFingerprint::from_path(&p_bad).unwrap());
    let fp_big = Arc::new(FileFingerprint::from_path(&p_big).unwrap());

    // Truncate `p_bad` after registration so batch 1 (9 MiB) or oversized (17 MiB) admits into
    // pinned RAM and enqueues async DMA, then batch 2 fails disk read.
    let gpu = Arc::new(FakeGpuRuntime::new());
    gpu.set_auto_ready(false);
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 32 * 1024 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 32 * 1024 * 1024,
            direct_io: false,
        },
    )
    .unwrap();
    let w_ok = store
        .register_entry(EntryBacking::File {
            fingerprint: fp_ok,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: NINE_MIB,
        })
        .unwrap();
    let w_bad = store
        .register_entry(EntryBacking::File {
            fingerprint: fp_bad,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: NINE_MIB,
        })
        .unwrap();
    let w_big = store
        .register_entry(EntryBacking::File {
            fingerprint: fp_big,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: SEVENTEEN_MIB,
        })
        .unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&p_bad)
        .unwrap()
        .set_len(128)
        .unwrap();

    // Case 1: 9 MiB batch 1 admits to pinned RAM (async DMA) -> 9 MiB batch 2 fails disk read.
    let mut dst_ok = vec![0u8; NINE_MIB];
    let mut dst_bad = vec![0u8; NINE_MIB];
    let syncs_before = gpu.stats().stream_synchronizations;
    // SAFETY: `dst_ok` and `dst_bad` are live writable CPU buffers passed to `FakeGpuRuntime`.
    let err = unsafe {
        store.transfer_batch_to_gpu(
            &[w_ok, w_bad],
            &[dst_ok.as_mut_ptr() as usize, dst_bad.as_mut_ptr() as usize],
            StreamHandle(1),
            None,
        )
    }
    .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
    assert!(
        gpu.stats().stream_synchronizations > syncs_before,
        "must synchronize earlier async pinned batch before returning error"
    );

    // Case 2: 17 MiB oversized entry admits to pinned RAM (async DMA) -> next entry fails read.
    store.clear_idle().unwrap();
    let mut dst_big = vec![0u8; SEVENTEEN_MIB];
    let syncs_before = gpu.stats().stream_synchronizations;
    // SAFETY: `dst_big` and `dst_bad` are live writable CPU buffers passed to `FakeGpuRuntime`.
    let err = unsafe {
        store.transfer_batch_to_gpu(
            &[w_big, w_bad],
            &[dst_big.as_mut_ptr() as usize, dst_bad.as_mut_ptr() as usize],
            StreamHandle(1),
            None,
        )
    }
    .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
    assert!(
        gpu.stats().stream_synchronizations > syncs_before,
        "must synchronize earlier async oversized pinned transfer before returning error"
    );
}

#[test]
fn bulk_gpu_batch_caches_in_ram_batches_pinned_stamps_and_promotes_pageable() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let num_items = MAX_PINNED_DMA_BATCH + 6; // 70 items -> spans 2 batched pinned RAM stamps
    let slot_bytes = 4096usize;
    let stride = if cfg!(miri) { 64usize } else { slot_bytes };
    let rival_count = if cfg!(miri) { 4 } else { num_items };
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: num_items * slot_bytes,
            max_pageable_bytes: num_items * slot_bytes,
            chunk_bytes: 64 * 1024,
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
    let t = transfer_offsets_into(&store, &mut dst, &targets, s, None).unwrap();
    store.synchronize_ticket(t, None).unwrap();
    assert_eq!(dst, expected);
    let st1 = store.stats();
    assert_eq!(st1.num_pinned_entries, num_items);
    assert_eq!(st1.num_pageable_entries, 0);
    assert_eq!(st1.disk_reads, num_items as u64);

    // 2. Warm reload hits pinned RAM with 0 new disk_reads and batched TicketRing stamps (2, not 70!).
    dst.fill(0);
    let events_before = gpu.stats().events_recorded;
    let t = transfer_offsets_into(&store, &mut dst, &targets, s, None).unwrap();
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
    let t = transfer_offsets_into(&store, &mut dst, &targets, s, None).unwrap();
    store.synchronize_ticket(t, None).unwrap();
    assert_eq!(dst, expected);
    let st3 = store.stats();
    assert_eq!(st3.disk_reads, st_after_rival.disk_reads);
    assert_eq!(st3.pageable_hits, rival_count as u64);
    assert_eq!(st3.promotions, rival_count as u64);
    assert_eq!(st3.num_pinned_entries, num_items);

    // 4. Mid-batch H2D failure in submit_pinned_h2d_batch syncs stream and leaks zero pins.
    let syncs_before = gpu.stats().stream_synchronizations;
    gpu.set_fail_h2d_on_call(4);
    let err = transfer_offsets_into(&store, &mut dst, &targets, s, None).unwrap_err();
    assert!(matches!(err, LoaderError::Gpu(_)));
    assert!(gpu.stats().stream_synchronizations > syncs_before);
    // Zero leaked active_readers pins -> clear_idle() reclaims every cached entry!
    store.clear_idle().unwrap();
    assert_eq!(store.stats().num_pinned_entries, 0);
    assert_eq!(store.stats().num_pageable_entries, 0);
}

#[test]
fn bulk_gpu_batch_protects_pageable_siblings_and_frequency_gates_misses() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    const SZ: usize = 4096;
    // pinned RAM fits 2 items (8 KiB), pageable RAM fits 2 items (8 KiB).
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 2 * SZ,
            max_pageable_bytes: 2 * SZ,
            chunk_bytes: 2 * SZ,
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
        transfer_offsets_into(&store, &mut cold_dst, &[(cold, 0)], s, None).unwrap();
        assert_eq!(cold_dst, vec![0xCC; SZ]);
        assert_eq!(store.stats().disk_reads, reads_before + attempt);
    }
    cold_dst.fill(0);
    transfer_offsets_into(&store, &mut cold_dst, &[(cold, 0)], s, None).unwrap();
    assert_eq!(cold_dst, vec![0xCC; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before + 3);
    // Subsequent load of `cold` hits pinned RAM with 0 new disk reads.
    cold_dst.fill(0);
    transfer_offsets_into(&store, &mut cold_dst, &[(cold, 0)], s, None).unwrap();
    assert_eq!(cold_dst, vec![0xCC; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before + 3);

    // 2. Within-batch sibling protection: cool pinned entries `[h1, cold]` so `[w0, w1]`
    //    both qualify for promotion under 100% full pinned + pageable; promoting `w0` must NOT
    //    evict sibling `w1` from pageable before `w1` promotes -> 0 disk reads and both promote!
    store.cool_entries(&[h0, h1, cold]);
    let mut two = vec![0u8; 2 * SZ];
    let promos_before = store.stats().promotions;
    let reads_before = store.stats().disk_reads;
    transfer_offsets_into(&store, &mut two, &[(w0, 0), (w1, SZ)], s, None).unwrap();
    assert_eq!(&two[..SZ], &[0x10; SZ]);
    assert_eq!(&two[SZ..], &[0x20; SZ]);
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(store.stats().promotions, promos_before + 2);
    assert_eq!(store.stats().num_pinned_entries, 2);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn bulk_gpu_batch_caches_file_entries_and_wddm_pageable() {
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
                nbytes: 12_288,
            })
            .unwrap();
        let targets = [(w0, 0), (w1, 2048 + 64), (w_big, 8192)];
        let mut region = vec![0xAAu8; 8192 + 12_288];
        let s = StreamHandle(1);

        let t1 = transfer_offsets_into(&store, &mut region, &targets, s, None).unwrap();
        store.synchronize_ticket(t1, None).unwrap();
        let st1 = store.stats();
        assert_eq!(st1.disk_reads, 3);
        if max_pinned > 0 {
            assert_eq!(st1.num_pinned_entries, 3);
            assert_eq!(st1.num_pageable_entries, 0);
        } else {
            assert_eq!(st1.num_pinned_entries, 0);
            assert_eq!(st1.num_pageable_entries, 3);
        }

        region.fill(0x55);
        let t2 = transfer_offsets_into(&store, &mut region, &targets, s, None).unwrap();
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

#[test]
fn read_cpu_region_raw_preserves_unwritten_bytes_and_accepts_uninit_memory() {
    use std::mem::MaybeUninit;

    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 16 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 16 * 1024,
            direct_io: false,
        },
    )
    .unwrap();

    let payload_cached = vec![0x3Au8; 64];
    let payload_miss = vec![0x7Bu8; 48];
    let payload_packed_field = vec![0xC4u8; 20];
    let w_cached = store
        .register_entry(EntryBacking::Memory(Arc::new(payload_cached.clone())))
        .unwrap();
    let w_miss = store
        .register_entry(EntryBacking::Memory(Arc::new(payload_miss.clone())))
        .unwrap();
    let w_packed = store
        .register_entry(EntryBacking::PackedRecord {
            record_stride_bytes: 32,
            fields: vec![PackedField {
                record_offset: 8,
                nbytes: 20,
                source: PackedFieldSource::Memory(Arc::new(payload_packed_field.clone())),
            }],
        })
        .unwrap();
    let w_empty = store
        .register_entry(EntryBacking::Memory(Arc::new(Vec::new())))
        .unwrap();

    // Warm `w_cached` into Pinned RAM so we exercise both cached hits and uncached misses.
    let mut warm = vec![0u8; 64];
    transfer_into(&store, w_cached, &mut warm, StreamHandle(1), None).unwrap();

    // 1. Live slab with sentinel 0xEE outside target sub-ranges: bytes outside written offsets
    //    MUST NOT be zeroed or modified (critical for `_slices.py` live slab updates).
    let mut live_slab = vec![0xEEu8; 256];
    // SAFETY: `live_slab` is a live writable 256-byte buffer.
    unsafe {
        store
            .read_cpu_region_raw(
                live_slab.as_mut_ptr(),
                live_slab.len(),
                &[
                    (w_cached, 16),
                    (w_miss, 96),
                    (w_packed, 160),
                    (w_empty, 256),
                ],
            )
            .unwrap();
    }
    assert!(live_slab[0..16].iter().all(|&b| b == 0xEE));
    assert_eq!(&live_slab[16..80], payload_cached.as_slice());
    assert!(live_slab[80..96].iter().all(|&b| b == 0xEE));
    assert_eq!(&live_slab[96..144], payload_miss.as_slice());
    assert!(live_slab[144..160].iter().all(|&b| b == 0xEE));
    assert_eq!(&live_slab[160..168], &[0u8; 8]);
    assert_eq!(&live_slab[168..188], payload_packed_field.as_slice());
    assert_eq!(&live_slab[188..192], &[0u8; 4]);
    assert!(live_slab[192..256].iter().all(|&b| b == 0xEE));

    // 2. Truly uninitialized `MaybeUninit<u8>` buffer (Miri verifies zero uninit `&mut [u8]` UB
    //    both for written sub-ranges and untouched uninitialized gaps).
    let mut uninit_buf: [MaybeUninit<u8>; 256] = [MaybeUninit::uninit(); 256];
    // SAFETY: `uninit_buf` is exclusively writable for 256 bytes; `read_cpu_region_raw` initializes
    // only `[16..80)`, `[96..144)`, and `[160..192)` without touching surrounding uninit bytes.
    unsafe {
        store
            .read_cpu_region_raw(
                uninit_buf.as_mut_ptr().cast::<u8>(),
                uninit_buf.len(),
                &[(w_cached, 16), (w_miss, 96), (w_packed, 160)],
            )
            .unwrap();
        let read_slice = |start: usize, end: usize| -> Vec<u8> {
            uninit_buf[start..end]
                .iter()
                .map(|byte| byte.assume_init())
                .collect()
        };
        assert_eq!(read_slice(16, 80), payload_cached);
        assert_eq!(read_slice(96, 144), payload_miss);
        assert_eq!(read_slice(160, 168), vec![0u8; 8]);
        assert_eq!(read_slice(168, 188), payload_packed_field);
        assert_eq!(read_slice(188, 192), vec![0u8; 4]);
    }

    // 3. Invalid targets (unknown ID, OOB, overlapping) fail BEFORE touching a single byte.
    let mut guarded = vec![0xA5u8; 128];
    for bad_targets in [
        vec![(w_cached, 0), (EntryId(999_999), 64)],
        vec![(w_cached, 0), (w_miss, 96)],
        vec![(w_cached, 0), (w_miss, 32)],
    ] {
        // SAFETY: `guarded` is a live writable 128-byte buffer.
        let err =
            unsafe { store.read_cpu_region_raw(guarded.as_mut_ptr(), guarded.len(), &bad_targets) };
        assert!(matches!(err, Err(LoaderError::InvalidArgument(_))));
        assert!(
            guarded.iter().all(|&b| b == 0xA5),
            "validation failure mutated destination memory"
        );
    }
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn read_cpu_region_raw_file_backing_preserves_surrounding_slab_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("region_raw.bin");
    let data: Vec<u8> = (0..1024usize)
        .map(|i| ((i * 29 + 7) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 0,
            max_pageable_bytes: 0,
            chunk_bytes: 4096,
            direct_io: false,
        },
    )
    .unwrap();
    let w0 = store
        .register_entry(EntryBacking::File {
            fingerprint: Arc::clone(&fp),
            layout: SliceLayout::Contiguous { offset: 64 },
            nbytes: 128,
        })
        .unwrap();
    let w1 = store
        .register_entry(EntryBacking::File {
            fingerprint: fp,
            layout: SliceLayout::Contiguous { offset: 512 },
            nbytes: 96,
        })
        .unwrap();

    let mut slab = vec![0xDDu8; 512];
    // SAFETY: `slab` is a live writable 512-byte buffer.
    unsafe {
        store
            .read_cpu_region_raw(slab.as_mut_ptr(), slab.len(), &[(w0, 32), (w1, 256)])
            .unwrap();
    }
    assert!(slab[0..32].iter().all(|&b| b == 0xDD));
    assert_eq!(&slab[32..160], &data[64..192]);
    assert!(slab[160..256].iter().all(|&b| b == 0xDD));
    assert_eq!(&slab[256..352], &data[512..608]);
    assert!(slab[352..512].iter().all(|&b| b == 0xDD));
}
