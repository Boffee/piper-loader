use super::*;
use std::fs::File;
use std::io::Write;

#[test]
fn packed_record_assembles_fields_into_single_dma() {
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: 16384,
            max_pageable_bytes: 0,
            chunk_bytes: 16384,
            direct_io: false,
        },
    )
    .unwrap();

    let rec_id = store
        .register_entry(EntryBacking::PackedRecord {
            record_stride_bytes: 128,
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
            direct_io: true,
        },
    )
    .unwrap();

    // Columns [4..12) across 8 rows (8 × 8 = 64B).
    let strided_layout = SliceLayout::build_strided_2d(4, 8, 16, 8);
    let w_strided = store
        .register_entry(EntryBacking::File {
            fingerprint: fp.clone(),
            layout: strided_layout.clone(),
            nbytes: 64,
        })
        .unwrap();
    let gather_layout = SliceLayout::gather(0, [(1, 5), (22, 7), (99, 4)]);
    let w_gather = store
        .register_entry(EntryBacking::File {
            fingerprint: fp.clone(),
            layout: gather_layout.clone(),
            nbytes: 16,
        })
        .unwrap();
    let w_packed = store
        .register_entry(EntryBacking::PackedRecord {
            record_stride_bytes: 128,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 64,
                    source: PackedFieldSource::File {
                        fingerprint: fp.clone(),
                        layout: strided_layout,
                        nbytes: 64,
                    },
                },
                PackedField {
                    record_offset: 64,
                    nbytes: 16,
                    source: PackedFieldSource::File {
                        fingerprint: fp,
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
fn uncached_strided_and_gather_stream_incrementally_across_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("multi_chunk.bin");
    // 40 rows × 512B = 20,480B; strided slice of 250B/row = 10,000B (cutting across row
    // boundaries at byte 4096 and byte 8192 when streamed in 4096B chunks).
    let data: Vec<u8> = (0..20_480usize)
        .map(|i| (((i * 29) ^ (i >> 5)) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    let strided = SliceLayout::build_strided_2d(100, 250, 512, 40);
    let mut exp_strided = Vec::with_capacity(10_000);
    for r in 0..40 {
        exp_strided.extend_from_slice(&data[100 + r * 512..350 + r * 512]);
    }

    // Gather of 3 variable-length spans totaling 9,500B.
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
                direct_io: true,
            },
        )
        .unwrap();

        let ws = store
            .register_entry(EntryBacking::File {
                fingerprint: fp.clone(),
                layout: strided.clone(),
                nbytes: 10_000,
            })
            .unwrap();
        let wg = store
            .register_entry(EntryBacking::File {
                fingerprint: fp.clone(),
                layout: gather.clone(),
                nbytes: 9500,
            })
            .unwrap();
        let s = StreamHandle(1);

        // End-to-end uncached transfer fits within 16 MiB staging chunk -> 1 H2D call.
        let mut dst_s = vec![0u8; 10_000];
        let before = gpu.stats().h2d_calls;
        transfer_into(&store, ws, &mut dst_s, s, None).unwrap();
        assert_eq!(dst_s, exp_strided);
        assert_eq!(gpu.stats().h2d_calls - before, 1);

        let mut dst_g = vec![0u8; 9500];
        let before = gpu.stats().h2d_calls;
        transfer_into(&store, wg, &mut dst_g, s, None).unwrap();
        assert_eq!(dst_g, exp_gather);
        assert_eq!(gpu.stats().h2d_calls - before, 1);
        assert_eq!(store.stats().num_pinned_entries, 0);

        // Also exercise multi-chunk incremental streaming across 4096B boundaries directly.
        let ring = store.get_ticket_ring(None).unwrap();
        let ctx = transfer_guard::TransferContext::with_synchronize_failed(s, &ring, None);
        let reg_s = store.cache.lock().get_backing(ws).unwrap();
        let reg_g = store.cache.lock().get_backing(wg).unwrap();
        let mut staging = Vec::new();
        dst_s.fill(0);
        let before = gpu.stats().h2d_calls;
        // SAFETY: `dst_s` is a live writable 10_000B buffer passed to `FakeGpuRuntime`.
        unsafe {
            store
                .stream_uncached_to_gpu(
                    &reg_s,
                    dst_s.as_mut_ptr() as usize,
                    &mut staging,
                    4096,
                    ctx,
                )
                .unwrap();
        }
        assert_eq!(dst_s, exp_strided);
        assert_eq!(gpu.stats().h2d_calls - before, 3); // ceil(10000 / 4096)

        dst_g.fill(0);
        let before = gpu.stats().h2d_calls;
        // SAFETY: `dst_g` is a live writable 9500B buffer passed to `FakeGpuRuntime`.
        unsafe {
            store
                .stream_uncached_to_gpu(
                    &reg_g,
                    dst_g.as_mut_ptr() as usize,
                    &mut staging,
                    4096,
                    ctx,
                )
                .unwrap();
        }
        assert_eq!(dst_g, exp_gather);
        assert_eq!(gpu.stats().h2d_calls - before, 3); // ceil(9500 / 4096)
    }
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn uncached_packed_record_streams_incrementally_across_chunks() {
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
            direct_io: false,
        },
    )
    .unwrap();

    // 1. Tight-cover multi-file concatenation (9500B > 4096B RAM budget, > 2048B bounce slot).
    let concat_id = store
        .register_entry(EntryBacking::PackedRecord {
            record_stride_bytes: 9500,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 5000,
                    source: PackedFieldSource::File {
                        fingerprint: Arc::clone(&fp1),
                        layout: SliceLayout::Contiguous { offset: 0 },
                        nbytes: 5000,
                    },
                },
                PackedField {
                    record_offset: 5000,
                    nbytes: 4500,
                    source: PackedFieldSource::File {
                        fingerprint: Arc::clone(&fp2),
                        layout: SliceLayout::Contiguous { offset: 0 },
                        nbytes: 4500,
                    },
                },
            ],
        })
        .unwrap();
    let mut dst = vec![0xAAu8; 9500];
    let tk = transfer_into(&store, concat_id, &mut dst, StreamHandle(1), None).unwrap();
    store.synchronize_ticket(tk, None).unwrap();
    assert_eq!(&dst[..5000], &f1_bytes[..]);
    assert_eq!(&dst[5000..], &f2_bytes[..]);
    assert_eq!(store.stats().num_pinned_entries, 0);

    // 2. Padded record with zeroed gap and in-memory tail spanning bounce boundaries.
    let mem_tail: Vec<u8> = (0..1000usize).map(|i| ((i * 5 + 1) % 256) as u8).collect();
    let padded_id = store
        .register_entry(EntryBacking::PackedRecord {
            record_stride_bytes: 6000,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 3000,
                    source: PackedFieldSource::File {
                        fingerprint: Arc::clone(&fp1),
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
    store.synchronize_ticket(tk2, None).unwrap();
    assert_eq!(&dst2[..3000], &f1_bytes[100..3100]);
    assert!(dst2[3000..4000].iter().all(|&b| b == 0));
    assert_eq!(&dst2[4000..5000], &mem_tail[..]);
    assert!(dst2[5000..].iter().all(|&b| b == 0));
    assert_eq!(store.stats().num_pinned_entries, 0);

    // 3. Invalid PackedRecord definitions fail fast at registration before any transfer.
    assert!(matches!(
        store.register_entry(EntryBacking::PackedRecord {
            record_stride_bytes: 6000,
            fields: vec![
                PackedField {
                    record_offset: 0,
                    nbytes: 3000,
                    source: PackedFieldSource::File {
                        fingerprint: Arc::clone(&fp1),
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
            record_stride_bytes: 512,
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
            record_stride_bytes: 512,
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
            record_stride_bytes: (isize::MAX as usize) + 1,
            fields: vec![],
        }),
        Err(LoaderError::InvalidArgument(_))
    ));
}
