use super::*;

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
    store.synchronize_ticket(t_done, None).unwrap();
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
                EntrySpan {
                    entry_id: w_new1,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: SZ,
                },
                EntrySpan {
                    entry_id: w_new2,
                    source_offset: 0,
                    destination_offset: SZ,
                    size_bytes: SZ,
                },
                EntrySpan {
                    entry_id: w_new3,
                    source_offset: 0,
                    destination_offset: 2 * SZ,
                    size_bytes: SZ,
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
            &[EntrySpan {
                entry_id: w_new1,
                source_offset: 0,
                destination_offset: 0,
                size_bytes: SZ,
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
                &[EntrySpan {
                    entry_id: w_climb,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: SZ,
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
            &[EntrySpan {
                entry_id: w_climb,
                source_offset: 0,
                destination_offset: 0,
                size_bytes: SZ,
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
    assert_eq!(after.event_synchronizations, before.event_synchronizations);
    assert_eq!(
        after.stream_synchronizations,
        before.stream_synchronizations
    );
    assert_eq!(after.stream_queries, before.stream_queries);
    assert_eq!(after.h2d_calls, before.h2d_calls);
    assert_eq!(after.events_created, before.events_created);
    assert_eq!(after.events_destroyed, before.events_destroyed);
    assert_eq!(after.registered_regions, before.registered_regions);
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

    // 1. Two sequential transfers on stream `s` stamp tickets 1 and 2; syncing only `last_tk` (2)
    //    must complete BOTH tickets via stream FIFO so `cool_entries` + Host-Node
    //    `read_cpu_ranges` can evict both `w0` and `w1` with ZERO GPU API calls!
    let mut d0 = vec![0u8; SZ];
    let mut d1 = vec![0u8; SZ];
    let tk0 = transfer_into(&store, w0, &mut d0, s, None).unwrap();
    let last_tk = transfer_into(&store, w1, &mut d1, s, None).unwrap();
    assert_eq!(tk0, 1);
    assert_eq!(last_tk, 2);
    store.synchronize_ticket(last_tk, None).unwrap();
    store.cool_entries(&[w0, w1]);

    let before = gpu.stats();
    let mut host_buf = vec![0u8; 2 * SZ];
    store
        .read_cpu_ranges(
            &mut host_buf,
            &[
                EntrySpan {
                    entry_id: w2,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: SZ,
                },
                EntrySpan {
                    entry_id: w3,
                    source_offset: 0,
                    destination_offset: SZ,
                    size_bytes: SZ,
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
                EntrySpan {
                    entry_id: w2,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: SZ,
                },
                EntrySpan {
                    entry_id: w3,
                    source_offset: 0,
                    destination_offset: SZ,
                    size_bytes: SZ,
                },
            ],
        )
        .unwrap();
    assert_eq!(store.stats().disk_reads, reads_before);
    assert_eq!(store.stats().num_pinned_entries, 2);

    // 2. Shrinking `max_pinned_bytes` from 2*SZ -> SZ while an active `EntryReadLease` retains
    //    the 2*SZ slab must NEVER allow new allocations to exceed `used_bytes <= max_pinned_bytes`.
    let pin = {
        let mut g = store.cache.lock();
        EntryReadLease::acquire(&store.cache, &mut g, w2)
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
            &[EntrySpan {
                entry_id: w0,
                source_offset: 0,
                destination_offset: 0,
                size_bytes: SZ,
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
            direct_io: false,
        },
    )
    .unwrap();

    // 3 * SZ weight read in 3 SZ-sized chunks (simulating chunked mailbox staging on >4 MiB weights).
    let mut payload = vec![0u8; 3 * SZ];
    for c in 0..3usize {
        payload[c * SZ..(c + 1) * SZ].fill((c as u8).wrapping_mul(31).wrapping_add(7));
        payload[c * SZ] ^= 0xA5;
        payload[(c + 1) * SZ - 1] ^= 0x5A;
    }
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
                &[EntrySpan {
                    entry_id: w_big,
                    source_offset: c * SZ,
                    destination_offset: 0,
                    size_bytes: SZ,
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
                &[EntrySpan {
                    entry_id: w_big,
                    source_offset: c * SZ,
                    destination_offset: 0,
                    size_bytes: SZ,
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
    let mut payload2 = vec![0u8; 3 * SZ];
    for c in 0..3usize {
        payload2[c * SZ..(c + 1) * SZ].fill((c as u8).wrapping_mul(17).wrapping_add(3));
        payload2[c * SZ] ^= 0x3C;
        payload2[(c + 1) * SZ - 1] ^= 0xC3;
    }
    let w_batched = store
        .register_entry(EntryBacking::Memory(Arc::new(payload2.clone())))
        .unwrap();
    let mut batch_buf = vec![0u8; 3 * SZ];
    let ranges: Vec<EntrySpan> = (0..3usize)
        .map(|c| EntrySpan {
            entry_id: w_batched,
            source_offset: c * SZ,
            destination_offset: c * SZ,
            size_bytes: SZ,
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
            direct_io: true,
        },
    )
    .unwrap();
    let wa = store
        .register_entry(EntryBacking::File {
            fingerprint: fp_a,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 3 * SZ,
        })
        .unwrap();
    let wb = store
        .register_entry(EntryBacking::File {
            fingerprint: fp_b,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 3 * SZ,
        })
        .unwrap();
    store.reserve_pinned_for(&[wa]);

    let before = gpu.stats();
    let read_all_chunks = |eid: EntryId, expected: &[u8]| {
        let mut buf = vec![0u8; SZ];
        for c in 0..3usize {
            buf.fill(0);
            store
                .read_cpu_ranges(
                    &mut buf,
                    &[EntrySpan {
                        entry_id: eid,
                        source_offset: c * SZ,
                        destination_offset: 0,
                        size_bytes: SZ,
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
fn worker_pageable_promotion_with_deferred_demotes_returns_live_promoted_bytes() {
    const SZ: usize = 4096;
    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = HostStore::new(
        gpu.clone(),
        HostStoreConfig {
            max_pinned_bytes: SZ,
            max_pageable_bytes: SZ,
            chunk_bytes: SZ,
            direct_io: false,
        },
    )
    .unwrap();
    let w_pin = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0xAAu8; SZ])))
        .unwrap();
    let w_page = store
        .register_entry(EntryBacking::Memory(Arc::new(vec![0x55u8; SZ])))
        .unwrap();

    // Fill 100% of Pinned with `w_pin` and 100% of Pageable with `w_page`, then cool `w_pin`.
    let mut dst = vec![0u8; SZ];
    transfer_into(&store, w_pin, &mut dst, StreamHandle(1), None).unwrap();
    transfer_into(&store, w_page, &mut dst, StreamHandle(1), None).unwrap();
    store.cool_entries(&[w_pin]);
    assert_eq!(store.stats().num_pinned_entries, 1);
    assert_eq!(store.stats().num_pageable_entries, 1);

    // Worker `read_cpu_ranges` promotes `w_page` Pinned <- Pageable while `flush_deferred_demotes`
    // immediately overwrites `w_page`'s vacated Pageable slot with `w_pin`: returned bytes MUST
    // come from `w_page`'s new live Pinned pointer (not the overwritten Pageable slot) with 0 GPU
    // API calls.
    let before = gpu.stats();
    let mut out = vec![0u8; SZ];
    store
        .read_cpu_ranges(
            &mut out,
            &[EntrySpan {
                entry_id: w_page,
                source_offset: 0,
                destination_offset: 0,
                size_bytes: SZ,
            }],
        )
        .unwrap();
    assert_eq!(out, vec![0x55u8; SZ]);
    let st = store.stats();
    assert_eq!(st.promotions, 1);
    assert_eq!(st.demotions, 1);
    assert_eq!(st.num_pinned_entries, 1);
    assert_eq!(st.num_pageable_entries, 1);
    let after = gpu.stats();
    assert_eq!(after.host_register_calls, before.host_register_calls);
    assert_eq!(after.host_unregister_calls, before.host_unregister_calls);
    assert_eq!(after.event_queries, before.event_queries);

    // Verify `w_pin` is intact in Pageable after deferred demote.
    assert_eq!(store.read_cpu_bytes(w_pin).unwrap(), vec![0xAAu8; SZ]);
}

#[cfg_attr(miri, ignore = "allocates >64 MiB test payloads")]
#[test]
fn worker_partial_admit_caps_oversized_and_cumulative_doorbell_bytes() {
    const SLICE: usize = 4096;
    const OVERSIZED: usize = 64 * 1024 * 1024 + SLICE;
    const HALF_PLUS: usize = 40 * 1024 * 1024;
    let gpu = Arc::new(FakeGpuRuntime::new());

    // 1. Single entry > 64 MiB must stream slice-by-slice without full-entry partial admission
    //    (prevents >5s GPU HostMailbox ack_timeout on slow NFS and multi-GB scratch Vecs).
    {
        let store_big = HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: OVERSIZED * 2,
                max_pageable_bytes: 0,
                chunk_bytes: OVERSIZED,
                direct_io: false,
            },
        )
        .unwrap();
        let mut big_payload = vec![0u8; OVERSIZED];
        big_payload[..SLICE].fill(0x31);
        big_payload[SLICE..2 * SLICE].fill(0x62);
        let w_big = store_big
            .register_entry(EntryBacking::Memory(Arc::new(big_payload)))
            .unwrap();
        store_big.reserve_pinned_for(&[w_big]);

        let mut out = vec![0u8; SLICE];
        store_big
            .read_cpu_ranges(
                &mut out,
                &[EntrySpan {
                    entry_id: w_big,
                    source_offset: 0,
                    destination_offset: 0,
                    size_bytes: SLICE,
                }],
            )
            .unwrap();
        assert_eq!(out, vec![0x31u8; SLICE]);
        store_big
            .read_cpu_ranges(
                &mut out,
                &[EntrySpan {
                    entry_id: w_big,
                    source_offset: SLICE,
                    destination_offset: 0,
                    size_bytes: SLICE,
                }],
            )
            .unwrap();
        assert_eq!(out, vec![0x62u8; SLICE]);
        assert_eq!(store_big.stats().num_pinned_entries, 0);
        assert_eq!(store_big.stats().disk_reads, 1);
    }

    // 2. Cumulative cap: two 40 MiB entries starting at offset 0 in one doorbell total 80 MiB >
    //    64 MiB, so only the first admits in that doorbell while the second streams its slice;
    //    a subsequent doorbell hits pinned RAM for w0 and admits w1 cleanly.
    let store_cum = HostStore::new(
        gpu,
        HostStoreConfig {
            max_pinned_bytes: 128 * 1024 * 1024,
            max_pageable_bytes: 0,
            chunk_bytes: 64 * 1024 * 1024,
            direct_io: false,
        },
    )
    .unwrap();
    let mut p0 = vec![0u8; HALF_PLUS];
    p0[..SLICE].fill(0xA1);
    let mut p1 = vec![0u8; HALF_PLUS];
    p1[..SLICE].fill(0xB2);
    let w0 = store_cum
        .register_entry(EntryBacking::Memory(Arc::new(p0)))
        .unwrap();
    let w1 = store_cum
        .register_entry(EntryBacking::Memory(Arc::new(p1)))
        .unwrap();
    store_cum.reserve_pinned_for(&[w0, w1]);

    let ranges = [
        EntrySpan {
            entry_id: w0,
            source_offset: 0,
            destination_offset: 0,
            size_bytes: SLICE,
        },
        EntrySpan {
            entry_id: w1,
            source_offset: 0,
            destination_offset: SLICE,
            size_bytes: SLICE,
        },
    ];
    let mut batch_out = vec![0u8; 2 * SLICE];
    store_cum.read_cpu_ranges(&mut batch_out, &ranges).unwrap();
    assert_eq!(&batch_out[..SLICE], &[0xA1u8; SLICE]);
    assert_eq!(&batch_out[SLICE..], &[0xB2u8; SLICE]);
    assert_eq!(store_cum.stats().num_pinned_entries, 1);
    assert_eq!(store_cum.stats().disk_reads, 2);

    batch_out.fill(0);
    store_cum.read_cpu_ranges(&mut batch_out, &ranges).unwrap();
    assert_eq!(&batch_out[..SLICE], &[0xA1u8; SLICE]);
    assert_eq!(&batch_out[SLICE..], &[0xB2u8; SLICE]);
    assert_eq!(store_cum.stats().num_pinned_entries, 2);
    assert_eq!(store_cum.stats().pinned_hits, 1);
    assert_eq!(store_cum.stats().disk_reads, 3);

    batch_out.fill(0);
    store_cum.read_cpu_ranges(&mut batch_out, &ranges).unwrap();
    assert_eq!(store_cum.stats().pinned_hits, 3);
    assert_eq!(store_cum.stats().disk_reads, 3);
}
