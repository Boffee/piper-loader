use std::path::Path;

use super::*;
use crate::safetensors::SafetensorsIndex;

fn write_multi_field_st(path: &Path, tensors: &[(&str, &[usize], &[u8])]) {
    let mut entries = Vec::new();
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let end = offset + data.len();
        let shape_s = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"U8\",\"shape\":[{shape_s}],\"data_offsets\":[{offset},{end}]}}"
        ));
        offset = end;
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut bytes = Vec::with_capacity(8 + header.len() + offset);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for (_, _, data) in tensors {
        bytes.extend_from_slice(data);
    }
    std::fs::write(path, bytes).unwrap();
}

#[cfg_attr(
    miri,
    ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
)]
#[test]
fn shared_multi_table_fd_dedup_unified_cache_and_sharded_cat() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("tables.safetensors");
    let rb = 128usize;
    let t0: Vec<u8> = (0..16 * rb).map(|i| (i & 0xFF) as u8).collect();
    let t1: Vec<u8> = (0..16 * rb).map(|i| ((i * 3 + 17) & 0xFF) as u8).collect();
    let t2: Vec<u8> = (0..8 * 64).map(|i| ((i * 7 + 5) & 0xFF) as u8).collect();
    write_multi_field_st(
        &p,
        &[
            ("t0", &[16, rb], &t0),
            ("t1", &[16, rb], &t1),
            ("t2", &[8, 64], &t2),
        ],
    );
    let idx = SafetensorsIndex::open(&p, false).unwrap();

    let pool = RowStore::new(
        vec![
            vec![idx.get("t0").unwrap().clone()],
            vec![idx.get("t1").unwrap().clone()],
            vec![idx.get("t2").unwrap().clone()],
        ],
        RowStoreConfig {
            direct_io: true,
            max_cache_bytes: 16 * 1024,
        },
    )
    .unwrap();

    // Single shared FD across all 3 tables.
    assert_eq!(pool.stats().num_tables, 3);
    assert_eq!(pool.stats().num_open_files, 1);

    // Table 0 & 1 share one cache without key collisions; Table 2 uses its own row_bytes group.
    let mut out0 = vec![0u8; 3 * rb];
    let mut out1 = vec![0u8; 3 * rb];
    let mut out2 = vec![0u8; 2 * 64];
    pool.gather_packed_i64(0, &[0, 5, 5], &mut out0, &[0])
        .unwrap();
    pool.gather_packed_i64(1, &[0, 5, 15], &mut out1, &[0])
        .unwrap();
    pool.gather_packed_i64(2, &[1, 7], &mut out2, &[0]).unwrap();
    assert_eq!(&out0[..rb], &t0[..rb]);
    assert_eq!(&out0[rb..2 * rb], &t0[5 * rb..6 * rb]);
    assert_eq!(&out0[2 * rb..3 * rb], &t0[5 * rb..6 * rb]);
    assert_eq!(&out1[..rb], &t1[..rb]);
    assert_eq!(&out1[2 * rb..3 * rb], &t1[15 * rb..16 * rb]);
    assert_eq!(&out2[..64], &t2[64..128]);
    assert_eq!(&out2[64..128], &t2[7 * 64..8 * 64]);

    let st1 = pool.stats();
    assert_eq!(st1.deduplicated_rows, 1);
    assert_eq!(st1.disk_reads, 7);

    // Repeat reads hit unified caches with 0 new disk reads.
    pool.gather_packed_i64(0, &[0, 5], &mut out0[..2 * rb], &[0])
        .unwrap();
    pool.gather_packed_i64(1, &[0, 5], &mut out1[..2 * rb], &[0])
        .unwrap();
    let st2 = pool.stats();
    assert_eq!(st2.disk_reads, st1.disk_reads);
    assert_eq!(st2.cache.hits, 4);

    // clear_idle clears cache rows without closing FDs.
    pool.clear_idle().unwrap();
    assert_eq!(pool.stats().cache.num_cached_rows, 0);
    assert_eq!(pool.stats().num_open_files, 1);

    // Negative bounds checks.
    assert!(
        pool.gather_packed_i64(0, &[16], &mut vec![0u8; rb], &[0])
            .is_err()
    );
    assert!(
        pool.gather_packed_i64(0, &[-1], &mut vec![0u8; rb], &[0])
            .is_err()
    );
    assert!(
        pool.gather_packed_i64(3, &[0], &mut vec![0u8; rb], &[0])
            .is_err()
    );

    pool.close();
    assert!(pool.stats().is_closed);
    assert!(
        pool.gather_packed(0, &[0], &mut vec![0u8; rb], &[0])
            .is_err()
    );
}

#[cfg_attr(
    miri,
    ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
)]
#[test]
fn multi_field_packed_and_sharded_cat_gather() {
    let dir = tempfile::tempdir().unwrap();
    let p1 = dir.path().join("s1.safetensors");
    let p2 = dir.path().join("s2.safetensors");
    let a_bytes: Vec<u8> = (0..6 * 80).map(|x| (x & 0xFF) as u8).collect();
    let b_bytes: Vec<u8> = (0..4 * 80).map(|x| ((x * 5 + 11) & 0xFF) as u8).collect();
    let s_bytes: Vec<u8> = (0..10 * 4).map(|x| ((x * 13 + 3) & 0xFF) as u8).collect();
    write_multi_field_st(&p1, &[("a", &[6, 80], &a_bytes), ("s", &[10, 4], &s_bytes)]);
    write_multi_field_st(&p2, &[("b", &[4, 80], &b_bytes)]);
    let idx1 = SafetensorsIndex::open(&p1, false).unwrap();
    let idx2 = SafetensorsIndex::open(&p2, false).unwrap();
    let cat = FileTensor::cat(&[idx1.get("a").unwrap(), idx2.get("b").unwrap()], 0).unwrap();

    let pool = RowStore::new(
        vec![vec![cat, idx1.get("s").unwrap().clone()]],
        RowStoreConfig {
            direct_io: true,
            max_cache_bytes: 16 * 1024,
        },
    )
    .unwrap();
    // Tight packed gather: 3 * 80 = 240B rounded to 64B -> offset 256 for field 1.
    let offs = [0usize, 256usize];
    let mut packed = vec![0u8; 256 + 3 * 4];
    pool.gather_packed_i64(0, &[0, 5, 9], &mut packed, &offs)
        .unwrap();
    assert_eq!(&packed[offs[0]..offs[0] + 80], &a_bytes[0..80]);
    assert_eq!(
        &packed[offs[0] + 80..offs[0] + 160],
        &a_bytes[5 * 80..6 * 80]
    );
    assert_eq!(
        &packed[offs[0] + 160..offs[0] + 240],
        &b_bytes[3 * 80..4 * 80]
    );
    assert_eq!(&packed[offs[1] + 8..offs[1] + 12], &s_bytes[9 * 4..10 * 4]);

    // Strided gather (non-64B fields 80B + 4B into 128B + 64B bounce strides with duplicate ID):
    // verifies direct strided write, 16B alignment tail zero-fill, cache hit, and deduplication.
    let strides = [128usize, 64usize];
    let strided_offs = [0usize, 4 * strides[0]];
    let mut strided = vec![0xEEu8; strided_offs[1] + 4 * strides[1]];
    pool.gather_tables_strided(&[0], &[0, 5, 9, 5], &mut strided, &strided_offs, &strides)
        .unwrap();
    for (pos, (exp_w, exp_s)) in [
        (&a_bytes[0..80], &s_bytes[0..4]),
        (&a_bytes[5 * 80..6 * 80], &s_bytes[5 * 4..6 * 4]),
        (&b_bytes[3 * 80..4 * 80], &s_bytes[9 * 4..10 * 4]),
        (&a_bytes[5 * 80..6 * 80], &s_bytes[5 * 4..6 * 4]),
    ]
    .into_iter()
    .enumerate()
    {
        let w_off = strided_offs[0] + pos * strides[0];
        let s_off = strided_offs[1] + pos * strides[1];
        assert_eq!(&strided[w_off..w_off + 80], exp_w);
        assert_eq!(&strided[s_off..s_off + 4], exp_s);
        // 4B field padded to 16B alignment (`vec16` tail zeroed cleanly).
        assert_eq!(&strided[s_off + 4..s_off + 16], &[0u8; 12]);
    }
    // Reject stride < row_bytes.
    assert!(
        pool.gather_tables_strided(&[0], &[0], &mut strided, &strided_offs, &[64, 64])
            .is_err()
    );
    pool.close();
}

#[test]
fn distribute_proportional_never_overflows_large_u128_weights() {
    let huge = u128::MAX / 2;
    let out = distribute_proportional(&[huge, huge, huge / 2], isize::MAX as usize);
    assert_eq!(out.iter().copied().sum::<usize>(), isize::MAX as usize);
    assert!(out[0] > out[2]);
}

#[cfg_attr(
    miri,
    ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
)]
#[test]
fn gather_tables_packed_batches_multi_table_dedup_cache_and_validation() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("batch_tables.safetensors");
    let rb = 64usize;
    let t0: Vec<u8> = (0..16 * rb).map(|i| (i & 0xFF) as u8).collect();
    let t1: Vec<u8> = (0..16 * rb).map(|i| ((i * 5 + 3) & 0xFF) as u8).collect();
    let t2: Vec<u8> = (0..8 * rb).map(|i| ((i * 11 + 9) & 0xFF) as u8).collect();
    let t3: Vec<u8> = (0..8 * 32).map(|i| ((i * 7 + 1) & 0xFF) as u8).collect();
    write_multi_field_st(
        &p,
        &[
            ("t0", &[16, rb], &t0),
            ("t1", &[16, rb], &t1),
            ("t2", &[8, rb], &t2),
            ("t3", &[8, 32], &t3),
        ],
    );
    let idx = SafetensorsIndex::open(&p, false).unwrap();
    let pool = RowStore::new(
        vec![
            vec![idx.get("t0").unwrap().clone()],
            vec![idx.get("t1").unwrap().clone()],
            vec![idx.get("t2").unwrap().clone()],
            vec![idx.get("t3").unwrap().clone()],
        ],
        RowStoreConfig {
            direct_io: true,
            max_cache_bytes: 16 * 1024,
        },
    )
    .unwrap();

    // Batch 3 tables (including duplicate table 0) with duplicate row IDs in one gather.
    let ids = [2i64, 7, 2];
    let mut out = vec![0u8; 3 * ids.len() * rb];
    pool.gather_tables_packed_i64(&[0, 1, 0], &ids, &mut out, &[0])
        .unwrap();
    for (t_pos, src) in [(0usize, &t0), (1, &t1), (2, &t0)] {
        for (r_pos, &row) in ids.iter().enumerate() {
            let dst_off = (t_pos * ids.len() + r_pos) * rb;
            let src_off = (row as usize) * rb;
            assert_eq!(&out[dst_off..dst_off + rb], &src[src_off..src_off + rb]);
        }
    }
    let st1 = pool.stats();
    assert_eq!(st1.deduplicated_rows, 3);
    assert_eq!(st1.disk_reads, 6);

    // Repeat batch hits the unified S3-FIFO cache with zero new disk reads.
    out.fill(0);
    pool.gather_tables_packed_i64(&[0, 1, 0], &ids, &mut out, &[0])
        .unwrap();
    let st2 = pool.stats();
    assert_eq!(st2.disk_reads, st1.disk_reads);
    assert_eq!(st2.cache.hits, 6);

    // Negative validation: empty table_ids, mismatched field_row_bytes, and smaller-table OOB.
    assert!(
        pool.gather_tables_packed_i64(&[], &[0], &mut out, &[0])
            .is_err()
    );
    assert!(
        pool.gather_tables_packed_i64(&[0, 3], &[0], &mut out, &[0])
            .is_err()
    );
    assert!(
        pool.gather_tables_packed_i64(&[0, 2], &[10], &mut out, &[0])
            .is_err()
    );
    pool.close();

    // Uncached multi-table gather (`max_cache_bytes: 0`) preserves exact bytes and counters.
    let uncached = RowStore::new(
        vec![
            vec![idx.get("t0").unwrap().clone()],
            vec![idx.get("t1").unwrap().clone()],
        ],
        RowStoreConfig {
            direct_io: true,
            max_cache_bytes: 0,
        },
    )
    .unwrap();
    let mut out2 = vec![0u8; 2 * ids.len() * rb];
    uncached
        .gather_tables_packed_i64(&[0, 1], &ids, &mut out2, &[0])
        .unwrap();
    for (t_pos, src) in [(0usize, &t0), (1, &t1)] {
        for (r_pos, &row) in ids.iter().enumerate() {
            let dst_off = (t_pos * ids.len() + r_pos) * rb;
            let src_off = (row as usize) * rb;
            assert_eq!(&out2[dst_off..dst_off + rb], &src[src_off..src_off + rb]);
        }
    }
    let st_u = uncached.stats();
    assert_eq!(st_u.disk_reads, 4);
    assert_eq!(st_u.deduplicated_rows, 2);
    assert_eq!(st_u.cache.hits, 0);
    uncached.close();
}

#[cfg_attr(
    miri,
    ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
)]
#[test]
fn stack_and_heap_dedup_and_table_batch_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("boundary.safetensors");
    let rb = 16usize;
    let total_rows = 160usize;
    let t0: Vec<u8> = (0..total_rows * rb)
        .map(|i| ((i * 7 + 3) & 0xFF) as u8)
        .collect();
    write_multi_field_st(&p, &[("t0", &[total_rows, rb], &t0)]);
    let idx = SafetensorsIndex::open(&p, false).unwrap();
    let pool = RowStore::new(
        vec![vec![idx.get("t0").unwrap().clone()]],
        RowStoreConfig {
            direct_io: false,
            max_cache_bytes: 0,
        },
    )
    .unwrap();

    // Exercise stack-hash (64, 128) and heap-HashMap (129) deduplication boundaries.
    for count in [64usize, 128, 129] {
        let ids: Vec<i64> = (0..count).map(|i| ((i * 3) % 97) as i64).collect();
        let mut out = vec![0u8; count * rb];
        pool.gather_packed_i64(0, &ids, &mut out, &[0]).unwrap();
        for (pos, &row) in ids.iter().enumerate() {
            let r = row as usize;
            assert_eq!(&out[pos * rb..(pos + 1) * rb], &t0[r * rb..(r + 1) * rb]);
        }
    }

    // Exercise stack (32) and heap (33) multi-table batch resolution boundaries.
    for num_tables in [32usize, 33] {
        let table_ids = vec![0usize; num_tables];
        let ids = [1u64, 5, 1];
        let mut out = vec![0u8; num_tables * ids.len() * rb];
        pool.gather_tables_packed(&table_ids, &ids, &mut out, &[0])
            .unwrap();
        for t in 0..num_tables {
            for (pos, &row) in ids.iter().enumerate() {
                let dst = (t * ids.len() + pos) * rb;
                let src = (row as usize) * rb;
                assert_eq!(&out[dst..dst + rb], &t0[src..src + rb]);
            }
        }
    }
    pool.close();
}

#[cfg_attr(
    miri,
    ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
)]
#[test]
fn row_store_gather_packed_i64_raw_accepts_uninit_and_validates_before_touching_memory() {
    use std::mem::MaybeUninit;

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("raw_gather.safetensors");
    let rb0 = 16usize;
    let rb1 = 8usize;
    let f0: Vec<u8> = (0..8 * rb0).map(|i| ((i * 5 + 1) & 0xFF) as u8).collect();
    let f1: Vec<u8> = (0..8 * rb1).map(|i| ((i * 11 + 3) & 0xFF) as u8).collect();
    write_multi_field_st(&p, &[("f0", &[8, rb0], &f0), ("f1", &[8, rb1], &f1)]);
    let idx = SafetensorsIndex::open(&p, false).unwrap();
    let store = RowStore::new(
        vec![vec![
            idx.get("f0").unwrap().clone(),
            idx.get("f1").unwrap().clone(),
        ]],
        RowStoreConfig {
            direct_io: false,
            max_cache_bytes: 0,
        },
    )
    .unwrap();

    // Invalid table_id, OOB index, overlapping field offsets, and undersized buffer all fail
    // BEFORE zeroing or modifying any byte of destination.
    let mut sentinel = vec![0xD2u8; 2 * (rb0 + rb1)];
    for (tid, ids, dst_len, offs) in [
        (9usize, &[0i64, 1][..], sentinel.len(), &[0usize, 32][..]),
        (0, &[0, 99], sentinel.len(), &[0, 32]),
        (0, &[0, 1], sentinel.len(), &[0, 16]),
        (0, &[0, 1], sentinel.len() - 1, &[0, 32]),
    ] {
        // SAFETY: `sentinel` is a live writable buffer of `dst_len` bytes disjoint from `ids`.
        let err =
            unsafe { store.gather_packed_i64_raw(tid, ids, sentinel.as_mut_ptr(), dst_len, offs) };
        assert!(matches!(err, Err(LoaderError::InvalidArgument(_))));
        assert!(sentinel.iter().all(|&b| b == 0xD2));
    }

    // Valid gather into truly uninitialized `MaybeUninit<u8>` succeeds with exact row bytes.
    let mut uninit = [MaybeUninit::<u8>::uninit(); 48];
    // SAFETY: `uninit` is exclusively writable for 48 bytes (`2 * 16 + 2 * 8`).
    unsafe {
        store
            .gather_packed_i64_raw(0, &[2, 5], uninit.as_mut_ptr().cast::<u8>(), 48, &[0, 32])
            .unwrap();
        let got: Vec<u8> = uninit.iter().map(|b| b.assume_init()).collect();
        assert_eq!(&got[0..16], &f0[2 * rb0..3 * rb0]);
        assert_eq!(&got[16..32], &f0[5 * rb0..6 * rb0]);
        assert_eq!(&got[32..40], &f1[2 * rb1..3 * rb1]);
        assert_eq!(&got[40..48], &f1[5 * rb1..6 * rb1]);
    }

    // Closed store rejects before touching destination memory.
    store.close();
    // SAFETY: `sentinel` is a live writable buffer.
    let closed_err = unsafe {
        store.gather_packed_i64_raw(0, &[0, 1], sentinel.as_mut_ptr(), sentinel.len(), &[0, 32])
    };
    assert!(matches!(closed_err, Err(LoaderError::State(_))));
    assert!(sentinel.iter().all(|&b| b == 0xD2));
}
