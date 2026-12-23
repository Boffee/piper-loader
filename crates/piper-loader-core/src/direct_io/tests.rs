use std::io::Write;

use super::plan::{WINDOW_BYTES, can_coalesce_span};
use super::*;
use crate::host_memory::AlignedRegion;

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn reads_aligned_and_unaligned_slices_with_direct_or_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("weights.bin");
    let data: Vec<u8> = (0..16384u32)
        .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = FileFingerprint::from_path(&p).unwrap();

    let reader = DirectFileReader::new(true);
    // Unaligned offset + unaligned length.
    let mut out = vec![0u8; 5000];
    reader.read_exact_at(&fp, 137, &mut out).unwrap();
    assert_eq!(&out[..], &data[137..5137]);

    // Aligned 4 KiB read straight into an AlignedRegion.
    let mut aligned = AlignedRegion::allocate(8192).unwrap();
    // SAFETY: `aligned` owns a live 8192-byte page-aligned allocation uniquely borrowed here.
    let slice = unsafe { std::slice::from_raw_parts_mut(aligned.as_mut_pointer(), 8192) };
    reader.read_exact_at(&fp, 4096, slice).unwrap();
    assert_eq!(slice, &data[4096..12288]);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn reads_strided_and_gather_layouts_across_multiple_windows() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("strided.bin");
    // > 5 MiB so a strided layout forces multiple 4 MiB windows AND an oversized > 4 MiB span.
    let total_len = 5 * 1024 * 1024 + 137;
    let data: Vec<u8> = (0..total_len)
        .map(|i: usize| ((i.wrapping_mul(17) ^ (i >> 9)) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = FileFingerprint::from_path(&p).unwrap();

    for enable_direct in [false, true] {
        let reader = DirectFileReader::new(enable_direct);

        // Strided2D starting at unaligned offset 73, 1024 rows, stride 4096, chunk 1537.
        let num_chunks = 1024usize;
        let stride = 4096u64;
        let chunk = 1537usize;
        let offset = 73u64;
        let strided = SliceLayout::Strided2D {
            offset,
            chunk_bytes: chunk,
            stride_bytes: stride,
            num_chunks,
        };
        let mut out = vec![0u8; num_chunks * chunk];
        reader.read_layout(&fp, &strided, &mut out).unwrap();
        let mut expected = Vec::with_capacity(out.len());
        for r in 0..num_chunks {
            let s = (offset + (r as u64) * stride) as usize;
            expected.extend_from_slice(&data[s..s + chunk]);
        }
        assert_eq!(out, expected);

        // Gather with variable lengths, large gap (> 64 KiB), non-monotonic span,
        // and one oversized span (> 4 MiB).
        let spans: Vec<(u64, usize)> = vec![
            (19, 100),
            (500, 333),
            (400_000, 777), // > MAX_GAP_BYTES -> new window
            (120, 50),      // non-monotonic -> sorted & coalesced
            (512, 4 * 1024 * 1024 + 1024),
        ];
        let gather_len: usize = spans.iter().map(|&(_, l)| l).sum();
        let gather = SliceLayout::Gather {
            spans: Arc::from(spans.clone()),
        };
        let mut g_out = vec![0u8; gather_len];
        reader.read_layout(&fp, &gather, &mut g_out).unwrap();
        let mut g_exp = Vec::with_capacity(gather_len);
        for (off, len) in spans {
            g_exp.extend_from_slice(&data[off as usize..off as usize + len]);
        }
        assert_eq!(g_out, g_exp);
    }
}

#[test]
fn coalesces_strided_spans_into_bounded_windows() {
    let count_windows = |rows: u64| -> usize {
        let mut windows = 0usize;
        let mut win_start = 0u64;
        let mut win_end = 0u64;
        let mut open = false;
        for r in 0..rows {
            let off = 128 + r * 4096;
            let end = off + 2048;
            if open && !can_coalesce_span(win_start, win_end, off, end) {
                windows += 1;
                open = false;
            }
            if !open {
                win_start = off;
                win_end = end;
                open = true;
            } else {
                win_end = win_end.max(end);
            }
        }
        if open {
            windows += 1;
        }
        windows
    };
    // 120 rows × stride 4096 (~491 KiB < 512 KiB) -> 1 coalesced window!
    assert_eq!(count_windows(120), 1);
    // 200 rows × stride 4096 (~819 KiB) -> 2 coalesced windows (not 200)!
    assert_eq!(count_windows(200), 2);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn direct_eof_tail_read_does_not_downgrade_direct_handle() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("unaligned_eof.bin");
    // Length 9000 is intentionally NOT a 4 KiB multiple so reading near EOF
    // causes aligned_start + aligned_len > file_len.
    let data: Vec<u8> = (0..9000usize).map(|i| ((i * 13) & 0xFF) as u8).collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = FileFingerprint::from_path(&p).unwrap();

    let reader = DirectFileReader::new(true);
    let initial_direct = reader.get_or_open(&fp).unwrap().direct;

    // Read right up to EOF via read_exact_at and via multi-span windowed read_layout.
    let mut tail = vec![0u8; 500];
    reader.read_exact_at(&fp, 8500, &mut tail).unwrap();
    assert_eq!(&tail[..], &data[8500..9000]);

    let strided = SliceLayout::Strided2D {
        offset: 8000,
        chunk_bytes: 100,
        stride_bytes: 200,
        num_chunks: 5, // ends at 8000 + 4*200 + 100 = 8900 (inside final 4 KiB block)
    };
    let mut out = vec![0u8; 500];
    reader.read_layout(&fp, &strided, &mut out).unwrap();
    for r in 0..5 {
        assert_eq!(
            &out[r * 100..(r + 1) * 100],
            &data[8000 + r * 200..8000 + r * 200 + 100]
        );
    }

    // If the filesystem supports O_DIRECT, handle must STILL be direct (not downgraded!).
    let after_direct = reader.handles.lock().by_path[&fp.path].direct;
    assert_eq!(after_direct, initial_direct);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn cached_handle_detects_in_place_file_mutation() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("mutable.bin");
    let data = vec![0xAAu8; 4096];
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = FileFingerprint::from_path(&p).unwrap();

    let reader = DirectFileReader::new(true);
    let mut buf = vec![0u8; 64];
    reader.read_exact_at(&fp, 0, &mut buf).unwrap();
    assert_eq!(buf, vec![0xAAu8; 64]);
    assert!(reader.handles.lock().by_path.contains_key(&fp.path));

    // Mutate in place (change length) while handle is cached; next read must fail closed
    // and evict the stale cached handle.
    let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
    f.set_len(2048).unwrap();
    drop(f);

    let err = reader.read_exact_at(&fp, 0, &mut buf).unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
    assert!(!reader.handles.lock().by_path.contains_key(&fp.path));
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn read_scatter_into_parallel_40_shards_layouts_and_oversized() {
    let dir = tempfile::tempdir().unwrap();
    let num_shards = 40usize; // > MAX_CACHED_HANDLES (32)
    let mut fps = Vec::with_capacity(num_shards);
    let mut shard_data = Vec::with_capacity(num_shards);
    for s in 0..num_shards {
        let p = dir.path().join(format!("shard_{s:02}.bin"));
        // Shard 0 is > WINDOW_BYTES to also exercise oversized span chunking.
        let len = if s == 0 {
            WINDOW_BYTES + 12_345
        } else {
            16_384 + s * 37
        };
        let data: Vec<u8> = (0..len)
            .map(|i| (((i * 31) ^ (s * 17) ^ (i >> 7)) & 0xFF) as u8)
            .collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        fps.push(Arc::new(FileFingerprint::from_path(&p).unwrap()));
        shard_data.push(data);
    }

    for enable_direct in [false, true] {
        let reader = DirectFileReader::new(enable_direct);
        let mut reads = Vec::new();
        let mut expected = Vec::new();
        let mut cursor = 0usize;

        // Oversized contiguous read (> WINDOW_BYTES) from shard 0.
        let big_off = 137usize;
        let big_len = WINDOW_BYTES + 4097;
        reads.push(ScatterRead {
            fingerprint: Arc::clone(&fps[0]),
            layout: SliceLayout::Contiguous {
                offset: big_off as u64,
            },
            destination_offset: cursor,
            size_bytes: big_len,
        });
        expected.extend_from_slice(&shard_data[0][big_off..big_off + big_len]);
        cursor += big_len;

        // Mix unaligned contiguous, duplicate source offsets, Strided2D, and Gather across 40 shards
        // registered in reverse shard order so sorting + coalescing + shard batching are exercised.
        for s in (0..num_shards).rev() {
            // Two adjacent small slices + one duplicate source offset into distinct destinations.
            for &(off, len) in &[(73usize, 311usize), (410, 509), (73, 311)] {
                reads.push(ScatterRead {
                    fingerprint: Arc::clone(&fps[s]),
                    layout: SliceLayout::Contiguous { offset: off as u64 },
                    destination_offset: cursor,
                    size_bytes: len,
                });
                expected.extend_from_slice(&shard_data[s][off..off + len]);
                cursor += len;
            }
            // Strided2D slice.
            let st_off = 1024usize;
            let (chunk, stride, rows) = (120usize, 256usize, 8usize);
            reads.push(ScatterRead {
                fingerprint: Arc::clone(&fps[s]),
                layout: SliceLayout::build_strided_2d(st_off as u64, chunk, stride as u64, rows),
                destination_offset: cursor,
                size_bytes: chunk * rows,
            });
            for r in 0..rows {
                let o = st_off + r * stride;
                expected.extend_from_slice(&shard_data[s][o..o + chunk]);
            }
            cursor += chunk * rows;

            // Gather slice.
            let gspans = [(4096u64, 211usize), (9001, 333)];
            reads.push(ScatterRead {
                fingerprint: Arc::clone(&fps[s]),
                layout: SliceLayout::gather(0, gspans),
                destination_offset: cursor,
                size_bytes: 544,
            });
            for (o, l) in gspans {
                expected.extend_from_slice(&shard_data[s][o as usize..o as usize + l]);
            }
            cursor += 544;
        }

        let mut out = vec![0xEEu8; cursor];
        reader.read_scatter_into(&mut out, &reads).unwrap();
        assert_eq!(out, expected);
        assert!(reader.handles.lock().by_path.len() <= MAX_CACHED_HANDLES);
    }
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn read_scatter_into_rejects_overlap_oob_and_mutated_file() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("check.bin");
    File::create(&p)
        .unwrap()
        .write_all(&vec![0x5Au8; 8192])
        .unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());
    let reader = DirectFileReader::new(true);

    // Overlapping destination ranges must fail before reading.
    let mut dst = vec![0u8; 256];
    let err = reader
        .read_scatter_into(
            &mut dst,
            &[
                ScatterRead {
                    fingerprint: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous { offset: 0 },
                    destination_offset: 0,
                    size_bytes: 64,
                },
                ScatterRead {
                    fingerprint: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous { offset: 64 },
                    destination_offset: 32,
                    size_bytes: 64,
                },
            ],
        )
        .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));

    // Out-of-bounds destination offset + overflow.
    let err = reader
        .read_scatter_into(
            &mut dst,
            &[ScatterRead {
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 0 },
                destination_offset: 200,
                size_bytes: 64,
            }],
        )
        .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));
    let err = reader
        .read_scatter_into(
            &mut dst,
            &[ScatterRead {
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 0 },
                destination_offset: usize::MAX,
                size_bytes: 4,
            }],
        )
        .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));

    // Out-of-bounds file offset -> CheckpointError.
    let err = reader
        .read_scatter_into(
            &mut dst,
            &[ScatterRead {
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 8150 },
                destination_offset: 0,
                size_bytes: 64,
            }],
        )
        .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));

    // Mutated file detected even after an earlier read cached the handle.
    reader
        .read_scatter_into(
            &mut dst,
            &[ScatterRead {
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 0 },
                destination_offset: 0,
                size_bytes: 64,
            }],
        )
        .unwrap();
    assert_eq!(&dst[..64], &[0x5Au8; 64]);
    let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
    f.set_len(1024).unwrap();
    drop(f);

    let err = reader
        .read_scatter_into(
            &mut dst,
            &[ScatterRead {
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 0 },
                destination_offset: 0,
                size_bytes: 64,
            }],
        )
        .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
}
