use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use super::os::{DIRECT_ALIGNMENT, DIRECT_ALIGNMENT_U64};
use super::plan::{
    DIRECT_ASYNC_OPERATION_BYTES, POOL_SCATTER_OPERATION_BYTES, align_down_u64, expand_layout_range,
};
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
    // > 5 MiB so a strided layout forces multiple windows AND an oversized > 4 MiB span.
    let total_len = 5 * 1024 * 1024 + 137;
    let data: Vec<u8> = (0..total_len)
        .map(|i: usize| ((i.wrapping_mul(17) ^ (i >> 9)) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = FileFingerprint::from_path(&p).unwrap();

    for enable_direct in [false, true] {
        let reader = DirectFileReader::new(enable_direct);

        // Strided2D starting at unaligned offset 73, 1024 rows, stride 4096, run 1537.
        let num_runs = 1024usize;
        let stride = 4096u64;
        let run = 1537usize;
        let offset = 73u64;
        let strided = SliceLayout::Strided2D {
            offset,
            run_bytes: run,
            stride_bytes: stride,
            num_runs,
        };
        let mut out = vec![0u8; num_runs * run];
        reader.read_layout(&fp, &strided, &mut out).unwrap();
        let mut expected = Vec::with_capacity(out.len());
        for r in 0..num_runs {
            let s = (offset + (r as u64) * stride) as usize;
            expected.extend_from_slice(&data[s..s + run]);
        }
        assert_eq!(out, expected);

        // Gather with variable lengths, large gap (> 64 KiB), non-monotonic span,
        // and one oversized span (> 4 MiB).
        let spans: Vec<(u64, usize)> = vec![
            (19, 100),
            (500, 333),
            (400_000, 777), // > small_span_max_gap_bytes -> new run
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
    let count_ops = |rows: u64| -> usize {
        let mut spans: Vec<ReadSpan> = (0..rows)
            .map(|r| ReadSpan {
                file_index: 0,
                offset: 128 + r * 4096,
                destination_index: 0,
                destination_offset: (r as usize) * 2048,
                size_bytes: 2048,
            })
            .collect();
        let ops = plan_read_operations(&mut spans, PlanConfig::scatter(512 * 1024)).unwrap();
        ops.len()
    };
    // 120 rows × stride 4096 (~491 KiB < 512 KiB) -> 1 coalesced operation.
    assert_eq!(count_ops(120), 1);
    // 200 rows × stride 4096 (~819 KiB) -> 2 balanced coalesced operations (not 200).
    assert_eq!(count_ops(200), 2);
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn direct_eof_tail_read_does_not_downgrade_direct_handle() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("unaligned_eof.bin");
    // Length 9000 is intentionally NOT a 4 KiB multiple so reading near EOF
    // causes aligned_start + aligned_bytes > file_len.
    let data: Vec<u8> = (0..9000usize).map(|i| ((i * 13) & 0xFF) as u8).collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = FileFingerprint::from_path(&p).unwrap();

    let reader = DirectFileReader::new(true);
    let initial_direct = reader.get_or_open(&fp).unwrap().is_direct();

    // Read right up to EOF via read_exact_at and via multi-span windowed read_layout.
    let mut tail = vec![0u8; 500];
    reader.read_exact_at(&fp, 8500, &mut tail).unwrap();
    assert_eq!(&tail[..], &data[8500..9000]);

    let strided = SliceLayout::Strided2D {
        offset: 8000,
        run_bytes: 100,
        stride_bytes: 200,
        num_runs: 5, // ends at 8000 + 4*200 + 100 = 8900 (inside final 4 KiB block)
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
    let after_direct = reader
        .handles
        .lock()
        .entries
        .iter()
        .find(|entry| entry.fingerprint().path == fp.path)
        .unwrap()
        .is_direct();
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
    assert!(
        reader
            .handles
            .lock()
            .entries
            .iter()
            .any(|entry| entry.fingerprint().path == fp.path)
    );

    // Mutate in place (change length) while handle is cached; next read must fail closed
    // and evict the stale cached handle.
    let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
    f.set_len(2048).unwrap();
    drop(f);

    let err = reader.read_exact_at(&fp, 0, &mut buf).unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
    assert!(
        !reader
            .handles
            .lock()
            .entries
            .iter()
            .any(|entry| entry.fingerprint().path == fp.path)
    );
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
        // Shard 0 is > POOL_SCATTER_OPERATION_BYTES to exercise oversized span splitting on both
        // io_uring (512 KiB) and IoPool (1 MiB) paths.
        let len = if s == 0 {
            POOL_SCATTER_OPERATION_BYTES + 12_345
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

    for direct_io in [false, true] {
        let reader = DirectFileReader::new(direct_io);
        let mut owned_layouts: Vec<(usize, SliceLayout, usize, usize)> = Vec::new();
        let mut expected = Vec::new();
        let mut cursor = 0usize;

        // Oversized contiguous read (> 1 MiB) from shard 0.
        let big_off = 137usize;
        let big_len = POOL_SCATTER_OPERATION_BYTES + 4097;
        owned_layouts.push((
            0,
            SliceLayout::Contiguous {
                offset: big_off as u64,
            },
            cursor,
            big_len,
        ));
        expected.extend_from_slice(&shard_data[0][big_off..big_off + big_len]);
        cursor += big_len;

        // Mix unaligned contiguous, duplicate source offsets, Strided2D, and Gather across 40 shards
        // registered in reverse shard order so sorting + coalescing + shard batching are exercised.
        for s in (0..num_shards).rev() {
            // Two adjacent small slices + one duplicate source offset into distinct destinations.
            for &(off, len) in &[(73usize, 311usize), (410, 509), (73, 311)] {
                owned_layouts.push((
                    s,
                    SliceLayout::Contiguous { offset: off as u64 },
                    cursor,
                    len,
                ));
                expected.extend_from_slice(&shard_data[s][off..off + len]);
                cursor += len;
            }
            // Strided2D slice.
            let st_off = 1024usize;
            let (chunk, stride, rows) = (120usize, 256usize, 8usize);
            owned_layouts.push((
                s,
                SliceLayout::build_strided_2d(st_off as u64, chunk, stride as u64, rows),
                cursor,
                chunk * rows,
            ));
            for r in 0..rows {
                let o = st_off + r * stride;
                expected.extend_from_slice(&shard_data[s][o..o + chunk]);
            }
            cursor += chunk * rows;

            // Gather slice.
            let gspans = [(4096u64, 211usize), (9001, 333)];
            owned_layouts.push((s, SliceLayout::gather(gspans), cursor, 544));
            for (o, l) in gspans {
                expected.extend_from_slice(&shard_data[s][o as usize..o as usize + l]);
            }
            cursor += 544;
        }

        let reads: Vec<FileRead<'_>> = owned_layouts
            .iter()
            .map(|(s, layout, destination_offset, size_bytes)| FileRead {
                fingerprint: fps[*s].as_ref(),
                layout,
                start_byte: 0,
                destination_index: 0,
                destination_offset: *destination_offset,
                size_bytes: *size_bytes,
                require_full: true,
            })
            .collect();
        let mut out = vec![0xEEu8; cursor];
        reader.read_scatter_ranges(&mut out, &reads).unwrap();
        assert_eq!(out, expected);
        assert!(reader.handles.lock().entries.len() <= MAX_CACHED_HANDLES);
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
    let layout0 = SliceLayout::Contiguous { offset: 0 };
    let layout64 = SliceLayout::Contiguous { offset: 64 };
    let layout_oob = SliceLayout::Contiguous { offset: 8150 };
    let mk_read = |layout, destination_offset, size_bytes| FileRead {
        fingerprint: fp.as_ref(),
        layout,
        start_byte: 0,
        destination_index: 0,
        destination_offset,
        size_bytes,
        require_full: true,
    };

    // Overlapping destination ranges must fail before reading.
    let mut dst = vec![0u8; 256];
    let err = reader
        .read_scatter_ranges(
            &mut dst,
            &[mk_read(&layout0, 0, 64), mk_read(&layout64, 32, 64)],
        )
        .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));

    // Out-of-bounds destination offset + overflow.
    let err = reader
        .read_scatter_ranges(&mut dst, &[mk_read(&layout0, 200, 64)])
        .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));
    let err = reader
        .read_scatter_ranges(&mut dst, &[mk_read(&layout0, usize::MAX, 4)])
        .unwrap_err();
    assert!(matches!(err, LoaderError::InvalidArgument(_)));

    // Out-of-bounds file offset -> CheckpointError.
    let err = reader
        .read_scatter_ranges(&mut dst, &[mk_read(&layout_oob, 0, 64)])
        .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));

    // Mutated file detected even after an earlier read cached the handle.
    reader
        .read_scatter_ranges(&mut dst, &[mk_read(&layout0, 0, 64)])
        .unwrap();
    assert_eq!(&dst[..64], &[0x5Au8; 64]);
    let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
    f.set_len(1024).unwrap();
    drop(f);

    let err = reader
        .read_scatter_ranges(&mut dst, &[mk_read(&layout0, 0, 64)])
        .unwrap_err();
    assert!(matches!(err, LoaderError::Checkpoint(_)));
}

#[test]
fn red_first_unaligned_contiguous_and_adjacent_experts_must_not_overlap_4k_pages() {
    let fp = FileFingerprint {
        path: PathBuf::from("synthetic.safetensors"),
        size_bytes: 200 * 1024 * 1024,
        modified_nanoseconds: 0,
        identity_high: 0,
        identity_low: 0,
    };
    let expert_bytes = 2 * 1024 * 1024;
    let unaligned_base = 92_439_304u64; // real MAGI-2 offset (mod 4096 == 776)

    for max_operation_bytes in [DIRECT_ASYNC_OPERATION_BYTES, POOL_SCATTER_OPERATION_BYTES] {
        let mut spans: Vec<ReadSpan> = Vec::new();
        // Two adjacent unaligned 2 MiB experts (#136 intra-tensor + #137 inter-expert).
        for i in 0..2usize {
            expand_layout_range(
                &fp,
                &SliceLayout::Contiguous {
                    offset: unaligned_base + (i * expert_bytes) as u64,
                },
                0,
                0,
                i * expert_bytes,
                expert_bytes,
                true,
                0,
                &mut spans,
            )
            .unwrap();
        }
        let operations =
            plan_read_operations(&mut spans, PlanConfig::scatter(max_operation_bytes)).unwrap();
        // Balanced partition prevents any tiny 4 KiB tail chunk (4 MiB + 4 KiB -> 9 balanced ops
        // at 512 KiB cap or 5 balanced ops at 1 MiB cap, never a 4 KiB runt).
        for op in &operations {
            assert_eq!(op.aligned_start % DIRECT_ALIGNMENT_U64, 0);
            assert_eq!(op.aligned_bytes % DIRECT_ALIGNMENT, 0);
            assert!(op.aligned_bytes <= max_operation_bytes);
            assert!(
                op.aligned_bytes >= 128 * 1024,
                "unexpected runt operation: {} bytes",
                op.aligned_bytes
            );
            assert!(op.needed_end <= op.aligned_bytes);
        }
        // Strictly disjoint 4 KiB pages with zero LBA overlap across adjacent operations.
        for pair in operations.windows(2) {
            let left_end = pair[0].aligned_start + pair[0].aligned_bytes as u64;
            assert!(
                left_end <= pair[1].aligned_start,
                "overlapping 4 KiB direct I/O operations: left_end={left_end} > right_start={}",
                pair[1].aligned_start
            );
        }
        // Cut boundaries between consecutive touching ops align to 128 KiB MDTS boundaries.
        for pair in operations.windows(2) {
            assert_eq!(pair[1].aligned_start % (128 * 1024), 0);
        }
        // Planned spans must cover every exact byte of both experts.
        let total_span_bytes: usize = spans.iter().map(|s| s.size_bytes).sum();
        assert_eq!(total_span_bytes, 2 * expert_bytes);
        assert_eq!(
            operations.first().unwrap().aligned_start,
            align_down_u64(unaligned_base, DIRECT_ALIGNMENT_U64)
        );
    }
}

#[test]
fn smart_gap_bridging_coalesces_tiny_and_small_gaps_without_amplifying_2bpw_weights() {
    let config = PlanConfig::scatter(DIRECT_ASYNC_OPERATION_BYTES);

    // 1) <= 16 KiB gap bridges even for large spans (e.g., scale/alignment padding between experts).
    let mut large_tiny_gap = vec![
        ReadSpan {
            file_index: 0,
            offset: 0,
            destination_index: 0,
            destination_offset: 0,
            size_bytes: 64 * 1024,
        },
        ReadSpan {
            file_index: 0,
            offset: (64 + 16) * 1024,
            destination_index: 0,
            destination_offset: 64 * 1024,
            size_bytes: 64 * 1024,
        },
    ];
    let ops = plan_read_operations(&mut large_tiny_gap, config).unwrap();
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].aligned_bytes, 144 * 1024);

    // 2) 64 KiB gap between 64 KiB (2 bpw) weights must NOT bridge (avoids 2x read amplification).
    let mut weights_2bpw = vec![
        ReadSpan {
            file_index: 0,
            offset: 0,
            destination_index: 0,
            destination_offset: 0,
            size_bytes: 64 * 1024,
        },
        ReadSpan {
            file_index: 0,
            offset: 128 * 1024,
            destination_index: 0,
            destination_offset: 64 * 1024,
            size_bytes: 64 * 1024,
        },
    ];
    let ops = plan_read_operations(&mut weights_2bpw, config).unwrap();
    assert_eq!(ops.len(), 2);

    // 3) <= 64 KiB gap DOES bridge for small spans (<= 32 KiB, e.g., scales or strided rows).
    let mut small_scales = vec![
        ReadSpan {
            file_index: 0,
            offset: 0,
            destination_index: 0,
            destination_offset: 0,
            size_bytes: 16 * 1024,
        },
        ReadSpan {
            file_index: 0,
            offset: (16 + 64) * 1024,
            destination_index: 0,
            destination_offset: 16 * 1024,
            size_bytes: 16 * 1024,
        },
    ];
    let ops = plan_read_operations(&mut small_scales, config).unwrap();
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].aligned_bytes, 96 * 1024);

    // 4) > 64 KiB gap does NOT bridge even for tiny spans.
    let mut wide_gap = vec![
        ReadSpan {
            file_index: 0,
            offset: 0,
            destination_index: 0,
            destination_offset: 0,
            size_bytes: 4 * 1024,
        },
        ReadSpan {
            file_index: 0,
            offset: (4 + 68) * 1024,
            destination_index: 0,
            destination_offset: 4 * 1024,
            size_bytes: 4 * 1024,
        },
    ];
    let ops = plan_read_operations(&mut wide_gap, config).unwrap();
    assert_eq!(ops.len(), 2);
}

#[test]
fn balanced_partition_trims_interior_gaps_and_clips_straddling_duplicate_spans() {
    // Non-power-of-two max_operation_bytes also verifies `align_cut` power-of-two clamping.
    let config = PlanConfig::scatter(96 * 1024);
    // Construct a coalesced run > 96 KiB with two duplicate straddling spans plus an interior
    // 16 KiB gap that falls across a cut boundary.
    let mut spans = vec![
        ReadSpan {
            file_index: 0,
            offset: 1000,
            destination_index: 0,
            destination_offset: 0,
            size_bytes: 60 * 1024,
        },
        ReadSpan {
            file_index: 0,
            offset: 1000, // duplicate source range into distinct destination
            destination_index: 0,
            destination_offset: 60 * 1024,
            size_bytes: 60 * 1024,
        },
        ReadSpan {
            file_index: 0,
            offset: 80 * 1024, // 16 KiB aligned gap after 64 KiB
            destination_index: 0,
            destination_offset: 120 * 1024,
            size_bytes: 60 * 1024,
        },
    ];
    let ops = plan_read_operations(&mut spans, config).unwrap();
    assert!(ops.len() >= 2);
    for pair in ops.windows(2) {
        let left_end = pair[0].aligned_start + pair[0].aligned_bytes as u64;
        assert!(left_end <= pair[1].aligned_start);
    }
    // Reconstruct destination from synthetic source bytes using planned ops + clipped spans.
    let source: Vec<u8> = (0..160 * 1024usize)
        .map(|i| ((i * 29 + 7) & 0xFF) as u8)
        .collect();
    let mut actual = vec![0u8; 180 * 1024];
    for op in &ops {
        let start = op.aligned_start as usize;
        let window = &source[start..start + op.aligned_bytes];
        for span in &spans[op.span_start..op.span_end] {
            let rel = (span.offset - op.aligned_start) as usize;
            actual[span.destination_offset..span.destination_offset + span.size_bytes]
                .copy_from_slice(&window[rel..rel + span.size_bytes]);
        }
    }
    assert_eq!(&actual[0..60 * 1024], &source[1000..1000 + 60 * 1024]);
    assert_eq!(
        &actual[60 * 1024..120 * 1024],
        &source[1000..1000 + 60 * 1024]
    );
    assert_eq!(
        &actual[120 * 1024..180 * 1024],
        &source[80 * 1024..140 * 1024]
    );
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn read_scatter_into_unaligned_multi_slab_wave_direct_and_buffered() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("moe_wave.safetensors");
    // Unaligned base (mod 4096 == 776) with 3 slabs per expert (weights + scales) across 8 experts.
    let base_offset = 4872usize;
    let total_bytes = 7 * 1024 * 1024;
    let data: Vec<u8> = (0..total_bytes)
        .map(|i: usize| (((i.wrapping_mul(37)) ^ (i >> 11)) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    let expert_weight = 512 * 1024;
    let expert_down = 256 * 1024;
    let expert_scale = 2 * 1024;
    let active_experts = [0usize, 1, 2, 4, 5, 7];

    for direct_io in [false, true] {
        let reader = DirectFileReader::new(direct_io);
        let mut owned: Vec<(SliceLayout, usize, usize)> = Vec::new();
        let mut expected = Vec::new();
        let mut cursor = 0usize;

        for &e in &active_experts {
            let w_off = base_offset + e * expert_weight;
            let d_off = base_offset + 8 * expert_weight + e * expert_down;
            let s_off = base_offset + 8 * (expert_weight + expert_down) + e * expert_scale;
            for (off, len) in [
                (w_off, expert_weight),
                (d_off, expert_down),
                (s_off, expert_scale),
            ] {
                owned.push((SliceLayout::Contiguous { offset: off as u64 }, cursor, len));
                expected.extend_from_slice(&data[off..off + len]);
                cursor += len;
            }
        }
        let reads: Vec<FileRead<'_>> = owned
            .iter()
            .map(|(layout, destination_offset, size_bytes)| FileRead {
                fingerprint: fp.as_ref(),
                layout,
                start_byte: 0,
                destination_index: 0,
                destination_offset: *destination_offset,
                size_bytes: *size_bytes,
                require_full: true,
            })
            .collect();
        let mut out = vec![0u8; cursor];
        reader.read_scatter_ranges(&mut out, &reads).unwrap();
        assert_eq!(out, expected);
    }
}

#[test]
fn plan_read_operations_strips_zero_byte_spans_and_avoids_u64_max_overflow() {
    for config in [PlanConfig::ROW_STORE, PlanConfig::scatter(512 * 1024)] {
        let mut spans = vec![
            ReadSpan {
                file_index: 0,
                offset: 4096,
                destination_index: 0,
                destination_offset: 0,
                size_bytes: 0,
            },
            ReadSpan {
                file_index: 0,
                offset: 8192,
                destination_index: 0,
                destination_offset: 0,
                size_bytes: 512,
            },
            ReadSpan {
                file_index: 0,
                offset: 12288,
                destination_index: 0,
                destination_offset: 512,
                size_bytes: 0,
            },
        ];
        let ops = plan_read_operations(&mut spans, config).unwrap();
        assert_eq!(ops.len(), 1);
        assert_eq!(spans.len(), 1);
        assert_eq!(ops[0].aligned_start, 8192);
        assert_eq!(ops[0].aligned_bytes, DIRECT_ALIGNMENT);
        assert_eq!(ops[0].needed_end, 512);

        let mut only_empty = vec![ReadSpan {
            file_index: 0,
            offset: 4096,
            destination_index: 0,
            destination_offset: 0,
            size_bytes: 0,
        }];
        let empty_ops = plan_read_operations(&mut only_empty, config).unwrap();
        assert!(empty_ops.is_empty());
        assert!(only_empty.is_empty());
    }

    // Balanced split near u64::MAX must not overflow `chunk_start + max_op_u64`.
    let max_aligned = align_down_u64(u64::MAX, DIRECT_ALIGNMENT_U64);
    let total = 3 * 512 * 1024u64;
    let start = max_aligned - total;
    let mut high_spans = vec![ReadSpan {
        file_index: 0,
        offset: start + 100,
        destination_index: 0,
        destination_offset: 0,
        size_bytes: (total - 200) as usize,
    }];
    let ops = plan_read_operations(&mut high_spans, PlanConfig::scatter(512 * 1024)).unwrap();
    assert_eq!(ops.len(), 3);
    assert_eq!(ops[0].aligned_start, start);
    let last = ops.last().unwrap();
    assert_eq!(last.aligned_start + last.aligned_bytes as u64, max_aligned);
    for pair in ops.windows(2) {
        assert_eq!(
            pair[0].aligned_start + pair[0].aligned_bytes as u64,
            pair[1].aligned_start
        );
    }
    let covered: usize = high_spans.iter().map(|s| s.size_bytes).sum();
    assert_eq!(covered, (total - 200) as usize);
}

#[cfg(any(target_os = "linux", windows))]
#[test]
fn async_slots_rejects_duplicate_and_out_of_range_completions() {
    use super::plan::AsyncSlots;

    let mut slots = AsyncSlots::new(4, 4096);
    assert!(!slots.is_in_flight(0));
    assert!(!slots.is_in_flight(4));
    assert!(!slots.is_in_flight(usize::MAX));

    let s0 = slots.take(10);
    let s1 = slots.take(11);
    assert_ne!(s0, s1);
    assert!(slots.is_in_flight(s0));
    assert!(slots.is_in_flight(s1));

    slots.release(s0);
    assert!(!slots.is_in_flight(s0));
    assert!(slots.is_in_flight(s1));
    slots.release(s1);
    assert!(!slots.is_in_flight(s1));
}

#[test]
fn row_store_plan_splits_oversized_and_avoids_4k_overlap_without_bridging_gaps() {
    // Adjacent unaligned 10 KiB rows span [0..24 KiB): split into disjoint <= 16 KiB ops,
    // while a 4 KiB gap to a third row is NOT bridged under `PlanConfig::ROW_STORE`.
    let mut spans = vec![
        ReadSpan {
            file_index: 0,
            offset: 2048,
            destination_index: 0,
            destination_offset: 0,
            size_bytes: 10 * 1024,
        },
        ReadSpan {
            file_index: 0,
            offset: 12 * 1024,
            destination_index: 0,
            destination_offset: 10 * 1024,
            size_bytes: 10 * 1024,
        },
        ReadSpan {
            file_index: 0,
            offset: 28 * 1024, // 4 KiB gap after 24 KiB aligned end -> separate op
            destination_index: 0,
            destination_offset: 20 * 1024,
            size_bytes: 4 * 1024,
        },
    ];
    let ops = plan_read_operations(&mut spans, PlanConfig::ROW_STORE).unwrap();
    assert_eq!(ops.len(), 3);
    for op in &ops {
        assert!(op.aligned_bytes <= super::plan::ROW_ASYNC_OPERATION_BYTES);
    }
    for pair in ops.windows(2) {
        assert!(pair[0].aligned_start + pair[0].aligned_bytes as u64 <= pair[1].aligned_start);
    }
    assert_eq!(ops[2].aligned_start, 28 * 1024);
    assert_eq!(spans.iter().map(|s| s.size_bytes).sum::<usize>(), 24 * 1024);
}

#[test]
fn dual_ring_selection_serializes_high_qd_scattered_and_parallels_contiguous_or_low_qd() {
    use super::async_exec::is_primary_ring_serialized;
    use super::plan::ReadOperation;

    let make_op = |file_index: u32, start: u64, len: usize| ReadOperation {
        file_index,
        aligned_start: start,
        aligned_bytes: len,
        needed_end: len,
        span_start: 0,
        span_end: 0,
    };

    // 1) Low-QD scattered (< 32 ops, e.g. Small MoE 8x512 KiB): fans out across both rings.
    let small_moe: Vec<ReadOperation> = (0..16)
        .map(|i| make_op(0, (i as u64) * 4 * 1024 * 1024, 512 * 1024))
        .collect();
    assert!(!is_primary_ring_serialized(&small_moe));

    // 2) Contiguous 16 MiB unaligned block (33 ops, single extent): fans out across both rings.
    let contiguous_16m: Vec<ReadOperation> = (0..33)
        .map(|i| make_op(0, (i as u64) * 512 * 1024, 512 * 1024))
        .collect();
    assert!(!is_primary_ring_serialized(&contiguous_16m));

    // 3) High-QD scattered (36 ops across 4 disjoint 4 MiB experts): serializes on primary ring.
    let mut med_moe = Vec::new();
    for expert in 0..4u64 {
        let base = expert * 32 * 1024 * 1024;
        for chunk in 0..9u64 {
            med_moe.push(make_op(0, base + chunk * 512 * 1024, 512 * 1024));
        }
    }
    assert!(is_primary_ring_serialized(&med_moe));

    // 4) Giant contiguous batch (>= 64 ops): serializes on primary ring.
    let giant: Vec<ReadOperation> = (0..64)
        .map(|i| make_op(0, (i as u64) * 512 * 1024, 512 * 1024))
        .collect();
    assert!(is_primary_ring_serialized(&giant));
}

#[cfg_attr(miri, ignore = "requires OS O_DIRECT/io_uring file syscalls")]
#[test]
fn concurrent_direct_reader_and_async_page_reader_dual_ring_stress() {
    use super::async_exec::AsyncPageReader;

    let total_bytes = 4 * 1024 * 1024;
    let payload: Vec<u8> = (0usize..total_bytes)
        .map(|i| ((i.wrapping_mul(31) ^ (i >> 8)) & 0xFF) as u8)
        .collect();
    let temp = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(temp.path(), &payload).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(temp.path()).unwrap());

    // 1) Concurrent DirectFileReader scatter reads exercising both shared direct ring slots.
    let reader = Arc::new(DirectFileReader::new(true));
    std::thread::scope(|scope| {
        for tid in 0..4usize {
            let reader = Arc::clone(&reader);
            let fp = Arc::clone(&fp);
            let payload = &payload;
            scope.spawn(move || {
                let mut dst = vec![0u8; 1024 * 1024];
                let base = (tid * 512 * 1024) + 128; // unaligned multi-op scatter
                let layout = SliceLayout::Contiguous {
                    offset: base as u64,
                };
                let read = FileRead {
                    fingerprint: fp.as_ref(),
                    layout: &layout,
                    start_byte: 0,
                    destination_index: 0,
                    destination_offset: 0,
                    size_bytes: dst.len(),
                    require_full: true,
                };
                for _ in 0..4 {
                    reader
                        .read_scatter_ranges(&mut dst, std::slice::from_ref(&read))
                        .unwrap();
                    assert_eq!(dst.as_slice(), &payload[base..base + dst.len()]);
                }
            });
        }
    });

    // 2) Concurrent AsyncPageReader reads exercising primary + lazy secondary RowStore rings.
    let opened = OpenedShardFile::open((*fp).clone(), true, true).unwrap();
    let files = [opened];
    let page_reader = AsyncPageReader::new(&files);
    std::thread::scope(|scope| {
        for tid in 0..4usize {
            let files = &files;
            let page_reader = &page_reader;
            let payload = &payload;
            scope.spawn(move || {
                let row_bytes = 4096usize;
                let num_rows = 32usize;
                let mut dst = vec![0u8; num_rows * row_bytes];
                let mut spans: Vec<ReadSpan> = (0..num_rows)
                    .map(|r| ReadSpan {
                        file_index: 0,
                        offset: ((tid * 64 + r * 3) * row_bytes + 512) as u64,
                        destination_index: 0,
                        destination_offset: r * row_bytes,
                        size_bytes: row_bytes,
                    })
                    .collect();
                let ops = plan_read_operations(&mut spans, PlanConfig::ROW_STORE).unwrap();
                for _ in 0..4 {
                    // SAFETY: `spans` target pairwise disjoint `row_bytes` slices inside `dst`.
                    unsafe {
                        page_reader
                            .read_operations(files, &ops, &spans, &mut dst)
                            .unwrap();
                    }
                    for span in &spans {
                        let start = span.offset as usize;
                        assert_eq!(
                            &dst[span.destination_offset
                                ..span.destination_offset + span.size_bytes],
                            &payload[start..start + span.size_bytes]
                        );
                    }
                }
            });
        }
    });
}

#[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
#[test]
fn file_tensor_read_into_writes_caller_buffer_and_enforces_bounds() {
    use crate::safetensors::{DType, FileSegment};

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("tensor.bin");
    let data: Vec<u8> = (0..8192usize)
        .map(|i| ((i * 19 + 3) & 0xFF) as u8)
        .collect();
    File::create(&p).unwrap().write_all(&data).unwrap();
    let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());

    let tensor = FileTensor {
        segments: Arc::from([
            FileSegment {
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 128 },
                nbytes: 512,
            },
            FileSegment {
                fingerprint: Arc::clone(&fp),
                layout: SliceLayout::Contiguous { offset: 2048 },
                nbytes: 256,
            },
        ]),
        nbytes: 768,
        dtype: DType::U8,
        shape: vec![768],
    };

    // Wrong destination length and exceeded max_bytes fail before reading.
    assert!(matches!(
        tensor.read_into(&mut [0u8; 767], None),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        tensor.read_into(&mut [0u8; 768], Some(767)),
        Err(LoaderError::InvalidArgument(_))
    ));

    let mut dst = vec![0xAAu8; 768];
    tensor.read_into(&mut dst, Some(768)).unwrap();
    assert_eq!(&dst[..512], &data[128..640]);
    assert_eq!(&dst[512..], &data[2048..2304]);
    assert_eq!(dst, tensor.read_bytes().unwrap());

    // `read_into_raw` validates bounds/max_bytes before touching destination memory and safely
    // populates an uninitialized `MaybeUninit<u8>` buffer.
    let mut sentinel = vec![0x5Au8; 768];
    // SAFETY: `sentinel` is a live writable 768-byte buffer.
    let err_len = unsafe { tensor.read_into_raw(sentinel.as_mut_ptr(), 767, None) };
    assert!(matches!(err_len, Err(LoaderError::InvalidArgument(_))));
    // SAFETY: `sentinel` is a live writable 768-byte buffer.
    let err_max = unsafe { tensor.read_into_raw(sentinel.as_mut_ptr(), 768, Some(767)) };
    assert!(matches!(err_max, Err(LoaderError::InvalidArgument(_))));
    assert!(sentinel.iter().all(|&b| b == 0x5A));

    let mut uninit = [std::mem::MaybeUninit::<u8>::uninit(); 768];
    // SAFETY: `uninit` is exclusively writable for 768 bytes.
    unsafe {
        tensor
            .read_into_raw(uninit.as_mut_ptr().cast::<u8>(), uninit.len(), Some(768))
            .unwrap();
        let got: Vec<u8> = uninit.iter().map(|b| b.assume_init()).collect();
        assert_eq!(got, dst);
    }
}
