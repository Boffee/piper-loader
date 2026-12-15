//! Stateful property tests for Tier-1 `piper-loader-core` state machines:
//! - `TensorSlice` / `SliceLayout` chained `narrow`, `split`, `reshape`, and `gather`
//! - `S3FifoRowCache` insert / lookup / eviction / backward-shift deletion
//! - `HostStore` pinned/pageable eviction, promotion, budget resizing, `clear_idle`, and `unregister`
//! - `TicketRing` monotonic ticketing, cross-stream waits, out-of-order completion, and wraparound

use std::collections::HashMap;
use std::sync::Arc;

use piper_loader_core::{
    DType, FakeGpuRuntime, FileFingerprint, FileSegment, GpuRuntime, HostStore, HostStoreConfig,
    LoaderError, S3FifoRowCache, SliceLayout, StreamHandle, TensorSlice, TicketRing, WeightBacking,
    WeightId,
};
use proptest::prelude::*;

fn proptest_cfg(normal_cases: u32, miri_cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases: if cfg!(miri) { miri_cases } else { normal_cases },
        // Keep CI and Miri isolation free of on-disk regression files.
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

// ============================================================================
// 1. TensorSlice / SliceLayout chained slicing & reshape oracle
// ============================================================================

#[derive(Debug, Clone)]
enum SliceOp {
    Narrow {
        dim_idx: usize,
        neg_dim: bool,
        start_num: usize,
        len_num: usize,
    },
    Split {
        dim_idx: usize,
        neg_dim: bool,
        cuts: Vec<usize>,
        pick: usize,
    },
    ReshapeMerge {
        axis: usize,
        use_infer: bool,
    },
    ReshapeFlatten {
        use_infer: bool,
    },
    ReshapeInsertOne {
        axis: usize,
    },
    Gather {
        spans: Vec<(usize, usize)>,
    },
}

fn arb_dtype() -> impl Strategy<Value = DType> {
    prop_oneof![
        Just(DType::U8),
        Just(DType::F16),
        Just(DType::F32),
        Just(DType::F64),
    ]
}

fn arb_slice_op() -> impl Strategy<Value = SliceOp> {
    prop_oneof![
        4 => (0usize..8, any::<bool>(), 0usize..16, 0usize..16).prop_map(
            |(dim_idx, neg_dim, start_num, len_num)| SliceOp::Narrow {
                dim_idx,
                neg_dim,
                start_num,
                len_num,
            },
        ),
        3 => (
            0usize..8,
            any::<bool>(),
            prop::collection::vec(0usize..8, 1..=5),
            0usize..8,
        )
            .prop_map(|(dim_idx, neg_dim, cuts, pick)| SliceOp::Split {
                dim_idx,
                neg_dim,
                cuts,
                pick,
            }),
        2 => (0usize..8, any::<bool>()).prop_map(|(axis, use_infer)| SliceOp::ReshapeMerge {
            axis,
            use_infer,
        }),
        1 => any::<bool>().prop_map(|use_infer| SliceOp::ReshapeFlatten { use_infer }),
        1 => (0usize..8).prop_map(|axis| SliceOp::ReshapeInsertOne { axis }),
        2 => prop::collection::vec((0usize..32, 0usize..8), 0..=6)
            .prop_map(|spans| SliceOp::Gather { spans }),
    ]
}

fn materialize_single_layout(file_buf: &[u8], layout: &SliceLayout, nbytes: usize) -> Vec<u8> {
    match layout {
        SliceLayout::Contiguous { offset } => {
            let off = *offset as usize;
            file_buf[off..off + nbytes].to_vec()
        }
        SliceLayout::Strided2D {
            offset,
            chunk_bytes,
            stride_bytes,
            num_chunks,
        } => {
            assert!(*num_chunks > 1, "Strided2D must not hold <=1 chunks");
            assert!(*chunk_bytes > 0, "Strided2D must not hold 0-byte chunks");
            assert_ne!(
                *stride_bytes, *chunk_bytes as u64,
                "unit-stride Strided2D must collapse to Contiguous"
            );
            assert_eq!(chunk_bytes * num_chunks, nbytes);
            let mut out = Vec::with_capacity(nbytes);
            for i in 0..*num_chunks {
                let off = (*offset + (i as u64) * (*stride_bytes)) as usize;
                out.extend_from_slice(&file_buf[off..off + chunk_bytes]);
            }
            out
        }
        SliceLayout::Gather { spans } => {
            assert!(spans.len() > 1, "Gather with <=1 span must collapse");
            for w in spans.windows(2) {
                assert!(w[0].1 > 0 && w[1].1 > 0, "Gather must drop 0-byte spans");
                assert_ne!(
                    w[0].0 + w[0].1 as u64,
                    w[1].0,
                    "Gather must coalesce adjacent spans"
                );
            }
            let mut out = Vec::with_capacity(nbytes);
            for &(off, len) in spans.iter() {
                let off = off as usize;
                out.extend_from_slice(&file_buf[off..off + len]);
            }
            assert_eq!(out.len(), nbytes);
            out
        }
    }
}

fn materialize_slice(file_bufs: &[Vec<u8>], slice: &TensorSlice) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.nbytes as usize);
    for seg in slice.segments.iter() {
        let fidx = seg.fp.identity_lo as usize;
        out.extend_from_slice(&materialize_single_layout(
            &file_bufs[fidx],
            &seg.layout,
            seg.nbytes as usize,
        ));
    }
    assert_eq!(out.len(), slice.nbytes as usize);
    out
}

fn oracle_narrow(
    data: &[u8],
    shape: &[usize],
    elem_bytes: usize,
    dim: usize,
    start: usize,
    len: usize,
) -> (Vec<u8>, Vec<usize>) {
    let outer: usize = shape[..dim].iter().product();
    let dim_size = shape[dim];
    let inner: usize = shape[dim + 1..].iter().product();
    let mut new_shape = shape.to_vec();
    new_shape[dim] = len;

    let mut out = Vec::with_capacity(outer * len * inner * elem_bytes);
    let inner_bytes = inner * elem_bytes;
    let dim_stride = dim_size * inner_bytes;
    for o in 0..outer {
        let base = o * dim_stride + start * inner_bytes;
        out.extend_from_slice(&data[base..base + len * inner_bytes]);
    }
    (out, new_shape)
}

fn make_split_sizes(dim_size: usize, cuts: &[usize]) -> Vec<usize> {
    if dim_size == 0 {
        return vec![0; cuts.len().min(3)];
    }
    let mut sizes = Vec::new();
    let mut rem = dim_size;
    for &c in cuts {
        if rem == 0 {
            sizes.push(0);
            continue;
        }
        let take = c % (rem + 1);
        sizes.push(take);
        rem -= take;
    }
    if rem > 0 {
        sizes.push(rem);
    }
    sizes
}

fn apply_slice_op(
    cur_slice: &mut TensorSlice,
    cur_data: &mut Vec<u8>,
    cur_shape: &mut Vec<usize>,
    op: &SliceOp,
) -> Result<(), TestCaseError> {
    let eb = cur_slice.dtype.elem_bytes();
    let ndim = cur_shape.len();
    match op {
        SliceOp::Narrow {
            dim_idx,
            neg_dim,
            start_num,
            len_num,
        } => {
            let d = dim_idx % ndim;
            let dim_arg = if *neg_dim {
                d as isize - ndim as isize
            } else {
                d as isize
            };
            let dim_size = cur_shape[d];
            let start = start_num % (dim_size + 1);
            let len = len_num % (dim_size - start + 1);
            match cur_slice.narrow(dim_arg, start, len) {
                Ok(next) => {
                    let (nd, ns) = oracle_narrow(cur_data, cur_shape, eb, d, start, len);
                    *cur_slice = next;
                    *cur_data = nd;
                    *cur_shape = ns;
                }
                Err(LoaderError::InvalidArgument(_)) => {
                    // Valid in-bounds narrow on a contiguous slice must never fail.
                    prop_assert!(!cur_slice.is_contiguous());
                }
                Err(other) => prop_assert!(false, "unexpected narrow error: {other}"),
            }
        }
        SliceOp::Split {
            dim_idx,
            neg_dim,
            cuts,
            pick,
        } => {
            let d = dim_idx % ndim;
            let dim_arg = if *neg_dim {
                d as isize - ndim as isize
            } else {
                d as isize
            };
            let sizes = make_split_sizes(cur_shape[d], cuts);
            match cur_slice.split(&sizes, dim_arg) {
                Ok(parts) => {
                    prop_assert_eq!(parts.len(), sizes.len());
                    let chosen = pick % parts.len();
                    let start: usize = sizes[..chosen].iter().sum();
                    let (nd, ns) = oracle_narrow(cur_data, cur_shape, eb, d, start, sizes[chosen]);
                    *cur_slice = parts.into_iter().nth(chosen).expect("valid index");
                    *cur_data = nd;
                    *cur_shape = ns;
                }
                Err(LoaderError::InvalidArgument(_)) => {
                    // Valid in-bounds split on a contiguous slice must never fail.
                    prop_assert!(!cur_slice.is_contiguous());
                }
                Err(other) => prop_assert!(false, "unexpected split error: {other}"),
            }
        }
        SliceOp::ReshapeMerge { axis, use_infer } => {
            if ndim < 2 {
                return Ok(());
            }
            let d = axis % (ndim - 1);
            let mut next_shape = Vec::with_capacity(ndim - 1);
            next_shape.extend_from_slice(&cur_shape[..d]);
            next_shape.push(cur_shape[d] * cur_shape[d + 1]);
            next_shape.extend_from_slice(&cur_shape[d + 2..]);
            let mut req: Vec<isize> = next_shape.iter().map(|&x| x as isize).collect();
            let other_prod: usize = next_shape
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != d)
                .map(|(_, &v)| v)
                .product();
            if *use_infer && other_prod > 0 {
                req[d] = -1;
            }
            *cur_slice = cur_slice.reshape(&req).expect("valid reshape merge");
            *cur_shape = next_shape;
        }
        SliceOp::ReshapeFlatten { use_infer } => {
            let numel: usize = cur_shape.iter().product();
            let req = if *use_infer {
                vec![-1isize]
            } else {
                vec![numel as isize]
            };
            *cur_slice = cur_slice.reshape(&req).expect("valid reshape flatten");
            *cur_shape = vec![numel];
        }
        SliceOp::ReshapeInsertOne { axis } => {
            let pos = axis % (ndim + 1);
            let mut next_shape = cur_shape.clone();
            next_shape.insert(pos, 1);
            let req: Vec<isize> = next_shape.iter().map(|&x| x as isize).collect();
            *cur_slice = cur_slice.reshape(&req).expect("valid reshape insert 1");
            *cur_shape = next_shape;
        }
        SliceOp::Gather { spans } => {
            let total_elems: usize = cur_shape.iter().product();
            if total_elems == 0 {
                return Ok(());
            }
            let mut offs = Vec::with_capacity(spans.len());
            let mut lens = Vec::with_capacity(spans.len());
            let mut oracle = Vec::new();
            for &(o_raw, l_raw) in spans {
                let off = o_raw % total_elems;
                let len = l_raw % (total_elems - off + 1);
                offs.push(off as i64);
                lens.push(len as i64);
                oracle.extend_from_slice(&cur_data[off * eb..(off + len) * eb]);
            }
            let out_elems = oracle.len() / eb;
            match cur_slice.slice_gather_elems(&offs, &lens, vec![out_elems]) {
                Ok(next) => {
                    *cur_slice = next;
                    *cur_data = oracle;
                    *cur_shape = vec![out_elems];
                }
                Err(LoaderError::InvalidArgument(_)) => {
                    // Only non-contiguous base slices may reject valid gather spans.
                    prop_assert!(!cur_slice.is_contiguous());
                }
                Err(other) => prop_assert!(false, "unexpected gather error: {other}"),
            }
        }
    }
    Ok(())
}

// ============================================================================
// 2. S3FifoRowCache stateful oracle
// ============================================================================

#[derive(Debug, Clone)]
enum RowCacheOp {
    Get(u64),
    Insert { key: u64, verify_immediate: bool },
}

fn row_payload(key: u64, row_bytes: usize) -> Vec<u8> {
    (0..row_bytes)
        .map(|i| {
            let mixed = key
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add((i as u64).wrapping_mul(31));
            ((mixed >> 8) ^ mixed) as u8
        })
        .collect()
}

// ============================================================================
// 3. HostStore stateful pinned/pageable/bounce/budget oracle
// ============================================================================

#[derive(Debug, Clone)]
enum HostOp {
    Transfer {
        idx: usize,
        stream: usize,
        cache_in_ram: bool,
        sync_now: bool,
    },
    TransferBatch {
        indices: Vec<usize>,
        stream: usize,
        cache_in_ram: bool,
        sync_now: bool,
    },
    TransferRegion {
        indices: Vec<usize>,
        stream: usize,
        cache_in_ram: bool,
        sync_now: bool,
    },
    ReadCpu {
        idx: usize,
    },
    SetBudgets {
        max_pinned: usize,
        max_pageable: usize,
    },
    ClearIdle,
    SyncAll,
    UnregisterAndReregister {
        idx: usize,
        salt: u8,
    },
}

fn arb_host_op() -> impl Strategy<Value = HostOp> {
    prop_oneof![
        6 => (0usize..12, 1usize..=3, any::<bool>(), any::<bool>()).prop_map(
            |(idx, stream, cache_in_ram, sync_now)| HostOp::Transfer {
                idx,
                stream,
                cache_in_ram,
                sync_now,
            },
        ),
        3 => (
            prop::collection::vec(0usize..12, 0..=4),
            1usize..=3,
            any::<bool>(),
            any::<bool>(),
        )
            .prop_map(|(indices, stream, cache_in_ram, sync_now)| {
                HostOp::TransferBatch {
                    indices,
                    stream,
                    cache_in_ram,
                    sync_now,
                }
            }),
        3 => (
            prop::collection::vec(0usize..12, 0..=5),
            1usize..=3,
            any::<bool>(),
            any::<bool>(),
        )
            .prop_map(|(indices, stream, cache_in_ram, sync_now)| {
                HostOp::TransferRegion {
                    indices,
                    stream,
                    cache_in_ram,
                    sync_now,
                }
            }),
        2 => (0usize..12).prop_map(|idx| HostOp::ReadCpu { idx }),
        2 => (
            prop_oneof![Just(0usize), Just(4096), Just(8192), Just(16384)],
            prop_oneof![Just(0usize), Just(4096), Just(8192), Just(16384)],
        )
            .prop_map(|(max_pinned, max_pageable)| HostOp::SetBudgets {
                max_pinned,
                max_pageable,
            }),
        2 => Just(HostOp::ClearIdle),
        2 => Just(HostOp::SyncAll),
        2 => (0usize..12, any::<u8>())
            .prop_map(|(idx, salt)| HostOp::UnregisterAndReregister { idx, salt }),
    ]
}

fn weight_bytes(seed: usize, len: usize, salt: u8) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(17) ^ seed.wrapping_mul(31)) as u8).wrapping_add(salt))
        .collect()
}

fn assert_host_stats_invariants(store: &HostStore) -> Result<(), TestCaseError> {
    let st = store.stats();
    prop_assert!(st.pinned_used_bytes <= st.pinned_reserved_bytes);
    prop_assert!(st.pageable_used_bytes <= st.pageable_reserved_bytes);
    if st.pinned_entries == 0 {
        prop_assert_eq!(st.pinned_used_bytes, 0);
    }
    if st.pageable_entries == 0 {
        prop_assert_eq!(st.pageable_used_bytes, 0);
    }
    Ok(())
}

fn run_host_op(
    store: &HostStore,
    ring: &Arc<TicketRing>,
    ids: &mut [WeightId],
    payloads: &mut [Vec<u8>],
    op: &HostOp,
) -> Result<(), TestCaseError> {
    let n = ids.len();
    match op {
        HostOp::Transfer {
            idx,
            stream,
            cache_in_ram,
            sync_now,
        } => {
            let i = idx % n;
            let expected = &payloads[i];
            let mut dst = vec![0xAAu8; expected.len()];
            let dst_ptr = if expected.is_empty() {
                0
            } else {
                dst.as_mut_ptr() as usize
            };
            // SAFETY: `dst` is a live writable buffer of `expected.len()` bytes matching
            // `ids[i]`'s registered size (`0` is passed only when `nbytes == 0`, which
            // `transfer_to_gpu` short-circuits before dereferencing); `FakeGpuRuntime`
            // completes the memcpy synchronously before returning, so leaving `ticket`
            // unsynced when `sync_now == false` safely exercises in-flight lease retention.
            let ticket = unsafe {
                store.transfer_to_gpu(ids[i], dst_ptr, StreamHandle(*stream), ring, *cache_in_ram)
            }
            .expect("transfer_to_gpu");
            if *sync_now && ticket != 0 {
                ring.sync_host(ticket).expect("sync_host");
            }
            prop_assert_eq!(dst.as_slice(), expected.as_slice());
        }
        HostOp::TransferBatch {
            indices,
            stream,
            cache_in_ram,
            sync_now,
        } => {
            let chosen: Vec<usize> = indices.iter().map(|&idx| idx % n).collect();
            let batch_ids: Vec<WeightId> = chosen.iter().map(|&i| ids[i]).collect();
            let mut dsts: Vec<Vec<u8>> = chosen
                .iter()
                .map(|&i| vec![0x55u8; payloads[i].len()])
                .collect();
            let ptrs: Vec<usize> = dsts
                .iter_mut()
                .map(|b| {
                    if b.is_empty() {
                        0
                    } else {
                        b.as_mut_ptr() as usize
                    }
                })
                .collect();
            // SAFETY: Each `ptrs[k]` points to its own disjoint, live writable `dsts[k]`
            // sized to `batch_ids[k]` (`0` only for 0-byte weights, which short-circuit);
            // `FakeGpuRuntime` completes every memcpy synchronously before returning, so
            // `sync_now == false` safely retains in-flight leases without dangling writes.
            let ticket = unsafe {
                store.transfer_batch_to_gpu(
                    &batch_ids,
                    &ptrs,
                    StreamHandle(*stream),
                    ring,
                    *cache_in_ram,
                )
            }
            .expect("transfer_batch_to_gpu");
            if *sync_now && ticket != 0 {
                ring.sync_host(ticket).expect("sync_host");
            }
            for (dst, &i) in dsts.iter().zip(&chosen) {
                prop_assert_eq!(dst.as_slice(), payloads[i].as_slice());
            }
        }
        HostOp::TransferRegion {
            indices,
            stream,
            cache_in_ram,
            sync_now,
        } => {
            let chosen: Vec<usize> = indices.iter().map(|&idx| idx % n).collect();
            let mut targets: Vec<(WeightId, usize)> = Vec::with_capacity(chosen.len());
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(chosen.len());
            let mut off = 0usize;
            for &i in &chosen {
                let len = payloads[i].len();
                targets.push((ids[i], off));
                ranges.push((off, len));
                off += len + 64; // 64B inter-item padding gap
            }
            let mut region = vec![0xCCu8; off];
            let ptr = if region.is_empty() {
                0
            } else {
                region.as_mut_ptr() as usize
            };
            // SAFETY: `region` is a live writable buffer sized to cover every disjoint target
            // (`0` only when `region.is_empty()`, which short-circuits before dereferencing);
            // `FakeGpuRuntime` completes every memcpy synchronously before returning.
            let ticket = unsafe {
                store.transfer_region_to_gpu(
                    ptr,
                    region.len(),
                    &targets,
                    StreamHandle(*stream),
                    ring,
                    *cache_in_ram,
                )
            }
            .expect("transfer_region_to_gpu");
            if *sync_now && ticket != 0 {
                ring.sync_host(ticket).expect("sync_host");
            }
            for (&(start, len), &i) in ranges.iter().zip(&chosen) {
                prop_assert_eq!(&region[start..start + len], payloads[i].as_slice());
            }
        }
        HostOp::ReadCpu { idx } => {
            let i = idx % n;
            let got = store.read_cpu_bytes(ids[i]).expect("read_cpu_bytes");
            prop_assert_eq!(got.as_slice(), payloads[i].as_slice());
        }
        HostOp::SetBudgets {
            max_pinned,
            max_pageable,
        } => {
            store
                .set_budgets(*max_pinned, *max_pageable)
                .expect("set_budgets");
            let st = store.stats();
            prop_assert_eq!(st.max_pinned_bytes, *max_pinned);
            prop_assert_eq!(st.max_pageable_bytes, *max_pageable);
        }
        HostOp::ClearIdle => {
            store.clear_idle().expect("clear_idle");
        }
        HostOp::SyncAll => {
            ring.sync_all().expect("sync_all");
        }
        HostOp::UnregisterAndReregister { idx, salt } => {
            let i = idx % n;
            store.unregister_weight(ids[i]).expect("unregister_weight");
            let fresh = weight_bytes(i, payloads[i].len(), *salt);
            ids[i] = store.register_weight(WeightBacking::Memory(Arc::new(fresh.clone())));
            payloads[i] = fresh;
        }
    }
    assert_host_stats_invariants(store)
}

// ============================================================================
// 4. TicketRing stateful ordering & wraparound oracle
// ============================================================================

#[derive(Debug, Clone)]
enum RingOp {
    Stamp { stream: usize },
    Wait { stream: usize, pick: usize },
    SyncHost { pick: usize },
    IsComplete { pick: usize },
    SyncAll,
}

fn arb_ring_op() -> impl Strategy<Value = RingOp> {
    prop_oneof![
        5 => (1usize..=4).prop_map(|stream| RingOp::Stamp { stream }),
        3 => (1usize..=4, 0usize..100).prop_map(|(stream, pick)| RingOp::Wait { stream, pick }),
        3 => (0usize..100).prop_map(|pick| RingOp::SyncHost { pick }),
        3 => (0usize..100).prop_map(|pick| RingOp::IsComplete { pick }),
        1 => Just(RingOp::SyncAll),
    ]
}

// ============================================================================
// Proptest entry points
// ============================================================================

proptest! {
    #![proptest_config(proptest_cfg(96, 4))]

    #[test]
    fn prop_tensor_slice_chained_ops_match_dense_oracle(
        dtype in arb_dtype(),
        shape in prop::collection::vec(1usize..=4, 1..=4),
        base_offset in 0usize..64,
        ops in prop::collection::vec(arb_slice_op(), 1..=10),
    ) {
        let eb = dtype.elem_bytes();
        let numel: usize = shape.iter().product();
        let nbytes = numel * eb;
        let file_buf: Vec<u8> = (0..base_offset + nbytes + 16)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
            .collect();

        let fp = Arc::new(FileFingerprint {
            path: std::path::PathBuf::from("single.safetensors"),
            len: file_buf.len() as u64,
            modified_ns: 0,
            identity_hi: 1,
            identity_lo: 0,
        });
        let mut cur_slice = TensorSlice {
            segments: Arc::from([FileSegment {
                fp,
                layout: SliceLayout::Contiguous {
                    offset: base_offset as u64,
                },
                nbytes: nbytes as u64,
            }]),
            nbytes: nbytes as u64,
            dtype,
            shape: shape.clone(),
        };
        let mut cur_data = file_buf[base_offset..base_offset + nbytes].to_vec();
        let file_bufs = [file_buf];
        let mut cur_shape = shape;

        for op in &ops {
            apply_slice_op(&mut cur_slice, &mut cur_data, &mut cur_shape, op)?;
            let expected_nbytes = cur_shape.iter().product::<usize>() * eb;
            prop_assert_eq!(&cur_slice.shape, &cur_shape);
            prop_assert_eq!(cur_slice.nbytes as usize, expected_nbytes);
            prop_assert_eq!(cur_data.len(), expected_nbytes);
            let actual = materialize_slice(&file_bufs, &cur_slice);
            prop_assert_eq!(actual.as_slice(), cur_data.as_slice());
        }
    }

    #[test]
    fn prop_multi_segment_cat_chained_ops_match_dense_oracle(
        dtype in arb_dtype(),
        tail in prop::collection::vec(1usize..=4, 0..=3),
        dim0_parts in prop::collection::vec(1usize..=4, 2..=3),
        ops in prop::collection::vec(arb_slice_op(), 1..=10),
    ) {
        let eb = dtype.elem_bytes();
        let tail_elems: usize = tail.iter().product();
        let mut file_bufs = Vec::with_capacity(dim0_parts.len());
        let mut part_slices = Vec::with_capacity(dim0_parts.len());
        let mut cur_data = Vec::new();
        for (i, &r) in dim0_parts.iter().enumerate() {
            let base = (i * 11) % 24;
            let nb = r * tail_elems * eb;
            let buf: Vec<u8> = (0..base + nb + 8)
                .map(|j| ((j.wrapping_mul(29 + i * 7) ^ (j >> 2) ^ i) & 0xff) as u8)
                .collect();
            cur_data.extend_from_slice(&buf[base..base + nb]);
            let fp = Arc::new(FileFingerprint {
                path: std::path::PathBuf::from(format!("shard_{i}.safetensors")),
                len: buf.len() as u64,
                modified_ns: i as i128,
                identity_hi: 1,
                identity_lo: i as u64,
            });
            let mut sh = Vec::with_capacity(1 + tail.len());
            sh.push(r);
            sh.extend_from_slice(&tail);
            part_slices.push(TensorSlice {
                segments: Arc::from([FileSegment {
                    fp,
                    layout: SliceLayout::Contiguous { offset: base as u64 },
                    nbytes: nb as u64,
                }]),
                nbytes: nb as u64,
                dtype,
                shape: sh,
            });
            file_bufs.push(buf);
        }
        let cat_inputs: Vec<&TensorSlice> = part_slices.iter().collect();
        let mut cur_slice = TensorSlice::cat(&cat_inputs, 0).unwrap();
        let mut cur_shape = cur_slice.shape.clone();

        for op in &ops {
            apply_slice_op(&mut cur_slice, &mut cur_data, &mut cur_shape, op)?;
            let expected_nbytes = cur_shape.iter().product::<usize>() * eb;
            prop_assert_eq!(&cur_slice.shape, &cur_shape);
            prop_assert_eq!(cur_slice.nbytes as usize, expected_nbytes);
            prop_assert_eq!(cur_data.len(), expected_nbytes);
            let actual = materialize_slice(&file_bufs, &cur_slice);
            prop_assert_eq!(actual.as_slice(), cur_data.as_slice());
        }
    }

    #[test]
    fn prop_s3_fifo_row_cache_preserves_bytes_and_capacity(
        row_bytes in 1usize..=48,
        max_bytes in prop_oneof![Just(0usize), 1usize..=256, 257usize..=4096],
        key_space in 1u64..=32,
        ops in prop::collection::vec(
            prop_oneof![
                3 => (0u64..64).prop_map(RowCacheOp::Get),
                2 => (0u64..64, prop_oneof![3 => Just(false), 1 => Just(true)]).prop_map(
                    |(key, verify_immediate)| RowCacheOp::Insert {
                        key,
                        verify_immediate,
                    },
                ),
            ],
            1..=140,
        ),
    ) {
        let mut cache =
            S3FifoRowCache::try_new(row_bytes, max_bytes, key_space as usize).expect("try_new");
        let cap = cache.stats().capacity_rows;
        prop_assert_eq!(cache.is_enabled(), cap > 0);
        let mut prev_evictions = 0u64;
        let mut prev_lookups = 0u64;
        let mut dst = vec![0u8; row_bytes];

        for op in ops {
            match op {
                RowCacheOp::Get(raw) => {
                    let key = raw % key_space;
                    let hit = cache.get_copy(key, &mut dst);
                    if !cache.is_enabled() {
                        prop_assert!(!hit);
                    } else {
                        prev_lookups += 1;
                        if hit {
                            prop_assert_eq!(&dst, &row_payload(key, row_bytes));
                        }
                    }
                }
                RowCacheOp::Insert {
                    key: raw,
                    verify_immediate,
                } => {
                    let key = raw % key_space;
                    let before = cache.stats();
                    let expected = row_payload(key, row_bytes);
                    cache.insert(key, &expected);
                    let after = cache.stats();
                    if cache.is_enabled() {
                        prop_assert!(after.cached_rows >= before.cached_rows);
                        // Leave most inserts at freq=0 so Small cold-eviction is exercised,
                        // while occasionally verifying immediate readback and Small->Main promotion.
                        if verify_immediate {
                            let hit = cache.get_copy(key, &mut dst);
                            prev_lookups += 1;
                            prop_assert!(hit);
                            prop_assert_eq!(&dst, &expected);
                        }
                    }
                }
            }
            let st = cache.stats();
            prop_assert_eq!(st.capacity_rows, cap);
            prop_assert!(st.cached_rows <= st.capacity_rows);
            prop_assert!(st.evictions >= prev_evictions);
            prev_evictions = st.evictions;
            prop_assert_eq!(st.hits + st.misses, prev_lookups);
        }
    }

    #[test]
    fn prop_host_store_stateful_transfers_budgets_and_teardown(
        max_pinned in prop_oneof![Just(0usize), Just(4096), Just(8192), Just(16384)],
        max_pageable in prop_oneof![Just(0usize), Just(4096), Just(8192), Just(16384)],
        slab_bytes in prop_oneof![Just(4096usize), Just(8192)],
        bounce_slots in 1usize..=3,
        bounce_slot_bytes in prop_oneof![Just(4096usize), Just(8192)],
        auto_ready in any::<bool>(),
        sizes in prop::collection::vec(
            prop_oneof![Just(0usize), 1usize..=256, 257usize..=5000, Just(9000usize)],
            1..=8,
        ),
        ops in prop::collection::vec(arb_host_op(), 1..=32),
    ) {
        let fake = Arc::new(FakeGpuRuntime::new());
        fake.set_auto_ready(auto_ready);
        let rt: Arc<dyn GpuRuntime> = fake.clone();
        let ring = Arc::new(TicketRing::new(rt.clone(), 8).expect("TicketRing"));
        let store = HostStore::new(
            rt,
            HostStoreConfig {
                max_pinned_bytes: max_pinned,
                max_pageable_bytes: max_pageable,
                slab_bytes,
                bounce_slots,
                bounce_slot_bytes,
                direct_io: false,
            },
        )
        .expect("HostStore");

        let mut payloads: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(i, &len)| weight_bytes(i, len, 0))
            .collect();
        let mut ids: Vec<WeightId> = payloads
            .iter()
            .map(|buf| store.register_weight(WeightBacking::Memory(Arc::new(buf.clone()))))
            .collect();

        for op in &ops {
            run_host_op(&store, &ring, &mut ids, &mut payloads, op)?;
        }

        // Quiesce and clear_idle: every cached entry & slab must reclaim cleanly,
        // and subsequent reads must still return exact payloads from backing storage.
        ring.sync_all().expect("sync_all");
        store.clear_idle().expect("clear_idle");
        let st = store.stats();
        prop_assert_eq!(st.pinned_entries, 0);
        prop_assert_eq!(st.pageable_entries, 0);
        prop_assert_eq!(st.pinned_used_bytes, 0);
        prop_assert_eq!(st.pinned_reserved_bytes, 0);
        prop_assert_eq!(st.pageable_used_bytes, 0);
        prop_assert_eq!(st.pageable_reserved_bytes, 0);
        prop_assert_eq!(st.bounce_bytes, 0);

        for (id, expected) in ids.iter().zip(&payloads) {
            let got = store.read_cpu_bytes(*id).expect("read_cpu_bytes");
            prop_assert_eq!(got.as_slice(), expected.as_slice());
        }
        drop(store);
        drop(ring);
        let rt_stats = fake.stats();
        prop_assert_eq!(rt_stats.registered_regions, 0);
        prop_assert_eq!(rt_stats.events_created, rt_stats.events_destroyed);
    }

    #[test]
    fn prop_ticket_ring_monotonic_completion_and_wraparound(
        capacity in 1usize..=8,
        auto_ready in any::<bool>(),
        ops in prop::collection::vec(arb_ring_op(), 1..=64),
    ) {
        let fake = Arc::new(FakeGpuRuntime::new());
        fake.set_auto_ready(auto_ready);
        let rt: Arc<dyn GpuRuntime> = fake.clone();
        let ring = TicketRing::new(rt, capacity).expect("TicketRing");

        // Ticket 0 is always complete.
        prop_assert!(ring.is_complete(0).expect("is_complete(0)"));

        let mut stamped: Vec<u64> = Vec::new();
        let mut known_complete: HashMap<u64, bool> = HashMap::new();
        let mut expected_next = 1u64;

        for op in ops {
            match op {
                RingOp::Stamp { stream } => {
                    let ticket = ring.stamp(StreamHandle(stream)).expect("stamp");
                    prop_assert_eq!(ticket, expected_next);
                    expected_next += 1;
                    // Wrapping around `capacity` drains the displaced slot's older ticket.
                    if ticket > capacity as u64 {
                        known_complete.insert(ticket - capacity as u64, true);
                    }
                    stamped.push(ticket);
                    known_complete.insert(ticket, false);
                }
                RingOp::Wait { stream, pick } => {
                    if !stamped.is_empty() {
                        let ticket = stamped[pick % stamped.len()];
                        ring.wait_on_stream(StreamHandle(stream), ticket)
                            .expect("wait_on_stream");
                    }
                }
                RingOp::SyncHost { pick } => {
                    if !stamped.is_empty() {
                        let ticket = stamped[pick % stamped.len()];
                        ring.sync_host(ticket).expect("sync_host");
                        prop_assert!(ring.is_complete(ticket).expect("is_complete after sync"));
                        known_complete.insert(ticket, true);
                    }
                }
                RingOp::IsComplete { pick } => {
                    if !stamped.is_empty() {
                        let ticket = stamped[pick % stamped.len()];
                        let done = ring.is_complete(ticket).expect("is_complete");
                        let oracle = *known_complete.get(&ticket).unwrap_or(&false);
                        if !auto_ready {
                            // Under deferred completion, watermark must never falsely complete
                            // an older pending ticket when newer tickets finish out of order.
                            prop_assert_eq!(
                                done,
                                oracle,
                                "ticket {} completion drifted from exact oracle",
                                ticket
                            );
                        } else if oracle {
                            prop_assert!(done, "completed ticket {ticket} regressed to incomplete");
                        }
                        if done {
                            known_complete.insert(ticket, true);
                        }
                    }
                }
                RingOp::SyncAll => {
                    ring.sync_all().expect("sync_all");
                    for &t in &stamped {
                        prop_assert!(ring.is_complete(t).expect("is_complete after sync_all"));
                        known_complete.insert(t, true);
                    }
                }
            }
        }

        // Verify monotonicity for every ticket ever marked complete, then sync_all & drop.
        for (&ticket, &was_done) in &known_complete {
            if was_done {
                prop_assert!(ring.is_complete(ticket).expect("final monotonicity check"));
            }
        }
        ring.sync_all().expect("final sync_all");
        for &ticket in &stamped {
            prop_assert!(ring.is_complete(ticket).expect("all complete after final sync_all"));
        }
        drop(ring);
        let rt_stats = fake.stats();
        prop_assert_eq!(rt_stats.events_created, rt_stats.events_destroyed);
    }
}
