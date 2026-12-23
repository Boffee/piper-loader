//! Stateful property tests for Tier-1 `piper-loader-core` public state machines:
//! - `FileTensor` / `SliceLayout` chained `narrow`, `split`, `reshape`, and `gather`
//! - `HostStore` pinned/pageable eviction, promotion, mutable non-discardable state, budget resizing, `clear_idle`, and `unregister`

use std::sync::Arc;

use piper_loader_core::{
    DType, EntryBacking, EntryId, FakeGpuRuntime, FileFingerprint, FileSegment, FileTensor,
    GpuRuntime, HostStateMap, HostStore, HostStoreConfig, LoaderError, SliceLayout, StreamHandle,
};
use proptest::prelude::*;

fn proptest_cfg(normal_cases: u32, miri_cases: u32) -> ProptestConfig {
    let cases = if cfg!(miri) {
        miri_cases
    } else {
        std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(normal_cases)
    };
    ProptestConfig {
        cases,
        // Keep CI and Miri isolation free of on-disk regression files.
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

// ============================================================================
// 1. FileTensor / SliceLayout chained slicing & reshape oracle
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

fn materialize_slice(file_bufs: &[Vec<u8>], slice: &FileTensor) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.nbytes as usize);
    for seg in slice.segments.iter() {
        let fidx = seg.fingerprint.identity_low as usize;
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
    cur_slice: &mut FileTensor,
    cur_data: &mut Vec<u8>,
    cur_shape: &mut Vec<usize>,
    op: &SliceOp,
) -> Result<(), TestCaseError> {
    let eb = cur_slice.dtype.element_bytes();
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
            match cur_slice.slice_gather_elements(&offs, &lens, vec![out_elems]) {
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
// 2. HostStore stateful pinned/pageable/bounce/budget oracle
// ============================================================================

#[derive(Debug, Clone)]
enum HostOp {
    TransferSingle {
        idx: usize,
        device_id: Option<i32>,
        stream: usize,
        sync_now: bool,
    },
    TransferBatch {
        indices: Vec<usize>,
        device_id: Option<i32>,
        stream: usize,
        sync_now: bool,
    },
    TransferRegion {
        indices: Vec<usize>,
        device_id: Option<i32>,
        stream: usize,
        sync_now: bool,
    },
    ReadCpu {
        idx: usize,
    },
    CoolWeights {
        indices: Vec<usize>,
    },
    ReservePinned {
        indices: Vec<usize>,
    },
    SetBudgets {
        max_pinned: usize,
        max_pageable: usize,
    },
    ClearIdle,
    SyncPending,
    UnregisterAndReregister {
        idx: usize,
        salt: u8,
    },
    InsertState {
        len: usize,
        salt: u8,
        cooled: bool,
    },
    OverwriteState {
        slot: usize,
        salt: u8,
        cooled: bool,
    },
    DeleteState {
        slot: usize,
    },
    CoolState,
}

fn arb_host_device() -> impl Strategy<Value = Option<i32>> {
    prop_oneof![Just(None), Just(Some(0)), Just(Some(1))]
}

fn arb_host_op() -> impl Strategy<Value = HostOp> {
    prop_oneof![
        6 => (0usize..12, arb_host_device(), 1usize..=3, any::<bool>()).prop_map(
            |(idx, device_id, stream, sync_now)| HostOp::TransferSingle {
                idx,
                device_id,
                stream,
                sync_now,
            },
        ),
        3 => (
            prop::collection::vec(0usize..12, 0..=4),
            arb_host_device(),
            1usize..=3,
            any::<bool>(),
        )
            .prop_map(|(indices, device_id, stream, sync_now)| {
                HostOp::TransferBatch {
                    indices,
                    device_id,
                    stream,
                    sync_now,
                }
            }),
        3 => (
            prop::collection::vec(0usize..12, 0..=5),
            arb_host_device(),
            1usize..=3,
            any::<bool>(),
        )
            .prop_map(|(indices, device_id, stream, sync_now)| {
                HostOp::TransferRegion {
                    indices,
                    device_id,
                    stream,
                    sync_now,
                }
            }),
        2 => (0usize..12).prop_map(|idx| HostOp::ReadCpu { idx }),
        2 => prop::collection::vec(0usize..12, 0..=4)
            .prop_map(|indices| HostOp::CoolWeights { indices }),
        1 => prop::collection::vec(0usize..12, 0..=6)
            .prop_map(|indices| HostOp::ReservePinned { indices }),
        2 => (
            prop_oneof![Just(0usize), Just(4096), Just(8192), Just(16384)],
            prop_oneof![Just(0usize), Just(4096), Just(8192), Just(16384)],
        )
            .prop_map(|(max_pinned, max_pageable)| HostOp::SetBudgets {
                max_pinned,
                max_pageable,
            }),
        2 => Just(HostOp::ClearIdle),
        2 => Just(HostOp::SyncPending),
        2 => (0usize..12, any::<u8>())
            .prop_map(|(idx, salt)| HostOp::UnregisterAndReregister { idx, salt }),
        2 => (
            prop_oneof![Just(64usize), Just(4096usize)],
            any::<u8>(),
            any::<bool>(),
        )
            .prop_map(|(len, salt, cooled)| HostOp::InsertState { len, salt, cooled }),
        2 => (0usize..8, any::<u8>(), any::<bool>())
            .prop_map(|(slot, salt, cooled)| HostOp::OverwriteState { slot, salt, cooled }),
        2 => (0usize..8).prop_map(|slot| HostOp::DeleteState { slot }),
        1 => Just(HostOp::CoolState),
    ]
}

fn weight_bytes(seed: usize, len: usize, salt: u8) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    let mut out = vec![0u8; len];
    let block = len.min(64);
    for (i, byte) in out[..block].iter_mut().enumerate() {
        *byte = ((i.wrapping_mul(17) ^ seed.wrapping_mul(31)) as u8).wrapping_add(salt);
    }
    let mut filled = block;
    while filled < len {
        let copy_len = filled.min(len - filled);
        out.copy_within(0..copy_len, filled);
        filled += copy_len;
    }
    // Stamp each 4 KiB page boundary and the final byte so page shifts or truncations fail.
    let mut page = 4096usize;
    while page < len {
        out[page] ^= ((page >> 12) as u8).wrapping_mul(29).wrapping_add(1);
        page += 4096;
    }
    out[len - 1] ^= (len as u8).wrapping_mul(13).wrapping_add(7);
    out
}

fn read_weight_cpu(store: &HostStore, id: EntryId, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    store
        .read_cpu_region(&mut out, &[(id, 0)])
        .expect("read_cpu_region");
    out
}

fn assert_host_stats_invariants(
    store: &HostStore,
    live_state: &[(HostStateMap, Vec<u8>)],
) -> Result<(), TestCaseError> {
    let st = store.stats();
    prop_assert!(st.pinned_used_bytes <= st.pinned_reserved_bytes);
    prop_assert!(st.pageable_used_bytes <= st.pageable_reserved_bytes);
    prop_assert!(st.state_used_bytes <= st.pinned_used_bytes + st.pageable_used_bytes);
    prop_assert_eq!(st.num_state_entries, live_state.len());
    if st.num_pinned_entries == 0 {
        prop_assert_eq!(st.pinned_used_bytes, 0);
    }
    if st.num_pageable_entries == 0 {
        prop_assert_eq!(st.pageable_used_bytes, 0);
    }
    if st.num_state_entries == 0 {
        prop_assert_eq!(st.state_used_bytes, 0);
    }
    // Every live state entry must ALWAYS remain intact and bit-exact!
    for (state_map, expected) in live_state {
        prop_assert_eq!(state_map.ram_bytes(), expected.len());
        let mut buf = vec![0u8; expected.len()];
        prop_assert!(
            state_map
                .read_bytes_into(0, &mut buf)
                .expect("live state must never be dropped")
        );
        prop_assert_eq!(buf.as_slice(), expected.as_slice());
    }
    Ok(())
}

fn record_or_sync_ticket(
    store: &HostStore,
    pending_tickets: &mut Vec<(Option<i32>, u64)>,
    device_id: Option<i32>,
    ticket: u64,
    sync_now: bool,
) {
    if ticket == 0 {
        return;
    }
    if sync_now {
        store
            .synchronize_ticket(ticket, device_id)
            .expect("synchronize_ticket");
    } else {
        pending_tickets.push((device_id, ticket));
    }
}

fn run_host_op(
    store: &Arc<HostStore>,
    ids: &mut [EntryId],
    payloads: &mut [Vec<u8>],
    live_state: &mut Vec<(HostStateMap, Vec<u8>)>,
    pending_tickets: &mut Vec<(Option<i32>, u64)>,
    op: &HostOp,
) -> Result<(), TestCaseError> {
    let n = ids.len();
    match op {
        HostOp::TransferSingle {
            idx,
            device_id,
            stream,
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
            // short-circuits before dereferencing); `FakeGpuRuntime` completes the memcpy
            // synchronously before returning, so leaving `ticket` unsynced when
            // `sync_now == false` safely exercises in-flight lease retention.
            let ticket = unsafe {
                store.transfer_batch_to_gpu(
                    &[ids[i]],
                    &[dst_ptr],
                    StreamHandle(*stream),
                    *device_id,
                )
            }
            .expect("transfer_batch_to_gpu (single)");
            record_or_sync_ticket(store, pending_tickets, *device_id, ticket, *sync_now);
            prop_assert_eq!(dst.as_slice(), expected.as_slice());
        }
        HostOp::TransferBatch {
            indices,
            device_id,
            stream,
            sync_now,
        } => {
            let chosen: Vec<usize> = indices.iter().map(|&idx| idx % n).collect();
            let batch_ids: Vec<EntryId> = chosen.iter().map(|&i| ids[i]).collect();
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
                store.transfer_batch_to_gpu(&batch_ids, &ptrs, StreamHandle(*stream), *device_id)
            }
            .expect("transfer_batch_to_gpu");
            record_or_sync_ticket(store, pending_tickets, *device_id, ticket, *sync_now);
            for (dst, &i) in dsts.iter().zip(&chosen) {
                prop_assert_eq!(dst.as_slice(), payloads[i].as_slice());
            }
        }
        HostOp::TransferRegion {
            indices,
            device_id,
            stream,
            sync_now,
        } => {
            let chosen: Vec<usize> = indices.iter().map(|&idx| idx % n).collect();
            let mut targets: Vec<(EntryId, usize)> = Vec::with_capacity(chosen.len());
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
                    *device_id,
                )
            }
            .expect("transfer_region_to_gpu");
            record_or_sync_ticket(store, pending_tickets, *device_id, ticket, *sync_now);
            for (&(start, len), &i) in ranges.iter().zip(&chosen) {
                prop_assert_eq!(&region[start..start + len], payloads[i].as_slice());
            }
        }
        HostOp::ReadCpu { idx } => {
            let i = idx % n;
            let got = read_weight_cpu(store, ids[i], payloads[i].len());
            prop_assert_eq!(got.as_slice(), payloads[i].as_slice());
        }
        HostOp::CoolWeights { indices } => {
            let cool_ids: Vec<EntryId> = indices.iter().map(|&idx| ids[idx % n]).collect();
            store.cool_entries(&cool_ids);
        }
        HostOp::ReservePinned { indices } => {
            let reserve_ids: Vec<EntryId> = indices.iter().map(|&idx| ids[idx % n]).collect();
            store.reserve_pinned_for(&reserve_ids);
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
        HostOp::SyncPending => {
            for (dev, ticket) in pending_tickets.drain(..) {
                store
                    .synchronize_ticket(ticket, dev)
                    .expect("synchronize_ticket");
            }
        }
        HostOp::UnregisterAndReregister { idx, salt } => {
            let i = idx % n;
            store.unregister_entry(ids[i]).expect("unregister_entry");
            let fresh = weight_bytes(i, payloads[i].len(), *salt);
            ids[i] = store
                .register_entry(EntryBacking::Memory(Arc::new(fresh.clone())))
                .expect("register_entry");
            payloads[i] = fresh;
        }
        HostOp::InsertState { len, salt, cooled } if live_state.len() < 4 => {
            let data = weight_bytes(live_state.len() + 100, *len, *salt);
            let map = HostStateMap::new(Arc::clone(store), 1, *len).expect("HostStateMap");
            match map.put_bytes(0, &data, *cooled) {
                Ok(true) => live_state.push((map, data)),
                Ok(false) => prop_assert!(false, "fresh HostStateMap must insert new entry"),
                Err(LoaderError::Capacity(_)) => {}
                Err(other) => prop_assert!(false, "unexpected put_bytes error: {other}"),
            }
        }
        HostOp::InsertState { .. } => {}
        HostOp::OverwriteState { slot, salt, cooled } if !live_state.is_empty() => {
            let idx = slot % live_state.len();
            let (ref map, ref mut prev) = live_state[idx];
            let fresh = weight_bytes(idx + 200, prev.len(), *salt);
            prop_assert!(!map.put_bytes(0, &fresh, *cooled).expect("overwrite"));
            *prev = fresh;
        }
        HostOp::OverwriteState { .. } => {}
        HostOp::DeleteState { slot } if !live_state.is_empty() => {
            let (map, _) = live_state.swap_remove(slot % live_state.len());
            map.delete(&[0]);
        }
        HostOp::DeleteState { .. } => {}
        HostOp::CoolState => live_state.iter().for_each(|(m, _)| m.cool_all()),
    }
    assert_host_stats_invariants(store, live_state)
}

const HOST_PROP_MAX_ENTRIES: usize = if cfg!(miri) { 5 } else { 8 };
const HOST_PROP_MAX_OPS: usize = if cfg!(miri) { 16 } else { 32 };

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
        let eb = dtype.element_bytes();
        let numel: usize = shape.iter().product();
        let nbytes = numel * eb;
        let file_buf: Vec<u8> = (0..base_offset + nbytes + 16)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
            .collect();

        let fp = Arc::new(FileFingerprint {
            path: std::path::PathBuf::from("single.safetensors"),
            size_bytes: file_buf.len() as u64,
            modified_nanoseconds: 0,
            identity_high: 1,
            identity_low: 0,
        });
        let mut cur_slice = FileTensor {
            segments: Arc::from([FileSegment {
                fingerprint: fp,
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
        let eb = dtype.element_bytes();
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
                size_bytes: buf.len() as u64,
                modified_nanoseconds: i as i128,
                identity_high: 1,
                identity_low: i as u64,
            });
            let mut sh = Vec::with_capacity(1 + tail.len());
            sh.push(r);
            sh.extend_from_slice(&tail);
            part_slices.push(FileTensor {
                segments: Arc::from([FileSegment {
                    fingerprint: fp,
                    layout: SliceLayout::Contiguous { offset: base as u64 },
                    nbytes: nb as u64,
                }]),
                nbytes: nb as u64,
                dtype,
                shape: sh,
            });
            file_bufs.push(buf);
        }
        let cat_inputs: Vec<&FileTensor> = part_slices.iter().collect();
        let mut cur_slice = FileTensor::cat(&cat_inputs, 0).unwrap();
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
    fn prop_host_store_stateful_transfers_budgets_and_teardown(
        max_pinned in prop_oneof![Just(0usize), Just(4096), Just(8192), Just(16384)],
        max_pageable in prop_oneof![Just(0usize), Just(4096), Just(8192), Just(16384)],
        chunk_bytes in prop_oneof![Just(4096usize), Just(8192)],
        num_io_buffers in 1usize..=3,
        io_buffer_bytes in prop_oneof![Just(4096usize), Just(8192)],
        auto_ready in any::<bool>(),
        sizes in prop::collection::vec(
            prop_oneof![Just(0usize), 1usize..=256, 257usize..=5000, Just(9000usize)],
            1..=HOST_PROP_MAX_ENTRIES,
        ),
        ops in prop::collection::vec(arb_host_op(), 1..=HOST_PROP_MAX_OPS),
    ) {
        let fake = Arc::new(FakeGpuRuntime::new());
        fake.set_auto_ready(auto_ready);
        let rt: Arc<dyn GpuRuntime> = fake.clone();
        let store = Arc::new(
            HostStore::new(
                rt,
                HostStoreConfig {
                    max_pinned_bytes: max_pinned,
                    max_pageable_bytes: max_pageable,
                    chunk_bytes,
                    num_io_buffers,
                    io_buffer_bytes,
                    direct_io: false,
                },
            )
            .expect("HostStore"),
        );

        let mut payloads: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(i, &len)| weight_bytes(i, len, 0))
            .collect();
        let mut ids: Vec<EntryId> = payloads
            .iter()
            .map(|buf| {
                store
                    .register_entry(EntryBacking::Memory(Arc::new(buf.clone())))
                    .expect("register_entry")
            })
            .collect();
        let mut live_state: Vec<(HostStateMap, Vec<u8>)> = Vec::new();
        let mut pending_tickets: Vec<(Option<i32>, u64)> = Vec::new();

        for op in &ops {
            run_host_op(
                &store,
                &mut ids,
                &mut payloads,
                &mut live_state,
                &mut pending_tickets,
                op,
            )?;
        }

        // Quiesce every stamped ticket, drop live state maps, and clear_idle: every cached entry
        // and slab must reclaim cleanly, and subsequent reads must match backing storage.
        for (dev, ticket) in pending_tickets.drain(..) {
            store.synchronize_ticket(ticket, dev).expect("synchronize_ticket");
        }
        live_state.clear();
        store.clear_idle().expect("clear_idle");
        let st = store.stats();
        prop_assert_eq!(st.num_pinned_entries, 0);
        prop_assert_eq!(st.num_pageable_entries, 0);
        prop_assert_eq!(st.num_state_entries, 0);
        prop_assert_eq!(st.pinned_used_bytes, 0);
        prop_assert_eq!(st.pinned_reserved_bytes, 0);
        prop_assert_eq!(st.pageable_used_bytes, 0);
        prop_assert_eq!(st.pageable_reserved_bytes, 0);
        prop_assert_eq!(st.state_used_bytes, 0);
        prop_assert_eq!(st.io_buffer_reserved_bytes, 0);

        for (id, expected) in ids.iter().zip(&payloads) {
            let got = read_weight_cpu(&store, *id, expected.len());
            prop_assert_eq!(got.as_slice(), expected.as_slice());
        }
        drop(store);
        let rt_stats = fake.stats();
        prop_assert_eq!(rt_stats.registered_regions, 0);
        prop_assert_eq!(rt_stats.events_created, rt_stats.events_destroyed);
    }
}
