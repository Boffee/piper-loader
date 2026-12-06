//! Qwen4-35B-scale `SlabPool::load()` benchmark (40 MoE layers × 256 experts =
//! 10,240 variable-row Trellis-style experts, 8 fields/expert = 81,920 `FileSlice`s
//! across 40 shard files) using `FakeGpuRuntime`.
//!
//! Run with:
//!   cargo run --release -p piper-loader-core --example bench_slab_load -- [payload_kb]

use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

use piper_loader_core::{
    FakeGpuRuntime, FileFingerprint, HostStore, HostStoreConfig, MappedHostBuffer, PackedField,
    PackedFieldSource, SlabLoadArgs, SlabPool, SliceLayout, StreamHandle, TicketRing,
    WeightBacking,
};

const NUM_LAYERS: usize = 40;
const EXPERTS_PER_LAYER: usize = 256;
const TOTAL_EXPERTS: usize = NUM_LAYERS * EXPERTS_PER_LAYER; // 10,240
const META_STRIDE: usize = 320; // 5 × 64B metadata fields (scales + row_offsets)

fn main() {
    let payload_kb: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let payload_sizes = [
        (payload_kb * 1024 * 3 / 4).max(256) & !3,
        (payload_kb * 1024).max(384) & !3,
        (payload_kb * 1024 * 5 / 4).max(512) & !3,
    ];

    let dir = tempfile::tempdir().expect("tempdir");
    let t_setup = Instant::now();
    let mut fps = Vec::with_capacity(NUM_LAYERS);
    let mut total_file_bytes = 0usize;

    for l in 0..NUM_LAYERS {
        let path = dir
            .path()
            .join(format!("model-{:05}-of-{:05}.bin", l + 1, NUM_LAYERS));
        let mut blob = Vec::new();
        for e in 0..EXPERTS_PER_LAYER {
            let tag = ((l * EXPERTS_PER_LAYER + e) & 0xFF) as u8;
            // 5 fixed metadata fields (32B each) + 3 variable payload fields.
            blob.extend(std::iter::repeat_n(tag, 5 * 32));
            let plen = payload_sizes[(l + e) % payload_sizes.len()];
            blob.extend(std::iter::repeat_n(tag ^ 0x5A, plen));
        }
        total_file_bytes += blob.len();
        std::fs::File::create(&path)
            .expect("create shard")
            .write_all(&blob)
            .expect("write shard");
        fps.push(Arc::new(
            FileFingerprint::from_path(&path).expect("fingerprint"),
        ));
    }

    let gpu = Arc::new(FakeGpuRuntime::new());
    let store = Arc::new(
        HostStore::new(
            gpu.clone(),
            HostStoreConfig {
                max_pinned_bytes: 64 * 1024 * 1024,
                max_private_bytes: 0,
                slab_bytes: 32 * 1024 * 1024,
                bounce_slots: 4,
                bounce_slot_bytes: 4 * 1024 * 1024,
                enable_direct_io: true,
            },
        )
        .expect("HostStore"),
    );
    let ring = Arc::new(TicketRing::new(gpu.clone(), 256).expect("TicketRing"));
    let pool = SlabPool::new_with_offsets(store.clone(), ring, META_STRIDE, 3).expect("SlabPool");

    for (l, fp) in fps.iter().enumerate() {
        let mut cursor = 0u64;
        let mut m_wids = Vec::with_capacity(EXPERTS_PER_LAYER);
        let mut p_wids = Vec::with_capacity(EXPERTS_PER_LAYER);
        let mut subs = Vec::with_capacity(EXPERTS_PER_LAYER);

        for e in 0..EXPERTS_PER_LAYER {
            let mut m_fields = Vec::with_capacity(5);
            for f in 0..5usize {
                m_fields.push(PackedField {
                    record_offset: f * 64,
                    nbytes: 32,
                    source: PackedFieldSource::File {
                        fp: Arc::clone(fp),
                        layout: SliceLayout::Contiguous { offset: cursor },
                        nbytes: 32,
                    },
                });
                cursor += 32;
            }
            m_wids.push(store.register_weight(WeightBacking::PackedRecord {
                record_stride: META_STRIDE,
                fields: m_fields,
            }));

            let plen = payload_sizes[(l + e) % payload_sizes.len()];
            let s0 = (plen / 3) & !3;
            let s1 = (plen / 3) & !3;
            let s2 = plen - s0 - s1;
            let sub = [0usize, s0, s0 + s1];
            let mut p_fields = Vec::with_capacity(3);
            for (&sub_off, slen) in sub.iter().zip([s0, s1, s2]) {
                p_fields.push(PackedField {
                    record_offset: sub_off,
                    nbytes: slen,
                    source: PackedFieldSource::File {
                        fp: Arc::clone(fp),
                        layout: SliceLayout::Contiguous { offset: cursor },
                        nbytes: slen,
                    },
                });
                cursor += slen as u64;
            }
            p_wids.push(store.register_weight(WeightBacking::PackedRecord {
                record_stride: plen,
                fields: p_fields,
            }));
            subs.push(sub.to_vec());
        }
        pool.register_group_split(l as u32, m_wids, Some(p_wids), Some(subs))
            .expect("register_group_split");
    }

    let total_mb = total_file_bytes as f64 / (1024.0 * 1024.0);
    println!(
        "Setup: {NUM_LAYERS} shards × {EXPERTS_PER_LAYER} experts = {TOTAL_EXPERTS} experts \
         ({} FileSlices, {total_mb:.1} MiB) in {:.1} ms",
        TOTAL_EXPERTS * 8,
        t_setup.elapsed().as_secs_f64() * 1e3,
    );

    let comp = StreamHandle(1);
    let copy = StreamHandle(2);

    for (label, max_slots) in [
        ("AllVram", None),
        ("Hybrid50", Some(TOTAL_EXPERTS / 2)),
        ("ZeroVram", Some(0)),
    ] {
        for run in ["load", "reload"] {
            let plan = pool.plan(max_slots, None, 0).expect("plan");
            let mut v_meta = vec![0u8; plan.vram_slots * META_STRIDE];
            let mut v_pay = vec![0u8; plan.vram_payload_bytes];
            let mut vmap = vec![-1i32; TOTAL_EXPERTS];
            let mut hmap = vec![-1i32; TOTAL_EXPERTS];
            let mut hcnt = vec![0i32; TOTAL_EXPERTS];
            let mut voff = vec![0i64; 3 * plan.vram_slots];
            let mut hoff = vec![0i64; 3 * plan.host_slots];
            let host_slab = (plan.host_slots > 0).then(|| {
                Arc::new(
                    MappedHostBuffer::alloc(gpu.clone(), plan.total_mapped_host_bytes)
                        .expect("MappedHostBuffer"),
                )
            });

            let st_before = gpu.stats();
            let t0 = Instant::now();
            pool.load(SlabLoadArgs {
                plan_id: plan.plan_id,
                slab_ptr: if plan.vram_slots > 0 {
                    v_meta.as_mut_ptr() as usize
                } else {
                    0
                },
                scratch_ptr: 0,
                host_slab: host_slab.clone(),
                gpu_vram_maps_ptr: if plan.vram_slots > 0 {
                    vmap.as_mut_ptr() as usize
                } else {
                    0
                },
                gpu_host_maps_ptr: if plan.host_slots > 0 {
                    hmap.as_mut_ptr() as usize
                } else {
                    0
                },
                gpu_hit_counts_ptr: if plan.is_hybrid {
                    hcnt.as_mut_ptr() as usize
                } else {
                    0
                },
                copy_stream: copy,
                vram_payload_ptr: if plan.vram_payload_bytes > 0 {
                    v_pay.as_mut_ptr() as usize
                } else {
                    0
                },
                scratch_payload_ptr: 0,
                gpu_vram_offsets_ptr: if plan.vram_slots > 0 {
                    voff.as_mut_ptr() as usize
                } else {
                    0
                },
                gpu_host_offsets_ptr: if plan.host_slots > 0 {
                    hoff.as_mut_ptr() as usize
                } else {
                    0
                },
                gpu_scratch_offsets_ptr: 0,
            })
            .expect("load");
            let dt = t0.elapsed();
            let st_after = gpu.stats();

            // Spot-check first, middle, and last experts across VRAM and mapped host.
            for flat in [0usize, TOTAL_EXPERTS / 2, TOTAL_EXPERTS - 1] {
                let tag = (flat & 0xFF) as u8;
                if vmap[flat] >= 0 {
                    let sid = vmap[flat] as usize;
                    assert_eq!(v_meta[sid * META_STRIDE], tag);
                    assert_eq!(v_pay[voff[sid] as usize], tag ^ 0x5A);
                } else {
                    let hsid = hmap[flat] as usize;
                    let hb = host_slab.as_ref().unwrap();
                    let m0 = unsafe { *((hb.host_ptr() + hsid * META_STRIDE) as *const u8) };
                    let p0 = unsafe {
                        *((hb.host_ptr() + plan.host_payload_offset + hoff[hsid] as usize)
                            as *const u8)
                    };
                    assert_eq!(m0, tag);
                    assert_eq!(p0, tag ^ 0x5A);
                }
            }

            let gbps = (total_file_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / dt.as_secs_f64();
            println!(
                "{label:8} {run:6}: {:7.2} ms ({gbps:5.2} GiB/s) | h2d_calls={:4} | tickets={:4}",
                dt.as_secs_f64() * 1e3,
                st_after.h2d_calls - st_before.h2d_calls,
                st_after.events_recorded - st_before.events_recorded,
            );

            pool.unload(&[comp, copy]).expect("unload");
            drop(host_slab);
            assert_eq!(gpu.stats().live_mapped_allocs, 0);
        }
    }
}
