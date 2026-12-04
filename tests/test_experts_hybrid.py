"""Tests for ExpertPool hybrid exclusive VRAM + GPU-mapped pinned host mode, DLPack export, and promote()."""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch
from piper_kernels.ops import MoEWeights, moe_ffn, prepare_input

from piper_loader import (
    ExpertPool,
    GpuRuntime,
    HostStore,
    MoESlotLayout,
    SafetensorsIndex,
    SlotSchema,
    TicketRing,
)
from tests.test_experts_lifecycle import _make_varrow_trellis_moe, _slice_int8_moe
from tests.test_slicing_and_reshape import _write_safetensors


def _assert_exclusive_coverage(
    pool: ExpertPool,
    raw: dict[str, torch.Tensor],
    groups: tuple[str, ...],
    num_experts: int,
) -> None:
    """Verify every registered expert lives in exactly one of VRAM or mapped host with intact data."""
    seen_vram: set[int] = set()
    seen_host: set[int] = set()
    for g in groups:
        vmap = pool.vram_slot_maps.get(g)
        hmap = pool.host_slot_maps.get(g)
        for e in range(num_experts):
            vsid = -1 if vmap is None else int(vmap[e].item())
            hsid = -1 if hmap is None else int(hmap[e].item())
            assert (vsid >= 0) ^ (hsid >= 0), f"{g}[{e}] must be exclusively in VRAM or host: v={vsid}, h={hsid}"
            if vsid >= 0:
                assert pool.vram_views is not None and vsid not in seen_vram
                seen_vram.add(vsid)
                torch.testing.assert_close(pool.vram_views["w"][vsid], raw[f"{g}.e{e}"])
            else:
                assert pool.host_views is not None and hsid not in seen_host
                seen_host.add(hsid)
                torch.testing.assert_close(pool.host_views["w"][hsid], raw[f"{g}.e{e}"])
    assert len(seen_vram) == min(pool.max_slots, pool.total_registered_experts)
    expected_host = len(seen_host) + (1 if pool.max_slots > 0 and seen_host else 0)
    assert pool.host_slots == expected_host


def test_mapped_host_buffer_dlpack_lifetime_and_unconsumed_capsule() -> None:
    rt = GpuRuntime.fake()
    buf = rt.alloc_mapped_host(256)
    view = buf.as_dlpack(0)
    assert view.__dlpack_device__() == (1, 0)
    assert buf.lease_count == 0

    # Unconsumed DLPack capsule cleans up via its PyCapsule destructor (zero leak).
    cap = view.__dlpack__()
    assert buf.lease_count == 1
    del cap
    gc.collect()
    assert buf.lease_count == 0

    # Live PyTorch tensor shares zero-copy storage and blocks explicit close() and zero().
    t = torch.from_dlpack(view).view(4, 64)
    assert t.shape == (4, 64) and t.dtype == torch.uint8 and t.data_ptr() == buf.host_ptr
    assert buf.lease_count == 1
    with pytest.raises(RuntimeError, match="live leases"):
        buf.close()
    with pytest.raises(RuntimeError, match="live leases"):
        buf.zero()

    with pytest.raises(ValueError, match="zero-copy only"):
        _ = view.__dlpack__(copy=True)
    with pytest.raises(ValueError, match="device_id"):
        _ = buf.as_dlpack(-1)

    del t
    gc.collect()
    assert buf.lease_count == 0
    buf.close()
    assert buf.is_closed and rt.fake_stats()["live_mapped_allocs"] == 0


def test_expert_pool_hybrid_zero_vram_mode_and_guards(tmp_path: Path) -> None:
    torch.manual_seed(23)
    schema = SlotSchema({"w": (torch.float32, (8,))})
    raw = {f"L0.e{e}": torch.randn(8, dtype=torch.float32) for e in range(4)}
    ckpt = tmp_path / "zero_vram.safetensors"
    _write_safetensors(ckpt, raw)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=1 << 20, max_private_bytes=0)
    pool = ExpertPool(host, schema, device="cpu", tickets=TicketRing(rt))
    with pytest.raises(ValueError, match="registered group"):
        pool.load(max_slots=2)

    pool.register_group("L0", [{"w": idx[f"L0.e{e}"]} for e in range(4)])
    with pytest.raises(ValueError, match="cannot fit"):
        pool.load(vram_budget=pool.slot_map_bytes - 1)

    # Pure 0-VRAM mapped-host mode (max_slots=0) needs no spare slot, no VRAM slab, and no hit_counts!
    assert pool.load(max_slots=0, scratch_slots=2) == 0
    assert pool.is_loaded and not pool.is_all_vram and pool.max_slots == 0 and pool.host_slots == 4
    assert pool.vram_views is None and pool.vram_slab is None and not pool.vram_slot_maps and not pool.hit_counts
    with pool.views() as h0:
        assert h0.vram_views is None and h0.host_views is not None and not h0.hit_counts
    _assert_exclusive_coverage(pool, raw, ("L0",), 4)
    assert pool.promote(max_promotions=2) == 0

    with pool.waves("L0", [0, 1, 2, 3]) as ws:
        seen = [eid for w in ws for eid in w.expert_ids]
        assert sorted(seen) == [0, 1, 2, 3]

    pool.unload()
    del h0
    gc.collect()
    assert not pool.is_loaded and pool.host_slots == 0
    assert rt.fake_stats()["live_mapped_allocs"] == 0


def test_expert_pool_hybrid_mapped_fallback_cpu_lifecycle_and_promote(tmp_path: Path) -> None:
    torch.manual_seed(19)
    schema = SlotSchema({"w": (torch.float32, (16,))})
    raw = {f"L{layer}.e{e}": torch.randn(16, dtype=torch.float32) for layer in range(2) for e in range(4)}
    ckpt = tmp_path / "hybrid.safetensors"
    _write_safetensors(ckpt, raw)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=1 << 20, max_private_bytes=0)
    pool = ExpertPool(host, schema, device="cpu", tickets=TicketRing(rt))
    for layer in range(2):
        pool.register_group(f"L{layer}", [{"w": idx[f"L{layer}.e{e}"]} for e in range(4)])

    stride, smap_b = pool.record_stride, pool.slot_map_bytes
    assert pool.slots_for_budget(3 * stride + 3 * smap_b) == 3

    # Load inside inference_mode: exclusive 3 VRAM + 6 host (5 cold + 1 spare), 0 Tier 2a dup!
    with torch.inference_mode():
        allocated = pool.load(vram_budget=5 * stride + 3 * smap_b, scratch_slots=2)
    assert allocated == 3 and pool.is_loaded and not pool.is_all_vram
    assert pool.max_slots == 3 and pool.host_slots == 6 and pool.scratch_slots == 2
    assert pool.mapped_host_bytes == 6 * stride and pool.vram_bytes == 5 * stride + 3 * smap_b
    assert host.stats.tier2a_entries == 0
    assert pool.vram_slab is not None and pool.vram_views is not None
    assert pool.host_slab is not None and pool.host_views is not None
    assert not any(
        t.is_inference()
        for t in (
            pool.vram_slab,
            pool.vram_views["w"],
            pool.host_slab,
            pool.host_views["w"],
            pool.vram_slot_maps["L0"],
            pool.host_slot_maps["L0"],
            pool.hit_counts["L0"],
        )
    )
    _assert_exclusive_coverage(pool, raw, ("L0", "L1"), 4)

    with pytest.raises(RuntimeError, match="is loaded"):
        pool.register_group("L2", [{"w": raw["L0.e0"]}])

    # Session locks out promote/unload; record skewed hits favoring L0[0,1] (VRAM) & L1[2,3] (host).
    with pool.views() as h:
        assert h.vram_views is not None and h.host_views is not None
        with pytest.raises(RuntimeError, match="cannot promote"):
            pool.promote(max_promotions=2)
        with pytest.raises(RuntimeError, match="cannot unload"):
            pool.unload()
        h.hit_counts["L0"].scatter_add_(0, torch.tensor([0, 0, 0, 1, 1, 1]), torch.ones(6, dtype=torch.int32))
        h.hit_counts["L1"].scatter_add_(0, torch.tensor([2, 2, 2, 2, 3, 3, 3, 3]), torch.ones(8, dtype=torch.int32))

    # Promote swaps hot host L1[2] into VRAM (evicting untouched VRAM slot L0[2]) and resets counters!
    promoted = pool.promote(max_promotions=1)
    assert promoted == 1 and pool.stats()["promotions"] == 1
    assert int(pool.hit_counts["L0"].sum().item()) == 0 and int(pool.hit_counts["L1"].sum().item()) == 0
    assert int(pool.vram_slot_maps["L1"][2].item()) >= 0 and int(pool.host_slot_maps["L1"][2].item()) == -1
    _assert_exclusive_coverage(pool, raw, ("L0", "L1"), 4)

    # Prefill waves() copies non-VRAM experts straight from mapped host with 0 new disk reads!
    reads_before = host.stats.disk_reads
    with pool.waves("L1", [0, 1, 2, 3]) as ws:
        for w in ws:
            for eid, sid in zip(w.expert_ids, w.slot_ids, strict=True):
                torch.testing.assert_close(w.views["w"][sid], raw[f"L1.e{eid}"])
    assert host.stats.disk_reads == reads_before

    pool.unload()
    # Stale ExpertViews `h` keeps mapped host memory alive (zero UAF) until dropped.
    assert rt.fake_stats()["live_mapped_allocs"] == 1
    del h
    gc.collect()
    assert not pool.is_loaded and pool.host_slots == 0
    assert rt.fake_stats()["live_mapped_allocs"] == 0


def test_expert_pool_failed_promotion_poisons_until_unload() -> None:
    """A failed post-swap GPU slot-map upload poisons the pool until unload() clears it."""
    torch.manual_seed(31)
    schema = SlotSchema({"w": (torch.float32, (8,))})
    raw = {f"L0.e{e}": torch.randn(8, dtype=torch.float32) for e in range(4)}
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=1 << 20, max_private_bytes=0)
    pool = ExpertPool(host, schema, device="cpu", policy="lru", tickets=TicketRing(rt))
    pool.register_group("L0", [{"w": raw[f"L0.e{e}"]} for e in range(4)])
    pool.load(max_slots=2)

    pool.hit_counts["L0"][0] = 5
    pool.hit_counts["L0"][3] = 20
    # 1st H2D swaps expert 3 into VRAM, 2nd H2D fails on vram_slot_map upload!
    rt._raw.fake_set_fail_h2d_on_call(2)
    with pytest.raises(RuntimeError, match="injected memcpy_h2d_async"):
        pool.promote(max_promotions=1)
    assert pool.stats()["poisoned"] is True

    with pytest.raises(RuntimeError, match="poisoned"):
        with pool.views():
            pass
    with pytest.raises(RuntimeError, match="poisoned"):
        pool.promote(max_promotions=1)
    with pytest.raises(RuntimeError, match="poisoned"):
        with pool.waves("L0", [0]) as ws:
            _ = list(ws)

    # Unload clears poisoned state and allows clean reload.
    pool.unload()
    assert pool.stats()["poisoned"] is False
    assert pool.load(max_slots=2) == 2
    _assert_exclusive_coverage(pool, raw, ("L0",), 4)
    pool.unload()
    gc.collect()
    assert rt.fake_stats()["live_mapped_allocs"] == 0


def test_expert_pool_hybrid_policies_pinning_capture_and_full_vram_mode() -> None:
    """Verify w_tinylfu/lru skewed replay, pin() protection, graph capture exit, and full-VRAM mode."""
    torch.manual_seed(29)
    schema = SlotSchema({"w": (torch.float32, (8,))})
    raw = {f"L{layer}.e{e}": torch.randn(8, dtype=torch.float32) for layer in range(2) for e in range(4)}

    for policy in ("w_tinylfu", "lru"):
        rt = GpuRuntime.fake()
        host = HostStore(rt, max_pinned_bytes=1 << 20, max_private_bytes=0)
        pool = ExpertPool(host, schema, device="cpu", policy=policy, tickets=TicketRing(rt))
        for layer in range(2):
            pool.register_group(f"L{layer}", [{"w": raw[f"L{layer}.e{e}"]} for e in range(4)])

        # 4 VRAM slots (L0[0..3]) + 5 host slots (4 cold + 1 spare).
        assert pool.load(max_slots=4) == 4
        assert pool.pin("L0", [3]) == 1

        # Entering views() during graph capture must NOT record an external event on exit!
        rt._raw.fake_set_capturing(True)
        ev_before = rt.fake_stats()["events_recorded"]
        with pool.views() as h:
            h.hit_counts["L0"][0] = 100
            h.hit_counts["L0"][1] = 100
            h.hit_counts["L0"][2] = 100
            h.hit_counts["L1"][0] = 5
        assert rt.fake_stats()["events_recorded"] == ev_before
        rt._raw.fake_set_capturing(False)

        assert pool.promote(max_promotions=0) == 0
        assert int(pool.vram_slot_maps["L0"][3].item()) >= 0
        if policy == "w_tinylfu":
            assert all(int(pool.vram_slot_maps["L0"][e].item()) >= 0 for e in range(4))

        with pool.views() as h2:
            h2.hit_counts["L0"][0] = 1
            h2.hit_counts["L0"][1] = 10
            h2.hit_counts["L0"][2] = 10
            h2.hit_counts["L1"][2] = 200
        assert pool.promote(max_promotions=1) == 1
        assert int(pool.vram_slot_maps["L1"][2].item()) >= 0
        assert int(pool.vram_slot_maps["L0"][3].item()) >= 0  # pinned slot preserved
        if policy == "lru":
            assert int(pool.vram_slot_maps["L0"][0].item()) == -1  # lowest-count unpinned evicted

        # Full-VRAM load (host_slots == 0) has 1x map overhead, no host slab, and no hit_counts!
        assert pool.load() == 8
        assert pool.is_all_vram and pool.host_slots == 0 and pool.host_views is None
        assert pool.vram_bytes == 8 * pool.record_stride + pool.slot_map_bytes
        assert not pool.hit_counts and not pool.host_slot_maps
        del h, h2
        pool.unload()
        gc.collect()
        assert rt.fake_stats()["live_mapped_allocs"] == 0


def _make_hybrid_format_cases(
    hidden: int = 256, inter: int = 256
) -> list[tuple[str, MoESlotLayout, list[MoEWeights], list[list[dict[str, torch.Tensor]]]]]:
    """Build 2 layers x 4 experts for convrot_int8, uniform convrot_trellis, and 2-D variable-row trellis."""
    cases: list[tuple[str, MoESlotLayout, list[MoEWeights], list[list[dict[str, torch.Tensor]]]]] = []
    num_e = 4

    # 1. ConvRot INT8
    layout_i8 = MoESlotLayout.convrot_int8(hidden_size=hidden, intermediate_size=inter, group_size=64)
    refs_i8, layers_i8 = [], []
    for seed in (51, 52):
        g = torch.Generator().manual_seed(seed)
        gu = torch.randn((num_e, 2 * inter, hidden), dtype=torch.bfloat16, generator=g)
        dn = torch.randn((num_e, hidden, inter), dtype=torch.bfloat16, generator=g)
        rw = MoEWeights.from_hp(gu, dn, weight_format="convrot_int8", group_size=64)
        refs_i8.append(rw)
        layers_i8.append(
            [
                {
                    "gate_up_qdata": rw.gate_up_qdata[e],
                    "gate_up_scale": rw.gate_up_scale[e],
                    "down_qdata": rw.down_qdata[e],
                    "down_scale": rw.down_scale[e],
                }
                for e in range(num_e)
            ]
        )
    cases.append(("convrot_int8", layout_i8, refs_i8, layers_i8))

    # 2. Uniform ConvRot Trellis (4-bpw)
    gu_out, gu_b, dn_b = 2 * inter, hidden // 256, inter // 256
    layout_tu = MoESlotLayout.convrot_trellis(
        hidden_size=hidden,
        intermediate_size=inter,
        gate_up_block_size=256,
        down_block_size=256,
        gate_up_bytes_per_block=128,
        down_bytes_per_block=128,
        group_size=64,
    )
    refs_tu, layers_tu = [], []
    for seed in (61, 62):
        g = torch.Generator().manual_seed(seed)
        rw = MoEWeights.from_quantized(
            gate_up_qdata=torch.randint(0, 256, (num_e, gu_out, gu_b, 128), dtype=torch.uint8, generator=g),
            gate_up_block_scales=torch.randint(1, 120, (num_e, gu_out, gu_b), dtype=torch.uint8, generator=g),
            gate_up_scale=torch.rand((num_e, gu_out), dtype=torch.float32, generator=g) * 0.02 + 0.005,
            down_qdata=torch.randint(0, 256, (num_e, hidden, dn_b, 128), dtype=torch.uint8, generator=g),
            down_block_scales=torch.randint(1, 120, (num_e, hidden, dn_b), dtype=torch.uint8, generator=g),
            down_scale=torch.rand((num_e, hidden), dtype=torch.float32, generator=g) * 0.02 + 0.005,
            logical_dtype=torch.bfloat16,
            group_size=64,
            gate_up_block_size=256,
            down_block_size=256,
        )
        assert rw.gate_up_block_scales is not None and rw.down_block_scales is not None
        refs_tu.append(rw)
        layers_tu.append(
            [
                {
                    "gate_up_qdata": rw.gate_up_qdata[e],
                    "gate_up_block_scales": rw.gate_up_block_scales[e],
                    "gate_up_scale": rw.gate_up_scale[e],
                    "down_qdata": rw.down_qdata[e],
                    "down_block_scales": rw.down_block_scales[e],
                    "down_scale": rw.down_scale[e],
                }
                for e in range(num_e)
            ]
        )
    cases.append(("trellis_uniform", layout_tu, refs_tu, layers_tu))

    # 3. 2-D Variable-Row ConvRot Trellis
    r0, e0, gu0, dn0 = _make_varrow_trellis_moe(num_e, hidden_size=hidden, intermediate_size=inter, seed=71)
    r1, e1, gu1, dn1 = _make_varrow_trellis_moe(num_e, hidden_size=hidden, intermediate_size=inter, seed=72)
    layout_tv = MoESlotLayout.convrot_trellis(
        hidden_size=hidden,
        intermediate_size=inter,
        gate_up_block_size=256,
        down_block_size=256,
        gate_up_slot_bytes=max(gu0, gu1),
        down_slot_bytes=max(dn0, dn1),
        group_size=64,
    )
    cases.append(("trellis_varrow", layout_tv, [r0, r1], [e0, e1]))
    return cases


def _ref_to_device(rw: MoEWeights, device: torch.device) -> MoEWeights:
    return MoEWeights.from_quantized(
        gate_up_qdata=rw.gate_up_qdata.to(device),
        gate_up_scale=rw.gate_up_scale.to(device),
        down_qdata=rw.down_qdata.to(device),
        down_scale=rw.down_scale.to(device),
        logical_dtype=rw.logical_dtype,
        group_size=rw.group_size,
        activation_fn=rw.activation_fn,
        gate_up_block_scales=None if rw.gate_up_block_scales is None else rw.gate_up_block_scales.to(device),
        down_block_scales=None if rw.down_block_scales is None else rw.down_block_scales.to(device),
        gate_up_row_offsets=None if rw.gate_up_row_offsets is None else rw.gate_up_row_offsets.to(device),
        down_row_offsets=None if rw.down_row_offsets is None else rw.down_row_offsets.to(device),
        gate_up_block_size=rw.gate_up_block_size,
        down_block_size=rw.down_block_size,
    )


def _check_rel_close(y: torch.Tensor, y_ref: torch.Tensor, label: str) -> None:
    rel = (y - y_ref).abs().max().item() / max(y_ref.abs().max().item(), 1e-6)
    assert rel <= 2e-2, f"{label} rel={rel}"


def _verify_gpu_hybrid_graph_case(
    device: torch.device,
    host: HostStore,
    tag: str,
    layout: MoESlotLayout,
    refs_cpu: list[MoEWeights],
    layer_experts: list[list[dict[str, torch.Tensor]]],
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    ones: torch.Tensor,
) -> None:
    y_refs = [moe_ffn(x, _ref_to_device(rc, device), topk_ids, topk_w) for rc in refs_cpu]
    pool = ExpertPool(host, layout.schema, device=device)
    pool.register_group("L0", layer_experts[0])
    pool.register_group("L1", layer_experts[1])
    assert pool.load(max_slots=4, scratch_slots=2) == 4
    assert pool.host_slots == 5 and host.stats.tier2a_entries == 0

    assert pool.vram_views is not None and pool.host_views is not None
    vram_mw = layout.wrap_views(pool.vram_views)
    host_mw = layout.wrap_views(pool.host_views)
    y_out = [torch.empty_like(y_refs[0]), torch.empty_like(y_refs[1])]

    def run_step(
        h_maps: dict[str, torch.Tensor],
        v_maps: dict[str, torch.Tensor],
        h_cnts: dict[str, torch.Tensor],
    ) -> None:
        for idx_l, name in enumerate(("L0", "L1")):
            prep = prepare_input(x, vram_mw)
            moe_ffn(
                x, vram_mw, topk_ids, topk_w,
                expert_to_slot=v_maps[name], prepared_input=prep, out=y_out[idx_l],
            )
            moe_ffn(
                x, host_mw, topk_ids, topk_w,
                expert_to_slot=h_maps[name], prepared_input=prep, out=y_out[idx_l], accumulate=True,
            )
            h_cnts[name].scatter_add_(0, topk_ids.reshape(-1).long(), ones)

    cap_stream = torch.cuda.Stream(device=device)
    with pool.views() as h:
        v_maps = {k: h.vram_slot_maps[k] for k in ("L0", "L1")}
        h_maps = {k: h.host_slot_maps[k] for k in ("L0", "L1")}
        h_cnts = {k: h.hit_counts[k] for k in ("L0", "L1")}
        with torch.cuda.stream(cap_stream):
            run_step(h_maps, v_maps, h_cnts)
        torch.cuda.synchronize(device)

    # Verify entering/exiting views() directly inside CUDA/HIP Graph capture!
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream), pool.views() as hg:
        run_step(
            {k: hg.host_slot_maps[k] for k in ("L0", "L1")},
            {k: hg.vram_slot_maps[k] for k in ("L0", "L1")},
            {k: hg.hit_counts[k] for k in ("L0", "L1")},
        )
    torch.cuda.synchronize(device)

    with pool.views():
        graph.replay()
    torch.cuda.synchronize(device)
    for idx_l in range(2):
        _check_rel_close(y_out[idx_l], y_refs[idx_l], f"{tag} pre-promote L{idx_l}")

    # Live promote() OUTSIDE the graph -> swaps hot L1 experts into VRAM without recapturing!
    assert pool.promote(max_promotions=2) >= 1
    assert any(int(pool.vram_slot_maps["L1"][e].item()) >= 0 for e in range(4))

    with pool.views():
        graph.replay()
    torch.cuda.synchronize(device)
    for idx_l in range(2):
        _check_rel_close(y_out[idx_l], y_refs[idx_l], f"{tag} post-promote L{idx_l}")
    pool.unload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_hybrid_mapped_graph_replay_with_live_promote_no_recapture() -> None:
    """Capture 1 CUDA/HIP Graph across 2 MoE layers, promote() live between replays without recapturing."""
    device = torch.device("cuda:0")
    torch.manual_seed(83)
    hidden, inter = 256, 256
    x = torch.randn((4, hidden), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0, 2], [1, 3], [2, 3], [3, 0]], dtype=torch.int32, device=device)
    topk_w = torch.full((4, 2), 0.5, dtype=torch.bfloat16, device=device)
    ones = torch.ones((8,), dtype=torch.int32, device=device)
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

    for tag, layout, refs_cpu, layer_experts in _make_hybrid_format_cases(hidden, inter):
        _verify_gpu_hybrid_graph_case(
            device, host, tag, layout, refs_cpu, layer_experts, x, topk_ids, topk_w, ones
        )
        gc.collect()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_hybrid_zero_vram_mapped_host_bit_exact() -> None:
    """Pure 0-VRAM mapped-host mode (max_slots=0) executes live moe_ffn bit-exact vs VRAM."""
    device = torch.device("cuda:0")
    torch.manual_seed(89)
    hidden, inter = 256, 256
    x = torch.randn((4, hidden), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0, 2], [1, 3], [2, 3], [3, 0]], dtype=torch.int32, device=device)
    topk_w = torch.full((4, 2), 0.5, dtype=torch.bfloat16, device=device)
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=32 << 20, max_private_bytes=0)

    _, layout_i8, refs_i8, layers_i8 = _make_hybrid_format_cases(hidden, inter)[0]
    y_ref0 = moe_ffn(x, _ref_to_device(refs_i8[0], device), topk_ids, topk_w)
    pool0 = ExpertPool(host, layout_i8.schema, device=device)
    pool0.register_group("L0", layers_i8[0])
    assert pool0.load(max_slots=0) == 0
    with pool0.views() as h0:
        assert h0.vram_views is None and h0.host_views is not None
        y_host = moe_ffn(
            x,
            layout_i8.wrap_views(h0.host_views),
            topk_ids,
            topk_w,
            expert_to_slot=h0.host_slot_maps["L0"],
        )
    assert torch.equal(y_host, y_ref0)
    pool0.unload()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 CUDA/ROCm GPUs")
def test_multi_gpu_hybrid_mapped_strict_device_scoping() -> None:
    """Two hybrid ExpertPools on cuda:0 and cuda:1 stay strictly isolated under opposite global devices."""
    torch.manual_seed(97)
    hidden, inter = 256, 256
    gu_hp = torch.randn((4, 2 * inter, hidden), dtype=torch.bfloat16)
    dn_hp = torch.randn((4, hidden, inter), dtype=torch.bfloat16)
    ref = MoEWeights.from_hp(gu_hp, dn_hp, weight_format="convrot_int8", group_size=64)
    experts = [
        {
            "gate_up_qdata": ref.gate_up_qdata[e],
            "gate_up_scale": ref.gate_up_scale[e],
            "down_qdata": ref.down_qdata[e],
            "down_scale": ref.down_scale[e],
        }
        for e in range(4)
    ]
    layout = MoESlotLayout.convrot_int8(hidden_size=hidden, intermediate_size=inter, group_size=64)
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

    try:
        torch.cuda.set_device(1)
        p0 = ExpertPool(host, layout.schema, device="cuda:0")
        p0.register_group("L0", experts[:2])
        p0.load(max_slots=1)

        torch.cuda.set_device(0)
        p1 = ExpertPool(host, layout.schema, device="cuda:1")
        p1.register_group("L0", experts[2:])
        p1.load(max_slots=1)

        assert p0.vram_slab is not None and p0.vram_slab.device == torch.device("cuda:0")
        assert p0.host_slab is not None and p0.host_slab.device == torch.device("cuda:0")
        assert p1.vram_slab is not None and p1.vram_slab.device == torch.device("cuda:1")
        assert p1.host_slab is not None and p1.host_slab.device == torch.device("cuda:1")

        x = torch.randn((4, hidden), dtype=torch.bfloat16)
        topk_ids = torch.tensor([[0, 1], [1, 0], [1, 1], [1, 1]], dtype=torch.int32)
        topk_w = torch.full((4, 2), 0.5, dtype=torch.bfloat16)
        ref0, ref1 = _slice_int8_moe(ref, slice(0, 2), "cuda:0"), _slice_int8_moe(ref, slice(2, 4), "cuda:1")
        y0_ref = moe_ffn(x.to("cuda:0"), ref0, topk_ids.to("cuda:0"), topk_w.to("cuda:0"))
        y1_ref = moe_ffn(x.to("cuda:1"), ref1, topk_ids.to("cuda:1"), topk_w.to("cuda:1"))

        for pool, dev_str, opp_dev, y_ref in ((p0, "cuda:0", 1, y0_ref), (p1, "cuda:1", 0, y1_ref)):
            torch.cuda.set_device(opp_dev)
            assert pool.vram_views is not None and pool.host_views is not None
            vmw = layout.wrap_views(pool.vram_views)
            hmw = layout.wrap_views(pool.host_views)
            xd, tid, tw = x.to(dev_str), topk_ids.to(dev_str), topk_w.to(dev_str)
            ones = torch.ones((8,), dtype=torch.int32, device=dev_str)
            for step_idx in range(2):
                with pool.views() as h:
                    prep = prepare_input(xd, vmw)
                    y = moe_ffn(xd, vmw, tid, tw, expert_to_slot=h.vram_slot_maps["L0"], prepared_input=prep)
                    moe_ffn(
                        xd, hmw, tid, tw,
                        expert_to_slot=h.host_slot_maps["L0"], prepared_input=prep, out=y, accumulate=True,
                    )
                    if step_idx == 0:
                        h.hit_counts["L0"].scatter_add_(0, tid.reshape(-1).long(), ones)
                assert y.device == torch.device(dev_str)
                _check_rel_close(y, y_ref, f"{dev_str} step={step_idx}")
                if step_idx == 0:
                    assert pool.promote(max_promotions=1) == 1
                    assert int(pool.vram_slot_maps["L0"][1].item()) >= 0
            pool.unload()
    finally:
        torch.cuda.set_device(0)
