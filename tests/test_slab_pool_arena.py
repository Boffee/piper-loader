"""Tests for SlabPool Paged Size-Class Arena with mixed-bpw Trellis experts (CPU + live GPU)."""

from __future__ import annotations

import gc
from typing import Any

import pytest
import torch
from piper_kernels.ops import moe_ffn, prepare_input
from piper_kernels.weights import ConvRotTrellisTensor

from piper_loader import GpuRuntime, HostStore, QuantizedSpec, SlabPool, SlotSchema, TicketRing
from tests.test_slab_pool_lifecycle import _make_varrow_trellis_experts


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _item_aligned_payload_bytes(emap: dict[str, QuantizedSpec]) -> int:
    gu_bs, dn_bs = emap["gate_up"].storage["bitstreams"], emap["down"].storage["bitstreams"]
    assert isinstance(gu_bs, torch.Tensor) and isinstance(dn_bs, torch.Tensor)
    return _align64(_align64(gu_bs.nbytes) + dn_bs.nbytes)


def _assert_mixed_trellis_bytes_intact(
    pool: SlabPool,
    layers: dict[str, list[dict[str, QuantizedSpec]]],
) -> None:
    """Verify every mixed-bpw item sits exclusively in VRAM or Host with exact bitstream bytes."""
    for name, experts in layers.items():
        vmap, hmap = pool.vram_slot_maps.get(name), pool.host_slot_maps.get(name)
        for eid, emap in enumerate(experts):
            vsid = -1 if vmap is None else int(vmap[eid].item())
            hsid = -1 if hmap is None else int(hmap[eid].item())
            assert (vsid >= 0) ^ (hsid >= 0), f"{name}[{eid}] v={vsid} h={hsid}"
            views, sid = (pool.vram_views, vsid) if vsid >= 0 else (pool.host_views, hsid)
            assert views is not None
            for proj in ("gate_up", "down"):
                w = views[proj]
                raw_bs, raw_ro = emap[proj].storage["bitstreams"], emap[proj].storage["row_offsets"]
                assert isinstance(w, ConvRotTrellisTensor) and w.slot_offsets is not None
                assert isinstance(raw_bs, torch.Tensor) and isinstance(raw_ro, torch.Tensor)
                off = int(w.slot_offsets[sid].item())
                assert torch.equal(w.bitstreams[off : off + raw_bs.nbytes], raw_bs)
                assert torch.equal(w.row_offsets[sid], raw_ro)


def test_slab_pool_mixed_bpw_trellis_all_vram_zero_waste_and_zero_vram() -> None:
    """Mixed 2.0/4.0/6.0-bpw layers share ONE pool from a single 2.0-bpw sample with 0% payload waste."""
    layers = {
        f"L{i}_{w}w": _make_varrow_trellis_experts(
            4, hidden_size=256, intermediate_size=256, widths_pattern=(w,), seed=101 + i
        )[2]
        for i, w in enumerate((64, 128, 192))
    }
    schema = SlotSchema.from_items([layers["L0_64w"][0]])
    assert schema.has_variable_arena and schema.num_offset_tables == 2

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_private_bytes=0)
    pool = SlabPool(host, schema, device="cpu", tickets=TicketRing(rt))
    for name, experts in layers.items():
        pool.register_group(name, experts)

    all_items = [e for ex in layers.values() for e in ex]
    exact_sum = sum(_item_aligned_payload_bytes(e) for e in all_items)
    assert exact_sum < 12 * max(_item_aligned_payload_bytes(e) for e in all_items) * 0.7

    # All-VRAM 0%-waste tight pack (untracked -> gain=0.0, loss=inf).
    assert pool.load() == 12 and pool.is_all_vram and pool.mapped_host_bytes == 0
    assert pool.stats()["num_size_classes"] == 3 and pool.stats()["vram_payload_bytes"] == exact_sum
    assert pool.marginal_gain_per_mb() == 0.0 and pool.marginal_loss_per_mb() == float("inf")
    _assert_mixed_trellis_bytes_intact(pool, layers)
    pool.unload()

    # Zero-VRAM 0%-waste tight host pack (untracked -> gain=0.0, loss=inf).
    assert pool.load(max_slots=0) == 0 and not pool.is_all_vram
    assert pool.stats()["vram_payload_bytes"] == 0 and pool.stats()["host_payload_bytes"] == exact_sum
    assert pool.marginal_gain_per_mb() == 0.0 and pool.marginal_loss_per_mb() == float("inf")
    _assert_mixed_trellis_bytes_intact(pool, layers)
    pool.unload()
    gc.collect()
    assert rt.fake_stats()["live_mapped_allocs"] == 0


def test_slab_pool_mixed_bpw_hybrid_same_class_promote_and_unregister_cleanup() -> None:
    """HybridPaged promotes hot items within each size class in-place and leaks nothing on bad register."""
    _, _, e_2bpw = _make_varrow_trellis_experts(
        4, hidden_size=256, intermediate_size=256, widths_pattern=(64,), seed=111
    )
    _, _, e_6bpw = _make_varrow_trellis_experts(
        4, hidden_size=256, intermediate_size=256, widths_pattern=(192,), seed=112
    )
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_private_bytes=0)
    pool = SlabPool(host, SlotSchema.from_items([e_2bpw[0]]), device="cpu", tickets=TicketRing(rt))

    # Partial failure during register_group unregisters BOTH meta_wids and payload_wids cleanly.
    bad_bs = e_2bpw[3]["down"].storage["bitstreams"]
    assert isinstance(bad_bs, torch.Tensor)
    bad_group = [
        *e_2bpw[:3],
        {
            "gate_up": e_2bpw[3]["gate_up"],
            "down": QuantizedSpec(
                ConvRotTrellisTensor,
                {**e_2bpw[3]["down"].storage, "bitstreams": bad_bs[:-2].clone()},
                dict(e_2bpw[3]["down"].metadata),
            ),
        },
    ]
    with pytest.raises(ValueError, match="multiple of 4"):
        pool.register_group("BAD", bad_group)
    assert pool.total_registered_items == 0

    layers = {"L0_2bpw": e_2bpw, "L1_6bpw": e_6bpw}
    for name, experts in layers.items():
        pool.register_group(name, experts)

    budget = sum(_item_aligned_payload_bytes(e) for ex in layers.values() for e in ex) // 2 + 256 * 1024
    resident = pool.load(vram_budget=budget, scratch_slots=2)
    assert 0 < resident < 8 and pool.vram_bytes <= budget and pool.stats()["num_size_classes"] == 2
    _assert_mixed_trellis_bytes_intact(pool, layers)

    assert pool.vram_views is not None and pool.host_views is not None
    vram_gu, host_gu = pool.vram_views["gate_up"], pool.host_views["gate_up"]
    assert isinstance(vram_gu, ConvRotTrellisTensor) and isinstance(host_gu, ConvRotTrellisTensor)
    assert vram_gu.slot_offsets is not None and host_gu.slot_offsets is not None
    vram_off_ptr, host_off_ptr = vram_gu.slot_offsets.data_ptr(), host_gu.slot_offsets.data_ptr()

    cold_2 = [e for e in range(4) if int(pool.host_slot_maps["L0_2bpw"][e].item()) >= 0]
    cold_6 = [e for e in range(4) if int(pool.host_slot_maps["L1_6bpw"][e].item()) >= 0]
    assert cold_2 and cold_6
    with pool.views() as h:
        h.hit_counts["L0_2bpw"][cold_2[0]] = 50
        h.hit_counts["L1_6bpw"][cold_6[0]] = 50
    assert pool.promote(max_promotions=4) == 2
    assert int(pool.vram_slot_maps["L0_2bpw"][cold_2[0]].item()) >= 0
    assert int(pool.vram_slot_maps["L1_6bpw"][cold_6[0]].item()) >= 0
    assert vram_gu.slot_offsets.data_ptr() == vram_off_ptr and host_gu.slot_offsets.data_ptr() == host_off_ptr
    _assert_mixed_trellis_bytes_intact(pool, layers)

    pool.unload()
    del h
    gc.collect()
    assert rt.fake_stats()["live_mapped_allocs"] == 1  # stale host_gu still pins mapped buffer (zero UAF)
    del host_gu
    gc.collect()
    assert rt.fake_stats()["live_mapped_allocs"] == 0


def _slab_ptrs(pool: SlabPool) -> tuple[int, int, int, int]:
    assert pool.vram_slab is not None and pool.host_slab is not None
    assert pool.vram_views is not None and pool.host_views is not None
    vram_gu, host_gu = pool.vram_views["gate_up"], pool.host_views["gate_up"]
    assert isinstance(vram_gu, ConvRotTrellisTensor) and isinstance(host_gu, ConvRotTrellisTensor)
    assert vram_gu.slot_offsets is not None and host_gu.slot_offsets is not None
    return (
        pool.vram_slab.data_ptr(),
        pool.host_slab.data_ptr(),
        vram_gu.slot_offsets.data_ptr(),
        host_gu.slot_offsets.data_ptr(),
    )


def test_slab_pool_mixed_bpw_rebalance_and_marginal_hooks() -> None:
    """rebalance() flips pages bidirectionally with unchanged pointers, pin protection, and marginal hooks."""
    layers = {
        "L0_2bpw": _make_varrow_trellis_experts(
            6, hidden_size=256, intermediate_size=256, widths_pattern=(64,), seed=121
        )[2],
        "L1_6bpw": _make_varrow_trellis_experts(
            4, hidden_size=256, intermediate_size=256, widths_pattern=(192,), seed=122
        )[2],
    }
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=32 << 20, max_private_bytes=0)
    pool = SlabPool(host, SlotSchema.from_items([layers["L0_2bpw"][0]]), device="cpu", tickets=TicketRing(rt))
    for name, experts in layers.items():
        pool.register_group(name, experts)
    assert pool.marginal_gain_per_mb() == 0.0 and pool.marginal_loss_per_mb() == float("inf")

    budget = sum(_item_aligned_payload_bytes(e) for ex in layers.values() for e in ex) // 2 + 256 * 1024
    initial_resident = pool.load(vram_budget=budget, scratch_slots=2)
    assert 0 < initial_resident < 10 and pool.vram_bytes <= budget and pool.stats()["num_size_classes"] == 2
    _assert_mixed_trellis_bytes_intact(pool, layers)

    for bad_kw, err_ty in (
        ({"max_pages": -1}, ValueError),
        ({"min_gain_ratio": 0.95}, ValueError),
        ({"min_gain_ratio": float("nan")}, ValueError),
        ({"min_gain_ratio": True}, TypeError),
    ):
        with pytest.raises(err_ty):
            pool.rebalance(**bad_kw)  # type: ignore[arg-type]

    stable_ptrs = _slab_ptrs(pool)
    with pool.views() as h:
        h.hit_counts["L0_2bpw"].fill_(40)
    pool.promote(max_promotions=2)
    assert pool.marginal_gain_per_mb() > pool.marginal_loss_per_mb()

    # Pin all resident 6.0-bpw experts -> donor pages blocked!
    res_6 = [e for e in range(4) if int(pool.vram_slot_maps["L1_6bpw"][e].item()) >= 0]
    assert res_6 and pool.pin("L1_6bpw", res_6) == len(res_6)
    assert pool.rebalance(max_pages=4, min_gain_ratio=1.25) == 0
    assert pool.unpin("L1_6bpw", res_6) == len(res_6)

    # Flip 6.0-bpw page(s) -> 2.0-bpw, growing resident_slots inside the SAME tensors!
    flipped_to_2 = pool.rebalance(max_pages=4, min_gain_ratio=1.25)
    assert flipped_to_2 >= 1 and pool.stats()["rebalances"] == flipped_to_2
    assert pool.stats()["resident_slots"] > initial_resident and _slab_ptrs(pool) == stable_ptrs
    _assert_mixed_trellis_bytes_intact(pool, layers)

    # Shift heat heavily onto 6.0-bpw cold experts and flip page(s) BACK!
    res_after_up = pool.stats()["resident_slots"]
    for _ in range(6):
        with pool.views() as h:
            h.hit_counts["L1_6bpw"].fill_(200)
        pool.promote(max_promotions=0)
    flipped_to_6 = pool.rebalance(max_pages=4, min_gain_ratio=1.25)
    assert flipped_to_6 >= 1 and pool.stats()["rebalances"] == flipped_to_2 + flipped_to_6
    assert pool.stats()["resident_slots"] < res_after_up and _slab_ptrs(pool) == stable_ptrs
    _assert_mixed_trellis_bytes_intact(pool, layers)

    del h
    pool.unload()
    gc.collect()
    assert rt.fake_stats()["live_mapped_allocs"] == 0


def _verify_gpu_waves(
    pool: SlabPool,
    device: torch.device,
    layer_names: tuple[str, ...],
    num_experts: int,
    refs_cpu: list[tuple[ConvRotTrellisTensor, ConvRotTrellisTensor]],
    y_refs: list[torch.Tensor],
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
) -> None:
    """Prefill scratch waves() across mixed-bpw cold items: bit-exact parity, 0 disk reads."""
    reads_before = pool.host.stats.disk_reads
    all_ids = list(range(num_experts))
    for i, name in enumerate(layer_names):
        ref_gu, ref_dn = refs_cpu[i][0].to(device), refs_cpu[i][1].to(device)
        y_w, y_wr = torch.zeros_like(y_refs[i]), torch.zeros_like(y_refs[i])
        with pool.waves(name, all_ids) as ws:
            for w in ws:
                moe_ffn(
                    x, w.views["gate_up"], w.views["down"], topk_ids, topk_w,
                    expert_to_slot=w.item_to_slot, out=y_w, accumulate=True,
                )
                rmap = torch.tensor(
                    [e if e in w.item_ids else -1 for e in all_ids], dtype=torch.int32, device=device
                )
                moe_ffn(x, ref_gu, ref_dn, topk_ids, topk_w, expert_to_slot=rmap, out=y_wr, accumulate=True)
        assert torch.equal(y_w, y_wr), f"waves() bit-exact mismatch on {name}"
    assert pool.host.stats.disk_reads == reads_before


def _verify_gpu_hybrid_graph_and_waves(
    pool: SlabPool,
    device: torch.device,
    layer_names: tuple[str, ...],
    num_experts: int,
    refs_cpu: list[tuple[ConvRotTrellisTensor, ConvRotTrellisTensor]],
    y_refs: list[torch.Tensor],
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
) -> None:
    ones = torch.ones((topk_ids.numel(),), dtype=torch.int32, device=device)
    assert pool.vram_views is not None and pool.host_views is not None
    vram_gu, vram_dn = pool.vram_views["gate_up"], pool.vram_views["down"]
    host_gu, host_dn = pool.host_views["gate_up"], pool.host_views["down"]
    ptrs = _slab_ptrs(pool)
    y_out = [torch.empty_like(y) for y in y_refs]

    def run_step(vm: dict[str, torch.Tensor], hm: dict[str, torch.Tensor], hc: dict[str, torch.Tensor]) -> None:
        for i, name in enumerate(layer_names):
            prep = prepare_input(x, vram_gu)
            moe_ffn(x, vram_gu, vram_dn, topk_ids, topk_w, expert_to_slot=vm[name], prepared_input=prep, out=y_out[i])
            moe_ffn(
                x, host_gu, host_dn, topk_ids, topk_w,
                expert_to_slot=hm[name], prepared_input=prep, out=y_out[i], accumulate=True,
            )
            hc[name].scatter_add_(0, topk_ids.reshape(-1).long(), ones)

    cap_stream = torch.cuda.Stream(device=device)
    with pool.views() as h:
        with torch.cuda.stream(cap_stream):
            run_step(dict(h.vram_slot_maps), dict(h.host_slot_maps), dict(h.hit_counts))
        torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream), pool.views() as hg:
        run_step(dict(hg.vram_slot_maps), dict(hg.host_slot_maps), dict(hg.hit_counts))
    torch.cuda.synchronize(device)

    for phase in ("pre-promote", "post-promote", "post-rebalance"):
        with pool.views():
            graph.replay()
        torch.cuda.synchronize(device)
        for i, name in enumerate(layer_names):
            rel = (y_out[i] - y_refs[i]).abs().max().item() / max(y_refs[i].abs().max().item(), 1e-6)
            assert rel <= 2e-2, f"{phase} {name} rel={rel}"
        if phase == "pre-promote":
            boosted: list[tuple[str, int]] = []
            with pool.views() as hb:
                for name in layer_names:
                    cold = [e for e in range(num_experts) if int(hb.host_slot_maps[name][e].item()) >= 0]
                    if cold and any(int(hb.vram_slot_maps[name][e].item()) >= 0 for e in range(num_experts)):
                        hb.hit_counts[name][cold[0]] += 500
                        boosted.append((name, cold[0]))
            assert len(boosted) >= 2 and pool.promote(max_promotions=len(boosted)) == len(boosted)
            assert all(int(pool.vram_slot_maps[n][e].item()) >= 0 for n, e in boosted) and _slab_ptrs(pool) == ptrs
        elif phase == "post-promote":
            res_before = pool.stats()["resident_slots"]
            for _ in range(4):
                with pool.views() as hr:
                    hr.hit_counts["L0_2bpw"].fill_(2000)
                pool.promote(max_promotions=0)
            flipped = pool.rebalance(max_pages=4, min_gain_ratio=1.25)
            assert flipped >= 1 and pool.stats()["rebalances"] >= 1
            assert pool.stats()["resident_slots"] > res_before and _slab_ptrs(pool) == ptrs

    _verify_gpu_waves(pool, device, layer_names, num_experts, refs_cpu, y_refs, x, topk_ids, topk_w)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_mixed_bpw_trellis_arena_parity_graph_promote_and_waves() -> None:
    """Live GPU parity across 2.0/4.0/6.0-bpw Trellis: All-VRAM, 0-VRAM, Graph+promote()+rebalance(), waves()."""
    device = torch.device("cuda:0")
    torch.manual_seed(127)
    num_e = 12
    x = torch.randn((6, 256), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0, 6], [1, 7], [2, 8], [3, 9], [4, 10], [5, 11]], dtype=torch.int32, device=device)
    topk_w = torch.full((6, 2), 0.5, dtype=torch.bfloat16, device=device)

    layer_names = ("L0_2bpw", "L1_4bpw", "L2_6bpw")
    built = [
        _make_varrow_trellis_experts(num_e, hidden_size=256, intermediate_size=256, widths_pattern=(w,), seed=201 + i)
        for i, w in enumerate((64, 128, 192))
    ]
    refs_cpu = [(gu, dn) for gu, dn, _ in built]
    layer_experts: list[list[dict[str, Any]]] = [ex for _, _, ex in built]
    y_refs = [moe_ffn(x, gu.to(device), dn.to(device), topk_ids, topk_w) for gu, dn in refs_cpu]

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)
    pool = SlabPool(host, SlotSchema.from_items([layer_experts[0][0]]), device=device)
    for name, experts in zip(layer_names, layer_experts, strict=True):
        pool.register_group(name, experts)
    exact_sum = sum(_item_aligned_payload_bytes(e) for ex in layer_experts for e in ex)

    # 1. All-VRAM 0%-waste + 2. 0-VRAM tight-packed mapped-host (both bit-exact!).
    for req_slots, stat_key in ((None, "vram_payload_bytes"), (0, "host_payload_bytes")):
        assert pool.load(max_slots=req_slots) == (3 * num_e if req_slots is None else 0)
        assert pool.stats()[stat_key] == exact_sum
        with pool.views() as ev:
            views = ev.vram_views if req_slots is None else ev.host_views
            maps = ev.vram_slot_maps if req_slots is None else ev.host_slot_maps
            assert views is not None
            for i, name in enumerate(layer_names):
                y = moe_ffn(x, views["gate_up"], views["down"], topk_ids, topk_w, expert_to_slot=maps[name])
                assert torch.equal(y, y_refs[i]), f"mode={stat_key} mismatch on {name}"
        pool.unload()

    # 3. HybridPaged + captured Graph + live multi-class promote() + rebalance() + prefill waves()!
    mid_budget = int(exact_sum * 0.5) + 384 * 1024
    resident = pool.load(vram_budget=mid_budget, scratch_slots=2)
    assert 0 < resident < 3 * num_e and pool.vram_bytes <= mid_budget and pool.stats()["num_size_classes"] == 3
    _verify_gpu_hybrid_graph_and_waves(pool, device, layer_names, num_e, refs_cpu, y_refs, x, topk_ids, topk_w)
    pool.unload()
    gc.collect()
