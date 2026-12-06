"""Tests for ModelLoader single-budget dense-first coordination and auto-bucketed SlabPools."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import pytest
import torch
from piper_kernels.ops import moe_ffn, prepare_input
from piper_kernels.weights import ConvRotTrellisTensor
from torch import nn

from piper_loader import (
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedSpec,
    RebalanceResult,
    TicketRing,
    open_checkpoint,
    prepare_quantized_export,
    stream,
)
from tests.test_slab_pool_lifecycle import _make_varrow_trellis_experts
from tests.test_slicing_and_reshape import _write_safetensors


class _MiniMoEModel(nn.Module):
    """Tiny model with resident embed/head and offloaded dense blocks paired with slab MoE layers."""

    def __init__(self, dim: int, num_blocks: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim, bias=False, dtype=dtype)
        self.blocks = nn.ModuleList(
            [nn.Linear(dim, dim, bias=False, dtype=dtype) for _ in range(num_blocks)]
        )
        self.head = nn.Linear(dim, dim, bias=False, dtype=dtype)


def _assert_slab_bytes_intact(
    loader: ModelLoader,
    groups: dict[str, list[dict[str, QuantizedSpec]]],
) -> None:
    for gname, experts in groups.items():
        pool = loader.slab_pool(gname)
        vmap, hmap = pool.vram_slot_maps.get(gname), pool.host_slot_maps.get(gname)
        for eid, emap in enumerate(experts):
            vsid = -1 if vmap is None else int(vmap[eid].item())
            hsid = -1 if hmap is None else int(hmap[eid].item())
            assert (vsid >= 0) ^ (hsid >= 0), f"{gname}[{eid}] v={vsid} h={hsid}"
            views, sid = (pool.vram_views, vsid) if vsid >= 0 else (pool.host_views, hsid)
            assert views is not None
            for proj, spec in emap.items():
                w = views[proj]
                raw_bs, raw_ro = spec.storage["bitstreams"], spec.storage["row_offsets"]
                assert isinstance(w, ConvRotTrellisTensor) and w.slot_offsets is not None
                assert isinstance(raw_bs, torch.Tensor) and isinstance(raw_ro, torch.Tensor)
                off = int(w.slot_offsets[sid].item())
                assert torch.equal(w.bitstreams[off : off + raw_bs.nbytes], raw_bs)
                assert torch.equal(w.row_offsets[sid], raw_ro)


def _make_dense_and_mixed_ckpt(
    dim: int, num_experts: int, *, num_blocks: int = 2, seed: int = 301
) -> tuple[_MiniMoEModel, dict[str, Any], dict[str, list[dict[str, QuantizedSpec]]], list[tuple[Any, Any]]]:
    torch.manual_seed(seed)
    ref = _MiniMoEModel(dim=dim, num_blocks=num_blocks, dtype=torch.bfloat16)
    weights: dict[str, Any] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    groups: dict[str, list[dict[str, QuantizedSpec]]] = {}
    refs: list[tuple[Any, Any]] = []
    for i, width in enumerate((64, 192)):
        gu_ref, dn_ref, experts = _make_varrow_trellis_experts(
            num_experts, hidden_size=dim, intermediate_size=dim, widths_pattern=(width,), seed=seed + 10 + i
        )
        refs.append((gu_ref, dn_ref))
        prefix = f"blocks.{i}.experts"
        groups[prefix] = experts
        for eid, emap in enumerate(experts):
            weights[f"{prefix}.{eid}.gate_up"] = emap["gate_up"]
            weights[f"{prefix}.{eid}.down"] = emap["down"]
    return ref, weights, groups, refs


def _assert_dense_parity(
    shell: _MiniMoEModel, ref: _MiniMoEModel, loader: ModelLoader, dim: int
) -> None:
    x = torch.randn(3, dim, dtype=torch.bfloat16)
    h = shell.embed(x)
    for blk in stream(shell.blocks, loader):
        h = blk(h)
    with torch.no_grad():
        hr = ref.embed(x)
        for blk in ref.blocks:
            hr = blk(hr)
        yr = ref.head(hr)
    torch.testing.assert_close(shell.head(h), yr)


def test_model_loader_slab_paths_auto_bucket_and_dense_first_regimes() -> None:
    """slab_paths auto-buckets mixed-bpw Trellis into 1 pool and transitions across all VRAM regimes."""
    ref, weights, groups, _ = _make_dense_and_mixed_ckpt(dim=256, num_experts=6, num_blocks=4, seed=311)
    paths = tuple(groups.keys())

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=64 << 20, max_private_bytes=0)
    ring = TicketRing(rt)

    for bad_paths, pat in (
        ([""], "non-empty"),
        (["a."], "trailing"),
        (["a", "a"], "Duplicate"),
        (["a", "a.0"], "Overlapping"),
        (["missing.prefix"], "matched no keys"),
    ):
        with pytest.raises(ValueError, match=pat):
            ModelLoader(
                _MiniMoEModel(256, 4), weights, host=host, device="cpu", tickets=ring, slab_paths=bad_paths
            )

    shell = _MiniMoEModel(256, 4)
    loader = ModelLoader(
        shell, weights, host=host, device="cpu", offload=(shell.blocks,), tickets=ring,
        slab_paths=paths, slab_scratch_slots=2,
    )
    assert len(loader.slab_pools) == 1 and loader.slab_pool(paths[0]) is loader.slab_pool(paths[1])
    pool = loader.slab_pool(paths[0])
    assert loader.vram_bytes == 0 and loader.min_vram_bytes < loader.total_bytes

    # 1. All-VRAM (`vram_budget=None`) + bad positive budget rollback check.
    loader.load(vram_budget=None)
    assert loader.is_all_resident and pool.is_all_vram and loader.vram_bytes == loader.total_bytes
    _assert_slab_bytes_intact(loader, groups)
    with pytest.raises(ValueError, match="min_vram_bytes"):
        loader.load(vram_budget=loader.min_vram_bytes - 1)
    assert loader.is_loaded and loader.is_all_resident and pool.is_all_vram

    # 2. Hybrid MoE budget: dense stays 100% resident, leftover goes to HybridPaged SlabPool.
    hyb_budget = (
        loader.dense_vram_bytes
        + (pool.min_vram_bytes(scratch_slots=2) + pool.full_vram_bytes(scratch_slots=2)) // 2
    )
    loader.set_vram_budget(hyb_budget)
    assert loader.is_all_resident and not pool.is_all_vram and pool.max_slots > 0 and loader.vram_bytes <= hyb_budget
    _assert_slab_bytes_intact(loader, groups)

    with loader.slab_views() as sv:
        assert sv[paths[0]] is sv[paths[1]]
        with pytest.raises(RuntimeError, match="slab views"):
            loader.set_vram_budget(None)
        sv[paths[0]].hit_counts[paths[0]].fill_(80)
    loader.promote(max_promotions=2)
    res = loader.rebalance(max_pages=4, min_gain_ratio=1.25)
    assert isinstance(res, RebalanceResult) and res.pages_flipped >= 1 and not res.pools_reloaded
    _assert_slab_bytes_intact(loader, groups)

    # 3. Tight VRAM (`min_vram_bytes`) & `vram_budget=0`: pool -> 0-VRAM mapped-host, dense -> streaming!
    loader.set_vram_budget(loader.min_vram_bytes)
    assert not loader.is_all_resident and loader.pinned_block_count == 0 and pool.max_slots == 0
    assert loader.vram_bytes <= loader.min_vram_bytes
    _assert_slab_bytes_intact(loader, groups)
    _assert_dense_parity(shell, ref, loader, 256)

    loader.load(vram_budget=0)
    assert not loader.is_all_resident and pool.max_slots == 0

    del sv
    loader.unload()
    gc.collect()
    assert loader.vram_bytes == 0 and rt.fake_stats()["live_mapped_allocs"] == 0


def test_model_loader_multi_pool_auto_bucket_and_cross_pool_rebalance() -> None:
    """Incompatible shapes auto-split into 2 SlabPools and cross-pool rebalance shifts VRAM to hot pool."""
    torch.manual_seed(321)
    ref = _MiniMoEModel(dim=256, num_blocks=1, dtype=torch.bfloat16)
    weights: dict[str, Any] = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    # Two different intermediate sizes (256 vs 512) -> automatically 2 distinct SlabPools!
    _, _, e_small = _make_varrow_trellis_experts(
        6, hidden_size=256, intermediate_size=256, widths_pattern=(128,), seed=331
    )
    _, _, e_wide = _make_varrow_trellis_experts(
        6, hidden_size=256, intermediate_size=512, widths_pattern=(128,), seed=332
    )
    groups = {"small_moe": e_small, "wide_moe": e_wide}

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=64 << 20, max_private_bytes=0)
    loader = ModelLoader(
        _MiniMoEModel(256, 1),
        weights,
        host=host,
        device="cpu",
        tickets=TicketRing(rt),
        slab_groups=groups,
        slab_scratch_slots=2,
    )
    assert len(loader.slab_pools) == 2
    p_small, p_wide = loader.slab_pool("small_moe"), loader.slab_pool("wide_moe")
    assert p_small is not p_wide

    # Load at ~50% total pool budget so both pools start HybridPaged.
    mid_budget = (loader.min_vram_bytes + loader.total_bytes) // 2
    loader.load(vram_budget=mid_budget)
    assert loader.is_all_resident and loader.vram_bytes <= mid_budget
    assert not p_small.is_all_vram and not p_wide.is_all_vram
    assert p_small.max_slots > 0 and p_wide.max_slots > 0
    _assert_slab_bytes_intact(loader, groups)

    # Heat wide_moe heavily while small_moe stays cold (0 hits).
    for _ in range(5):
        with loader.slab_views() as sv:
            sv["wide_moe"].hit_counts["wide_moe"].fill_(100)
        loader.promote(max_promotions=0)

    # allow_cross_pool=False or pinned donor performs zero reloads.
    res_no_xp = loader.rebalance(allow_cross_pool=False)
    assert not res_no_xp.pools_reloaded
    res_small = [e for e in range(6) if int(p_small.vram_slot_maps["small_moe"][e].item()) >= 0]
    assert res_small and p_small.pin("small_moe", [res_small[0]]) == 1
    assert not loader.rebalance(allow_cross_pool=True).pools_reloaded
    assert p_small.unpin("small_moe", [res_small[0]]) == 1

    # allow_cross_pool=True shifts VRAM from cold small_moe -> hot wide_moe!
    small_before, wide_before = p_small.vram_bytes, p_wide.vram_bytes
    res_xp = loader.rebalance(allow_cross_pool=True, cross_pool_min_gain_ratio=1.5)
    assert res_xp.pools_reloaded
    assert p_small.vram_bytes < small_before and p_wide.vram_bytes > wide_before
    assert loader.vram_bytes <= mid_budget
    _assert_slab_bytes_intact(loader, groups)

    del sv
    loader.unload()
    gc.collect()
    assert rt.fake_stats()["live_mapped_allocs"] == 0


def test_model_loader_active_scratch_wave_blocks_mutation_without_partial_unload() -> None:
    """Active scratch wave in pool 1 must reject unload/resize/rebalance before mutating pool 0."""
    torch.manual_seed(351)
    ref = _MiniMoEModel(dim=256, num_blocks=1, dtype=torch.bfloat16)
    weights: dict[str, Any] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    _, _, e_small = _make_varrow_trellis_experts(
        6, hidden_size=256, intermediate_size=256, widths_pattern=(128,), seed=352
    )
    _, _, e_wide = _make_varrow_trellis_experts(
        6, hidden_size=256, intermediate_size=512, widths_pattern=(128,), seed=353
    )
    groups = {"small_moe": e_small, "wide_moe": e_wide}

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=64 << 20, max_private_bytes=0)
    loader = ModelLoader(
        _MiniMoEModel(256, 1),
        weights,
        host=host,
        device="cpu",
        tickets=TicketRing(rt),
        slab_groups=groups,
        slab_scratch_slots=2,
    )
    p_small, p_wide = loader.slab_pool("small_moe"), loader.slab_pool("wide_moe")
    loader.load(vram_budget=(loader.min_vram_bytes + loader.total_bytes) // 2)
    cold_ids = [e for e in range(6) if int(p_wide.host_slot_maps["wide_moe"][e].item()) >= 0]
    assert cold_ids and p_small.is_idle and p_wide.is_idle

    # 1. Active scratch wave via ModelLoader.slab_waves() (including before stepping generator).
    with loader.slab_waves("wide_moe", [cold_ids[0]]) as waves:
        with pytest.raises(RuntimeError, match="active"):
            loader.unload()
        assert loader.is_loaded and p_small.is_loaded and p_wide.is_loaded
        w = next(waves)
        assert w.in_scratch and not p_wide.is_idle
        for fn in (
            loader.unload,
            lambda: loader.set_vram_budget(None),
            loader.promote,
            loader.rebalance,
        ):
            with pytest.raises(RuntimeError, match="active"):
                fn()
            assert loader.is_loaded and p_small.is_loaded and p_wide.is_loaded

    # 2. Direct pool.waves() scratch wave on pool 1 must also block loader.unload() before pool 0.
    with p_wide.waves("wide_moe", [cold_ids[0]]) as waves:
        w = next(waves)
        assert w.in_scratch and not p_wide.is_idle
        with pytest.raises(RuntimeError, match="active"):
            loader.unload()
        assert loader.is_loaded and p_small.is_loaded and p_wide.is_loaded

    assert p_small.is_idle and p_wide.is_idle
    _assert_slab_bytes_intact(loader, groups)
    loader.unload()
    gc.collect()
    assert rt.fake_stats()["live_mapped_allocs"] == 0


def test_model_loader_scratch_slots_all_vram_cheaper_than_zero_vram() -> None:
    """When AllVram < ZeroVram (due to slab_scratch_slots), min_vram_bytes & budget=total/0 pick AllVram."""
    torch.manual_seed(361)
    ref = _MiniMoEModel(dim=256, num_blocks=2, dtype=torch.bfloat16)
    weights: dict[str, Any] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    # Small 2-expert mixed-bpw group + 4 scratch slots => ZeroVram scratch exceeds AllVram!
    _, _, e_tiny = _make_varrow_trellis_experts(
        2, hidden_size=256, intermediate_size=256, widths_pattern=(64, 192), seed=362
    )
    # Larger 10-expert group => normal ZeroVram < AllVram.
    _, _, e_big = _make_varrow_trellis_experts(
        10, hidden_size=256, intermediate_size=512, widths_pattern=(128,), seed=363
    )

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=64 << 20, max_private_bytes=0)

    # Single-pool case: AllVram strictly cheaper than ZeroVram.
    loader1 = ModelLoader(
        _MiniMoEModel(256, 2),
        weights,
        host=host,
        device="cpu",
        tickets=TicketRing(rt),
        slab_groups={"tiny": e_tiny},
        slab_scratch_slots=4,
    )
    p_tiny = loader1.slab_pool("tiny")
    zero_vram = int(p_tiny._raw.plan(0, None, 4)["total_vram_bytes"])
    assert p_tiny.full_vram_bytes(scratch_slots=4) < zero_vram
    assert p_tiny.min_vram_bytes(scratch_slots=4) == p_tiny.full_vram_bytes(scratch_slots=4)
    assert loader1.min_vram_bytes <= loader1.total_bytes

    loader1.load(vram_budget=loader1.total_bytes)
    assert loader1.is_all_resident and p_tiny.is_all_vram and loader1.vram_bytes == loader1.total_bytes

    loader1.set_vram_budget(loader1.min_vram_bytes)
    assert p_tiny.is_all_vram and loader1.vram_bytes == loader1.min_vram_bytes

    loader1.set_vram_budget(0)
    assert p_tiny.is_all_vram and loader1.vram_bytes == loader1.min_vram_bytes

    with pytest.raises(ValueError, match="below min_vram_bytes"):
        loader1.set_vram_budget(loader1.min_vram_bytes - 1)
    assert loader1.is_loaded and p_tiny.is_all_vram
    loader1.unload()

    # Mixed 2-pool case: tiny pool (AllVram < ZeroVram) + big pool (ZeroVram < AllVram).
    loader2 = ModelLoader(
        _MiniMoEModel(256, 2),
        weights,
        host=host,
        device="cpu",
        tickets=TicketRing(rt),
        slab_groups={"tiny": e_tiny, "big": e_big},
        slab_scratch_slots=4,
    )
    p0, p1 = loader2.slab_pool("tiny"), loader2.slab_pool("big")
    assert loader2.min_vram_bytes < loader2.total_bytes

    loader2.load(vram_budget=0)
    assert p0.is_all_vram and p1.max_slots == 0 and loader2.vram_bytes == loader2.min_vram_bytes

    loader2.set_vram_budget(loader2.min_vram_bytes)
    assert p0.is_all_vram and p1.max_slots == 0 and loader2.vram_bytes == loader2.min_vram_bytes

    loader2.set_vram_budget(loader2.total_bytes)
    assert p0.is_all_vram and p1.is_all_vram and loader2.vram_bytes == loader2.total_bytes

    loader2.unload()
    gc.collect()
    assert rt.fake_stats()["live_mapped_allocs"] == 0


def _run_gpu_moe_step(
    shell: _MiniMoEModel,
    loader: ModelLoader,
    paths: tuple[str, ...],
    sv: Any,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    ones: torch.Tensor,
    y_out: torch.Tensor,
) -> None:
    h = shell.embed(x)
    for i, blk in enumerate(stream(shell.blocks, loader)):
        h_attn = blk(h)
        ev = sv[paths[i]]
        moe_out = torch.zeros_like(h_attn)
        if ev.vram_views is not None:
            prep = prepare_input(h_attn, ev.vram_views["gate_up"])
            moe_ffn(
                h_attn, ev.vram_views["gate_up"], ev.vram_views["down"],
                topk_ids, topk_w, expert_to_slot=ev.vram_slot_maps[paths[i]],
                prepared_input=prep, out=moe_out,
            )
        else:
            prep = prepare_input(h_attn, ev.host_views["gate_up"])
        if ev.host_views is not None:
            moe_ffn(
                h_attn, ev.host_views["gate_up"], ev.host_views["down"],
                topk_ids, topk_w, expert_to_slot=ev.host_slot_maps[paths[i]],
                prepared_input=prep, out=moe_out, accumulate=ev.vram_views is not None,
            )
        if paths[i] in ev.hit_counts:
            ev.hit_counts[paths[i]].scatter_add_(0, topk_ids.reshape(-1).long(), ones)
        h = h_attn + moe_out
    y_out.copy_(shell.head(h))


def _gpu_reference_output(
    ref: _MiniMoEModel,
    trellis_refs: list[tuple[Any, Any]],
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    ref_gpu = ref.to(device)
    t_refs_gpu = [(gu.to(device), dn.to(device)) for gu, dn in trellis_refs]
    with torch.no_grad():
        hr = ref_gpu.embed(x)
        for i, blk in enumerate(ref_gpu.blocks):
            h_attn = blk(hr)
            hr = h_attn + moe_ffn(h_attn, t_refs_gpu[i][0], t_refs_gpu[i][1], topk_ids, topk_w)
        return ref_gpu.head(hr)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_model_loader_single_budget_mixed_bpw_trellis_graph_and_rebalance(tmp_path: Path) -> None:
    """Live GPU: open_checkpoint -> ModelLoader(slab_paths) -> 1 budget -> HIP Graph + rebalance() -> 0-VRAM."""
    device, dim, num_e = torch.device("cuda:0"), 256, 12
    ref, raw_weights, groups, trellis_refs = _make_dense_and_mixed_ckpt(dim=dim, num_experts=num_e, seed=401)
    paths = tuple(groups.keys())

    export_tensors, export_meta = prepare_quantized_export(
        {
            k: v.wrapper_type.from_storage(dict(v.storage), dict(v.metadata))
            if isinstance(v, QuantizedSpec)
            else v
            for k, v in raw_weights.items()
        }
    )
    ckpt_path = tmp_path / "moe_model.safetensors"
    _write_safetensors(ckpt_path, export_tensors, metadata=export_meta)

    torch.manual_seed(405)
    x = torch.randn((6, dim), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor(
        [[0, 6], [1, 7], [2, 8], [3, 9], [4, 10], [5, 11]], dtype=torch.int32, device=device
    )
    topk_w = torch.full((6, 2), 0.5, dtype=torch.bfloat16, device=device)
    y_ref = _gpu_reference_output(ref, trellis_refs, x, topk_ids, topk_w, device)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)
    shell = _MiniMoEModel(dim, 2)
    loader = ModelLoader(
        shell, open_checkpoint(ckpt_path), host=host, device=device,
        offload=(shell.blocks,), slab_paths=paths, slab_scratch_slots=2,
    )
    assert len(loader.slab_pools) == 1
    pool = loader.slab_pool(paths[0])

    budget = (
        sum(v.nbytes for v in ref.state_dict().values())
        + int(pool.full_vram_bytes(scratch_slots=2) * 0.55)
        + 256 * 1024
    )
    loader.load(vram_budget=budget)
    assert loader.is_all_resident and not pool.is_all_vram and loader.vram_bytes <= budget

    ones, y_out = torch.ones((topk_ids.numel(),), dtype=torch.int32, device=device), torch.empty_like(y_ref)
    cap_stream = torch.cuda.Stream(device=device)
    with loader.slab_views() as sv:
        with torch.cuda.stream(cap_stream):
            _run_gpu_moe_step(shell, loader, paths, sv, x, topk_ids, topk_w, ones, y_out)
        torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream), loader.slab_views() as sv_g:
        _run_gpu_moe_step(shell, loader, paths, sv_g, x, topk_ids, topk_w, ones, y_out)
    torch.cuda.synchronize(device)

    for phase in ("pre-rebalance", "post-rebalance"):
        with loader.slab_views():
            graph.replay()
        torch.cuda.synchronize(device)
        assert (y_out - y_ref).abs().max().item() / max(y_ref.abs().max().item(), 1e-6) <= 2e-2
        if phase == "pre-rebalance":
            res_before = pool.stats()["resident_slots"]
            for _ in range(4):
                with loader.slab_views() as sv_h:
                    sv_h[paths[0]].hit_counts[paths[0]].fill_(2000)
                loader.promote(max_promotions=0)
            reb = loader.rebalance(max_pages=4, min_gain_ratio=1.25)
            assert reb.pages_flipped >= 1 and not reb.pools_reloaded and pool.stats()["resident_slots"] > res_before

    loader.set_vram_budget(0)
    assert not loader.is_all_resident and pool.max_slots == 0
    with loader.slab_views() as sv_zero:
        _run_gpu_moe_step(shell, loader, paths, sv_zero, x, topk_ids, topk_w, ones, y_out)
    torch.cuda.synchronize(device)
    assert (y_out - y_ref).abs().max().item() / max(y_ref.abs().max().item(), 1e-6) <= 2e-2

    del sv, sv_g, sv_h, sv_zero, graph
    loader.unload()
    gc.collect()
