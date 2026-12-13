"""Tests for WeightCache and ModelLoader dense-first WeightCache coordination (CPU + GPU)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from piper_kernels.ops import moe_ffn, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_loader import (
    GpuRuntime,
    HostStore,
    ModelLoader,
    PageCache,
    QuantizedSpec,
    SafetensorsIndex,
    TicketRing,
    WeightCache,
    split_vram_budget,
)
from tests._helpers import (
    GPU,
    make_custom_varrow_trellis_experts as _make_custom_varrow_trellis_experts,
    make_fake_host,
    make_int8_experts as _make_int8_experts,
    make_uniform_trellis as _make_uniform_trellis,
    make_uniform_trellis_experts as _make_uniform_trellis_experts,
    make_varrow_trellis_experts as _make_varrow_trellis_experts,
    save_file,
)


def _fake_host() -> tuple[GpuRuntime, TicketRing, HostStore]:
    return make_fake_host(max_pageable_bytes=0)


def _make_distinct_varrow_trellis_experts(
    num_routed: int = 35,
    *,
    include_shared_outlier: bool = True,
    seed: int = 101,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, list[dict[str, QuantizedSpec]]]:
    """Construct realistic variable-row MoE experts where every expert has distinct 64B-aligned lengths."""
    gu_out, dn_out = 512, 256
    gu_widths: list[torch.Tensor] = []
    dn_widths: list[torch.Tensor] = []
    for e in range(num_routed):
        # Flip 4*k rows from 112B (3.5 bpw) to 128B (4.0 bpw) -> +64B per step, ~8% spread.
        gu_w = torch.full((gu_out,), 112, dtype=torch.int32)
        gu_w[: 8 * (e + 1)] = 128
        dn_w = torch.full((dn_out,), 112, dtype=torch.int32)
        dn_k = (e * 7 + 3) % num_routed
        dn_w[: 4 * (dn_k + 1)] = 128
        gu_widths.append(gu_w)
        dn_widths.append(dn_w)
    if include_shared_outlier:
        # ~1.6x larger 6.0-bpw shared expert -> naturally stays in its own pinned tier.
        gu_widths.append(torch.full((gu_out,), 192, dtype=torch.int32))
        dn_widths.append(torch.full((dn_out,), 192, dtype=torch.int32))
    return _make_custom_varrow_trellis_experts(gu_widths, dn_widths, seed=seed)


# --- Deterministic CPU & FakeTensorMode Tests -------------------------------


def test_weight_cache_all_vram_plain_and_quantized_cpu(tmp_path: Path) -> None:
    torch.manual_seed(1)
    _, ring, host = _fake_host()

    # Plain FileSlice items via parallel HostStore.read_cpu_region.
    raw = {f"e{i}.w": torch.randn((4, 8), dtype=torch.float32) for i in range(6)}
    ckpt = tmp_path / "plain.safetensors"
    save_file(raw, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    bank = WeightCache(host, [{"w": idx[f"e{i}.w"]} for i in range(6)], max_active=2, device="cpu", tickets=ring)
    assert not bank.is_loaded
    assert bank.num_items == 6 and bank.max_active == 2
    assert bank.min_vram_bytes < bank.full_vram_bytes

    with pytest.raises(RuntimeError, match="not loaded"):
        _ = bank.views
    with pytest.raises(ValueError, match="CUDA/ROCm GPU"):
        bank.load(vram_bytes=bank.min_vram_bytes)

    bank.load(vram_bytes=None)
    assert bank.is_loaded and not bank.is_offloaded
    assert bank.vram_bytes == bank.full_vram_bytes and bank.host_bytes == 0
    slots = bank.fetch(torch.tensor([-1, 0, 5, 6], dtype=torch.int32))
    assert slots.tolist() == [-1, 0, 5, -1]
    for i in range(6):
        torch.testing.assert_close(bank.views["w"][i], raw[f"e{i}.w"])

    # No-op rebalance and reset_scores in all-VRAM mode.
    bank.rebalance()
    bank.reset_scores()
    bank.close()
    assert not bank.is_loaded
    with pytest.raises(RuntimeError, match="closed"):
        bank.load()

    # Quantized INT8 + mixed-bitrate Trellis all-VRAM on CPU.
    _, _, i8_exps = _make_int8_experts(4, hidden_size=128, intermediate_size=64, seed=2)
    b_i8 = WeightCache(host, i8_exps, max_active=2, device="cpu", tickets=ring).load()
    assert isinstance(b_i8.views["gate_up"], ConvRotInt8Tensor)
    assert isinstance(b_i8.views["down"], ConvRotInt8Tensor)
    b_i8.close()

    _, _, tr_exps = _make_varrow_trellis_experts(
        4, hidden_size=256, intermediate_size=256, mixed_per_expert=True, seed=3
    )
    b_tr = WeightCache(host, tr_exps, max_active=2, device="cpu", tickets=ring).load()
    assert isinstance(b_tr.views["gate_up"], ConvRotTrellisTensor)
    assert isinstance(b_tr.views["down"], ConvRotTrellisTensor)
    b_tr.close()


def test_weight_cache_offloaded_planning_and_multitier_fake_cuda() -> None:
    """Exercise offloaded SlotCache planning, exact VRAM byte accounting, and multi-tier dispatch."""
    _, ring, host = _fake_host()
    torch.manual_seed(5)
    _, _, i8_exps = _make_int8_experts(8, hidden_size=256, intermediate_size=128, seed=4)
    _, _, tr_exps = _make_varrow_trellis_experts(
        8, hidden_size=256, intermediate_size=256, mixed_per_expert=True, seed=5
    )
    # Uniform single-tier Trellis (all items share one payload length) + asymmetric multi-tier.
    unif_tr = [tr_exps[0]] * 8
    asym_tr = [tr_exps[0], tr_exps[2]] + [tr_exps[1]] * 6

    for items in (i8_exps, unif_tr, tr_exps, asym_tr):
        for mode in ("exclusive", "inclusive"):
            bank = WeightCache(host, items, max_active=2, device="cuda:0", tickets=ring, mode=mode)
            assert bank.min_vram_bytes < bank.full_vram_bytes
            with FakeTensorMode():
                with pytest.raises(ValueError, match="below minimum required"):
                    bank.load(vram_bytes=bank.min_vram_bytes - 1)

                for budget in (
                    bank.min_vram_bytes,
                    (bank.min_vram_bytes + bank.full_vram_bytes) // 2,
                    bank.full_vram_bytes - 1,
                    bank.full_vram_bytes,
                ):
                    bank.load(vram_bytes=budget)
                    assert bank.is_loaded
                    assert bank.is_offloaded == (budget < bank.full_vram_bytes)
                    assert bank.vram_bytes <= budget
                    if budget == bank.full_vram_bytes:
                        assert bank.vram_bytes == bank.full_vram_bytes
                    if bank.is_offloaded:
                        assert bank.host_bytes > 0
                    bank.unload()
            bank.close()

    # Verify dispatch, rebalance, reset_scores, and split_vram_budget exact-min compliance on multi-tier.
    b0 = WeightCache(host, tr_exps, max_active=2, device="cuda:0", tickets=ring)
    b1 = WeightCache(host, asym_tr, max_active=2, device="cuda:0", tickets=ring)
    combined_min = b0.min_vram_bytes + b1.min_vram_bytes
    with FakeTensorMode():
        budgets = split_vram_budget([b0, b1], vram_bytes=combined_min)
        b0.load(vram_bytes=budgets[0])
        b1.load(vram_bytes=budgets[1])
        assert b0.vram_bytes + b1.vram_bytes <= combined_min
        assert isinstance(b0.views["gate_up"], ConvRotTrellisTensor)

        ids = torch.tensor([0, 1, 6, 7], dtype=torch.int32, device="cuda:0")
        slots = b0.fetch(ids)
        assert slots.shape == (4,) and slots.dtype is torch.int32 and slots.device == torch.device("cuda:0")
        b0.rebalance(max_swaps=2)
        b0.reset_scores()
        b0.unload()
        b1.unload()
        assert not b0.is_loaded
    b0.close()
    b1.close()


def test_weight_cache_validation_errors() -> None:
    _, ring, host = _fake_host()
    with pytest.raises(ValueError, match="at least one item"):
        WeightCache(host, [], device="cpu", tickets=ring)
    with pytest.raises(ValueError, match="mode"):
        WeightCache(host, [{"w": torch.zeros(4)}], mode="bad", device="cpu", tickets=ring)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="field keys"):
        WeightCache(host, [{"a": torch.zeros(4)}, {"b": torch.zeros(4)}], device="cpu", tickets=ring)
    with pytest.raises(ValueError, match="decay"):
        WeightCache(host, [{"w": torch.zeros(4)}], decay=0.0, device="cpu", tickets=ring)
    with pytest.raises(TypeError, match="decay"):
        WeightCache(host, [{"w": torch.zeros(4)}], decay=True, device="cpu", tickets=ring)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hysteresis"):
        WeightCache(host, [{"w": torch.zeros(4)}], hysteresis=-0.1, device="cpu", tickets=ring)
    with pytest.raises(TypeError, match="hysteresis"):
        WeightCache(host, [{"w": torch.zeros(4)}], hysteresis=True, device="cpu", tickets=ring)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tier_tolerance"):
        WeightCache(host, [{"w": torch.zeros(4)}], tier_tolerance=-0.05, device="cpu", tickets=ring)
    with pytest.raises(ValueError, match="tier_tolerance"):
        WeightCache(host, [{"w": torch.zeros(4)}], tier_tolerance=float("nan"), device="cpu", tickets=ring)
    with pytest.raises(ValueError, match="tier_tolerance"):
        WeightCache(host, [{"w": torch.zeros(4)}], tier_tolerance=float("inf"), device="cpu", tickets=ring)
    with pytest.raises(TypeError, match="tier_tolerance"):
        WeightCache(host, [{"w": torch.zeros(4)}], tier_tolerance=True, device="cpu", tickets=ring)  # type: ignore[arg-type]

    # Corrupt Trellis row_offsets rejected at registration via validate_cpu_slots.
    _, _, tr_exps = _make_varrow_trellis_experts(2, hidden_size=256, intermediate_size=256, seed=9)
    bad_spec = tr_exps[0]["gate_up"]
    bad_storage = dict(bad_spec.storage)
    bad_storage["row_offsets"] = torch.full_like(bad_storage["row_offsets"], -1)
    tr_exps[0]["gate_up"] = QuantizedSpec(
        wrapper_type=bad_spec.wrapper_type, storage=bad_storage, metadata=bad_spec.metadata
    )
    with pytest.raises(ValueError, match="row_offsets"):
        WeightCache(host, tr_exps, device="cpu", tickets=ring)


def test_weight_cache_boundary_validation_and_atomic_load() -> None:
    """Verify consistent all-VRAM/offload boundary validation, atomic load() errors, and FFI device guard."""
    _, ring, host = _fake_host()
    bank = WeightCache(host, [{"w": torch.randn((32, 32))} for _ in range(8)], max_active=2, device="cpu", tickets=ring)
    bank.load()
    ids = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(TypeError, match="promote"):
        bank.fetch(ids, promote=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decay"):
        bank.fetch(ids, decay=0.0)
    with pytest.raises(TypeError, match="hysteresis"):
        bank.fetch(ids, hysteresis=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hysteresis"):
        bank.rebalance(hysteresis=-1.0)
    with pytest.raises(ValueError, match="below minimum required"):
        bank.load(vram_bytes=1)
    assert bank.is_loaded  # invalid budget must not unload an already-loaded cache
    with pytest.raises(ValueError, match="CUDA/ROCm GPU"):
        bank.load(vram_bytes=bank.min_vram_bytes)
    assert bank.is_loaded  # invalid offload device must not unload an already-loaded cache
    bank.close()

    # Tiny cache where min_vram_bytes == full_vram_bytes reports min_vram_bytes even on CPU.
    tiny = WeightCache(host, [{"w": torch.zeros(4)} for _ in range(4)], max_active=4, device="cpu", tickets=ring)
    assert tiny.min_vram_bytes == tiny.full_vram_bytes
    with pytest.raises(ValueError, match=f"below minimum required \\({tiny.min_vram_bytes}\\)"):
        tiny.load(vram_bytes=tiny.min_vram_bytes - 1)
    tiny.close()

    # split_vram_budget validation (tuple arity, custom Budgetable bounds, empty targets)
    # + HostStore.transfer_region_to_gpu device-type guard.
    class _BadBudgetable:
        min_vram_bytes = -1
        full_vram_bytes = 64

    with pytest.raises(ValueError, match="Budget bound tuple"):
        split_vram_budget([(1, 2, 3)], 10)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="min_vram_bytes"):
        split_vram_budget([_BadBudgetable()], 64)
    with pytest.raises(ValueError, match="vram_bytes"):
        split_vram_budget([], -1)
    with pytest.raises(TypeError, match="vram_bytes"):
        split_vram_budget([], True)  # type: ignore[arg-type]
    assert split_vram_budget([], 0) == []
    with FakeTensorMode():
        fake_cuda = torch.empty((64,), dtype=torch.uint8, device="cuda:0")
        with pytest.raises(ValueError, match="must live on cpu"):
            host.transfer_region_to_gpu([], fake_cuda, [], stream=0, tickets=ring)


def test_split_vram_budget_across_weight_caches_and_page_cache_cpu(tmp_path: Path) -> None:
    """Verify uniform ModelLoader + WeightCache + PageCache budgeting via split_vram_budget."""
    torch.manual_seed(13)

    class _HybridNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 8, bias=False)
            self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(3)])

    raw: dict[str, torch.Tensor] = {
        "embed.weight": torch.randn(8, 8),
        "blocks.0.weight": torch.randn(8, 8),
        "blocks.1.weight": torch.randn(8, 8),
        "blocks.2.weight": torch.randn(8, 8),
    }
    for layer in range(2):
        for e in range(4):
            raw[f"layers.{layer}.experts.{e}.up"] = torch.randn(4, 8)
            raw[f"layers.{layer}.experts.{e}.down"] = torch.randn(8, 4)

    ckpt = tmp_path / "hybrid.safetensors"
    save_file(raw, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    with torch.device("meta"):
        model = _HybridNet()
    _, ring, host = _fake_host()
    loader = ModelLoader(model, idx, host=host, device="cpu", offload=(model.blocks,), tickets=ring)
    assert loader.min_vram_bytes < loader.full_vram_bytes

    caches = [
        WeightCache(
            host,
            [
                {"up": idx[f"layers.{layer}.experts.{e}.up"], "down": idx[f"layers.{layer}.experts.{e}.down"]}
                for e in range(4)
            ],
            max_active=2,
            device="cpu",
            tickets=ring,
        )
        for layer in range(2)
    ]
    kv_specs = {"k": ((16, 2, 16, 32), torch.bfloat16), "v": ((16, 2, 16, 32), torch.bfloat16)}
    kv = PageCache(kv_specs, max_active=2, device="cpu")
    targets = [loader, *caches, kv]

    # None -> all-VRAM; exact combined_min -> minimum offloaded; 0 or < combined_min -> ValueError.
    assert split_vram_budget(targets, None) == [None, None, None, None]
    combined_min = sum(t.min_vram_bytes for t in targets)
    combined_full = sum(t.full_vram_bytes for t in targets)
    assert split_vram_budget(targets, combined_min) == [t.min_vram_bytes for t in targets]
    with pytest.raises(ValueError, match="combined min_vram_bytes"):
        split_vram_budget(targets, 0)
    with pytest.raises(ValueError, match="combined min_vram_bytes"):
        split_vram_budget(targets, combined_min - 1)
    mid = (combined_min + combined_full) // 2
    mid_split = split_vram_budget(targets, mid)
    assert all(b is not None for b in mid_split)
    assert sum(b for b in mid_split if b is not None) == mid

    # Uniform load() across all three primitives + WeightCache context manager / is_closed contract.
    for b, t in zip(split_vram_budget(targets, None), targets, strict=True):
        assert t.load(vram_bytes=b) is t
    assert loader.is_loaded and not loader.is_offloaded and loader.vram_bytes == loader.full_vram_bytes
    assert kv.is_loaded and not kv.is_offloaded and kv.vram_bytes == kv.full_vram_bytes
    assert caches[0].fetch(torch.tensor([0, 3], dtype=torch.int32)).tolist() == [0, 3]
    torch.testing.assert_close(caches[0].views["up"][3], raw["layers.0.experts.3.up"])
    kv.unload()
    for c in caches:
        with c:
            assert not c.is_closed
        assert c.is_closed and not c.is_loaded
        with pytest.raises(RuntimeError, match="closed"):
            with c:
                pass
    loader.unload()


def test_weight_cache_coarse_tier_bucketing_varrow_and_fileslice(tmp_path: Path) -> None:
    """Coarse tier bucketing unblocks distinct variable-row Trellis offload while keeping all-VRAM 0%-padded."""
    _, ring, host = _fake_host()

    # 1. Realistic distinct variable-row MoE (35 distinct routed + 1 large shared outlier, max_active=8).
    _, _, var_exps = _make_distinct_varrow_trellis_experts(num_routed=35, include_shared_outlier=True, seed=110)
    unique_pairs = {
        ((it["gate_up"].storage["bitstreams"].nbytes + 63) & ~63, (it["down"].storage["bitstreams"].nbytes + 63) & ~63)
        for it in var_exps
    }
    assert len(unique_pairs) == len(var_exps) == 36

    bank_exact = WeightCache(host, var_exps, max_active=8, device="cuda:0", tickets=ring, tier_tolerance=0.0)
    assert bank_exact.min_vram_bytes < bank_exact.full_vram_bytes // 2

    bank = WeightCache(host, var_exps, max_active=8, device="cuda:0", tickets=ring)
    assert bank.num_tiers < bank_exact.num_tiers
    assert bank.min_vram_bytes < bank.full_vram_bytes // 2
    bank_exact.close()

    bank2 = WeightCache(host, var_exps, max_active=8, device="cuda:0", tickets=ring)
    half_total = (bank.full_vram_bytes + bank2.full_vram_bytes) // 2
    b0, b1 = split_vram_budget([bank, bank2], vram_bytes=half_total)
    assert b0 is not None and b1 is not None and b0 + b1 == half_total

    with FakeTensorMode():
        for budget in (
            bank.min_vram_bytes,
            (bank.min_vram_bytes + bank.full_vram_bytes) // 2,
            bank.full_vram_bytes - 1,
            bank.full_vram_bytes,
        ):
            bank.load(vram_bytes=budget)
            assert bank.is_loaded and bank.is_offloaded == (budget < bank.full_vram_bytes)
            assert bank.vram_bytes <= budget
            if budget == bank.full_vram_bytes:
                assert bank.vram_bytes == bank.full_vram_bytes and bank.host_bytes == 0
            else:
                assert bank.host_bytes > 0
                slots = bank.fetch(torch.tensor([0, 17, 34, 35], dtype=torch.int32, device="cuda:0"))
                assert slots.shape == (4,) and slots.dtype is torch.int32
                bank.rebalance(max_swaps=2)
            bank.unload()
    bank.close()
    bank2.close()

    # 2. FileSlice-backed variable-row Trellis loads tightly in all-VRAM on CPU with byte-exact bitstreams.
    raw_fs = {
        f"e{e}.{proj}.{sn}": t
        for e, it in enumerate(var_exps[:4])
        for proj in ("gate_up", "down")
        for sn, t in it[proj].storage.items()
        if isinstance(t, torch.Tensor)
    }
    ckpt = tmp_path / "varrow_trellis.safetensors"
    save_file(raw_fs, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    fs_items = [
        {
            proj: QuantizedSpec(
                wrapper_type=ConvRotTrellisTensor,
                storage={sn: idx[f"e{e}.{proj}.{sn}"] for sn in var_exps[e][proj].storage},
                metadata=dict(var_exps[e][proj].metadata),
            )
            for proj in ("gate_up", "down")
        }
        for e in range(4)
    ]
    b_fs = WeightCache(host, fs_items, max_active=2, device="cpu", tickets=ring).load()
    assert b_fs.vram_bytes == b_fs.full_vram_bytes and not b_fs.is_offloaded
    for e in range(4):
        for proj in ("gate_up", "down"):
            view = b_fs.views[proj]
            assert isinstance(view, ConvRotTrellisTensor)
            start = int(view.slot_offsets[e].item())
            ref_bs = raw_fs[f"e{e}.{proj}.bitstreams"]
            assert torch.equal(view.bitstreams[start : start + ref_bs.nbytes], ref_bs)
    b_fs.close()


def test_weight_cache_coarse_tier_preserves_discrete_and_anticorrelated() -> None:
    """Close tiers coalesce within tolerance while widely separated and anti-correlated tiers stay distinct."""
    _, ring, host = _fake_host()

    # Large close-size discrete tiers (4.0 + 4.5 bpw = 12.5% < 15% tol, count > max_active) coalesce into
    # one shared EWMA pool under default tolerance, while the 6.0 bpw outlier stays separate and tol=0 stays exact.
    disc_gu = (
        [torch.full((512,), 128, dtype=torch.int32)] * 12
        + [torch.full((512,), 144, dtype=torch.int32)] * 12
        + [torch.full((512,), 192, dtype=torch.int32)]
    )
    disc_dn = (
        [torch.full((256,), 128, dtype=torch.int32)] * 12
        + [torch.full((256,), 144, dtype=torch.int32)] * 12
        + [torch.full((256,), 192, dtype=torch.int32)]
    )
    _, _, disc_exps = _make_custom_varrow_trellis_experts(disc_gu, disc_dn, seed=111)
    with (
        WeightCache(host, disc_exps, max_active=4, device="cuda:0", tickets=ring) as d_default,
        WeightCache(host, disc_exps, max_active=4, device="cuda:0", tickets=ring, tier_tolerance=0.0) as d_exact,
    ):
        assert d_default.num_tiers == 2 and d_exact.num_tiers == 3
        assert d_default.full_vram_bytes == d_exact.full_vram_bytes
        with FakeTensorMode():
            d_default.load(vram_bytes=d_default.min_vram_bytes)
            d_exact.load(vram_bytes=d_exact.min_vram_bytes)
            assert d_default.vram_bytes <= d_default.min_vram_bytes
            assert d_default.host_bytes > d_exact.host_bytes  # 4.0 bpw padded up to 4.5 bpw in shared pool

    # Widely separated discrete tiers (3.5 + 4.5 bpw = 28.6% > 15% tol) stay separate with 0% padding.
    sep_gu = [torch.full((512,), 112, dtype=torch.int32)] * 12 + [torch.full((512,), 144, dtype=torch.int32)] * 12
    sep_dn = [torch.full((256,), 112, dtype=torch.int32)] * 12 + [torch.full((256,), 144, dtype=torch.int32)] * 12
    _, _, sep_exps = _make_custom_varrow_trellis_experts(sep_gu, sep_dn, seed=113)
    with (
        WeightCache(host, sep_exps, max_active=4, device="cuda:0", tickets=ring) as s_default,
        WeightCache(host, sep_exps, max_active=4, device="cuda:0", tickets=ring, tier_tolerance=0.0) as s_exact,
    ):
        assert s_default.num_tiers == s_exact.num_tiers == 2
        assert s_default.min_vram_bytes == s_exact.min_vram_bytes
        with FakeTensorMode():
            s_default.load(vram_bytes=s_default.min_vram_bytes)
            s_exact.load(vram_bytes=s_exact.min_vram_bytes)
            assert s_default.vram_bytes == s_exact.vram_bytes and s_default.host_bytes == s_exact.host_bytes

    # Distinct total-size anti-correlated extremes ((low gu, high dn) vs (high gu, low dn)) stay separated.
    anti_gu: list[torch.Tensor] = []
    anti_dn: list[torch.Tensor] = []
    for e in range(16):
        g1, d1 = torch.full((512,), 64, dtype=torch.int32), torch.full((256,), 176, dtype=torch.int32)
        g2, d2 = torch.full((512,), 176, dtype=torch.int32), torch.full((256,), 64, dtype=torch.int32)
        g1[: 4 * (e + 1)], d1[: 4 * (e + 1)] = 80, 192
        g2[: 4 * (e + 1)], d2[: 4 * (e + 1)] = 192, 80
        anti_gu.extend((g1, g2))
        anti_dn.extend((d1, d2))
    _, _, anti_exps = _make_custom_varrow_trellis_experts(anti_gu, anti_dn, seed=112)
    with WeightCache(host, anti_exps, max_active=4, device="cuda:0", tickets=ring) as b_anti:
        assert b_anti.min_vram_bytes < b_anti.full_vram_bytes // 2
        with FakeTensorMode():
            b_anti.load(vram_bytes=b_anti.min_vram_bytes)
            assert b_anti.host_bytes < int(b_anti.full_vram_bytes * 1.15)


def test_weight_cache_coalesces_all_close_tiers() -> None:
    """All close-size tiers (not just tiny tiers) coalesce within tier_tolerance while outliers stay separate."""
    _, ring, host = _fake_host()

    # Five large close-size tiers (each count > max_active=4, ~12.5% total spread) + 1 large 6-bpw outlier tier.
    # All five close tiers must coalesce into one pool under default tier_tolerance=0.15 (2 tiers total),
    # while tier_tolerance=0.0 preserves all 6 exact tiers and all-VRAM remains 0%-padded.
    close_counts = (12, 20, 28, 16, 24)
    close_gu: list[torch.Tensor] = []
    close_dn: list[torch.Tensor] = []
    for step, cnt in enumerate(close_counts):
        g = torch.full((512,), 128, dtype=torch.int32)
        d = torch.full((256,), 128, dtype=torch.int32)
        g[: 128 * step] = 144  # 0% .. +12.5% spread across 5 large tiers
        d[: 64 * step] = 144
        close_gu.extend(g.clone() for _ in range(cnt))
        close_dn.extend(d.clone() for _ in range(cnt))
    close_gu.extend(torch.full((512,), 192, dtype=torch.int32) for _ in range(8))
    close_dn.extend(torch.full((256,), 192, dtype=torch.int32) for _ in range(8))
    _, _, close_exps = _make_custom_varrow_trellis_experts(close_gu, close_dn, seed=160)

    with (
        WeightCache(host, close_exps, max_active=4, device="cuda:0", tickets=ring) as b_merged,
        WeightCache(host, close_exps, max_active=4, device="cuda:0", tickets=ring, tier_tolerance=0.0) as b_exact,
    ):
        assert b_merged.num_tiers == 2 and b_exact.num_tiers == 6
        assert b_merged.full_vram_bytes == b_exact.full_vram_bytes


def _recover_three_tier_res(
    bank: WeightCache,
    *,
    g_lo: int,
    g_hi: int,
    d_lo: int,
    d_hi: int,
    pinned_extra: int = 0,
    pinned_gu: int = 0,
    pinned_dn: int = 0,
) -> tuple[int, int, int]:
    """Recover exact per-tier resident counts from public views on a (g_lo,d_lo)/(g_lo,d_hi)/(g_hi,d_hi) bank."""
    gu, dn = bank.views["gate_up"], bank.views["down"]
    assert isinstance(gu, ConvRotTrellisTensor) and isinstance(dn, ConvRotTrellisTensor)
    total_res = int(gu.slot_offsets.shape[0]) - bank.max_active - pinned_extra
    res_gu = int(gu.bitstreams.nbytes) - bank.max_active * g_hi - pinned_gu
    res_dn = int(dn.bitstreams.nbytes) - bank.max_active * d_hi - pinned_dn
    assert (res_gu - total_res * g_lo) % (g_hi - g_lo) == 0
    assert (total_res * d_hi - res_dn) % (d_hi - d_lo) == 0
    r2 = (res_gu - total_res * g_lo) // (g_hi - g_lo)
    r0 = (total_res * d_hi - res_dn) // (d_hi - d_lo)
    return r0, total_res - r0 - r2, r2


def test_weight_cache_allocates_resident_vram_proportionally() -> None:
    """Resident VRAM splits proportionally by tier size without starving large tiers or breaking outlier auto-pin."""
    _, ring, host = _fake_host()

    # Uneven separated tiers (tiny=10, medium=50, large=200) must get proportional resident fractions,
    # never pinning the tiny tier to 100% while starving the large tier.
    c0, c1, c2 = 10, 50, 200
    g_lo, g_hi, d_lo, d_hi = 512 * 64, 512 * 128, 256 * 64, 256 * 128
    uneven_gu = (
        [torch.full((512,), 64, dtype=torch.int32)] * (c0 + c1)
        + [torch.full((512,), 128, dtype=torch.int32)] * c2
    )
    uneven_dn = (
        [torch.full((256,), 64, dtype=torch.int32)] * c0
        + [torch.full((256,), 128, dtype=torch.int32)] * (c1 + c2)
    )
    _, _, uneven_exps = _make_custom_varrow_trellis_experts(uneven_gu, uneven_dn, seed=161)

    for mode in ("exclusive", "inclusive"):
        with WeightCache(host, uneven_exps, max_active=4, device="cuda:0", tickets=ring, mode=mode) as bank:
            assert bank.num_tiers == 3
            with FakeTensorMode():
                span = bank.full_vram_bytes - bank.min_vram_bytes
                # Mid budgets (15% and 40%): all 3 tiers receive matching resident fractions within <= 1 slot.
                for frac in (0.15, 0.40):
                    budget = bank.min_vram_bytes + int(frac * span)
                    bank.load(vram_bytes=budget)
                    assert bank.is_offloaded and bank.vram_bytes <= budget
                    r0, r1, r2 = _recover_three_tier_res(bank, g_lo=g_lo, g_hi=g_hi, d_lo=d_lo, d_hi=d_hi)
                    assert 0 <= r0 < c0 and 0 <= r1 < c1 and 0 <= r2 < c2
                    assert abs(r0 / c0 - r2 / c2) <= 1.0 / c0 + 1e-6
                    assert abs(r1 / c1 - r2 / c2) <= 1.0 / c1 + 1e-6

                # Tight budget (~5 slots): large tier gets the slots instead of over-allocating tiny tier.
                tight = bank.min_vram_bytes + 5 * (g_hi + d_hi)
                bank.load(vram_bytes=tight)
                assert bank.is_offloaded and bank.vram_bytes <= tight
                r0, _, r2 = _recover_three_tier_res(bank, g_lo=g_lo, g_hi=g_hi, d_lo=d_lo, d_hi=d_hi)
                assert r0 == 0 and r2 >= 3

                # Near-full budget stays offloaded with at least 1 host item and respects hard cap.
                near_full = bank.full_vram_bytes - 1
                bank.load(vram_bytes=near_full)
                assert bank.is_offloaded and bank.vram_bytes <= near_full and bank.host_bytes > 0

    # Adding 1 oversized 6-bpw outlier (192B/row, max_active=8) auto-pins it to shrink scratch while
    # the 3 uneven offloadable tiers still split remaining resident VRAM proportionally.
    _, _, with_outlier = _make_custom_varrow_trellis_experts(
        [*uneven_gu, torch.full((512,), 192, dtype=torch.int32)],
        [*uneven_dn, torch.full((256,), 192, dtype=torch.int32)],
        seed=162,
    )
    with WeightCache(host, with_outlier, max_active=8, device="cuda:0", tickets=ring) as b_out:
        assert b_out.num_tiers == 4
        with FakeTensorMode():
            budget = b_out.min_vram_bytes + int(0.25 * (b_out.full_vram_bytes - b_out.min_vram_bytes))
            b_out.load(vram_bytes=budget)
            assert b_out.is_offloaded and b_out.vram_bytes <= budget
            r0, r1, r2 = _recover_three_tier_res(
                b_out, g_lo=g_lo, g_hi=g_hi, d_lo=d_lo, d_hi=d_hi,
                pinned_extra=1, pinned_gu=512 * 192, pinned_dn=256 * 192,
            )
            assert 0 < r0 < c0 and 0 < r1 < c1 and 0 < r2 < c2
            assert abs(r0 / c0 - r2 / c2) <= 1.0 / c0 + 1e-6
            assert abs(r1 / c1 - r2 / c2) <= 1.0 / c1 + 1e-6


def test_weight_cache_per_projection_tiers_and_wave_contracts() -> None:
    """Per-projection slabs keep distinct (gu, dn) ratios 0%-padded and wave APIs validate cleanly."""
    _, ring, host = _fake_host()

    # (128B gu, 192B dn) and (160B gu, 128B dn) total 114,688B each, yet keep distinct exact tiers at tol=0
    # so per-projection TieredSlabs stay 0%-padded with static slot_offsets (no hidden _sub_offsets metadata).
    gu_w = [torch.full((512,), 128, dtype=torch.int32)] * 4 + [torch.full((512,), 160, dtype=torch.int32)] * 4
    dn_w = [torch.full((256,), 192, dtype=torch.int32)] * 4 + [torch.full((256,), 128, dtype=torch.int32)] * 4
    _, _, exps = _make_custom_varrow_trellis_experts(gu_w, dn_w, seed=130)

    def _assert_bitstreams(bank: WeightCache, items: list[dict[str, QuantizedSpec]]) -> None:
        for e, item in enumerate(items):
            for proj in ("gate_up", "down"):
                view = bank.views[proj]
                assert isinstance(view, ConvRotTrellisTensor)
                ref_bs = item[proj].storage["bitstreams"]
                assert isinstance(ref_bs, torch.Tensor)
                start = int(view.slot_offsets[e].item())
                assert torch.equal(view.bitstreams[start : start + ref_bs.nbytes], ref_bs)

    b_cpu = WeightCache(host, exps, max_active=2, device="cpu", tickets=ring, tier_tolerance=0.0)
    assert b_cpu.num_tiers == 2
    b_cpu.load(vram_bytes=None)
    _assert_bitstreams(b_cpu, exps)

    # Equal total-byte mixed (gu, dn) pays zero extra sub-offset metadata vs. uniform (gu, dn).
    unif_exps = exps[:4] + exps[:4]
    b_unif = WeightCache(host, unif_exps, max_active=2, device="cpu", tickets=ring, tier_tolerance=0.0)
    assert b_unif.num_tiers == 1 and b_unif.full_vram_bytes == b_cpu.full_vram_bytes
    b_unif.load(vram_bytes=None)
    _assert_bitstreams(b_unif, unif_exps)
    b_unif.close()
    req_cpu = torch.tensor([[0, 4]], dtype=torch.int32)
    assert b_cpu.plan_waves(req_cpu) is None
    waves = list(b_cpu.iter_waves(req_cpu))
    assert len(waves) == 1 and waves[0][1] is False and torch.equal(waves[0][0], b_cpu.slot_map)
    b_cpu.clear_scratch()
    with pytest.raises(RuntimeError, match="all-VRAM"):
        b_cpu.stage_wave(None, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decay"):
        b_cpu.plan_waves(req_cpu, decay=0.0)
    with pytest.raises(TypeError, match="update_stats"):
        b_cpu.plan_waves(req_cpu, update_stats=1)  # type: ignore[arg-type]
    b_cpu.close()

    # FakeTensorMode offloaded wave planning, staging, and clear_scratch on a 3-tier bank.
    gu_w2 = gu_w + [torch.full((512,), 96, dtype=torch.int32)] * 6
    dn_w2 = dn_w + [torch.full((256,), 96, dtype=torch.int32)] * 6
    _, _, exps2 = _make_custom_varrow_trellis_experts(gu_w2, dn_w2, seed=131)
    b_gpu = WeightCache(host, exps2, max_active=2, device="cuda:0", tickets=ring, tier_tolerance=0.0)
    assert b_gpu.num_tiers == 3
    with FakeTensorMode():
        b_gpu.load(vram_bytes=(b_gpu.min_vram_bytes + b_gpu.full_vram_bytes) // 2)
        req_f = torch.empty((16, 4), dtype=torch.int32, device="cuda:0")
        plan = b_gpu.plan_waves(req_f, update_stats=True)
        assert plan is not None
        assert plan.miss_items.shape == (14,) and plan.num_misses.shape == (1,)
        w0 = b_gpu.stage_wave(plan, 0)
        assert w0.shape == (14,) and w0.dtype is torch.int32
        b_gpu.clear_scratch()
        b_gpu.unload()
    b_gpu.close()


def test_weight_cache_resident_only_tier_excluded_from_scratch_stride() -> None:
    """Oversized 100%-resident tiers (host_count == 0) must not inflate offloaded scratch slots."""
    _, ring, host = _fake_host()

    # 32 smaller routed experts (112B/row) + oversized 6-bit shared expert(s) (192B/row) at max_active=16.
    # Pinning the 1-2 oversized item(s) permanently in VRAM drops scratch from 16 * 192B-tier to 16 * 112B-tier.
    routed_gu = [torch.full((512,), 112, dtype=torch.int32)] * 32
    routed_dn = [torch.full((256,), 112, dtype=torch.int32)] * 32
    _, _, routed_exps = _make_custom_varrow_trellis_experts(routed_gu, routed_dn, seed=150)

    shared_gu = [torch.full((512,), 192, dtype=torch.int32)]
    shared_dn = [torch.full((256,), 192, dtype=torch.int32)]
    _, _, with_one_shared = _make_custom_varrow_trellis_experts(
        routed_gu + shared_gu, routed_dn + shared_dn, seed=151
    )
    _, _, with_two_shared = _make_custom_varrow_trellis_experts(
        routed_gu + shared_gu * 2, routed_dn + shared_dn * 2, seed=152
    )

    routed_pay = (
        routed_exps[0]["gate_up"].storage["bitstreams"].nbytes
        + routed_exps[0]["down"].storage["bitstreams"].nbytes
    )
    shared_pay = (
        with_one_shared[-1]["gate_up"].storage["bitstreams"].nbytes
        + with_one_shared[-1]["down"].storage["bitstreams"].nbytes
    )
    assert shared_pay > int(routed_pay * 1.5)

    for mode in ("exclusive", "inclusive"):
        b_routed = WeightCache(host, routed_exps, max_active=16, device="cuda:0", tickets=ring, mode=mode)
        b_one = WeightCache(host, with_one_shared, max_active=16, device="cuda:0", tickets=ring, mode=mode)
        b_two = WeightCache(host, with_two_shared, max_active=16, device="cuda:0", tickets=ring, mode=mode)
        b_small = WeightCache(host, with_two_shared, max_active=2, device="cuda:0", tickets=ring, mode=mode)
        try:
            # Adding 1 (or 2) oversized always-resident shared expert(s) must add ~1x (or ~2x) shared payload,
            # NOT +16 * (shared_pay - routed_pay) scratch bloat.
            bloat_if_unfixed = 16 * (shared_pay - routed_pay)
            delta_one = b_one.min_vram_bytes - b_routed.min_vram_bytes
            delta_two = b_two.min_vram_bytes - b_routed.min_vram_bytes
            assert delta_one < shared_pay + bloat_if_unfixed // 4
            assert delta_two < 2 * shared_pay + bloat_if_unfixed // 4

            with FakeTensorMode():
                for bank in (b_one, b_two):
                    bank.load(vram_bytes=bank.min_vram_bytes)
                    assert bank.is_offloaded and bank.vram_bytes <= bank.min_vram_bytes
                    assert bank.host_bytes > 0
                    # Host slab must not carry copies of the 100%-resident shared tier.
                    expected_max_host = 32 * (routed_pay + 65_536)
                    assert bank.host_bytes < expected_max_host
                    slots = bank.fetch(torch.tensor([0, 31, bank.num_items - 1], dtype=torch.int32, device="cuda:0"))
                    assert slots.shape == (3,)
                    bank.unload()

                # When max_active is small (2), pinning a 2-item oversized tier costs net positive VRAM
                # at min_vram_bytes, yet a tight mid-budget should still cross the whole-tier pin hump.
                pin_budget = b_small.min_vram_bytes + 2 * shared_pay - 2 * (shared_pay - routed_pay) + 65_536
                b_small.load(vram_bytes=pin_budget)
                assert b_small.is_offloaded and b_small.vram_bytes <= pin_budget
                # Both oversized items are pinned -> host slab only carries the 32 routed experts.
                assert b_small.host_bytes < 32 * (routed_pay + 65_536)
                b_small.unload()
        finally:
            b_routed.close()
            b_one.close()
            b_two.close()
            b_small.close()


def test_weight_cache_fetch_and_waves_zero_extra_offset_sync_ops() -> None:
    """Offloaded mixed-bitrate fetch(), stage_wave(), and rebalance() dispatch zero PyTorch offset-sync ops."""
    _, ring, host = _fake_host()
    _, _, exps = _make_distinct_varrow_trellis_experts(num_routed=12, include_shared_outlier=True, seed=155)
    bank = WeightCache(host, exps, max_active=4, device="cuda:0", tickets=ring)

    def _profile_ops(fn: Callable[[], object]) -> set[str]:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            fn()
        return {e.key for e in prof.key_averages()}

    try:
        with FakeTensorMode():
            bank.load(vram_bytes=(bank.min_vram_bytes + bank.full_vram_bytes) // 2)
            ids = torch.empty((1, 4), dtype=torch.int32, device="cuda:0")

            fetch_ops = _profile_ops(lambda: bank.fetch(ids))
            assert "piper_kernels::cache_ewma_fetch_" in fetch_ops
            # Only FakeTensor output allocation (empty/empty_strided/detach) is allowed; no add/copy_/view sync ops.
            assert {k for k in fetch_ops if k.startswith("aten::")} <= {
                "aten::empty",
                "aten::empty_strided",
                "aten::detach",
            }

            rebal_ops = _profile_ops(lambda: bank.rebalance(max_swaps=2))
            assert "piper_kernels::cache_ewma_rebalance_" in rebal_ops
            assert not {k for k in rebal_ops if k.startswith("aten::")}

            plan = bank.plan_waves(ids, update_stats=False)
            assert plan is not None
            wave_out = torch.empty((bank.num_items,), dtype=torch.int32, device="cuda:0")
            wave_ops = _profile_ops(lambda: bank.stage_wave(plan, 0, out=wave_out))
            assert "piper_kernels::cache_stage_wave_" in wave_ops
            assert not {k for k in wave_ops if k.startswith("aten::")}
            db_ops = _profile_ops(lambda: bank.stage_wave(plan, 1, out=wave_out, double_buffer=True))
            assert "piper_kernels::cache_stage_wave_" in db_ops
            assert not {k for k in db_ops if k.startswith("aten::")}
            bank.unload()
    finally:
        bank.close()


def test_weight_cache_double_buffer_wave_contracts() -> None:
    """Ping-pong double_buffer wave staging validates bool/even-scratch contracts on CPU & FakeTensorMode."""
    _, ring, host = _fake_host()
    items = [{"w": torch.randn((16, 16))} for _ in range(8)]

    # All-VRAM CPU: double_buffer=True yields Wave 0 cleanly (even with odd max_active); non-bool raises TypeError.
    with WeightCache(host, items, max_active=3, device="cpu", tickets=ring).load() as b_cpu:
        req_cpu = torch.tensor([[0, 1]], dtype=torch.int32)
        waves = list(b_cpu.iter_waves(req_cpu, double_buffer=True))
        assert len(waves) == 1 and waves[0][1] is False and torch.equal(waves[0][0], b_cpu.slot_map)
        with pytest.raises(TypeError, match="double_buffer"):
            next(b_cpu.iter_waves(req_cpu, double_buffer=1))  # type: ignore[arg-type]

    # Offloaded FakeTensorMode: even max_active >= 2 succeeds; odd/1 max_active and non-bool fail upfront.
    with WeightCache(host, items, max_active=4, device="cuda:0", tickets=ring) as b_even:
        with FakeTensorMode():
            b_even.load(vram_bytes=b_even.min_vram_bytes)
            req = torch.empty((2, 4), dtype=torch.int32, device="cuda:0")
            plan = b_even.plan_waves(req, update_stats=False)
            assert plan is not None
            wm0 = torch.empty((8,), dtype=torch.int32, device="cuda:0")
            wm1 = torch.empty((8,), dtype=torch.int32, device="cuda:0")
            assert b_even.stage_wave(plan, 0, out=wm0, double_buffer=True) is wm0
            assert b_even.stage_wave(plan, 1, out=wm1, double_buffer=True) is wm1
            with pytest.raises(TypeError, match="double_buffer"):
                b_even.stage_wave(plan, 0, double_buffer=1)  # type: ignore[arg-type]

    for bad_active in (1, 3):
        with WeightCache(host, items, max_active=bad_active, device="cuda:0", tickets=ring) as b_odd:
            with FakeTensorMode():
                b_odd.load(vram_bytes=b_odd.min_vram_bytes)
                req = torch.empty((2, 2), dtype=torch.int32, device="cuda:0")
                plan = b_odd.plan_waves(req, update_stats=False)
                assert plan is not None
                with pytest.raises(ValueError, match="even"):
                    b_odd.stage_wave(plan, 0, double_buffer=True)
                with pytest.raises(ValueError, match="even"):
                    next(b_odd.iter_waves(req, double_buffer=True))


def test_weight_cache_pinned_items_validation_and_all_pinned() -> None:
    """Validate pinned_items boundary checks and all-pinned -> all-VRAM budgeting."""
    _, ring, host = _fake_host()
    items = [{"w": torch.randn((16, 16))} for _ in range(8)]

    for bad_type in ("01", b"01", {0}, [True]):
        with pytest.raises(TypeError, match="pinned_items"):
            WeightCache(host, items, max_active=2, device="cpu", tickets=ring, pinned_items=bad_type)  # type: ignore[arg-type]
    for bad_val in ([-1], [8], [2, 2]):
        with pytest.raises(ValueError, match="pinned_items"):
            WeightCache(host, items, max_active=2, device="cpu", tickets=ring, pinned_items=bad_val)

    # Empty pinned_items matches None; dense pinned_items stays resident and isolates host slab.
    with (
        WeightCache(host, items, max_active=2, device="cuda:0", tickets=ring, pinned_items=()) as b_empty,
        WeightCache(host, items, max_active=2, device="cuda:0", tickets=ring) as b_none,
        WeightCache(host, items, max_active=2, device="cuda:0", tickets=ring, pinned_items=[5, 1]) as b_dense,
        WeightCache(host, items, max_active=2, device="cpu", tickets=ring, pinned_items=range(8)) as b_all,
    ):
        assert b_empty.min_vram_bytes == b_none.min_vram_bytes and b_empty.num_tiers == 1
        assert b_dense.num_tiers == 2 and b_dense.min_vram_bytes < b_dense.full_vram_bytes
        with FakeTensorMode():
            b_dense.load(vram_bytes=b_dense.min_vram_bytes)
            assert b_dense.is_offloaded and b_dense.vram_bytes <= b_dense.min_vram_bytes
            assert b_dense.views["w"].shape[0] == 4  # 2 pinned resident + 2 scratch
            assert b_dense.host_bytes == 6 * 16 * 16 * 4  # only 6 unpinned items on host

        assert b_all.min_vram_bytes == b_all.full_vram_bytes
        assert split_vram_budget([b_all], b_all.full_vram_bytes) == [None]
        with pytest.raises(ValueError, match="below minimum required"):
            b_all.load(vram_bytes=b_all.full_vram_bytes - 1)
        b_all.load(vram_bytes=b_all.full_vram_bytes)
        assert not b_all.is_offloaded and b_all.vram_bytes == b_all.full_vram_bytes and b_all.host_bytes == 0


def test_weight_cache_pinned_items_zero_padded_and_small_scratch() -> None:
    """Mixed-bitrate pinned items pack 0%-padded in 1 pinned tier and leave scratch sized from routed tiers only."""
    _, ring, host = _fake_host()

    # 32 routed 3.5-bpw experts (112B/row) + 10 oversized mixed-bitrate pinned experts (5x 160B + 5x 192B).
    # At max_active=4, 10 oversized items would NOT be auto-pinned by _compute_base_offload_plan alone.
    routed_gu = [torch.full((512,), 112, dtype=torch.int32)] * 32
    routed_dn = [torch.full((256,), 112, dtype=torch.int32)] * 32
    pin_gu = [torch.full((512,), 160, dtype=torch.int32)] * 5 + [torch.full((512,), 192, dtype=torch.int32)] * 5
    pin_dn = [torch.full((256,), 160, dtype=torch.int32)] * 5 + [torch.full((256,), 192, dtype=torch.int32)] * 5
    _, _, exps = _make_custom_varrow_trellis_experts(routed_gu + pin_gu, routed_dn + pin_dn, seed=175)

    exact_pin_gu = 5 * (512 * 160) + 5 * (512 * 192)
    exact_pin_dn = 5 * (256 * 160) + 5 * (256 * 192)
    routed_gu_stride, routed_dn_stride = 512 * 112, 256 * 112
    pinned_ids = tuple(range(32, 42))

    for mode in ("exclusive", "inclusive"):
        for tol in (0.15, 0.0):
            with WeightCache(
                host, exps, max_active=4, device="cuda:0", tickets=ring,
                mode=mode, tier_tolerance=tol, pinned_items=pinned_ids,
            ) as bank:
                # 1 routed tier + 1 single 0%-padded pinned tier (even at tol=0 with 2 distinct pinned bitrates).
                assert bank.num_tiers == 2
                with FakeTensorMode():
                    bank.load(vram_bytes=bank.min_vram_bytes)
                    assert bank.is_offloaded and bank.vram_bytes <= bank.min_vram_bytes
                    gu, dn = bank.views["gate_up"], bank.views["down"]
                    assert isinstance(gu, ConvRotTrellisTensor) and isinstance(dn, ConvRotTrellisTensor)
                    assert int(gu.slot_offsets.shape[0]) == 10 + 4  # 10 pinned resident + 4 scratch
                    # Exact 0%-padded pinned bitstreams + routed-only scratch (112B/row, NOT 192B/row).
                    assert int(gu.bitstreams.nbytes) == exact_pin_gu + 4 * routed_gu_stride
                    assert int(dn.bitstreams.nbytes) == exact_pin_dn + 4 * routed_dn_stride
                    # Host slab carries only the 32 routed experts (0 pinned items on host).
                    assert bank.host_bytes < 32 * (routed_gu_stride + routed_dn_stride + 32_768)

                    for budget in ((bank.min_vram_bytes + bank.full_vram_bytes) // 2, bank.full_vram_bytes - 1):
                        bank.load(vram_bytes=budget)
                        assert bank.is_offloaded and bank.vram_bytes <= budget and bank.host_bytes > 0
                    bank.load(vram_bytes=bank.full_vram_bytes)
                    assert not bank.is_offloaded and bank.vram_bytes == bank.full_vram_bytes and bank.host_bytes == 0


# --- Live GPU (NVIDIA CUDA / AMD ROCm) Hardware Tests -----------------------


@GPU
@pytest.mark.parametrize("mode", ["exclusive", "inclusive"])
@pytest.mark.parametrize("kind", ["int8", "trellis_uniform", "trellis_mixed"])
def test_gpu_weight_cache_offloaded_moe_ffn_parity_and_rebalance(mode: str, kind: str) -> None:
    """Offloaded WeightCache -> fetch() -> moe_ffn matches all-VRAM reference bit-for-bit."""
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    num_e, hidden, inter = 12, 256, 256
    if kind == "int8":
        ref_gu, ref_dn, exps = _make_int8_experts(num_e, hidden_size=hidden, intermediate_size=inter, seed=50)
    elif kind == "trellis_uniform":
        ref_gu, ref_dn, exps = _make_varrow_trellis_experts(
            num_e, hidden_size=hidden, intermediate_size=inter, mixed_per_expert=False, seed=51
        )
    else:
        ref_gu, ref_dn, exps = _make_varrow_trellis_experts(
            num_e, hidden_size=hidden, intermediate_size=inter, mixed_per_expert=True, seed=52
        )

    ref_gu_dev = ref_gu.to(device)
    ref_dn_dev = ref_dn.to(device)
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)

    # Offloaded hybrid budget (~50% between min_vram_bytes and full_vram_bytes) + pure-scratch min budget.
    bank = WeightCache(host, exps, max_active=2, device=device, mode=mode)  # type: ignore[arg-type]
    budgets = (bank.min_vram_bytes, (bank.min_vram_bytes + bank.full_vram_bytes) // 2)

    for budget in budgets:
        bank.load(vram_bytes=budget)
        assert bank.is_offloaded
        assert bank.vram_bytes <= budget
        assert bank.host_bytes > 0

        x = torch.randn((1, hidden), dtype=torch.bfloat16, device=device)
        topk_w = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)
        steps = [
            [0, 1],
            [10, 11],  # cold misses -> scratch / promote
            [10, 11],  # bursty repeat -> persistent scratch / resident hit!
            [5, 8],
            [9, 2],
            [10, 11],
            [3, 7],
            [11, 4],
        ]
        with torch.inference_mode():
            for pair in steps:
                ids = torch.tensor([pair], dtype=torch.int32, device=device)
                y_ref = moe_ffn(x, ref_gu_dev, ref_dn_dev, ids, topk_w)
                slot_ids = bank.fetch(ids)
                y = moe_ffn(x, bank.views["gate_up"], bank.views["down"], slot_ids, topk_w)
                assert torch.equal(y, y_ref), f"mismatch for {kind}/{mode}/budget={budget} pair={pair}"
            bank.rebalance(max_swaps=2)
            # Verify exact parity after rebalance too!
            for pair in ([10, 11], [0, 7], [6, 9]):
                ids = torch.tensor([pair], dtype=torch.int32, device=device)
                y_ref = moe_ffn(x, ref_gu_dev, ref_dn_dev, ids, topk_w)
                slot_ids = bank.fetch(ids)
                y = moe_ffn(x, bank.views["gate_up"], bank.views["down"], slot_ids, topk_w)
                assert torch.equal(y, y_ref)
            bank.reset_scores()
        bank.unload()
    bank.close()


@GPU
def test_gpu_weight_cache_offloaded_compile_and_graph_replay() -> None:
    """Verify offloaded WeightCache fetch + moe_ffn under torch.compile(fullgraph=True) and CUDA/HIP Graph."""
    device = torch.device("cuda:0")
    torch.manual_seed(61)
    num_e, hidden, inter = 8, 256, 256
    ref_gu, ref_dn, exps = _make_int8_experts(num_e, hidden_size=hidden, intermediate_size=inter, seed=62)
    ref_gu_dev = ref_gu.to(device)
    ref_dn_dev = ref_dn.to(device)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    bank = WeightCache(host, exps, max_active=2, device=device)
    mid = (bank.min_vram_bytes + bank.full_vram_bytes) // 2
    bank.load(vram_bytes=mid)
    assert bank.is_offloaded

    x = torch.randn((1, hidden), dtype=torch.bfloat16, device=device)
    topk_w = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)

    # 1. torch.compile(fullgraph=True)
    @torch.compile(fullgraph=True)
    def _compiled_step(inp: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        slots = bank.fetch(ids)
        return moe_ffn(inp, bank.views["gate_up"], bank.views["down"], slots, w)

    with torch.inference_mode():
        for pair in ([0, 7], [6, 1], [5, 4]):
            ids = torch.tensor([pair], dtype=torch.int32, device=device)
            y_ref = moe_ffn(x, ref_gu_dev, ref_dn_dev, ids, topk_w)
            y = _compiled_step(x, ids, topk_w)
            assert torch.equal(y, y_ref)

        # 2. CUDA/HIP Graph capture + multi-replay
        ids_buf = torch.tensor([[0, 7]], dtype=torch.int32, device=device)
        out_buf = torch.empty((1, hidden), dtype=torch.bfloat16, device=device)

        def _graph_body() -> None:
            slots = bank.fetch(ids_buf)
            out_buf.copy_(moe_ffn(x, bank.views["gate_up"], bank.views["down"], slots, topk_w))

        _graph_body()
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _graph_body()

        for pair in ([7, 2], [3, 6], [6, 3], [1, 5]):
            ids_buf.copy_(torch.tensor([pair], dtype=torch.int32, device=device))
            g.replay()
            torch.cuda.synchronize(device)
            y_ref = moe_ffn(x, ref_gu_dev, ref_dn_dev, ids_buf, topk_w)
            assert torch.equal(out_buf, y_ref)

    bank.close()


@GPU
def test_gpu_dense_first_split_vram_budget_weight_and_page_caches(tmp_path: Path) -> None:
    """Verify dense-first ModelLoader + split_vram_budget across offloaded WeightCaches and PageCache on GPU."""
    device = torch.device("cuda:0")
    torch.manual_seed(71)

    class _MiniMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(16, 16, bias=False)
            self.blocks = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(2)])

    raw: dict[str, torch.Tensor] = {
        "embed.weight": torch.randn(16, 16),
        "blocks.0.weight": torch.randn(16, 16),
        "blocks.1.weight": torch.randn(16, 16),
    }
    for layer in range(2):
        for e in range(8):
            raw[f"L{layer}.experts.{e}.w"] = torch.randn(32, 32)
    ckpt = tmp_path / "gpu_hybrid.safetensors"
    save_file(raw, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    with torch.device("meta"):
        model = _MiniMoE()
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    loader = ModelLoader(model, idx, host=host, device=device, offload=(model.blocks,))
    loader.load(vram_bytes=None)

    caches = [
        WeightCache(host, [{"w": idx[f"L{layer}.experts.{e}.w"]} for e in range(8)], max_active=2, device=device)
        for layer in range(2)
    ]
    kv_specs = {"k": ((16, 2, 16, 64), torch.bfloat16), "v": ((16, 2, 16, 64), torch.bfloat16)}
    kv = PageCache(kv_specs, max_active=2, device=device)

    combined_min = sum(c.min_vram_bytes for c in caches) + kv.min_vram_bytes
    combined_full = sum(c.full_vram_bytes for c in caches) + kv.full_vram_bytes
    rem_budget = (combined_min + combined_full) // 2
    b0, b1, b_kv = split_vram_budget([caches[0], caches[1], kv], rem_budget)

    caches[0].load(vram_bytes=b0)
    caches[1].load(vram_bytes=b1)
    kv.load(vram_bytes=b_kv)
    assert caches[0].is_offloaded and caches[1].is_offloaded and kv.is_offloaded
    assert caches[0].vram_bytes + caches[1].vram_bytes + kv.vram_bytes <= rem_budget

    with torch.inference_mode():
        slots = caches[0].fetch(torch.tensor([0, 7], dtype=torch.int32, device=device)).to(torch.int64)
        torch.testing.assert_close(caches[0].views["w"][slots[1]].cpu(), raw["L0.experts.7.w"])
        caches[0].rebalance()

    # Reload caches and PageCache to full VRAM seamlessly.
    for c in caches:
        c.load(vram_bytes=None)
        assert not c.is_offloaded
    kv.load(vram_bytes=None)
    assert not kv.is_offloaded and kv.vram_bytes == kv.full_vram_bytes
    with torch.inference_mode():
        s = caches[1].fetch(torch.tensor([5], dtype=torch.int32, device=device))
        torch.testing.assert_close(caches[1].views["w"][int(s[0].item())].cpu(), raw["L1.experts.5.w"])

    kv.unload()
    for c in caches:
        c.close()
    loader.unload()


@GPU
@pytest.mark.parametrize("mode", ["exclusive", "inclusive"])
def test_gpu_weight_cache_distinct_varrow_trellis_moe_ffn_parity(mode: str) -> None:
    """Distinct variable-row Trellis experts offload cleanly with bit-exact moe_ffn parity and graph safety."""
    device = torch.device("cuda:0")
    torch.manual_seed(120)
    ref_gu, ref_dn, exps = _make_distinct_varrow_trellis_experts(num_routed=35, include_shared_outlier=True, seed=121)
    ref_gu_dev = ref_gu.to(device)
    ref_dn_dev = ref_dn.to(device)
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)

    bank = WeightCache(host, exps, max_active=8, device=device, mode=mode)  # type: ignore[arg-type]
    assert bank.min_vram_bytes < bank.full_vram_bytes // 2

    x = torch.randn((1, 256), dtype=torch.bfloat16, device=device)
    topk_w = torch.full((1, 8), 0.125, dtype=torch.bfloat16, device=device)
    waves = [
        [0, 1, 2, 3, 4, 5, 6, 35],  # smallest routed + pinned shared outlier
        [34, 33, 32, 31, 30, 29, 28, 35],  # largest routed + pinned shared outlier
        [0, 5, 11, 17, 23, 29, 34, 35],  # full spread across bucketed sizes
        [34, 33, 32, 31, 30, 29, 28, 35],  # repeat hot wave
        [2, 7, 13, 19, 25, 31, 1, 35],
    ]

    # Verify all-VRAM (0% padding), pure-scratch min offloaded, and hybrid offloaded parity.
    for budget in (None, bank.min_vram_bytes, (bank.min_vram_bytes + bank.full_vram_bytes) // 2):
        bank.load(vram_bytes=budget)
        if budget is None:
            assert not bank.is_offloaded and bank.vram_bytes == bank.full_vram_bytes
        else:
            assert bank.is_offloaded and bank.vram_bytes <= budget and bank.host_bytes > 0

        with torch.inference_mode():
            for wave in waves:
                ids = torch.tensor([wave], dtype=torch.int32, device=device)
                y_ref = moe_ffn(x, ref_gu_dev, ref_dn_dev, ids, topk_w)
                slot_ids = bank.fetch(ids)
                y = moe_ffn(x, bank.views["gate_up"], bank.views["down"], slot_ids, topk_w)
                assert torch.equal(y, y_ref), f"mismatch mode={mode} budget={budget} wave={wave}"
            bank.rebalance(max_swaps=4)
            for wave in ([34, 33, 32, 31, 30, 29, 28, 35], [0, 8, 16, 24, 32, 3, 19, 35]):
                ids = torch.tensor([wave], dtype=torch.int32, device=device)
                y_ref = moe_ffn(x, ref_gu_dev, ref_dn_dev, ids, topk_w)
                slot_ids = bank.fetch(ids)
                y = moe_ffn(x, bank.views["gate_up"], bank.views["down"], slot_ids, topk_w)
                assert torch.equal(y, y_ref), f"post-rebalance mismatch mode={mode} budget={budget} wave={wave}"

            # Verify CUDA/HIP Graph capture + multi-replay on the hybrid offloaded tier layout.
            if budget is not None and budget > bank.min_vram_bytes:
                ids_buf = torch.tensor([[0, 5, 11, 17, 23, 29, 34, 35]], dtype=torch.int32, device=device)
                out_buf = torch.empty((1, 256), dtype=torch.bfloat16, device=device)

                def _graph_body(ids_b: torch.Tensor = ids_buf, out_b: torch.Tensor = out_buf) -> None:
                    slots = bank.fetch(ids_b)
                    out_b.copy_(moe_ffn(x, bank.views["gate_up"], bank.views["down"], slots, topk_w))

                _graph_body()
                torch.cuda.synchronize(device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _graph_body()
                for wave in ([1, 6, 12, 18, 24, 30, 33, 35], [34, 28, 22, 16, 10, 4, 0, 35]):
                    ids_buf.copy_(torch.tensor([wave], dtype=torch.int32, device=device))
                    g.replay()
                    torch.cuda.synchronize(device)
                    y_ref = moe_ffn(x, ref_gu_dev, ref_dn_dev, ids_buf, topk_w)
                    assert torch.equal(out_buf, y_ref)
        bank.unload()
    bank.close()


def _make_mixed_gu_dn_experts(
    seed: int = 141,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, list[dict[str, QuantizedSpec]]]:
    """24 experts across 3 exact (gu, dn) tiers: 12x (96,96) + 6x (128,192) + 6x (160,128)."""
    gu_w = (
        [torch.full((512,), 96, dtype=torch.int32)] * 12
        + [torch.full((512,), 128, dtype=torch.int32)] * 6
        + [torch.full((512,), 160, dtype=torch.int32)] * 6
    )
    dn_w = (
        [torch.full((256,), 96, dtype=torch.int32)] * 12
        + [torch.full((256,), 192, dtype=torch.int32)] * 6
        + [torch.full((256,), 128, dtype=torch.int32)] * 6
    )
    return _make_custom_varrow_trellis_experts(gu_w, dn_w, seed=seed)


@GPU
def test_gpu_weight_cache_mixed_tiers_prefill_waves_and_decode() -> None:
    """Verify bit-exact mixed (gu, dn) per-projection slab prefill wave streaming + rebalance + decode."""
    device = torch.device("cuda:0")
    torch.manual_seed(140)
    ref_gu, ref_dn, exps = _make_mixed_gu_dn_experts(seed=141)
    ref_gu_dev, ref_dn_dev = ref_gu.to(device), ref_dn.to(device)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    bank = WeightCache(host, exps, max_active=4, device=device, mode="exclusive", tier_tolerance=0.0)
    assert bank.num_tiers == 3  # 3 exact 0%-padded (gu, dn) tiers sharing 1 SlotCache + 2 payload slabs
    mid = (bank.min_vram_bytes + bank.full_vram_bytes) // 2
    bank.load(vram_bytes=mid)
    assert bank.is_offloaded and bank.vram_bytes <= mid

    cpu_gen = torch.Generator(device="cpu").manual_seed(142)
    x_pre = torch.randn((48, 256), dtype=torch.bfloat16, device=device) * 1e-3
    topk_ids = torch.stack([torch.randperm(24, generator=cpu_gen)[:4] for _ in range(48)]).to(
        device=device, dtype=torch.int32
    )
    topk_w = torch.softmax(torch.randn((48, 4), dtype=torch.float32, device=device), dim=-1).to(torch.bfloat16)

    with torch.inference_mode():
        prepared = prepare_input(x_pre, bank.views["gate_up"])
        out_pre, out_waves_ref = torch.empty_like(x_pre), torch.empty_like(x_pre)
        all_ids = torch.arange(24, dtype=torch.int32, device=device)
        wave_count = 0
        for smap, accum in bank.iter_waves(topk_ids, update_stats=True, decay=0.99):
            moe_ffn(
                prepared,
                bank.views["gate_up"],
                bank.views["down"],
                topk_ids,
                topk_w,
                expert_to_slot=smap,
                out=out_pre,
                accumulate=accum,
            )
            moe_ffn(
                prepared,
                ref_gu_dev,
                ref_dn_dev,
                topk_ids,
                topk_w,
                expert_to_slot=torch.where(smap >= 0, all_ids, -1),
                out=out_waves_ref,
                accumulate=accum,
            )
            wave_count += 1
        assert wave_count >= 3
        assert torch.equal(out_pre, out_waves_ref)
        torch.testing.assert_close(
            out_pre, moe_ffn(x_pre, ref_gu_dev, ref_dn_dev, topk_ids, topk_w), rtol=2e-2, atol=2e-2
        )

        bank.clear_scratch()
        bank.rebalance(max_swaps=6, hysteresis=1.0)
        x_dec = torch.randn((1, 256), dtype=torch.bfloat16, device=device)
        w_dec = torch.full((1, 4), 0.25, dtype=torch.bfloat16, device=device)
        for quad in ([0, 12, 18, 23], [13, 19, 14, 20], [18, 12, 22, 17]):
            ids_dec = torch.tensor([quad], dtype=torch.int32, device=device)
            slots = bank.fetch(ids_dec, promote=True, max_promote=2, hysteresis=1.0)
            y_dec = moe_ffn(x_dec, bank.views["gate_up"], bank.views["down"], slots, w_dec)
            assert torch.equal(y_dec, moe_ffn(x_dec, ref_gu_dev, ref_dn_dev, ids_dec, w_dec))
    bank.close()


@GPU
def test_gpu_weight_cache_mixed_tiers_waves_compile_and_graph() -> None:
    """Verify fullgraph dynamic torch.compile and CUDA/HIP Graph replay over per-projection slab waves."""
    device = torch.device("cuda:0")
    torch.manual_seed(145)
    ref_gu, ref_dn, exps = _make_mixed_gu_dn_experts(seed=146)
    ref_gu_dev, ref_dn_dev = ref_gu.to(device), ref_dn.to(device)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    bank = WeightCache(host, exps, max_active=4, device=device, mode="exclusive", tier_tolerance=0.0)
    bank.load(vram_bytes=(bank.min_vram_bytes + bank.full_vram_bytes) // 2)
    x_dec = torch.randn((1, 256), dtype=torch.bfloat16, device=device)
    w_dec = torch.full((1, 4), 0.25, dtype=torch.bfloat16, device=device)

    with torch.inference_mode():

        @torch.compile(fullgraph=True)
        def _compiled_step(
            inp_dec: torch.Tensor, ids_d: torch.Tensor, w_d: torch.Tensor, ids_p: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            slots_d = bank.fetch(ids_d, promote=True, max_promote=2, hysteresis=1.0)
            y_d = moe_ffn(inp_dec, bank.views["gate_up"], bank.views["down"], slots_d, w_d)
            plan = bank.plan_waves(ids_p, update_stats=True, decay=0.95)
            assert plan is not None
            return y_d, bank.stage_wave(plan, 0)

        for n_rows, quad in ((4, [15, 21, 3, 11]), (6, [16, 22, 5, 19])):
            ids_d = torch.tensor([quad], dtype=torch.int32, device=device)
            ids_p = torch.arange(n_rows * 4, dtype=torch.int32, device=device).view(n_rows, 4)
            torch._dynamo.mark_dynamic(ids_p, 0)
            y_c, wm0 = _compiled_step(x_dec, ids_d, w_dec, ids_p)
            assert torch.equal(y_c, moe_ffn(x_dec, ref_gu_dev, ref_dn_dev, ids_d, w_dec))
            assert wm0.shape == (24,)

        req_buf = torch.arange(24, dtype=torch.int32, device=device).view(6, 4)
        wm_buf = torch.empty((24,), dtype=torch.int32, device=device)
        out_g = torch.empty((6, 256), dtype=torch.bfloat16, device=device)
        x_g = torch.randn((6, 256), dtype=torch.bfloat16, device=device) * 1e-3
        w_g = torch.full((6, 4), 0.25, dtype=torch.bfloat16, device=device)

        def _graph_body() -> None:
            gp = bank.plan_waves(req_buf, update_stats=False)
            assert gp is not None
            bank.stage_wave(gp, 0, out=wm_buf)
            moe_ffn(
                x_g,
                bank.views["gate_up"],
                bank.views["down"],
                req_buf,
                w_g,
                expert_to_slot=wm_buf,
                out=out_g,
                accumulate=False,
            )

        _graph_body()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _graph_body()
        graph.replay()
        torch.cuda.synchronize(device)
        direct_mask = torch.where(wm_buf >= 0, torch.arange(24, dtype=torch.int32, device=device), -1)
        torch.testing.assert_close(
            out_g,
            moe_ffn(x_g, ref_gu_dev, ref_dn_dev, req_buf, w_g, expert_to_slot=direct_mask),
            rtol=1e-2,
            atol=1e-2,
        )
    bank.close()


@GPU
def test_gpu_weight_cache_coalesced_large_tiers_and_proportional_residency() -> None:
    """Coalesced large tiers share EWMA slots with bit-exact moe_ffn parity and proportional slot_map residency."""
    device = torch.device("cuda:0")
    torch.manual_seed(165)
    # 12x 4.0-bpw + 24x 4.5-bpw (12.5% apart -> coalesced 36-item pool) + 6x 6.0-bpw (separate 6-item tier).
    gu_w = (
        [torch.full((512,), 128, dtype=torch.int32)] * 12
        + [torch.full((512,), 144, dtype=torch.int32)] * 24
        + [torch.full((512,), 192, dtype=torch.int32)] * 6
    )
    dn_w = (
        [torch.full((256,), 128, dtype=torch.int32)] * 12
        + [torch.full((256,), 144, dtype=torch.int32)] * 24
        + [torch.full((256,), 192, dtype=torch.int32)] * 6
    )
    ref_gu, ref_dn, exps = _make_custom_varrow_trellis_experts(gu_w, dn_w, seed=166)
    ref_gu_dev, ref_dn_dev = ref_gu.to(device), ref_dn.to(device)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    with WeightCache(host, exps, max_active=2, device=device, mode="exclusive") as bank:
        assert bank.num_tiers == 2
        budget = bank.min_vram_bytes + int(0.25 * (bank.full_vram_bytes - bank.min_vram_bytes))
        bank.load(vram_bytes=budget)
        assert bank.is_offloaded and bank.vram_bytes <= budget

        smap = bank.slot_map.cpu()
        res_pool = int((smap[:36] >= 0).sum().item())
        res_high = int((smap[36:] >= 0).sum().item())
        assert 0 < res_pool < 36 and 0 < res_high < 6
        assert abs(res_pool / 36 - res_high / 6) <= 1.0 / 6 + 1e-6

        x = torch.randn((1, 256), dtype=torch.bfloat16, device=device)
        w = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)
        with torch.inference_mode():
            for pair in ([0, 35], [11, 12], [20, 41], [35, 0], [35, 0], [5, 38]):
                ids = torch.tensor([pair], dtype=torch.int32, device=device)
                slots = bank.fetch(ids, promote=True, max_promote=2, hysteresis=1.0)
                y = moe_ffn(x, bank.views["gate_up"], bank.views["down"], slots, w)
                assert torch.equal(y, moe_ffn(x, ref_gu_dev, ref_dn_dev, ids, w))
            bank.rebalance(max_swaps=4, hysteresis=1.0)
            for pair in ([35, 0], [1, 25], [12, 40]):
                ids = torch.tensor([pair], dtype=torch.int32, device=device)
                slots = bank.fetch(ids)
                y = moe_ffn(x, bank.views["gate_up"], bank.views["down"], slots, w)
                assert torch.equal(y, moe_ffn(x, ref_gu_dev, ref_dn_dev, ids, w))


def _run_two_stream_ping_pong_waves(
    bank: WeightCache,
    prepared: torch.Tensor,
    req_buf: torch.Tensor,
    w_buf: torch.Tensor,
    out_buf: torch.Tensor,
    wave_maps: tuple[torch.Tensor, torch.Tensor],
    copy_stream: torch.cuda.Stream,
    events: tuple[
        torch.cuda.Event,
        tuple[torch.cuda.Event, torch.cuda.Event],
        tuple[torch.cuda.Event, torch.cuda.Event],
    ],
    num_fixed_waves: int,
) -> None:
    """Sync-free 2-stream ping-pong wave schedule (Graph-capturable): Wave 0 || Stage 0 -> Wave w || Stage w+1."""
    plan_ready, stage_done, wave_done = events
    compute_stream = torch.cuda.current_stream(bank.device)
    plan = bank.plan_waves(req_buf, update_stats=False)
    assert plan is not None
    plan_ready.record(compute_stream)

    with torch.cuda.stream(copy_stream):
        copy_stream.wait_event(plan_ready)
        bank.stage_wave(plan, 0, out=wave_maps[0], double_buffer=True)
        stage_done[0].record(copy_stream)

    moe_ffn(
        prepared, bank.views["gate_up"], bank.views["down"], req_buf, w_buf,
        expert_to_slot=bank.slot_map, out=out_buf, accumulate=False,
    )
    for w in range(num_fixed_waves):
        nxt = w + 1
        if nxt < num_fixed_waves:
            with torch.cuda.stream(copy_stream):
                if nxt >= 2:
                    copy_stream.wait_event(wave_done[nxt & 1])
                bank.stage_wave(plan, nxt, out=wave_maps[nxt & 1], double_buffer=True)
                stage_done[nxt & 1].record(copy_stream)
        compute_stream.wait_event(stage_done[w & 1])
        moe_ffn(
            prepared, bank.views["gate_up"], bank.views["down"], req_buf, w_buf,
            expert_to_slot=wave_maps[w & 1], out=out_buf, accumulate=True,
        )
        wave_done[w & 1].record(compute_stream)


@GPU
def test_gpu_weight_cache_ping_pong_wave_overlap_and_graph() -> None:
    """Verify iter_waves(double_buffer=True), 2-stream ping-pong CUDA/HIP Graph overlap, and fullgraph compile."""
    device = torch.device("cuda:0")
    torch.manual_seed(170)
    ref_gu, ref_dn, exps = _make_mixed_gu_dn_experts(seed=171)
    ref_gu_dev, ref_dn_dev = ref_gu.to(device), ref_dn.to(device)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    with WeightCache(host, exps, max_active=4, device=device, mode="exclusive", tier_tolerance=0.0) as bank:
        bank.load(vram_bytes=(bank.min_vram_bytes + bank.full_vram_bytes) // 2)
        bank.clear_scratch()
        slot_map_before = bank.slot_map.clone()
        res_ids = torch.nonzero(slot_map_before >= 0, as_tuple=False).flatten().to(torch.int32)
        assert res_ids.numel() >= 4

        x = torch.randn((6, 256), dtype=torch.bfloat16, device=device) * 1e-3
        w_tok = torch.full((6, 4), 0.25, dtype=torch.bfloat16, device=device)
        all_req = torch.arange(24, dtype=torch.int32, device=device).view(6, 4)

        with torch.inference_mode():
            # 1. iter_waves(double_buffer=True): half-sized waves, alternating buffers, bit-exact masked parity.
            prepared = prepare_input(x, bank.views["gate_up"])
            out_iter, out_ref = torch.empty_like(x), torch.empty_like(x)
            all_ids = torch.arange(24, dtype=torch.int32, device=device)
            stage_buf_ids: list[int] = []
            for smap, accum in bank.iter_waves(all_req, update_stats=True, double_buffer=True):
                if accum:
                    stage_buf_ids.append(id(smap))
                moe_ffn(
                    prepared, bank.views["gate_up"], bank.views["down"], all_req, w_tok,
                    expert_to_slot=smap, out=out_iter, accumulate=accum,
                )
                moe_ffn(
                    prepared, ref_gu_dev, ref_dn_dev, all_req, w_tok,
                    expert_to_slot=torch.where(smap >= 0, all_ids, -1), out=out_ref, accumulate=accum,
                )
            expected_waves = (24 - int(res_ids.numel()) + 1) // 2
            assert len(stage_buf_ids) == expected_waves and len(set(stage_buf_ids)) == 2
            assert torch.equal(out_iter, out_ref)
            assert torch.equal(bank.slot_map, slot_map_before)

            # 2. 2-stream ping-pong CUDA/HIP Graph capture + multi-replay (full-miss, partial-miss, and 0-miss).
            req_buf, out_g = all_req.clone(), torch.empty_like(x)
            wave_maps = (
                torch.empty((24,), dtype=torch.int32, device=device),
                torch.empty((24,), dtype=torch.int32, device=device),
            )
            copy_stream = torch.cuda.Stream(device=device)
            events = (
                torch.cuda.Event(),
                (torch.cuda.Event(), torch.cuda.Event()),
                (torch.cuda.Event(), torch.cuda.Event()),
            )
            num_fixed = expected_waves + 1  # include an explicit tail no-op wave in graph

            _run_two_stream_ping_pong_waves(
                bank, prepared, req_buf, w_tok, out_g, wave_maps, copy_stream, events, num_fixed
            )
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _run_two_stream_ping_pong_waves(
                    bank, prepared, req_buf, w_tok, out_g, wave_maps, copy_stream, events, num_fixed
                )

            zero_miss_req = res_ids[:4].unsqueeze(0).expand(6, 4).contiguous()
            partial_req = all_ids.flip(0).view(6, 4)
            for test_req in (all_req, zero_miss_req, partial_req):
                req_buf.copy_(test_req)
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    out_g, moe_ffn(x, ref_gu_dev, ref_dn_dev, test_req, w_tok), rtol=2e-2, atol=2e-2
                )
            assert torch.equal(bank.slot_map, slot_map_before)

            # 3. torch.compile(fullgraph=True) with double_buffer=True.
            @torch.compile(fullgraph=True)
            def _compiled_stage(ids_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                plan = bank.plan_waves(ids_p, update_stats=False)
                assert plan is not None
                return (
                    bank.stage_wave(plan, 0, out=wave_maps[0], double_buffer=True),
                    bank.stage_wave(plan, 1, out=wave_maps[1], double_buffer=True),
                )

            c0, c1 = _compiled_stage(all_req)
            assert c0.shape == (24,) and c1.shape == (24,)


@GPU
def test_gpu_weight_cache_pinned_items_never_evicted_and_parity() -> None:
    """Mixed-bitrate pinned shared experts stay 100% resident across heavy EWMA churn and match moe_ffn bit-for-bit."""
    device = torch.device("cuda:0")
    torch.manual_seed(178)
    # 32 routed experts (16x 3.5-bpw + 16x 4.0-bpw -> 1 coalesced routed tier) + 6 mixed oversized pinned experts.
    gu_w = (
        [torch.full((512,), 112, dtype=torch.int32)] * 16
        + [torch.full((512,), 128, dtype=torch.int32)] * 16
        + [torch.full((512,), 160, dtype=torch.int32)] * 3
        + [torch.full((512,), 192, dtype=torch.int32)] * 3
    )
    dn_w = (
        [torch.full((256,), 112, dtype=torch.int32)] * 16
        + [torch.full((256,), 128, dtype=torch.int32)] * 16
        + [torch.full((256,), 160, dtype=torch.int32)] * 3
        + [torch.full((256,), 192, dtype=torch.int32)] * 3
    )
    ref_gu, ref_dn, exps = _make_custom_varrow_trellis_experts(gu_w, dn_w, seed=179)
    ref_gu_dev, ref_dn_dev = ref_gu.to(device), ref_dn.to(device)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    with WeightCache(host, exps, max_active=4, device=device, mode="exclusive", pinned_items=range(32, 38)) as bank:
        assert bank.num_tiers == 2
        budget = bank.min_vram_bytes + (bank.full_vram_bytes - bank.min_vram_bytes) // 4
        bank.load(vram_bytes=budget)
        assert bank.is_offloaded and bank.vram_bytes <= budget

        pinned_slots = bank.slot_map[32:].clone()
        assert (pinned_slots >= 0).all().item()
        assert int((bank.slot_map[:32] >= 0).sum().item()) < 32

        x = torch.randn((1, 256), dtype=torch.bfloat16, device=device)
        w = torch.full((1, 4), 0.25, dtype=torch.bfloat16, device=device)
        with torch.inference_mode():
            # Hammer routed-only EWMA updates + rebalance so routed scores dwarf untouched pinned items.
            for start in (16, 20, 24, 28, 16, 20, 24, 28):
                bank.fetch(torch.tensor([[start, start + 1, start + 2, start + 3]], dtype=torch.int32, device=device))
            bank.rebalance(max_swaps=8, hysteresis=0.0)
            assert torch.equal(bank.slot_map[32:], pinned_slots)

            # Bit-exact moe_ffn parity mixing routed + 5-bpw/6-bpw pinned experts.
            for quad in ([0, 17, 32, 37], [31, 5, 34, 35], [12, 28, 33, 36]):
                ids = torch.tensor([quad], dtype=torch.int32, device=device)
                slots = bank.fetch(ids)
                y = moe_ffn(x, bank.views["gate_up"], bank.views["down"], slots, w)
                assert torch.equal(y, moe_ffn(x, ref_gu_dev, ref_dn_dev, ids, w))

            # Wave mode: pinned items stay resident in Wave 0 (0 pinned misses) and outputs match reference.
            bank.clear_scratch()
            req = torch.tensor([[32, 33, 34, 35], [36, 37, 0, 31]], dtype=torch.int32, device=device)
            plan = bank.plan_waves(req, update_stats=False)
            assert plan is not None and int(plan.num_misses.item()) <= 2
            x2 = torch.randn((2, 256), dtype=torch.bfloat16, device=device) * 1e-3
            w2 = torch.full((2, 4), 0.25, dtype=torch.bfloat16, device=device)
            out = torch.empty_like(x2)
            for smap, accum in bank.iter_waves(req, update_stats=False, double_buffer=True):
                moe_ffn(
                    x2, bank.views["gate_up"], bank.views["down"], req, w2,
                    expert_to_slot=smap, out=out, accumulate=accum,
                )
            torch.testing.assert_close(out, moe_ffn(x2, ref_gu_dev, ref_dn_dev, req, w2), rtol=2e-2, atol=2e-2)
            assert torch.equal(bank.slot_map[32:], pinned_slots)


def test_weight_cache_uniform_trellis_single_slab_no_offset_tables_cpu(tmp_path: Path) -> None:
    """Uniform 2-D Trellis experts pack into 1 fixed slab (0 offset tables, 0 arenas) on CPU/offload."""
    from piper_loader import open_checkpoint, prepare_quantized_export

    def _assert_uniform_views(bank: WeightCache, expected: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
        for idx, proj_name in enumerate(("gate_up", "down")):
            v = bank.views[proj_name]
            assert isinstance(v, ConvRotTrellisTensor)
            st, _ = v.as_storage()
            assert "row_offsets" not in st and "slot_offsets" not in st
            if expected is not None:
                torch.testing.assert_close(v.dequantize(), expected[idx], rtol=0, atol=0)

    num_e, hidden, inter = 5, 256, 256
    ref_gu, ref_dn, u_exps = _make_uniform_trellis_experts(
        num_e, hidden_size=hidden, intermediate_size=inter, bytes_per_block=112, seed=211
    )
    refs = (ref_gu.dequantize(), ref_dn.dequantize())

    # 1. In-memory uniform ConvRotTrellisTensor items pack into a single slab without row/slot offsets.
    _, ring, host = _fake_host()
    with WeightCache(host, u_exps, max_active=2, device="cpu", tickets=ring, pinned_items=(4,)) as bank:
        assert bank.num_tiers == 2  # routed tier + pinned tier
        bank.load()
        assert not bank.is_offloaded
        _assert_uniform_views(bank, refs)

    # 2. FileSlice-backed uniform checkpoint on CPU all-VRAM + meta offloaded planning (exclusive & inclusive).
    flat, meta = prepare_quantized_export(
        {f"e{e}.{p}": u_exps[e][p] for e in range(num_e) for p in ("gate_up", "down")}
    )
    ckpt = tmp_path / "uniform_bank.safetensors"
    save_file(flat, ckpt, metadata=meta)
    opened = open_checkpoint(ckpt)
    fs_exps = [{"gate_up": opened[f"e{e}.gate_up"], "down": opened[f"e{e}.down"]} for e in range(num_e)]
    _, _, var_same_exps = _make_varrow_trellis_experts(
        num_e, hidden_size=hidden, intermediate_size=inter, widths_pattern=(112, 112), seed=214
    )
    with (
        WeightCache(host, fs_exps, max_active=2, device="cpu", tickets=ring) as bank_fs,
        WeightCache(host, var_same_exps, max_active=2, device="cpu", tickets=ring) as bank_var,
    ):
        assert bank_fs.num_tiers == 1
        assert bank_fs.full_vram_bytes < bank_var.full_vram_bytes
        assert bank_fs.min_vram_bytes < bank_var.min_vram_bytes
        bank_fs.load()
        _assert_uniform_views(bank_fs, refs)
    for mode in ("exclusive", "inclusive"):
        with WeightCache(host, fs_exps, max_active=2, device="meta", tickets=ring, mode=mode) as bank_meta:
            assert bank_meta.num_tiers == 1
            bank_meta.load(vram_bytes=bank_meta.min_vram_bytes)
            assert bank_meta.is_offloaded and bank_meta.vram_bytes <= bank_meta.min_vram_bytes
            _assert_uniform_views(bank_meta)

    # 3. Negative guards: mixed uniform rates across experts & mixing uniform with variable-row fail closed.
    diff_rate = _make_uniform_trellis(
        rows=2 * inter, cols=hidden, block_size=256, group_size=64, bytes_per_block=80, seed=212
    )
    with pytest.raises(ValueError, match="inconsistent shapes"):
        WeightCache(
            host,
            [u_exps[0], {"gate_up": diff_rate, "down": u_exps[1]["down"]}],
            device="cpu",
            tickets=ring,
        )
    _, _, var_exps = _make_varrow_trellis_experts(1, hidden_size=hidden, intermediate_size=inter, seed=213)
    with pytest.raises(ValueError, match="incompatible with item 0"):
        WeightCache(host, [u_exps[0], var_exps[0]], device="cpu", tickets=ring)


def test_transfer_region_to_gpu_and_weight_cache_cache_in_ram_cpu(tmp_path: Path) -> None:
    """HostStore.transfer_region_to_gpu caches/promotes in RAM when cache_in_ram=True and validates bools."""
    torch.manual_seed(301)
    n_items = 6
    raw = {f"w{i}": torch.randn((32, 32), dtype=torch.bfloat16) for i in range(n_items)}
    ckpt = tmp_path / "wc_ram.safetensors"
    save_file(raw, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    stride = raw["w0"].nbytes  # 2048B -> 4096B aligned span in HostStore
    rt = GpuRuntime.fake()
    ring = TicketRing(rt, device="cpu")
    host = HostStore(
        rt,
        max_pinned_bytes=n_items * 4096,
        max_pageable_bytes=n_items * 4096,
        slab_bytes=16 * 4096,
        direct_io=False,
    )
    wids = [host.register(idx[f"w{i}"]) for i in range(n_items)]
    offsets = [i * stride for i in range(n_items)]
    expected = torch.cat([raw[f"w{i}"].view(torch.uint8).reshape(-1) for i in range(n_items)])

    # 1. cache_in_ram=False streams via BounceRing without populating pinned/pageable.
    dst = torch.empty((n_items * stride,), dtype=torch.uint8)
    tk = host.transfer_region_to_gpu(wids, dst, offsets, stream=1, tickets=ring, cache_in_ram=False)
    ring.sync_host(tk)
    assert torch.equal(dst, expected)
    assert host.stats.pinned_entries == 0 and host.stats.pageable_entries == 0
    assert host.stats.disk_reads == n_items

    # 2. Default cache_in_ram=True admits all items into pinned RAM; reload has 0 new disk reads.
    dst.zero_()
    tk = host.transfer_region_to_gpu(wids, dst, offsets, stream=1, tickets=ring)
    ring.sync_host(tk)
    assert torch.equal(dst, expected)
    assert host.stats.pinned_entries == n_items
    reads_after_cold = host.stats.disk_reads

    dst.zero_()
    tk = host.transfer_region_to_gpu(wids, dst, offsets, stream=1, tickets=ring)
    ring.sync_host(tk)
    assert torch.equal(dst, expected)
    assert host.stats.disk_reads == reads_after_cold
    assert host.stats.pinned_hits == n_items

    # 3. Competing model demotes region weights to pageable RAM; reload serves from pageable RAM & promotes back.
    rivals = [host.register(torch.randn((32, 32), dtype=torch.bfloat16)) for _ in range(n_items)]
    rival_dst = torch.empty((32, 32), dtype=torch.bfloat16)
    for rid in rivals:
        rtk = host.transfer_to_gpu(rid, rival_dst, stream=1, tickets=ring, cache_in_ram=True)
        ring.sync_host(rtk)
    assert host.stats.demotions > 0 and host.stats.pageable_entries > 0
    reads_after_rival = host.stats.disk_reads

    dst.zero_()
    tk = host.transfer_region_to_gpu(wids, dst, offsets, stream=1, tickets=ring, cache_in_ram=True)
    ring.sync_host(tk)
    assert torch.equal(dst, expected)
    assert host.stats.disk_reads == reads_after_rival
    assert host.stats.pageable_hits > 0 and host.stats.promotions > 0

    # 4. Atomic cache_in_ram type validation on WeightCache.load() leaves loaded cache intact.
    with WeightCache(host, [{"w": idx["w0"]}], device="cpu", tickets=ring) as bank:
        bank.load()
        with pytest.raises(TypeError, match="cache_in_ram"):
            bank.load(cache_in_ram=1)  # type: ignore[arg-type]
        assert bank.is_loaded


@GPU
def test_gpu_weight_cache_unload_reload_shares_host_store_ram_cache(tmp_path: Path) -> None:
    """Live GPU: WeightCache.unload()/load() reuses HostStore pinned/pageable LRU alongside ModelLoader."""
    device = torch.device("cuda:0")
    torch.manual_seed(307)
    n_experts = 8
    raw_wc = {
        f"e{i}.{p}": torch.randn((64, 64), dtype=torch.bfloat16)
        for i in range(n_experts)
        for p in ("up", "down")
    }
    raw_ml = {f"layers.{i}.weight": torch.randn((128, 128), dtype=torch.bfloat16) for i in range(4)}
    wc_ckpt, ml_ckpt = tmp_path / "experts.safetensors", tmp_path / "rival.safetensors"
    save_file(raw_wc, wc_ckpt)
    save_file(raw_ml, ml_ckpt)
    wc_idx, ml_idx = SafetensorsIndex.open(wc_ckpt), SafetensorsIndex.open(ml_ckpt)

    # 128 KiB pinned fits one model (8x16 KiB experts or 4x32 KiB rival layers), forcing the rival
    # ModelLoader to demote idle experts into pageable RAM.
    rt = GpuRuntime.auto()
    ring = TicketRing(rt, device=device)
    host = HostStore(
        rt, max_pinned_bytes=128 * 1024, max_pageable_bytes=256 * 1024, slab_bytes=64 * 1024, direct_io=False
    )
    items = [{"up": wc_idx[f"e{i}.up"], "down": wc_idx[f"e{i}.down"]} for i in range(n_experts)]
    with torch.device("meta"):
        rival = nn.Module()
        rival.layers = nn.ModuleList([nn.Linear(128, 128, bias=False) for _ in range(4)])
    ref_up = torch.stack([raw_wc[f"e{i}.up"] for i in range(n_experts)]).to(device)

    with (
        WeightCache(host, items, max_active=2, device=device, tickets=ring) as bank,
        ModelLoader(rival, ml_idx, host=host, device=device, tickets=ring) as rival_loader,
    ):
        # 1. Cold all-VRAM load caches in pinned RAM; unload -> reload hits pinned RAM (0 disk reads).
        bank.load()
        st1 = host.stats
        assert st1.pinned_entries == n_experts and st1.disk_reads == n_experts and torch.equal(bank.views["up"], ref_up)
        bank.unload()
        bank.load()
        assert host.stats.disk_reads == st1.disk_reads and host.stats.pinned_hits == n_experts
        assert torch.equal(bank.views["up"], ref_up)

        # 2. Competing ModelLoader demotes experts to pageable RAM; reload reads pageable RAM (0 disk reads) & promotes.
        bank.unload()
        rival_loader.load()
        rival_loader.unload()
        st_rival = host.stats
        assert st_rival.demotions > 0 and st_rival.pageable_entries > 0
        bank.load()
        assert host.stats.disk_reads == st_rival.disk_reads
        assert host.stats.pageable_hits > 0 and host.stats.promotions > 0
        assert torch.equal(bank.views["up"], ref_up)

        # 3. cache_in_ram=False after clear_idle() bypasses pinned/pageable admission.
        bank.unload()
        host.clear_idle()
        bank.load(cache_in_ram=False)
        assert (
            host.stats.pinned_entries == 0
            and host.stats.pageable_entries == 0
            and torch.equal(bank.views["up"], ref_up)
        )

        # 4. Offloaded mode caches resident GPU items in pinned RAM without double-caching host slabs.
        bank.unload()
        host.clear_idle()
        mid_budget = (bank.min_vram_bytes + bank.full_vram_bytes) // 2
        bank.load(vram_bytes=mid_budget, cache_in_ram=True)
        res_cached, reads_before = host.stats.pinned_entries, host.stats.disk_reads
        assert bank.is_offloaded and 0 < res_cached < n_experts
        bank.unload()
        bank.load(vram_bytes=mid_budget, cache_in_ram=True)
        assert host.stats.pinned_hits >= res_cached and host.stats.disk_reads < reads_before + n_experts
