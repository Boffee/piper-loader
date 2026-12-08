"""Tests for WeightCache and ModelLoader dense-first WeightCache coordination (CPU + GPU)."""

from __future__ import annotations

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
from tests.test_loader_e2e import save_file

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")


def _fake_host() -> tuple[GpuRuntime, TicketRing, HostStore]:
    rt = GpuRuntime.fake()
    ring = TicketRing(rt)
    host = HostStore(rt, max_pinned_bytes=32 << 20, max_private_bytes=0)
    return rt, ring, host


def _make_int8_experts(
    num_experts: int,
    *,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    group_size: int = 64,
    activation_fn: str = "swiglu",
    seed: int = 19,
) -> tuple[ConvRotInt8Tensor, ConvRotInt8Tensor, list[dict[str, ConvRotInt8Tensor]]]:
    """Construct 3-D reference ConvRotInt8Tensor pair + per-expert 2-D ConvRotInt8Tensor dicts."""
    gen = torch.Generator().manual_seed(seed)
    gate_up_out = intermediate_size if activation_fn == "gelu_tanh" else 2 * intermediate_size
    gu_hp = torch.randn((num_experts, gate_up_out, hidden_size), dtype=torch.bfloat16, generator=gen)
    dn_hp = torch.randn((num_experts, hidden_size, intermediate_size), dtype=torch.bfloat16, generator=gen)
    ref_gu = ConvRotInt8Tensor.from_hp(gu_hp, group_size=group_size)
    ref_dn = ConvRotInt8Tensor.from_hp(dn_hp, group_size=group_size)
    meta = {"group_size": group_size, "dtype": torch.bfloat16}
    experts = [
        {
            "gate_up": ConvRotInt8Tensor.from_storage({"qdata": ref_gu.qdata[e], "scale": ref_gu.scale[e]}, meta),
            "down": ConvRotInt8Tensor.from_storage({"qdata": ref_dn.qdata[e], "scale": ref_dn.scale[e]}, meta),
        }
        for e in range(num_experts)
    ]
    return ref_gu, ref_dn, experts


def _make_varrow_trellis_experts(
    num_experts: int,
    *,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    block_size: int = 256,
    group_size: int = 64,
    widths_pattern: tuple[int, ...] = (64, 96, 128),
    mixed_per_expert: bool = False,
    seed: int = 17,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, list[dict[str, QuantizedSpec]]]:
    """Construct 3-D variable-row ConvRotTrellisTensor pair + per-expert 2-D QuantizedSpec dicts."""

    def _widths(out_f: int) -> list[torch.Tensor]:
        return [
            torch.full((out_f,), widths_pattern[e % 2], dtype=torch.int32)
            if mixed_per_expert
            else torch.tensor([widths_pattern[(r + e) % len(widths_pattern)] for r in range(out_f)], dtype=torch.int32)
            for e in range(num_experts)
        ]

    return _make_custom_varrow_trellis_experts(
        _widths(2 * intermediate_size),
        _widths(hidden_size),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        block_size=block_size,
        group_size=group_size,
        seed=seed,
    )


def _make_custom_varrow_trellis_experts(
    gu_row_widths: list[torch.Tensor],
    dn_row_widths: list[torch.Tensor],
    *,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    block_size: int = 256,
    group_size: int = 64,
    seed: int = 101,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, list[dict[str, QuantizedSpec]]]:
    """Construct 3-D reference + per-expert QuantizedSpec dicts from explicit per-row width vectors."""
    assert len(gu_row_widths) == len(dn_row_widths)
    num_experts = len(gu_row_widths)
    gen = torch.Generator().manual_seed(seed)
    meta = {"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16}

    def _proj(
        widths_list: list[torch.Tensor], out_f: int, blocks: int
    ) -> tuple[ConvRotTrellisTensor, list[QuantizedSpec]]:
        q_list: list[torch.Tensor] = []
        row_offs = torch.zeros((num_experts, out_f + 1), dtype=torch.int32)
        slot_offs: list[int] = []
        cursor = 0
        for e, w in enumerate(widths_list):
            assert w.shape == (out_f,)
            row_offs[e, 1:] = torch.cumsum(w.to(torch.int32), dim=0)
            nbytes = int(row_offs[e, -1].item()) * blocks
            q_list.append(torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=gen))
            slot_offs.append(cursor)
            cursor += nbytes
        q1d = torch.cat(q_list)
        bscales = torch.randint(1, 200, (num_experts, out_f, blocks), dtype=torch.uint8, generator=gen)
        scales = torch.rand((num_experts, out_f, 1), dtype=torch.float32, generator=gen) + 0.1
        ref = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": q1d,
                "block_scales": bscales,
                "scale": scales,
                "row_offsets": row_offs,
                "slot_offsets": torch.tensor(slot_offs, dtype=torch.int64),
            },
            meta,
        )
        per_expert = [
            QuantizedSpec(
                wrapper_type=ConvRotTrellisTensor,
                storage={
                    "bitstreams": q_list[e],
                    "block_scales": bscales[e],
                    "scale": scales[e],
                    "row_offsets": row_offs[e],
                },
                metadata=meta,
            )
            for e in range(num_experts)
        ]
        return ref, per_expert

    ref_gu, per_gu = _proj(gu_row_widths, 2 * intermediate_size, hidden_size // block_size)
    ref_dn, per_dn = _proj(dn_row_widths, hidden_size, intermediate_size // block_size)
    experts = [{"gate_up": per_gu[e], "down": per_dn[e]} for e in range(num_experts)]
    return ref_gu, ref_dn, experts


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

    # Plain FileSlice items via parallel HostStore.populate_tensor.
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

    # split_vram_budget tuple arity + HostStore.populate_gpu_tensor device-type guard.
    with pytest.raises(ValueError, match="Budget bound tuple"):
        split_vram_budget([(1, 2, 3)], 10)  # type: ignore[list-item]
    with FakeTensorMode():
        fake_cuda = torch.empty((64,), dtype=torch.uint8, device="cuda:0")
        with pytest.raises(ValueError, match="must live on cpu"):
            host.populate_gpu_tensor([], fake_cuda, [], stream=0, tickets=ring)


def test_split_vram_budget_across_weight_caches_and_page_cache_cpu(tmp_path: Path) -> None:
    """Verify standalone dense-first ModelLoader + split_vram_budget across WeightCache and PageCache."""
    torch.manual_seed(13)

    class _HybridNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 8, bias=False)
            self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(2)])

    raw: dict[str, torch.Tensor] = {
        "embed.weight": torch.randn(8, 8),
        "blocks.0.weight": torch.randn(8, 8),
        "blocks.1.weight": torch.randn(8, 8),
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
    loader.load(vram_budget=None)
    assert loader.is_loaded and loader.is_all_resident
    assert loader.vram_bytes == loader.total_bytes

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
    kv_bounds = PageCache.budget_bounds(kv_specs, max_active=2)
    targets = [*caches, kv_bounds]

    # None -> all-VRAM; 0 -> minimum offloaded; mid -> exact sum within budget; below min -> ValueError.
    assert split_vram_budget(targets, None) == [None, None, None]
    min_split = split_vram_budget(targets, 0)
    assert min_split == [caches[0].min_vram_bytes, caches[1].min_vram_bytes, kv_bounds[0]]

    combined_min = caches[0].min_vram_bytes + caches[1].min_vram_bytes + kv_bounds[0]
    combined_full = caches[0].full_vram_bytes + caches[1].full_vram_bytes + kv_bounds[1]
    with pytest.raises(ValueError, match="combined min_vram_bytes"):
        split_vram_budget(targets, combined_min - 1)
    mid = (combined_min + combined_full) // 2
    mid_split = split_vram_budget(targets, mid)
    assert all(b is not None for b in mid_split)
    assert sum(b for b in mid_split if b is not None) == mid

    for b, c in zip(split_vram_budget(caches, None), caches, strict=True):
        c.load(vram_bytes=b)
    assert caches[0].fetch(torch.tensor([0, 3], dtype=torch.int32)).tolist() == [0, 3]
    torch.testing.assert_close(caches[0].views["up"][3], raw["layers.0.experts.3.up"])
    for c in caches:
        c.close()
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
    """Discrete exact-bitrate tiers stay 0%-padded and widely separated 1-D total sizes stay distinct."""
    _, ring, host = _fake_host()

    # Exact discrete bitrates (4.0 bpw + 4.5 bpw = 12.5% apart < 15% tol, + 6.0 bpw outlier) keep 0% padding.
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
    d_default = WeightCache(host, disc_exps, max_active=4, device="cuda:0", tickets=ring)
    d_exact = WeightCache(host, disc_exps, max_active=4, device="cuda:0", tickets=ring, tier_tolerance=0.0)
    assert d_default.min_vram_bytes == d_exact.min_vram_bytes
    with FakeTensorMode():
        d_default.load(vram_bytes=d_default.min_vram_bytes)
        d_exact.load(vram_bytes=d_exact.min_vram_bytes)
        assert d_default.vram_bytes == d_exact.vram_bytes
        assert d_default.host_bytes == d_exact.host_bytes
        d_default.unload()
        d_exact.unload()
    d_default.close()
    d_exact.close()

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
    b_anti = WeightCache(host, anti_exps, max_active=4, device="cuda:0", tickets=ring)
    assert b_anti.min_vram_bytes < b_anti.full_vram_bytes // 2
    with FakeTensorMode():
        b_anti.load(vram_bytes=b_anti.min_vram_bytes)
        assert b_anti.host_bytes < int(b_anti.full_vram_bytes * 1.15)
        b_anti.unload()
    b_anti.close()


def test_weight_cache_1d_total_size_tiers_and_wave_contracts() -> None:
    """Equal total-byte (gu + dn) experts share one tier, and wave APIs validate cleanly."""
    _, ring, host = _fake_host()

    # (128B gu, 192B dn) and (160B gu, 128B dn) both total 114,688B -> collapse to 1 tier at tol=0!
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
    assert b_cpu.num_tiers == 1
    b_cpu.load(vram_bytes=None)
    _assert_bitstreams(b_cpu, exps)

    # Equal-count uniform (gu, dn) split avoids per-slot sub-offset metadata and stays byte-exact.
    unif_exps = exps[:4] + exps[:4]
    b_unif = WeightCache(host, unif_exps, max_active=2, device="cpu", tickets=ring, tier_tolerance=0.0)
    assert b_unif.num_tiers == 1 and b_unif.full_vram_bytes < b_cpu.full_vram_bytes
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

    # FakeTensorMode offloaded wave planning, staging, and clear_scratch on a 2-tier bank.
    gu_w2 = gu_w + [torch.full((512,), 96, dtype=torch.int32)] * 6
    dn_w2 = dn_w + [torch.full((256,), 96, dtype=torch.int32)] * 6
    _, _, exps2 = _make_custom_varrow_trellis_experts(gu_w2, dn_w2, seed=131)
    b_gpu = WeightCache(host, exps2, max_active=2, device="cuda:0", tickets=ring, tier_tolerance=0.0)
    assert b_gpu.num_tiers == 2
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
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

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

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)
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
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)
    loader = ModelLoader(model, idx, host=host, device=device, offload=(model.blocks,))
    loader.load(vram_budget=None)

    caches = [
        WeightCache(host, [{"w": idx[f"L{layer}.experts.{e}.w"]} for e in range(8)], max_active=2, device=device)
        for layer in range(2)
    ]
    kv_specs = {"k": ((16, 2, 16, 64), torch.bfloat16), "v": ((16, 2, 16, 64), torch.bfloat16)}
    kv_bounds = PageCache.budget_bounds(kv_specs, max_active=2)

    combined_min = sum(c.min_vram_bytes for c in caches) + kv_bounds[0]
    combined_full = sum(c.full_vram_bytes for c in caches) + kv_bounds[1]
    rem_budget = (combined_min + combined_full) // 2
    b0, b1, b_kv = split_vram_budget([caches[0], caches[1], kv_bounds], rem_budget)

    caches[0].load(vram_bytes=b0)
    caches[1].load(vram_bytes=b1)
    kv = PageCache(kv_specs, max_active=2, vram_bytes=b_kv, device=device)
    assert caches[0].is_offloaded and caches[1].is_offloaded and kv.is_offloaded
    assert caches[0].vram_bytes + caches[1].vram_bytes + kv.vram_bytes <= rem_budget

    with torch.inference_mode():
        slots = caches[0].fetch(torch.tensor([0, 7], dtype=torch.int32, device=device)).to(torch.int64)
        torch.testing.assert_close(caches[0].views["w"][slots[1]].cpu(), raw["L0.experts.7.w"])
        caches[0].rebalance()

    # Reload caches to full VRAM seamlessly.
    for c in caches:
        c.load(vram_bytes=None)
        assert not c.is_offloaded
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
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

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


def _make_1d_mixed_gu_dn_experts(
    seed: int = 141,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, list[dict[str, QuantizedSpec]]]:
    """24 experts in 2 1-D total-size tiers: 12x (96,96) + 6x (128,192) + 6x (160,128)."""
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
def test_gpu_weight_cache_1d_tiers_prefill_waves_and_decode() -> None:
    """Verify bit-exact 1-D mixed (gu, dn) prefill wave streaming + rebalance + decode."""
    device = torch.device("cuda:0")
    torch.manual_seed(140)
    ref_gu, ref_dn, exps = _make_1d_mixed_gu_dn_experts(seed=141)
    ref_gu_dev, ref_dn_dev = ref_gu.to(device), ref_dn.to(device)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)
    bank = WeightCache(host, exps, max_active=4, device=device, mode="exclusive", tier_tolerance=0.0)
    assert bank.num_tiers == 2  # NOT 3: both 114,688B (gu, dn) pairs collapsed into one 1-D tier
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
def test_gpu_weight_cache_1d_tiers_waves_compile_and_graph() -> None:
    """Verify fullgraph dynamic torch.compile and CUDA/HIP Graph replay over 1-D tier waves."""
    device = torch.device("cuda:0")
    torch.manual_seed(145)
    ref_gu, ref_dn, exps = _make_1d_mixed_gu_dn_experts(seed=146)
    ref_gu_dev, ref_dn_dev = ref_gu.to(device), ref_dn.to(device)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)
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
