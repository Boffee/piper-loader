"""Tests for ExpertPool lifecycle (unload/load/vram_budget), multi-GPU device scoping, and MoEWeights bridge."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from piper_kernels.ops import MoEWeights, moe_ffn

from piper_loader import (
    ExpertPool,
    GpuRuntime,
    HostStore,
    MoESlotLayout,
    SafetensorsIndex,
    SlotSchema,
    TicketRing,
)
from tests.test_slicing_and_reshape import _write_safetensors


def _make_varrow_trellis_moe(
    num_experts: int,
    *,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    block_size: int = 256,
    seed: int = 17,
) -> tuple[MoEWeights, list[dict[str, torch.Tensor]], int, int]:
    """Construct variable-row 2-D ConvRotTrellis MoEWeights + per-expert packed field dicts."""
    gen = torch.Generator().manual_seed(seed)
    gate_up_out = 2 * intermediate_size
    gu_blocks = hidden_size // block_size
    dn_blocks = intermediate_size // block_size
    widths_pattern = [64, 96, 128]

    def _proj(out_f: int, blocks: int) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, int]:
        q_list: list[torch.Tensor] = []
        row_offs = torch.zeros((num_experts, out_f + 1), dtype=torch.int32)
        for e in range(num_experts):
            w = torch.tensor(
                [widths_pattern[(r + e) % len(widths_pattern)] for r in range(out_f)],
                dtype=torch.int32,
            )
            row_offs[e, 1:] = torch.cumsum(w, dim=0)
            nbytes = int(row_offs[e, -1].item()) * blocks
            q_list.append(torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=gen))
        max_bytes = max(int(q.numel()) for q in q_list)
        bscales = torch.randint(1, 200, (num_experts, out_f, blocks), dtype=torch.uint8, generator=gen)
        scales = torch.rand((num_experts, out_f), dtype=torch.float32, generator=gen) + 0.1
        return q_list, bscales, scales, row_offs, max_bytes

    gu_qs, gu_bs, gu_sc, gu_ro, gu_max = _proj(gate_up_out, gu_blocks)
    dn_qs, dn_bs, dn_sc, dn_ro, dn_max = _proj(hidden_size, dn_blocks)

    gu_q2d = torch.zeros((num_experts, gu_max), dtype=torch.uint8)
    dn_q2d = torch.zeros((num_experts, dn_max), dtype=torch.uint8)
    experts: list[dict[str, torch.Tensor]] = []
    for e in range(num_experts):
        gu_q2d[e, : gu_qs[e].numel()] = gu_qs[e]
        dn_q2d[e, : dn_qs[e].numel()] = dn_qs[e]
        experts.append(
            {
                "gate_up_qdata": gu_qs[e],
                "gate_up_block_scales": gu_bs[e],
                "gate_up_scale": gu_sc[e],
                "gate_up_row_offsets": gu_ro[e],
                "down_qdata": dn_qs[e],
                "down_block_scales": dn_bs[e],
                "down_scale": dn_sc[e],
                "down_row_offsets": dn_ro[e],
            }
        )

    ref = MoEWeights.from_quantized(
        gate_up_qdata=gu_q2d,
        gate_up_scale=gu_sc,
        down_qdata=dn_q2d,
        down_scale=dn_sc,
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn="swiglu",
        gate_up_block_scales=gu_bs,
        down_block_scales=dn_bs,
        gate_up_row_offsets=gu_ro,
        down_row_offsets=dn_ro,
        gate_up_block_size=block_size,
        down_block_size=block_size,
    )
    return ref, experts, gu_max, dn_max


def test_expert_pool_inference_mode_and_unloaded_guards() -> None:
    with torch.device("meta"):
        schema = SlotSchema({"w": (torch.float32, (8,))})
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=1 << 20, max_private_bytes=0)
    pool = ExpertPool(host, schema, device="cpu", tickets=TicketRing(rt))
    pool.register_group("L0", [{"w": torch.randn(8, dtype=torch.float32)} for _ in range(2)])

    with pytest.raises(RuntimeError, match="not loaded"):
        pool.stage_misses("L0", [0])
    with pytest.raises(RuntimeError, match="not loaded"):
        pool.stage_misses("L0", [0], bypass=True)

    with torch.inference_mode():
        pool.load(max_slots=2, scratch_slots=1)
    assert not pool.slab.is_inference()
    assert not pool.views["w"].is_inference()
    assert pool.scratch_views is not None and not pool.scratch_views["w"].is_inference()
    assert not pool.gpu_slot_maps["L0"].is_inference()


def test_expert_pool_lifecycle_budget_unload_and_warm_host_reuse(tmp_path: Path) -> None:
    torch.manual_seed(5)
    schema = SlotSchema({"w": (torch.float32, (16,))})
    raw = {f"e{i}": torch.randn(16, dtype=torch.float32) for i in range(6)}
    ckpt = tmp_path / "experts.safetensors"
    _write_safetensors(ckpt, raw)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=1 << 20, max_private_bytes=0)
    pool = ExpertPool(host, schema, device="cpu", tickets=TicketRing(rt))

    # Starts unloaded with 0 VRAM; groups can be registered before load().
    assert not pool.is_loaded and pool.max_slots == 0 and pool.vram_bytes == 0 and pool.gpu_slot_maps == {}
    with pytest.raises(RuntimeError, match="not loaded"):
        _ = pool.views
    with pytest.raises(RuntimeError, match="not loaded"):
        _ = pool.slab

    pool.register_group("L0", [{"w": idx[f"e{i}"]} for i in range(6)])
    assert not pool.is_loaded and pool.vram_bytes == 0 and pool.gpu_slot_maps == {}

    # Budget math accounts for record_stride, scratch_slots, slot_map_bytes, and registered cap.
    stride, smap_b = pool.record_stride, pool.slot_map_bytes
    assert smap_b == 6 * 4 and pool.slots_for_budget(0) == 0
    assert pool.slots_for_budget(3 * stride + smap_b, scratch_slots=1) == 2
    assert pool.slots_for_budget(100 * stride + smap_b, cap_to_registered=True) == 6
    assert pool.slots_for_budget(100 * stride + smap_b, cap_to_registered=False) == 100

    with pytest.raises(ValueError, match="cannot fit even 1"):
        pool.load(vram_budget=stride, scratch_slots=1)
    with pytest.raises(ValueError, match="at most one"):
        pool.load(max_slots=2, vram_budget=10 * stride)

    # Load from vram_budget -> stage experts (warms HostStore Tier 2a).
    allocated = pool.load(vram_budget=4 * stride + smap_b, scratch_slots=1)
    assert allocated == 3 and pool.is_loaded and pool.max_slots == 3 and pool.scratch_slots == 1
    assert pool.vram_bytes == 4 * stride + smap_b
    pairs, in_sc, rem = pool.stage_misses("L0", [0, 1, 2])
    assert not in_sc and not rem and len(pairs) == 3

    # Cannot unload while wave holds active readers (and must not sync streams on rejection).
    syncs_before = rt.fake_stats()["stream_syncs"]
    with pytest.raises(RuntimeError, match="cannot unload"):
        pool.unload()
    assert rt.fake_stats()["stream_syncs"] == syncs_before
    pool.release_wave([s for _, s in pairs])

    # Unload quiesces streams & releases GPU buffers while keeping HostStore Tier 2a warm!
    disk_reads_before = host.stats.disk_reads
    pool.unload()
    assert rt.fake_stats()["stream_syncs"] == syncs_before + 2
    assert not pool.is_loaded and pool.vram_bytes == 0 and pool.gpu_slot_maps == {}
    pool.unload()  # idempotent
    assert host.stats.tier2a_entries == 3

    # Default load() allocates full-VRAM slots for all registered experts; cached ones hit Tier 2a!
    assert pool.load() == 6 and pool.max_slots == 6 and pool.scratch_slots == 0
    with pool.resident_views(cache_in_ram=True) as res:
        for i in range(6):
            sid = int(res.expert_to_slot["L0"][i].item())
            torch.testing.assert_close(res.views["w"][sid], raw[f"e{i}"])
    assert host.stats.disk_reads == disk_reads_before + 3


def test_moe_slot_layout_wraps_all_formats_zero_copy_on_cpu() -> None:
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_private_bytes=0)

    # 1. ConvRot INT8 (gated swiglu + ungated gelu_tanh)
    for act in ("swiglu", "gelu_tanh"):
        layout = MoESlotLayout.convrot_int8(
            hidden_size=128, intermediate_size=64, activation_fn=act, group_size=64
        )
        pool = ExpertPool(host, layout.schema, max_slots=2, scratch_slots=1, device="cpu", tickets=TicketRing(rt))
        mw = layout.wrap_views(pool.views)
        assert mw.weight_format == "convrot_int8" and mw.num_slots == 2
        assert mw.gate_up_qdata.data_ptr() == pool.views["gate_up_qdata"].data_ptr()
        assert pool.scratch_views is not None
        assert layout.wrap_views(pool.scratch_views).num_slots == 1

    # 2. Uniform ConvRot Trellis
    tu = MoESlotLayout.convrot_trellis(
        hidden_size=256,
        intermediate_size=256,
        gate_up_block_size=256,
        down_block_size=256,
        gate_up_bytes_per_block=128,
        down_bytes_per_block=128,
    )
    pool_u = ExpertPool(host, tu.schema, max_slots=2, device="cpu", tickets=TicketRing(rt))
    mwu = tu.wrap_views(pool_u.views)
    assert mwu.weight_format == "convrot_trellis" and mwu.gate_up_row_offsets is None
    assert mwu.gate_up_qdata.data_ptr() == pool_u.views["gate_up_qdata"].data_ptr()

    # 3. 2-D variable-row ConvRot Trellis
    tv = MoESlotLayout.convrot_trellis(
        hidden_size=256,
        intermediate_size=256,
        gate_up_block_size=256,
        down_block_size=256,
        gate_up_slot_bytes=4096,
        down_slot_bytes=2048,
    )
    pool_v = ExpertPool(host, tv.schema, max_slots=2, device="cpu", tickets=TicketRing(rt))
    mwv = tv.wrap_views(pool_v.views)
    assert mwv.weight_format == "convrot_trellis" and mwv.gate_up_row_offsets is not None
    assert mwv.gate_up_qdata.data_ptr() == pool_v.views["gate_up_qdata"].data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_moe_slot_layout_live_moe_ffn_parity_all_formats() -> None:
    """Zero-copy ExpertPool slab views -> MoEWeights -> live piper_kernels.ops.moe_ffn parity."""
    device = torch.device("cuda:0")
    torch.manual_seed(31)
    num_experts, hidden_size, inter_size = 4, 256, 256
    x = torch.randn((6, hidden_size), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1], [0, 1], [2, 3]], dtype=torch.int32, device=device)
    topk_w = torch.full((6, 2), 0.5, dtype=torch.bfloat16, device=device)

    gu_hp = torch.randn((num_experts, 2 * inter_size, hidden_size), dtype=torch.bfloat16)
    dn_hp = torch.randn((num_experts, hidden_size, inter_size), dtype=torch.bfloat16)

    ref_int8 = MoEWeights.from_hp(gu_hp, dn_hp, weight_format="convrot_int8", group_size=64)
    exp_int8 = [
        {
            "gate_up_qdata": ref_int8.gate_up_qdata[e],
            "gate_up_scale": ref_int8.gate_up_scale[e],
            "down_qdata": ref_int8.down_qdata[e],
            "down_scale": ref_int8.down_scale[e],
        }
        for e in range(num_experts)
    ]
    layout_int8 = MoESlotLayout.convrot_int8(
        hidden_size=hidden_size, intermediate_size=inter_size, group_size=64
    )

    # Build uniform 4-bpw ConvRotTrellis storage directly (works on both AMD ROCm & NVIDIA CUDA).
    gen = torch.Generator().manual_seed(37)
    gu_out = 2 * inter_size
    gu_blocks, dn_blocks = hidden_size // 256, inter_size // 256
    ref_tru = MoEWeights.from_quantized(
        gate_up_qdata=torch.randint(0, 256, (num_experts, gu_out, gu_blocks, 128), dtype=torch.uint8, generator=gen),
        gate_up_block_scales=torch.randint(1, 200, (num_experts, gu_out, gu_blocks), dtype=torch.uint8, generator=gen),
        gate_up_scale=torch.rand((num_experts, gu_out), dtype=torch.float32, generator=gen) + 0.1,
        down_qdata=torch.randint(
            0, 256, (num_experts, hidden_size, dn_blocks, 128), dtype=torch.uint8, generator=gen
        ),
        down_block_scales=torch.randint(
            1, 200, (num_experts, hidden_size, dn_blocks), dtype=torch.uint8, generator=gen
        ),
        down_scale=torch.rand((num_experts, hidden_size), dtype=torch.float32, generator=gen) + 0.1,
        logical_dtype=torch.bfloat16,
        group_size=64,
        gate_up_block_size=256,
        down_block_size=256,
    )
    assert ref_tru.gate_up_block_scales is not None and ref_tru.down_block_scales is not None
    exp_tru = [
        {
            "gate_up_qdata": ref_tru.gate_up_qdata[e],
            "gate_up_block_scales": ref_tru.gate_up_block_scales[e],
            "gate_up_scale": ref_tru.gate_up_scale[e],
            "down_qdata": ref_tru.down_qdata[e],
            "down_block_scales": ref_tru.down_block_scales[e],
            "down_scale": ref_tru.down_scale[e],
        }
        for e in range(num_experts)
    ]
    layout_tru = MoESlotLayout.convrot_trellis(
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        gate_up_block_size=ref_tru.gate_up_block_size,
        down_block_size=ref_tru.down_block_size,
        gate_up_bytes_per_block=128,
        down_bytes_per_block=128,
        group_size=64,
    )

    ref_trv, exp_trv, gu_max, dn_max = _make_varrow_trellis_moe(
        num_experts, hidden_size=hidden_size, intermediate_size=inter_size, block_size=256
    )
    layout_trv = MoESlotLayout.convrot_trellis(
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        gate_up_block_size=256,
        down_block_size=256,
        gate_up_slot_bytes=gu_max,
        down_slot_bytes=dn_max,
        group_size=64,
    )

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

    for tag, layout, ref_cpu, experts in (
        ("int8", layout_int8, ref_int8, exp_int8),
        ("trellis_uniform", layout_tru, ref_tru, exp_tru),
        ("trellis_varrow", layout_trv, ref_trv, exp_trv),
    ):
        ref_gpu = MoEWeights.from_quantized(
            gate_up_qdata=ref_cpu.gate_up_qdata.to(device),
            gate_up_scale=ref_cpu.gate_up_scale.to(device),
            down_qdata=ref_cpu.down_qdata.to(device),
            down_scale=ref_cpu.down_scale.to(device),
            logical_dtype=ref_cpu.logical_dtype,
            group_size=ref_cpu.group_size,
            activation_fn=ref_cpu.activation_fn,
            gate_up_block_scales=(
                None if ref_cpu.gate_up_block_scales is None else ref_cpu.gate_up_block_scales.to(device)
            ),
            down_block_scales=(
                None if ref_cpu.down_block_scales is None else ref_cpu.down_block_scales.to(device)
            ),
            gate_up_row_offsets=(
                None if ref_cpu.gate_up_row_offsets is None else ref_cpu.gate_up_row_offsets.to(device)
            ),
            down_row_offsets=(
                None if ref_cpu.down_row_offsets is None else ref_cpu.down_row_offsets.to(device)
            ),
            gate_up_block_size=ref_cpu.gate_up_block_size,
            down_block_size=ref_cpu.down_block_size,
        )
        y_ref = moe_ffn(x, ref_gpu, topk_ids, topk_w)

        pool = ExpertPool(host, layout.schema, device=device)
        pool.register_group("L0", experts)
        pool.load(max_slots=num_experts, scratch_slots=2)

        # 1. Full-VRAM resident_views() -> zero-copy MoEWeights -> moe_ffn!
        with pool.resident_views(cache_in_ram=True) as res:
            mw = layout.wrap_views(res.views)
            y_res = moe_ffn(x, mw, topk_ids, topk_w, expert_to_slot=res.expert_to_slot["L0"])
        assert torch.equal(y_res, y_ref), f"{tag} resident_views moe_ffn mismatch"

        # 2. Unload -> reload into 2 slots + 2 scratch slots -> bypass=True wave accumulation!
        pool.unload()
        assert not pool.is_loaded and pool.vram_bytes == 0
        pool.load(max_slots=2, scratch_slots=2)
        y_wave = torch.zeros_like(y_ref)
        y_wave_ref = torch.zeros_like(y_ref)
        with pool.waves("L0", [0, 1, 2, 3], bypass=True) as ws:
            for wave in ws:
                mw_w = layout.wrap_views(wave.views)
                moe_ffn(
                    x,
                    mw_w,
                    topk_ids,
                    topk_w,
                    expert_to_slot=wave.expert_to_slot,
                    out=y_wave,
                    accumulate=True,
                )
                ref_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
                for eid in wave.expert_ids:
                    ref_map[eid] = eid
                moe_ffn(
                    x,
                    ref_gpu,
                    topk_ids,
                    topk_w,
                    expert_to_slot=ref_map,
                    out=y_wave_ref,
                    accumulate=True,
                )
        assert torch.equal(y_wave, y_wave_ref), f"{tag} scratch waves moe_ffn mismatch"
        pool.unload()


def _slice_int8_moe(ref: MoEWeights, sl: slice, device: str) -> MoEWeights:
    return MoEWeights.from_quantized(
        gate_up_qdata=ref.gate_up_qdata[sl].to(device),
        gate_up_scale=ref.gate_up_scale[sl].to(device),
        down_qdata=ref.down_qdata[sl].to(device),
        down_scale=ref.down_scale[sl].to(device),
        logical_dtype=ref.logical_dtype,
        group_size=ref.group_size,
    )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 CUDA/ROCm GPUs")
def test_multi_gpu_expert_pool_strict_device_scoping() -> None:
    """Two ExpertPools on cuda:0 and cuda:1 stay strictly on their bound GPUs regardless of global device."""
    torch.manual_seed(41)
    hidden_size, inter_size = 256, 256
    gu_hp = torch.randn((4, 2 * inter_size, hidden_size), dtype=torch.bfloat16)
    dn_hp = torch.randn((4, hidden_size, inter_size), dtype=torch.bfloat16)
    ref_int8 = MoEWeights.from_hp(gu_hp, dn_hp, weight_format="convrot_int8", group_size=64)
    experts = [
        {
            "gate_up_qdata": ref_int8.gate_up_qdata[e],
            "gate_up_scale": ref_int8.gate_up_scale[e],
            "down_qdata": ref_int8.down_qdata[e],
            "down_scale": ref_int8.down_scale[e],
        }
        for e in range(4)
    ]
    layout = MoESlotLayout.convrot_int8(
        hidden_size=hidden_size, intermediate_size=inter_size, group_size=64
    )
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

    # Deliberately set thread-global CUDA device to the OPPOSITE GPU on every call!
    torch.cuda.set_device(1)
    pool0 = ExpertPool(host, layout.schema, device="cuda:0")
    pool0.register_group("L0", experts[:2])
    pool0.load(max_slots=2, scratch_slots=1)

    torch.cuda.set_device(0)
    pool1 = ExpertPool(host, layout.schema, device="cuda:1")
    pool1.register_group("L0", experts[2:])
    pool1.load(max_slots=2, scratch_slots=1)

    assert pool0.slab.device == torch.device("cuda:0") and pool0.gpu_slot_maps["L0"].device == torch.device("cuda:0")
    assert pool1.slab.device == torch.device("cuda:1") and pool1.gpu_slot_maps["L0"].device == torch.device("cuda:1")

    x = torch.randn((4, hidden_size), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int32)
    topk_w = torch.full((4, 2), 0.5, dtype=torch.bfloat16)
    ref0, ref1 = _slice_int8_moe(ref_int8, slice(0, 2), "cuda:0"), _slice_int8_moe(ref_int8, slice(2, 4), "cuda:1")
    y0_ref = moe_ffn(x.to("cuda:0"), ref0, topk_ids.to("cuda:0"), topk_w.to("cuda:0"))
    y1_ref = moe_ffn(x.to("cuda:1"), ref1, topk_ids.to("cuda:1"), topk_w.to("cuda:1"))

    torch.cuda.set_device(1)
    y0_acc, y0_acc_ref = torch.zeros_like(y0_ref), torch.zeros_like(y0_ref)
    with pool0.waves("L0", [0, 1], bypass=True) as ws0:
        for w in ws0:
            assert w.expert_to_slot.device == torch.device("cuda:0")
            moe_ffn(
                x.to("cuda:0"), layout.wrap_views(w.views), topk_ids.to("cuda:0"), topk_w.to("cuda:0"),
                expert_to_slot=w.expert_to_slot, out=y0_acc, accumulate=True,
            )
            rmap = torch.tensor([e if e in w.expert_ids else -1 for e in range(2)], dtype=torch.int32, device="cuda:0")
            moe_ffn(
                x.to("cuda:0"), ref0, topk_ids.to("cuda:0"), topk_w.to("cuda:0"),
                expert_to_slot=rmap, out=y0_acc_ref, accumulate=True,
            )
    assert y0_acc.device == torch.device("cuda:0") and torch.equal(y0_acc, y0_acc_ref)

    torch.cuda.set_device(0)
    with pool1.resident_views(cache_in_ram=True) as res1:
        assert res1.slab.device == torch.device("cuda:1")
        y1 = moe_ffn(
            x.to("cuda:1"), layout.wrap_views(res1.views), topk_ids.to("cuda:1"), topk_w.to("cuda:1"),
            expert_to_slot=res1.expert_to_slot["L0"],
        )
        assert y1.device == torch.device("cuda:1") and torch.equal(y1, y1_ref)

    # Unload + reload under opposite global device & inference_mode still targets bound GPU.
    torch.cuda.set_device(1)
    pool0.unload()
    with torch.inference_mode():
        pool0.load(max_slots=2)
    assert pool0.slab.device == torch.device("cuda:0") and pool0.gpu_slot_maps["L0"].device == torch.device("cuda:0")
    assert not any(t.is_inference() for t in (pool0.slab, pool0.views["gate_up_qdata"], pool0.gpu_slot_maps["L0"]))
    with pool0.resident_views(cache_in_ram=True) as res0:
        y0_reloaded = moe_ffn(
            x.to("cuda:0"), layout.wrap_views(res0.views), topk_ids.to("cuda:0"), topk_w.to("cuda:0"),
            expert_to_slot=res0.expert_to_slot["L0"],
        )
        assert y0_reloaded.device == torch.device("cuda:0") and torch.equal(y0_reloaded, y0_ref)

    pool0.unload()
    pool1.unload()
    torch.cuda.set_device(0)
