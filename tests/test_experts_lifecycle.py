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
    """Construct 4-byte-aligned 1-D variable-row ConvRotTrellis MoEWeights + per-expert field dicts."""
    gen = torch.Generator().manual_seed(seed)
    gate_up_out = 2 * intermediate_size
    gu_blocks = hidden_size // block_size
    dn_blocks = intermediate_size // block_size
    widths_pattern = [64, 96, 128]

    def _proj(
        out_f: int, blocks: int
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        q_list: list[torch.Tensor] = []
        row_offs = torch.zeros((num_experts, out_f + 1), dtype=torch.int32)
        slot_offs: list[int] = []
        cursor = 0
        for e in range(num_experts):
            w = torch.tensor(
                [widths_pattern[(r + e) % len(widths_pattern)] for r in range(out_f)],
                dtype=torch.int32,
            )
            row_offs[e, 1:] = torch.cumsum(w, dim=0)
            nbytes = int(row_offs[e, -1].item()) * blocks
            q_list.append(torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=gen))
            slot_offs.append(cursor)
            cursor += nbytes
        max_bytes = max(int(q.numel()) for q in q_list)
        q1d = torch.cat(q_list)
        bscales = torch.randint(1, 200, (num_experts, out_f, blocks), dtype=torch.uint8, generator=gen)
        scales = torch.rand((num_experts, out_f), dtype=torch.float32, generator=gen) + 0.1
        return q_list, q1d, torch.tensor(slot_offs, dtype=torch.int64), bscales, scales, row_offs, max_bytes

    gu_qs, gu_q1d, gu_so, gu_bs, gu_sc, gu_ro, gu_max = _proj(gate_up_out, gu_blocks)
    dn_qs, dn_q1d, dn_so, dn_bs, dn_sc, dn_ro, dn_max = _proj(hidden_size, dn_blocks)

    experts: list[dict[str, torch.Tensor]] = [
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
        for e in range(num_experts)
    ]

    ref = MoEWeights.from_quantized(
        gate_up_qdata=gu_q1d,
        gate_up_scale=gu_sc,
        down_qdata=dn_q1d,
        down_scale=dn_sc,
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn="swiglu",
        gate_up_block_scales=gu_bs,
        down_block_scales=dn_bs,
        gate_up_row_offsets=gu_ro,
        down_row_offsets=dn_ro,
        gate_up_slot_offsets=gu_so,
        down_slot_offsets=dn_so,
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
        with pool.views():
            pass
    with pytest.raises(RuntimeError, match="not loaded"):
        pool.promote()
    with pytest.raises(RuntimeError, match="not loaded"):
        with pool.waves("L0", [0]) as ws:
            _ = list(ws)

    with torch.inference_mode():
        pool.load(max_slots=2, scratch_slots=1)
    assert pool.vram_slab is not None and not pool.vram_slab.is_inference()
    assert pool.vram_views is not None and not pool.vram_views["w"].is_inference()
    assert pool.scratch_views is not None and not pool.scratch_views["w"].is_inference()
    assert not pool.vram_slot_maps["L0"].is_inference()
    pool.unload()


def test_expert_pool_lifecycle_budget_unload_and_reload(tmp_path: Path) -> None:
    torch.manual_seed(5)
    schema = SlotSchema({"w": (torch.float32, (16,))})
    raw = {f"e{i}": torch.randn(16, dtype=torch.float32) for i in range(6)}
    ckpt = tmp_path / "experts.safetensors"
    _write_safetensors(ckpt, raw)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=1 << 20, max_private_bytes=0)
    pool = ExpertPool(host, schema, device="cpu", tickets=TicketRing(rt))

    # Starts unloaded with 0 VRAM; groups are registered before load().
    assert (
        not pool.is_loaded
        and pool.max_slots == 0
        and pool.vram_bytes == 0
        and pool.vram_slab is None
        and pool.vram_views is None
        and pool.vram_slot_maps == {}
    )

    pool.register_group("L0", [{"w": idx[f"e{i}"]} for i in range(6)])
    assert not pool.is_loaded and pool.vram_bytes == 0 and pool.vram_slot_maps == {}

    # Budget math accounts for record_stride, scratch_slots, 3x hybrid maps vs 1x full-VRAM map.
    stride, smap_b = pool.record_stride, pool.slot_map_bytes
    assert smap_b == 6 * 4 and pool.slots_for_budget(0) == 0
    assert pool.slots_for_budget(3 * stride + 3 * smap_b, scratch_slots=1) == 2
    assert pool.slots_for_budget(6 * stride + smap_b) == 6
    assert pool.slots_for_budget(100 * stride + smap_b, cap_to_registered=True) == 6
    assert pool.slots_for_budget(100 * stride + smap_b, cap_to_registered=False) == 100

    with pytest.raises(ValueError, match="cannot fit"):
        pool.load(vram_budget=stride, scratch_slots=1)
    with pytest.raises(ValueError, match="at most one"):
        pool.load(max_slots=2, vram_budget=10 * stride)

    # Load from partial vram_budget -> exclusive 3 VRAM + 4 host (3 cold + 1 spare) + 1 scratch.
    allocated = pool.load(vram_budget=4 * stride + 3 * smap_b, scratch_slots=1)
    assert allocated == 3 and pool.is_loaded and not pool.is_all_vram
    assert pool.max_slots == 3 and pool.host_slots == 4 and pool.scratch_slots == 1
    assert pool.vram_bytes == 4 * stride + 3 * smap_b
    assert host.stats.tier2a_entries == 0

    # Cannot unload while views() session is active (and must not sync streams on rejection).
    syncs_before = rt.fake_stats()["stream_syncs"]
    with pool.views() as ev:
        assert ev.vram_views is not None and ev.host_views is not None
        with pytest.raises(RuntimeError, match="cannot unload"):
            pool.unload()
        assert rt.fake_stats()["stream_syncs"] == syncs_before

    # Unload quiesces streams & releases GPU/host buffers cleanly (idempotent).
    pool.unload()
    assert rt.fake_stats()["stream_syncs"] == syncs_before + 2
    assert not pool.is_loaded and pool.vram_bytes == 0 and pool.vram_slot_maps == {}
    pool.unload()

    # Default load() allocates full-VRAM slots for all registered experts with 1x map overhead!
    assert pool.load() == 6 and pool.is_all_vram and pool.max_slots == 6 and pool.host_slots == 0
    assert pool.vram_bytes == 6 * stride + smap_b
    with pool.views() as ev_full:
        assert ev_full.vram_views is not None and ev_full.host_views is None and not ev_full.hit_counts
        for i in range(6):
            sid = int(ev_full.vram_slot_maps["L0"][i].item())
            torch.testing.assert_close(ev_full.vram_views["w"][sid], raw[f"e{i}"])
    pool.unload()


def test_moe_slot_layout_wraps_all_formats_zero_copy_on_cpu() -> None:
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_private_bytes=0)

    def _dummy_experts(schema: SlotSchema, n: int) -> list[dict[str, torch.Tensor]]:
        return [
            {f.name: torch.zeros(f.shape, dtype=f.dtype) for f in schema.fields}
            for _ in range(n)
        ]

    # 1. ConvRot INT8 (gated swiglu + ungated gelu_tanh)
    for act in ("swiglu", "gelu_tanh"):
        layout = MoESlotLayout.convrot_int8(
            hidden_size=128, intermediate_size=64, activation_fn=act, group_size=64
        )
        pool = ExpertPool(host, layout.schema, device="cpu", tickets=TicketRing(rt))
        pool.register_group("L0", _dummy_experts(layout.schema, 2))
        pool.load(max_slots=2, scratch_slots=1)
        assert pool.vram_views is not None and pool.scratch_views is not None
        mw = layout.wrap_views(pool.vram_views)
        assert mw.weight_format == "convrot_int8" and mw.num_slots == 2
        assert mw.gate_up_qdata.data_ptr() == pool.vram_views["gate_up_qdata"].data_ptr()
        assert layout.wrap_views(pool.scratch_views).num_slots == 1
        pool.unload()

    # 2. 1-D variable-row ConvRot Trellis (4-byte-aligned slot drawers + static slot_offsets)
    for bad_bytes in (0, -4, 4098):
        with pytest.raises(ValueError, match="multiple of 4"):
            MoESlotLayout.convrot_trellis(
                hidden_size=256,
                intermediate_size=256,
                gate_up_block_size=256,
                down_block_size=256,
                gate_up_slot_bytes=bad_bytes,
                down_slot_bytes=2048,
            )

    _, tv_experts, gu_max, dn_max = _make_varrow_trellis_moe(
        num_experts=3, hidden_size=256, intermediate_size=256, block_size=256, seed=11
    )
    tv = MoESlotLayout.convrot_trellis(
        hidden_size=256,
        intermediate_size=256,
        gate_up_block_size=256,
        down_block_size=256,
        gate_up_slot_bytes=gu_max,
        down_slot_bytes=dn_max,
    )
    pool_v = ExpertPool(host, tv.schema, device="cpu", tickets=TicketRing(rt))
    pool_v.register_group("L0", tv_experts)
    with torch.inference_mode():
        pool_v.load(max_slots=2, scratch_slots=1)
    assert (
        pool_v.vram_slab is not None
        and pool_v.vram_views is not None
        and pool_v.host_slab is not None
        and pool_v.host_views is not None
        and pool_v.scratch_views is not None
    )
    stride = tv.schema.record_stride
    gu_off = tv.schema.field_by_name["gate_up_qdata"].record_offset
    dn_off = tv.schema.field_by_name["down_qdata"].record_offset
    for slab, views, nslots in (
        (pool_v.vram_slab, pool_v.vram_views, 2),
        (pool_v.host_slab, pool_v.host_views, 2),
        (None, pool_v.scratch_views, 1),
    ):
        mwv = tv.wrap_views(views)
        assert mwv.weight_format == "convrot_trellis" and mwv.num_slots == nslots
        assert mwv.gate_up_qdata.ndim == 1 and mwv.down_qdata.ndim == 1
        assert mwv.gate_up_qdata.data_ptr() == mwv.down_qdata.data_ptr()
        if slab is not None:
            assert mwv.gate_up_qdata.data_ptr() == slab.data_ptr()
            assert mwv.gate_up_qdata.numel() == slab.numel()
        assert mwv.gate_up_row_offsets is not None and mwv.down_row_offsets is not None
        assert mwv.gate_up_slot_offsets is not None and mwv.down_slot_offsets is not None
        assert not mwv.gate_up_slot_offsets.is_inference() and not mwv.down_slot_offsets.is_inference()
        idx = torch.arange(nslots, dtype=torch.int64)
        assert torch.equal(mwv.gate_up_slot_offsets, idx * stride + gu_off)
        assert torch.equal(mwv.down_slot_offsets, idx * stride + dn_off)
        # Repeated wrap_views() reuses the static precomputed slot_offsets (zero per-step allocations).
        mwv2 = tv.wrap_views(views)
        assert mwv2.gate_up_slot_offsets is mwv.gate_up_slot_offsets
        assert mwv2.down_slot_offsets is mwv.down_slot_offsets
    pool_v.unload()


def test_expert_pool_trellis_vram_budget_accounts_for_slot_offsets() -> None:
    """Variable-byte Trellis schemas include static int64 slot_offsets in vram_bytes and budgets."""
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_private_bytes=0)
    _, experts, gu_max, dn_max = _make_varrow_trellis_moe(
        num_experts=4, hidden_size=256, intermediate_size=256, block_size=256, seed=13
    )
    tv = MoESlotLayout.convrot_trellis(
        hidden_size=256,
        intermediate_size=256,
        gate_up_block_size=256,
        down_block_size=256,
        gate_up_slot_bytes=gu_max,
        down_slot_bytes=dn_max,
    )
    pool = ExpertPool(host, tv.schema, device="cpu", tickets=TicketRing(rt))
    stride = tv.schema.record_stride
    off = 16  # 2 variable_bytes fields (gate_up_qdata, down_qdata) * 8B int64 per slot
    slot_unit = stride + off

    # Before registering groups (total == 0), each slot costs stride + 16B.
    assert pool.slots_for_budget(3 * slot_unit - 1, scratch_slots=1) == 1
    assert pool.slots_for_budget(3 * slot_unit, scratch_slots=1) == 2

    pool.register_group("L0", experts)
    smap_b = pool.slot_map_bytes
    sc = 1

    # 1. Exact 0-VRAM minimum budget (scratch + host slot_offsets + 1x slot map).
    zero_min = sc * slot_unit + smap_b + 4 * off
    with pytest.raises(ValueError, match="cannot fit"):
        pool.load(vram_budget=zero_min - 1, scratch_slots=sc)
    assert pool.load(vram_budget=zero_min, scratch_slots=sc) == 0
    assert pool.vram_bytes == zero_min

    # 2. Exact hybrid budget for 2 VRAM + 3 host (2 cold + 1 spare) + 1 scratch + 3x maps.
    hybrid_2 = (2 + sc) * stride + 3 * smap_b + (4 + 1 + sc) * off
    assert pool.slots_for_budget(hybrid_2 - 1, scratch_slots=sc) == 1
    assert pool.slots_for_budget(hybrid_2, scratch_slots=sc) == 2
    assert pool.load(vram_budget=hybrid_2, scratch_slots=sc) == 2
    assert pool.host_slots == 3 and pool.vram_bytes == hybrid_2
    assert pool.vram_views is not None and pool.host_views is not None and pool.scratch_views is not None
    # Verify vram_bytes equals exact sum of device slabs, maps, hit_counts, and static slot_offsets.
    actual_bytes = (
        (pool.max_slots + pool.scratch_slots) * stride
        + 3 * smap_b
        + sum(
            mw.gate_up_slot_offsets.nbytes + mw.down_slot_offsets.nbytes
            for mw in (
                tv.wrap_views(pool.vram_views),
                tv.wrap_views(pool.host_views),
                tv.wrap_views(pool.scratch_views),
            )
            if mw.gate_up_slot_offsets is not None and mw.down_slot_offsets is not None
        )
    )
    assert pool.vram_bytes == actual_bytes

    # 3. Exact full-VRAM budget (4 VRAM + 1 scratch + 1x map, 0 host).
    full_min = (4 + sc) * slot_unit + smap_b
    assert pool.slots_for_budget(full_min - 1, scratch_slots=sc) < 4
    assert pool.slots_for_budget(full_min, scratch_slots=sc) == 4
    assert pool.load(vram_budget=full_min, scratch_slots=sc) == 4
    assert pool.is_all_vram and pool.vram_bytes == full_min

    # 4. Uncapped full-VRAM slot calculation also accounts for per-slot offset bytes.
    uncapped_6 = (6 + sc) * slot_unit + smap_b
    assert pool.slots_for_budget(uncapped_6 - 1, scratch_slots=sc, cap_to_registered=False) == 5
    assert pool.slots_for_budget(uncapped_6, scratch_slots=sc, cap_to_registered=False) == 6
    pool.unload()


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
            gate_up_slot_offsets=(
                None if ref_cpu.gate_up_slot_offsets is None else ref_cpu.gate_up_slot_offsets.to(device)
            ),
            down_slot_offsets=(
                None if ref_cpu.down_slot_offsets is None else ref_cpu.down_slot_offsets.to(device)
            ),
            gate_up_block_size=ref_cpu.gate_up_block_size,
            down_block_size=ref_cpu.down_block_size,
        )
        y_ref = moe_ffn(x, ref_gpu, topk_ids, topk_w)

        pool = ExpertPool(host, layout.schema, device=device)
        pool.register_group("L0", experts)
        pool.load(max_slots=num_experts, scratch_slots=2)

        # 1. Full-VRAM views() -> zero-copy MoEWeights -> moe_ffn!
        with pool.views() as ev:
            assert ev.vram_views is not None and ev.host_views is None
            mw = layout.wrap_views(ev.vram_views)
            y_res = moe_ffn(x, mw, topk_ids, topk_w, expert_to_slot=ev.vram_slot_maps["L0"])
        assert torch.equal(y_res, y_ref), f"{tag} full-VRAM views moe_ffn mismatch"

        # 2. Unload -> reload into 2 VRAM slots + 2 scratch slots -> prefill waves() accumulation!
        pool.unload()
        assert not pool.is_loaded and pool.vram_bytes == 0
        pool.load(max_slots=2, scratch_slots=2)
        y_wave = torch.zeros_like(y_ref)
        y_wave_ref = torch.zeros_like(y_ref)
        with pool.waves("L0", [0, 1, 2, 3]) as ws:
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
    ref_int8 = MoEWeights.from_hp(
        torch.randn((4, 2 * inter_size, hidden_size), dtype=torch.bfloat16),
        torch.randn((4, hidden_size, inter_size), dtype=torch.bfloat16),
        weight_format="convrot_int8",
        group_size=64,
    )
    experts = [
        {
            "gate_up_qdata": ref_int8.gate_up_qdata[e],
            "gate_up_scale": ref_int8.gate_up_scale[e],
            "down_qdata": ref_int8.down_qdata[e],
            "down_scale": ref_int8.down_scale[e],
        }
        for e in range(4)
    ]
    layout = MoESlotLayout.convrot_int8(hidden_size=hidden_size, intermediate_size=inter_size, group_size=64)
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

    try:
        # Deliberately set thread-global CUDA device to the OPPOSITE GPU on every call!
        torch.cuda.set_device(1)
        pool0 = ExpertPool(host, layout.schema, device="cuda:0")
        pool0.register_group("L0", experts[:2])
        pool0.load(max_slots=1, scratch_slots=1)

        torch.cuda.set_device(0)
        pool1 = ExpertPool(host, layout.schema, device="cuda:1")
        pool1.register_group("L0", experts[2:])
        pool1.load(max_slots=2, scratch_slots=1)

        assert pool0.vram_slab is not None and pool0.vram_slab.device == torch.device("cuda:0")
        assert pool1.vram_slab is not None and pool1.vram_slab.device == torch.device("cuda:1")
        assert (
            pool0.vram_slot_maps["L0"].device == torch.device("cuda:0")
            and pool1.vram_slot_maps["L0"].device == torch.device("cuda:1")
        )

        x = torch.randn((4, hidden_size), dtype=torch.bfloat16)
        topk_ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int32)
        topk_w = torch.full((4, 2), 0.5, dtype=torch.bfloat16)
        ref0, ref1 = _slice_int8_moe(ref_int8, slice(0, 2), "cuda:0"), _slice_int8_moe(ref_int8, slice(2, 4), "cuda:1")
        y0_ref = moe_ffn(x.to("cuda:0"), ref0, topk_ids.to("cuda:0"), topk_w.to("cuda:0"))
        y1_ref = moe_ffn(x.to("cuda:1"), ref1, topk_ids.to("cuda:1"), topk_w.to("cuda:1"))

        torch.cuda.set_device(1)
        y0_acc, y0_acc_ref = torch.zeros_like(y0_ref), torch.zeros_like(y0_ref)
        with pool0.waves("L0", [0, 1]) as ws0:
            for w in ws0:
                assert w.expert_to_slot.device == torch.device("cuda:0")
                moe_ffn(
                    x.to("cuda:0"), layout.wrap_views(w.views), topk_ids.to("cuda:0"), topk_w.to("cuda:0"),
                    expert_to_slot=w.expert_to_slot, out=y0_acc, accumulate=True,
                )
                rmap = torch.tensor(
                    [e if e in w.expert_ids else -1 for e in range(2)], dtype=torch.int32, device="cuda:0"
                )
                moe_ffn(
                    x.to("cuda:0"), ref0, topk_ids.to("cuda:0"), topk_w.to("cuda:0"),
                    expert_to_slot=rmap, out=y0_acc_ref, accumulate=True,
                )
        assert y0_acc.device == torch.device("cuda:0") and torch.equal(y0_acc, y0_acc_ref)

        for pool, dev_str, opp, y_ref in ((pool1, "cuda:1", 0, y1_ref), (pool0, "cuda:0", 1, y0_ref)):
            torch.cuda.set_device(opp)
            if pool is pool0:
                pool.unload()
                with torch.inference_mode():
                    pool.load(max_slots=2)
                assert pool.vram_slab is not None and pool.vram_views is not None
                assert not any(
                    t.is_inference()
                    for t in (pool.vram_slab, pool.vram_views["gate_up_qdata"], pool.vram_slot_maps["L0"])
                )
            with pool.views() as ev:
                assert ev.vram_slab is not None and ev.vram_slab.device == torch.device(dev_str)
                assert ev.vram_views is not None
                y = moe_ffn(
                    x.to(dev_str), layout.wrap_views(ev.vram_views), topk_ids.to(dev_str), topk_w.to(dev_str),
                    expert_to_slot=ev.vram_slot_maps["L0"],
                )
                assert y.device == torch.device(dev_str) and torch.equal(y, y_ref)
            pool.unload()
    finally:
        torch.cuda.set_device(0)


def _mutate_trellis_experts(
    valid_experts: list[dict[str, torch.Tensor]],
    expert_idx: int,
    field: str,
    value: torch.Tensor,
) -> list[dict[str, torch.Tensor]]:
    cloned = [{k: v.clone() for k, v in e.items()} for e in valid_experts]
    cloned[expert_idx][field] = value
    return cloned


def test_expert_pool_trellis_validates_row_offsets_and_fails_closed(tmp_path: Path) -> None:
    """ExpertPool.register_group() validates Trellis row_offsets on CPU and leaks nothing on failure."""
    hidden, inter, block_size = 256, 256, 256
    _, valid_experts, gu_max, dn_max = _make_varrow_trellis_moe(
        num_experts=2,
        hidden_size=hidden,
        intermediate_size=inter,
        block_size=block_size,
        seed=17,
    )
    layout = MoESlotLayout.convrot_trellis(
        hidden_size=hidden,
        intermediate_size=inter,
        gate_up_block_size=block_size,
        down_block_size=block_size,
        gate_up_slot_bytes=gu_max,
        down_slot_bytes=dn_max,
        group_size=64,
    )
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_private_bytes=0)

    gu_ro0 = valid_experts[0]["gate_up_row_offsets"]
    out_gu = gu_ro0.numel() - 1
    nonmono = gu_ro0.clone()
    nonmono[2] = 0
    bad_second = _mutate_trellis_experts(
        valid_experts, 1, "down_row_offsets", torch.zeros_like(valid_experts[1]["down_row_offsets"])
    )
    cases: list[tuple[str, list[dict[str, torch.Tensor]], str]] = [
        ("nonzero_start", _mutate_trellis_experts(valid_experts, 0, "gate_up_row_offsets", gu_ro0 + 64), "start at 0"),
        ("non_monotonic", _mutate_trellis_experts(valid_experts, 0, "gate_up_row_offsets", nonmono), "multiples of 4"),
        (
            "unaligned",
            _mutate_trellis_experts(
                valid_experts, 0, "gate_up_row_offsets", torch.arange(0, (out_gu + 1) * 70, 70, dtype=torch.int32)
            ),
            "multiples of 4",
        ),
        (
            "below_2bpw",
            _mutate_trellis_experts(
                valid_experts, 0, "gate_up_row_offsets", torch.arange(0, (out_gu + 1) * 32, 32, dtype=torch.int32)
            ),
            "multiples of 4",
        ),
        (
            "above_6bpw",
            _mutate_trellis_experts(
                valid_experts, 0, "gate_up_row_offsets", torch.arange(0, (out_gu + 1) * 256, 256, dtype=torch.int32)
            ),
            "multiples of 4",
        ),
        (
            "exceeds_qdata",
            _mutate_trellis_experts(valid_experts, 1, "down_qdata", valid_experts[1]["down_qdata"][:-4].clone()),
            "shorter than row_offsets",
        ),
        ("all_zero_second_expert", bad_second, "multiples of 4"),
    ]

    for tag, bad_experts, match in cases:
        pool = ExpertPool(host, layout.schema, device="cpu", tickets=TicketRing(rt))
        before_bytes = host.stats.pinned_used_bytes + host.stats.private_used_bytes
        with pytest.raises(ValueError, match=match):
            pool.register_group("L0", bad_experts)
        assert pool.total_registered_experts == 0, f"{tag} left partial group registered"
        assert (
            host.stats.pinned_used_bytes + host.stats.private_used_bytes == before_bytes
        ), f"{tag} leaked HostStore bytes"

    # FileSlice-backed bad row_offsets must also fail closed, while valid FileSlice experts succeed.
    bad_file = tmp_path / "bad_moe.safetensors"
    _write_safetensors(bad_file, {f"e{i}.{k}": v for i, e in enumerate(bad_second) for k, v in e.items()})
    idx_bad = SafetensorsIndex.open(bad_file)
    pool_bad = ExpertPool(host, layout.schema, device="cpu", tickets=TicketRing(rt))
    with pytest.raises(ValueError, match="multiples of 4"):
        pool_bad.register_group("L0", [{k: idx_bad[f"e{i}.{k}"] for k in e} for i, e in enumerate(bad_second)])
    assert pool_bad.total_registered_experts == 0

    good_file = tmp_path / "good_moe.safetensors"
    _write_safetensors(good_file, {f"e{i}.{k}": v for i, e in enumerate(valid_experts) for k, v in e.items()})
    idx_good = SafetensorsIndex.open(good_file)
    pool_good = ExpertPool(host, layout.schema, device="cpu", tickets=TicketRing(rt))
    pool_good.register_group("L0", [{k: idx_good[f"e{i}.{k}"] for k in e} for i, e in enumerate(valid_experts)])
    assert pool_good.load(max_slots=2) == 2
    pool_good.unload()
