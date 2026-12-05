"""Tests for SlabPool lifecycle (unload/load/vram_budget), multi-GPU device scoping, and from_storage views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from piper_kernels.ops import moe_ffn
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

from piper_loader import (
    SlabPool,
    GpuRuntime,
    HostStore,
    QuantizedSpec,
    SafetensorsIndex,
    SlotSchema,
    TicketRing,
)
from tests.test_slicing_and_reshape import _write_safetensors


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
    seed: int = 17,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, list[dict[str, QuantizedSpec]]]:
    """Construct 3-D variable-row ConvRotTrellisTensor pair + per-expert 2-D QuantizedSpec dicts."""
    gen = torch.Generator().manual_seed(seed)
    gate_up_out = 2 * intermediate_size
    gu_blocks = hidden_size // block_size
    dn_blocks = intermediate_size // block_size
    meta = {"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16}

    def _proj(out_f: int, blocks: int) -> tuple[ConvRotTrellisTensor, list[QuantizedSpec]]:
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

    ref_gu, gu_specs = _proj(gate_up_out, gu_blocks)
    ref_dn, dn_specs = _proj(hidden_size, dn_blocks)
    experts = [{"gate_up": gu_specs[e], "down": dn_specs[e]} for e in range(num_experts)]
    return ref_gu, ref_dn, experts


def _slice_int8_3d(w: ConvRotInt8Tensor, sl: slice, device: str) -> ConvRotInt8Tensor:
    return ConvRotInt8Tensor.from_storage(
        {"qdata": w.qdata[sl].to(device), "scale": w.scale[sl].to(device)},
        {"group_size": w.group_size, "dtype": w.dtype},
    )


def test_expert_pool_inference_mode_and_unloaded_guards() -> None:
    with torch.device("meta"):
        schema = SlotSchema({"w": (torch.float32, (8,))})
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=1 << 20, max_private_bytes=0)
    pool = SlabPool(host, schema, device="cpu", tickets=TicketRing(rt))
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
    pool = SlabPool(host, schema, device="cpu", tickets=TicketRing(rt))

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


def test_slot_schema_from_experts_wraps_dense_and_int8_zero_copy() -> None:
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_private_bytes=0)

    # 1. Plain dense BF16 experts
    dense_experts = [
        {
            "gate_up": torch.randn((128, 64), dtype=torch.bfloat16),
            "down": torch.randn((64, 64), dtype=torch.bfloat16),
        }
        for _ in range(2)
    ]
    dense_schema = SlotSchema.from_items(dense_experts)
    assert dense_schema.view_names == ("gate_up", "down") and dense_schema.extra_vram_bytes_per_slot == 0
    pool_d = SlabPool(host, dense_schema, device="cpu", tickets=TicketRing(rt))
    pool_d.register_group("L0", dense_experts)
    pool_d.load(max_slots=2, scratch_slots=1)
    assert pool_d.vram_slab is not None and pool_d.vram_views is not None and pool_d.scratch_views is not None
    assert pool_d.vram_views["gate_up"].shape == (2, 128, 64) and pool_d.vram_views["down"].shape == (2, 64, 64)
    assert pool_d.vram_views["gate_up"].data_ptr() == pool_d.vram_slab.data_ptr()
    assert pool_d.scratch_views["gate_up"].shape == (1, 128, 64)
    pool_d.unload()

    # 2. ConvRot INT8 (gated swiglu + ungated gelu_tanh, plus mixed plain bias field)
    for act in ("swiglu", "gelu_tanh"):
        _, _, i8_experts = _make_int8_experts(
            2, hidden_size=128, intermediate_size=64, group_size=64, activation_fn=act, seed=3
        )
        mixed: list[dict[str, Any]] = [
            {**e, "bias": torch.zeros((128,), dtype=torch.float32)} for e in i8_experts
        ]
        schema_i8 = SlotSchema.from_items(mixed)
        assert schema_i8.extra_vram_bytes_per_slot == 0
        pool_i8 = SlabPool(host, schema_i8, device="cpu", tickets=TicketRing(rt))
        pool_i8.register_group("L0", mixed)
        pool_i8.load(max_slots=2, scratch_slots=1)
        assert pool_i8.vram_slab is not None and pool_i8.vram_views is not None and pool_i8.scratch_views is not None
        gu_v, dn_v = pool_i8.vram_views["gate_up"], pool_i8.vram_views["down"]
        assert isinstance(gu_v, ConvRotInt8Tensor) and isinstance(dn_v, ConvRotInt8Tensor)
        assert gu_v.ndim == 3 and gu_v.shape[0] == 2 and dn_v.shape == (2, 128, 64)
        assert gu_v.qdata.data_ptr() == pool_i8.vram_slab.data_ptr()
        assert pool_i8.vram_views["bias"].shape == (2, 128) and pool_i8.scratch_views["gate_up"].shape[0] == 1
        with pool_i8.views() as ev1, pool_i8.views() as ev2:
            assert ev1.vram_views is not None and ev2.vram_views is not None
            assert ev1.vram_views["gate_up"] is gu_v and ev2.vram_views["gate_up"] is gu_v
        pool_i8.unload()


def test_slot_schema_from_experts_wraps_trellis_and_guards_mismatch() -> None:
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_private_bytes=0)

    # 1. 1-D variable-row ConvRot Trellis (split metadata slab + paged payload arena, inference_mode-safe)
    _, _, tv_experts = _make_varrow_trellis_experts(
        num_experts=3, hidden_size=256, intermediate_size=256, block_size=256, seed=11
    )
    with torch.device("meta"):
        tv_schema = SlotSchema.from_items(tv_experts)
    assert tv_schema.view_names == ("gate_up", "down") and tv_schema.extra_vram_bytes_per_slot == 16
    assert tv_schema.has_variable_arena and tv_schema.num_offset_tables == 2
    assert tv_schema.field_by_name["gate_up.bitstreams"].variable_bytes
    assert tv_schema.field_by_name["down.bitstreams"].variable_bytes

    pool_v = SlabPool(host, tv_schema, device="cpu", tickets=TicketRing(rt))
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
    for slab, views, nslots in (
        (pool_v.vram_slab, pool_v.vram_views, 2),
        (pool_v.host_slab, pool_v.host_views, 2),
        (None, pool_v.scratch_views, 1),
    ):
        gu_w, dn_w = views["gate_up"], views["down"]
        assert isinstance(gu_w, ConvRotTrellisTensor) and isinstance(dn_w, ConvRotTrellisTensor)
        assert gu_w.shape == (nslots, 512, 256) and dn_w.shape == (nslots, 256, 256)
        assert gu_w.bitstreams.ndim == 1 and gu_w.bitstreams.data_ptr() == dn_w.bitstreams.data_ptr()
        if slab is not None:
            # Bitstreams live in the split payload arena (not stuffed into meta_slab).
            assert gu_w.bitstreams.data_ptr() != slab.data_ptr()
        assert gu_w.slot_offsets is not None and dn_w.slot_offsets is not None
        assert not gu_w.slot_offsets.is_inference() and not dn_w.slot_offsets.is_inference()
        assert gu_w.slot_offsets.shape == (nslots,) and dn_w.slot_offsets.shape == (nslots,)
    gu0_bs = tv_experts[0]["gate_up"].storage["bitstreams"]
    vram_gu, vram_dn = pool_v.vram_views["gate_up"], pool_v.vram_views["down"]
    assert (
        isinstance(gu0_bs, torch.Tensor)
        and isinstance(vram_gu, ConvRotTrellisTensor)
        and isinstance(vram_dn, ConvRotTrellisTensor)
        and vram_gu.slot_offsets is not None
        and vram_dn.slot_offsets is not None
    )
    assert int(vram_dn.slot_offsets[0].item()) - int(vram_gu.slot_offsets[0].item()) == (
        (gu0_bs.nbytes + 63) & ~63
    )
    pool_v.unload()

    # 2. Split payload arena has NO upfront max_bytes ceiling: schema from small expert accepts larger layers!
    _, _, small_u = _make_varrow_trellis_experts(
        1, hidden_size=256, intermediate_size=256, widths_pattern=(64,), seed=22
    )
    _, _, big_u = _make_varrow_trellis_experts(
        1, hidden_size=256, intermediate_size=256, widths_pattern=(192,), seed=21
    )
    uni_schema = SlotSchema.from_items(small_u)
    assert uni_schema.has_variable_arena and uni_schema.field_by_name["gate_up.bitstreams"].variable_bytes
    pool_u = SlabPool(host, uni_schema, device="cpu", tickets=TicketRing(rt))
    pool_u.register_group("L0", small_u)
    pool_u.register_group("L1", big_u)
    assert pool_u.load() == 2
    assert pool_u.stats()["num_size_classes"] == 2
    pool_u.unload()

    # 3. Negative contract guards (transcoding active_type, wrapper_type, metadata mismatch)
    i8_spec = QuantizedSpec(
        wrapper_type=ConvRotInt8Tensor,
        storage={
            "qdata": torch.zeros((128, 128), dtype=torch.int8),
            "scale": torch.ones((128, 1), dtype=torch.float32),
        },
        metadata={"group_size": 64, "dtype": torch.bfloat16},
    )
    i8_schema = SlotSchema.from_items([{"gate_up": i8_spec}])
    assert i8_schema.view_names == ("gate_up",) and i8_schema.extra_vram_bytes_per_slot == 0
    bad_active = QuantizedSpec(
        wrapper_type=ConvRotTrellisTensor,
        storage=tv_experts[0]["gate_up"].storage,
        metadata=tv_experts[0]["gate_up"].metadata,
        active_type=ConvRotInt8Tensor,
    )
    with pytest.raises(ValueError, match="without transcoding"):
        SlotSchema.from_items([{"gate_up": bad_active}])
    pool_bad = SlabPool(host, i8_schema, device="cpu", tickets=TicketRing(rt))
    with pytest.raises(ValueError, match="wrapper_type"):
        pool_bad.register_group("L0", [{"gate_up": tv_experts[0]["gate_up"]}])
    wrong_meta = QuantizedSpec(
        wrapper_type=ConvRotInt8Tensor,
        storage=i8_spec.storage,
        metadata={"group_size": 16, "dtype": torch.bfloat16},
    )
    with pytest.raises(ValueError, match="metadata"):
        pool_bad.register_group("L0", [{"gate_up": wrong_meta}])


def test_expert_pool_trellis_vram_budget_accounts_for_slot_offsets() -> None:
    """Variable-byte Trellis split-arena budgets account for meta, payload arena, scratch, and slot_offsets."""
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_private_bytes=0)
    _, _, experts = _make_varrow_trellis_experts(
        num_experts=4, hidden_size=256, intermediate_size=256, block_size=256, seed=13
    )
    schema = SlotSchema.from_items(experts)
    pool = SlabPool(host, schema, device="cpu", tickets=TicketRing(rt))
    meta_stride = schema.record_stride
    off = 16  # 2 Trellis projections * 8B int64 slot_offsets per slot
    assert schema.has_variable_arena and schema.extra_vram_bytes_per_slot == off

    # Variable-payload schemas require registered groups before budgeting.
    with pytest.raises(ValueError, match="registered group"):
        pool.slots_for_budget(1 << 20, scratch_slots=1)

    pool.register_group("L0", experts)
    smap_b = pool.slot_map_bytes
    sc = 1

    # Compute exact aligned payload byte sizes for each registered expert.
    item_aligned_payloads: list[int] = []
    for emap in experts:
        gu_bs = emap["gate_up"].storage["bitstreams"]
        dn_bs = emap["down"].storage["bitstreams"]
        assert isinstance(gu_bs, torch.Tensor) and isinstance(dn_bs, torch.Tensor)
        sub_dn = (gu_bs.nbytes + 63) & ~63
        item_aligned_payloads.append(((sub_dn + dn_bs.nbytes) + 63) & ~63)
    chunk_bytes = max(item_aligned_payloads)  # All 4 experts fall in 1 size class here.
    slot_unit = meta_stride + chunk_bytes + off

    # 1. Exact 0-VRAM minimum budget (scratch meta+payload+offsets + host slot_offsets + 1x slot map).
    zero_min = sc * slot_unit + smap_b + 4 * off
    with pytest.raises(ValueError, match="cannot fit"):
        pool.load(vram_budget=zero_min - 1, scratch_slots=sc)
    assert pool.slots_for_budget(zero_min - 1, scratch_slots=sc) == 0
    assert pool.load(vram_budget=zero_min, scratch_slots=sc) == 0
    assert pool.vram_bytes == zero_min

    # 2. Exact hybrid budget for 2 VRAM + 3 host (2 cold + 1 spare) + 1 scratch + 3x maps.
    hybrid_2 = (2 + sc) * (meta_stride + chunk_bytes) + 3 * smap_b + (4 + 1 + sc) * off
    assert pool.slots_for_budget(hybrid_2 - 1, scratch_slots=sc) == 1
    assert pool.slots_for_budget(hybrid_2, scratch_slots=sc) == 2
    assert pool.load(vram_budget=hybrid_2, scratch_slots=sc) == 2
    assert pool.host_slots == 3 and pool.vram_bytes == hybrid_2
    assert pool.vram_views is not None and pool.host_views is not None and pool.scratch_views is not None
    # Verify vram_bytes equals exact sum of meta slabs, payload arenas, maps, hit_counts, and slot_offsets.
    actual_offset_bytes = 0
    for views in (pool.vram_views, pool.host_views, pool.scratch_views):
        for proj_name in ("gate_up", "down"):
            w = views[proj_name]
            assert isinstance(w, ConvRotTrellisTensor) and w.slot_offsets is not None
            actual_offset_bytes += w.slot_offsets.nbytes
    vram_gu = pool.vram_views["gate_up"]
    sc_gu = pool.scratch_views["gate_up"]
    assert isinstance(vram_gu, ConvRotTrellisTensor) and isinstance(sc_gu, ConvRotTrellisTensor)
    assert (
        pool.vram_bytes
        == (pool.max_slots + pool.scratch_slots) * meta_stride
        + vram_gu.bitstreams.nbytes
        + sc_gu.bitstreams.nbytes
        + 3 * smap_b
        + actual_offset_bytes
    )

    # 3. Exact All-VRAM budget (tight-packed 4 payloads + 4 meta + vram slot_offsets + 1x map; 0 scratch waste!).
    full_min = 4 * (meta_stride + off) + sum(item_aligned_payloads) + smap_b
    assert pool.slots_for_budget(full_min - 1, scratch_slots=sc) < 4
    assert pool.slots_for_budget(full_min, scratch_slots=sc) == 4
    assert pool.load(vram_budget=full_min, scratch_slots=sc) == 4
    assert pool.is_all_vram and pool.scratch_slots == 0 and pool.vram_bytes == full_min
    pool.unload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_expert_pool_live_moe_ffn_parity_all_formats() -> None:
    """Zero-copy SlabPool from_storage views -> live piper_kernels.ops.moe_ffn parity across all formats."""
    device = torch.device("cuda:0")
    torch.manual_seed(31)
    num_experts, hidden_size, inter_size = 4, 256, 256
    x = torch.randn((6, hidden_size), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1], [0, 1], [2, 3]], dtype=torch.int32, device=device)
    topk_w = torch.full((6, 2), 0.5, dtype=torch.bfloat16, device=device)

    gu_dense = torch.randn((num_experts, 2 * inter_size, hidden_size), dtype=torch.bfloat16)
    dn_dense = torch.randn((num_experts, hidden_size, inter_size), dtype=torch.bfloat16)
    exp_dense = [{"gate_up": gu_dense[e], "down": dn_dense[e]} for e in range(num_experts)]

    ref_gu_i8, ref_dn_i8, exp_int8 = _make_int8_experts(
        num_experts, hidden_size=hidden_size, intermediate_size=inter_size, group_size=64, seed=33
    )
    ref_gu_trv, ref_dn_trv, exp_trv = _make_varrow_trellis_experts(
        num_experts, hidden_size=hidden_size, intermediate_size=inter_size, block_size=256, group_size=64, seed=35
    )

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

    for tag, ref_gu_cpu, ref_dn_cpu, experts in (
        ("dense_bf16", gu_dense, dn_dense, exp_dense),
        ("convrot_int8", ref_gu_i8, ref_dn_i8, exp_int8),
        ("trellis_varrow", ref_gu_trv, ref_dn_trv, exp_trv),
    ):
        ref_gu_gpu = ref_gu_cpu.to(device)
        ref_dn_gpu = ref_dn_cpu.to(device)
        y_ref = moe_ffn(x, ref_gu_gpu, ref_dn_gpu, topk_ids, topk_w)

        schema = SlotSchema.from_items(experts)
        pool = SlabPool(host, schema, device=device)
        pool.register_group("L0", experts)
        pool.load(max_slots=num_experts, scratch_slots=2)

        # 1. Full-VRAM views() -> direct 3-D weights -> moe_ffn!
        with pool.views() as ev:
            assert ev.vram_views is not None and ev.host_views is None
            y_res = moe_ffn(
                x,
                ev.vram_views["gate_up"],
                ev.vram_views["down"],
                topk_ids,
                topk_w,
                expert_to_slot=ev.vram_slot_maps["L0"],
            )
        assert torch.equal(y_res, y_ref), f"{tag} full-VRAM views moe_ffn mismatch"

        # 2. Unload -> reload into 2 VRAM slots + 2 scratch slots -> prefill waves() accumulation!
        pool.unload()
        assert not pool.is_loaded and pool.vram_bytes == 0
        pool.load(max_slots=2, scratch_slots=2)
        y_wave = torch.zeros_like(y_ref)
        y_wave_ref = torch.zeros_like(y_ref)
        with pool.waves("L0", [0, 1, 2, 3]) as ws:
            for wave in ws:
                moe_ffn(
                    x,
                    wave.views["gate_up"],
                    wave.views["down"],
                    topk_ids,
                    topk_w,
                    expert_to_slot=wave.item_to_slot,
                    out=y_wave,
                    accumulate=True,
                )
                ref_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
                for eid in wave.item_ids:
                    ref_map[eid] = eid
                moe_ffn(
                    x,
                    ref_gu_gpu,
                    ref_dn_gpu,
                    topk_ids,
                    topk_w,
                    expert_to_slot=ref_map,
                    out=y_wave_ref,
                    accumulate=True,
                )
        assert torch.equal(y_wave, y_wave_ref), f"{tag} scratch waves moe_ffn mismatch"
        pool.unload()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 CUDA/ROCm GPUs")
def test_multi_gpu_expert_pool_strict_device_scoping() -> None:
    """Two SlabPools on cuda:0 and cuda:1 stay strictly on their bound GPUs regardless of global device."""
    torch.manual_seed(41)
    hidden_size, inter_size = 256, 256
    ref_gu, ref_dn, experts = _make_int8_experts(
        4, hidden_size=hidden_size, intermediate_size=inter_size, group_size=64, seed=41
    )
    schema = SlotSchema.from_items(experts)
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

    try:
        # Deliberately set thread-global CUDA device to the OPPOSITE GPU on every call!
        torch.cuda.set_device(1)
        pool0 = SlabPool(host, schema, device="cuda:0")
        pool0.register_group("L0", experts[:2])
        pool0.load(max_slots=1, scratch_slots=1)

        torch.cuda.set_device(0)
        pool1 = SlabPool(host, schema, device="cuda:1")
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
        ref0 = (_slice_int8_3d(ref_gu, slice(0, 2), "cuda:0"), _slice_int8_3d(ref_dn, slice(0, 2), "cuda:0"))
        ref1 = (_slice_int8_3d(ref_gu, slice(2, 4), "cuda:1"), _slice_int8_3d(ref_dn, slice(2, 4), "cuda:1"))
        y0_ref = moe_ffn(x.to("cuda:0"), ref0[0], ref0[1], topk_ids.to("cuda:0"), topk_w.to("cuda:0"))
        y1_ref = moe_ffn(x.to("cuda:1"), ref1[0], ref1[1], topk_ids.to("cuda:1"), topk_w.to("cuda:1"))

        torch.cuda.set_device(1)
        y0_acc, y0_acc_ref = torch.zeros_like(y0_ref), torch.zeros_like(y0_ref)
        with pool0.waves("L0", [0, 1]) as ws0:
            for w in ws0:
                assert w.item_to_slot.device == torch.device("cuda:0")
                moe_ffn(
                    x.to("cuda:0"),
                    w.views["gate_up"],
                    w.views["down"],
                    topk_ids.to("cuda:0"),
                    topk_w.to("cuda:0"),
                    expert_to_slot=w.item_to_slot,
                    out=y0_acc,
                    accumulate=True,
                )
                rmap = torch.tensor(
                    [e if e in w.item_ids else -1 for e in range(2)], dtype=torch.int32, device="cuda:0"
                )
                moe_ffn(
                    x.to("cuda:0"),
                    ref0[0],
                    ref0[1],
                    topk_ids.to("cuda:0"),
                    topk_w.to("cuda:0"),
                    expert_to_slot=rmap,
                    out=y0_acc_ref,
                    accumulate=True,
                )
        assert y0_acc.device == torch.device("cuda:0") and torch.equal(y0_acc, y0_acc_ref)

        for pool, dev_str, opp, y_ref in ((pool1, "cuda:1", 0, y1_ref), (pool0, "cuda:0", 1, y0_ref)):
            torch.cuda.set_device(opp)
            if pool is pool0:
                pool.unload()
                with torch.inference_mode():
                    pool.load(max_slots=2)
                assert pool.vram_slab is not None and pool.vram_views is not None
                gu0 = pool.vram_views["gate_up"]
                assert isinstance(gu0, ConvRotInt8Tensor) and not any(
                    t.is_inference() for t in (pool.vram_slab, gu0.qdata, pool.vram_slot_maps["L0"])
                )
            with pool.views() as ev:
                assert ev.vram_slab is not None and ev.vram_slab.device == torch.device(dev_str) and ev.vram_views
                y = moe_ffn(
                    x.to(dev_str),
                    ev.vram_views["gate_up"],
                    ev.vram_views["down"],
                    topk_ids.to(dev_str),
                    topk_w.to(dev_str),
                    expert_to_slot=ev.vram_slot_maps["L0"],
                )
                assert y.device == torch.device(dev_str) and torch.equal(y, y_ref)
            pool.unload()
    finally:
        torch.cuda.set_device(0)


def _mutate_trellis_experts(
    valid_experts: list[dict[str, QuantizedSpec]],
    expert_idx: int,
    proj: str,
    slot: str,
    value: torch.Tensor,
) -> list[dict[str, QuantizedSpec]]:
    cloned: list[dict[str, QuantizedSpec]] = []
    for i, emap in enumerate(valid_experts):
        row: dict[str, QuantizedSpec] = {}
        for p, spec in emap.items():
            st = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in spec.storage.items()}
            if i == expert_idx and p == proj:
                st[slot] = value
            row[p] = QuantizedSpec(
                wrapper_type=spec.wrapper_type,
                storage=st,
                metadata=dict(spec.metadata),
            )
        cloned.append(row)
    return cloned


def test_expert_pool_trellis_validates_row_offsets_and_fails_closed(tmp_path: Path) -> None:
    """SlabPool.register_group() validates cpu_validated_slots generically and leaks nothing on failure."""
    hidden, inter, block_size = 256, 256, 256
    _, _, valid_experts = _make_varrow_trellis_experts(
        num_experts=2,
        hidden_size=hidden,
        intermediate_size=inter,
        block_size=block_size,
        seed=17,
    )
    schema = SlotSchema.from_items(valid_experts)
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_private_bytes=0)

    gu_ro0 = valid_experts[0]["gate_up"].storage["row_offsets"]
    dn_ro1 = valid_experts[1]["down"].storage["row_offsets"]
    dn_bs1 = valid_experts[1]["down"].storage["bitstreams"]
    assert isinstance(gu_ro0, torch.Tensor) and isinstance(dn_ro1, torch.Tensor) and isinstance(dn_bs1, torch.Tensor)
    out_gu = gu_ro0.numel() - 1
    nonmono = gu_ro0.clone()
    nonmono[2] = 0
    bad_second = _mutate_trellis_experts(
        valid_experts, 1, "down", "row_offsets", torch.zeros_like(dn_ro1)
    )
    cases: list[tuple[str, list[dict[str, QuantizedSpec]], str]] = [
        (
            "nonzero_start",
            _mutate_trellis_experts(valid_experts, 0, "gate_up", "row_offsets", gu_ro0 + 64),
            "start at 0",
        ),
        (
            "non_monotonic",
            _mutate_trellis_experts(valid_experts, 0, "gate_up", "row_offsets", nonmono),
            "multiples of 16",
        ),
        (
            "unaligned_widths",
            _mutate_trellis_experts(
                valid_experts, 0, "gate_up", "row_offsets", torch.arange(0, (out_gu + 1) * 70, 70, dtype=torch.int32)
            ),
            "multiples of 16",
        ),
        (
            "below_2bpw",
            _mutate_trellis_experts(
                valid_experts, 0, "gate_up", "row_offsets", torch.arange(0, (out_gu + 1) * 32, 32, dtype=torch.int32)
            ),
            "multiples of 16",
        ),
        (
            "above_6bpw",
            _mutate_trellis_experts(
                valid_experts, 0, "gate_up", "row_offsets", torch.arange(0, (out_gu + 1) * 256, 256, dtype=torch.int32)
            ),
            "multiples of 16",
        ),
        (
            "exceeds_bitstreams",
            _mutate_trellis_experts(valid_experts, 1, "down", "bitstreams", dn_bs1[:-4].clone()),
            "shorter than row_offsets",
        ),
        (
            "unaligned_bitstreams",
            _mutate_trellis_experts(valid_experts, 1, "down", "bitstreams", dn_bs1[:-2].clone()),
            "multiple of 4",
        ),
        ("all_zero_second_expert", bad_second, "multiples of 16"),
    ]

    for tag, bad_experts, match in cases:
        pool = SlabPool(host, schema, device="cpu", tickets=TicketRing(rt))
        before_bytes = host.stats.pinned_used_bytes + host.stats.private_used_bytes
        with pytest.raises(ValueError, match=match):
            pool.register_group("L0", bad_experts)
        assert pool.total_registered_items == 0, f"{tag} left partial group registered"
        assert (
            host.stats.pinned_used_bytes + host.stats.private_used_bytes == before_bytes
        ), f"{tag} leaked HostStore bytes"

    def _to_file_specs(
        file_path: Path, expert_rows: list[dict[str, QuantizedSpec]]
    ) -> list[dict[str, QuantizedSpec]]:
        flat: dict[str, torch.Tensor] = {}
        for i, emap in enumerate(expert_rows):
            for p, spec in emap.items():
                for sname, tensor in spec.storage.items():
                    assert isinstance(tensor, torch.Tensor)
                    flat[f"e{i}.{p}.{sname}"] = tensor
        _write_safetensors(file_path, flat)
        idx = SafetensorsIndex.open(file_path)
        return [
            {
                p: QuantizedSpec(
                    wrapper_type=spec.wrapper_type,
                    storage={sname: idx[f"e{i}.{p}.{sname}"] for sname in spec.storage},
                    metadata=dict(spec.metadata),
                )
                for p, spec in emap.items()
            }
            for i, emap in enumerate(expert_rows)
        ]

    # FileSlice-backed bad row_offsets must also fail closed, while valid FileSlice experts succeed.
    bad_file_specs = _to_file_specs(tmp_path / "bad_moe.safetensors", bad_second)
    pool_bad = SlabPool(host, schema, device="cpu", tickets=TicketRing(rt))
    with pytest.raises(ValueError, match="multiples of 16"):
        pool_bad.register_group("L0", bad_file_specs)
    assert pool_bad.total_registered_items == 0

    good_file_specs = _to_file_specs(tmp_path / "good_moe.safetensors", valid_experts)
    good_file_schema = SlotSchema.from_items(good_file_specs)
    pool_good = SlabPool(host, good_file_schema, device="cpu", tickets=TicketRing(rt))
    pool_good.register_group("L0", good_file_specs)
    assert pool_good.load(max_slots=2) == 2
    pool_good.unload()
