"""Tests for Piper v3 quantized checkpoint envelope, shard folding, open_checkpoint, and export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from piper_kernels.ops import moe_ffn
from piper_kernels.weights import (
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    WeightMetadataSpec,
)
from torch import nn

from piper_loader import (
    PIPER_QUANT_FORMAT_VERSION,
    PIPER_QUANT_METADATA_KEY,
    ExpertPool,
    FileSlice,
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedSpec,
    SafetensorsIndex,
    SlotSchema,
    TicketRing,
    decode_checkpoint_quantization,
    encode_checkpoint_quantization,
    fold_quantized_checkpoint,
    open_checkpoint,
    prepare_quantized_export,
)
from piper_loader.checkpoint import MAX_QUANT_METADATA_BYTES
from tests.test_experts_lifecycle import _make_int8_experts, _make_varrow_trellis_experts
from tests.test_slicing_and_reshape import _write_safetensors


def _make_2d_trellis(
    out_features: int = 64,
    in_features: int = 256,
    *,
    block_size: int = 256,
    group_size: int = 64,
    seed: int = 7,
) -> ConvRotTrellisTensor:
    gen = torch.Generator().manual_seed(seed)
    blocks = in_features // block_size
    widths = torch.tensor([64, 96, 128] * (out_features // 3 + 1), dtype=torch.int32)[:out_features]
    row_offsets = torch.zeros((out_features + 1,), dtype=torch.int32)
    row_offsets[1:] = torch.cumsum(widths, dim=0)
    nbytes = int(row_offsets[-1].item()) * blocks
    return ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=gen),
            "block_scales": torch.randint(1, 200, (out_features, blocks), dtype=torch.uint8, generator=gen),
            "scale": torch.rand((out_features, 1), dtype=torch.float32, generator=gen) + 0.1,
            "row_offsets": row_offsets,
        },
        {"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16},
    )


def _write_sharded_checkpoint(
    directory: Path,
    shards: list[tuple[str, dict[str, torch.Tensor], dict[str, str] | None]],
) -> Path:
    weight_map: dict[str, str] = {}
    for fname, tensors, metadata in shards:
        _write_safetensors(directory / fname, tensors, metadata=metadata)
        for key in tensors:
            weight_map[key] = fname
    index_path = directory / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")
    return index_path


def test_checkpoint_quantization_codec_roundtrip_and_strict_validation() -> None:
    torch.manual_seed(11)
    q_int8 = ConvRotInt8Tensor.from_hp(torch.randn((64, 64), dtype=torch.bfloat16), group_size=64)
    q_trellis = _make_2d_trellis(out_features=64, in_features=256)
    spec_i8 = WeightMetadataSpec(
        format="convrot_int8",
        weight_type=ConvRotInt8Tensor,
        metadata={"group_size": 16, "dtype": torch.float16},
    )

    encoded = encode_checkpoint_quantization(
        {"z.weight": q_trellis, "a.weight": q_int8, "m.weight": spec_i8}
    )
    # Deterministic sorted compact JSON envelope.
    doc = json.loads(encoded)
    assert doc == {
        "format_version": PIPER_QUANT_FORMAT_VERSION,
        "weights": {
            "a.weight": {"dtype": "bfloat16", "format": "convrot_int8", "group_size": 64},
            "m.weight": {"dtype": "float16", "format": "convrot_int8", "group_size": 16},
            "z.weight": {
                "block_size": 256,
                "dtype": "bfloat16",
                "format": "convrot_trellis",
                "group_size": 64,
            },
        },
    }
    decoded = decode_checkpoint_quantization(encoded)
    assert decoded["a.weight"] == WeightMetadataSpec(
        format="convrot_int8",
        weight_type=ConvRotInt8Tensor,
        metadata={"group_size": 64, "dtype": torch.bfloat16},
    )
    assert decoded["m.weight"] == spec_i8
    assert decoded["z.weight"] == WeightMetadataSpec(
        format="convrot_trellis",
        weight_type=ConvRotTrellisTensor,
        metadata={"block_size": 256, "group_size": 64, "dtype": torch.bfloat16},
    )

    # Strict validation & untrusted JSON hardening.
    with pytest.raises(ValueError, match="at least one"):
        encode_checkpoint_quantization({})
    with pytest.raises(ValueError, match="non-empty strings"):
        encode_checkpoint_quantization({"": q_int8})
    with pytest.raises(TypeError, match="must be a str"):
        decode_checkpoint_quantization(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="byte limit"):
        decode_checkpoint_quantization(" " * (MAX_QUANT_METADATA_BYTES + 1))
    # Encoder enforces the same byte ceiling so exported checkpoints are always reopenable.
    huge_key = "k" * MAX_QUANT_METADATA_BYTES
    with pytest.raises(ValueError, match="byte limit"):
        encode_checkpoint_quantization({huge_key: spec_i8})
    with pytest.raises(ValueError, match="byte limit"):
        prepare_quantized_export({huge_key: q_int8})
    # Deeply nested untrusted JSON always fails closed with ValueError (never raw RecursionError).
    with pytest.raises(ValueError, match=r"Invalid|must contain only"):
        decode_checkpoint_quantization('{"a":' * 50_000 + "1" + "}" * 50_000)

    bad_docs: list[tuple[str, str]] = [
        ("not json", "Invalid"),
        ("[]", "JSON object"),
        (
            '{"format_version":3,"format_version":3,'
            '"weights":{"a":{"format":"convrot_int8","group_size":64,"dtype":"bfloat16"}}}',
            "Duplicate JSON key",
        ),
        (
            '{"format_version":3,"weights":{"a":{"format":"convrot_int8","group_size":NaN,"dtype":"bfloat16"}}}',
            "Non-standard JSON constant",
        ),
        ('{"format_version":3}', "must contain only"),
        ('{"format_version":3,"weights":{},"extra":1}', "must contain only"),
        (
            '{"format_version":2,"weights":{"a":{"format":"convrot_int8","group_size":64,"dtype":"bfloat16"}}}',
            "format_version=3",
        ),
        (
            '{"format_version":true,"weights":{"a":{"format":"convrot_int8","group_size":64,"dtype":"bfloat16"}}}',
            "format_version=3",
        ),
        ('{"format_version":3,"weights":{}}', "non-empty 'weights'"),
        (
            '{"format_version":3,"weights":{"":{"format":"convrot_int8","group_size":64,"dtype":"bfloat16"}}}',
            "non-empty strings",
        ),
        (
            '{"format_version":3,"weights":{"a.w":{"format":"unknown","group_size":64,"dtype":"bfloat16"}}}',
            r"a\.w",
        ),
        (
            '{"format_version":3,"weights":{"a.w":{"format":"convrot_int8","group_size":128,"dtype":"bfloat16"}}}',
            r"a\.w",
        ),
    ]
    for payload, match in bad_docs:
        with pytest.raises(ValueError, match=match):
            decode_checkpoint_quantization(payload)


def test_prepare_export_and_open_checkpoint_single_file_all_formats(tmp_path: Path) -> None:
    torch.manual_seed(13)
    norm_w = torch.randn((64,), dtype=torch.bfloat16)
    q_i8_static = ConvRotInt8Tensor.from_hp(
        torch.randn((64, 64), dtype=torch.bfloat16),
        group_size=64,
        act_per_tensor_scale=torch.tensor(0.25, dtype=torch.float32),
    )
    q_conv3d = ConvRotInt8Tensor.from_hp(
        torch.randn((16, 64, 3, 3, 3), dtype=torch.float16), group_size=64
    )
    q_i8_3d, _, _ = _make_int8_experts(3, hidden_size=128, intermediate_size=64, group_size=64, seed=5)
    q_tr_2d = _make_2d_trellis(out_features=64, in_features=256, seed=9)
    q_tr_3d, _, _ = _make_varrow_trellis_experts(2, hidden_size=256, intermediate_size=256, seed=10)

    state_in: dict[str, torch.Tensor] = {
        "norm.weight": norm_w,
        "attn.q_proj.weight": q_i8_static,
        "conv.weight": q_conv3d,
        "moe_i8.gate_up": q_i8_3d,
        "mlp.up_proj.weight": q_tr_2d,
        "moe_tr.gate_up": q_tr_3d,
    }
    flat, meta = prepare_quantized_export(state_in)
    assert PIPER_QUANT_METADATA_KEY in meta
    assert "norm.weight" in flat and "attn.q_proj.weight.act_per_tensor_scale" in flat
    assert "moe_tr.gate_up.slot_offsets" in flat

    ckpt = tmp_path / "mixed.safetensors"
    _write_safetensors(ckpt, flat, metadata=meta)

    for loaded in (open_checkpoint(ckpt), open_checkpoint(SafetensorsIndex.open(ckpt))):
        assert set(loaded.keys()) == set(state_in.keys())
        assert isinstance(loaded["norm.weight"], FileSlice)
        torch.testing.assert_close(loaded["norm.weight"].read_cpu(), norm_w)

        for key, orig in state_in.items():
            if key == "norm.weight":
                continue
            spec = loaded[key]
            assert isinstance(spec, QuantizedSpec)
            assert spec.wrapper_type is type(orig)
            assert spec.shape == tuple(orig.shape) and spec.dtype is orig.dtype
            orig_st, orig_meta = orig.as_storage()
            assert set(spec.storage.keys()) == set(orig_st.keys())
            assert dict(spec.metadata) == dict(orig_meta)

    # Pure dense checkpoint produces empty metadata and passes through as FileSlices.
    dense_flat, dense_meta = prepare_quantized_export({"w": norm_w})
    assert dense_meta == {} and set(dense_flat.keys()) == {"w"}
    dense_ckpt = tmp_path / "dense.safetensors"
    _write_safetensors(dense_ckpt, dense_flat, metadata=dense_meta)
    dense_loaded = open_checkpoint(dense_ckpt)
    assert list(dense_loaded.keys()) == ["w"] and isinstance(dense_loaded["w"], FileSlice)

    # Export collision (required + absent optional slots in both orders) & type guards.
    q_i8_dyn = ConvRotInt8Tensor.from_hp(torch.randn((64, 64), dtype=torch.bfloat16), group_size=64)
    for bad_export in (
        {"a": q_i8_static, "a.qdata": norm_w},
        {"a.qdata": norm_w, "a": q_i8_static},
        {"a": q_i8_static, "a.qdata": q_tr_2d},
        {"a.qdata": q_tr_2d, "a": q_i8_static},
        {"a": q_i8_dyn, "a.act_per_tensor_scale": torch.tensor(0.5, dtype=torch.float32)},
        {"a.act_per_tensor_scale": torch.tensor(0.5, dtype=torch.float32), "a": q_i8_dyn},
        {"a": q_i8_dyn, "a.act_per_tensor_scale": q_tr_2d},
        {"a": q_tr_2d, "a.slot_offsets": torch.zeros((1,), dtype=torch.int64)},
        {"a.slot_offsets": torch.zeros((1,), dtype=torch.int64), "a": q_tr_2d},
    ):
        with pytest.raises(ValueError, match="collision"):
            prepare_quantized_export(bad_export)
    with pytest.raises(TypeError, match=r"torch\.Tensor or QuantizedWeight"):
        prepare_quantized_export({"a": "bad"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="non-empty strings"):
        prepare_quantized_export({"": norm_w})


def test_open_checkpoint_sharded_per_shard_replicated_cross_shard_and_conflicts(tmp_path: Path) -> None:
    torch.manual_seed(17)
    dense_w = torch.randn((32,), dtype=torch.bfloat16)
    q_a = ConvRotInt8Tensor.from_hp(torch.randn((64, 64), dtype=torch.bfloat16), group_size=64)
    q_b = _make_2d_trellis(out_features=64, in_features=256, seed=19)

    # 1. Per-shard headers (shard 0 has A, shard 1 has B, shard 2 is dense-only with no metadata).
    dir_per = tmp_path / "per_shard"
    dir_per.mkdir()
    flat0, meta0 = prepare_quantized_export({"a.weight": q_a})
    flat1, meta1 = prepare_quantized_export({"b.weight": q_b})
    idx_per = _write_sharded_checkpoint(
        dir_per,
        [
            ("s0.safetensors", flat0, meta0),
            ("s1.safetensors", flat1, meta1),
            ("s2.safetensors", {"norm.weight": dense_w}, None),
        ],
    )
    opened_per = open_checkpoint(idx_per)
    assert set(opened_per.keys()) == {"a.weight", "b.weight", "norm.weight"}
    assert (
        isinstance(opened_per["a.weight"], QuantizedSpec)
        and opened_per["a.weight"].wrapper_type is ConvRotInt8Tensor
    )
    assert (
        isinstance(opened_per["b.weight"], QuantizedSpec)
        and opened_per["b.weight"].wrapper_type is ConvRotTrellisTensor
    )
    assert isinstance(opened_per["norm.weight"], FileSlice)

    # 2. Replicated headers + storage slots split across shards.
    dir_cross = tmp_path / "cross_shard"
    dir_cross.mkdir()
    all_flat, all_meta = prepare_quantized_export({"a.weight": q_a, "b.weight": q_b})
    shard0_tensors = {
        "a.weight.qdata": all_flat["a.weight.qdata"],
        "b.weight.bitstreams": all_flat["b.weight.bitstreams"],
        "b.weight.block_scales": all_flat["b.weight.block_scales"],
    }
    shard1_tensors = {
        "a.weight.scale": all_flat["a.weight.scale"],
        "b.weight.scale": all_flat["b.weight.scale"],
        "b.weight.row_offsets": all_flat["b.weight.row_offsets"],
    }
    idx_cross = _write_sharded_checkpoint(
        dir_cross,
        [
            ("s0.safetensors", shard0_tensors, all_meta),
            ("s1.safetensors", shard1_tensors, all_meta),
        ],
    )
    opened_cross = open_checkpoint(idx_cross)
    assert set(opened_cross.keys()) == {"a.weight", "b.weight"}
    assert isinstance(opened_cross["a.weight"], QuantizedSpec) and opened_cross["a.weight"].shape == (64, 64)
    assert isinstance(opened_cross["b.weight"], QuantizedSpec) and opened_cross["b.weight"].shape == (64, 256)

    # 3. Conflicting metadata for the same weight key across shards must fail closed.
    dir_conflict = tmp_path / "conflict"
    dir_conflict.mkdir()
    bad_meta1 = {
        PIPER_QUANT_METADATA_KEY: encode_checkpoint_quantization(
            {
                "a.weight": WeightMetadataSpec(
                    format="convrot_int8",
                    weight_type=ConvRotInt8Tensor,
                    metadata={"group_size": 16, "dtype": torch.bfloat16},
                )
            }
        )
    }
    idx_conflict = _write_sharded_checkpoint(
        dir_conflict,
        [
            ("s0.safetensors", {"a.weight.qdata": all_flat["a.weight.qdata"]}, meta0),
            ("s1.safetensors", {"a.weight.scale": all_flat["a.weight.scale"]}, bad_meta1),
        ],
    )
    with pytest.raises(ValueError, match=r"Conflicting 'piper_quantization' metadata for 'a\.weight'"):
        open_checkpoint(idx_conflict)

    # 4. Corrupt metadata in a secondary shard must fail closed even when shard 0 has no metadata.
    dir_corrupt = tmp_path / "corrupt"
    dir_corrupt.mkdir()
    idx_corrupt = _write_sharded_checkpoint(
        dir_corrupt,
        [
            ("s0.safetensors", {"norm.weight": dense_w}, None),
            ("s1.safetensors", {"other.weight": dense_w}, {PIPER_QUANT_METADATA_KEY: "{bad"}),
        ],
    )
    with pytest.raises(ValueError, match="Invalid"):
        open_checkpoint(idx_corrupt)


def test_fold_quantized_checkpoint_negative_guards_and_zero_payload_io(tmp_path: Path) -> None:
    torch.manual_seed(23)
    q_i8 = ConvRotInt8Tensor.from_hp(torch.randn((64, 64), dtype=torch.bfloat16), group_size=64)
    q_tr = _make_2d_trellis(out_features=64, in_features=256, seed=24)
    flat, meta = prepare_quantized_export({"a.w": q_i8, "b.w": q_tr})
    specs = decode_checkpoint_quantization(meta[PIPER_QUANT_METADATA_KEY])

    # Missing required slot fails closed.
    missing_scale = {k: v for k, v in flat.items() if k != "a.w.scale"}
    with pytest.raises(ValueError, match="missing required storage slot"):
        fold_quantized_checkpoint(missing_scale, specs)

    # Key collision with existing dense key fails closed.
    with pytest.raises(ValueError, match="collides"):
        fold_quantized_checkpoint({**flat, "a.w": torch.zeros((64, 64))}, specs)

    # Structural shape/dtype corruption fails closed on meta without touching payloads.
    bad_dtype_state = {**flat, "a.w.qdata": torch.zeros((64, 64), dtype=torch.float32)}
    with pytest.raises(ValueError, match="int8"):
        fold_quantized_checkpoint(bad_dtype_state, specs)
    bad_align_state = {**flat, "b.w.bitstreams": torch.zeros((5,), dtype=torch.uint8)}
    with pytest.raises(ValueError, match="multiple of 4"):
        fold_quantized_checkpoint(bad_align_state, specs)

    # Zero payload disk I/O proof: unlinking the file after SafetensorsIndex.open() still folds cleanly.
    ckpt = tmp_path / "zero_io.safetensors"
    _write_safetensors(ckpt, flat, metadata=meta)
    idx = SafetensorsIndex.open(ckpt)
    ckpt.unlink()
    folded = open_checkpoint(idx)
    assert isinstance(folded["a.w"], QuantizedSpec) and folded["a.w"].shape == (64, 64)
    assert isinstance(folded["b.w"], QuantizedSpec) and folded["b.w"].shape == (64, 256)


def test_end_to_end_export_open_checkpoint_model_loader_and_expert_pool_cpu(tmp_path: Path) -> None:
    """Export dense + INT8 + Trellis ModelLoader & MoE ExpertPool -> open_checkpoint -> load."""
    torch.manual_seed(29)
    q_lin_i8 = ConvRotInt8Tensor.from_hp(torch.randn((64, 64), dtype=torch.bfloat16), group_size=64)
    q_lin_tr = _make_2d_trellis(out_features=64, in_features=256, seed=30)
    _, _, i8_experts = _make_int8_experts(2, hidden_size=128, intermediate_size=64, group_size=64, seed=31)
    _, _, tr_experts = _make_varrow_trellis_experts(2, hidden_size=256, intermediate_size=256, seed=32)

    export_state: dict[str, torch.Tensor] = {
        "l0.weight": q_lin_i8,
        "l1.weight": q_lin_tr,
        "norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    }
    for e in range(2):
        export_state[f"moe_i8.e{e}.gate_up"] = i8_experts[e]["gate_up"]
        export_state[f"moe_i8.e{e}.down"] = i8_experts[e]["down"]
        for proj in ("gate_up", "down"):
            st = tr_experts[e][proj].storage
            export_state[f"moe_tr.e{e}.{proj}"] = ConvRotTrellisTensor.from_storage(
                {k: v for k, v in st.items() if isinstance(v, torch.Tensor)},
                dict(tr_experts[e][proj].metadata),
            )

    flat, meta = prepare_quantized_export(export_state)
    ckpt = tmp_path / "e2e_v3.safetensors"
    _write_safetensors(ckpt, flat, metadata=meta)
    opened = open_checkpoint(ckpt)

    # 1. ModelLoader consumes folded dense + INT8 + Trellis QuantizedSpecs directly.
    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l0 = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.l1 = nn.Linear(256, 64, bias=False, dtype=torch.bfloat16)
            self.norm = nn.LayerNorm(64, bias=False, dtype=torch.bfloat16)

    with torch.device("meta"):
        model = _MiniModel()
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_private_bytes=0)
    loader = ModelLoader(
        model,
        {k: opened[k] for k in ("l0.weight", "l1.weight", "norm.weight")},
        host=host,
        device="cpu",
        tickets=TicketRing(rt),
    )
    loader.load()
    assert isinstance(model.l0.weight, ConvRotInt8Tensor)
    assert isinstance(model.l1.weight, ConvRotTrellisTensor)
    assert model.norm.weight.shape == (64,)
    loader.unload()

    # 2. ExpertPool consumes folded INT8 and Trellis experts directly via SlotSchema.from_experts.
    for prefix, expected_cls in (("moe_i8", ConvRotInt8Tensor), ("moe_tr", ConvRotTrellisTensor)):
        exps: list[dict[str, Any]] = [
            {"gate_up": opened[f"{prefix}.e{e}.gate_up"], "down": opened[f"{prefix}.e{e}.down"]}
            for e in range(2)
        ]
        pool = ExpertPool(host, SlotSchema.from_experts(exps), device="cpu", tickets=TicketRing(rt))
        pool.register_group("L0", exps)
        assert pool.load(max_slots=2) == 2
        assert pool.vram_views is not None
        assert isinstance(pool.vram_views["gate_up"], expected_cls)
        assert isinstance(pool.vram_views["down"], expected_cls)
        pool.unload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_export_open_checkpoint_expert_pool_moe_ffn_bit_exact(tmp_path: Path) -> None:
    """End-to-end prepare_quantized_export -> safetensors -> open_checkpoint -> ExpertPool -> moe_ffn."""
    device = torch.device("cuda:0")
    torch.manual_seed(43)
    num_e, hidden, inter = 4, 256, 256
    x = torch.randn((4, hidden), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0, 2], [1, 3], [2, 1], [3, 0]], dtype=torch.int32, device=device)
    topk_w = torch.full((4, 2), 0.5, dtype=torch.bfloat16, device=device)

    ref_gu_i8, ref_dn_i8, i8_exps = _make_int8_experts(num_e, hidden_size=hidden, intermediate_size=inter, seed=44)
    ref_gu_tr, ref_dn_tr, tr_exps = _make_varrow_trellis_experts(
        num_e, hidden_size=hidden, intermediate_size=inter, seed=45
    )

    export_state: dict[str, torch.Tensor] = {}
    for e in range(num_e):
        export_state[f"i8.e{e}.gate_up"] = i8_exps[e]["gate_up"]
        export_state[f"i8.e{e}.down"] = i8_exps[e]["down"]
        for proj in ("gate_up", "down"):
            st = tr_exps[e][proj].storage
            export_state[f"tr.e{e}.{proj}"] = ConvRotTrellisTensor.from_storage(
                {k: v for k, v in st.items() if isinstance(v, torch.Tensor)},
                dict(tr_exps[e][proj].metadata),
            )

    flat, meta = prepare_quantized_export(export_state)
    ckpt = tmp_path / "gpu_moe_v3.safetensors"
    _write_safetensors(ckpt, flat, metadata=meta)
    opened = open_checkpoint(ckpt)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)
    for prefix, ref_gu, ref_dn in (("i8", ref_gu_i8, ref_dn_i8), ("tr", ref_gu_tr, ref_dn_tr)):
        y_ref = moe_ffn(x, ref_gu.to(device), ref_dn.to(device), topk_ids, topk_w)
        exps: list[dict[str, Any]] = [
            {"gate_up": opened[f"{prefix}.e{e}.gate_up"], "down": opened[f"{prefix}.e{e}.down"]}
            for e in range(num_e)
        ]
        pool = ExpertPool(host, SlotSchema.from_experts(exps), device=device)
        pool.register_group("L0", exps)
        pool.load(max_slots=num_e)
        with pool.views() as ev:
            assert ev.vram_views is not None
            y = moe_ffn(
                x,
                ev.vram_views["gate_up"],
                ev.vram_views["down"],
                topk_ids,
                topk_w,
                expert_to_slot=ev.vram_slot_maps["L0"],
            )
        assert torch.equal(y, y_ref), f"{prefix} v3 checkpoint -> ExpertPool -> moe_ffn mismatch"
        pool.unload()
