"""Tests for Piper v3 quantized checkpoint envelope, shard folding, open_checkpoint, and export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from piper_kernels.ops import moe_ffn
from piper_kernels.weights import (
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    Fp8Tensor,
    Mxfp4Tensor,
    Mxfp8Tensor,
    WeightMetadataSpec,
)
from torch import nn

from piper_loader import (
    CheckpointValue,
    FileTensor,
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedWeightSpec,
    SafetensorsIndex,
    lookup_rows,
    open_checkpoint,
    stack_checkpoint_values,
    stream_blocks,
    stream_slices,
    unfold_quantized_checkpoint,
)
from piper_loader.checkpoint import (
    _MAX_QUANTIZATION_METADATA_BYTES as MAX_QUANT_METADATA_BYTES,
    _PIPER_QUANT_FORMAT_VERSION,
    _PIPER_QUANT_METADATA_KEY,
    _decode_checkpoint_quantization,
    _encode_checkpoint_quantization,
    _fold_quantized_checkpoint,
)
from tests._helpers import (
    GPU,
    make_int8_experts as _make_int8_experts,
    make_uniform_trellis as _make_uniform_trellis,
    make_uniform_trellis_experts as _make_uniform_trellis_experts,
    make_varrow_trellis,
    make_varrow_trellis_experts as _make_varrow_trellis_experts,
    save_file,
)


def _make_2d_trellis(
    out_features: int = 64,
    in_features: int = 256,
    *,
    block_size: int = 256,
    group_size: int = 64,
    seed: int = 7,
) -> ConvRotTrellisTensor:
    return make_varrow_trellis(
        out_features, in_features, block_size=block_size, group_size=group_size, seed=seed
    )


def _write_sharded_checkpoint(
    directory: Path,
    shards: list[tuple[str, dict[str, torch.Tensor], dict[str, str] | None]],
) -> Path:
    weight_map: dict[str, str] = {}
    for fname, tensors, metadata in shards:
        save_file(tensors, directory / fname, metadata=metadata)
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

    encoded = _encode_checkpoint_quantization(
        {"z.weight": q_trellis, "a.weight": q_int8, "m.weight": spec_i8}
    )
    # Deterministic sorted compact JSON envelope.
    doc = json.loads(encoded)
    assert doc == {
        "format_version": _PIPER_QUANT_FORMAT_VERSION,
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
    decoded = _decode_checkpoint_quantization(encoded)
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
        _encode_checkpoint_quantization({})
    with pytest.raises(ValueError, match="non-empty strings"):
        _encode_checkpoint_quantization({"": q_int8})
    with pytest.raises(TypeError, match="must be a str"):
        _decode_checkpoint_quantization(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="byte limit"):
        _decode_checkpoint_quantization(" " * (MAX_QUANT_METADATA_BYTES + 1))
    # Encoder enforces the same byte ceiling so exported checkpoints are always reopenable.
    huge_key = "k" * MAX_QUANT_METADATA_BYTES
    with pytest.raises(ValueError, match="byte limit"):
        _encode_checkpoint_quantization({huge_key: spec_i8})
    with pytest.raises(ValueError, match="byte limit"):
        unfold_quantized_checkpoint({huge_key: q_int8})
    # Deeply nested untrusted JSON always fails closed with ValueError (never raw RecursionError).
    with pytest.raises(ValueError, match=r"Invalid|must contain only"):
        _decode_checkpoint_quantization('{"a":' * 50_000 + "1" + "}" * 50_000)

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
            _decode_checkpoint_quantization(payload)


def test_unfold_and_open_checkpoint_single_file_all_formats(tmp_path: Path) -> None:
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
    flat, meta = unfold_quantized_checkpoint(state_in)
    assert _PIPER_QUANT_METADATA_KEY in meta
    assert "norm.weight" in flat and "attn.q_proj.weight.act_per_tensor_scale" in flat
    assert "moe_tr.gate_up.slot_offsets" in flat

    ckpt = tmp_path / "mixed.safetensors"
    save_file(flat, ckpt, metadata=meta)

    for loaded in (open_checkpoint(ckpt), open_checkpoint(SafetensorsIndex.open(ckpt))):
        assert set(loaded.keys()) == set(state_in.keys())
        assert isinstance(loaded["norm.weight"], FileTensor)
        torch.testing.assert_close(loaded["norm.weight"].read_cpu(), norm_w)

        for key, orig in state_in.items():
            if key == "norm.weight":
                continue
            spec = loaded[key]
            assert isinstance(spec, QuantizedWeightSpec)
            assert spec.weight_type is type(orig)
            assert spec.shape == tuple(orig.shape) and spec.dtype is orig.dtype
            orig_st, orig_meta = orig.as_storage()
            assert set(spec.storage.keys()) == set(orig_st.keys())
            assert dict(spec.metadata) == dict(orig_meta)

    # Pure dense checkpoint produces empty metadata and passes through as FileTensors.
    dense_flat, dense_meta = unfold_quantized_checkpoint({"w": norm_w})
    assert dense_meta == {} and set(dense_flat.keys()) == {"w"}
    dense_ckpt = tmp_path / "dense.safetensors"
    save_file(dense_flat, dense_ckpt, metadata=dense_meta)
    dense_loaded = open_checkpoint(dense_ckpt)
    assert list(dense_loaded.keys()) == ["w"] and isinstance(dense_loaded["w"], FileTensor)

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
            unfold_quantized_checkpoint(bad_export)
    with pytest.raises(TypeError, match=r"torch\.Tensor or QuantizedWeight"):
        unfold_quantized_checkpoint({"a": "bad"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="non-empty strings"):
        unfold_quantized_checkpoint({"": norm_w})


def test_open_checkpoint_sharded_per_shard_replicated_cross_shard_and_conflicts(tmp_path: Path) -> None:
    torch.manual_seed(17)
    dense_w = torch.randn((32,), dtype=torch.bfloat16)
    q_a = ConvRotInt8Tensor.from_hp(torch.randn((64, 64), dtype=torch.bfloat16), group_size=64)
    q_b = _make_2d_trellis(out_features=64, in_features=256, seed=19)

    # 1. Per-shard headers (shard 0 has A, shard 1 has B, shard 2 is dense-only with no metadata).
    dir_per = tmp_path / "per_shard"
    dir_per.mkdir()
    flat0, meta0 = unfold_quantized_checkpoint({"a.weight": q_a})
    flat1, meta1 = unfold_quantized_checkpoint({"b.weight": q_b})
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
        isinstance(opened_per["a.weight"], QuantizedWeightSpec)
        and opened_per["a.weight"].weight_type is ConvRotInt8Tensor
    )
    assert (
        isinstance(opened_per["b.weight"], QuantizedWeightSpec)
        and opened_per["b.weight"].weight_type is ConvRotTrellisTensor
    )
    assert isinstance(opened_per["norm.weight"], FileTensor)

    # 2. Replicated headers + storage slots split across shards.
    dir_cross = tmp_path / "cross_shard"
    dir_cross.mkdir()
    all_flat, all_meta = unfold_quantized_checkpoint({"a.weight": q_a, "b.weight": q_b})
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
    assert isinstance(opened_cross["a.weight"], QuantizedWeightSpec) and opened_cross["a.weight"].shape == (64, 64)
    assert isinstance(opened_cross["b.weight"], QuantizedWeightSpec) and opened_cross["b.weight"].shape == (64, 256)

    # 3. Conflicting metadata for the same weight key across shards must fail closed.
    dir_conflict = tmp_path / "conflict"
    dir_conflict.mkdir()
    bad_meta1 = {
        _PIPER_QUANT_METADATA_KEY: _encode_checkpoint_quantization(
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
            ("s1.safetensors", {"other.weight": dense_w}, {_PIPER_QUANT_METADATA_KEY: "{bad"}),
        ],
    )
    with pytest.raises(ValueError, match="Invalid"):
        open_checkpoint(idx_corrupt)


def test_fold_quantized_checkpoint_negative_guards_and_zero_payload_io(tmp_path: Path) -> None:
    torch.manual_seed(23)
    q_i8 = ConvRotInt8Tensor.from_hp(torch.randn((64, 64), dtype=torch.bfloat16), group_size=64)
    q_tr = _make_2d_trellis(out_features=64, in_features=256, seed=24)
    flat, meta = unfold_quantized_checkpoint({"a.w": q_i8, "b.w": q_tr})
    specs = _decode_checkpoint_quantization(meta[_PIPER_QUANT_METADATA_KEY])

    # Missing required slot fails closed.
    missing_scale = {k: v for k, v in flat.items() if k != "a.w.scale"}
    with pytest.raises(ValueError, match="missing required storage slot"):
        _fold_quantized_checkpoint(missing_scale, specs)

    # Key collision with existing dense key fails closed.
    with pytest.raises(ValueError, match="collides"):
        _fold_quantized_checkpoint({**flat, "a.w": torch.zeros((64, 64))}, specs)

    # Structural shape/dtype corruption fails closed on meta without touching payloads.
    bad_dtype_state = {**flat, "a.w.qdata": torch.zeros((64, 64), dtype=torch.float32)}
    with pytest.raises(ValueError, match="int8"):
        _fold_quantized_checkpoint(bad_dtype_state, specs)
    bad_align_state = {**flat, "b.w.bitstreams": torch.zeros((5,), dtype=torch.uint8)}
    with pytest.raises(ValueError, match="multiple of 4"):
        _fold_quantized_checkpoint(bad_align_state, specs)

    # Zero payload disk I/O proof: unlinking the file after SafetensorsIndex.open() still folds cleanly.
    ckpt = tmp_path / "zero_io.safetensors"
    save_file(flat, ckpt, metadata=meta)
    idx = SafetensorsIndex.open(ckpt)
    ckpt.unlink()
    folded = open_checkpoint(idx)
    assert isinstance(folded["a.w"], QuantizedWeightSpec) and folded["a.w"].shape == (64, 64)
    assert isinstance(folded["b.w"], QuantizedWeightSpec) and folded["b.w"].shape == (64, 256)


def test_end_to_end_export_open_checkpoint_model_loader_and_slices_cpu(tmp_path: Path) -> None:
    """Export dense + INT8 + Trellis ModelLoader & offload_slices -> open_checkpoint -> load."""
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

    flat, meta = unfold_quantized_checkpoint(export_state)
    ckpt = tmp_path / "e2e_v3.safetensors"
    save_file(flat, ckpt, metadata=meta)
    opened = open_checkpoint(ckpt)

    # 1. ModelLoader consumes folded dense + INT8 + Trellis QuantizedWeightSpecs directly.
    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l0 = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.l1 = nn.Linear(256, 64, bias=False, dtype=torch.bfloat16)
            self.norm = nn.LayerNorm(64, bias=False, dtype=torch.bfloat16)

    with torch.device("meta"):
        model = _MiniModel()
    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_pageable_bytes=0)
    loader = ModelLoader(
        model,
        {k: opened[k] for k in ("l0.weight", "l1.weight", "norm.weight")},
        store=host,
        device="cpu",
    )
    loader.load()
    assert isinstance(model.l0.weight, ConvRotInt8Tensor)
    assert isinstance(model.l1.weight, ConvRotTrellisTensor)
    assert model.norm.weight.shape == (64,)
    loader.unload()

    # 2. ModelLoader(offload_slices=...) consumes stacked INT8 and Trellis experts directly.
    class _ExpertsShell(nn.Module):
        def __init__(self, n_e: int, hidden: int, inter: int) -> None:
            super().__init__()
            self.gate_up = nn.Parameter(torch.empty((n_e, 2 * inter, hidden), dtype=torch.bfloat16))
            self.down = nn.Parameter(torch.empty((n_e, hidden, inter), dtype=torch.bfloat16))

    for prefix, expected_cls in (("moe_i8", ConvRotInt8Tensor), ("moe_tr", ConvRotTrellisTensor)):
        with torch.device("meta"):
            exp_shell = _ExpertsShell(2, 64, 64)
        exp_weights: dict[str, CheckpointValue] = {
            "gate_up": stack_checkpoint_values([opened[f"{prefix}.e{e}.gate_up"] for e in range(2)]),
            "down": stack_checkpoint_values([opened[f"{prefix}.e{e}.down"] for e in range(2)]),
        }
        with ModelLoader(
            exp_shell, exp_weights, store=host, device="cpu", offload_slices=(exp_shell,)
        ) as exp_ldr:
            exp_ldr.load()
            assert isinstance(exp_shell.gate_up, expected_cls)
            assert isinstance(exp_shell.down, expected_cls)
            exp_ldr.close()


@GPU
def test_gpu_export_open_checkpoint_slice_loader_moe_ffn_bit_exact(tmp_path: Path) -> None:
    """End-to-end unfold_quantized_checkpoint -> open_checkpoint -> ModelLoader(offload_slices) -> moe_ffn."""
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

    flat, meta = unfold_quantized_checkpoint(export_state)
    ckpt = tmp_path / "gpu_moe_v3.safetensors"
    save_file(flat, ckpt, metadata=meta)
    opened = open_checkpoint(ckpt)

    class _ExpertsMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up = nn.Parameter(torch.empty((num_e, 2 * inter, hidden), dtype=torch.bfloat16))
            self.down = nn.Parameter(torch.empty((num_e, hidden, inter), dtype=torch.bfloat16))

    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    for prefix, ref_gu, ref_dn in (("i8", ref_gu_i8, ref_dn_i8), ("tr", ref_gu_tr, ref_dn_tr)):
        y_ref = moe_ffn(x, ref_gu.to(device), ref_dn.to(device), topk_ids, topk_w)
        with torch.device("meta"):
            mod = _ExpertsMod()
        weights: dict[str, CheckpointValue] = {
            "gate_up": stack_checkpoint_values([opened[f"{prefix}.e{e}.gate_up"] for e in range(num_e)]),
            "down": stack_checkpoint_values([opened[f"{prefix}.e{e}.down"] for e in range(num_e)]),
        }
        ldr = ModelLoader(mod, weights, store=host, device=device, offload_slices=(mod,)).load()
        with torch.inference_mode():
            y = torch.empty_like(x)
            for views, ids_p, smap, acc in stream_slices(mod, ldr, topk_ids):
                moe_ffn(x, views["gate_up"], views["down"], ids_p, topk_w, expert_to_slot=smap, out=y, accumulate=acc)
        assert torch.equal(y, y_ref), f"{prefix} v3 checkpoint -> ModelLoader(offload_slices) -> moe_ffn mismatch"
        ldr.close()


def test_uniform_trellis_export_open_slice_and_model_loader_cpu(tmp_path: Path) -> None:
    """Uniform Trellis (no row_offsets/slot_offsets) round-trips, slices zero-I/O, and loads via ModelLoader."""
    q_2d = _make_uniform_trellis(rows=32, cols=512, block_size=256, group_size=64, bytes_per_block=112, seed=51)
    q_3d, _, _ = _make_uniform_trellis_experts(
        3, hidden_size=256, intermediate_size=256, block_size=256, group_size=64, bytes_per_block=80, seed=52
    )
    flat, meta = unfold_quantized_checkpoint({"lin.weight": q_2d, "moe.gate_up": q_3d})

    assert set(flat.keys()) == {
        "lin.weight.bitstreams",
        "lin.weight.block_scales",
        "lin.weight.scale",
        "moe.gate_up.bitstreams",
        "moe.gate_up.block_scales",
        "moe.gate_up.scale",
    }
    assert flat["lin.weight.bitstreams"].shape == (32, 2 * 112) and flat["moe.gate_up.bitstreams"].shape == (3, 512, 80)
    assert json.loads(meta[_PIPER_QUANT_METADATA_KEY])["weights"]["lin.weight"] == {
        "block_size": 256,
        "dtype": "bfloat16",
        "format": "convrot_trellis",
        "group_size": 64,
    }

    ckpt = tmp_path / "uniform_trellis.safetensors"
    save_file(flat, ckpt, metadata=meta)
    idx = SafetensorsIndex.open(ckpt)
    opened = open_checkpoint(idx)
    lin_spec, moe_spec = opened["lin.weight"], opened["moe.gate_up"]
    assert isinstance(lin_spec, QuantizedWeightSpec) and lin_spec.shape == (32, 512)
    assert isinstance(moe_spec, QuantizedWeightSpec) and moe_spec.shape == (3, 512, 256)
    assert "row_offsets" not in lin_spec.storage
    assert "row_offsets" not in moe_spec.storage and "slot_offsets" not in moe_spec.storage

    # Materialize full + row/col slices via ModelLoader and verify bit-exact dequantize() parity.
    ref_deq = q_2d.dequantize()
    with torch.device("meta"):
        model = nn.ModuleDict(
            {
                "full": nn.Linear(512, 32, bias=False, dtype=torch.bfloat16),
                "row_s": nn.Linear(512, 17, bias=False, dtype=torch.bfloat16),
                "col_s": nn.Linear(256, 32, bias=False, dtype=torch.bfloat16),
            }
        )
    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_pageable_bytes=0)
    with ModelLoader(
        model,
        {
            "full.weight": lin_spec,
            "row_s.weight": lin_spec.narrow(0, 5, 17),
            "col_s.weight": lin_spec.narrow(1, 256, 256),
        },
        store=host,
        device="cpu",
    ).load():
        for name, expected in (("full", ref_deq), ("row_s", ref_deq[5:22]), ("col_s", ref_deq[:, 256:512])):
            w_mod = model[name].weight
            assert isinstance(w_mod, ConvRotTrellisTensor) and "row_offsets" not in w_mod.as_storage()[0]
            torch.testing.assert_close(w_mod.dequantize(), expected, rtol=0, atol=0)

    # Zero-disk-I/O slicing proof: unlinking file after open still supports open_checkpoint + narrow + split.
    ckpt.unlink()
    zero_spec = open_checkpoint(idx)["lin.weight"]
    assert isinstance(zero_spec, QuantizedWeightSpec)
    assert zero_spec.narrow(0, 8, 16).shape == (16, 512) and zero_spec.narrow(1, 256, 256).shape == (32, 256)
    assert tuple(p.shape for p in zero_spec.split([12, 20], dim=0)) == ((12, 512), (20, 512))


def test_uniform_trellis_fold_rejects_1d_bitstreams_without_row_offsets() -> None:
    """Folding uniform Trellis fails closed if 1-D ragged bitstreams omit `row_offsets`."""
    q_2d = _make_uniform_trellis(rows=32, cols=512, block_size=256, group_size=64, bytes_per_block=112, seed=53)
    flat, meta = unfold_quantized_checkpoint({"lin.weight": q_2d})
    decoded_specs = _decode_checkpoint_quantization(meta[_PIPER_QUANT_METADATA_KEY])
    with pytest.raises(ValueError, match="2-D uint8 tensor"):
        _fold_quantized_checkpoint(
            {**flat, "lin.weight.bitstreams": torch.zeros((32 * 224,), dtype=torch.uint8)},
            decoded_specs,
        )


def _run_slice_moe_ffn(
    x: torch.Tensor,
    mod: nn.Module,
    ldr: ModelLoader,
    ids: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty_like(x)
    for views, ids_p, smap, acc in stream_slices(mod, ldr, ids):
        moe_ffn(x, views["gate_up"], views["down"], ids_p, w, expert_to_slot=smap, out=out, accumulate=acc)
    return out


def _assert_uniform_trellis_linear_parity(
    q_lin: ConvRotTrellisTensor,
    lin_spec: QuantizedWeightSpec,
    host: HostStore,
    device: torch.device,
) -> None:
    x_lin = torch.randn((4, 256), dtype=torch.bfloat16, device=device)
    lin_ref = torch.nn.functional.linear(x_lin, q_lin.to(device))
    lin_transcode_spec = QuantizedWeightSpec(
        weight_type=lin_spec.weight_type,
        storage=lin_spec.storage,
        metadata=lin_spec.metadata,
        active_type=ConvRotInt8Tensor,
    )
    with torch.device("meta"):
        lin_model = nn.ModuleDict(
            {
                "direct": nn.Linear(256, 64, bias=False, dtype=torch.bfloat16),
                "transcoded": nn.Linear(256, 64, bias=False, dtype=torch.bfloat16),
            }
        )
    with ModelLoader(
        lin_model, {"direct.weight": lin_spec, "transcoded.weight": lin_transcode_spec}, store=host, device=device
    ).load():
        assert isinstance(lin_model["direct"].weight, ConvRotTrellisTensor)
        assert isinstance(lin_model["transcoded"].weight, ConvRotInt8Tensor)
        with torch.inference_mode():
            assert torch.equal(torch.nn.functional.linear(x_lin, lin_model["direct"].weight), lin_ref)
            assert torch.equal(torch.nn.functional.linear(x_lin, lin_model["transcoded"].weight), lin_ref)


@GPU
def test_gpu_uniform_trellis_checkpoint_model_loader_transcode_and_slice_loader_moe_ffn(
    tmp_path: Path,
) -> None:
    """End-to-end uniform Trellis checkpoint -> ModelLoader (direct, transcode, offload_slices) -> moe_ffn."""
    device = torch.device("cuda:0")
    torch.manual_seed(59)
    num_e, hidden, inter = 6, 256, 256
    q_lin = _make_uniform_trellis(rows=64, cols=256, block_size=256, group_size=64, bytes_per_block=112, seed=60)
    ref_gu, ref_dn, u_exps = _make_uniform_trellis_experts(
        num_e, hidden_size=hidden, intermediate_size=inter, bytes_per_block=112, seed=61
    )
    export_state: dict[str, torch.Tensor] = {
        "lin.weight": q_lin,
        **{f"moe.e{e}.{p}": u_exps[e][p] for e in range(num_e) for p in ("gate_up", "down")},
    }
    flat, meta = unfold_quantized_checkpoint(export_state)
    assert all("row_offsets" not in k and "slot_offsets" not in k for k in flat)
    ckpt = tmp_path / "gpu_uniform_trellis.safetensors"
    save_file(flat, ckpt, metadata=meta)
    opened = open_checkpoint(ckpt)
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)

    lin_spec = opened["lin.weight"]
    assert isinstance(lin_spec, QuantizedWeightSpec)
    _assert_uniform_trellis_linear_parity(q_lin, lin_spec, host, device)

    # 2. ModelLoader(offload_slices=...) uniform Trellis: single fixed slab, full-VRAM & offloaded waves.
    with torch.device("meta"):
        u_mod = nn.Module()
        u_mod.register_parameter("gate_up", nn.Parameter(torch.empty((num_e, 2 * inter, hidden), dtype=torch.bfloat16)))
        u_mod.register_parameter("down", nn.Parameter(torch.empty((num_e, hidden, inter), dtype=torch.bfloat16)))
    u_weights: dict[str, CheckpointValue] = {
        p: stack_checkpoint_values([opened[f"moe.e{e}.{p}"] for e in range(num_e)]) for p in ("gate_up", "down")
    }
    x = torch.randn((2, hidden), dtype=torch.bfloat16, device=device) * 1e-3
    ids = torch.tensor([[0, 3], [5, 2]], dtype=torch.int32, device=device)
    w = torch.full((2, 2), 0.5, dtype=torch.bfloat16, device=device)
    y_ref = moe_ffn(x, ref_gu.to(device), ref_dn.to(device), ids, w)
    ldr = ModelLoader(
        u_mod, u_weights, store=host, device=device, offload_slices=(u_mod,), max_active_slices=2, resident_slices=(5,)
    )
    try:
        ldr.load()
        assert not ldr.is_offloaded and ldr.vram_bytes <= ldr.full_vram_bytes
        assert isinstance(u_mod.gate_up, ConvRotTrellisTensor) and isinstance(u_mod.down, ConvRotTrellisTensor)
        assert all("row_offsets" not in t.as_storage()[0] for t in (u_mod.gate_up, u_mod.down))
        with torch.inference_mode():
            assert torch.equal(_run_slice_moe_ffn(x, u_mod, ldr, ids, w), y_ref)
        ldr.unload()
        ldr.load(max_vram_bytes=ldr.min_vram_bytes)
        assert ldr.is_offloaded
        ids_f = torch.tensor([[0, 5]], dtype=torch.int32, device=device)
        w_f = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)
        with torch.inference_mode():
            assert torch.equal(
                _run_slice_moe_ffn(x[:1], u_mod, ldr, ids_f, w_f),
                moe_ffn(x[:1], ref_gu.to(device), ref_dn.to(device), ids_f, w_f),
            )
            torch.testing.assert_close(_run_slice_moe_ffn(x, u_mod, ldr, ids, w), y_ref, rtol=2e-2, atol=2e-2)
    finally:
        ldr.close()


def test_sharded_uniform_trellis_indexed_gather_roundtrip(tmp_path: Path) -> None:
    w0 = _make_uniform_trellis(rows=64, cols=128, block_size=128, group_size=64, bytes_per_block=80, seed=41)
    w1 = _make_uniform_trellis(rows=64, cols=128, block_size=128, group_size=64, bytes_per_block=80, seed=42)
    flat0, hdr0 = unfold_quantized_checkpoint({"emb.shard_0.weight": w0})
    flat1, hdr1 = unfold_quantized_checkpoint({"emb.shard_1.weight": w1})
    index_path = _write_sharded_checkpoint(
        tmp_path,
        [("shard_0.safetensors", flat0, hdr0), ("shard_1.safetensors", flat1, hdr1)],
    )

    ckpt = open_checkpoint(index_path)
    specs = [ckpt["emb.shard_0.weight"], ckpt["emb.shard_1.weight"]]
    bs_slices: list[FileTensor] = []
    for sp in specs:
        assert isinstance(sp, QuantizedWeightSpec) and sp.weight_type is ConvRotTrellisTensor
        assert sp.shape == (64, 128) and "row_offsets" not in sp.storage and "slot_offsets" not in sp.storage
        bs_sl = sp.storage["bitstreams"]
        assert isinstance(bs_sl, FileTensor) and bs_sl.shape == (64, 80)
        bs_slices.append(bs_sl)

    s0, s1 = specs
    assert isinstance(s0, QuantizedWeightSpec) and isinstance(s1, QuantizedWeightSpec)
    all_bscales = torch.cat([s0.storage["block_scales"].read_cpu(), s1.storage["block_scales"].read_cpu()], dim=0)
    all_scales = torch.cat([s0.storage["scale"].read_cpu(), s1.storage["scale"].read_cpu()], dim=0)
    ref_bs = torch.cat([w0.as_storage()[0]["bitstreams"], w1.as_storage()[0]["bitstreams"]], dim=0)
    # Row 51 spans bytes [4080, 4160) straddling a 4 KiB page; 63->64 crosses the shard boundary.
    idx = torch.tensor([127, 0, 50, 51, 52, 63, 64, 51, 115], dtype=torch.int64)
    ref_deq = (
        torch.cat([w0.to("cuda").dequantize(), w1.to("cuda").dequantize()], dim=0)[idx.to("cuda")]
        if torch.cuda.is_available()
        else None
    )

    rt = GpuRuntime.create_fake()
    cat_bs = FileTensor.cat(bs_slices, dim=0)
    for direct_io in (True, False):
        host = HostStore(rt, max_pinned_bytes=1 << 20, max_pageable_bytes=0, direct_io=direct_io)
        with torch.device("meta"):
            emb = nn.Module()
            emb.register_buffer("weight", torch.empty((128, 80), dtype=torch.uint8, device="meta"))
        with ModelLoader(
            emb,
            {"weight": cat_bs},
            store=host,
            device="cpu",
            offload_tables=(emb,),
            max_table_cache_bytes=1024,
        ) as loader:
            loader.load(max_vram_bytes=loader.min_vram_bytes)
            bs_rows = lookup_rows(emb, loader, idx)
            tstats = loader.table_stats
            assert tstats is not None and bs_rows.shape == (9, 80) and tstats.deduplicated_rows == 1
            assert torch.equal(bs_rows, ref_bs[idx])
            gathered = ConvRotTrellisTensor.from_storage(
                {"bitstreams": bs_rows, "block_scales": all_bscales[idx], "scale": all_scales[idx]},
                s0.metadata,
            )
            assert gathered.shape == (9, 128) and "row_offsets" not in gathered.as_storage()[0]
            if ref_deq is not None:
                assert torch.equal(gathered.to("cuda").dequantize(), ref_deq)
            loader.close()


def _make_fp8_tiled_tensors(shape: tuple[int, ...], block_shape: tuple[int, int], seed: int) -> Fp8Tensor:
    gen = torch.Generator().manual_seed(seed)
    rows, cols = shape[-2], shape[-1]
    bm, bk = block_shape
    sm, sk = (rows + bm - 1) // bm, (cols + bk - 1) // bk
    q = (torch.randn(shape, generator=gen) * 2.0).to(torch.float8_e4m3fn)
    s = (torch.rand((*shape[:-2], sm, sk), generator=gen, dtype=torch.float32) * 0.5 + 0.1).contiguous()
    return Fp8Tensor(q, s, torch.bfloat16, block_shape=block_shape)


def _spec_from_saved(
    idx: SafetensorsIndex,
    prefix: str,
    weight: Fp8Tensor | Mxfp4Tensor | Mxfp8Tensor | ConvRotInt8Tensor | ConvRotTrellisTensor,
    *,
    active_type: type[torch.Tensor] | None = None,
) -> QuantizedWeightSpec:
    storage, meta = weight.as_storage()
    return QuantizedWeightSpec(
        weight_type=type(weight),
        storage={slot: idx[f"{prefix}.{slot}"] for slot in storage},
        metadata=dict(meta),
        active_type=active_type,
    )


def test_zero_io_mxfp_and_fp8_quantized_weight_spec_plans(tmp_path: Path) -> None:
    """Verify zero-I/O narrow/split/unbind/cat/stack/align on FileTensor-backed MXFP4, MXFP8, and FP8."""
    gen = torch.Generator().manual_seed(901)
    mx4_a = Mxfp4Tensor(
        torch.randint(0, 256, (16, 32), generator=gen, dtype=torch.uint8),
        torch.randint(120, 135, (16, 2), generator=gen, dtype=torch.uint8),
        torch.bfloat16,
    )
    mx4_b = Mxfp4Tensor(
        torch.randint(0, 256, (16, 32), generator=gen, dtype=torch.uint8),
        torch.randint(120, 135, (16, 2), generator=gen, dtype=torch.uint8),
        torch.bfloat16,
    )
    mx8 = Mxfp8Tensor(
        (torch.randn((2, 16, 64), generator=gen) * 2.0).to(torch.float8_e4m3fn),
        torch.randint(120, 135, (2, 16, 2), generator=gen, dtype=torch.uint8),
        torch.bfloat16,
    )
    fp8_tiled = _make_fp8_tiled_tensors((200, 192), (128, 128), seed=902)
    fp8_routed = _make_fp8_tiled_tensors((2, 256, 192), (128, 128), seed=903)
    fp8_sh_g = _make_fp8_tiled_tensors((128, 192), (128, 128), seed=904)
    fp8_sh_u = _make_fp8_tiled_tensors((128, 192), (128, 128), seed=905)
    fp8_sc0 = Fp8Tensor(
        (torch.randn((32, 64), generator=gen) * 1.5).to(torch.float8_e4m3fn),
        torch.tensor(0.25, dtype=torch.float32),
        torch.bfloat16,
    )
    fp8_sc1 = Fp8Tensor(
        (torch.randn((32, 64), generator=gen) * 1.5).to(torch.float8_e4m3fn),
        torch.tensor([[0.75]], dtype=torch.float32),
        torch.bfloat16,
    )

    raw_tensors = {
        f"{prefix}.{slot}": tensor
        for prefix, weight in (
            ("mx4a", mx4_a),
            ("mx4b", mx4_b),
            ("mx8", mx8),
            ("fp8t", fp8_tiled),
            ("fp8r", fp8_routed),
            ("fp8g", fp8_sh_g),
            ("fp8u", fp8_sh_u),
            ("fp8s0", fp8_sc0),
            ("fp8s1", fp8_sc1),
        )
        for slot, tensor in weight.as_storage()[0].items()
    }
    ckpt = tmp_path / "mxfp_fp8_hf.safetensors"
    save_file(raw_tensors, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    # 1. MXFP4 narrow/cat/stack + MXFP8 unbind/col-narrow stay 100% FileTensor-backed (zero I/O).
    sp_mx4_a = _spec_from_saved(idx, "mx4a", mx4_a, active_type=torch.Tensor)
    sp_mx4_b = _spec_from_saved(idx, "mx4b", mx4_b, active_type=torch.Tensor)
    assert sp_mx4_a.active_type is torch.Tensor
    mx4_cat = QuantizedWeightSpec.cat([sp_mx4_a, sp_mx4_b], dim=0)
    mx4_stk = QuantizedWeightSpec.stack([sp_mx4_a, sp_mx4_b], dim=0)
    assert all(isinstance(v, FileTensor) for v in (*mx4_cat.storage.values(), *mx4_stk.storage.values()))
    assert torch.equal(mx4_cat.read_cpu().dequantize(), torch.cat([mx4_a.dequantize(), mx4_b.dequantize()], dim=0))
    assert torch.equal(mx4_stk.read_cpu().dequantize(), torch.stack([mx4_a.dequantize(), mx4_b.dequantize()], dim=0))

    mx8_col = _spec_from_saved(idx, "mx8", mx8, active_type=torch.Tensor).unbind(0)[1].narrow(1, 32, 32)
    assert all(isinstance(v, FileTensor) for v in mx8_col.storage.values())
    assert torch.equal(mx8_col.read_cpu().dequantize(), mx8.dequantize()[1, :, 32:64])

    # 2. FP8 misaligned tiled row slice (GatherSlotSpan -> nested contiguous narrow) stays zero I/O.
    sp_fp8t = _spec_from_saved(idx, "fp8t", fp8_tiled, active_type=torch.Tensor)
    mis = sp_fp8t.narrow(0, 64, 120)
    nested = mis.narrow(0, 10, 50)
    assert all(isinstance(v, FileTensor) for v in (*mis.storage.values(), *nested.storage.values()))
    ref_fp8t = fp8_tiled.dequantize()
    assert torch.equal(mis.read_cpu().dequantize(), ref_fp8t[64:184])
    assert torch.equal(nested.read_cpu().dequantize(), ref_fp8t[74:124])

    # 3. Qwen 4 fusion (cat -> stack -> cat) + Mistral mixed-scalar stack + align_storage_layout.
    sp_r = _spec_from_saved(idx, "fp8r", fp8_routed, active_type=torch.Tensor)
    sp_g = _spec_from_saved(idx, "fp8g", fp8_sh_g, active_type=torch.Tensor)
    sp_u = _spec_from_saved(idx, "fp8u", fp8_sh_u, active_type=torch.Tensor)
    fused = QuantizedWeightSpec.cat([sp_r, QuantizedWeightSpec.stack([QuantizedWeightSpec.cat([sp_g, sp_u])])])
    assert all(isinstance(v, FileTensor) for v in fused.storage.values())
    ref_fused = torch.cat(
        [fp8_routed.dequantize(), torch.cat([fp8_sh_g.dequantize(), fp8_sh_u.dequantize()], dim=0).unsqueeze(0)],
        dim=0,
    )
    assert torch.equal(fused.read_cpu().dequantize(), ref_fused)

    sp_s0 = _spec_from_saved(idx, "fp8s0", fp8_sc0, active_type=torch.Tensor)
    sp_s1 = _spec_from_saved(idx, "fp8s1", fp8_sc1, active_type=torch.Tensor)
    stacked_sc = QuantizedWeightSpec.stack([sp_s0, sp_s1], dim=0)
    assert all(isinstance(v, FileTensor) for v in stacked_sc.storage.values())
    assert torch.equal(
        stacked_sc.read_cpu().dequantize(), torch.stack([fp8_sc0.dequantize(), fp8_sc1.dequantize()], dim=0)
    )
    aligned_sc = sp_s0.align_storage_layout(sp_fp8t)
    assert aligned_sc.storage["scale"].shape == (1, 1)
    assert torch.equal(aligned_sc.read_cpu().dequantize(), fp8_sc0.dequantize())


@GPU
def test_gpu_dense_transcode_mxfp_fp8_and_convrot_model_loader(tmp_path: Path) -> None:
    """End-to-end GPU ModelLoader dense `active_type=torch.Tensor` transcode across all formats."""
    device = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(911)
    mx4 = Mxfp4Tensor(
        torch.randint(0, 256, (64, 64), generator=gen, dtype=torch.uint8),
        torch.randint(120, 135, (64, 4), generator=gen, dtype=torch.uint8),
        torch.bfloat16,
    )
    mx8 = Mxfp8Tensor(
        (torch.randn((64, 128), generator=gen) * 2.0).to(torch.float8_e5m2),
        torch.randint(120, 135, (64, 4), generator=gen, dtype=torch.uint8),
        torch.bfloat16,
    )
    fp8_full = _make_fp8_tiled_tensors((200, 128), (128, 128), seed=912)
    i8 = ConvRotInt8Tensor.from_hp(torch.randn((64, 128), generator=gen, dtype=torch.bfloat16), group_size=64)
    tr = _make_uniform_trellis(rows=64, cols=128, block_size=128, group_size=64, bytes_per_block=80, seed=913)

    raw_tensors = {
        f"{prefix}.{slot}": tensor
        for prefix, weight in (("mx4", mx4), ("mx8", mx8), ("fp8", fp8_full), ("i8", i8), ("tr", tr))
        for slot, tensor in weight.as_storage()[0].items()
    }
    ckpt = tmp_path / "gpu_dense_transcode.safetensors"
    save_file(raw_tensors, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    base_specs = (
        _spec_from_saved(idx, "mx4", mx4, active_type=torch.Tensor),
        _spec_from_saved(idx, "mx8", mx8, active_type=torch.Tensor),
        _spec_from_saved(idx, "fp8", fp8_full, active_type=torch.Tensor).narrow(0, 64, 64),
        _spec_from_saved(idx, "i8", i8, active_type=torch.Tensor),
        _spec_from_saved(idx, "tr", tr, active_type=torch.Tensor),
    )
    base_expected = (
        mx4.dequantize(),
        mx8.dequantize(),
        fp8_full.dequantize()[64:128],
        i8.to(device).dequantize().cpu(),
        tr.to(device).dequantize().cpu(),
    )
    # 2 blocks per format so `num_block_buffers=1` exercises true offloaded streaming on every format.
    specs: dict[str, CheckpointValue] = {
        f"blocks.{i}.weight": base_specs[i % 5] for i in range(10)
    }
    expected = base_expected * 2

    with torch.device("meta"):
        model = nn.Module()
        model.blocks = nn.ModuleList([nn.Linear(128, 64, bias=False, dtype=torch.bfloat16) for _ in range(10)])

    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    # 1. Resident load: all 10 weights transcode directly into plain dense BF16 tensors on GPU.
    with ModelLoader(
        model, specs, store=host, device=device, offload_blocks=(model.blocks,), num_block_buffers=1
    ) as loader:
        loader.load()
        assert not loader.is_offloaded
        for block, ref in zip(model.blocks, expected, strict=True):
            assert type(block.weight.data) is torch.Tensor
            assert torch.equal(block.weight.detach().cpu(), ref)

        # 2. Offloaded streaming (`stream_blocks`): same bit-exact dense tensors via zero-scratch GPU transcode.
        loader.unload()
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        assert loader.is_offloaded
        for block, ref in zip(stream_blocks(model.blocks, loader), expected, strict=True):
            assert type(block.weight.data) is torch.Tensor
            assert torch.equal(block.weight.detach().cpu(), ref)

