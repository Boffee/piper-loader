"""Format-agnostic QuantizedWeightSpec/FileTensor unbind, read_cpu, cat, and align_storage_layout tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from piper_kernels.ops import moe_ffn
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight

from piper_loader import (
    CheckpointValue,
    FileTensor,
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedWeightSpec,
    SafetensorsIndex,
    cat_checkpoint_values,
    lookup_rows,
    open_checkpoint,
    unfold_quantized_checkpoint,
    stack_checkpoint_values,
    stream_slices,
)
from tests._helpers import (
    GPU,
    make_fake_host,
    make_int8_experts,
    make_uniform_trellis,
    make_uniform_trellis_experts,
    make_varrow_trellis,
    make_varrow_trellis_experts,
    save_file,
    transfer_one,
)


def _save_quantized_ckpt(path: Path, state: dict[str, torch.Tensor]) -> dict[str, CheckpointValue]:
    flat, meta = unfold_quantized_checkpoint(state)
    save_file(flat, path, metadata=meta)
    return open_checkpoint(path)


def test_file_tensor_unbind_zero_io(tmp_path: Path) -> None:
    t3 = torch.arange(3 * 4 * 5, dtype=torch.bfloat16).reshape(3, 4, 5)
    t1 = torch.arange(4, dtype=torch.float32)
    t0 = torch.tensor(1.5, dtype=torch.float32)
    ckpt = tmp_path / "dense.safetensors"
    save_file({"t3": t3, "t1": t1, "t0": t0}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    parts_d0 = idx["t3"].unbind(0)
    assert len(parts_d0) == 3
    for i, sl in enumerate(parts_d0):
        assert isinstance(sl, FileTensor)
        assert sl.shape == (4, 5)
        assert sl.is_contiguous
        assert torch.equal(sl.read_cpu(), t3[i])

    parts_d1 = idx["t3"].unbind(-2)
    assert len(parts_d1) == 4
    for i, sl in enumerate(parts_d1):
        assert sl.shape == (3, 5)
        assert torch.equal(sl.read_cpu(), t3[:, i, :])

    scalars = idx["t1"].unbind(0)
    assert len(scalars) == 4
    for i, sl in enumerate(scalars):
        assert sl.shape == () and sl.ndim == 0
        assert torch.equal(sl.read_cpu(), t1[i])

    assert idx["t3"].narrow(0, 0, 0).unbind(0) == ()

    with pytest.raises(ValueError, match="0-D scalar"):
        idx["t0"].unbind(0)
    with pytest.raises(ValueError, match="Dimension out of range"):
        idx["t3"].unbind(3)

    # Zero-I/O check: unbinding succeeds even after the underlying file is deleted.
    ckpt.unlink()
    assert len(idx["t3"].unbind(0)) == 3


def test_quantized_weight_spec_unbind_int8_uniform_and_varrow_trellis(tmp_path: Path) -> None:
    i8_gu, _, _ = make_int8_experts(3, hidden_size=256, intermediate_size=128, seed=11)
    u_gu, _, _ = make_uniform_trellis_experts(
        3, hidden_size=256, intermediate_size=128, bytes_per_block=112, seed=12
    )
    v_gu, _, _ = make_varrow_trellis_experts(3, hidden_size=256, intermediate_size=128, seed=13)

    ckpt_path = tmp_path / "moe3d.safetensors"
    ckpt = _save_quantized_ckpt(ckpt_path, {"i8": i8_gu, "u": u_gu, "v": v_gu})

    for key, ref in (("i8", i8_gu), ("u", u_gu), ("v", v_gu)):
        spec = ckpt[key]
        assert isinstance(spec, QuantizedWeightSpec)
        unbound = spec.unbind(0)
        assert len(unbound) == 3
        assert spec.unbind(-3) == unbound
        ref_deq = ref.dequantize()
        for e, expert_spec in enumerate(unbound):
            assert isinstance(expert_spec, QuantizedWeightSpec)
            assert expert_spec.shape == tuple(ref.shape[1:])
            assert all(isinstance(src, FileTensor) for src in expert_spec.storage.values())
            w_cpu = expert_spec.read_cpu()
            assert type(w_cpu) is type(ref)
            torch.testing.assert_close(w_cpu.dequantize(), ref_deq[e], rtol=0, atol=0)

    # Zero-I/O check for INT8 and uniform Trellis unbind after file removal.
    ckpt_path.unlink()
    i8_spec = ckpt["i8"]
    u_spec = ckpt["u"]
    assert isinstance(i8_spec, QuantizedWeightSpec) and isinstance(u_spec, QuantizedWeightSpec)
    assert len(i8_spec.unbind(0)) == 3
    assert len(u_spec.unbind(0)) == 3

    # Empty 0-slot 3-D weight unbinds to ().
    empty_i8 = QuantizedWeightSpec.from_weight(
        ConvRotInt8Tensor.from_hp(torch.empty((0, 16, 64), dtype=torch.bfloat16), group_size=16)
    )
    assert empty_i8.unbind(0) == ()

    # Error cases: non-zero dim and 2-D weights.
    with pytest.raises(ValueError, match="dim=0"):
        i8_spec.unbind(1)
    spec_2d = QuantizedWeightSpec.from_weight(make_uniform_trellis(rows=8, cols=256))
    with pytest.raises(NotImplementedError, match="3-D"):
        spec_2d.unbind(0)


def test_quantized_weight_spec_read_cpu_from_weight_and_to_meta(tmp_path: Path) -> None:
    var_w = make_varrow_trellis(rows=16, cols=512, seed=21)
    ckpt_path = tmp_path / "single.safetensors"
    ckpt = _save_quantized_ckpt(ckpt_path, {"w": var_w})
    spec = ckpt["w"]
    assert isinstance(spec, QuantizedWeightSpec)

    meta_w = spec.to_meta()
    assert isinstance(meta_w, ConvRotTrellisTensor)
    assert meta_w.device.type == "meta"
    assert tuple(meta_w.shape) == tuple(var_w.shape)

    cpu_w = spec.read_cpu()
    assert cpu_w.device.type == "cpu"
    torch.testing.assert_close(cpu_w.dequantize(), var_w.dequantize(), rtol=0, atol=0)

    # from_weight preserves storage zero-copy and active_type.
    wrapped = QuantizedWeightSpec.from_weight(cpu_w, active_type=ConvRotInt8Tensor)
    assert wrapped.active_type is ConvRotInt8Tensor
    assert wrapped.storage["bitstreams"].data_ptr() == cpu_w.bitstreams.data_ptr()
    with pytest.raises(TypeError, match="QuantizedWeight"):
        QuantizedWeightSpec.from_weight(torch.empty((4, 4)))  # type: ignore[arg-type]

    # max_bytes fails fast before reading disk.
    ckpt_path.unlink()
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        spec.read_cpu(max_bytes=4)
    with pytest.raises(TypeError, match="max_bytes"):
        spec.read_cpu(max_bytes=True)


def _as_spec(val: CheckpointValue) -> QuantizedWeightSpec:
    assert isinstance(val, QuantizedWeightSpec)
    return val


def test_quantized_weight_spec_cat_and_align_int8(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(31)
    act_scale = torch.tensor(0.25, dtype=torch.float32)
    i8_full = ConvRotInt8Tensor.from_hp(
        torch.randn((16, 128), dtype=torch.bfloat16, generator=gen),
        group_size=64,
        act_per_tensor_scale=act_scale,
    )
    i8_dyn_a = ConvRotInt8Tensor.from_hp(
        torch.randn((8, 128), dtype=torch.bfloat16, generator=gen), group_size=64
    )
    i8_dyn_b = ConvRotInt8Tensor.from_hp(
        torch.randn((8, 128), dtype=torch.bfloat16, generator=gen), group_size=64
    )
    i8_3d, _, _ = make_int8_experts(2, hidden_size=128, intermediate_size=64, seed=32)

    ckpt_path = tmp_path / "cat_align_int8.safetensors"
    ckpt = _save_quantized_ckpt(
        ckpt_path,
        {"i8_full": i8_full, "i8_a": i8_dyn_a, "i8_b": i8_dyn_b, "i8_3d": i8_3d},
    )

    # Static-scale split -> cat round-trips cleanly because split shares the FileTensor.
    i8_full_s = _as_spec(ckpt["i8_full"])
    rejoined = QuantizedWeightSpec.cat(i8_full_s.split(8, dim=0), dim=0)
    torch.testing.assert_close(rejoined.read_cpu().dequantize(), i8_full.dequantize(), rtol=0, atol=0)

    i8_a_s, i8_b_s, i8_3d_s = _as_spec(ckpt["i8_a"]), _as_spec(ckpt["i8_b"]), _as_spec(ckpt["i8_3d"])
    i8_cat = QuantizedWeightSpec.cat((i8_a_s, i8_b_s), dim=0)
    assert isinstance(i8_cat.storage["qdata"], FileTensor)
    assert isinstance(i8_cat.storage["scale"], FileTensor)
    assert i8_cat.align_storage_layout(i8_3d_s) is i8_cat
    torch.testing.assert_close(
        i8_cat.read_cpu().dequantize(),
        torch.cat((i8_dyn_a.dequantize(), i8_dyn_b.dequantize()), dim=0),
        rtol=0,
        atol=0,
    )

    # Zero-I/O cat, identity, & fast-fail validation after unlinking the checkpoint file.
    ckpt_path.unlink()
    i8_cat_unlinked = QuantizedWeightSpec.cat((i8_a_s, i8_b_s), dim=0)
    assert isinstance(i8_cat_unlinked.storage["qdata"], FileTensor)
    assert i8_cat_unlinked.shape == (16, 128)
    assert i8_a_s.align_storage_layout(i8_3d_s) is i8_a_s
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        i8_full_s.align_storage_layout(i8_3d_s)


def test_file_tensor_cat_zero_io_transforms_and_host_store(tmp_path: Path) -> None:
    """FileTensor.cat stays pure zero-I/O across files, supports slicing/HostStore/offload_tables."""
    t_a = torch.arange(12 * 32, dtype=torch.bfloat16).reshape(12, 32)
    t_b = torch.arange(1000, 1000 + 20 * 32, dtype=torch.bfloat16).reshape(20, 32)
    t_c = torch.arange(5000, 5000 + 8 * 32, dtype=torch.bfloat16).reshape(8, 32)
    p1, p2 = tmp_path / "f1.safetensors", tmp_path / "f2.safetensors"
    save_file({"a": t_a}, p1)
    save_file({"b": t_b, "c": t_c}, p2)
    idx1, idx2 = SafetensorsIndex.open(p1), SafetensorsIndex.open(p2)

    expected = torch.cat((t_a, t_b, t_c), dim=0)
    cat_sl = FileTensor.cat((idx1["a"], idx2["b"], idx2["c"]), dim=0)
    assert cat_sl.shape == expected.shape and cat_sl.dtype is expected.dtype and cat_sl.nbytes == expected.nbytes
    assert cat_sl.files == (p1, p2) and not cat_sl.is_contiguous
    assert FileTensor.cat((idx1["a"],), dim=0) == idx1["a"]
    assert torch.equal(cat_sl.read_cpu(), expected)

    # Chained reshape, dim=0 narrow/split/unbind, and dim=1 narrow across files.
    assert torch.equal(cat_sl.reshape(8, 5, 32).read_cpu(), expected.reshape(8, 5, 32))
    assert torch.equal(cat_sl.narrow(0, 10, 14).read_cpu(), expected.narrow(0, 10, 14))
    assert cat_sl.narrow(0, 0, 6).is_contiguous and torch.equal(
        cat_sl.narrow(0, 0, 6).read_cpu(), expected.narrow(0, 0, 6)
    )
    # Narrowing exclusively into the second file (idx2) resolves back to exact idx2["b"]!
    second_file_only = cat_sl.narrow(0, 12, 20)
    assert second_file_only == idx2["b"] and second_file_only.files == (p2,) and second_file_only.is_contiguous
    assert torch.equal(second_file_only.read_cpu(), t_b)
    assert torch.equal(cat_sl.narrow(1, 8, 16).read_cpu(), expected.narrow(1, 8, 16))
    assert torch.equal(
        cat_sl.narrow(1, 4, 20).narrow(1, 4, 12).read_cpu(),
        expected.narrow(1, 8, 12),
    )
    for part, ref in zip(cat_sl.split((15, 25), dim=0), expected.split((15, 25), dim=0), strict=True):
        assert torch.equal(part.read_cpu(), ref)
    for part, ref in zip(cat_sl.unbind(0), expected.unbind(0), strict=True):
        assert torch.equal(part.read_cpu(), ref)
    with pytest.raises(ValueError, match="max_bytes"):
        cat_sl.read_bytes(max_bytes=cat_sl.nbytes - 1)

    # Adjacent same-file slices coalesce back into exact original FileTensor & deduplicate in HostStore.
    rejoined_b = FileTensor.cat(idx2["b"].split(10, dim=0), dim=0)
    assert rejoined_b == idx2["b"] and rejoined_b.is_contiguous and torch.equal(rejoined_b.read_cpu(), t_b)

    # ModelLoader(offload_tables=...) accepts concatenated multi-file FileTensor directly.
    rt, host = make_fake_host(
        max_pinned_bytes=64 * 1024, max_pageable_bytes=64 * 1024, io_buffer_bytes=512
    )
    with torch.device("meta"):
        tbl_mod = torch.nn.Embedding(40, 32, dtype=torch.bfloat16)
    with ModelLoader(
        tbl_mod, {"weight": cat_sl}, store=host, device="cpu", offload_tables=(tbl_mod,)
    ) as tbl_loader:
        tbl_loader.load(max_vram_bytes=tbl_loader.min_vram_bytes)
        q_idx = torch.tensor([0, 11, 12, 31, 32, 39], dtype=torch.int64)
        assert torch.equal(lookup_rows(tbl_mod, tbl_loader, q_idx), expected[q_idx])
        tbl_loader.close()

    # HostStore cached + uncached bounce-ring streaming + clean clear_idle() eviction.
    wid = host._register_cached_file(cat_sl)
    assert host._register_cached_file(FileTensor.cat((idx1["a"], idx2["b"], idx2["c"]), dim=0)) == wid
    assert host._register_cached_file(rejoined_b) == host._register_cached_file(idx2["b"])
    assert host._register_cached_file(second_file_only) == host._register_cached_file(idx2["b"])
    dst = torch.empty(cat_sl.shape, dtype=cat_sl.dtype)
    host._synchronize_ticket(transfer_one(host, wid, dst, stream=1))
    assert torch.equal(dst, expected)
    host.clear_idle()
    assert host.stats.pinned_used_bytes == 0 and host.stats.pageable_used_bytes == 0

    host.set_budgets(0, 0)
    dst_uncached = torch.empty(cat_sl.shape, dtype=cat_sl.dtype)
    host._synchronize_ticket(transfer_one(host, wid, dst_uncached, stream=1))
    assert torch.equal(dst_uncached, expected)
    assert host.stats.pinned_used_bytes == 0 and host.stats.pageable_used_bytes == 0


def test_file_tensor_cat_unlinked_zero_io_and_validation(tmp_path: Path) -> None:
    """FileTensor.cat transforms stay pure zero-I/O after unlinking and reject invalid args."""
    p1, p2 = tmp_path / "f1.safetensors", tmp_path / "f2.safetensors"
    save_file({"a": torch.zeros((12, 32), dtype=torch.bfloat16)}, p1)
    save_file({"b": torch.ones((20, 32), dtype=torch.bfloat16)}, p2)
    idx1, idx2 = SafetensorsIndex.open(p1), SafetensorsIndex.open(p2)
    cat_sl = FileTensor.cat((idx1["a"], idx2["b"]), dim=0)

    p1.unlink()
    p2.unlink()
    lazy_cat = FileTensor.cat((idx1["a"], idx2["b"]), dim=0).narrow(1, 4, 16).reshape(-1)
    assert lazy_cat.shape == (32 * 16,)
    assert cat_sl.narrow(1, 0, 32) == cat_sl
    for bad_call, exc_type, match in (
        (lambda: FileTensor.cat((idx1["a"], idx2["b"]), dim=1), ValueError, "dim=0"),
        (lambda: FileTensor.cat([]), ValueError, "non-empty"),
        (lambda: cat_sl.split([2, 2], dim=0), ValueError, "split sizes sum"),
        (lambda: cat_sl.split([], dim=0), ValueError, "split sizes sum"),
        (lambda: cat_sl._raw.slice_contiguous_elements(0, [-2, -16]), OverflowError, "negative"),
        (lambda: cat_sl._raw.slice_strided_elements(0, 2, -2, 3, [6]), OverflowError, "negative"),
        (lambda: cat_sl._raw.slice_strided_elements(0, 2, 1, 3, [6]), ValueError, "stride"),
        (lambda: cat_sl._raw.slice_gather_elements([cat_sl.numel() + 1], [0], [0]), ValueError, "exceeds"),
    ):
        with pytest.raises(exc_type, match=match):
            bad_call()


def test_quantized_weight_spec_cat_sharded_same_offset_no_aliasing(tmp_path: Path) -> None:
    """Two shards in one index with identical slot offsets/layouts must never alias in cat()."""
    gen = torch.Generator().manual_seed(99)
    gate_w = ConvRotInt8Tensor.from_hp(torch.randn((8, 128), dtype=torch.bfloat16, generator=gen), group_size=64)
    up_w = ConvRotInt8Tensor.from_hp(torch.randn((8, 128), dtype=torch.bfloat16, generator=gen), group_size=64)

    shard_dir = tmp_path / "sharded_ckpt"
    shard_dir.mkdir()
    flat_g, meta_g = unfold_quantized_checkpoint({"w_01": gate_w})
    flat_u, meta_u = unfold_quantized_checkpoint({"w_02": up_w})
    s1 = "model-00001-of-00002.safetensors"
    s2 = "model-00002-of-00002.safetensors"
    save_file(flat_g, shard_dir / s1, metadata=meta_g)
    save_file(flat_u, shard_dir / s2, metadata=meta_u)
    weight_map = dict.fromkeys(flat_g, s1) | dict.fromkeys(flat_u, s2)
    index_path = shard_dir / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}))

    ckpt = open_checkpoint(index_path)
    gate_s, up_s = _as_spec(ckpt["w_01"]), _as_spec(ckpt["w_02"])
    g_q, u_q = gate_s.storage["qdata"], up_s.storage["qdata"]
    assert isinstance(g_q, FileTensor) and isinstance(u_q, FileTensor)
    assert g_q.files != u_q.files
    assert g_q.offset == u_q.offset and g_q.nbytes == u_q.nbytes and g_q.is_contiguous and u_q.is_contiguous
    assert g_q._raw.identity != u_q._raw.identity

    combined = QuantizedWeightSpec.cat((gate_s, up_s), dim=0)
    torch.testing.assert_close(
        combined.read_cpu().dequantize(),
        torch.cat((gate_w.dequantize(), up_w.dequantize()), dim=0),
        rtol=0,
        atol=0,
    )


def test_quantized_weight_spec_cat_and_align_trellis_and_rejections(tmp_path: Path) -> None:
    u_a = make_uniform_trellis(rows=8, cols=256, bytes_per_block=112, seed=33)
    u_b = make_uniform_trellis(rows=8, cols=256, bytes_per_block=112, seed=34)
    u_wide = make_uniform_trellis(rows=8, cols=256, bytes_per_block=128, seed=35)
    v_a = make_varrow_trellis(rows=8, cols=256, seed=36)
    u_3d, _, _ = make_uniform_trellis_experts(
        2, hidden_size=256, intermediate_size=256, bytes_per_block=112, seed=37
    )
    v_3d, _, _ = make_varrow_trellis_experts(2, hidden_size=256, intermediate_size=256, seed=38)
    i8_3d, _, _ = make_int8_experts(2, hidden_size=256, intermediate_size=64, seed=39)

    ckpt_path = tmp_path / "cat_align_trellis.safetensors"
    ckpt = _save_quantized_ckpt(
        ckpt_path,
        {"u_a": u_a, "u_b": u_b, "u_wide": u_wide, "v_a": v_a, "u_3d": u_3d, "v_3d": v_3d, "i8_3d": i8_3d},
    )
    u_a_s, u_b_s, u_w_s = _as_spec(ckpt["u_a"]), _as_spec(ckpt["u_b"]), _as_spec(ckpt["u_wide"])
    v_a_s, u_3d_s, v_3d_s = _as_spec(ckpt["v_a"]), _as_spec(ckpt["u_3d"]), _as_spec(ckpt["v_3d"])
    i8_3d_s = _as_spec(ckpt["i8_3d"])

    # Same-rate uniform Trellis cat stays uniform & disk-backed; aligning promotes zero-payload-I/O.
    u_cat = QuantizedWeightSpec.cat((u_a_s, u_b_s), dim=0)
    assert "row_offsets" not in u_cat.storage
    assert all(isinstance(v, FileTensor) for v in u_cat.storage.values())
    assert u_cat.align_storage_layout(u_3d_s) is u_cat
    u_promoted = u_cat.align_storage_layout(v_3d_s)
    assert u_promoted is not u_cat and "row_offsets" in u_promoted.storage
    assert isinstance(u_promoted.storage["bitstreams"], FileTensor)
    assert isinstance(u_promoted.storage["block_scales"], FileTensor)
    assert isinstance(u_promoted.storage["scale"], FileTensor)
    torch.testing.assert_close(
        u_promoted.read_cpu().dequantize(),
        torch.cat((u_a.dequantize(), u_b.dequantize()), dim=0),
        rtol=0,
        atol=0,
    )

    # Mixed-rate uniform Trellis cat promotes to variable-row with disk-backed bitstreams.
    mixed_cat = QuantizedWeightSpec.cat((u_a_s, u_w_s), dim=0)
    assert "row_offsets" in mixed_cat.storage and mixed_cat.align_storage_layout(v_3d_s) is mixed_cat
    assert isinstance(mixed_cat.storage["bitstreams"], FileTensor)
    torch.testing.assert_close(
        mixed_cat.read_cpu().dequantize(),
        torch.cat((u_a.dequantize(), u_wide.dequantize()), dim=0),
        rtol=0,
        atol=0,
    )

    # Direct FileTensor uniform -> variable-row promotion against QuantizedWeight target stays disk-backed.
    single_promoted = u_a_s.align_storage_layout(v_3d)
    assert "row_offsets" in single_promoted.storage
    assert isinstance(single_promoted.storage["bitstreams"], FileTensor)
    torch.testing.assert_close(single_promoted.read_cpu().dequantize(), u_a.dequantize(), rtol=0, atol=0)

    # Zero-payload-I/O cat, promotion, identity, & fast-fail validation AFTER unlinking checkpoint!
    ckpt_path.unlink()
    assert u_a_s.align_storage_layout(u_3d_s) is u_a_s
    assert v_a_s.align_storage_layout(v_3d_s) is v_a_s
    unlinked_promoted = u_a_s.align_storage_layout(v_3d_s)
    assert isinstance(unlinked_promoted.storage["bitstreams"], FileTensor)
    assert "row_offsets" in unlinked_promoted.storage
    unlinked_cat = QuantizedWeightSpec.cat((u_a_s, u_w_s), dim=0)
    assert isinstance(unlinked_cat.storage["bitstreams"], FileTensor)
    assert unlinked_cat.shape == (16, 256)

    for bad_call, exc_type, match in (
        (lambda: u_w_s.align_storage_layout(u_3d_s), ValueError, "uniform target"),
        (lambda: v_a_s.align_storage_layout(u_3d_s), ValueError, "variable-row weight to uniform target"),
        (lambda: u_a_s.align_storage_layout(i8_3d_s), ValueError, "matching weight format"),
        (
            lambda: u_a_s.align_storage_layout(torch.empty((8, 256))),  # type: ignore[arg-type]
            TypeError,
            "QuantizedWeightSpec or QuantizedWeight",
        ),
        (lambda: QuantizedWeightSpec.cat([]), ValueError, "non-empty sequence"),
        (
            lambda: QuantizedWeightSpec.cat([torch.empty((8, 256))]),  # type: ignore[list-item]
            TypeError,
            "QuantizedWeightSpec",
        ),
        (lambda: QuantizedWeightSpec.cat((u_a_s, u_b_s), dim=1), NotImplementedError, "dim=0"),
        (
            lambda: QuantizedWeightSpec.cat((u_a_s, i8_3d_s.unbind(0)[0]), dim=0),
            NotImplementedError,
            "cannot concatenate",
        ),
        (
            lambda: QuantizedWeightSpec.cat(
                (
                    QuantizedWeightSpec(
                        u_a_s.weight_type, u_a_s.storage, u_a_s.metadata, active_type=ConvRotInt8Tensor
                    ),
                    u_b_s,
                ),
                dim=0,
            ),
            ValueError,
            "active_type",
        ),
    ):
        with pytest.raises(exc_type, match=match):
            bad_call()


def _can_fuse_shared_generic(
    routed_gu: CheckpointValue,
    routed_dn: CheckpointValue,
    sh_gate: CheckpointValue,
    sh_up: CheckpointValue,
    sh_dn: CheckpointValue,
) -> bool:
    """Format-agnostic zero-I/O shared-expert fusibility probe (zero format imports)."""
    specs = (routed_gu, routed_dn, sh_gate, sh_up, sh_dn)
    if all(isinstance(v, QuantizedWeightSpec) for v in specs):
        assert isinstance(routed_gu, QuantizedWeightSpec) and isinstance(routed_dn, QuantizedWeightSpec)
        assert isinstance(sh_gate, QuantizedWeightSpec) and isinstance(sh_up, QuantizedWeightSpec)
        assert isinstance(sh_dn, QuantizedWeightSpec)
        try:
            gu_m = torch.cat((sh_gate.to_meta(), sh_up.to_meta()), dim=0).align_storage_layout(
                routed_gu.to_meta()
            )
            dn_m = sh_dn.to_meta().align_storage_layout(routed_dn.to_meta())
        except (TypeError, ValueError, NotImplementedError):
            return False
        return tuple(gu_m.shape) == routed_gu.shape[1:] and tuple(dn_m.shape) == routed_dn.shape[1:]
    return (
        not any(isinstance(v, QuantizedWeightSpec) for v in specs)
        and routed_gu.dtype is sh_gate.dtype is sh_up.dtype
        and routed_dn.dtype is sh_dn.dtype
        and (sh_gate.shape[0] + sh_up.shape[0], sh_gate.shape[1]) == routed_gu.shape[1:]
        and sh_dn.shape == routed_dn.shape[1:]
    )


def _build_fused_moe_weights(ckpt: dict[str, CheckpointValue]) -> dict[str, CheckpointValue]:
    routed_gu, routed_dn = ckpt["routed_gu"], ckpt["routed_dn"]
    sh_gate, sh_up, sh_dn = ckpt["sh_gate"], ckpt["sh_up"], ckpt["sh_dn"]
    assert _can_fuse_shared_generic(routed_gu, routed_dn, sh_gate, sh_up, sh_dn)
    sh_gu = cat_checkpoint_values((sh_gate, sh_up), dim=0)
    if isinstance(routed_gu, QuantizedWeightSpec):
        assert isinstance(routed_dn, QuantizedWeightSpec)
        assert isinstance(sh_gu, QuantizedWeightSpec) and isinstance(sh_dn, QuantizedWeightSpec)
        sh_gu = sh_gu.align_storage_layout(routed_gu)
        sh_dn = sh_dn.align_storage_layout(routed_dn)
    return {
        "gate_up": stack_checkpoint_values((*routed_gu.unbind(0), sh_gu)),
        "down": stack_checkpoint_values((*routed_dn.unbind(0), sh_dn)),
    }


def _make_moe_shell(num_slots: int, hidden: int, inter: int) -> torch.nn.Module:
    with torch.device("meta"):
        mod = torch.nn.Module()
        gu = torch.nn.Parameter(torch.empty((num_slots, 2 * inter, hidden), dtype=torch.bfloat16))
        dn = torch.nn.Parameter(torch.empty((num_slots, hidden, inter), dtype=torch.bfloat16))
        mod.register_parameter("gate_up", gu)
        mod.register_parameter("down", dn)
    return mod


@pytest.mark.parametrize("mode", ["int8", "trellis_uniform", "trellis_varrow_plus_uniform_shared"])
def test_e2e_format_agnostic_moe_slice_loader_fake(tmp_path: Path, mode: str) -> None:
    hidden, inter, num_routed = 256, 256, 3
    if mode == "int8":
        r_gu, r_dn, _ = make_int8_experts(num_routed, hidden_size=hidden, intermediate_size=inter, seed=41)
        gen = torch.Generator().manual_seed(42)
        sh_g: QuantizedWeight = ConvRotInt8Tensor.from_hp(
            torch.randn((inter, hidden), dtype=torch.bfloat16, generator=gen), group_size=64
        )
        sh_u: QuantizedWeight = ConvRotInt8Tensor.from_hp(
            torch.randn((inter, hidden), dtype=torch.bfloat16, generator=gen), group_size=64
        )
        sh_d: QuantizedWeight = ConvRotInt8Tensor.from_hp(
            torch.randn((hidden, inter), dtype=torch.bfloat16, generator=gen), group_size=64
        )
    elif mode == "trellis_uniform":
        r_gu, r_dn, _ = make_uniform_trellis_experts(
            num_routed, hidden_size=hidden, intermediate_size=inter, bytes_per_block=112, seed=43
        )
        sh_g = make_uniform_trellis(rows=inter, cols=hidden, bytes_per_block=112, seed=44)
        sh_u = make_uniform_trellis(rows=inter, cols=hidden, bytes_per_block=112, seed=45)
        sh_d = make_uniform_trellis(rows=hidden, cols=inter, bytes_per_block=112, seed=46)
    else:
        r_gu, r_dn, _ = make_varrow_trellis_experts(
            num_routed, hidden_size=hidden, intermediate_size=inter, seed=47
        )
        sh_g = make_uniform_trellis(rows=inter, cols=hidden, bytes_per_block=112, seed=48)
        sh_u = make_uniform_trellis(rows=inter, cols=hidden, bytes_per_block=112, seed=49)
        sh_d = make_uniform_trellis(rows=hidden, cols=inter, bytes_per_block=112, seed=50)

    ckpt = _save_quantized_ckpt(
        tmp_path / f"moe_{mode}.safetensors",
        {"routed_gu": r_gu, "routed_dn": r_dn, "sh_gate": sh_g, "sh_up": sh_u, "sh_dn": sh_d},
    )
    weights = _build_fused_moe_weights(ckpt)
    mod = _make_moe_shell(num_routed + 1, hidden, inter)

    _, host = make_fake_host()
    loader = ModelLoader(
        mod, weights, store=host, device="cpu", offload_slices=(mod,), resident_slices=(num_routed,)
    )
    loader.load()
    try:
        passes = list(stream_slices(mod, loader, torch.tensor([0, 1, 2, num_routed], dtype=torch.int32)))
        views = passes[0][0]
        assert tuple(views["gate_up"].shape) == (num_routed + 1, 2 * inter, hidden)
        assert tuple(views["down"].shape) == (num_routed + 1, hidden, inter)
        gu_deq = views["gate_up"].dequantize()  # type: ignore[operator]
        dn_deq = views["down"].dequantize()  # type: ignore[operator]
        torch.testing.assert_close(gu_deq[:num_routed], r_gu.dequantize(), rtol=0, atol=0)
        torch.testing.assert_close(dn_deq[:num_routed], r_dn.dequantize(), rtol=0, atol=0)
        torch.testing.assert_close(
            gu_deq[num_routed], torch.cat((sh_g.dequantize(), sh_u.dequantize()), dim=0), rtol=0, atol=0
        )
        torch.testing.assert_close(dn_deq[num_routed], sh_d.dequantize(), rtol=0, atol=0)
    finally:
        loader.close()


def _as_single_slot_3d(w: QuantizedWeight) -> QuantizedWeight:
    storage, meta = w.as_storage()
    return type(w).from_storage({k: v.unsqueeze(0) for k, v in storage.items()}, meta)


@GPU
@pytest.mark.parametrize("mode", ["int8", "trellis_varrow_plus_uniform_shared"])
def test_e2e_format_agnostic_moe_slice_loader_gpu_parity(tmp_path: Path, mode: str) -> None:
    hidden, inter, num_routed = 256, 256, 3
    if mode == "int8":
        r_gu, r_dn, _ = make_int8_experts(num_routed, hidden_size=hidden, intermediate_size=inter, seed=61)
        gen = torch.Generator().manual_seed(62)
        sh_g: QuantizedWeight = ConvRotInt8Tensor.from_hp(
            torch.randn((inter, hidden), dtype=torch.bfloat16, generator=gen), group_size=64
        )
        sh_u: QuantizedWeight = ConvRotInt8Tensor.from_hp(
            torch.randn((inter, hidden), dtype=torch.bfloat16, generator=gen), group_size=64
        )
        sh_d: QuantizedWeight = ConvRotInt8Tensor.from_hp(
            torch.randn((hidden, inter), dtype=torch.bfloat16, generator=gen), group_size=64
        )
    else:
        r_gu, r_dn, _ = make_varrow_trellis_experts(
            num_routed, hidden_size=hidden, intermediate_size=inter, seed=63
        )
        sh_g = make_uniform_trellis(rows=inter, cols=hidden, bytes_per_block=112, seed=64)
        sh_u = make_uniform_trellis(rows=inter, cols=hidden, bytes_per_block=112, seed=65)
        sh_d = make_uniform_trellis(rows=hidden, cols=inter, bytes_per_block=112, seed=66)

    ckpt = _save_quantized_ckpt(
        tmp_path / f"moe_gpu_{mode}.safetensors",
        {"routed_gu": r_gu, "routed_dn": r_dn, "sh_gate": sh_g, "sh_up": sh_u, "sh_dn": sh_d},
    )
    weights = _build_fused_moe_weights(ckpt)
    mod = _make_moe_shell(num_routed + 1, hidden, inter)

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=64 * 1024 * 1024)
    loader = ModelLoader(
        mod, weights, store=host, device="cuda", offload_slices=(mod,), resident_slices=(num_routed,)
    )
    loader.load()
    try:
        x = torch.randn((2, hidden), device="cuda", dtype=torch.bfloat16) * 0.1
        routed_ids = torch.tensor([[0], [2]], device="cuda", dtype=torch.int32)
        routed_w = torch.tensor([[0.6], [0.4]], device="cuda", dtype=torch.bfloat16)
        topk_ids = torch.tensor([[0, num_routed], [2, num_routed]], device="cuda", dtype=torch.int32)
        topk_weights = torch.tensor([[0.6, 1.0], [0.4, 1.0]], device="cuda", dtype=torch.bfloat16)

        def _run_moe(ids_t: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for views, ids_p, smap, acc in stream_slices(mod, loader, ids_t):
                moe_ffn(x, views["gate_up"], views["down"], ids_p, w_t, expert_to_slot=smap, out=out, accumulate=acc)
            return out

        with torch.inference_mode():
            routed_cached = _run_moe(routed_ids, routed_w)
            routed_ref = moe_ffn(x, r_gu.to("cuda"), r_dn.to("cuda"), routed_ids, routed_w)
            assert torch.equal(routed_cached, routed_ref)

            sh_gu_2d = torch.cat((sh_g, sh_u), dim=0)
            sh_gu_1s = _as_single_slot_3d(sh_gu_2d).to("cuda")
            sh_dn_1s = _as_single_slot_3d(sh_d).to("cuda")
            sh_ids = torch.full((2, 1), num_routed, device="cuda", dtype=torch.int32)
            sh_w = torch.ones((2, 1), device="cuda", dtype=torch.bfloat16)
            sh_cached = _run_moe(sh_ids, sh_w)
            sh_ref = moe_ffn(x, sh_gu_1s, sh_dn_1s, torch.zeros_like(sh_ids), sh_w)
            assert torch.equal(sh_cached, sh_ref)

            fused_out = _run_moe(topk_ids, topk_weights)
            ref_sum = routed_ref.float() + sh_ref.float()
            tol = 0.02 * (routed_ref.float().abs() + sh_ref.float().abs()) + 1e-2
            assert bool(((fused_out.float() - ref_sum).abs() <= tol).all())
    finally:
        loader.close()


def test_model_loader_concat_unload_evicts_all_host_ram(tmp_path: Path) -> None:
    """Concatenated FileTensor & QuantizedWeightSpec stream cleanly in ModelLoader and evict to 0 RAM."""
    gen = torch.Generator().manual_seed(77)
    dense_a = torch.randn((8, 64), dtype=torch.bfloat16, generator=gen)
    dense_b = torch.randn((8, 64), dtype=torch.bfloat16, generator=gen)
    q_a = ConvRotInt8Tensor.from_hp(torch.randn((8, 128), dtype=torch.bfloat16, generator=gen), group_size=64)
    q_b = ConvRotInt8Tensor.from_hp(torch.randn((8, 128), dtype=torch.bfloat16, generator=gen), group_size=64)

    p1, p2 = tmp_path / "m1.safetensors", tmp_path / "m2.safetensors"
    ckpt1 = _save_quantized_ckpt(p1, {"dense_a": dense_a, "q_a": q_a})
    ckpt2 = _save_quantized_ckpt(p2, {"dense_b": dense_b, "q_b": q_b})
    da, db = ckpt1["dense_a"], ckpt2["dense_b"]
    assert isinstance(da, FileTensor) and isinstance(db, FileTensor)
    qa, qb = _as_spec(ckpt1["q_a"]), _as_spec(ckpt2["q_b"])

    cat_dense = FileTensor.cat((da, db), dim=0)
    cat_quant = QuantizedWeightSpec.cat((qa, qb), dim=0)
    assert isinstance(cat_quant.storage["qdata"], FileTensor)

    with torch.device("meta"):
        model = torch.nn.Module()
        model.dense = torch.nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)
        model.quant = torch.nn.Linear(128, 16, bias=False, dtype=torch.bfloat16)

    _, host = make_fake_host()
    loader = ModelLoader(
        model,
        {"dense.weight": cat_dense, "quant.weight": cat_quant},
        store=host,
        device="cpu",
    )
    loader.load()
    assert torch.equal(model.dense.weight, torch.cat((dense_a, dense_b), dim=0))
    assert isinstance(model.quant.weight, ConvRotInt8Tensor)
    torch.testing.assert_close(
        model.quant.weight.dequantize(),
        torch.cat((q_a.dequantize(), q_b.dequantize()), dim=0),
        rtol=0,
        atol=0,
    )

    loader.unload()
    host.clear_idle()
    assert host.stats.pinned_used_bytes == 0
    assert host.stats.pageable_used_bytes == 0

    loader.load()
    assert torch.equal(model.dense.weight, torch.cat((dense_a, dense_b), dim=0))
    torch.testing.assert_close(
        model.quant.weight.dequantize(),
        torch.cat((q_a.dequantize(), q_b.dequantize()), dim=0),
        rtol=0,
        atol=0,
    )
    loader.unload()


def test_inference_mode_and_shared_storage_tensor_cat(tmp_path: Path) -> None:
    """cat/align/read_cpu stay non-inference under torch.inference_mode, and shared-storage scales match."""
    gen = torch.Generator().manual_seed(81)
    shared_act = torch.tensor(0.25, dtype=torch.float32)
    i8_a = ConvRotInt8Tensor.from_hp(
        torch.randn((8, 128), dtype=torch.bfloat16, generator=gen),
        group_size=64,
        act_per_tensor_scale=shared_act,
    )
    i8_b = ConvRotInt8Tensor.from_hp(
        torch.randn((8, 128), dtype=torch.bfloat16, generator=gen),
        group_size=64,
        act_per_tensor_scale=shared_act.detach().view(()),
    )
    sp_a, sp_b = QuantizedWeightSpec.from_weight(i8_a), QuantizedWeightSpec.from_weight(i8_b)
    combined = QuantizedWeightSpec.cat((sp_a, sp_b), dim=0)
    torch.testing.assert_close(
        combined.read_cpu().dequantize(),
        torch.cat((i8_a.dequantize(), i8_b.dequantize()), dim=0),
        rtol=0,
        atol=0,
    )

    u_a = make_uniform_trellis(rows=8, cols=256, bytes_per_block=112, seed=82)
    u_w = make_uniform_trellis(rows=8, cols=256, bytes_per_block=128, seed=83)
    v_3d, _, _ = make_varrow_trellis_experts(2, hidden_size=256, intermediate_size=256, seed=84)
    ckpt = _save_quantized_ckpt(tmp_path / "inf_mode.safetensors", {"u_a": u_a, "u_w": u_w, "v_3d": v_3d})
    u_a_s, u_w_s, v_3d_s = _as_spec(ckpt["u_a"]), _as_spec(ckpt["u_w"]), _as_spec(ckpt["v_3d"])
    with torch.inference_mode():
        cat_sp = QuantizedWeightSpec.cat((u_a_s, u_w_s), dim=0)
        aligned_sp = u_a_s.align_storage_layout(v_3d_s)
        cpu_w = u_a_s.read_cpu()
        narrow_sp = sp_a.narrow(0, 0, 4)
        split_sp = sp_a.split(4, dim=0)[0]
        unbind_sp = QuantizedWeightSpec.from_weight(v_3d).unbind(0)[0]
    ro_cat = cat_sp.storage["row_offsets"]
    ro_align = aligned_sp.storage["row_offsets"]
    assert isinstance(ro_cat, torch.Tensor) and not ro_cat.is_inference()
    assert isinstance(ro_align, torch.Tensor) and not ro_align.is_inference()
    assert not cpu_w.is_inference()
    for derived in (narrow_sp, split_sp, unbind_sp):
        for slot in derived.storage.values():
            assert isinstance(slot, torch.Tensor) and not slot.is_inference()

    if torch.cuda.is_available():
        cuda_act = torch.tensor(0.25, dtype=torch.float32, device="cuda")
        c_a = ConvRotInt8Tensor.from_hp(
            torch.randn((8, 128), dtype=torch.bfloat16, device="cuda"),
            group_size=64,
            act_per_tensor_scale=cuda_act,
        )
        c_b = ConvRotInt8Tensor.from_hp(
            torch.randn((8, 128), dtype=torch.bfloat16, device="cuda"),
            group_size=64,
            act_per_tensor_scale=cuda_act,
        )
        c_cat = QuantizedWeightSpec.cat(
            (QuantizedWeightSpec.from_weight(c_a), QuantizedWeightSpec.from_weight(c_b)), dim=0
        )
        assert all(
            isinstance(v, torch.Tensor) and v.device.type == "cpu" for v in c_cat.storage.values()
        )


def test_file_tensor_stack_and_checkpoint_value_helpers(tmp_path: Path) -> None:
    """Zero-I/O FileTensor.stack and format-agnostic cat_checkpoint_values / stack_checkpoint_values."""
    t0 = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
    t1 = torch.arange(24, 48, dtype=torch.bfloat16).reshape(4, 6)
    save_file({"a": t0}, tmp_path / "st0.safetensors")
    save_file({"b": t1}, tmp_path / "st1.safetensors")
    s0 = SafetensorsIndex.open(tmp_path / "st0.safetensors")["a"]
    s1 = SafetensorsIndex.open(tmp_path / "st1.safetensors")["b"]

    stacked_fs = FileTensor.stack([s0, s1], dim=0)
    assert isinstance(stacked_fs, FileTensor) and stacked_fs.shape == (2, 4, 6)
    assert torch.equal(stacked_fs.read_cpu(), torch.stack([t0, t1], dim=0))
    assert torch.equal(FileTensor.stack([s0, s1], dim=-3).read_cpu(), torch.stack([t0, t1], dim=0))
    with pytest.raises(ValueError, match="dim=0"):
        FileTensor.stack([s0, s1], dim=1)
    with pytest.raises(ValueError, match="non-empty"):
        FileTensor.stack([])

    assert isinstance(stack_checkpoint_values([s0, s1], dim=0), FileTensor)
    assert isinstance(cat_checkpoint_values([s0, s1], dim=0), FileTensor)
    mixed_dense = stack_checkpoint_values([s0, t1], dim=0)
    assert isinstance(mixed_dense, torch.Tensor) and torch.equal(mixed_dense, torch.stack([t0, t1], dim=0))
    with pytest.raises(ValueError, match="non-empty"):
        stack_checkpoint_values([])


def test_3d_quantized_cat_stack_and_checkpoint_helpers(tmp_path: Path) -> None:
    """Zero-I/O 3-D QuantizedWeightSpec.cat/stack for uniform+varrow Trellis and INT8 + helpers."""
    hidden, inter = 256, 256
    routed_u, _, _ = make_uniform_trellis_experts(3, hidden_size=hidden, intermediate_size=inter, seed=91)
    shared_v_3d, _, _ = make_varrow_trellis_experts(1, hidden_size=hidden, intermediate_size=inter, seed=92)
    shared_v_2d = QuantizedWeightSpec.from_weight(shared_v_3d).unbind(0)[0].read_cpu()
    routed_i8, _, _ = make_int8_experts(2, hidden_size=hidden, intermediate_size=inter, seed=93)
    shared_i8 = QuantizedWeightSpec.from_weight(routed_i8).unbind(0)[0].read_cpu()

    ckpt = _save_quantized_ckpt(
        tmp_path / "moe_stack_cat.safetensors",
        {"routed_u": routed_u, "shared_v": shared_v_2d, "routed_i8": routed_i8, "shared_i8": shared_i8},
    )
    sp_routed_u, sp_shared_v = _as_spec(ckpt["routed_u"]), _as_spec(ckpt["shared_v"])
    sp_routed_i8, sp_shared_i8 = _as_spec(ckpt["routed_i8"]), _as_spec(ckpt["shared_i8"])

    shared_v_3d_spec = QuantizedWeightSpec.stack([sp_shared_v], dim=0)
    assert shared_v_3d_spec.shape == (1, 2 * inter, hidden)
    assert isinstance(shared_v_3d_spec.storage["bitstreams"], FileTensor)

    combined_trellis = QuantizedWeightSpec.cat([sp_routed_u, shared_v_3d_spec], dim=0)
    assert combined_trellis.shape == (4, 2 * inter, hidden)
    assert isinstance(combined_trellis.storage["bitstreams"], FileTensor)
    assert torch.equal(
        combined_trellis.read_cpu().dequantize(),
        torch.cat([routed_u.dequantize(), shared_v_2d.dequantize().unsqueeze(0)], dim=0),
    )
    unbound = combined_trellis.unbind(0)
    assert len(unbound) == 4 and torch.equal(unbound[3].read_cpu().dequantize(), shared_v_2d.dequantize())

    stacked_i8 = QuantizedWeightSpec.stack([sp_shared_i8, sp_shared_i8], dim=0)
    assert stacked_i8.shape == (2, 2 * inter, hidden) and isinstance(stacked_i8.storage["qdata"], FileTensor)
    cat_i8 = QuantizedWeightSpec.cat([sp_routed_i8, stacked_i8], dim=-3)
    assert cat_i8.shape == (4, 2 * inter, hidden)

    with pytest.raises(NotImplementedError, match="dim=0"):
        QuantizedWeightSpec.cat([sp_routed_i8, stacked_i8], dim=1)
    with pytest.raises(NotImplementedError, match="2-D"):
        QuantizedWeightSpec.stack([sp_routed_i8], dim=0)
    with pytest.raises(ValueError, match=r"same rank|ndim"):
        QuantizedWeightSpec.cat([sp_routed_i8, sp_shared_i8], dim=0)

    qw_stacked = stack_checkpoint_values([shared_i8, shared_i8], dim=0)
    assert isinstance(qw_stacked, ConvRotInt8Tensor) and qw_stacked.shape == (2, 2 * inter, hidden)
    qw_cat = cat_checkpoint_values([routed_i8, qw_stacked], dim=0)
    assert isinstance(qw_cat, ConvRotInt8Tensor) and qw_cat.shape == (4, 2 * inter, hidden)
    mixed_q = cat_checkpoint_values([sp_routed_u, shared_v_2d.unsqueeze(0)], dim=0)
    assert isinstance(mixed_q, QuantizedWeightSpec) and mixed_q.shape == (4, 2 * inter, hidden)
    with pytest.raises(TypeError, match="mix quantized and dense"):
        cat_checkpoint_values([sp_routed_i8, torch.zeros((4, 6))], dim=0)
