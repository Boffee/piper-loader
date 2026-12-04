"""Tests for FileSlice.reshape, dim=0/dim=1 slicing, and format-agnostic QuantizedSpec sharding."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from piper_kernels.weights import (
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    shard_quantized_weight,
)
from torch import nn

from piper_loader import (
    Adapter,
    CheckpointError,
    FileSlice,
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedSpec,
    SafetensorsIndex,
    TicketRing,
)
from piper_loader.checkpoint import MAX_CPU_VALIDATED_SLOT_BYTES
from piper_loader.host_store import tensor_to_bytes

_DTYPE_TO_ST: dict[torch.dtype, str] = {
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
}


def _write_safetensors(
    path: Path,
    tensors: dict[str, torch.Tensor],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        contig = tensor.detach().cpu().contiguous()
        raw = tensor_to_bytes(contig)
        end = offset + len(raw)
        header[name] = {
            "dtype": _DTYPE_TO_ST[contig.dtype],
            "shape": list(contig.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


def _spec_from_index(
    idx: SafetensorsIndex,
    prefix: str,
    wrapper_type: type[torch.Tensor],
    slot_names: tuple[str, ...],
    metadata: dict[str, object],
    *,
    active_type: type[torch.Tensor] | None = None,
) -> QuantizedSpec:
    return QuantizedSpec(
        wrapper_type=wrapper_type,
        storage={name: idx[f"{prefix}.{name}"] for name in slot_names},
        metadata=metadata,
        active_type=active_type,
    )


def _materialize_spec_via_host(host: HostStore, spec: QuantizedSpec) -> torch.Tensor:
    bufs: dict[str, torch.Tensor] = {}
    for name, src in spec.storage.items():
        wid = host.register_cached(src)
        shape = src.shape if isinstance(src, FileSlice) else tuple(src.shape)
        bufs[name] = host.read_cpu_tensor(wid, dtype=src.dtype, shape=shape)
    return spec.wrapper_type.from_storage(bufs, dict(spec.metadata))


def _make_uniform_trellis(rows: int = 32, cols: int = 1024, seed: int = 1) -> ConvRotTrellisTensor:
    gen = torch.Generator().manual_seed(seed)
    blocks_per_row = cols // 256
    return ConvRotTrellisTensor.from_quantized(
        bitstreams=torch.randint(0, 256, (rows, blocks_per_row, 128), dtype=torch.uint8, generator=gen),
        block_scales=torch.randint(1, 200, (rows, blocks_per_row), dtype=torch.uint8, generator=gen),
        scale=torch.rand((rows, 1), dtype=torch.float32, generator=gen) + 0.1,
        block_size=256,
        group_size=64,
    )


def _make_varrow_trellis(rows: int = 32, cols: int = 1024, seed: int = 2) -> ConvRotTrellisTensor:
    gen = torch.Generator().manual_seed(seed)
    blocks_per_row = cols // 256
    # Mix 2-bpw (64 B/block), 3-bpw (96 B/block), and 4-bpw (128 B/block) across rows.
    pattern = [64, 96, 128]
    widths = torch.tensor([pattern[i % len(pattern)] for i in range(rows)], dtype=torch.int32)
    row_offsets = torch.zeros(rows + 1, dtype=torch.int32)
    row_offsets[1:] = torch.cumsum(widths, dim=0)
    total_bytes = int(row_offsets[-1].item()) * blocks_per_row
    return ConvRotTrellisTensor.from_quantized(
        bitstreams=torch.randint(0, 256, (total_bytes,), dtype=torch.uint8, generator=gen),
        block_scales=torch.randint(1, 200, (rows, blocks_per_row), dtype=torch.uint8, generator=gen),
        scale=torch.rand((rows, 1), dtype=torch.float32, generator=gen) + 0.1,
        row_offsets=row_offsets,
        block_size=256,
        group_size=64,
    )


def _assert_quantized_storage_parity(actual: torch.Tensor, expected: torch.Tensor) -> None:
    sa, ma = getattr(actual, "as_storage")()  # noqa: B009
    se, me = getattr(expected, "as_storage")()  # noqa: B009
    assert ma == me
    assert set(sa) == set(se)
    assert tuple(actual.shape) == tuple(expected.shape)
    for name in se:
        if name == "row_offsets":
            # row_slice_plan preserves unshifted row_offsets[start:end+1] for zero-copy disk reads;
            # ConvRotTrellisTensor natively subtracts row_offsets[0].
            assert torch.equal(sa[name] - sa[name][0], se[name] - se[name][0])
        else:
            assert torch.equal(sa[name], se[name]), f"slot {name!r} mismatch"
    if hasattr(actual, "validate_cpu_slots") and "row_offsets" in sa:
        getattr(actual, "validate_cpu_slots")({"row_offsets": sa["row_offsets"].cpu()})  # noqa: B009


def test_fileslice_reshape_metadata_only(tmp_path: Path) -> None:
    t = torch.arange(64, dtype=torch.bfloat16).reshape(16, 4, 1, 1)
    ckpt = tmp_path / "vae.safetensors"
    _write_safetensors(ckpt, {"conv.weight": t, "scalar": torch.tensor([7.0], dtype=torch.float32)})
    idx = SafetensorsIndex.open(ckpt)
    sl = idx["conv.weight"]

    # Both tuple and varargs reshape + -1 inference preserve exact byte layout with zero I/O.
    r1 = sl.reshape(16, 4)
    r2 = sl.reshape((16, -1))
    r3 = sl.reshape(-1)
    assert r1.shape == (16, 4)
    assert r2.shape == (16, 4)
    assert r3.shape == (64,)
    assert r1.offset == sl.offset and r1.nbytes == sl.nbytes and r1.is_contiguous
    assert r1._raw.layout_key() == sl._raw.layout_key()
    assert torch.equal(r1.read_cpu(), t.reshape(16, 4))
    assert torch.equal(r2.read_cpu(), t.reshape(16, 4))
    assert torch.equal(r3.read_cpu(), t.reshape(-1))

    # 0-D scalar reshape and empty reshape.
    sc = idx["scalar"].reshape(())
    assert sc.shape == () and sc.ndim == 0 and float(sc.read_cpu().item()) == 7.0
    empty = sl.narrow(0, 0, 0).reshape(-1, 2)
    assert empty.shape == (0, 2) and empty.nbytes == 0

    # Validation errors.
    with pytest.raises(TypeError):
        sl.reshape()
    with pytest.raises(TypeError):
        sl.reshape(True, 64)
    with pytest.raises(ValueError, match="cannot reshape"):
        sl.reshape(15, 4)
    with pytest.raises(ValueError, match="at most one"):
        sl.reshape(-1, -1)
    with pytest.raises(ValueError, match="invalid reshape dimension"):
        sl.reshape(-2, 32)
    with pytest.raises(ValueError, match="another dimension is 0"):
        sl.narrow(0, 0, 0).reshape(-1, 0)

    # Load reshaped slice directly through ModelLoader (e.g., VAE 1x1 conv -> Linear).
    lin = nn.Linear(4, 16, bias=False, dtype=torch.bfloat16, device="meta")
    host = HostStore(GpuRuntime.fake(), max_pinned_bytes=1 << 20, max_private_bytes=0)
    loader = ModelLoader(lin, {"weight": sl.reshape(16, 4)}, host=host, device="cpu")
    loader.load()
    assert torch.equal(lin.weight.detach(), t.reshape(16, 4))


def test_fileslice_dim0_and_dim1_narrow_split_and_chaining(tmp_path: Path) -> None:
    bf16 = torch.arange(16 * 24, dtype=torch.int32).to(torch.bfloat16).reshape(16, 24)
    fp16 = torch.arange(4 * 6 * 8, dtype=torch.int32).to(torch.float16).reshape(4, 6, 8)
    ckpt = tmp_path / "dense.safetensors"
    _write_safetensors(ckpt, {"w2": bf16, "w3": fp16})
    idx = SafetensorsIndex.open(ckpt)
    w2 = idx["w2"]
    w3 = idx["w3"]

    # dim=1 split with tuple and int chunk sizes (including remainder) & negative dim=-1.
    c0, c1 = w2.split((10, 14), dim=1)
    assert c0.shape == (16, 10) and not c0.is_contiguous
    assert c1.shape == (16, 14) and not c1.is_contiguous
    assert torch.equal(c0.read_cpu(), bf16[:, :10])
    assert torch.equal(c1.read_cpu(), bf16[:, 10:])

    chunks = w2.split(10, dim=-1)
    assert [c.shape for c in chunks] == [(16, 10), (16, 10), (16, 4)]
    assert torch.equal(torch.cat([c.read_cpu() for c in chunks], dim=1), bf16)

    # Degenerate dim=1 cases collapse to contiguous, and zero-length read_cpu works!
    assert w2.narrow(1, 0, 24).is_contiguous
    assert w2.narrow(0, 3, 1).narrow(1, 5, 7).is_contiguous
    empty_d0 = w2.narrow(0, 0, 0)
    empty_d1 = w2.narrow(1, 4, 0)
    assert empty_d0.is_contiguous and empty_d1.is_contiguous
    assert empty_d0.read_cpu().shape == (0, 24) and empty_d0.read_cpu().dtype == torch.bfloat16
    assert empty_d1.read_cpu().shape == (16, 0) and empty_d1.read_cpu().dtype == torch.bfloat16

    # Chaining dim=0 <-> dim=1 and dim=1 -> dim=1.
    a = w2.narrow(1, 4, 12).narrow(0, 2, 6)
    b = w2.narrow(0, 2, 6).narrow(1, 4, 12)
    assert a._raw.layout_key() == b._raw.layout_key()
    assert torch.equal(a.read_cpu(), bf16[2:8, 4:16])
    assert torch.equal(b.read_cpu(), bf16[2:8, 4:16])
    sub = w2.narrow(1, 4, 12).narrow(1, 3, 5)
    assert torch.equal(sub.read_cpu(), bf16[:, 7:12])

    # Reshape after dim=1: dim=0 stays exact, non-chunk-aligned dim=1 fails loudly.
    r_strided = c0.reshape(8, 20)
    assert torch.equal(r_strided.read_cpu(), bf16[:, :10].reshape(8, 20))
    assert torch.equal(r_strided.narrow(0, 2, 3).read_cpu(), bf16[:, :10].reshape(8, 20)[2:5])
    with pytest.raises(ValueError, match="does not align"):
        r_strided.narrow(1, 2, 6)

    # 3-D slicing on dim=1 and dim=2.
    s3_d1 = w3.narrow(1, 2, 3)
    s3_d2 = w3.narrow(2, 1, 5)
    assert torch.equal(s3_d1.read_cpu(), fp16[:, 2:5, :])
    assert torch.equal(s3_d2.read_cpu(), fp16[:, :, 1:6])

    # Validation errors.
    with pytest.raises(ValueError, match="start must be >= 0"):
        w2.narrow(0, -1, 2)
    with pytest.raises(ValueError, match="length must be >= 0"):
        w2.narrow(1, 0, -1)
    with pytest.raises(ValueError, match="out of range"):
        w2.narrow(3, 0, 1)
    with pytest.raises(TypeError):
        w2.narrow(True, 0, 1)


def test_host_store_cache_key_multi_window_bounce_and_packed_record(tmp_path: Path) -> None:
    small = torch.arange(16 * 16, dtype=torch.int16).reshape(16, 16)
    # > 4 MiB matrix so dim=1 column slice spans multiple 4 MiB sequential windows.
    big = torch.arange(1200 * 2048, dtype=torch.int32).remainder(32767).to(torch.int16).reshape(1200, 2048)
    ckpt = tmp_path / "cache_test.safetensors"
    _write_safetensors(ckpt, {"small": small, "big": big})
    idx = SafetensorsIndex.open(ckpt)

    # Same file_id, same start offset, same nbytes (256 B), DIFFERENT layouts!
    d0 = idx["small"].narrow(0, 0, 8)
    d1 = idx["small"].narrow(1, 0, 8)
    assert d0.offset == d1.offset and d0.nbytes == d1.nbytes
    assert d0._raw.layout_key() != d1._raw.layout_key()

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_private_bytes=0, enable_direct_io=True)
    tickets = TicketRing(rt)

    wid0 = host.register_cached(d0)
    wid1 = host.register_cached(d1)
    assert wid0 != wid1
    assert torch.equal(host.read_cpu_tensor(wid0, dtype=d0.dtype, shape=d0.shape), small[:8, :])
    assert torch.equal(host.read_cpu_tensor(wid1, dtype=d1.dtype, shape=d1.shape), small[:, :8])
    wid_empty = host.register_cached(idx["small"].narrow(1, 0, 0))
    empty_t = host.read_cpu_tensor(wid_empty, dtype=torch.int16, shape=(16, 0))
    assert empty_t.shape == (16, 0) and empty_t.dtype == torch.int16

    # Tied-weight equivalence must reject dim=0 vs dim=1 reshaped to the same shape.
    class TiedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            p = nn.Parameter(torch.empty(128, dtype=torch.int16, device="meta"), requires_grad=False)
            self.a = p
            self.b = p

    with pytest.raises(ValueError, match="distinct weight sources"):
        ModelLoader(
            TiedNet(),
            {"a": d0.reshape(128), "b": d1.reshape(128)},
            host=host,
            device="cpu",
        )

    # Multi-window (> 4 MiB) strided transfer: 1 contiguous H2D DMA after compacting into Tier 2a!
    big_col = idx["big"].narrow(1, 512, 1024)
    wid_big = host.register_cached(big_col)
    dst_big = torch.empty(big_col.shape, dtype=big_col.dtype)
    h2d_before = rt.fake_stats()["h2d_calls"]
    host.transfer_to_tensor(wid_big, dst_big, stream=1, tickets=tickets, cache_in_ram=True)
    assert rt.fake_stats()["h2d_calls"] - h2d_before == 1
    assert torch.equal(dst_big, big[:, 512:1536])

    # Uncached bounce transfer on strided FileSlice (cache_in_ram=False) does not add Tier 2a entry.
    t2a_before = host.stats.tier2a_entries
    wid_uncached = host.register(idx["small"].narrow(1, 8, 8))
    dst_uncached = torch.empty((16, 8), dtype=torch.int16)
    host.transfer_to_tensor(wid_uncached, dst_uncached, stream=1, tickets=tickets, cache_in_ram=False)
    assert torch.equal(dst_uncached, small[:, 8:])
    assert host.stats.tier2a_entries == t2a_before

    # PackedRecord with a strided FileSlice field transfers in 1 single H2D DMA.
    col_slice = idx["small"].narrow(1, 4, 8)  # 16 * 8 * 2 = 256 bytes
    rec_id = host.register_packed_record(512, [(0, col_slice), (256, d0)])
    rec_dst = torch.empty(512, dtype=torch.uint8)
    h2d_before = rt.fake_stats()["h2d_calls"]
    host.transfer_to_tensor(rec_id, rec_dst, stream=1, tickets=tickets, cache_in_ram=True)
    assert rt.fake_stats()["h2d_calls"] - h2d_before == 1
    assert torch.equal(rec_dst[:256].view(torch.int16).reshape(16, 8), small[:, 4:12])
    assert torch.equal(rec_dst[256:].view(torch.int16).reshape(8, 16), small[:8, :])


def test_quantized_spec_slicing_cpu_parity_all_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(42)
    w_hp = torch.randn(32, 256, dtype=torch.bfloat16)
    q_int8 = ConvRotInt8Tensor.from_hp(w_hp, group_size=64)
    q_tru = _make_uniform_trellis(rows=32, cols=1024, seed=1)
    q_trv = _make_varrow_trellis(rows=32, cols=1024, seed=2)

    all_tensors: dict[str, torch.Tensor] = {}
    meta_map: dict[str, tuple[type[torch.Tensor], tuple[str, ...], dict[str, object], torch.Tensor]] = {}
    for prefix, qw in (("int8", q_int8), ("tru", q_tru), ("trv", q_trv)):
        st, meta = qw.as_storage()
        for k, v in st.items():
            all_tensors[f"{prefix}.{k}"] = v
        meta_map[prefix] = (type(qw), tuple(st.keys()), dict(meta), qw)

    ckpt = tmp_path / "quantized.safetensors"
    _write_safetensors(ckpt, all_tensors)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=32 << 20, max_private_bytes=0)

    for prefix, (wtype, slot_names, metadata, ref_qw) in meta_map.items():
        file_spec = _spec_from_index(idx, prefix, wtype, slot_names, metadata)
        mem_st, _ = getattr(ref_qw, "as_storage")()  # noqa: B009
        mem_spec = QuantizedSpec(wtype, dict(mem_st), dict(metadata))

        for spec_kind, spec in (("file", file_spec), ("cpu", mem_spec)):
            # Verify dim=0 split (two unequal halves) and dim=1 split (TP=2) against shard_quantized_weight.
            r0, r1 = spec.split((12, 20), dim=0)
            _assert_quantized_storage_parity(
                _materialize_spec_via_host(host, r0),
                shard_quantized_weight(ref_qw, dim=0, start=0, length=12),
            )
            _assert_quantized_storage_parity(
                _materialize_spec_via_host(host, r1),
                shard_quantized_weight(ref_qw, dim=0, start=12, length=20),
            )

            half_c = int(ref_qw.shape[1]) // 2
            c0, c1 = spec.split(half_c, dim=-1)
            _assert_quantized_storage_parity(
                _materialize_spec_via_host(host, c0),
                shard_quantized_weight(ref_qw, dim=1, start=0, length=half_c),
            )
            _assert_quantized_storage_parity(
                _materialize_spec_via_host(host, c1),
                shard_quantized_weight(ref_qw, dim=1, start=half_c, length=half_c),
            )

            # Chained dim=0 -> dim=1 and dim=1 -> dim=0 parity!
            rc_spec = spec.narrow(0, 8, 16).narrow(1, half_c, half_c)
            cr_spec = spec.narrow(1, half_c, half_c).narrow(0, 8, 16)
            ref_rc = shard_quantized_weight(
                shard_quantized_weight(ref_qw, dim=0, start=8, length=16),
                dim=1,
                start=half_c,
                length=half_c,
            )
            _assert_quantized_storage_parity(_materialize_spec_via_host(host, rc_spec), ref_rc)
            _assert_quantized_storage_parity(_materialize_spec_via_host(host, cr_spec), ref_rc)

            # Misaligned column shard must be rejected by piper-kernels validation.
            with pytest.raises(ValueError, match="align"):
                spec.narrow(1, 16, 64)

            assert spec_kind in ("file", "cpu")

    # Verify I/O minimalism during planning:
    # - INT8 and uniform Trellis perform ZERO disk reads.
    # - Variable-row Trellis split(2, dim=1) reads ONLY row_offsets ONCE (never bitstreams!).
    read_shapes: list[tuple[int, ...]] = []
    orig_read_cpu = FileSlice.read_cpu

    def _spy_read_cpu(self: FileSlice, *, max_bytes: int | None = None) -> torch.Tensor:
        assert max_bytes == MAX_CPU_VALIDATED_SLOT_BYTES
        read_shapes.append(self.shape)
        return orig_read_cpu(self, max_bytes=max_bytes)

    monkeypatch.setattr(FileSlice, "read_cpu", _spy_read_cpu)

    _spec_from_index(idx, "int8", *meta_map["int8"][:3]).split(128, dim=1)
    _spec_from_index(idx, "tru", *meta_map["tru"][:3]).split(512, dim=1)
    assert read_shapes == []

    # Invalid dim or split sizes on variable-row Trellis must fail before reading row_offsets!
    trv_spec = _spec_from_index(idx, "trv", *meta_map["trv"][:3])
    with pytest.raises(ValueError, match="out of range"):
        trv_spec.narrow(2, 0, 1)
    with pytest.raises(ValueError, match="does not match"):
        trv_spec.split((256, 256), dim=1)
    assert read_shapes == []

    trv_spec.split(512, dim=1)
    assert read_shapes == [(33,)]  # Only row_offsets read, and only once across both shards!


def test_simulated_tp2_host_store_caches_only_1x_bytes_and_1_dma_per_shard(tmp_path: Path) -> None:
    torch.manual_seed(7)
    w_dense = torch.randn(64, 128, dtype=torch.bfloat16)
    q_int8 = ConvRotInt8Tensor.from_hp(torch.randn(64, 256, dtype=torch.bfloat16), group_size=64)
    q_trv = _make_varrow_trellis(rows=32, cols=1024, seed=9)

    tensors: dict[str, torch.Tensor] = {"dense": w_dense}
    st_i8, m_i8 = q_int8.as_storage()
    for k, v in st_i8.items():
        tensors[f"i8.{k}"] = v
    st_tv, m_tv = q_trv.as_storage()
    for k, v in st_tv.items():
        tensors[f"tv.{k}"] = v

    ckpt = tmp_path / "tp2_sim.safetensors"
    _write_safetensors(ckpt, tensors)
    idx = SafetensorsIndex.open(ckpt)

    d_r0, d_r1 = idx["dense"].split(64, dim=1)
    i8_r0, i8_r1 = _spec_from_index(idx, "i8", ConvRotInt8Tensor, tuple(st_i8), dict(m_i8)).split(
        128, dim=1
    )
    tv_r0, tv_r1 = _spec_from_index(
        idx, "tv", ConvRotTrellisTensor, tuple(st_tv), dict(m_tv)
    ).split(512, dim=1)

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=64 << 20, max_private_bytes=0)
    tickets = TicketRing(rt)

    # Register both TP ranks on the SAME HostStore: shared `scale` and `row_offsets` deduplicate!
    assert host.register_cached(i8_r0.storage["scale"]) == host.register_cached(i8_r1.storage["scale"])
    assert host.register_cached(tv_r0.storage["scale"]) == host.register_cached(tv_r1.storage["scale"])
    assert host.register_cached(tv_r0.storage["row_offsets"]) == host.register_cached(
        tv_r1.storage["row_offsets"]
    )
    # Column-sharded payloads get distinct weight_ids and each transfers in 1 contiguous H2D copy.
    for sl, ref in ((d_r0, w_dense[:, :64]), (d_r1, w_dense[:, 64:])):
        wid = host.register_cached(sl)
        dst = torch.empty(sl.shape, dtype=sl.dtype)
        before = rt.fake_stats()["h2d_calls"]
        host.transfer_to_tensor(wid, dst, stream=1, tickets=tickets, cache_in_ram=True)
        assert rt.fake_stats()["h2d_calls"] - before == 1
        assert torch.equal(dst, ref)

    # Tier 2a cached entries for d_r0 + d_r1: 2 entries, each holding half of w_dense (aligned to 4 KiB).
    assert host.stats.tier2a_entries == 2
    assert host.stats.pinned_used_bytes == 2 * 8192  # 64*64*2 = 8192 B per rank (total = 1x full weight!)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_quantized_tp_sharding_parity(tmp_path: Path) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(11)
    w_dense_bf16 = torch.randn(32, 256, dtype=torch.bfloat16)
    w_dense_fp16 = torch.randn(32, 256, dtype=torch.float16)
    q_int8 = ConvRotInt8Tensor.from_hp(torch.randn(32, 256, dtype=torch.bfloat16), group_size=64)
    q_tru = _make_uniform_trellis(rows=32, cols=1024, seed=13)
    q_trv = _make_varrow_trellis(rows=32, cols=1024, seed=17)

    tensors: dict[str, torch.Tensor] = {"bf16": w_dense_bf16, "fp16": w_dense_fp16}
    for prefix, qw in (("i8", q_int8), ("tru", q_tru), ("trv", q_trv)):
        st, _ = qw.as_storage()
        for k, v in st.items():
            tensors[f"{prefix}.{k}"] = v
    ckpt = tmp_path / "gpu_tp.safetensors"
    _write_safetensors(ckpt, tensors)
    idx = SafetensorsIndex.open(ckpt)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)

    # Dense BF16 & FP16 dim=1 parity on GPU.
    for name, ref_w in (("bf16", w_dense_bf16), ("fp16", w_dense_fp16)):
        c0, c1 = idx[name].split(128, dim=1)
        m0 = nn.Linear(128, 32, bias=False, dtype=ref_w.dtype, device="meta")
        m1 = nn.Linear(128, 32, bias=False, dtype=ref_w.dtype, device="meta")
        ModelLoader(m0, {"weight": c0}, host=host, device=device).load()
        ModelLoader(m1, {"weight": c1}, host=host, device=device).load()
        assert torch.equal(m0.weight.detach().cpu(), ref_w[:, :128])
        assert torch.equal(m1.weight.detach().cpu(), ref_w[:, 128:])

    # Quantized formats: direct load AND Trellis -> ConvRotInt8 transcode on GPU!
    cases: list[tuple[str, torch.Tensor, type[torch.Tensor] | None]] = [
        ("i8", q_int8, None),
        ("tru", q_tru, ConvRotTrellisTensor),
        ("tru", q_tru, ConvRotInt8Tensor),
        ("trv", q_trv, ConvRotTrellisTensor),
        ("trv", q_trv, ConvRotInt8Tensor),
    ]
    for prefix, ref_qw, active_type in cases:
        st, meta = getattr(ref_qw, "as_storage")()  # noqa: B009
        full_spec = _spec_from_index(
            idx, prefix, type(ref_qw), tuple(st), dict(meta), active_type=active_type
        )
        rows, cols = int(ref_qw.shape[0]), int(ref_qw.shape[1])

        # dim=0 (ColumnParallel) & dim=1 (RowParallel)
        for dim, split_sz in ((0, rows // 2), (1, cols // 2)):
            s0, s1 = full_spec.split(split_sz, dim=dim)
            for part_idx, part_spec in enumerate((s0, s1)):
                out_f = split_sz if dim == 0 else rows
                in_f = cols if dim == 0 else split_sz
                lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16, device="meta")
                ModelLoader(lin, {"weight": part_spec}, host=host, device=device).load()
                ref_shard = shard_quantized_weight(
                    ref_qw, dim=dim, start=part_idx * split_sz, length=split_sz
                ).to(device)
                x = torch.randn(4, in_f, dtype=torch.bfloat16, device=device)
                y_actual = F.linear(x, lin.weight)
                if active_type is ConvRotInt8Tensor and not isinstance(ref_shard, ConvRotInt8Tensor):
                    # Transcoded Trellis->INT8: compare against transcoded reference shard!
                    ref_act = ref_shard.empty_active(ConvRotInt8Tensor, device=device)
                    ref_shard.transcode_into(ref_act)
                    y_ref = F.linear(x, ref_act)
                else:
                    y_ref = F.linear(x, ref_shard)
                assert torch.equal(y_actual, y_ref), (
                    f"{prefix} active={active_type} dim={dim} part={part_idx} output mismatch"
                )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 CUDA/ROCm GPUs")
def test_multi_gpu_tp2_row_and_col_sharding_isolation(tmp_path: Path) -> None:
    torch.manual_seed(23)
    # 2-layer TP=2 MLP:
    # - fc1 (ColumnParallel, dim=0): [64, 256] -> [32, 256] per GPU (ConvRotInt8)
    # - fc2 (RowParallel, dim=1):    [64, 512] -> [64, 256] per GPU (dense BF16)
    # - fc3 (RowParallel, dim=1):    [32, 1024] -> [32, 512] per GPU (variable-row Trellis)
    fc1_q = ConvRotInt8Tensor.from_hp(torch.randn(64, 256, dtype=torch.bfloat16), group_size=64)
    fc2_bf16 = torch.randn(64, 512, dtype=torch.bfloat16)
    fc3_trv = _make_varrow_trellis(rows=32, cols=1024, seed=29)

    tensors: dict[str, torch.Tensor] = {"fc2.weight": fc2_bf16}
    fc1_st, fc1_meta = fc1_q.as_storage()
    for k, v in fc1_st.items():
        tensors[f"fc1.{k}"] = v
    fc3_st, fc3_meta = fc3_trv.as_storage()
    for k, v in fc3_st.items():
        tensors[f"fc3.{k}"] = v

    ckpt = tmp_path / "tp2_multi_gpu.safetensors"
    _write_safetensors(ckpt, tensors)
    idx = SafetensorsIndex.open(ckpt)

    fc1_shards = _spec_from_index(
        idx, "fc1", ConvRotInt8Tensor, tuple(fc1_st), dict(fc1_meta)
    ).split(32, dim=0)
    fc2_shards = idx["fc2.weight"].split(256, dim=1)
    fc3_shards = _spec_from_index(
        idx,
        "fc3",
        ConvRotTrellisTensor,
        tuple(fc3_st),
        dict(fc3_meta),
        active_type=ConvRotTrellisTensor,
    ).split(512, dim=1)

    class TpRankBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(256, 32, bias=False, dtype=torch.bfloat16, device="meta")
            self.fc2 = nn.Linear(256, 64, bias=False, dtype=torch.bfloat16, device="meta")
            self.fc3 = nn.Linear(512, 32, bias=False, dtype=torch.bfloat16, device="meta")

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_private_bytes=0)
    ranks: list[TpRankBlock] = []
    loaders: list[ModelLoader] = []
    for rank in range(2):
        dev = torch.device("cuda", rank)
        mod = TpRankBlock()
        ldr = ModelLoader(
            mod,
            {
                "fc1.weight": fc1_shards[rank],
                "fc2.weight": fc2_shards[rank],
                "fc3.weight": fc3_shards[rank],
            },
            host=host,
            device=dev,
        )
        ldr.load()
        ranks.append(mod)
        loaders.append(ldr)

    # Shared HostStore caches only 1x total weight payload across both ranks:
    # fc1(qdata + scale): 2 * 2 = 4 entries; fc2: 2 entries;
    # fc3(bitstreams + block_scales: 2 * 2 = 4 entries, shared scale + row_offsets: 2 entries) -> 12 entries total!
    assert host.stats.tier2a_entries == 12

    # Verify live 2-GPU TP outputs match single-GPU references!
    x1 = torch.randn(4, 256, dtype=torch.bfloat16)
    y1_r0 = F.linear(x1.to("cuda:0"), ranks[0].fc1.weight).cpu()
    y1_r1 = F.linear(x1.to("cuda:1"), ranks[1].fc1.weight).cpu()
    y1_ref = F.linear(x1.to("cuda:0"), fc1_q.to("cuda:0")).cpu()
    assert torch.equal(torch.cat([y1_r0, y1_r1], dim=-1), y1_ref)

    x2 = torch.randn(4, 512, dtype=torch.bfloat16)
    y2_r0 = F.linear(x2[:, :256].to("cuda:0"), ranks[0].fc2.weight).cpu()
    y2_r1 = F.linear(x2[:, 256:].to("cuda:1"), ranks[1].fc2.weight).cpu()
    assert torch.equal(y2_r0, F.linear(x2[:, :256].to("cuda:0"), fc2_bf16[:, :256].to("cuda:0")).cpu())
    assert torch.equal(y2_r1, F.linear(x2[:, 256:].to("cuda:0"), fc2_bf16[:, 256:].to("cuda:0")).cpu())
    y2_tp = y2_r0.float() + y2_r1.float()
    y2_ref = F.linear(x2.float(), fc2_bf16.float())
    torch.testing.assert_close(y2_tp, y2_ref, atol=2e-1, rtol=2e-2)

    x3 = torch.randn(4, 1024, dtype=torch.bfloat16)
    y3_r0 = F.linear(x3[:, :512].to("cuda:0"), ranks[0].fc3.weight).cpu()
    y3_r1 = F.linear(x3[:, 512:].to("cuda:1"), ranks[1].fc3.weight).cpu()
    ref_fc3_0 = shard_quantized_weight(fc3_trv, dim=1, start=0, length=512).to("cuda:0")
    ref_fc3_1 = shard_quantized_weight(fc3_trv, dim=1, start=512, length=512).to("cuda:0")
    assert torch.equal(y3_r0, F.linear(x3[:, :512].to("cuda:0"), ref_fc3_0).cpu())
    assert torch.equal(y3_r1, F.linear(x3[:, 512:].to("cuda:0"), ref_fc3_1).cpu())

    for ldr in loaders:
        ldr.unload()


def test_safetensors_sharded_metadata_items_and_errors(tmp_path: Path) -> None:
    # Single-file metadata, shard_metadata, items, values, and bounded reads.
    single = tmp_path / "single.safetensors"
    payload = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
    _write_safetensors(single, {"a": payload}, metadata={"piper_quantization": "v2"})
    idx_single = SafetensorsIndex.open(single)
    assert idx_single.metadata() == {"piper_quantization": "v2"}
    assert idx_single.shard_metadata() == {single: {"piper_quantization": "v2"}}
    assert [k for k, _ in idx_single.items()] == ["a"]
    assert len(idx_single.values()) == 1
    assert idx_single["a"].read_bytes(max_bytes=4) == bytes([1, 2, 3, 4])
    assert idx_single["a"].read_bytes(max_bytes=1 << 100) == bytes([1, 2, 3, 4])
    assert torch.equal(idx_single["a"].read_cpu(max_bytes=4), payload)
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        idx_single["a"].read_bytes(max_bytes=3)
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        idx_single["a"].read_cpu(max_bytes=3)
    with pytest.raises(ValueError, match="max_bytes must be >= 0"):
        idx_single["a"].read_bytes(max_bytes=-1)
    with pytest.raises(TypeError, match="max_bytes must be an int"):
        idx_single["a"].read_bytes(max_bytes=True)

    # Sharded index preserves per-shard __metadata__ and merged metadata().
    s0 = tmp_path / "model-00001-of-00002.safetensors"
    s1 = tmp_path / "model-00002-of-00002.safetensors"
    _write_safetensors(
        s0,
        {"w0": torch.ones(4, dtype=torch.float32)},
        metadata={"piper_quantization": "v2", "shard_tag": "0"},
    )
    _write_safetensors(
        s1,
        {"w1": torch.zeros(4, dtype=torch.float32)},
        metadata={"piper_quantization": "v2", "shard_tag": "1", "extra": "yes"},
    )
    idx_path = tmp_path / "model.safetensors.index.json"
    idx_path.write_text(
        json.dumps({"weight_map": {"w0": s0.name, "w1": s1.name}}),
        encoding="utf-8",
    )
    idx = SafetensorsIndex.open(idx_path)
    assert idx.metadata() == {"piper_quantization": "v2", "shard_tag": "0", "extra": "yes"}
    shard_meta = idx.shard_metadata()
    assert list(shard_meta.keys()) == [s0, s1]
    assert shard_meta[s0] == {"piper_quantization": "v2", "shard_tag": "0"}
    assert shard_meta[s1] == {"piper_quantization": "v2", "shard_tag": "1", "extra": "yes"}
    assert [k for k, _ in idx.items()] == ["w0", "w1"]
    assert [v.shape for v in idx.values()] == [(4,), (4,)]

    # Bounded over-limit check triggers before touching disk.
    s0.unlink()
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        idx["w0"].read_bytes(max_bytes=8)


def test_safetensors_checkpoint_error_taxonomy(tmp_path: Path) -> None:
    # Error taxonomy: CheckpointError (subclass of RuntimeError) and FileNotFoundError.
    assert issubclass(CheckpointError, RuntimeError)
    with pytest.raises(FileNotFoundError):
        SafetensorsIndex.open(tmp_path / "missing.safetensors")
    bad_st = tmp_path / "bad.safetensors"
    bad_st.write_bytes(b"tiny")
    with pytest.raises(CheckpointError):
        SafetensorsIndex.open(bad_st)
    bad_idx = tmp_path / "bad.safetensors.index.json"
    bad_idx.write_text('{"weight_map": {"a": "../escape.safetensors"}}', encoding="utf-8")
    with pytest.raises(CheckpointError):
        SafetensorsIndex.open(bad_idx)
    bad_meta = tmp_path / "bad_meta.safetensors"
    hb = json.dumps(
        {"__metadata__": {"k": 42}, "w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    bad_meta.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00\x00\x00\x00")
    with pytest.raises(CheckpointError, match="__metadata__"):
        SafetensorsIndex.open(bad_meta)


def test_quantized_spec_logical_metadata_properties(tmp_path: Path) -> None:
    torch.manual_seed(31)
    q_int8_2d = ConvRotInt8Tensor.from_hp(torch.randn(64, 128, dtype=torch.bfloat16), group_size=64)
    q_int8_5d = ConvRotInt8Tensor.from_hp(
        torch.randn(16, 64, 3, 3, 3, dtype=torch.float16), group_size=64
    )
    q_tr_unif = _make_uniform_trellis(rows=32, cols=512, seed=32)
    q_tr_var = _make_varrow_trellis(rows=32, cols=512, seed=33)

    tensors: dict[str, torch.Tensor] = {}
    entries: list[tuple[str, torch.Tensor, type[torch.Tensor], tuple[str, ...], dict[str, object]]] = []
    for prefix, qw in (
        ("i2d", q_int8_2d),
        ("i5d", q_int8_5d),
        ("tu", q_tr_unif),
        ("tv", q_tr_var),
    ):
        st, meta = qw.as_storage()
        for k, v in st.items():
            tensors[f"{prefix}.{k}"] = v
        entries.append((prefix, qw, type(qw), tuple(st), dict(meta)))

    ckpt = tmp_path / "quant_meta.safetensors"
    _write_safetensors(ckpt, tensors)
    idx = SafetensorsIndex.open(ckpt)
    specs = {
        prefix: _spec_from_index(idx, prefix, wtype, slot_names, meta)
        for prefix, _, wtype, slot_names, meta in entries
    }

    # Unlink backing file first to prove shape/dtype/ndim/numel perform zero disk I/O.
    ckpt.unlink()
    for prefix, qw, _, _, _ in entries:
        spec = specs[prefix]
        assert spec.shape == tuple(qw.shape)
        assert spec.dtype is qw.dtype
        assert spec.ndim == qw.ndim
        assert spec.numel() == qw.numel()
        # Repeated access hits cached logical metadata.
        assert spec.shape == tuple(qw.shape)

    # Also verify metadata after narrow/split on int8 and uniform trellis (no cpu_validated_slots).
    narrow_i2d = specs["i2d"].narrow(0, 8, 24)
    assert narrow_i2d.shape == (24, 128)
    assert narrow_i2d.dtype is torch.bfloat16
    assert narrow_i2d.ndim == 2
    assert narrow_i2d.numel() == 24 * 128

    col_tu = specs["tu"].narrow(1, 0, 256)
    assert col_tu.shape == (32, 256)
    assert col_tu.dtype is torch.bfloat16
    assert col_tu.ndim == 2
    assert col_tu.numel() == 32 * 256


def test_untrusted_checkpoint_hardening_and_bounded_metadata_reads(tmp_path: Path) -> None:
    # 1. Duplicate JSON keys, overlapping/trailing offsets, rank > 64, and uppercase .INDEX.JSON.
    def _write_raw(name: str, hdr: str, payload_len: int) -> Path:
        p = tmp_path / name
        hb = hdr.encode("utf-8")
        with p.open("wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            f.truncate(8 + len(hb) + payload_len)
        return p

    for fname, hdr, plen in (
        (
            "dup.safetensors",
            '{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
            4,
        ),
        (
            "trail.safetensors",
            '{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
            8,
        ),
        (
            "rank65.safetensors",
            json.dumps({"w": {"dtype": "U8", "shape": [1] * 65, "data_offsets": [0, 1]}}),
            1,
        ),
        (
            "hugedim.safetensors",
            f'{{"w":{{"dtype":"U8","shape":[0,{(1 << 63)}],"data_offsets":[0,0]}}}}',
            0,
        ),
    ):
        with pytest.raises(CheckpointError):
            SafetensorsIndex.open(_write_raw(fname, hdr, plen))

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "hang.safetensors"
        os.mkfifo(fifo)
        with pytest.raises(CheckpointError, match="regular file"):
            SafetensorsIndex.open(fifo)

    # 2. Public QuantizedSpec.narrow()/split() and validate_cpu_slots_if_required() cap
    # oversized `row_offsets` reads on a real ConvRotTrellisTensor before touching disk.
    rows = (MAX_CPU_VALIDATED_SLOT_BYTES // 4) + 16
    slots_meta: list[tuple[str, str, list[int], int]] = [
        ("bitstreams", "U8", [1], 1),
        ("block_scales", "U8", [rows, 1], rows),
        ("scale", "F32", [rows, 1], rows * 4),
        ("row_offsets", "I32", [rows + 1], (rows + 1) * 4),
    ]
    hdr_obj: dict[str, object] = {}
    off = 0
    for sname, sdtype, sshape, snbytes in slots_meta:
        hdr_obj[sname] = {"dtype": sdtype, "shape": sshape, "data_offsets": [off, off + snbytes]}
        off += snbytes
    big_st = _write_raw("big_trellis.safetensors", json.dumps(hdr_obj), off)
    big_idx = SafetensorsIndex.open(big_st)
    big_st.unlink()  # proves max_bytes triggers before touching disk!

    from piper_loader.quantized import register_quantized, validate_cpu_slots_if_required

    spec = QuantizedSpec(
        ConvRotTrellisTensor,
        {sname: big_idx[sname] for sname, _, _, _ in slots_meta},
        {"block_size": 256, "group_size": 64, "dtype": torch.bfloat16},
    )
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        spec.narrow(0, 0, 1)
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        spec.split([1, rows - 1], dim=0)

    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=1 << 20, max_private_bytes=0)
    reg = register_quantized(host, spec)
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        validate_cpu_slots_if_required(host, reg)

    # 3. Adapter._read_scalar_float() rejects non-scalar .alpha without reading disk & rejects NaN.
    bad_alpha_ckpt = tmp_path / "bad_alpha.safetensors"
    _write_safetensors(
        bad_alpha_ckpt,
        {
            "m.lora_A.weight": torch.zeros(2, 4, dtype=torch.float32),
            "m.lora_B.weight": torch.zeros(4, 2, dtype=torch.float32),
            "m.alpha": torch.zeros(2, 2, dtype=torch.float32),
        },
    )
    a_idx = SafetensorsIndex.open(bad_alpha_ckpt)
    bad_alpha_ckpt.unlink()
    with pytest.raises(ValueError, match="1-element scalar"):
        Adapter.from_state_dict(
            {
                "m.lora_A.weight": a_idx["m.lora_A.weight"],
                "m.lora_B.weight": a_idx["m.lora_B.weight"],
                "m.alpha": a_idx["m.alpha"],
            }
        )
    with pytest.raises(ValueError, match="finite"):
        Adapter.from_state_dict(
            {
                "m.lora_A.weight": torch.zeros(2, 4, dtype=torch.float32),
                "m.lora_B.weight": torch.zeros(4, 2, dtype=torch.float32),
                "m.alpha": torch.tensor(float("nan"), dtype=torch.float32),
            }
        )
