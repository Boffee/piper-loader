"""Unit (`FakeGpuRuntime` / `meta`) and live GPU/CUDA Graph tests for `stream_rows` & `lookup_rows`."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import pytest
import torch
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from torch import nn

from piper_loader import (
    FileTensor,
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedWeightSpec,
    SafetensorsIndex,
    TableStats,
    cat_checkpoint_values,
    lookup_rows,
    open_checkpoint,
    prefetch_rows,
    unfold_quantized_checkpoint,
    stream_blocks,
    stream_rows,
)
from tests._helpers import (
    GPU,
    MULTI_GPU,
    make_fake_host,
    make_uniform_trellis,
    make_varrow_trellis,
    save_file,
)


class _PleLayer(nn.Module):
    def __init__(self, dim: int, vocab: int, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False, dtype=dtype)
        self.ple = nn.Embedding(vocab, dim, dtype=dtype)


class _PleModel(nn.Module):
    def __init__(
        self,
        n_layers: int,
        dim: int,
        vocab: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.stem = nn.Linear(dim, dim, bias=False, dtype=dtype)
        self.layers = nn.ModuleList([_PleLayer(dim, vocab, dtype=dtype) for _ in range(n_layers)])


class _MultiShapeTablesModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.t0 = nn.Embedding(128, 64, dtype=torch.bfloat16)
        self.t1 = nn.Embedding(128, 64, dtype=torch.bfloat16)
        self.t2 = nn.Embedding(64, 32, dtype=torch.float32)


def _save_ple_model(
    tmp_path: Path,
    ref: _PleModel,
    *,
    quantize: str | None = None,
    with_shared_scale: bool = False,
    name: str = "ple.safetensors",
) -> tuple[dict[str, object], dict[int, torch.Tensor]]:
    """Save `_PleModel` with optional dense/int8/trellis PLE weights and return `(ckpt, ref_deq)`."""
    raw: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    ref_deq: dict[int, torch.Tensor] = {}
    for i, layer in enumerate(ref.layers):
        w = layer.ple.weight.detach()
        if quantize == "int8":
            q = ConvRotInt8Tensor.from_hp(w.to(torch.bfloat16), group_size=64)
            if with_shared_scale:
                st, meta = q.as_storage()
                st["act_per_tensor_scale"] = torch.tensor(0.25 + 0.05 * i, dtype=torch.float32)
                q = ConvRotInt8Tensor.from_storage(st, meta)
            raw[f"layers.{i}.ple.weight"] = q
            ref_deq[i] = q.dequantize()
        elif quantize == "trellis":
            q = make_uniform_trellis(w.shape[0], w.shape[1], seed=30 + i)
            raw[f"layers.{i}.ple.weight"] = q
            ref_deq[i] = w  # dequantize on GPU for exact reference in GPU tests
        else:
            ref_deq[i] = w.clone()
    flat, meta = unfold_quantized_checkpoint(raw)
    path = tmp_path / name
    save_file(flat, path, metadata=meta)
    return dict(open_checkpoint(path).items()), ref_deq


# --- Deterministic CPU / FakeGpuRuntime / meta tests ------------------------


def test_table_pool_shared_fds_unified_cache_dedup_and_lazy_runner(tmp_path: Path) -> None:
    """Multiple tables share 1 FD, unified per-`row_bytes` S3-FIFO cache, and 0 pinned staging until used."""
    torch.manual_seed(11)
    ref = _PleModel(n_layers=4, dim=64, vocab=64, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="shared_fd.safetensors")

    rt, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    regs_before = rt._get_fake_stats()["registered_regions"]

    with torch.device("meta"):
        shell = _PleModel(n_layers=4, dim=64, vocab=64, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_tables=[layer.ple for layer in shell.layers],
        max_table_cache_bytes=16 * 1024,
    )
    # Construction allocates zero pinned staging regions (lazy eager worker).
    assert rt._get_fake_stats()["registered_regions"] == regs_before
    st0 = loader.table_stats
    assert isinstance(st0, TableStats)
    assert st0.num_tables == 4 and st0.num_open_files == 1
    assert loader.full_vram_bytes == loader.min_vram_bytes

    # Default load(max_vram_bytes=None) keeps offload_tables always offloaded.
    loader.load()
    assert loader.is_offloaded
    assert all(layer.ple.weight.device.type == "meta" for layer in shell.layers)
    st1 = loader.table_stats
    assert st1 is not None and st1.num_tables == 4

    # 2-D ids with duplicate rows test dedup + any-rank output shaping + 1-ahead prefetch.
    ids = torch.tensor([[0, 5, 5], [17, 63, 0]], dtype=torch.int64)
    got = [t.clone() for t in stream_rows([layer.ple for layer in shell.layers], loader, ids)]
    for i, t in enumerate(got):
        assert t.shape == (2, 3, 64)
        assert torch.equal(t, ref.layers[i].ple.weight[ids])
    st2 = loader.table_stats
    assert st2 is not None and st2.deduplicated_rows == 4 * 2 and st2.disk_reads == 4 * 4

    # Second pass hits the 10% Small queue and promotes Ghost-evicted rows into Main; third pass
    # hits all 16 rows across all 4 tables with 0 new disk reads.
    got2 = [t.clone() for t in stream_rows([layer.ple for layer in shell.layers], loader, ids)]
    for i, t in enumerate(got2):
        assert torch.equal(t, ref.layers[i].ple.weight[ids])
    st3 = loader.table_stats
    assert st3 is not None and st3.num_cached_rows == 16 and st3.cache_hits >= 8
    got3 = [t.clone() for t in stream_rows([layer.ple for layer in shell.layers], loader, ids)]
    for i, t in enumerate(got3):
        assert torch.equal(t, ref.layers[i].ple.weight[ids])
    st4 = loader.table_stats
    assert st4 is not None and st4.disk_reads == st3.disk_reads and st4.cache_hits >= st3.cache_hits + 16

    # Empty ids & int32 ids & loader=None fallback.
    empty_ids = torch.empty((2, 0), dtype=torch.int64)
    for t in stream_rows([layer.ple for layer in shell.layers], loader, empty_ids):
        assert t.shape == (2, 0, 64) and t.dtype is torch.bfloat16
    ids_i32 = ids.to(torch.int32)
    assert torch.equal(lookup_rows(shell.layers[2].ple, loader, ids_i32), ref.layers[2].ple.weight[ids])
    for i, t in enumerate(stream_rows([layer.ple for layer in ref.layers], None, ids)):
        assert torch.equal(t, ref.layers[i].ple.weight[ids])
    assert torch.equal(lookup_rows(ref.layers[0].ple, None, ids), ref.layers[0].ple.weight[ids])

    loader.close()


def test_table_pool_always_offloaded_and_block_live_resize(tmp_path: Path) -> None:
    """Tables stay always-offloaded across `max_vram_bytes` resizes; omitting `offload_tables` keeps them resident."""
    torch.manual_seed(12)
    ref = _PleModel(n_layers=3, dim=64, vocab=32, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="budget.safetensors")
    rt, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _PleModel(n_layers=3, dim=64, vocab=32, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_blocks=(shell.layers,),
        offload_tables=[layer.ple for layer in shell.layers],
        num_block_buffers=1,
    )
    proj_bytes = ref.layers[0].proj.weight.nbytes
    stem_bytes = ref.stem.weight.nbytes
    assert loader.min_vram_bytes == stem_bytes + proj_bytes
    assert loader.full_vram_bytes == stem_bytes + 3 * proj_bytes

    # Default load(max_vram_bytes=None): all 3 blocks resident, all 3 tables stay offloaded.
    loader.load(max_vram_bytes=None)
    assert loader.num_resident_blocks == 3 and loader.num_streamed_blocks == 0
    assert loader.is_offloaded
    assert loader.vram_bytes == loader.full_vram_bytes
    assert all(layer.ple.weight.device.type == "meta" for layer in shell.layers)
    assert (
        loader._bound.table_loader is not None
        and loader._bound.table_loader._state is not None
        and loader._bound.table_loader._state.mailbox is not None
    )
    tbl_mb_before = loader._bound.table_loader._state.mailbox

    ids = torch.tensor([0, 7, 15, 31], dtype=torch.int64)
    outs = [t.clone() for t in stream_rows([layer.ple for layer in shell.layers], loader, ids)]
    for i, t in enumerate(outs):
        assert torch.equal(t, ref.layers[i].ple.weight[ids])

    # Shrink blocks to min and grow partially -> table mailbox stays intact across block resizes.
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.num_resident_blocks == 0 and loader.num_streamed_blocks == 3
    assert loader._bound.table_loader._state is not None
    assert loader._bound.table_loader._state.mailbox is tbl_mb_before
    outs_min = [t.clone() for t in stream_rows([layer.ple for layer in shell.layers], loader, ids)]
    for i, t in enumerate(outs_min):
        assert torch.equal(t, ref.layers[i].ple.weight[ids])

    loader.load(max_vram_bytes=loader.min_vram_bytes + proj_bytes)
    assert loader.num_resident_blocks == 1 and loader.num_streamed_blocks == 2
    assert loader._bound.table_loader._state is not None
    assert loader._bound.table_loader._state.mailbox is tbl_mb_before

    loader.load(max_vram_bytes=None)
    assert loader.num_resident_blocks == 3 and loader.num_streamed_blocks == 0
    assert loader.is_offloaded and loader._bound.table_loader._state.mailbox is tbl_mb_before
    loader.close()

    # Omitting offload_tables keeps tables resident in VRAM and works identically with stream_rows/lookup_rows.
    with torch.device("meta"):
        res_shell = _PleModel(n_layers=3, dim=64, vocab=32, dtype=torch.bfloat16)
    with ModelLoader(
        res_shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_blocks=(res_shell.layers,),
    ) as res_loader:
        res_loader.load(max_vram_bytes=None)
        assert not res_loader.is_offloaded and res_loader.table_stats is None
        assert all(layer.ple.weight.device.type == "cpu" for layer in res_shell.layers)
        for i, t in enumerate(stream_rows([layer.ple for layer in res_shell.layers], res_loader, ids)):
            assert torch.equal(t, ref.layers[i].ple.weight[ids])
        assert torch.equal(lookup_rows(res_shell.layers[1].ple, res_loader, ids), ref.layers[1].ple.weight[ids])


def test_table_pool_sharded_strided_3d_and_quantized_validation(tmp_path: Path) -> None:
    """Supports cat/strided dim-1/3-D/int8 with shared scale; rejects variable-row Trellis & transcode."""
    torch.manual_seed(13)
    w_a = torch.randn((16, 64), dtype=torch.bfloat16)
    w_b = torch.randn((16, 64), dtype=torch.bfloat16)
    w_3d = torch.randn((12, 4, 8), dtype=torch.float32)
    save_file({"a": w_a}, tmp_path / "sh0.safetensors")
    save_file({"b": w_b, "t3": w_3d}, tmp_path / "sh1.safetensors")
    idx0 = SafetensorsIndex.open(tmp_path / "sh0.safetensors")
    idx1 = SafetensorsIndex.open(tmp_path / "sh1.safetensors")

    cat_w = FileTensor.cat((idx0["a"], idx1["b"]), dim=0)
    strided_w = cat_w.narrow(1, 16, 32)  # non-contiguous dim-1 TP shard
    ref_strided = torch.cat((w_a, w_b), dim=0)[:, 16:48]

    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 32, dtype=torch.bfloat16)
            self.t3 = nn.Module()
            self.t3.register_parameter("weight", nn.Parameter(torch.empty((12, 4, 8), dtype=torch.float32)))

    rt, host = make_fake_host(max_pinned_bytes=4 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _M()
    with ModelLoader(
        shell,
        {"emb.weight": strided_w, "t3.weight": idx1["t3"]},
        store=host,
        device="cpu",
        offload_tables=(shell.emb, shell.t3),
    ) as loader:
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        q = torch.tensor([0, 15, 16, 31], dtype=torch.int64)
        assert torch.equal(lookup_rows(shell.emb, loader, q), ref_strided[q])
        q3 = torch.tensor([0, 5, 11], dtype=torch.int64)
        assert torch.equal(lookup_rows(shell.t3, loader, q3), w_3d[q3])
        loader.close()

    # Quantized ConvRotInt8Tensor with per-table shared `act_per_tensor_scale` + cat_checkpoint_values.
    ref = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    ckpt, ref_deq = _save_ple_model(
        tmp_path, ref, quantize="int8", with_shared_scale=True, name="int8_shared.safetensors"
    )
    with torch.device("meta"):
        q_shell = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    with ModelLoader(
        q_shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_tables=[layer.ple for layer in q_shell.layers],
    ) as q_loader:
        # Shared act_per_tensor_scale (4 bytes each) is accounted in min_vram_bytes!
        assert q_loader.min_vram_bytes == (
            ref.stem.weight.nbytes + 2 * ref.layers[0].proj.weight.nbytes + 2 * 4
        )
        q_loader.load(max_vram_bytes=q_loader.min_vram_bytes)
        q_ids = torch.tensor([0, 9, 31], dtype=torch.int64)
        outs = [t.clone() for t in stream_rows([layer.ple for layer in q_shell.layers], q_loader, q_ids)]
        for i, t in enumerate(outs):
            torch.testing.assert_close(t, ref_deq[i][q_ids])
        q_loader.close()

    # Negative validation: variable-row Trellis rejected; active_type transcode rejected.
    var_tr = make_varrow_trellis(16, 1024, seed=9)
    flat_v, meta_v = unfold_quantized_checkpoint({"weight": var_tr})
    save_file(flat_v, tmp_path / "var_tr.safetensors", metadata=meta_v)
    var_spec = open_checkpoint(tmp_path / "var_tr.safetensors")["weight"]
    with torch.device("meta"):
        bad_emb = nn.Embedding(16, 1024, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="fixed-row"):
        ModelLoader(bad_emb, {"weight": var_spec}, store=host, device="cpu", offload_tables=(bad_emb,))

    q_spec = ckpt["layers.0.ple.weight"]
    assert isinstance(q_spec, QuantizedWeightSpec)
    trans_spec = QuantizedWeightSpec(
        q_spec.weight_type, q_spec.storage, q_spec.metadata, active_type=torch.Tensor
    )
    with torch.device("meta"):
        bad_emb2 = nn.Embedding(32, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="active_type"):
        ModelLoader(bad_emb2, {"weight": trans_spec}, store=host, device="cpu", offload_tables=(bad_emb2,))


def test_offload_tables_quantized_shared_vram_budget_and_reload(tmp_path: Path) -> None:
    """Quantized `shared_vram_bytes` enforces exact `max_vram_bytes` boundaries and survives unload/reload."""
    torch.manual_seed(131)
    ref = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    ckpt, ref_deq = _save_ple_model(
        tmp_path, ref, quantize="int8", with_shared_scale=True, name="int8_budget.safetensors"
    )
    _, host = make_fake_host(max_pinned_bytes=4 << 20, max_pageable_bytes=0)
    q_ids = torch.tensor([0, 9, 31], dtype=torch.int64)

    with torch.device("meta"):
        q_shell = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    with ModelLoader(
        q_shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_tables=[layer.ple for layer in q_shell.layers],
    ) as q_loader:
        expected_vram = ref.stem.weight.nbytes + 2 * ref.layers[0].proj.weight.nbytes + 2 * 4
        assert (q_loader.min_vram_bytes, q_loader.full_vram_bytes) == (expected_vram, expected_vram)
        with pytest.raises(ValueError, match="max_vram_bytes"):
            q_loader.load(max_vram_bytes=expected_vram - 1)
        q_loader.load(max_vram_bytes=expected_vram)
        assert q_loader.vram_bytes == expected_vram
        q_loader.unload()
        assert q_loader.vram_bytes == 0 and not q_loader.is_offloaded
        assert q_loader._bound.table_loader is not None
        assert q_loader._bound.table_loader._state is None
        q_loader.load()
        assert q_loader.is_offloaded and q_loader.vram_bytes == expected_vram
        for i, t in enumerate(stream_rows([layer.ple for layer in q_shell.layers], q_loader, q_ids)):
            torch.testing.assert_close(t, ref_deq[i][q_ids])

    with torch.device("meta"):
        qb_shell = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    with ModelLoader(
        qb_shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_blocks=(qb_shell.layers,),
        offload_tables=[layer.ple for layer in qb_shell.layers],
        num_block_buffers=1,
    ) as qb_loader:
        expected_min = ref.stem.weight.nbytes + ref.layers[0].proj.weight.nbytes + 2 * 4
        expected_full = ref.stem.weight.nbytes + 2 * ref.layers[0].proj.weight.nbytes + 2 * 4
        assert (qb_loader.min_vram_bytes, qb_loader.full_vram_bytes) == (expected_min, expected_full)
        with pytest.raises(ValueError, match="max_vram_bytes"):
            qb_loader.load(max_vram_bytes=expected_min - 1)
        qb_loader.load(max_vram_bytes=expected_full - 1)
        assert qb_loader.num_resident_blocks == 0 and qb_loader.num_streamed_blocks == 2
        qb_loader.load(max_vram_bytes=expected_full)
        assert qb_loader.num_resident_blocks == 2 and qb_loader.num_streamed_blocks == 0
        assert qb_loader.is_offloaded and qb_loader.vram_bytes == expected_full
        for i, t in enumerate(stream_rows([layer.ple for layer in qb_shell.layers], qb_loader, q_ids)):
            torch.testing.assert_close(t, ref_deq[i][q_ids])


def test_table_pool_1d_scalar_id_across_residency_and_fallback(tmp_path: Path) -> None:
    """1-D dense table indexed by a 0-D scalar `ids` returns a 0-D scalar across all paths."""
    w_1d = torch.arange(16, dtype=torch.float32) * 1.5
    ckpt_path = tmp_path / "table_1d.safetensors"
    save_file({"weight": w_1d}, ckpt_path)
    ckpt = open_checkpoint(ckpt_path)
    scalar_id = torch.tensor(7, dtype=torch.int64)

    def _make_1d() -> nn.Module:
        with torch.device("meta"):
            mod = nn.Module()
            mod.register_parameter("weight", nn.Parameter(torch.empty((16,), dtype=torch.float32)))
            return mod

    _rt, host = make_fake_host(max_pinned_bytes=64 << 10, max_pageable_bytes=0)
    res_mod = _make_1d()
    with ModelLoader(res_mod, ckpt, store=host, device="cpu") as res_loader:
        res_loader.load(max_vram_bytes=None)
        res = lookup_rows(res_mod, res_loader, scalar_id)
        assert res.shape == () and torch.equal(res, w_1d[scalar_id])
        res_loader.close()

    mod = _make_1d()
    with ModelLoader(mod, ckpt, store=host, device="cpu", offload_tables=(mod,)) as loader:
        loader.load(max_vram_bytes=None)
        assert loader.is_offloaded
        off = lookup_rows(mod, loader, scalar_id)
        assert off.shape == () and torch.equal(off, w_1d[scalar_id])
        (streamed,) = (t.clone() for t in stream_rows((mod,), loader, scalar_id))
        assert streamed.shape == () and torch.equal(streamed, w_1d[scalar_id])
        loader.close()

    if torch.cuda.is_available():
        live_host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=64 << 10, max_pageable_bytes=0)
        cpu_mod = _make_1d()
        with ModelLoader(cpu_mod, ckpt, store=live_host, device="cpu", offload_tables=(cpu_mod,)) as cpu_ldr:
            cpu_ldr.load(max_vram_bytes=0)
            fb = lookup_rows(cpu_mod, cpu_ldr, scalar_id)
            assert fb.shape == () and torch.equal(fb, w_1d[scalar_id])
            cpu_ldr.close()


def test_table_pool_negative_guards_oob_nesting_reentry_and_fake_capture(tmp_path: Path) -> None:
    """Negative tests: OOB ids, bad dtypes, nested stream_rows, active-guard, FakeGpuRuntime capture."""
    torch.manual_seed(14)
    ref = _PleModel(n_layers=3, dim=64, vocab=16, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="guards.safetensors")
    rt, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _PleModel(n_layers=3, dim=64, vocab=16, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_tables=[layer.ple for layer in shell.layers],
    )
    # Before load(): stream_rows / lookup_rows fail clearly.
    with pytest.raises(RuntimeError, match="not loaded"):
        list(stream_rows([shell.layers[0].ple], loader, torch.tensor([0])))

    loader.load(max_vram_bytes=loader.min_vram_bytes)
    ids = torch.tensor([0, 3, 7], dtype=torch.int64)

    # Bad ids dtype/type and OOB indices.
    with pytest.raises(TypeError, match="integer dtype"):
        lookup_rows(shell.layers[0].ple, loader, torch.tensor([0.0]))
    with pytest.raises(TypeError, match=r"plain integer torch\.Tensor"):
        lookup_rows(shell.layers[0].ple, loader, [0, 1])  # type: ignore[arg-type]
    with pytest.raises((ValueError, RuntimeError), match="out of bounds"):
        lookup_rows(shell.layers[0].ple, loader, torch.tensor([0, 16]))
    with pytest.raises((ValueError, RuntimeError), match="out of bounds"):
        lookup_rows(shell.layers[0].ple, loader, torch.tensor([-1]))

    # Active-stream guards: nested stream_rows, unload(), load(), close() must fail.
    gen = stream_rows([layer.ple for layer in shell.layers], loader, ids)
    assert torch.equal(next(gen), ref.layers[0].ple.weight[ids])
    for op in (loader.unload, lambda: loader.load(max_vram_bytes=None), loader.close):
        with pytest.raises(RuntimeError, match=r"stream_rows\(\) is active"):
            op()
    with pytest.raises(RuntimeError, match="Nested"):
        lookup_rows(shell.layers[1].ple, loader, ids)
    gen.close()
    assert torch.equal(lookup_rows(shell.layers[2].ple, loader, ids), ref.layers[2].ple.weight[ids])

    # Mixed sequence (resident non-table module + offloaded table) still holds active guard.
    mixed_gen = stream_rows([shell.stem, shell.layers[0].ple], loader, ids)
    _ = next(mixed_gen)
    with pytest.raises(RuntimeError, match="stream_rows\\(\\) is active"):
        loader.unload()
    mixed_gen.close()

    # FakeGpuRuntime capture mode exercises MailboxStager RowTable + OOB error latching + early break.
    rt._raw.set_fake_capturing(True)
    try:
        cap_outs = [t.clone() for t in stream_rows([layer.ple for layer in shell.layers], loader, ids)]
        for i, t in enumerate(cap_outs):
            assert torch.equal(t, ref.layers[i].ple.weight[ids])
        # Early break inside capture stays balanced.
        for t in stream_rows([layer.ple for layer in shell.layers], loader, ids):
            assert torch.equal(t, ref.layers[0].ple.weight[ids])
            break
        # OOB index inside captured HostMailbox NACKs and latches error for subsequent calls.
        with pytest.raises(RuntimeError, match="out of bounds"):
            _ = lookup_rows(shell.layers[0].ple, loader, torch.tensor([99], dtype=torch.int64))
        with pytest.raises(RuntimeError, match="out of bounds"):
            _ = lookup_rows(shell.layers[0].ple, loader, ids)
    finally:
        rt._raw.set_fake_capturing(False)

    loader.close()


def test_table_pool_partial_load_failure_restores_meta_and_clears_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If `TableLoader.load()` fails during `_open_mailbox`, rollback restores `meta` and clears `shared_device`."""
    torch.manual_seed(141)
    ref = _PleModel(n_layers=2, dim=64, vocab=16, dtype=torch.bfloat16)
    ckpt, ref_deq = _save_ple_model(
        tmp_path, ref, quantize="int8", with_shared_scale=True, name="partial_fail.safetensors"
    )
    _, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    shell = _PleModel(n_layers=2, dim=64, vocab=16, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_tables=[layer.ple for layer in shell.layers],
    )
    assert loader._bound.table_loader is not None
    orig_open_mailbox = loader._bound.table_loader._open_mailbox
    monkeypatch.setattr(
        loader._bound.table_loader,
        "_open_mailbox",
        lambda: (_ for _ in ()).throw(RuntimeError("injected mailbox setup failure")),
    )
    with pytest.raises(RuntimeError, match="injected mailbox setup failure"):
        loader.load()
    assert not loader.is_loaded and not loader.is_offloaded and loader.vram_bytes == 0
    assert shell.layers[0].ple.weight.device.type == "meta"
    assert shell.layers[1].ple.weight.device.type == "meta"
    assert loader._bound.table_loader._state is None

    # Recovery after rollback loads cleanly and returns exact dequantized rows.
    monkeypatch.setattr(loader._bound.table_loader, "_open_mailbox", orig_open_mailbox)
    loader.load()
    assert loader.is_loaded and loader.is_offloaded and loader.vram_bytes == loader.min_vram_bytes
    ids = torch.tensor([0, 7, 15], dtype=torch.int64)
    for i, out in enumerate(stream_rows([layer.ple for layer in shell.layers], loader, ids)):
        torch.testing.assert_close(out, ref_deq[i][ids])
    loader.close()


def test_table_pool_meta_device_and_gc_teardown(tmp_path: Path) -> None:
    """`device='meta'` skips RAM/pinned staging; GC tears down cleanly without explicit `close()`."""
    torch.manual_seed(15)
    ref = _MultiShapeTablesModel()
    ckpt = tmp_path / "meta_gc.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    rt, host = make_fake_host(max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    regs_before = rt._get_fake_stats()["registered_regions"]
    with torch.device("meta"):
        m_shell = _MultiShapeTablesModel()
    with pytest.raises(ValueError, match="isize::MAX"):
        ModelLoader(
            m_shell,
            idx,
            store=host,
            device="meta",
            offload_tables=(m_shell.t0,),
            max_table_cache_bytes=sys.maxsize + 1,
        )
    with ModelLoader(
        m_shell,
        idx,
        store=host,
        device="meta",
        offload_tables=(m_shell.t0, m_shell.t1, m_shell.t2),
        max_table_cache_bytes=128 << 20,
    ) as meta_loader:
        meta_loader.load(max_vram_bytes=meta_loader.min_vram_bytes)
        assert meta_loader.vram_bytes == 0
        assert rt._get_fake_stats()["registered_regions"] == regs_before
        out = lookup_rows(m_shell.t0, meta_loader, torch.empty((2, 3), dtype=torch.int64, device="meta"))
        assert out.device.type == "meta" and out.shape == (2, 3, 64)
        meta_loader.close()

    # Prefetch failure on a smaller second table abandons job0 cleanly before unload/reload.
    with torch.device("meta"):
        pf_shell = _MultiShapeTablesModel()
    with ModelLoader(
        pf_shell,
        idx,
        store=host,
        device="cpu",
        offload_tables=(pf_shell.t0, pf_shell.t2),  # t0=128 rows, t2=64 rows
    ) as pf_loader:
        pf_loader.load(max_vram_bytes=pf_loader.min_vram_bytes)
        oob_for_t2 = torch.tensor([0, 100], dtype=torch.int64)
        with pytest.raises((ValueError, RuntimeError), match="out of bounds"):
            list(stream_rows((pf_shell.t0, pf_shell.t2), pf_loader, oob_for_t2))
        # Must unload & reload cleanly with zero orphaned worker job or leaked active guard.
        pf_loader.unload()
        pf_loader.load(max_vram_bytes=pf_loader.min_vram_bytes)
        ok_ids = torch.tensor([0, 5], dtype=torch.int64)
        assert torch.equal(lookup_rows(pf_shell.t0, pf_loader, ok_ids), ref.t0.weight[ok_ids])
        pf_loader.close()

    # Unclosed loader torn down purely by GC.
    with torch.device("meta"):
        gc_shell = _MultiShapeTablesModel()
    gc_loader = ModelLoader(
        gc_shell,
        idx,
        store=host,
        device="cpu",
        offload_tables=(gc_shell.t0, gc_shell.t1),
        max_table_cache_bytes=4096,
    )
    gc_loader.load(max_vram_bytes=gc_loader.min_vram_bytes)
    _ = lookup_rows(gc_shell.t0, gc_loader, torch.tensor([0, 1], dtype=torch.int64))
    del gc_loader
    gc.collect()


# --- Live CUDA / ROCm Hardware + CUDA Graph Tests ---------------------------


def _capture_sum_graph(
    ples: list[nn.Module],
    loader: ModelLoader,
    ids: torch.Tensor,
    out: torch.Tensor,
) -> torch.cuda.CUDAGraph:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        acc = torch.zeros_like(out)
        for ple in stream_rows(ples, loader, ids):
            acc = acc + ple
        out.copy_(acc)
    return graph


@GPU
@pytest.mark.parametrize("quantize", [None, "int8", "trellis"])
def test_gpu_stream_rows_monolithic_cuda_graph_and_multi_shape(
    tmp_path: Path, quantize: str | None
) -> None:
    """Offloaded dense, int8, and uniform Trellis tables capture into ONE monolithic CUDA Graph."""
    device = torch.device("cuda:0")
    torch.manual_seed(101)
    dim = 256 if quantize == "trellis" else 64
    ref = _PleModel(n_layers=4, dim=dim, vocab=64, dtype=torch.bfloat16)
    ckpt, ref_deq = _save_ple_model(
        tmp_path,
        ref,
        quantize=quantize,
        with_shared_scale=(quantize == "int8"),
        name=f"graph_{quantize or 'dense'}.safetensors",
    )
    if quantize == "trellis":
        for i in range(4):
            sp = ckpt[f"layers.{i}.ple.weight"]
            assert isinstance(sp, QuantizedWeightSpec)
            w_gpu = ConvRotTrellisTensor.from_storage(
                {k: v.read_cpu().to(device) for k, v in sp.storage.items()}, sp.metadata
            )
            ref_deq[i] = w_gpu.dequantize()
    else:
        ref_deq = {i: t.to(device) for i, t in ref_deq.items()}

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _PleModel(n_layers=4, dim=dim, vocab=64, dtype=torch.bfloat16)
    ples: list[nn.Module] = [layer.ple for layer in shell.layers]
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device=device,
        offload_tables=ples,
        max_table_cache_bytes=32 * 1024,
    )
    loader.load()
    assert loader.is_offloaded and loader.table_stats is not None and loader.table_stats.num_tables == 4

    with torch.inference_mode():
        ids4 = torch.tensor([0, 7, 31, 63], dtype=torch.int64, device=device)
        torch.testing.assert_close(
            sum(t for t in stream_rows(ples, loader, ids4)),
            sum(ref_deq[i][ids4] for i in range(4)),
            rtol=1e-2,
            atol=1e-2,
        )
        # Capture Graph A (pre-warmed n=4, int64) and Graph B (un-warmed n=2, int32).
        ids_a, out_a = (
            torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device),
            torch.empty((4, dim), dtype=torch.bfloat16, device=device),
        )
        ids_b, out_b = (
            torch.tensor([5, 6], dtype=torch.int32, device=device),
            torch.empty((2, dim), dtype=torch.bfloat16, device=device),
        )
        torch.cuda.synchronize(device)
        g_a = _capture_sum_graph(ples, loader, ids_a, out_a)
        g_b = _capture_sum_graph(ples, loader, ids_b, out_b)
        assert (
            loader._bound.table_loader is not None
            and loader._bound.table_loader._state is not None
            and not ({2, 6} & loader._bound.table_loader._state.num_operations_cache.keys())
        )

        for step_a, step_b in [([0, 15, 32, 63], [11, 44]), ([63, 62, 61, 60], [0, 63]), ([9, 9, 9, 9], [17, 17])]:
            ids_a.copy_(torch.tensor(step_a, dtype=torch.int64, device=device))
            g_a.replay()
            ids_b.copy_(torch.tensor(step_b, dtype=torch.int32, device=device))
            g_b.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_a, sum(ref_deq[i][ids_a] for i in range(4)), rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(
                out_b, sum(ref_deq[i][ids_b.to(torch.int64)] for i in range(4)), rtol=1e-2, atol=1e-2
            )

        # Destroy un-warmed g_b (n=2) before capturing g_s (n=2) to verify zero cross-graph pool leakage.
        del g_b
        gc.collect()
        ids_single, out_single = (
            torch.tensor([3, 19], dtype=torch.int64, device=device),
            torch.empty((2, dim), dtype=torch.bfloat16, device=device),
        )
        g_s = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_s):
            out_single.copy_(lookup_rows(shell.layers[2].ple, loader, ids_single))
        ids_single.copy_(torch.tensor([42, 5], dtype=torch.int64, device=device))
        g_s.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_single, ref_deq[2][ids_single], rtol=1e-2, atol=1e-2)

    loader.unload()
    assert loader.vram_bytes == 0
    loader.close()


@GPU
def test_gpu_dual_offload_stream_and_stream_rows_one_monolithic_graph(tmp_path: Path) -> None:
    """Simultaneous `stream_blocks(layers)` + `stream_rows(ples)` both offloaded inside ONE CUDA Graph."""
    device = torch.device("cuda:0")
    torch.manual_seed(102)
    ref = _PleModel(n_layers=4, dim=128, vocab=64, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="dual_offload.safetensors")

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _PleModel(n_layers=4, dim=128, vocab=64, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device=device,
        offload_blocks=(shell.layers,),
        offload_tables=[layer.ple for layer in shell.layers],
        max_table_cache_bytes=0,  # Force cold NVMe reads on every replay!
        num_block_buffers=2,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.num_streamed_blocks == 4
    assert loader.table_stats is not None and loader.table_stats.num_tables == 4

    ref_gpu = ref.to(device)
    ples = [layer.ple for layer in shell.layers]

    def forward_model(m: _PleModel, ldr: ModelLoader | None, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        h = m.stem(x)
        for layer, ple in zip(
            stream_blocks(m.layers, ldr),
            stream_rows([layer.ple for layer in m.layers], ldr, ids),
            strict=True,
        ):
            h = layer.proj(h) + ple
        return h

    x_buf = torch.randn((4, 128), dtype=torch.bfloat16, device=device) * 0.1
    ids_buf = torch.tensor([0, 5, 19, 63], dtype=torch.int64, device=device)
    out_buf = torch.empty_like(x_buf)

    with torch.inference_mode():
        # Warmup eager + check accuracy.
        eager_out = forward_model(shell, loader, x_buf, ids_buf)
        torch.testing.assert_close(eager_out, forward_model(ref_gpu, None, x_buf, ids_buf), rtol=2e-2, atol=2e-2)

        # Capture BOTH offloaded streams into ONE monolithic CUDA Graph.
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf.copy_(forward_model(shell, loader, x_buf, ids_buf))

        for step in range(4):
            x_buf.copy_(torch.randn((4, 128), dtype=torch.bfloat16, device=device) * 0.1)
            ids_buf.copy_(torch.randint(0, 64, (4,), dtype=torch.int64, device=device))
            g.replay()
            torch.cuda.synchronize(device)
            expected = forward_model(ref_gpu, None, x_buf, ids_buf)
            torch.testing.assert_close(out_buf, expected, rtol=2e-2, atol=2e-2)

        # Also verify transitioning blocks to resident via load(max_vram_bytes=None) while tables stay offloaded.
        loader.load(max_vram_bytes=None)
        assert loader.num_resident_blocks == 4 and loader.num_streamed_blocks == 0
        assert loader.is_offloaded
        res_out = forward_model(shell, loader, x_buf, ids_buf)
        torch.testing.assert_close(res_out, forward_model(ref_gpu, None, x_buf, ids_buf), rtol=2e-2, atol=2e-2)
        # Verify identical model code works inside capture with resident blocks + offloaded tables!
        g_res = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_res):
            out_buf.copy_(forward_model(shell, loader, x_buf, ids_buf))
        ids_buf.copy_(torch.tensor([3, 12, 27, 51], dtype=torch.int64, device=device))
        g_res.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(
            out_buf, forward_model(ref_gpu, None, x_buf, ids_buf), rtol=2e-2, atol=2e-2
        )

    del ples
    loader.close()


@GPU
def test_gpu_eager_staging_pool_stays_bounded_across_varying_prefill_lengths(tmp_path: Path) -> None:
    """Eager 1-shape-per-layout GPU staging buffer stays bounded across many distinct prefill shapes."""
    device = torch.device("cuda:0")
    torch.manual_seed(103)
    ref = _PleModel(n_layers=2, dim=512, vocab=256, dtype=torch.bfloat16)  # 1 KiB/row
    ckpt, _ = _save_ple_model(tmp_path, ref, name="bounded_lru.safetensors")
    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _PleModel(n_layers=2, dim=512, vocab=256, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device=device,
        offload_tables=[layer.ple for layer in shell.layers],
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    base_vram = loader.vram_bytes
    with torch.inference_mode():
        # Run 40 varying prefill lengths (from 1 to 256 rows -> 256 KiB each, would be >10 MiB unbounded).
        for n in range(1, 257, 6):
            ids = torch.arange(n, dtype=torch.int64) % 256
            outs = [t.clone() for t in stream_rows([layer.ple for layer in shell.layers], loader, ids)]
            assert torch.equal(outs[0].cpu(), ref.layers[0].ple.weight[ids])
        # Retains only 1 buffer per layout/shape (<= 512 KiB) instead of hoarding all 40 shapes.
        assert loader.vram_bytes - base_vram <= 512 * 1024

        # Overlapping cross-stream eager GPU ids (constant + varying shapes) + >4096-row prefill.
        s_a, s_b = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
        ples = [layer.ple for layer in shell.layers]
        pending: list[tuple[torch.Tensor, list[torch.Tensor]]] = []
        for step in range(8):
            stream_ctx = s_a if step % 2 == 0 else s_b
            n_rows = 16 if step < 4 else (12 + (step - 4) * 7)
            with torch.cuda.stream(stream_ctx):
                g_ids = torch.randint(0, 256, (n_rows,), dtype=torch.int64, device=device)
                g_outs = [t.clone() for t in stream_rows(ples, loader, g_ids)]
                pending.append((g_ids, g_outs))
        torch.cuda.synchronize(device)
        for g_ids, g_outs in pending:
            ids_cpu = g_ids.cpu()
            assert torch.equal(g_outs[0].cpu(), ref.layers[0].ple.weight[ids_cpu])
            assert torch.equal(g_outs[1].cpu(), ref.layers[1].ple.weight[ids_cpu])
        big_ids = torch.arange(4500, dtype=torch.int64, device=device) % 256
        big_outs = [t.clone() for t in stream_rows(ples, loader, big_ids)]
        assert torch.equal(big_outs[1].cpu(), ref.layers[1].ple.weight[big_ids.cpu()])

    loader.unload()
    assert loader.vram_bytes == 0
    loader.close()

    # Pure-CPU fallback when device="cpu" is paired with a live CUDA HostStore.
    with torch.device("meta"):
        cpu_shell = _PleModel(n_layers=2, dim=512, vocab=256, dtype=torch.bfloat16)
    with ModelLoader(
        cpu_shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_tables=[layer.ple for layer in cpu_shell.layers],
    ) as cpu_loader:
        cpu_loader.load(max_vram_bytes=cpu_loader.min_vram_bytes)
        c_ids = torch.tensor([0, 17, 255], dtype=torch.int64)
        c_outs = list(stream_rows([layer.ple for layer in cpu_shell.layers], cpu_loader, c_ids))
        assert torch.equal(c_outs[0], ref.layers[0].ple.weight[c_ids])
        assert torch.equal(c_outs[1], ref.layers[1].ple.weight[c_ids])
        with prefetch_rows(cpu_shell.layers[0].ple, cpu_loader, c_ids) as take_cpu:
            assert torch.equal(take_cpu(), ref.layers[0].ple.weight[c_ids])
        cpu_loader.close()


@GPU
def test_gpu_cat_quantized_checkpoint_tables(tmp_path: Path) -> None:
    """Sharded quantized tables stitched via `cat_checkpoint_values` work in `stream_rows`."""
    device = torch.device("cuda:0")
    torch.manual_seed(104)
    w0 = make_uniform_trellis(32, 256, seed=41)
    w1 = make_uniform_trellis(32, 256, seed=42)
    f0, m0 = unfold_quantized_checkpoint({"w": w0})
    f1, m1 = unfold_quantized_checkpoint({"w": w1})
    save_file(f0, tmp_path / "qsh0.safetensors", metadata=m0)
    save_file(f1, tmp_path / "qsh1.safetensors", metadata=m1)
    sp0 = open_checkpoint(tmp_path / "qsh0.safetensors")["w"]
    sp1 = open_checkpoint(tmp_path / "qsh1.safetensors")["w"]
    cat_q = cat_checkpoint_values((sp0, sp1), dim=0)

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        emb = nn.Embedding(64, 256, dtype=torch.bfloat16)
    loader = ModelLoader(emb, {"weight": cat_q}, store=host, device=device, offload_tables=(emb,))
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    ids = torch.tensor([0, 31, 32, 63], dtype=torch.int64, device=device)
    got = lookup_rows(emb, loader, ids)
    ref_cat = torch.cat([w0.to(device).dequantize(), w1.to(device).dequantize()], dim=0)
    torch.testing.assert_close(got, ref_cat[ids], rtol=1e-2, atol=1e-2)
    loader.close()


@MULTI_GPU
def test_multi_gpu_table_pool_strict_device_scoping(tmp_path: Path) -> None:
    """Two ModelLoaders on cuda:0 and cuda:1 stay isolated across offloaded and standalone resident tables."""
    torch.manual_seed(105)
    ref = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="mgpu_tbl.safetensors")
    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        s0 = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
        s1 = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    # Layer 0 offloaded + layer 1 resident on cuda:0; layer 1 offloaded + layer 0 resident on cuda:1.
    l0 = ModelLoader(s0, ckpt, store=host, device="cuda:0", offload_tables=[s0.layers[0].ple])  # type: ignore[arg-type]
    l1 = ModelLoader(s1, ckpt, store=host, device="cuda:1", offload_tables=[s1.layers[1].ple])  # type: ignore[arg-type]
    l0.load()
    l1.load()
    ids = torch.tensor([0, 15, 31], dtype=torch.int64)
    with torch.cuda.device(1):
        out0_off = lookup_rows(s0.layers[0].ple, l0, ids)
        out0_res = lookup_rows(s0.layers[1].ple, l0, ids)
        out0_none = lookup_rows(s0.layers[1].ple, None, ids)
        out0_mix = [t.clone() for t in stream_rows([s0.layers[0].ple, s0.layers[1].ple], l0, ids)]
        assert out0_off.device == torch.device("cuda:0")
        assert out0_res.device == torch.device("cuda:0")
        assert out0_none.device == torch.device("cuda:0")
        assert [t.device for t in out0_mix] == [torch.device("cuda:0"), torch.device("cuda:0")]
        assert torch.equal(out0_off.cpu(), ref.layers[0].ple.weight[ids])
        assert torch.equal(out0_res.cpu(), ref.layers[1].ple.weight[ids])
        assert torch.equal(out0_none.cpu(), ref.layers[1].ple.weight[ids])
        assert torch.equal(out0_mix[0].cpu(), ref.layers[0].ple.weight[ids])
        assert torch.equal(out0_mix[1].cpu(), ref.layers[1].ple.weight[ids])
        with pytest.raises(ValueError, match="incompatible with ModelLoader device"):
            lookup_rows(s0.layers[0].ple, l0, ids.to("cuda:1"))
    with torch.cuda.device(0):
        out1_res = lookup_rows(s1.layers[0].ple, l1, ids)
        out1_off = lookup_rows(s1.layers[1].ple, l1, ids)
        out1_none = lookup_rows(s1.layers[0].ple, None, ids)
        out1_mix = [t.clone() for t in stream_rows([s1.layers[0].ple, s1.layers[1].ple], l1, ids)]
        assert out1_res.device == torch.device("cuda:1")
        assert out1_off.device == torch.device("cuda:1")
        assert out1_none.device == torch.device("cuda:1")
        assert [t.device for t in out1_mix] == [torch.device("cuda:1"), torch.device("cuda:1")]
        assert torch.equal(out1_res.cpu(), ref.layers[0].ple.weight[ids])
        assert torch.equal(out1_off.cpu(), ref.layers[1].ple.weight[ids])
        assert torch.equal(out1_none.cpu(), ref.layers[0].ple.weight[ids])
        assert torch.equal(out1_mix[0].cpu(), ref.layers[0].ple.weight[ids])
        assert torch.equal(out1_mix[1].cpu(), ref.layers[1].ple.weight[ids])
    l0.close()
    l1.close()


def test_offload_tables_rejects_rows_exceeding_int32_max(tmp_path: Path) -> None:
    """Tables with > 2^31 - 1 rows fail fast instead of narrowing int64 indices to int32."""
    from piper_loader import _core

    # Build a 4 MiB bfloat16 safetensors file and concat 1024x -> 2^31 rows (> i32::MAX) with 4 MiB on disk.
    chunk_rows = 1 << 21
    path = tmp_path / "chunk4m.safetensors"
    save_file({"w": torch.zeros((chunk_rows, 1), dtype=torch.bfloat16)}, path)
    sl = open_checkpoint(path)["w"]
    cat_too_big = FileTensor.cat([sl] * 1024, dim=0)
    assert cat_too_big.shape == (1 << 31, 1)
    cat_exact_max = FileTensor.cat([sl] * 1023 + [sl.narrow(0, 0, chunk_rows - 1)], dim=0)
    assert cat_exact_max.shape == ((1 << 31) - 1, 1)

    _, host = make_fake_host(max_pinned_bytes=2 << 20, max_pageable_bytes=0)

    class _EmbWrap(nn.Module):
        def __init__(self, n: int) -> None:
            super().__init__()
            self.emb = nn.Embedding(n, 1, dtype=torch.bfloat16)

    with torch.device("meta"):
        too_big_mod = _EmbWrap(1 << 31)
    with pytest.raises(ValueError, match="exceeding the supported maximum"):
        ModelLoader(
            too_big_mod,
            {"emb.weight": cat_too_big},
            store=host,
            device="meta",
            offload_tables=[too_big_mod.emb],
        )

    # Direct Rust `MailboxStager::register_row_table` also rejects `> i32::MAX` rows.
    raw_big = _core.RowStore([[cat_too_big._raw]], direct_io=False, max_cache_bytes=0)
    stager = _core.MailboxStager(host.runtime._raw, 2, 16, 1, [64], 8, False, 0)
    try:
        with pytest.raises(ValueError, match="int32 index limit"):
            stager.register_row_table(raw_big, [0], [2], [raw_big])

        # Exact boundary `2^31 - 1` rows is accepted by both `ModelLoader` and `MailboxStager`.
        raw_ok = _core.RowStore([[cat_exact_max._raw]], direct_io=False, max_cache_bytes=0)
        tag = stager.register_row_table(raw_ok, [0], [2], [raw_ok])
        assert tag > 0
        raw_ok.close()
    finally:
        stager.close()
        raw_big.close()

    # Exact `2^31 - 1` boundary: valid max index `(1 << 31) - 2` succeeds and OOB `2^31 - 1` fails.
    with torch.device("meta"):
        ok_mod = _EmbWrap((1 << 31) - 1)
    ok_loader = ModelLoader(
        ok_mod,
        {"emb.weight": cat_exact_max},
        store=host,
        device="cpu",
        offload_tables=[ok_mod.emb],
    )
    ok_loader.load(max_vram_bytes=0)
    out = lookup_rows(ok_mod.emb, ok_loader, torch.tensor([0, (1 << 31) - 2], dtype=torch.int64))
    assert out.shape == (2, 1) and torch.equal(out, torch.zeros((2, 1), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="out of bounds"):
        lookup_rows(ok_mod.emb, ok_loader, torch.tensor([(1 << 31) - 1], dtype=torch.int64))
    ok_loader.close()


def test_offload_tables_narrow_integer_ids_do_not_wrap_bounds(tmp_path: Path) -> None:
    """Narrow IDs (uint8/int8/int16) widen before bounds checks when total_rows exceeds dtype max."""
    torch.manual_seed(404)
    ref = _PleModel(n_layers=1, dim=16, vocab=256, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="narrow_ids.safetensors")
    _, host = make_fake_host(max_pinned_bytes=2 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _PleModel(n_layers=1, dim=16, vocab=256, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        ckpt,
        store=host,
        device="cpu",
        offload_tables=[shell.layers[0].ple],  # type: ignore[arg-type]
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    expected = ref.layers[0].ple.weight
    for dt, vals in [
        (torch.uint8, [0, 127, 255]),
        (torch.int8, [0, 42, 127]),
        (torch.int16, [0, 128, 255]),
    ]:
        ids = torch.tensor(vals, dtype=dt)
        got = lookup_rows(shell.layers[0].ple, loader, ids)
        assert torch.equal(got, expected[ids.to(torch.int64)])
    with pytest.raises(ValueError, match="out of bounds"):
        lookup_rows(shell.layers[0].ple, loader, torch.tensor([-1, 0], dtype=torch.int8))
    loader.close()


def test_offload_tables_dynamic_mailbox_sizing_batched_decode_and_large_prefill_dedup(
    tmp_path: Path,
) -> None:
    """Table mailbox scales up to 2048 entries, preserves prompt-wide dedup, and batches PLE tail layers."""
    from piper_loader._packing import align_up
    from piper_loader._staging import MAILBOX_MAX_ENTRIES, compute_mailbox_max_entries
    from piper_loader._table_ops import plan_table_batches

    # Dynamic bounce-budget sizing: small PLE rows reach 2048; wide rows clamp down to HostMailbox min 16.
    assert [
        compute_mailbox_max_entries(
            MAILBOX_MAX_ENTRIES,
            entry_bytes=sum(align_up(max(slab_bytes, 64), 64) for slab_bytes in slabs),
        )
        for slabs in ([512], [256, 64], [4096], [8192], [16384], [262144], [2 << 20])
    ] == [2048, 2048, 2048, 2048, 1024, 64, 16]

    torch.manual_seed(505)
    ref = _PleModel(n_layers=6, dim=256, vocab=64, dtype=torch.bfloat16)  # 512 B/row
    ckpt, _ = _save_ple_model(tmp_path, ref, name="ple_batch_prefill.safetensors")
    _, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _PleModel(n_layers=6, dim=256, vocab=64, dtype=torch.bfloat16)
    ples = [layer.ple for layer in shell.layers]
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_tables=ples,
        max_table_cache_bytes=0,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert (
        loader._bound.table_loader is not None
        and loader._bound.table_loader._state is not None
        and loader._bound.table_loader._state.mailbox is not None
    )
    assert loader._bound.table_loader._state.mailbox.max_entries == 2048

    entries = loader._bound.table_loader._specs
    # Decode (n=1): 3x geometric ramp (1, 3, 9, 27, ...) keeps layer-0 TTFT minimal while hiding
    # subsequent batches behind prior layers' compute.
    dec_batches = plan_table_batches(entries, 1, max_mailbox_entries=2048)
    assert [b.table_ids for b in dec_batches] == [(0,), (1, 2, 3), (4, 5)]
    deep_entries = [entries[0]] * 30
    deep_batches = plan_table_batches(deep_entries, 1, max_mailbox_entries=2048)
    assert [len(b.specs) for b in deep_batches] == [1, 3, 9, 17]
    # Interleaved non-TableEntry modules split runs cleanly without dropping subsequent entries.
    inter_batches = plan_table_batches(
        [entries[0], entries[1], shell.stem, entries[2], entries[3]], 1, max_mailbox_entries=2048
    )
    assert [(b.start_position, b.table_ids) for b in inter_batches] == [
        (0, (0,)),
        (1, (1,)),
        (3, (2, 3)),
    ]
    # Large prefill (n=1024): layer 0 solo + 2-table batches (2048 rows) up to 2048 max_entries.
    mid_batches = plan_table_batches(entries, 1024, max_mailbox_entries=2048)
    assert [b.table_ids for b in mid_batches] == [(0,), (1, 2), (3, 4), (5,)]
    # 2048-row prefill: 1 table per batch (1 doorbell per layer instead of 32).
    big_batches = plan_table_batches(entries, 2048, max_mailbox_entries=2048)
    assert [b.table_ids for b in big_batches] == [(0,), (1,), (2,), (3,), (4,), (5,)]

    # 256-token prefill with only 16 unique tokens: full prompt-wide dedup (16 disk reads/layer, not 4x64 chunks!).
    ids_256 = torch.arange(256, dtype=torch.int64) % 16
    st0 = loader.table_stats
    assert st0 is not None
    outs_256 = [t.clone() for t in stream_rows(ples, loader, ids_256)]
    st1 = loader.table_stats
    assert st1 is not None
    assert st1.disk_reads - st0.disk_reads == 6 * 16
    assert st1.deduplicated_rows - st0.deduplicated_rows == 6 * (256 - 16)
    for i, out in enumerate(outs_256):
        assert torch.equal(out, ref.layers[i].ple.weight[ids_256])

    # Early break mid-batch (after layer 2 inside [1..3]) leaves loader clean for subsequent calls.
    ids_1 = torch.tensor([11], dtype=torch.int64)
    seen: list[torch.Tensor] = []
    for idx_i, out in enumerate(stream_rows(ples, loader, ids_1)):
        seen.append(out.clone())
        if idx_i == 2:
            break
    assert len(seen) == 3
    for i, out in enumerate(seen):
        assert torch.equal(out, ref.layers[i].ple.weight[ids_1])
    # Full decode after early break returns exact rows for all 6 layers.
    full_dec = [t.clone() for t in stream_rows(ples, loader, ids_1)]
    for i, out in enumerate(full_dec):
        assert torch.equal(out, ref.layers[i].ple.weight[ids_1])

    loader.close()


def test_offload_tables_interleaved_resident_and_offloaded_batches(tmp_path: Path) -> None:
    """Interleaved resident (outside `offload_tables`) + offloaded tables split batches cleanly."""
    torch.manual_seed(508)
    ref = _PleModel(n_layers=6, dim=256, vocab=64, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="ple_interleaved.safetensors")
    _, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    ids_1 = torch.tensor([11], dtype=torch.int64)

    with torch.device("meta"):
        mix_shell = _PleModel(n_layers=6, dim=256, vocab=64, dtype=torch.bfloat16)
    with ModelLoader(
        mix_shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_tables=[mix_shell.layers[i].ple for i in range(1, 6)],
        max_table_cache_bytes=0,
    ) as mix_loader:
        mix_loader.load()
        assert mix_shell.layers[0].ple.weight.device.type == "cpu"
        assert mix_shell.layers[1].ple.weight.device.type == "meta"
        order = (1, 2, 0, 3, 4)
        interleaved = [mix_shell.layers[i].ple for i in order]
        inter_outs = [t.clone() for t in stream_rows(interleaved, mix_loader, ids_1)]
        for layer_idx, out in zip(order, inter_outs, strict=True):
            assert torch.equal(out, ref.layers[layer_idx].ple.weight[ids_1])


def test_offload_tables_single_buffer_capture_reuse_and_group_tag_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-stream capture reuses 1 buffer per shape across batches; group-tag cap falls back cleanly."""
    from piper_loader import _tables

    torch.manual_seed(507)
    ref = _PleModel(n_layers=4, dim=64, vocab=32, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="cap_single_buf.safetensors")
    rt, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _PleModel(n_layers=4, dim=64, vocab=32, dtype=torch.bfloat16)
    ples = [layer.ple for layer in shell.layers]
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_tables=ples,
        max_table_cache_bytes=0,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    table_loader = loader._bound.table_loader
    assert table_loader is not None
    ids_1 = torch.tensor([3], dtype=torch.int64)
    ids_2 = torch.tensor([3, 7], dtype=torch.int64)
    row_bytes = int(ref.layers[0].ple.weight[0].nbytes)

    # 1) Warmup & capture 1-buffer key `(layout, 1)` via single-table lookup.
    _ = lookup_rows(ples[0], loader, ids_1)
    rt._raw.set_fake_capturing(True)
    try:
        assert torch.equal(lookup_rows(ples[0], loader, ids_1), ref.layers[0].ple.weight[ids_1])
    finally:
        rt._raw.set_fake_capturing(False)
    assert table_loader.vram_bytes == row_bytes

    # 2) Interleaved `[L0, non-table, L1]` reuses the exact same single captured buffer (no 2x ping-pong).
    two_single_targets = [ples[0], shell.stem, ples[1]]
    rt._raw.set_fake_capturing(True)
    try:
        outs = [t.clone() for t in stream_rows(two_single_targets, loader, ids_1)]
        assert torch.equal(outs[0], ref.layers[0].ple.weight[ids_1])
        assert torch.equal(outs[2], ref.layers[1].ple.weight[ids_1])
        # Un-warmed shape (2 rows) captured directly allocates a graph-private buffer cleanly.
        assert torch.equal(lookup_rows(ples[0], loader, ids_2), ref.layers[0].ple.weight[ids_2])
    finally:
        rt._raw.set_fake_capturing(False)
    assert table_loader._state is not None
    assert len(table_loader._state.graph_private_buffers) == 1
    assert table_loader.vram_bytes == 3 * row_bytes

    # 3) Group tag cap (`_MAX_GROUP_TAGS = 1`): first multi-table group registers, second falls back.
    monkeypatch.setattr(_tables, "_MAX_GROUP_TAGS", 1)
    outs_a = [t.clone() for t in stream_rows(ples, loader, ids_1)]
    outs_b = [t.clone() for t in stream_rows([ples[0], ples[2], ples[3]], loader, ids_1)]
    assert len(table_loader._state.batch_tags) == len(ples) + 1
    assert (1, 2, 3) in table_loader._state.batch_tags and (2, 3) not in table_loader._state.batch_tags
    for i, out in enumerate(outs_a):
        assert torch.equal(out, ref.layers[i].ple.weight[ids_1])
    for layer_idx, out in zip((0, 2, 3), outs_b, strict=True):
        assert torch.equal(out, ref.layers[layer_idx].ple.weight[ids_1])
    loader.close()


def test_prefetch_rows_cpu_guards_cleanup_and_capture(tmp_path: Path) -> None:
    """`prefetch_rows` enforces one-shot/active guards, releases on take, and cleans up on errors."""
    torch.manual_seed(601)
    ref = _PleModel(n_layers=2, dim=64, vocab=48, dtype=torch.bfloat16)
    ckpt_dense, _ = _save_ple_model(tmp_path, ref, name="pf_dense.safetensors")
    rt, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    ids = torch.tensor([[0, 5], [17, 47]], dtype=torch.int64)

    # Standalone (`loader=None`), one-shot double-take & post-exit rejection.
    with prefetch_rows(ref.layers[0].ple, None, ids) as take_standalone:
        assert torch.equal(take_standalone(), ref.layers[0].ple.weight[ids])
        with pytest.raises(RuntimeError, match="already been taken"):
            take_standalone()
    with prefetch_rows(ref.layers[0].ple, None, ids) as unconsumed_standalone:
        pass
    with pytest.raises(RuntimeError, match="after exiting"):
        unconsumed_standalone()

    with torch.device("meta"):
        shell = _PleModel(n_layers=2, dim=64, vocab=48, dtype=torch.bfloat16)
    with ModelLoader(
        shell, ckpt_dense, store=host, device="cpu", offload_tables=(shell.layers[0].ple,)  # type: ignore[arg-type]
    ) as loader:
        with pytest.raises(RuntimeError, match="not loaded"), prefetch_rows(shell.layers[0].ple, loader, ids):
            pass
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        with prefetch_rows(shell.layers[1].ple, loader, ids) as take_res:
            assert torch.equal(take_res(), ref.layers[1].ple.weight[ids])

        with prefetch_rows(shell.layers[0].ple, loader, ids) as take_off:
            with pytest.raises(RuntimeError, match="Nested"):
                lookup_rows(shell.layers[0].ple, loader, ids)
            with pytest.raises(RuntimeError, match=r"prefetch_rows\(\) is active"):
                loader.unload()
            first = take_off()
            other = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
            assert torch.equal(lookup_rows(shell.layers[0].ple, loader, other), ref.layers[0].ple.weight[other])
            assert torch.equal(first, ref.layers[0].ple.weight[ids])

        # Unconsumed exit, exception before take(), empty ids, and OOB bounds checks.
        with prefetch_rows(shell.layers[0].ple, loader, ids) as skipped_take:
            pass
        with pytest.raises(RuntimeError, match="after exiting"):
            skipped_take()
        with pytest.raises(KeyError, match="boom"), prefetch_rows(shell.layers[0].ple, loader, ids):
            raise KeyError("boom")
        with prefetch_rows(shell.layers[0].ple, loader, torch.empty((2, 0), dtype=torch.int64)) as take_empty:
            assert take_empty().shape == (2, 0, 64)
        with pytest.raises(ValueError, match="out of bounds"), prefetch_rows(
            shell.layers[0].ple, loader, torch.tensor([99], dtype=torch.int64)
        ):
            pass


def test_prefetch_rows_fake_capture_and_oob_latch(tmp_path: Path) -> None:
    """FakeGpuRuntime capture exercises non-blocking submit/complete, unconsumed exit, and OOB latch."""
    torch.manual_seed(605)
    ref = _PleModel(n_layers=1, dim=64, vocab=48, dtype=torch.bfloat16)
    ckpt_dense, _ = _save_ple_model(tmp_path, ref, name="pf_cap.safetensors")
    rt, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    ids = torch.tensor([[0, 5], [17, 47]], dtype=torch.int64)
    with torch.device("meta"):
        shell = _PleModel(n_layers=1, dim=64, vocab=48, dtype=torch.bfloat16)
    with ModelLoader(
        shell, ckpt_dense, store=host, device="cpu", offload_tables=(shell.layers[0].ple,)  # type: ignore[arg-type]
    ) as loader:
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        rt._raw.set_fake_capturing(True)
        try:
            with prefetch_rows(shell.layers[0].ple, loader, ids) as take_cap:
                assert torch.equal(take_cap(), ref.layers[0].ple.weight[ids])
            with prefetch_rows(shell.layers[0].ple, loader, ids):
                pass
            with pytest.raises(RuntimeError, match="out of bounds"), prefetch_rows(
                shell.layers[0].ple, loader, torch.tensor([99], dtype=torch.int64)
            ) as take_oob:
                take_oob()
        finally:
            rt._raw.set_fake_capturing(False)


def _assert_dual_ring_table_mailbox_guards(mb: object, tag: int, max_ent: int) -> None:
    slab = torch.zeros((4, 16), dtype=torch.uint8)
    ids4 = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    mb.fetch_slabs((slab,), ids4, 4, tag, is_async=True)  # type: ignore[attr-defined]
    mb.fetch_slabs((slab,), ids4, 4, tag, is_async=True)  # type: ignore[attr-defined]
    assert mb.has_pending and mb.num_free_rings == 0  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="already has a pending"):
        mb.fetch_slabs((slab,), ids4, 4, tag)  # type: ignore[attr-defined]
    assert mb.finish_next() and mb.finish_next()  # type: ignore[attr-defined]
    assert not mb.has_pending and mb.num_free_rings == mb.num_rings  # type: ignore[attr-defined]
    assert not mb.finish_next()  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="max_entries"):
        mb.fetch_slabs(  # type: ignore[attr-defined]
            (slab,), torch.zeros((max_ent + 1,), dtype=torch.int32), max_ent + 1, tag, is_async=True
        )


def test_prefetch_rows_quantized_meta_odd_byte_oversized_and_mailbox_guards(tmp_path: Path) -> None:
    """`prefetch_rows` handles quantized int8, meta, odd-byte unpad, oversized >max_entries, and mailbox guards."""
    torch.manual_seed(603)
    ref = _PleModel(n_layers=1, dim=64, vocab=48, dtype=torch.bfloat16)
    ckpt_q, ref_q = _save_ple_model(tmp_path, ref, quantize="int8", name="pf_int8.safetensors")
    ckpt_d, _ = _save_ple_model(tmp_path, ref, name="pf_meta.safetensors")
    _, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    ids = torch.tensor([[0, 5], [17, 47]], dtype=torch.int64)

    with torch.device("meta"):
        q_shell = _PleModel(n_layers=1, dim=64, vocab=48, dtype=torch.bfloat16)
    with ModelLoader(
        q_shell, ckpt_q, store=host, device="cpu", offload_tables=(q_shell.layers[0].ple,)  # type: ignore[arg-type]
    ) as q_loader:
        q_loader.load()
        with prefetch_rows(q_shell.layers[0].ple, q_loader, ids) as take_q:
            torch.testing.assert_close(take_q(), ref_q[0][ids])

    with torch.device("meta"):
        m_shell = _PleModel(n_layers=1, dim=64, vocab=48, dtype=torch.bfloat16)
    with ModelLoader(
        m_shell, ckpt_d, store=host, device="meta", offload_tables=(m_shell.layers[0].ple,)  # type: ignore[arg-type]
    ) as m_loader:
        m_loader.load()
        with prefetch_rows(
            m_shell.layers[0].ple, m_loader, torch.empty((2, 3), dtype=torch.int64, device="meta")
        ) as take_meta:
            m_out = take_meta()
            assert m_out.device.type == "meta" and m_out.shape == (2, 3, 64)

    odd_w = torch.randn((24, 3), dtype=torch.bfloat16)
    wide_w = torch.randn((32, 64 * 1024), dtype=torch.bfloat16)
    save_file({"odd": odd_w, "wide": wide_w}, tmp_path / "odd_wide.safetensors")
    ow_idx = SafetensorsIndex.open(tmp_path / "odd_wide.safetensors")

    class _OddWide(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.odd = nn.Embedding(24, 3, dtype=torch.bfloat16)
            self.wide = nn.Embedding(32, 64 * 1024, dtype=torch.bfloat16)

    with torch.device("meta"):
        ow_shell = _OddWide()
    with ModelLoader(
        ow_shell,
        {"odd.weight": ow_idx["odd"], "wide.weight": ow_idx["wide"]},
        store=host,
        device="cpu",
        offload_tables=(ow_shell.odd, ow_shell.wide),
    ) as ow_loader:
        ow_loader.load()
        assert (
            ow_loader._bound.table_loader is not None
            and ow_loader._bound.table_loader._state is not None
            and ow_loader._bound.table_loader._state.mailbox is not None
        )
        mb = ow_loader._bound.table_loader._state.mailbox
        max_ent = mb.max_entries
        assert max_ent == 64
        odd_ids = torch.tensor([0, 7, 23, 7], dtype=torch.int64)
        with prefetch_rows(ow_shell.odd, ow_loader, odd_ids) as take_odd:
            assert torch.equal(take_odd(), odd_w[odd_ids])
        over_ids = torch.arange(max_ent + 17, dtype=torch.int64) % 24
        with prefetch_rows(ow_shell.odd, ow_loader, over_ids) as take_over:
            assert torch.equal(take_over(), odd_w[over_ids])

        _assert_dual_ring_table_mailbox_guards(
            mb, ow_loader._bound.table_loader._state.batch_tags[(0,)], max_ent
        )


@GPU
@pytest.mark.parametrize("quantize", [None, "int8", "trellis"])
def test_gpu_prefetch_rows_single_stream_graph_and_chaining(
    tmp_path: Path, quantize: str | None
) -> None:
    """Single-stream `prefetch_rows` captures into one CUDA/HIP Graph, chains cleanly, and releases VRAM."""
    device = torch.device("cuda:0")
    torch.manual_seed(602)
    dim = 256 if quantize == "trellis" else 64
    ref = _PleModel(n_layers=3, dim=dim, vocab=64, dtype=torch.bfloat16)
    ckpt, ref_deq = _save_ple_model(
        tmp_path,
        ref,
        quantize=quantize,
        with_shared_scale=(quantize == "int8"),
        name=f"gpu_prefetch_{quantize or 'dense'}.safetensors",
    )
    if quantize == "trellis":
        for i in range(3):
            sp = ckpt[f"layers.{i}.ple.weight"]
            assert isinstance(sp, QuantizedWeightSpec)
            w_gpu = ConvRotTrellisTensor.from_storage(
                {k: v.read_cpu().to(device) for k, v in sp.storage.items()}, sp.metadata
            )
            ref_deq[i] = w_gpu.dequantize()
    else:
        ref_deq = {i: t.to(device) for i, t in ref_deq.items()}

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _PleModel(n_layers=3, dim=dim, vocab=64, dtype=torch.bfloat16)
    ples = [layer.ple for layer in shell.layers]
    loader = ModelLoader(
        shell, ckpt, store=host, device=device, offload_tables=ples, max_table_cache_bytes=0  # type: ignore[arg-type]
    )
    loader.load()
    assert loader._bound.table_loader is not None and not hasattr(loader._bound.table_loader, "_streams")

    x_buf = torch.randn((4, dim), dtype=torch.bfloat16, device=device) * 0.1
    ids_a = torch.tensor([0, 7, 31, 63], dtype=torch.int64, device=device)
    ids_b = torch.tensor([1, 8, 15, 42], dtype=torch.int64, device=device)
    out_buf = torch.empty((4, dim), dtype=torch.bfloat16, device=device)

    def _run_step() -> torch.Tensor:
        with prefetch_rows(ples[1], loader, ids_a) as take_l1:
            h = shell.layers[0].proj(x_buf)
            ple1 = take_l1()
            h = shell.layers[1].proj(h + ple1)
            with prefetch_rows(ples[2], loader, ids_b) as take_l2:
                h = shell.layers[2].proj(h)
                ple2 = take_l2()
            return h + ple2

    def _run_ref() -> torch.Tensor:
        h = shell.layers[0].proj(x_buf)
        h = shell.layers[1].proj(h + ref_deq[1][ids_a])
        return shell.layers[2].proj(h) + ref_deq[2][ids_b]

    with torch.inference_mode():
        torch.testing.assert_close(_run_step(), _run_ref(), rtol=2e-2, atol=2e-2)
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf.copy_(_run_step())
        for step_a, step_b in [([3, 19, 44, 63], [62, 11, 0, 5]), ([9, 9, 9, 9], [17, 17, 17, 17])]:
            ids_a.copy_(torch.tensor(step_a, dtype=torch.int64, device=device))
            ids_b.copy_(torch.tensor(step_b, dtype=torch.int64, device=device))
            g.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_buf, _run_ref(), rtol=2e-2, atol=2e-2)

    loader.unload()
    assert loader.vram_bytes == 0
    loader.close()


@GPU
def test_gpu_prefetch_rows_error_recovery_cross_stream_and_oversized(tmp_path: Path) -> None:
    """Live GPU `prefetch_rows` recovers on unconsumed/exception/stream-mismatch and handles >2048 rows."""
    device = torch.device("cuda:0")
    torch.manual_seed(604)
    ref = _PleModel(n_layers=2, dim=64, vocab=64, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="gpu_pf_resilience.safetensors")
    ref_w0 = ref.layers[0].ple.weight.to(device)
    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _PleModel(n_layers=2, dim=64, vocab=64, dtype=torch.bfloat16)
    ples = [layer.ple for layer in shell.layers]
    loader = ModelLoader(
        shell, ckpt, store=host, device=device, offload_tables=ples, max_table_cache_bytes=0  # type: ignore[arg-type]
    )
    loader.load()
    ids = torch.tensor([0, 7, 31, 63], dtype=torch.int64, device=device)

    with torch.inference_mode():
        # Unconsumed exit, exception before take(), and wrong-stream take() all leave mailbox clean.
        with prefetch_rows(ples[0], loader, ids):
            pass
        with pytest.raises(RuntimeError, match="layer0_fail"), prefetch_rows(ples[0], loader, ids):
            raise RuntimeError("layer0_fail")
        other_stream = torch.cuda.Stream(device=device)
        with pytest.raises(RuntimeError, match="same CUDA/HIP stream"):
            with prefetch_rows(ples[0], loader, ids) as take_bad, torch.cuda.stream(other_stream):
                take_bad()
        # Resuming stream_rows() on a different stream also fails cleanly and completes pending doorbell.
        bad_gen = stream_rows(ples, loader, ids)
        try:
            _ = next(bad_gen)
            with pytest.raises(RuntimeError, match="same CUDA/HIP stream"), torch.cuda.stream(other_stream):
                _ = next(bad_gen)
        finally:
            bad_gen.close()
        with prefetch_rows(ples[0], loader, ids) as take_ok:
            torch.testing.assert_close(take_ok(), ref_w0[ids], rtol=1e-2, atol=1e-2)

        # Alternating eager streams s_a / s_b without synchronize() serialize cleanly on 1 mailbox.
        s_a, s_b = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for step in range(6):
            with torch.cuda.stream(s_a if step % 2 == 0 else s_b):
                g_ids = torch.randint(0, 64, (8 + step,), dtype=torch.int64, device=device)
                with prefetch_rows(ples[0], loader, g_ids) as take_s:
                    pairs.append((g_ids, take_s()))
        torch.cuda.synchronize(device)
        for g_ids, got_t in pairs:
            torch.testing.assert_close(got_t, ref_w0[g_ids], rtol=1e-2, atol=1e-2)

        # Oversized (> 2048 rows) prefetch falls back cleanly to single-stream auto-chunking.
        big_ids = torch.arange(4500, dtype=torch.int64, device=device) % 64
        with prefetch_rows(ples[0], loader, big_ids) as take_big:
            torch.testing.assert_close(take_big(), ref_w0[big_ids], rtol=1e-2, atol=1e-2)

    loader.unload()
    assert loader.vram_bytes == 0
    loader.close()


@GPU
def test_gpu_multi_layout_cross_stream_eager_buffer_lifetimes(tmp_path: Path) -> None:
    """Alternating eager streams across distinct layouts record_stream before reusing/evicting buffers."""
    device = torch.device("cuda:0")
    torch.manual_seed(606)
    w_a = torch.randn((32, 64), dtype=torch.bfloat16)
    w_b = torch.randn((32, 128), dtype=torch.bfloat16)
    save_file({"a": w_a, "b": w_b}, tmp_path / "multi_layout_streams.safetensors")
    ml_idx = SafetensorsIndex.open(tmp_path / "multi_layout_streams.safetensors")
    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    class _TwoLayouts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Embedding(32, 64, dtype=torch.bfloat16)
            self.b = nn.Embedding(32, 128, dtype=torch.bfloat16)

    with torch.device("meta"):
        ml_shell = _TwoLayouts()
    with ModelLoader(
        ml_shell,
        {"a.weight": ml_idx["a"], "b.weight": ml_idx["b"]},
        store=host,
        device=device,
        offload_tables=(ml_shell.a, ml_shell.b),
    ) as ml_loader:
        ml_loader.load()
        default_stream = torch.cuda.current_stream(device)
        sa, sb = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
        id8 = torch.arange(8, dtype=torch.int64, device=device)
        id12 = torch.arange(12, dtype=torch.int64, device=device)
        sa.wait_stream(default_stream)
        sb.wait_stream(default_stream)
        id8.record_stream(sa)
        id8.record_stream(sb)
        id12.record_stream(sb)
        with torch.inference_mode():
            with torch.cuda.stream(sa):
                out_a1 = lookup_rows(ml_shell.a, ml_loader, id8)
            with torch.cuda.stream(sb):
                out_b1 = lookup_rows(ml_shell.b, ml_loader, id8)
                out_a2 = lookup_rows(ml_shell.a, ml_loader, id8)
                out_a3 = lookup_rows(ml_shell.a, ml_loader, id12)
            with torch.cuda.stream(sa):
                _ = torch.ones((8, 64), dtype=torch.bfloat16, device=device) * 9.0
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_a1.cpu(), w_a[id8.cpu()])
            torch.testing.assert_close(out_b1.cpu(), w_b[id8.cpu()])
            torch.testing.assert_close(out_a2.cpu(), w_a[id8.cpu()])
            torch.testing.assert_close(out_a3.cpu(), w_a[id12.cpu()])


@GPU
@pytest.mark.parametrize("quantize", [None, "int8"])
def test_gpu_batched_ple_decode_and_256_prefill_graph_accuracy(
    tmp_path: Path, quantize: str | None
) -> None:
    """Multi-layer PLE decode batching (dense & quantized) and >64-row prefill match exact references on GPU."""
    device = torch.device("cuda:0")
    torch.manual_seed(506)
    ref = _PleModel(n_layers=8, dim=256, vocab=64, dtype=torch.bfloat16)
    ckpt, ref_deq = _save_ple_model(
        tmp_path,
        ref,
        quantize=quantize,
        with_shared_scale=False,  # Identical layout_key across all 8 layers -> geometric batched decode!
        name=f"gpu_batch_{quantize or 'dense'}.safetensors",
    )
    ref_deq = {i: t.to(device) for i, t in ref_deq.items()}
    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=16 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _PleModel(n_layers=8, dim=256, vocab=64, dtype=torch.bfloat16)
    ples = [layer.ple for layer in shell.layers]
    loader = ModelLoader(
        shell,
        ckpt,  # type: ignore[arg-type]
        store=host,
        device=device,
        offload_tables=ples,
        max_table_cache_bytes=0,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert (
        loader._bound.table_loader is not None
        and loader._bound.table_loader._state is not None
        and loader._bound.table_loader._state.mailbox is not None
    )
    assert loader._bound.table_loader._state.mailbox.max_entries == 2048

    with torch.inference_mode():
        # Eager 256-token prefill with 16 unique tokens -> single-doorbell dedup per layer!
        ids_256 = (torch.arange(256, dtype=torch.int64, device=device) % 16)
        st0 = loader.table_stats
        assert st0 is not None
        prefill_outs = [t.clone() for t in stream_rows(ples, loader, ids_256)]
        torch.cuda.synchronize(device)
        st1 = loader.table_stats
        assert st1 is not None
        assert st1.disk_reads - st0.disk_reads == 8 * 16
        for i, out in enumerate(prefill_outs):
            torch.testing.assert_close(out, ref_deq[i][ids_256], rtol=1e-2, atol=1e-2)

        # Warmup + capture 8-layer batched decode graph ([L0] + [L1..L3] + [L4..L7]) with dynamic IDs.
        ids_1 = torch.tensor([5], dtype=torch.int64, device=device)
        out_sum = torch.empty((1, 256), dtype=torch.bfloat16, device=device)
        torch.testing.assert_close(
            sum(t for t in stream_rows(ples, loader, ids_1)),
            sum(ref_deq[i][ids_1] for i in range(8)),
            rtol=1e-2,
            atol=1e-2,
        )
        torch.cuda.synchronize(device)
        g = _capture_sum_graph(ples, loader, ids_1, out_sum)
        for token_id in (0, 17, 63, 42):
            ids_1.fill_(token_id)
            g.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(
                out_sum, sum(ref_deq[i][ids_1] for i in range(8)), rtol=1e-2, atol=1e-2
            )
    loader.close()


def test_table_helpers_reject_meta_weight_with_concrete_ids(tmp_path: Path) -> None:
    """Forgetting `loader=` on `offload_tables` or `meta` tables rejects concrete `ids`."""
    from piper_kernels.weights import ConvRotInt8Tensor

    torch.manual_seed(607)
    ref = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    ckpt, _ = _save_ple_model(tmp_path, ref, name="meta_guard.safetensors")
    _, host = make_fake_host(max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    with ModelLoader(
        shell, ckpt, store=host, device="cpu", offload_tables=[layer.ple for layer in shell.layers]  # type: ignore[arg-type]
    ).load() as loader:
        assert loader.is_loaded
        ids = torch.tensor([0, 3, 7], dtype=torch.int64)
        empty_ids = torch.empty((2, 0), dtype=torch.int64)
        for bad_ids in (ids, empty_ids):
            with pytest.raises(RuntimeError, match="meta table weight"):
                lookup_rows(shell.layers[0].ple, None, bad_ids)
            with pytest.raises(RuntimeError, match="meta table weight"):
                list(stream_rows([shell.layers[0].ple], None, bad_ids))
            with pytest.raises(RuntimeError, match="meta table weight"):
                with prefetch_rows(shell.layers[0].ple, None, bad_ids) as take_rows:
                    take_rows()

        # Pure meta dry-run (`meta` weight + `meta` ids) still works.
        meta_ids = torch.empty((2, 3), dtype=torch.int64, device="meta")
        meta_out = lookup_rows(shell.layers[0].ple, None, meta_ids)
        assert meta_out.device.type == "meta" and meta_out.shape == (2, 3, 64)

    # QuantizedWeight on `meta` must also reject concrete `ids` (and accept `meta` `ids`).
    q_meta = QuantizedWeightSpec.from_weight(
        ConvRotInt8Tensor.from_hp(torch.randn((32, 64), dtype=torch.bfloat16), group_size=64)
    ).to_meta()

    class _QuantTable(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(q_meta, requires_grad=False)

    q_mod = _QuantTable()
    with pytest.raises(RuntimeError, match="meta table weight"):
        lookup_rows(q_mod, None, torch.tensor([0, 1], dtype=torch.int64))
    q_meta_out = lookup_rows(q_mod, None, torch.empty((2,), dtype=torch.int64, device="meta"))
    assert q_meta_out.device.type == "meta" and q_meta_out.shape == (2, 64)

    # `ModelLoader(..., device="meta", offload_tables=...)` must also reject concrete `ids`.
    with torch.device("meta"):
        meta_shell = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    with ModelLoader(
        meta_shell, ckpt, store=host, device="meta", offload_tables=[meta_shell.layers[0].ple]  # type: ignore[arg-type]
    ).load() as meta_loader:
        for bad_ids in (
            torch.tensor([0, 3], dtype=torch.int64),
            torch.empty((2, 0), dtype=torch.int64),
        ):
            with pytest.raises(RuntimeError, match="meta table weight"):
                lookup_rows(meta_shell.layers[0].ple, meta_loader, bad_ids)
            with pytest.raises(RuntimeError, match="meta table weight"):
                list(
                    stream_rows(
                        [meta_shell.layers[0].ple, meta_shell.layers[1].ple], meta_loader, bad_ids
                    )
                )
            with pytest.raises(RuntimeError, match="meta table weight"):
                with prefetch_rows(meta_shell.layers[0].ple, meta_loader, bad_ids) as take_rows:
                    take_rows()
        meta_ids = torch.empty((2, 3), dtype=torch.int64, device="meta")
        outs = list(
            stream_rows([meta_shell.layers[0].ple, meta_shell.layers[1].ple], meta_loader, meta_ids)
        )
        assert all(out.device.type == "meta" and out.shape == (2, 3, 64) for out in outs)


def test_table_loader_meta_vram_bytes_and_unload_sync_failure_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#61 [P2].3 & [P0].3: Quantized TableLoader meta VRAM reporting and unload sync-failure retention."""
    torch.manual_seed(699)
    ref = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    ckpt_q, _ = _save_ple_model(
        tmp_path, ref, quantize="int8", with_shared_scale=True, name="meta_q_vram.safetensors"
    )
    rt, host = make_fake_host(max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    # 1. [P2].3: On device="meta", quantized tables with shared_vram_bytes > 0 report exact vram_bytes when loaded.
    with torch.device("meta"):
        meta_shell = _PleModel(n_layers=2, dim=64, vocab=32, dtype=torch.bfloat16)
    with ModelLoader(
        meta_shell,
        ckpt_q,  # type: ignore[arg-type]
        store=host,
        device="meta",
        offload_tables=[layer.ple for layer in meta_shell.layers],
    ) as meta_loader:
        meta_tl = meta_loader._bound.table_loader
        assert meta_tl is not None and meta_tl.min_vram_bytes > 0 and meta_tl.vram_bytes == 0
        meta_loader.load(max_vram_bytes=meta_loader.min_vram_bytes)
        assert meta_tl.vram_bytes == meta_tl.min_vram_bytes
        assert meta_loader.vram_bytes == meta_loader.min_vram_bytes
        meta_loader.unload()
        assert meta_tl.vram_bytes == 0 and meta_loader.vram_bytes == 0

    # 2. [P0].3: TableLoader.unload() does not drop self._state if mailbox close/device sync fails,
    # ModelLoader.vram_bytes stays honest, subsequent load() rejects without dropping state, and recovery works.
    with torch.device("meta"):
        cpu_shell = _PleModel(n_layers=1, dim=64, vocab=32, dtype=torch.bfloat16)
    loader = ModelLoader(
        cpu_shell, ckpt_q, store=host, device="cpu", offload_tables=[cpu_shell.layers[0].ple]  # type: ignore[arg-type]
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    tl = loader._bound.table_loader
    assert tl is not None and tl._state is not None and tl.vram_bytes > 0
    retained_table_state = tl._state
    rt._raw.set_fake_fail_device_synchronize(True)
    try:
        with pytest.raises(RuntimeError, match="synchronize_device"):
            loader.unload()
        assert not loader.is_loaded and tl._state is retained_table_state and loader.vram_bytes == tl.vram_bytes > 0
        with pytest.raises(RuntimeError, match="synchronize_device"):
            loader.load(max_vram_bytes=loader.min_vram_bytes)
        assert not loader.is_loaded and tl._state is retained_table_state and loader.vram_bytes == tl.vram_bytes > 0
    finally:
        rt._raw.set_fake_fail_device_synchronize(False)
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_loaded and tl._state is not None and tl._state is not retained_table_state
    loader.unload()
    assert tl._state is None and loader.vram_bytes == 0
    loader.close()
