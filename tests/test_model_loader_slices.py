"""CPU (`FakeGpuRuntime` / `meta`) and live GPU tests for `ModelLoader(offload_slices=...)` + `stream_slices()`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from piper_kernels.ops import moe_ffn
from torch import nn

from piper_loader import (
    Adapter,
    CheckpointValue,
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedSpec,
    SafetensorsIndex,
    TicketRing,
    open_checkpoint,
    prepare_quantized_export,
    stack_checkpoint_values,
    stream,
    stream_slices,
)
from tests._helpers import (
    GPU,
    make_fake_host,
    make_uniform_trellis,
    make_varrow_trellis_experts,
    save_file,
)


class _MoeExperts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.gate_up = nn.Parameter(torch.randn((num_experts, 2 * inter, hidden), dtype=dtype) * 0.05)
        self.down = nn.Parameter(torch.randn((num_experts, hidden, inter), dtype=dtype) * 0.05)


class _HybridMoeLayer(nn.Module):
    def __init__(
        self,
        num_experts: int,
        hidden: int,
        inter: int,
        vocab: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.attn = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.experts = _MoeExperts(num_experts, hidden, inter, dtype=dtype)
        self.ple = nn.Embedding(vocab, hidden, dtype=dtype)


class _HybridMoeModel(nn.Module):
    def __init__(
        self,
        n_layers: int = 3,
        num_experts: int = 8,
        hidden: int = 128,
        inter: int = 128,
        vocab: int = 16,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.stem = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.layers = nn.ModuleList(
            [_HybridMoeLayer(num_experts, hidden, inter, vocab, dtype=dtype) for _ in range(n_layers)]
        )


def _run_slice_moe(
    x: torch.Tensor,
    experts: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    double_buffer: bool = True,
    promote: bool = True,
    max_promote: int | None = None,
) -> torch.Tensor:
    out = torch.empty_like(x)
    for views, ids_p, smap, acc in stream_slices(
        experts,
        loader,
        ids,
        double_buffer=double_buffer,
        promote=promote,
        max_promote=max_promote,
    ):
        moe_ffn(
            x,
            views["gate_up"],
            views["down"],
            ids_p,
            weights,
            expert_to_slot=smap,
            out=out,
            accumulate=acc,
        )
    return out


# --- Deterministic CPU / meta CI tests --------------------------------------


def _assert_invalid_slice_configs(
    s: _HybridMoeModel, idx: SafetensorsIndex, host: HostStore, ring: TicketRing
) -> None:
    sl0 = (s.layers[0].experts,)
    with pytest.raises(ValueError, match="max_active"):
        ModelLoader(s, idx, host=host, device="cpu", offload_slices=sl0, max_active=0, tickets=ring)
    with pytest.raises(ValueError, match="pinned_slices requires offload_slices"):
        ModelLoader(s, idx, host=host, device="cpu", pinned_slices=(0,), tickets=ring)
    with pytest.raises(ValueError, match="Duplicate pinned_slices"):
        ModelLoader(s, idx, host=host, device="cpu", offload_slices=sl0, pinned_slices=(1, 1), tickets=ring)
    with pytest.raises(ValueError, match="out of range"):
        ModelLoader(s, idx, host=host, device="cpu", offload_slices=sl0, pinned_slices=(6,), tickets=ring)
    with pytest.raises(ValueError, match="overlaps with offload_tables"):
        ModelLoader(
            s,
            idx,
            host=host,
            device="cpu",
            offload_slices=(s.layers[0].ple,),
            offload_tables=(s.layers[0].ple,),
            tickets=ring,
        )
    with pytest.raises(ValueError, match="contained in offload_slices"):
        ModelLoader(
            s, idx, host=host, device="cpu", offload=sl0, offload_slices=(s.layers[0],), tickets=ring
        )
    with pytest.raises(ValueError, match="cannot be None"):
        ModelLoader(
            s,
            {**dict(idx.items()), "layers.0.experts.gate_up": None},
            host=host,
            device="cpu",
            offload_slices=sl0,
            tickets=ring,
        )


def test_offload_slices_validation_adapters_and_none_loader(tmp_path: Path) -> None:
    """Validate construction errors, adapter filtering, lifecycle guards, and `loader=None`."""
    torch.manual_seed(301)
    ref = _HybridMoeModel(n_layers=2, num_experts=6, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    ckpt = tmp_path / "hybrid_val.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, ring, host = make_fake_host()

    ids = torch.tensor([0, 2], dtype=torch.int32)
    passes = list(stream_slices(ref.layers[0].experts, None, ids))
    assert len(passes) == 1
    v_none, ids_none, smap_none, acc_none = passes[0]
    assert smap_none is None and acc_none is False and ids_none is ids
    assert torch.equal(v_none["gate_up"], ref.layers[0].experts.gate_up)
    assert torch.equal(v_none["down"], ref.layers[0].experts.down)

    with torch.device("meta"):
        s = _HybridMoeModel(n_layers=2, num_experts=6, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    _assert_invalid_slice_configs(s, idx, host, ring)

    loader = ModelLoader(
        s,
        idx,
        host=host,
        device="cpu",
        offload=(s.layers,),
        offload_slices=[layer.experts for layer in s.layers],
        offload_tables=[layer.ple for layer in s.layers],
        max_active=2,
        pinned_slices=(5,),
        tickets=ring,
    )
    with pytest.raises(RuntimeError, match="not loaded"):
        list(stream_slices(s.layers[0].experts, loader, ids))
    with pytest.raises(RuntimeError, match="not loaded"):
        loader.rebalance()
    with pytest.raises(ValueError, match="CUDA/ROCm GPU or meta"):
        loader.load(vram_bytes=loader.min_vram_bytes)

    loader.load()
    assert not loader.is_offloaded
    assert "layers.0.experts.gate_up" in loader.bound_names
    with pytest.raises(ValueError, match="not registered in offload_slices"):
        list(stream_slices(s.stem, loader, ids))

    # Active adapter targeting offload_slices raises; zero-strength and allow_partial_targets pass.
    ad = Adapter.from_state_dict(
        {
            "layers.0.attn.weight": torch.zeros(64, 64),
            "layers.0.experts.gate_up": torch.zeros(6, 128, 64),
        }
    )
    with pytest.raises(ValueError, match="offload_slices"):
        loader.set_adapters([ad], [1.0])
    loader.set_adapters([ad], [{"layers.0.attn": 1.0}])
    loader.set_adapters([ad], [0.0])
    ad_partial = Adapter.from_state_dict(
        {"layers.0.experts.gate_up": torch.zeros(6, 128, 64)}, allow_partial_targets=True
    )
    loader.set_adapters([ad_partial], [1.0])

    # Unload restores meta placeholders; close unregisters cleanly.
    loader.unload()
    assert s.layers[0].experts.gate_up.device.type == "meta"
    loader.close()
    with pytest.raises(RuntimeError, match="closed"):
        list(stream_slices(s.layers[0].experts, loader, ids))


def test_offload_slices_meta_budgeting_multi_pool_and_zero_wid_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cross-layer pooling, multi-pool proportional budgeting, `set_vram_bytes`, and zero WID leaks."""
    torch.manual_seed(302)
    ref = _HybridMoeModel(n_layers=3, num_experts=10, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    # Give layer 2 a distinct expert shape so it auto-splits into a second _SlicePool.
    ref.layers[2].experts = _MoeExperts(10, 64, 96, dtype=torch.float32)
    ckpt = tmp_path / "multi_pool.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, ring, host = make_fake_host()

    packed_registered: list[int] = []
    unregistered: list[int] = []
    orig_reg_packed = host.register_packed_record
    orig_unreg = host.unregister

    def _track_packed(stride: int, fields: object) -> int:
        wid = orig_reg_packed(stride, fields)  # type: ignore[arg-type]
        packed_registered.append(wid)
        return wid

    def _track_unreg(wid: int) -> None:
        unregistered.append(wid)
        orig_unreg(wid)

    monkeypatch.setattr(host, "register_packed_record", _track_packed)
    monkeypatch.setattr(host, "unregister", _track_unreg)

    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=3, num_experts=10, hidden=64, inter=64, vocab=8, dtype=torch.float32)
        shell.layers[2].experts = _MoeExperts(10, 64, 96, dtype=torch.float32)

    loader = ModelLoader(
        shell,
        idx,
        host=host,
        device="meta",
        offload=(shell.layers,),
        offload_slices=[layer.experts for layer in shell.layers],
        offload_tables=[layer.ple for layer in shell.layers],
        max_active=4,
        pinned_slices=(9,),
        tickets=ring,
        streaming_slots_per_layout=1,
    )
    assert len(loader._slice_pools) == 2
    assert loader._slice_pools[0].num_items == 20  # layers 0 & 1 pooled
    assert loader._slice_pools[1].num_items == 10  # layer 2 separate schema
    assert loader.min_vram_bytes < loader.full_vram_bytes

    with pytest.raises(ValueError, match="vram_bytes"):
        loader.load(vram_bytes=loader.min_vram_bytes - 1)

    # Tight budget: blocks & slices offloaded within cap.
    loader.load(vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded
    assert loader.pinned_block_count == 0
    assert loader.vram_bytes <= loader.min_vram_bytes

    # Mid budget: whole blocks promote BEFORE slice pools consume surplus.
    blocks_full_plus_min_slices = (
        loader.resident_bytes
        + sum(u.gpu_bytes for u in loader._offload_units)
        + sum(p.min_vram_bytes for p in loader._slice_pools)
    )
    loader.set_vram_bytes(blocks_full_plus_min_slices)
    assert loader.pinned_block_count == 3
    assert loader.streamed_block_count == 0
    assert loader.is_offloaded  # slices still offloaded
    assert loader.vram_bytes <= blocks_full_plus_min_slices

    # Larger budget distributes surplus across both slice pools; None loads full VRAM.
    mid_slice = (blocks_full_plus_min_slices + loader.full_vram_bytes) // 2
    loader.set_vram_bytes(mid_slice)
    assert loader.vram_bytes <= mid_slice
    loader.set_vram_bytes(None)
    assert not loader.is_offloaded
    assert loader.vram_bytes <= loader.full_vram_bytes

    loader.close()
    assert len(packed_registered) == 30  # 30 fixed packed records registered
    assert set(packed_registered).issubset(set(unregistered))


def test_offload_slices_mixed_bitrate_trellis_meta_tiers_and_autopinned() -> None:
    """Mixed-bitrate Trellis with a giant pinned shared expert packs at 0% padding and fits tight budgets."""
    hidden, inter = 256, 256
    r_gu, r_dn, _ = make_varrow_trellis_experts(6, hidden_size=hidden, intermediate_size=inter, seed=71)
    sh_gu = make_uniform_trellis(rows=2 * inter, cols=hidden, bytes_per_block=144, seed=72)
    sh_dn = make_uniform_trellis(rows=hidden, cols=inter, bytes_per_block=144, seed=73)

    r_gu_sp = QuantizedSpec.from_weight(r_gu)
    r_dn_sp = QuantizedSpec.from_weight(r_dn)
    sh_gu_sp = QuantizedSpec.from_weight(sh_gu).align_storage_layout(r_gu_sp)
    sh_dn_sp = QuantizedSpec.from_weight(sh_dn).align_storage_layout(r_dn_sp)
    weights: dict[str, CheckpointValue] = {
        "gate_up": stack_checkpoint_values((*r_gu_sp.unbind(0), sh_gu_sp)),
        "down": stack_checkpoint_values((*r_dn_sp.unbind(0), sh_dn_sp)),
    }

    _, ring, host = make_fake_host()
    with torch.device("meta"):
        mod = _MoeExperts(7, hidden, inter, dtype=torch.bfloat16)
    loader = ModelLoader(
        mod,
        weights,
        host=host,
        device="meta",
        offload_slices=(mod,),
        max_active=2,
        pinned_slices=(6,),
        tickets=ring,
    )
    assert loader.min_vram_bytes < loader.full_vram_bytes
    loader.load(vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded
    assert loader.vram_bytes <= loader.min_vram_bytes
    loader.close()


def test_offload_slices_active_scope_reentrancy_and_unchanged_pool_preserve(tmp_path: Path) -> None:
    """Reject mutations/nesting while `stream_slices()` is active and preserve unchanged pools on resize."""
    torch.manual_seed(305)
    ref = _HybridMoeModel(n_layers=2, num_experts=6, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    ckpt = tmp_path / "guards.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, ring, host = make_fake_host()

    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=2, num_experts=6, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    loader = ModelLoader(
        shell,
        idx,
        host=host,
        device="cpu",
        offload=(shell.layers,),
        offload_slices=[layer.experts for layer in shell.layers],
        max_active=2,
        tickets=ring,
        streaming_slots_per_layout=1,
    ).load()

    ids = torch.tensor([0, 1], dtype=torch.int32)
    gen = stream_slices(shell.layers[0].experts, loader, ids)
    next(gen)
    with pytest.raises(RuntimeError, match="while stream_slices\\(\\) is active"):
        loader.unload()
    with pytest.raises(RuntimeError, match="while stream_slices\\(\\) is active"):
        loader.set_vram_bytes(None)
    with pytest.raises(RuntimeError, match="while stream_slices\\(\\) is active"):
        loader.rebalance()
    with pytest.raises(RuntimeError, match="while stream_slices\\(\\) is active"):
        loader.reset_scores()
    with pytest.raises(RuntimeError, match="Cannot nest stream_slices"):
        next(stream_slices(shell.layers[1].experts, loader, ids))
    gen.close()

    # After closing generator, lifecycle ops work normally.
    loader.reset_scores()
    loader.close()

    # Resizing whole-block count when slice pool plan is unchanged must not reload the slice pool.
    with torch.device("meta"):
        s_meta = _HybridMoeModel(n_layers=2, num_experts=6, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    m_ldr = ModelLoader(
        s_meta,
        idx,
        host=host,
        device="meta",
        offload=(s_meta.layers,),
        offload_slices=[layer.experts for layer in s_meta.layers],
        max_active=2,
        tickets=ring,
        streaming_slots_per_layout=1,
    )
    m_ldr.load(vram_bytes=m_ldr.min_vram_bytes)
    pool_state_before = m_ldr._slice_pools[0]._state
    all_blocks_budget = (
        m_ldr.resident_bytes
        + sum(u.gpu_bytes for u in m_ldr._offload_units)
        + m_ldr._slice_pools[0].min_vram_bytes
    )
    m_ldr.set_vram_bytes(all_blocks_budget)
    assert m_ldr.pinned_block_count == 2
    assert m_ldr._slice_pools[0]._state is pool_state_before
    m_ldr.close()


# --- Live GPU (RTX 5090 / CUDA / ROCm) tests --------------------------------


def _run_hybrid_model(
    model: _HybridMoeModel,
    loader: ModelLoader | None,
    x: torch.Tensor,
    ids: torch.Tensor,
    w: torch.Tensor,
    *,
    db: bool = True,
) -> torch.Tensor:
    h = model.stem(x)
    for layer in stream(model.layers, loader):
        h = layer.attn(h)
        h = _run_slice_moe(h, layer.experts, loader, ids, w, double_buffer=db)
    return h


def _evict_host_with_rival(tmp_path: Path, host: HostStore, device: torch.device) -> None:
    rival_ckpt = tmp_path / "rival.safetensors"
    save_file({"w": torch.randn((2048, 2048), dtype=torch.float32)}, rival_ckpt)
    rival_idx = SafetensorsIndex.open(rival_ckpt)
    with torch.device("meta"):
        rival_m = nn.Module()
        rival_m.register_parameter("w", nn.Parameter(torch.empty((2048, 2048), dtype=torch.float32)))
    ModelLoader(rival_m, rival_idx, host=host, device=device).load().close()


@GPU
def test_gpu_hybrid_cross_layer_moe_decode_waves_rebalance_and_resize(tmp_path: Path) -> None:
    """Hybrid offload + cross-layer offload_slices + offload_tables: decode, waves, rebalance, set_vram_bytes."""
    device = torch.device("cuda:0")
    torch.manual_seed(310)
    n_layers, num_e, hidden, inter, vocab = 3, 12, 256, 256, 16
    ref = _HybridMoeModel(n_layers, num_e, hidden, inter, vocab, dtype=torch.bfloat16)
    ckpt = tmp_path / "hybrid_gpu.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.auto()
    host = HostStore(rt, max_pinned_bytes=128 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers, num_e, hidden, inter, vocab, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        idx,
        host=host,
        device=device,
        offload=(shell.layers,),
        offload_slices=[layer.experts for layer in shell.layers],
        offload_tables=[layer.ple for layer in shell.layers],
        max_active=4,
        pinned_slices=(num_e - 1,),
        streaming_slots_per_layout=2,
    )
    mid_budget = (loader.min_vram_bytes + loader.full_vram_bytes) // 2
    loader.load(vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded and loader.streamed_block_count == n_layers

    ref_gpu = ref.to(device)
    x_dec = torch.randn((2, hidden), dtype=torch.bfloat16, device=device) * 0.1
    ids_dec = torch.tensor([[0, num_e - 1], [5, 8]], dtype=torch.int32, device=device)
    w_dec = torch.full((2, 2), 0.5, dtype=torch.bfloat16, device=device)
    x_pre = torch.randn((5, hidden), dtype=torch.bfloat16, device=device) * 0.1
    ids_pre = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, num_e - 1]], dtype=torch.int32, device=device)
    w_pre = torch.full((5, 2), 0.5, dtype=torch.bfloat16, device=device)

    with torch.inference_mode():
        ref_dec = _run_hybrid_model(ref_gpu, None, x_dec, ids_dec, w_dec)
        for _ in range(3):
            got = _run_hybrid_model(shell, loader, x_dec, ids_dec, w_dec)
            torch.testing.assert_close(got, ref_dec, rtol=2e-2, atol=2e-2)
        ref_pre = _run_hybrid_model(ref_gpu, None, x_pre, ids_pre, w_pre)
        for db in (True, False):
            got_p = _run_hybrid_model(shell, loader, x_pre, ids_pre, w_pre, db=db)
            torch.testing.assert_close(got_p, ref_pre, rtol=2e-2, atol=2e-2)
        for _ in stream_slices(shell.layers[0].experts, loader, ids_pre, double_buffer=True):
            break
        ple_ids = torch.tensor([0, 3, 7], dtype=torch.int64)
        torch.testing.assert_close(
            loader.table(shell.layers[1].ple).gather(ple_ids), ref_gpu.layers[1].ple.weight[ple_ids.to(device)]
        )

    loader.set_vram_bytes(mid_budget)
    with torch.inference_mode():
        hot_ids = torch.tensor([[9, 10], [9, 10]], dtype=torch.int32, device=device)
        for _ in range(5):
            _run_slice_moe(x_dec, shell.layers[0].experts, loader, hot_ids, w_dec, promote=False)
    loader.rebalance(max_swaps=2, hysteresis=1.0)
    loader.reset_scores()
    with torch.inference_mode():
        torch.testing.assert_close(
            _run_hybrid_model(shell, loader, x_dec, ids_dec, w_dec), ref_dec, rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(
            _run_hybrid_model(shell, loader, x_pre, ids_pre, w_pre), ref_pre, rtol=2e-2, atol=2e-2
        )
    loader.set_vram_bytes(None)
    assert not loader.is_offloaded
    with torch.inference_mode():
        torch.testing.assert_close(
            _run_hybrid_model(shell, loader, x_dec, ids_dec, w_dec), ref_dec, rtol=2e-2, atol=2e-2
        )
    loader.close()


@GPU
def test_gpu_mixed_bitrate_trellis_slices_offload_waves_and_rebalance(tmp_path: Path) -> None:
    """Mixed-bitrate variable-row Trellis + pinned shared expert at min_vram_bytes and mid_vram_bytes."""
    device = torch.device("cuda:0")
    torch.manual_seed(320)
    hidden, inter, num_routed = 256, 256, 6
    r_gu, r_dn, _ = make_varrow_trellis_experts(num_routed, hidden_size=hidden, intermediate_size=inter, seed=321)
    sh_gu = make_uniform_trellis(rows=2 * inter, cols=hidden, bytes_per_block=144, seed=322)
    sh_dn = make_uniform_trellis(rows=hidden, cols=inter, bytes_per_block=144, seed=323)

    flat, meta = prepare_quantized_export(
        {"r_gu": r_gu, "r_dn": r_dn, "sh_gu": sh_gu, "sh_dn": sh_dn}
    )
    ckpt = tmp_path / "trellis_slices.safetensors"
    save_file(flat, ckpt, metadata=meta)
    opened = open_checkpoint(ckpt)
    r_gu_sp, r_dn_sp = opened["r_gu"], opened["r_dn"]
    sh_gu_sp, sh_dn_sp = opened["sh_gu"], opened["sh_dn"]
    assert isinstance(r_gu_sp, QuantizedSpec) and isinstance(r_dn_sp, QuantizedSpec)
    assert isinstance(sh_gu_sp, QuantizedSpec) and isinstance(sh_dn_sp, QuantizedSpec)
    weights: dict[str, CheckpointValue] = {
        "gate_up": stack_checkpoint_values((*r_gu_sp.unbind(0), sh_gu_sp.align_storage_layout(r_gu_sp))),
        "down": stack_checkpoint_values((*r_dn_sp.unbind(0), sh_dn_sp.align_storage_layout(r_dn_sp))),
    }

    rt = GpuRuntime.auto()
    host = HostStore(rt, max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        mod = _MoeExperts(num_routed + 1, hidden, inter, dtype=torch.bfloat16)
    loader = ModelLoader(
        mod,
        weights,
        host=host,
        device=device,
        offload_slices=(mod,),
        max_active=2,
        pinned_slices=(num_routed,),
    )
    x = torch.randn((3, hidden), dtype=torch.bfloat16, device=device) * 1e-3
    ids_dec = torch.tensor([[0, num_routed]], dtype=torch.int32, device=device)
    w_dec = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)
    ids_pre = torch.tensor([[0, 2], [3, 5], [1, num_routed]], dtype=torch.int32, device=device)
    w_pre = torch.full((3, 2), 0.5, dtype=torch.bfloat16, device=device)

    # Full-VRAM reference from the same fused weights (including exact per-expert sum for wave tolerance).
    loader.load(vram_bytes=None)
    with torch.inference_mode():
        ref_dec = _run_slice_moe(x[:1], mod, loader, ids_dec, w_dec)
        ref_pre = _run_slice_moe(x, mod, loader, ids_pre, w_pre)
        ref_pre_abs = sum(
            _run_slice_moe(x, mod, loader, ids_pre[:, k : k + 1].contiguous(), w_pre[:, k : k + 1].contiguous())
            .float()
            .abs()
            for k in range(2)
        )

    # Min VRAM (0 evictable resident slots + pinned shared expert!) -> decode + double-buffered waves.
    loader.set_vram_bytes(loader.min_vram_bytes)
    assert loader.is_offloaded
    with torch.inference_mode():
        got_dec = _run_slice_moe(x[:1], mod, loader, ids_dec, w_dec)
        assert torch.equal(got_dec, ref_dec)
        got_pre = _run_slice_moe(x, mod, loader, ids_pre, w_pre, double_buffer=True)
        got_pre_sb = _run_slice_moe(x, mod, loader, ids_pre, w_pre, double_buffer=False)
        assert torch.equal(got_pre, got_pre_sb)
        assert bool(((got_pre.float() - ref_pre.float()).abs() <= 0.02 * ref_pre_abs + 1e-2).all())

    # Mid VRAM -> rebalance promotes hot mixed-bitrate experts cleanly.
    loader.set_vram_bytes((loader.min_vram_bytes + loader.full_vram_bytes) // 2)
    with torch.inference_mode():
        _run_slice_moe(x, mod, loader, ids_pre, w_pre, double_buffer=True)
    loader.rebalance(max_swaps=2, hysteresis=1.0)
    with torch.inference_mode():
        assert torch.equal(_run_slice_moe(x[:1], mod, loader, ids_dec, w_dec), ref_dec)
        got_reb = _run_slice_moe(x, mod, loader, ids_pre, w_pre, double_buffer=True)
        assert bool(((got_reb.float() - ref_pre.float()).abs() <= 0.02 * ref_pre_abs + 1e-2).all())
    loader.close()


@GPU
@pytest.mark.parametrize("tier_mode", ["pageable_only", "nvme_only", "partial_eviction"])
def test_gpu_offload_slices_cuda_graph_tiers_and_partial_eviction(tmp_path: Path, tier_mode: str) -> None:
    """Unbroken CUDA Graph (decode + prefill waves + hybrid whole-block) across Pageable RAM, NVMe, and eviction."""
    device = torch.device("cuda:0")
    torch.manual_seed(330)
    n_layers, num_e, hidden, inter, vocab = 2, 8, 256, 256, 8
    ref = _HybridMoeModel(n_layers, num_e, hidden, inter, vocab, dtype=torch.bfloat16)
    ckpt = tmp_path / f"graph_{tier_mode}.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.auto()
    budgets = {
        "pageable_only": (0, 64 << 20, 4 << 20),
        "nvme_only": (0, 0, 4 << 20),
        "partial_eviction": (4 << 20, 4 << 20, 2 << 20),
    }
    pin_b, page_b, slab_b = budgets[tier_mode]
    host = HostStore(rt, max_pinned_bytes=pin_b, max_pageable_bytes=page_b, slab_bytes=slab_b)
    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers, num_e, hidden, inter, vocab, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        idx,
        host=host,
        device=device,
        offload=(shell.layers,),
        offload_slices=[layer.experts for layer in shell.layers],
        max_active=4,
        streaming_slots_per_layout=2,
    ).load(vram_bytes=None)
    loader.set_vram_bytes(loader.min_vram_bytes)
    assert loader.is_offloaded

    ref_gpu = ref.to(device)
    x_dec = torch.randn((2, hidden), dtype=torch.bfloat16, device=device) * 0.1
    ids_dec = torch.tensor([[0, 3], [5, 7]], dtype=torch.int32, device=device)
    w_dec = torch.full((2, 2), 0.5, dtype=torch.bfloat16, device=device)
    out_dec = torch.empty_like(x_dec)
    x_pre = torch.randn((4, hidden), dtype=torch.bfloat16, device=device) * 0.1
    ids_pre = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int32, device=device)
    w_pre = torch.full((4, 2), 0.5, dtype=torch.bfloat16, device=device)
    out_pre = torch.empty_like(x_pre)

    with torch.inference_mode():
        out_dec.copy_(_run_hybrid_model(shell, loader, x_dec, ids_dec, w_dec))
        out_pre.copy_(_run_hybrid_model(shell, loader, x_pre, ids_pre, w_pre))
        torch.cuda.synchronize(device)
        g_dec, g_pre = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dec):
            out_dec.copy_(_run_hybrid_model(shell, loader, x_dec, ids_dec, w_dec))
        with torch.cuda.graph(g_pre):
            out_pre.copy_(_run_hybrid_model(shell, loader, x_pre, ids_pre, w_pre))
        if tier_mode == "partial_eviction":
            _evict_host_with_rival(tmp_path, host, device)
        for batch_ids in ([[0, 3], [5, 7]], [[7, 1], [4, 2]], [[6, 0], [3, 5]]):
            ids_dec.copy_(torch.tensor(batch_ids, dtype=torch.int32, device=device))
            g_dec.replay()
            torch.cuda.synchronize(device)
            exp_dec = _run_hybrid_model(ref_gpu, None, x_dec, ids_dec, w_dec)
            torch.testing.assert_close(out_dec, exp_dec, rtol=2e-2, atol=2e-2)
        for wave_ids in ([[0, 1], [2, 3], [4, 5], [6, 7]], [[7, 6], [5, 4], [1, 0], [3, 2]]):
            ids_pre.copy_(torch.tensor(wave_ids, dtype=torch.int32, device=device))
            g_pre.replay()
            torch.cuda.synchronize(device)
            exp_pre = _run_hybrid_model(ref_gpu, None, x_pre, ids_pre, w_pre)
            torch.testing.assert_close(out_pre, exp_pre, rtol=2e-2, atol=2e-2)
        del g_dec, g_pre
    loader.close()


@GPU
def test_gpu_offload_slices_torch_compile_fullgraph(tmp_path: Path) -> None:
    """`stream_slices()` compiles with `torch.compile(fullgraph=True)` for both decode and prefill waves."""
    device = torch.device("cuda:0")
    torch.manual_seed(340)
    num_e, hidden, inter = 8, 256, 256
    ref = _MoeExperts(num_e, hidden, inter, dtype=torch.bfloat16)
    ckpt = tmp_path / "compile_slices.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.auto()
    host = HostStore(rt, max_pinned_bytes=32 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        mod = _MoeExperts(num_e, hidden, inter, dtype=torch.bfloat16)
    loader = ModelLoader(mod, idx, host=host, device=device, offload_slices=(mod,), max_active=4)
    loader.load(vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded

    ref_gpu = ref.to(device)

    @torch.compile(fullgraph=True)
    def _compiled_step(x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for views, ids_p, smap, acc in stream_slices(mod, loader, ids, double_buffer=True):
            moe_ffn(
                x, views["gate_up"], views["down"], ids_p, w, expert_to_slot=smap, out=out, accumulate=acc
            )
        return out

    x_dec = torch.randn((2, hidden), dtype=torch.bfloat16, device=device) * 0.1
    w_dec = torch.full((2, 2), 0.5, dtype=torch.bfloat16, device=device)
    x_pre = torch.randn((4, hidden), dtype=torch.bfloat16, device=device) * 0.1
    w_pre = torch.full((4, 2), 0.5, dtype=torch.bfloat16, device=device)

    with torch.inference_mode():
        for pair in ([[0, 5], [2, 7]], [[6, 1], [4, 3]]):
            ids = torch.tensor(pair, dtype=torch.int32, device=device)
            got = _compiled_step(x_dec, ids, w_dec)
            exp = moe_ffn(x_dec, ref_gpu.gate_up, ref_gpu.down, ids, w_dec)
            torch.testing.assert_close(got, exp, rtol=2e-2, atol=2e-2)

        for batch in ([[0, 1], [2, 3], [4, 5], [6, 7]], [[7, 4], [2, 0], [5, 1], [6, 3]]):
            ids = torch.tensor(batch, dtype=torch.int32, device=device)
            got = _compiled_step(x_pre, ids, w_pre)
            exp = moe_ffn(x_pre, ref_gpu.gate_up, ref_gpu.down, ids, w_pre)
            torch.testing.assert_close(got, exp, rtol=2e-2, atol=2e-2)

    loader.close()
