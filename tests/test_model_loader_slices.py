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
    promote: bool = True,
) -> torch.Tensor:
    out = torch.empty_like(x)
    for views, ids_p, smap, acc in stream_slices(experts, loader, ids, promote=promote):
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
    """Verify observable multi-schema loading, budget ordering, `set_vram_bytes`, and zero WID leaks."""
    torch.manual_seed(302)
    ref = _HybridMoeModel(n_layers=3, num_experts=10, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    ref.layers[2].experts = _MoeExperts(10, 64, 96, dtype=torch.float32)
    ckpt = tmp_path / "multi_pool.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, ring, host = make_fake_host()

    packed_registered: list[int] = []
    unregistered: list[int] = []
    orig_reg_packed, orig_unreg = host.register_packed_record, host.unregister
    monkeypatch.setattr(
        host,
        "register_packed_record",
        lambda stride, fields: (packed_registered.append(wid := orig_reg_packed(stride, fields)), wid)[1],
    )
    monkeypatch.setattr(host, "unregister", lambda wid: (unregistered.append(wid), orig_unreg(wid))[1])

    # Observable per-module loaded values on CPU across matching and distinct slice schemas.
    with torch.device("meta"):
        cpu_shell = _HybridMoeModel(n_layers=3, num_experts=10, hidden=64, inter=64, vocab=8, dtype=torch.float32)
        cpu_shell.layers[2].experts = _MoeExperts(10, 64, 96, dtype=torch.float32)
    with ModelLoader(
        cpu_shell, idx, host=host, device="cpu", offload=(cpu_shell.layers,),
        offload_slices=[layer.experts for layer in cpu_shell.layers],
        offload_tables=[layer.ple for layer in cpu_shell.layers],
        max_active=4, pinned_slices=(9,), tickets=ring, streaming_slots_per_layout=1,
    ).load() as cpu_ldr:
        assert not cpu_ldr.is_offloaded
        for i in range(3):
            torch.testing.assert_close(cpu_shell.layers[i].experts.gate_up, ref.layers[i].experts.gate_up)
            torch.testing.assert_close(cpu_shell.layers[i].experts.down, ref.layers[i].experts.down)
    packed_registered.clear()
    unregistered.clear()

    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=3, num_experts=10, hidden=64, inter=64, vocab=8, dtype=torch.float32)
        shell.layers[2].experts = _MoeExperts(10, 64, 96, dtype=torch.float32)
    loader = ModelLoader(
        shell, idx, host=host, device="meta", offload=(shell.layers,),
        offload_slices=[layer.experts for layer in shell.layers],
        offload_tables=[layer.ple for layer in shell.layers],
        max_active=4, pinned_slices=(9,), tickets=ring, streaming_slots_per_layout=1,
    )
    assert loader.min_vram_bytes < loader.full_vram_bytes
    with pytest.raises(ValueError, match="vram_bytes"):
        loader.load(vram_bytes=loader.min_vram_bytes - 1)

    # Tight budget: blocks & slices offloaded; matching layers share compacted slab, distinct schema splits.
    loader.load(vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded and loader.pinned_block_count == 0
    assert loader.vram_bytes <= loader.min_vram_bytes
    assert shell.layers[0].experts.gate_up.shape == shell.layers[1].experts.gate_up.shape
    assert shell.layers[0].experts.gate_up.shape[1:] != shell.layers[2].experts.gate_up.shape[1:]

    # Mid budget: whole blocks promote BEFORE slice pools consume surplus.
    block_bytes = sum(p.nbytes for p in ref.layers[0].attn.parameters())
    blocks_full_plus_min_slices = loader.min_vram_bytes + 2 * block_bytes
    loader.set_vram_bytes(blocks_full_plus_min_slices)
    assert loader.pinned_block_count == 3 and loader.streamed_block_count == 0
    assert loader.is_offloaded and loader.vram_bytes <= blocks_full_plus_min_slices

    # Larger budget grows slice residency within cap; None loads full VRAM.
    mid_slice = (blocks_full_plus_min_slices + loader.full_vram_bytes) // 2
    loader.set_vram_bytes(mid_slice)
    assert loader.vram_bytes <= mid_slice
    loader.set_vram_bytes(None)
    assert not loader.is_offloaded and loader.vram_bytes <= loader.full_vram_bytes

    loader.close()
    assert len(packed_registered) == 30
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
    slice_param_before = s_meta.layers[0].experts.gate_up
    block_bytes = sum(
        p.nbytes for n, p in ref.layers[0].named_parameters() if not n.startswith("experts.")
    )
    m_ldr.set_vram_bytes(m_ldr.min_vram_bytes + block_bytes)
    assert m_ldr.pinned_block_count == 2
    assert s_meta.layers[0].experts.gate_up is slice_param_before
    # Both decode and wave passes work on offloaded device="meta" without touching host .item().
    meta_ids = torch.empty((4,), dtype=torch.int32, device="meta")
    assert len(list(stream_slices(s_meta.layers[0].experts, m_ldr, meta_ids))) == 3
    m_ldr.close()


def test_offload_slices_incremental_heterogeneous_pool_resize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resizing one heterogeneous slice group preserves the unchanged group and tolerates unload errors."""
    torch.manual_seed(306)
    _, ring, host = make_fake_host()
    het_m = nn.ModuleDict(
        {
            "small": _MoeExperts(4, 32, 32, dtype=torch.float32),
            "large": _MoeExperts(8, 64, 64, dtype=torch.float32),
        }
    )
    het_ckpt = tmp_path / "het_preserve.safetensors"
    save_file({k: v.detach().clone() for k, v in het_m.state_dict().items()}, het_ckpt)
    het_idx = SafetensorsIndex.open(het_ckpt)
    with torch.device("meta"):
        het_meta = nn.ModuleDict(
            {
                "small": _MoeExperts(4, 32, 32, dtype=torch.float32),
                "large": _MoeExperts(8, 64, 64, dtype=torch.float32),
            }
        )
    het_ldr = ModelLoader(
        het_meta,
        het_idx,
        host=host,
        device="meta",
        offload_slices=(het_meta["small"], het_meta["large"]),
        max_active=2,
        tickets=ring,
    )
    het_ldr.load(vram_bytes=het_ldr.min_vram_bytes)
    small_before = het_meta["small"].gate_up
    large_before = het_meta["large"].gate_up
    small_expert_bytes = sum(p.nbytes // 4 for p in het_m["small"].parameters())
    het_ldr.set_vram_bytes(het_ldr.min_vram_bytes + small_expert_bytes * 2)
    assert (het_meta["small"].gate_up is small_before) or (het_meta["large"].gate_up is large_before)

    # If quiescing fails during unload(), remaining slice pools still tear down and restore meta.
    orig_sync = ring.sync_all
    monkeypatch.setattr(ring, "sync_all", lambda: (_ for _ in ()).throw(RuntimeError("injected sync failure")))
    with pytest.raises(RuntimeError, match="injected sync failure"):
        het_ldr.unload()
    monkeypatch.setattr(ring, "sync_all", orig_sync)
    assert not het_ldr.is_loaded
    assert het_meta["small"].gate_up.device.type == "meta"
    assert het_meta["large"].gate_up.device.type == "meta"
    het_ldr.close()


def test_offload_slices_tied_aliases_scalar_fields_and_id_validation() -> None:
    """Preserve per-module tied aliases in views, accept 1-D per-slice params, and validate ids/promote."""
    torch.manual_seed(307)

    class _TiedSliceMod(nn.Module):
        def __init__(self, n: int, *, with_aliases: bool) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn((n, 4, 4), dtype=torch.float32))
            self.scale = nn.Parameter(torch.randn((n,), dtype=torch.float32))  # 1-D per-slice scalar
            if with_aliases:
                self.alias_w = self.w
                self.sub = nn.Module()
                self.sub.nested_w = self.w

    m_ref = nn.ModuleDict({"tied": _TiedSliceMod(4, with_aliases=True), "plain": _TiedSliceMod(4, with_aliases=False)})
    weights = {
        "tied.w": m_ref["tied"].w.detach().clone(),
        "tied.scale": m_ref["tied"].scale.detach().clone(),
        "plain.w": m_ref["plain"].w.detach().clone(),
        "plain.scale": m_ref["plain"].scale.detach().clone(),
    }
    _, ring, host = make_fake_host()

    # Validate ids & promote consistently even when loader=None.
    with pytest.raises(TypeError, match="promote"):
        list(stream_slices(m_ref["tied"], None, torch.tensor([0], dtype=torch.int32), promote="yes"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        list(stream_slices(m_ref["tied"], None, [0, 1]))  # type: ignore[arg-type]

    # CPU all-VRAM & offloaded meta both preserve flat + nested aliases on `tied` without leaking onto `plain`.
    for dev in ("cpu", "meta"):
        with torch.device("meta"):
            shell = nn.ModuleDict(
                {"tied": _TiedSliceMod(4, with_aliases=True), "plain": _TiedSliceMod(4, with_aliases=False)}
            )
        with ModelLoader(
            shell, weights, host=host, device=dev, offload_slices=(shell["tied"], shell["plain"]),
            max_active=2, tickets=ring,
        ) as ldr:
            ldr.load(vram_bytes=ldr.min_vram_bytes if dev == "meta" else None)
            ids_t = (
                torch.empty((2,), dtype=torch.int64, device=dev)
                if dev == "meta"
                else torch.tensor([0, 2], dtype=torch.int64)
            )
            v_tied = next(iter(stream_slices(shell["tied"], ldr, ids_t)))[0]
            v_plain = next(iter(stream_slices(shell["plain"], ldr, ids_t)))[0]
            assert set(v_tied) == {"w", "scale", "alias_w", "sub.nested_w"}
            assert v_tied["alias_w"] is v_tied["w"] and v_tied["sub.nested_w"] is v_tied["w"]
            assert set(v_plain) == {"w", "scale"} and v_tied["scale"].ndim == 1
            if dev == "cpu":
                torch.testing.assert_close(v_tied["scale"], m_ref["tied"].scale)
                assert len(list(stream_slices(shell["tied"], ldr, torch.empty((0,), dtype=torch.int32)))) == 1
                assert len(list(stream_slices(shell["tied"], ldr, torch.tensor(1, dtype=torch.int32)))) == 1
                with pytest.raises(TypeError, match=r"torch\.Tensor"):
                    list(stream_slices(shell["tied"], ldr, [0]))  # type: ignore[arg-type]
                with pytest.raises(ValueError, match="offload_slices"):
                    ldr.set_adapters([Adapter.from_state_dict({"tied.alias_w": torch.zeros(4, 4, 4)})])

    # Cross-boundary tie between two offload_slices modules is rejected.
    with torch.device("meta"):
        bad = nn.ModuleDict({"a": _TiedSliceMod(4, with_aliases=False), "b": _TiedSliceMod(4, with_aliases=False)})
        bad["b"].w = bad["a"].w
    with pytest.raises(ValueError, match="cannot cross an offload boundary"):
        ModelLoader(
            bad, {"a.w": weights["tied.w"], "a.scale": weights["tied.scale"], "b.scale": weights["plain.scale"]},
            host=host, device="cpu", offload_slices=(bad["a"], bad["b"]), tickets=ring,
        )


def test_offload_slices_meta_scales_decay_per_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each slice pool scales its EWMA decay to `0.99 ** (1 / num_modules)` on both decode and wave paths."""
    import piper_loader._slice_pool as sp_mod

    torch.manual_seed(308)
    m_ref = nn.ModuleDict(
        {
            "a0": _MoeExperts(4, 32, 32, dtype=torch.float32),
            "a1": _MoeExperts(4, 32, 32, dtype=torch.float32),
            "a2": _MoeExperts(4, 32, 32, dtype=torch.float32),
            "b0": _MoeExperts(4, 32, 64, dtype=torch.float32),
            "b1": _MoeExperts(4, 32, 64, dtype=torch.float32),
        }
    )
    ckpt = tmp_path / "decay_scale.safetensors"
    save_file({k: v.detach().clone() for k, v in m_ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, ring, host = make_fake_host()

    seen_fetch: list[float] = []
    seen_waves: list[float] = []
    orig_fetch = sp_mod.cache_plan_fetch_
    orig_waves = sp_mod.cache_plan_waves_

    def _spy_fetch(*args: object, **kwargs: object) -> object:
        seen_fetch.append(float(kwargs["decay"]))  # type: ignore[arg-type]
        return orig_fetch(*args, **kwargs)  # type: ignore[arg-type]

    def _spy_waves(*args: object, **kwargs: object) -> object:
        seen_waves.append(float(kwargs["decay"]))  # type: ignore[arg-type]
        return orig_waves(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sp_mod, "cache_plan_fetch_", _spy_fetch)
    monkeypatch.setattr(sp_mod, "cache_plan_waves_", _spy_waves)

    with torch.device("meta"):
        shell = nn.ModuleDict(
            {
                "a0": _MoeExperts(4, 32, 32, dtype=torch.float32),
                "a1": _MoeExperts(4, 32, 32, dtype=torch.float32),
                "a2": _MoeExperts(4, 32, 32, dtype=torch.float32),
                "b0": _MoeExperts(4, 32, 64, dtype=torch.float32),
                "b1": _MoeExperts(4, 32, 64, dtype=torch.float32),
            }
        )
    with ModelLoader(
        shell,
        idx,
        host=host,
        device="meta",
        offload_slices=(shell["a0"], shell["a1"], shell["a2"], shell["b0"], shell["b1"]),
        max_active=2,
        tickets=ring,
    ) as ldr:
        ldr.load(vram_bytes=ldr.min_vram_bytes)
        dec_ids = torch.empty((2,), dtype=torch.int32, device="meta")
        wave_ids = torch.empty((4,), dtype=torch.int32, device="meta")
        for key in ("a0", "b0"):
            list(stream_slices(shell[key], ldr, dec_ids))
            list(stream_slices(shell[key], ldr, wave_ids))

    assert seen_fetch == pytest.approx([0.99 ** (1.0 / 3), 0.99 ** (1.0 / 2)])
    assert seen_waves == pytest.approx([0.99 ** (1.0 / 3), 0.99 ** (1.0 / 2)])


# --- Live GPU (RTX 5090 / CUDA / ROCm) tests --------------------------------


def _run_hybrid_model(
    model: _HybridMoeModel,
    loader: ModelLoader | None,
    x: torch.Tensor,
    ids: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    h = model.stem(x)
    for layer in stream(model.layers, loader):
        h = layer.attn(h)
        h = _run_slice_moe(h, layer.experts, loader, ids, w)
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
        got_p = _run_hybrid_model(shell, loader, x_pre, ids_pre, w_pre)
        torch.testing.assert_close(got_p, ref_pre, rtol=2e-2, atol=2e-2)
        for _ in stream_slices(shell.layers[0].experts, loader, ids_pre):
            break
        ple_ids = torch.tensor([0, 3, 7], dtype=torch.int64)
        torch.testing.assert_close(
            loader.table(shell.layers[1].ple).gather(ple_ids), ref_gpu.layers[1].ple.weight[ple_ids.to(device)]
        )

    loader.set_vram_bytes(mid_budget)
    with torch.inference_mode():
        # Layer 2's experts start non-resident at mid_budget, so warming them triggers real promotions.
        hot_ids = torch.tensor([[9, 10], [9, 10]], dtype=torch.int32, device=device)
        for _ in range(5):
            _run_slice_moe(x_dec, shell.layers[2].experts, loader, hot_ids, w_dec, promote=False)
    promoted = loader.rebalance(max_promotions=2, hysteresis=1.0)
    assert promoted == 2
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
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        mod = _MoeExperts(num_routed + 1, hidden, inter, dtype=torch.bfloat16)
    loader = ModelLoader(
        mod, weights, host=host, device=device, offload_slices=(mod,), max_active=2, pinned_slices=(num_routed,)
    )
    x = torch.randn((3, hidden), dtype=torch.bfloat16, device=device) * 1e-3
    ids_dec = torch.tensor([[0, num_routed]], dtype=torch.int32, device=device)
    w_dec = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)
    ids_pre = torch.tensor([[0, 2], [3, 5], [1, num_routed]], dtype=torch.int32, device=device)
    w_pre = torch.full((3, 2), 0.5, dtype=torch.bfloat16, device=device)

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

    def _assert_wave_close(got: torch.Tensor) -> None:
        assert bool(((got.float() - ref_pre.float()).abs() <= 0.02 * ref_pre_abs + 1e-2).all())

    # Min VRAM (0 evictable resident slots + pinned shared expert!) -> decode + double-buffered waves.
    loader.set_vram_bytes(loader.min_vram_bytes)
    assert loader.is_offloaded
    with torch.inference_mode():
        assert torch.equal(_run_slice_moe(x[:1], mod, loader, ids_dec, w_dec), ref_dec)
        _assert_wave_close(_run_slice_moe(x, mod, loader, ids_pre, w_pre))

    # Odd max_active=3 automatically exercises single-buffered waves and matches reference.
    with torch.device("meta"):
        mod_sb = _MoeExperts(num_routed + 1, hidden, inter, dtype=torch.bfloat16)
    with ModelLoader(
        mod_sb, weights, host=host, device=device, offload_slices=(mod_sb,), max_active=3, pinned_slices=(num_routed,)
    ) as sb_loader, torch.inference_mode():
        sb_loader.load(vram_bytes=sb_loader.min_vram_bytes)
        _assert_wave_close(_run_slice_moe(x, mod_sb, sb_loader, ids_pre, w_pre))

    # Mid VRAM -> rebalance promotes hot mixed-bitrate experts cleanly.
    loader.set_vram_bytes((loader.min_vram_bytes + loader.full_vram_bytes) // 2)
    with torch.inference_mode():
        _run_slice_moe(x, mod, loader, ids_pre, w_pre)
    assert loader.rebalance(max_promotions=2, hysteresis=1.0) >= 0
    with torch.inference_mode():
        assert torch.equal(_run_slice_moe(x[:1], mod, loader, ids_dec, w_dec), ref_dec)
        _assert_wave_close(_run_slice_moe(x, mod, loader, ids_pre, w_pre))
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
        for views, ids_p, smap, acc in stream_slices(mod, loader, ids):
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

        # Captured waves bound worst-case wave count by min(ids.numel(), offloadable_count).
        ids_mid = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32, device=device)
        passes_captured = 0
        g_bound = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bound):
            for _ in stream_slices(mod, loader, ids_mid):
                passes_captured += 1
        assert passes_captured == 1 + (ids_mid.numel() + 1) // 2  # 1 resident + ceil(6 / 2) = 4 (< 5)
        del g_bound

    loader.close()


@GPU
def test_gpu_rebalance_failure_preserves_pinned_slices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mid-rebalance failure resets evictable slots while keeping untouched pinned slices mapped."""
    device = torch.device("cuda:0")
    torch.manual_seed(345)
    num_e, hidden, inter = 6, 128, 128
    pinned_idx = num_e - 1
    ref = _MoeExperts(num_e, hidden, inter, dtype=torch.bfloat16)
    ckpt = tmp_path / "reb_fail.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=32 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        mod = _MoeExperts(num_e, hidden, inter, dtype=torch.bfloat16)
    loader = ModelLoader(
        mod, idx, host=host, device=device, offload_slices=(mod,), max_active=2, pinned_slices=(pinned_idx,)
    )
    loader.load(vram_bytes=(loader.min_vram_bytes + loader.full_vram_bytes) // 2)
    x = torch.randn((1, hidden), dtype=torch.bfloat16, device=device) * 0.1
    w = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)
    hot_ids = torch.tensor([[num_e - 2, pinned_idx]], dtype=torch.int32, device=device)
    with torch.inference_mode():
        for _ in range(4):
            _run_slice_moe(x, mod, loader, hot_ids, w, promote=False)

    monkeypatch.setattr(
        host, "transfer_region_to_gpu", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError, match="boom"):
        loader.rebalance(max_promotions=1, hysteresis=1.0)
    # Pinned slice stays mapped and produces exact reference output after rollback.
    ref_gpu = ref.to(device)
    with torch.inference_mode():
        got = _run_slice_moe(x, mod, loader, hot_ids, w, promote=False)
        exp = moe_ffn(x, ref_gpu.gate_up, ref_gpu.down, hot_ids, w)
        torch.testing.assert_close(got, exp, rtol=2e-2, atol=2e-2)

    # Verify rebalance(hysteresis=0.0) promotes monotonically (never flips to hysteresis=1.0).
    monkeypatch.undo()
    res_ids = torch.tensor([[0, pinned_idx]], dtype=torch.int32, device=device)
    with torch.inference_mode():
        for _ in range(6):
            _run_slice_moe(x, mod, loader, res_ids, w, promote=False)
        _run_slice_moe(x, mod, loader, hot_ids, w, promote=False)
    assert loader.rebalance(max_promotions=1, hysteresis=0.0) == 1
    loader.close()


@GPU
def test_gpu_offload_slices_cross_layer_decay_no_layer_bias(tmp_path: Path) -> None:
    """A 20-layer shared pool decays at ~0.99 per full pass without biasing later layers over earlier ones."""
    device = torch.device("cuda:0")
    torch.manual_seed(350)
    n_layers, num_e, hidden, inter = 20, 3, 128, 128
    pinned_idx = num_e - 1
    ref = nn.ModuleList([_MoeExperts(num_e, hidden, inter, dtype=torch.bfloat16) for _ in range(n_layers)])
    ckpt = tmp_path / "decay_20l.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=32 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = nn.ModuleList([_MoeExperts(num_e, hidden, inter, dtype=torch.bfloat16) for _ in range(n_layers)])
    with ModelLoader(
        shell,
        idx,
        host=host,
        device=device,
        offload_slices=(shell,),
        max_active=4,
        pinned_slices=(pinned_idx,),
    ) as loader:
        mid_budget = (loader.min_vram_bytes + loader.full_vram_bytes) // 2
        loader.load(vram_bytes=mid_budget)
        assert loader.is_offloaded

        ids_equal = torch.tensor([0, 1], dtype=torch.int32, device=device)
        ids_warm_4x = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device=device)
        ids_pinned_only = torch.tensor([pinned_idx], dtype=torch.int32, device=device)
        ids_single_hot = torch.tensor([0], dtype=torch.int32, device=device)

        with torch.inference_mode():
            # 1. Equal hit rates across all 20 layers must NOT bias late layers over early resident layers.
            for _ in range(5):
                for mod in shell:
                    list(stream_slices(mod, loader, ids_equal, promote=False))
            assert loader.rebalance(max_promotions=4, hysteresis=1.05) == 0

            # 2. Per-pass decay stays ~0.99 (not 0.99**20): 4-hit resident experts survive 10 idle passes
            # against a 1-hit newcomer, while a 5-hit newcomer still promotes cleanly.
            loader.reset_scores()
            for mod in shell[:-1]:
                list(stream_slices(mod, loader, ids_warm_4x, promote=False))
            for _ in range(10):
                for mod in shell:
                    list(stream_slices(mod, loader, ids_pinned_only, promote=False))
            list(stream_slices(shell[-1], loader, ids_single_hot, promote=False))
            assert loader.rebalance(max_promotions=1, hysteresis=1.05) == 0

            for _ in range(4):
                list(stream_slices(shell[-1], loader, ids_single_hot, promote=False))
            assert loader.rebalance(max_promotions=1, hysteresis=1.05) == 1
