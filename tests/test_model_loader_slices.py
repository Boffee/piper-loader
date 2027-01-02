"""CPU (`FakeGpuRuntime` / `meta`) and live GPU tests for `ModelLoader(offload_slices=...)` + `stream_slices()`."""

from __future__ import annotations

from collections.abc import Callable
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
    QuantizedWeightSpec,
    SafetensorsIndex,
    lookup_rows,
    open_checkpoint,
    prefetch_slices,
    unfold_quantized_checkpoint,
    stack_checkpoint_values,
    stream_blocks,
    stream_slices,
    use_block,
)
from piper_loader._slice_rebalance import (
    compute_offload_vram_bytes as offload_vram_bytes,
    compute_tier_slot_vram_bytes as tier_slot_vram_bytes,
    plan_tier_rebalance,
)
from tests._helpers import (
    GPU,
    make_custom_varrow_trellis_experts,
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
    s: _HybridMoeModel, idx: SafetensorsIndex, host: HostStore
) -> None:
    sl0 = (s.layers[0].experts,)
    with pytest.raises(ValueError, match="max_active"):
        ModelLoader(s, idx, store=host, device="cpu", offload_slices=sl0, max_active_slices=0)
    with pytest.raises(ValueError, match="resident_slices requires offload_slices"):
        ModelLoader(s, idx, store=host, device="cpu", resident_slices=(0,))
    with pytest.raises(ValueError, match="Duplicate resident_slices"):
        ModelLoader(s, idx, store=host, device="cpu", offload_slices=sl0, resident_slices=(1, 1))
    with pytest.raises(ValueError, match="out of range"):
        ModelLoader(s, idx, store=host, device="cpu", offload_slices=sl0, resident_slices=(6,))
    with pytest.raises(ValueError, match="overlaps with offload_tables"):
        ModelLoader(
            s,
            idx,
            store=host,
            device="cpu",
            offload_slices=(s.layers[0].ple,),
            offload_tables=(s.layers[0].ple,),
        )
    with pytest.raises(ValueError, match="contained in offload_slices"):
        ModelLoader(
            s, idx, store=host, device="cpu", offload_blocks=sl0, offload_slices=(s.layers[0],)
        )
    with pytest.raises(ValueError, match="cannot be None"):
        ModelLoader(
            s,
            {**dict(idx.items()), "layers.0.experts.gate_up": None},
            store=host,
            device="cpu",
            offload_slices=sl0,
        )


def test_offload_slices_validation_adapters_and_none_loader(tmp_path: Path) -> None:
    """Validate construction errors, adapter filtering, lifecycle guards, and `loader=None`."""
    torch.manual_seed(301)
    ref = _HybridMoeModel(n_layers=2, num_experts=6, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    ckpt = tmp_path / "hybrid_val.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, host = make_fake_host()

    ids = torch.tensor([0, 2], dtype=torch.int32)
    passes = list(stream_slices(ref.layers[0].experts, None, ids))
    assert len(passes) == 1
    v_none, ids_none, smap_none, acc_none = passes[0]
    assert smap_none is None and acc_none is False and ids_none is ids
    assert torch.equal(v_none["gate_up"], ref.layers[0].experts.gate_up)
    assert torch.equal(v_none["down"], ref.layers[0].experts.down)

    with torch.device("meta"):
        s = _HybridMoeModel(n_layers=2, num_experts=6, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    _assert_invalid_slice_configs(s, idx, host)

    loader = ModelLoader(
        s,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(s.layers,),
        offload_slices=[layer.experts for layer in s.layers],
        offload_tables=[layer.ple for layer in s.layers],
        max_active_slices=2,
        resident_slices=(5,),
    )
    with pytest.raises(RuntimeError, match="not loaded"):
        list(stream_slices(s.layers[0].experts, loader, ids))
    with pytest.raises(ValueError, match="CUDA/ROCm GPU or meta"):
        loader.load(max_vram_bytes=loader.min_vram_bytes)

    loader.load()
    assert loader.is_offloaded and loader.num_streamed_blocks == 0
    assert not any(sl.is_offloaded for sl in loader._bound.slice_loaders)
    assert "layers.0.experts.gate_up" in loader.parameter_names
    stem_passes = list(stream_slices(s.stem, loader, ids))
    assert len(stem_passes) == 1 and stem_passes[0][0]["weight"] is s.stem.weight
    assert stem_passes[0][1] is ids and stem_passes[0][2] is None and stem_passes[0][3] is False
    foreign = nn.Linear(64, 64, bias=False)
    with pytest.raises(ValueError, match="does not belong to this ModelLoader's model"):
        list(stream_slices(foreign, loader, ids))

    # Active adapter targeting offload_slices raises; zero-strength and allow_partial_targets pass.
    ad = Adapter(
        {
            "layers.0.attn.weight": torch.zeros(64, 64),
            "layers.0.experts.gate_up": torch.zeros(6, 128, 64),
        }
    )
    with pytest.raises(ValueError, match="offload_slices"):
        loader.set_adapters([ad], [1.0])
    loader.set_adapters([ad], [{"layers.0.attn": 1.0}])
    loader.set_adapters([ad], [0.0])
    ad_partial = Adapter(
        {"layers.0.experts.gate_up": torch.zeros(6, 128, 64)}, allow_partial_targets=True
    )
    loader.set_adapters([ad_partial], [1.0])

    # Unload restores meta placeholders; close unregisters cleanly.
    loader.unload()
    assert s.layers[0].experts.gate_up.device.type == "meta"
    loader.close()
    with pytest.raises(RuntimeError, match="closed"):
        list(stream_slices(s.layers[0].experts, loader, ids))


def test_stream_slices_resident_fallback_and_meta_guard(tmp_path: Path) -> None:
    """`stream_slices` serves resident/block-staged submodules when omitted from `offload_slices`."""
    torch.manual_seed(3011)
    ref = _HybridMoeModel(n_layers=2, num_experts=6, hidden=32, inter=32, vocab=8, dtype=torch.float32)
    ckpt = tmp_path / "slice_resident_fallback.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, host = make_fake_host()

    ids = torch.tensor([0, 3], dtype=torch.int32)
    empty_ids = torch.empty((0,), dtype=torch.int32)
    meta_ids = torch.empty((2,), dtype=torch.int32, device="meta")

    def _new_meta_shell() -> _HybridMoeModel:
        with torch.device("meta"):
            return _HybridMoeModel(n_layers=2, num_experts=6, hidden=32, inter=32, vocab=8, dtype=torch.float32)

    # 1. Calibration pattern: offload_blocks active, offload_slices=() so each staged block's
    #    experts stay resident on device and allow in-place updates.
    cal_shell = _new_meta_shell()
    with ModelLoader(
        cal_shell,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(cal_shell.layers,),
        offload_slices=(),
        offload_tables=[layer.ple for layer in cal_shell.layers],
        num_block_buffers=1,
    ) as cal_loader:
        cal_loader.load(max_vram_bytes=cal_loader.min_vram_bytes)
        assert cal_loader.num_streamed_blocks == 2
        # Unstaged block experts and always-offloaded table placeholders remain on `meta`:
        # concrete ids (including empty) must fail fast instead of yielding meta views.
        for bad_ids in (ids, empty_ids):
            for mod, ldr in (
                (cal_shell.layers[0].experts, cal_loader),
                (cal_shell.layers[0].ple, cal_loader),
                (cal_shell.layers[0].experts, None),
            ):
                with pytest.raises(RuntimeError, match="meta weight"):
                    list(stream_slices(mod, ldr, bad_ids))

        meta_pass = list(stream_slices(cal_shell.layers[0].experts, None, meta_ids))
        assert len(meta_pass) == 1 and meta_pass[0][0]["gate_up"].device.type == "meta"

        for layer_index, block in enumerate(stream_blocks(cal_shell.layers, cal_loader)):
            passes = list(stream_slices(block.experts, cal_loader, ids, promote=False))
            assert len(passes) == 1
            views, out_ids, slot_map, accumulate = passes[0]
            assert out_ids is ids and slot_map is None and accumulate is False
            assert views["gate_up"] is block.experts.gate_up and views["down"] is block.experts.down
            assert torch.equal(views["gate_up"], ref.layers[layer_index].experts.gate_up)
            assert torch.equal(views["down"], ref.layers[layer_index].experts.down)

        with use_block(cal_shell.layers[1], cal_loader):
            replacement = torch.full_like(cal_shell.layers[1].experts.down, 2.5)
            cal_shell.layers[1].experts.down = nn.Parameter(replacement, requires_grad=False)
            views, out_ids, slot_map, accumulate = next(
                iter(stream_slices(cal_shell.layers[1].experts, cal_loader, ids))
            )
            assert out_ids is ids and slot_map is None and accumulate is False
            assert views["down"] is cal_shell.layers[1].experts.down and torch.equal(views["down"], replacement)

        with pytest.raises(ValueError, match="does not belong to this ModelLoader's model"):
            list(stream_slices(_MoeExperts(6, 32, 32, dtype=torch.float32), cal_loader, ids))

    # 2. Partial offload_slices: layer 0 managed by SliceLoader, layer 1 resident fallback.
    mix_shell = _new_meta_shell()
    with ModelLoader(
        mix_shell, idx, store=host, device="cpu", offload_slices=(mix_shell.layers[0].experts,)
    ).load() as mix_loader:
        v0 = next(iter(stream_slices(mix_shell.layers[0].experts, mix_loader, ids)))[0]
        v1 = next(iter(stream_slices(mix_shell.layers[1].experts, mix_loader, ids)))[0]
        assert torch.equal(v0["gate_up"], ref.layers[0].experts.gate_up)
        assert v1["gate_up"] is mix_shell.layers[1].experts.gate_up and torch.equal(
            v1["gate_up"], ref.layers[1].experts.gate_up
        )
        for bad_mod in (mix_shell, mix_shell.layers[0]):
            with pytest.raises(ValueError, match="overlaps with an offload_slices entry"):
                list(stream_slices(bad_mod, mix_loader, ids))

    # 3. ModelLoader(..., device="meta", offload_slices=()) accepts meta ids and rejects concrete ids.
    meta_shell = _new_meta_shell()
    with ModelLoader(meta_shell, idx, store=host, device="meta", offload_slices=()).load() as meta_loader:
        views, out_ids, slot_map, accumulate = next(
            iter(stream_slices(meta_shell.layers[0].experts, meta_loader, meta_ids))
        )
        assert (
            out_ids is meta_ids
            and slot_map is None
            and accumulate is False
            and views["gate_up"].device.type == "meta"
        )
        with pytest.raises(ValueError, match="ids must be on meta"):
            list(stream_slices(meta_shell.layers[0].experts, meta_loader, ids))


def test_offload_slices_meta_budgeting_multi_pool_and_zero_wid_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify observable multi-schema loading, budget ordering, live resize via `load()`, and zero WID leaks."""
    torch.manual_seed(302)
    ref = _HybridMoeModel(n_layers=3, num_experts=10, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    ref.layers[2].experts = _MoeExperts(10, 64, 96, dtype=torch.float32)
    ckpt = tmp_path / "multi_pool.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, host = make_fake_host()

    packed_registered: list[int] = []
    orig_reg_packed = host._register_packed_record
    monkeypatch.setattr(
        host,
        "_register_packed_record",
        lambda stride, fields: (packed_registered.append(wid := orig_reg_packed(stride, fields)), wid)[1],
    )

    # Observable per-module loaded values on CPU across matching and distinct slice schemas.
    with torch.device("meta"):
        cpu_shell = _HybridMoeModel(n_layers=3, num_experts=10, hidden=64, inter=64, vocab=8, dtype=torch.float32)
        cpu_shell.layers[2].experts = _MoeExperts(10, 64, 96, dtype=torch.float32)
    with ModelLoader(
        cpu_shell, idx, store=host, device="cpu", offload_blocks=(cpu_shell.layers,),
        offload_slices=[layer.experts for layer in cpu_shell.layers],
        offload_tables=[layer.ple for layer in cpu_shell.layers],
        max_active_slices=4, resident_slices=(9,), num_block_buffers=1,
    ).load() as cpu_ldr:
        assert cpu_ldr.is_offloaded and cpu_ldr.num_streamed_blocks == 0
        assert not any(sl.is_offloaded for sl in cpu_ldr._bound.slice_loaders)
        for i in range(3):
            torch.testing.assert_close(cpu_shell.layers[i].experts.gate_up, ref.layers[i].experts.gate_up)
            torch.testing.assert_close(cpu_shell.layers[i].experts.down, ref.layers[i].experts.down)
    packed_registered.clear()

    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=3, num_experts=10, hidden=64, inter=64, vocab=8, dtype=torch.float32)
        shell.layers[2].experts = _MoeExperts(10, 64, 96, dtype=torch.float32)
    loader = ModelLoader(
        shell, idx, store=host, device="meta", offload_blocks=(shell.layers,),
        offload_slices=[layer.experts for layer in shell.layers],
        offload_tables=[layer.ple for layer in shell.layers],
        max_active_slices=4, resident_slices=(9,), num_block_buffers=1,
    )
    assert loader.min_vram_bytes < loader.full_vram_bytes
    with pytest.raises(ValueError, match="max_vram_bytes"):
        loader.load(max_vram_bytes=loader.min_vram_bytes - 1)

    # Tight budget: blocks & slices offloaded; matching layers share compacted slab, distinct schema splits.
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded and loader.num_resident_blocks == 0
    assert loader.vram_bytes <= loader.min_vram_bytes
    assert shell.layers[0].experts.gate_up.shape == shell.layers[1].experts.gate_up.shape
    assert shell.layers[0].experts.gate_up.shape[1:] != shell.layers[2].experts.gate_up.shape[1:]
    for n in (2, 6):
        assert list(stream_slices(shell.layers[0].experts, loader, torch.empty((n,), dtype=torch.int32, device="meta")))

    # Mid budget: whole blocks promote BEFORE slice pools consume surplus.
    block_bytes = sum(p.nbytes for p in ref.layers[0].attn.parameters())
    blocks_full_plus_min_slices = loader.min_vram_bytes + 2 * block_bytes
    loader.load(max_vram_bytes=blocks_full_plus_min_slices)
    assert loader.num_resident_blocks == 3 and loader.num_streamed_blocks == 0
    assert loader.is_offloaded and loader.vram_bytes <= blocks_full_plus_min_slices

    # Larger budget grows slice residency within cap; None loads full VRAM.
    mid_slice = (blocks_full_plus_min_slices + loader.full_vram_bytes) // 2
    loader.load(max_vram_bytes=mid_slice)
    assert loader.vram_bytes <= mid_slice
    loader.load(max_vram_bytes=None)
    assert loader.is_offloaded and loader.num_streamed_blocks == 0
    assert not any(sl.is_offloaded for sl in loader._bound.slice_loaders)
    assert loader.vram_bytes <= loader.full_vram_bytes

    loader.close()
    assert len(packed_registered) == 30
    for wid in packed_registered:
        with pytest.raises(ValueError, match="unknown EntryId"):
            host._raw.get_entry_bytes(wid)


def test_offload_slices_mixed_bitrate_trellis_meta_tiers_and_autopinned() -> None:
    """Mixed-bitrate Trellis with a giant pinned shared expert packs at 0% padding and fits tight budgets."""
    hidden, inter = 256, 256
    r_gu, r_dn, _ = make_varrow_trellis_experts(6, hidden_size=hidden, intermediate_size=inter, seed=71)
    sh_gu = make_uniform_trellis(rows=2 * inter, cols=hidden, bytes_per_block=144, seed=72)
    sh_dn = make_uniform_trellis(rows=hidden, cols=inter, bytes_per_block=144, seed=73)

    r_gu_sp = QuantizedWeightSpec.from_weight(r_gu)
    r_dn_sp = QuantizedWeightSpec.from_weight(r_dn)
    sh_gu_sp = QuantizedWeightSpec.from_weight(sh_gu).align_storage_layout(r_gu_sp)
    sh_dn_sp = QuantizedWeightSpec.from_weight(sh_dn).align_storage_layout(r_dn_sp)
    weights: dict[str, CheckpointValue] = {
        "gate_up": stack_checkpoint_values((*r_gu_sp.unbind(0), sh_gu_sp)),
        "down": stack_checkpoint_values((*r_dn_sp.unbind(0), sh_dn_sp)),
    }

    _, host = make_fake_host()
    with torch.device("meta"):
        mod = _MoeExperts(7, hidden, inter, dtype=torch.bfloat16)
    loader = ModelLoader(
        mod,
        weights,
        store=host,
        device="meta",
        offload_slices=(mod,),
        max_active_slices=2,
        resident_slices=(6,),
    )
    assert loader.min_vram_bytes < loader.full_vram_bytes
    loader.load(max_vram_bytes=loader.min_vram_bytes)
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
    _, host = make_fake_host()

    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=2, num_experts=6, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(shell.layers,),
        offload_slices=[layer.experts for layer in shell.layers],
        max_active_slices=2,
        num_block_buffers=1,
    ).load()

    ids = torch.tensor([0, 1], dtype=torch.int32)
    gen = stream_slices(shell.layers[0].experts, loader, ids)
    next(gen)
    with pytest.raises(RuntimeError, match="while stream_slices\\(\\) is active"):
        loader.unload()
    with pytest.raises(RuntimeError, match="while stream_slices\\(\\) is active"):
        loader.load(max_vram_bytes=None)
    with pytest.raises(RuntimeError, match="Cannot nest stream_slices"):
        next(stream_slices(shell.layers[1].experts, loader, ids))
    gen.close()

    # After closing generator, lifecycle ops work normally.
    loader.close()

    # Resizing whole-block count when slice pool plan is unchanged must not reload the slice pool.
    with torch.device("meta"):
        s_meta = _HybridMoeModel(n_layers=2, num_experts=6, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    m_ldr = ModelLoader(
        s_meta,
        idx,
        store=host,
        device="meta",
        offload_blocks=(s_meta.layers,),
        offload_slices=[layer.experts for layer in s_meta.layers],
        max_active_slices=2,
        num_block_buffers=1,
    )
    m_ldr.load(max_vram_bytes=m_ldr.min_vram_bytes)
    slice_param_before = s_meta.layers[0].experts.gate_up
    block_bytes = sum(
        p.nbytes for n, p in ref.layers[0].named_parameters() if not n.startswith("experts.")
    )
    m_ldr.load(max_vram_bytes=m_ldr.min_vram_bytes + block_bytes)
    assert m_ldr.num_resident_blocks == 2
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
    _, host = make_fake_host()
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
        store=host,
        device="meta",
        offload_slices=(het_meta["small"], het_meta["large"]),
        max_active_slices=2,
    )
    het_ldr.load(max_vram_bytes=het_ldr.min_vram_bytes)
    small_before = het_meta["small"].gate_up
    large_before = het_meta["large"].gate_up
    small_expert_bytes = sum(p.nbytes // 4 for p in het_m["small"].parameters())
    het_ldr.load(max_vram_bytes=het_ldr.min_vram_bytes + small_expert_bytes * 2)
    assert (het_meta["small"].gate_up is small_before) or (het_meta["large"].gate_up is large_before)

    # If unloading one sub-loader fails during unload(), remaining slice pools still tear down and restore meta.
    orig_unload = het_ldr._bound.blocks.unload
    monkeypatch.setattr(
        het_ldr._bound.blocks,
        "unload",
        lambda: (_ for _ in ()).throw(RuntimeError("injected sync failure")),
    )
    with pytest.raises(RuntimeError, match="injected sync failure"):
        het_ldr.unload()
    monkeypatch.setattr(het_ldr._bound.blocks, "unload", orig_unload)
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
    _, host = make_fake_host()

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
            shell, weights, store=host, device=dev, offload_slices=(shell["tied"], shell["plain"]),
            max_active_slices=2,
        ) as ldr:
            ldr.load(max_vram_bytes=ldr.min_vram_bytes if dev == "meta" else None)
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
            for overlapping in (shell, shell["tied"].sub):
                with pytest.raises(ValueError, match="overlaps with an offload_slices entry"):
                    list(stream_slices(overlapping, ldr, ids_t))
            if dev == "cpu":
                torch.testing.assert_close(v_tied["scale"], m_ref["tied"].scale)
                assert len(list(stream_slices(shell["tied"], ldr, torch.empty((0,), dtype=torch.int32)))) == 1
                assert len(list(stream_slices(shell["tied"], ldr, torch.tensor(1, dtype=torch.int32)))) == 1
                with pytest.raises(TypeError, match=r"torch\.Tensor"):
                    list(stream_slices(shell["tied"], ldr, [0]))  # type: ignore[arg-type]
                with pytest.raises(ValueError, match="offload_slices"):
                    ldr.set_adapters([Adapter({"tied.alias_w": torch.zeros(4, 4, 4)})])

    # Cross-boundary tie between two offload_slices modules is rejected.
    with torch.device("meta"):
        bad = nn.ModuleDict({"a": _TiedSliceMod(4, with_aliases=False), "b": _TiedSliceMod(4, with_aliases=False)})
        bad["b"].w = bad["a"].w
    with pytest.raises(ValueError, match="cannot cross an offload boundary"):
        ModelLoader(
            bad, {"a.w": weights["tied.w"], "a.scale": weights["tied.scale"], "b.scale": weights["plain.scale"]},
            store=host, device="cpu", offload_slices=(bad["a"], bad["b"]),
        )


def _make_mixed_bitrate_trellis_weights(
    num_routed: int,
    *,
    hidden: int = 256,
    inter: int = 256,
    widths_pattern: tuple[int, ...] = (64, 128),
    seed: int = 350,
    with_pinned_shared: bool = True,
) -> dict[str, CheckpointValue]:
    n_pat = len(widths_pattern)
    gu_w = [torch.full((2 * inter,), widths_pattern[e % n_pat], dtype=torch.int32) for e in range(num_routed)]
    dn_w = [torch.full((hidden,), widths_pattern[e % n_pat], dtype=torch.int32) for e in range(num_routed)]
    r_gu, r_dn, _ = make_custom_varrow_trellis_experts(
        gu_w, dn_w, hidden_size=hidden, intermediate_size=inter, seed=seed
    )
    r_gu_sp = QuantizedWeightSpec.from_weight(r_gu)
    r_dn_sp = QuantizedWeightSpec.from_weight(r_dn)
    if not with_pinned_shared:
        return {"gate_up": r_gu_sp, "down": r_dn_sp}
    sh_gu = make_uniform_trellis(rows=2 * inter, cols=hidden, bytes_per_block=144, seed=seed + 1)
    sh_dn = make_uniform_trellis(rows=hidden, cols=inter, bytes_per_block=144, seed=seed + 2)
    sh_gu_sp = QuantizedWeightSpec.from_weight(sh_gu).align_storage_layout(r_gu_sp)
    sh_dn_sp = QuantizedWeightSpec.from_weight(sh_dn).align_storage_layout(r_dn_sp)
    return {
        "gate_up": stack_checkpoint_values((*r_gu_sp.unbind(0), sh_gu_sp)),
        "down": stack_checkpoint_values((*r_dn_sp.unbind(0), sh_dn_sp)),
    }


def test_mixed_bitrate_initial_split_and_rebalance_planner() -> None:
    """Verify demand-weighted initial split, byte-weighted scoring, tail swaps, and hysteresis."""
    hidden, inter, num_routed = 256, 256, 16
    weights = _make_mixed_bitrate_trellis_weights(
        num_routed, hidden=hidden, inter=inter, widths_pattern=(64, 128), seed=350
    )
    _, host = make_fake_host()
    with torch.device("meta"):
        mod = _MoeExperts(num_routed + 1, hidden, inter, dtype=torch.bfloat16)
    with ModelLoader(
        mod,
        weights,
        store=host,
        device="meta",
        offload_slices=(mod,),
        max_active_slices=2,
        resident_slices=(num_routed,),
    ) as ldr:
        sl = ldr._bound.slice_loaders[0]
        cfg = sl._budget
        assert len(cfg.tiers) == 3  # tier 0 (2-bit, 8 items), tier 1 (4-bit, 8 items), tier 2 (pinned, 1 item)
        assert cfg.rebalanceable_tier_indices == (0, 1)
        assert cfg.tiers[2].always_resident and cfg.tiers[2].slice_ids == (num_routed,)

        s0 = tier_slot_vram_bytes(cfg, cfg.tiers[0])
        s1 = tier_slot_vram_bytes(cfg, cfg.tiers[1])
        assert s1 > s0 * 1.4  # 4-bit tier slots cost substantially more VRAM than 2-bit slots

        # 50% demand-weighted initial budget gives both tiers equal residency fraction (4, 4, 1).
        half_budget = offload_vram_bytes(cfg, (4, 4, 1))
        init_plan = sl.plan_tier_num_resident(half_budget)
        assert init_plan == (4, 4, 1)

        # Byte-weighted density: 4-bit ewma=1.5 has LOWER ewma/slot_bytes than 2-bit ewma=1.0
        # (1.5 / s1 < 1.0 / s0, so naive ewma/slot_bytes would shift the wrong way toward 2-bit!),
        # yet saves more PCIe miss bytes per VRAM byte and shifts slots toward 4-bit.
        assert (1.5 / s1) < (1.0 / s0)
        ewma_4bit_sub = [1.0 if i % 2 == 0 else 1.2 for i in range(num_routed)] + [0.0]
        assert (
            plan_tier_rebalance(
                cfg, init_plan, ewma_4bit_sub, sl._slice_payload_bytes, budget=half_budget
            )
            is None
        )
        ewma_4bit_wins = [1.0 if i % 2 == 0 else 1.5 for i in range(num_routed)] + [0.0]
        planned = plan_tier_rebalance(
            cfg, init_plan, ewma_4bit_wins, sl._slice_payload_bytes, budget=half_budget
        )
        assert planned is not None
        new_res, res_items = planned
        assert new_res[1] > init_plan[1] and new_res[0] < init_plan[0] and new_res[2] == 1
        assert offload_vram_bytes(cfg, new_res) <= half_budget
        assert res_items[-1] == num_routed and len(res_items) == sum(new_res)

        # Idempotent: calling again at the optimal plan returns None.
        assert (
            plan_tier_rebalance(
                cfg, new_res, ewma_4bit_wins, sl._slice_payload_bytes, budget=half_budget
            )
            is None
        )

        # Zero / non-finite / huge-balanced / balanced / sub-threshold noise all short-circuit as None.
        tiny_tail = [100.0 if i in (0, 2, 4, 6, 1, 3, 5, 7) else 0.0 for i in range(num_routed)] + [0.0]
        tiny_tail[9] = 0.05  # < 1% of total traffic even though 100% of cur_miss
        for noop_scores in (
            [0.0] * 17,
            [float("nan"), float("-inf"), float("inf"), -1.0] + [0.0] * 13,
            [1.0] * num_routed + [0.0],
            [1e305] * num_routed + [0.0],  # huge finite scores must not overflow to NaN
            tiny_tail,
        ):
            assert plan_tier_rebalance(cfg, init_plan, noop_scores, sl._slice_payload_bytes, budget=half_budget) is None
        # Tiny rebalanceable scores paired with a huge pinned-tier score stay scale-invariant.
        tiny_skew = [1e-305 if i % 2 == 0 else 1.5e-305 for i in range(num_routed)] + [1e305]
        assert plan_tier_rebalance(
            cfg, init_plan, tiny_skew, sl._slice_payload_bytes, budget=half_budget
        ) == planned

        # Wrong ewma length raises ValueError.
        with pytest.raises(ValueError, match="ewma_scores length"):
            plan_tier_rebalance(cfg, init_plan, [1.0, 2.0], sl._slice_payload_bytes, budget=half_budget)

        # Knapsack tail swap & multi-slot boundary: exact 2-tier planning finds both (0, 1, 1)
        # and (0, 3, 1) where greedy + 1-slot swaps get stuck at (1, 0, 1) / (5, 0, 1).
        one_big_budget = offload_vram_bytes(cfg, (0, 1, 1))
        ewma_tail_trap = [10.0, 9.0] + [0.0] * (num_routed - 1)
        assert plan_tier_rebalance(
            cfg, (1, 0, 1), ewma_tail_trap, sl._slice_payload_bytes, budget=one_big_budget
        ) == ((0, 1, 1), [1, num_routed])

        multi_budget = offload_vram_bytes(cfg, (0, 3, 1))
        t0_b = cfg.layout.record_stride_bytes + sum(sl._slice_payload_bytes[0])
        t1_b = cfg.layout.record_stride_bytes + sum(sl._slice_payload_bytes[1])
        e0_dense = 1.005 * (t1_b / s1) / (t0_b / s0)
        max_t0 = (multi_budget - offload_vram_bytes(cfg, (0, 0, 1))) // s0
        ewma_multi = [0.0] * (num_routed + 1)
        for e in cfg.tiers[0].slice_ids[:max_t0]:
            ewma_multi[e] = e0_dense
        for e in cfg.tiers[1].slice_ids[:3]:
            ewma_multi[e] = 1.0
        multi_plan = plan_tier_rebalance(
            cfg, (max_t0, 0, 1), ewma_multi, sl._slice_payload_bytes, budget=multi_budget
        )
        assert multi_plan is not None and multi_plan[0] == (0, 3, 1)


def test_rebalance_planner_scratch_cliff_three_tiers_and_autopinned() -> None:
    """Verify full-tier scratch-shrink cliffs (2-tier & 3-tier), 3-tier rebalancing, and auto-pinned tiers."""
    _, host = make_fake_host()

    # 2-tier scratch-shrink cliff: (0, 2) fits, (0, 3) exceeds budget, (0, 4) fits by shrinking scratch!
    w2 = _make_mixed_bitrate_trellis_weights(
        8, hidden=256, inter=256, widths_pattern=(64, 128), seed=353, with_pinned_shared=False
    )
    with torch.device("meta"):
        m2 = _MoeExperts(8, 256, 256, dtype=torch.bfloat16)
    with ModelLoader(m2, w2, store=host, device="meta", offload_slices=(m2,), max_active_slices=4) as l2:
        sl2 = l2._bound.slice_loaders[0]
        cfg2 = sl2._budget
        c02, c03, c04 = (offload_vram_bytes(cfg2, r) for r in ((0, 2), (0, 3), (0, 4)))
        assert c02 < c04 < c03
        cliff_ewma = [0.0 if i % 2 == 0 else 1.0 for i in range(8)]
        cliff_plan = plan_tier_rebalance(cfg2, (0, 2), cliff_ewma, sl2._slice_payload_bytes, budget=c04)
        assert cliff_plan is not None and cliff_plan[0] == (0, 4)

    # 3-tier mixed-bitrate (2-bit, 3-bit, 4-bit + pinned shared): verifies K >= 3 solver + cliff.
    w3 = _make_mixed_bitrate_trellis_weights(
        12, hidden=256, inter=256, widths_pattern=(64, 96, 128), seed=354, with_pinned_shared=True
    )
    with torch.device("meta"):
        m3 = _MoeExperts(13, 256, 256, dtype=torch.bfloat16)
    with ModelLoader(
        m3, w3, store=host, device="meta", offload_slices=(m3,), max_active_slices=8, resident_slices=(12,)
    ) as l3:
        sl3 = l3._bound.slice_loaders[0]
        cfg3 = sl3._budget
        assert len(cfg3.tiers) == 4 and cfg3.rebalanceable_tier_indices == (0, 1, 2)
        mid3 = offload_vram_bytes(cfg3, (2, 2, 2, 1))
        ewma_3t = [10.0 if i % 3 == 2 else 0.1 for i in range(12)] + [0.0]
        p3 = plan_tier_rebalance(cfg3, (2, 2, 2, 1), ewma_3t, sl3._slice_payload_bytes, budget=mid3)
        assert p3 is not None and p3[0][2] == 4 and p3[0][3] == 1 and offload_vram_bytes(cfg3, p3[0]) <= mid3

        # 3-tier scratch-shrink cliff: (0, 0, 2, 1) fits, (0, 0, 3, 1) exceeds budget, (0, 0, 4, 1) fits!
        c3_2, c3_3, c3_4 = (
            offload_vram_bytes(cfg3, r) for r in ((0, 0, 2, 1), (0, 0, 3, 1), (0, 0, 4, 1))
        )
        assert c3_2 < c3_4 < c3_3
        ewma_3c = [1.0 if i % 3 == 2 else 0.0 for i in range(12)] + [0.0]
        p3c = plan_tier_rebalance(cfg3, (0, 0, 2, 1), ewma_3c, sl3._slice_payload_bytes, budget=c3_4)
        assert p3c is not None and p3c[0][2] == 4 and p3c[0][3] == 1

    # Auto-pinned giant tier: 16 routed (14 small 2-bit + 2 giant 4-bit) with max_active=8 ->
    # full residency of the 2 giant items costs less than 8 giant scratch slots, so tier 1 is
    # auto-pinned in base_tier_num_resident and excluded from rebalanceable_tier_indices.
    widths_ap = (64,) * 14 + (128,) * 2
    w_ap = _make_mixed_bitrate_trellis_weights(
        16, hidden=256, inter=256, widths_pattern=widths_ap, seed=355, with_pinned_shared=False
    )
    with torch.device("meta"):
        m_ap = _MoeExperts(16, 256, 256, dtype=torch.bfloat16)
    with ModelLoader(m_ap, w_ap, store=host, device="meta", offload_slices=(m_ap,), max_active_slices=8) as l_ap:
        sl_ap = l_ap._bound.slice_loaders[0]
        cfg_ap = sl_ap._budget
        assert len(cfg_ap.tiers) == 2 and cfg_ap.base_tier_num_resident == (0, 2)
        assert cfg_ap.rebalanceable_tier_indices == (0,)
        assert (
            plan_tier_rebalance(
                cfg_ap, (4, 2), [1.0] * 16, sl_ap._slice_payload_bytes, budget=cfg_ap.full_vram_bytes - 1
            )
            is None
        )


def test_model_loader_rebalance_lifecycle_guards_and_noops(tmp_path: Path) -> None:
    """Validate `rebalance()` guards (closed, active stream) and zero-op cases (unloaded, all-VRAM, meta)."""
    torch.manual_seed(351)
    hidden, inter, num_routed = 256, 256, 8
    weights = _make_mixed_bitrate_trellis_weights(
        num_routed, hidden=hidden, inter=inter, widths_pattern=(64, 128), seed=352
    )
    _, host = make_fake_host()

    with torch.device("meta"):
        mod = _MoeExperts(num_routed + 1, hidden, inter, dtype=torch.bfloat16)
    ldr = ModelLoader(
        mod,
        weights,
        store=host,
        device="meta",
        offload_slices=(mod,),
        max_active_slices=2,
        resident_slices=(num_routed,),
    )
    # Unloaded -> False.
    assert ldr.rebalance() is False
    # All-VRAM -> False.
    ldr.load(max_vram_bytes=None)
    assert ldr.rebalance() is False
    # Offloaded on meta -> False (cannot readback meta ewma).
    ldr.load(max_vram_bytes=(ldr.min_vram_bytes + ldr.full_vram_bytes) // 2)
    assert ldr.is_offloaded and ldr.rebalance() is False
    # Active stream_slices() -> raises.
    gen = stream_slices(mod, ldr, torch.empty((2,), dtype=torch.int32, device="meta"))
    next(gen)
    with pytest.raises(RuntimeError, match="while stream_slices\\(\\) is active"):
        ldr.rebalance()
    gen.close()
    # Closed -> raises.
    ldr.close()
    with pytest.raises(RuntimeError, match="closed"):
        ldr.rebalance()

    # Single-tier dense model loaded on CPU -> False.
    ref = _HybridMoeModel(n_layers=1, num_experts=4, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    ckpt = tmp_path / "dense_rebal.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=1, num_experts=4, hidden=64, inter=64, vocab=8, dtype=torch.float32)
    with ModelLoader(
        shell, idx, store=host, device="cpu", offload_slices=(shell.layers[0].experts,)
    ).load() as cpu_ldr:
        assert cpu_ldr.rebalance() is False


# --- Live GPU (RTX 5090 / CUDA / ROCm) tests --------------------------------


def _run_hybrid_model(
    model: _HybridMoeModel,
    loader: ModelLoader | None,
    x: torch.Tensor,
    ids: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    h = model.stem(x)
    for layer in stream_blocks(model.layers, loader):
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
    ModelLoader(rival_m, rival_idx, store=host, device=device).load().close()


@GPU
def test_gpu_hybrid_cross_layer_moe_decode_waves_and_resize(tmp_path: Path) -> None:
    """Hybrid offload + cross-layer offload_slices + offload_tables: decode, waves, live resize."""
    device = torch.device("cuda:0")
    torch.manual_seed(310)
    n_layers, num_e, hidden, inter, vocab = 3, 12, 256, 256, 16
    ref = _HybridMoeModel(n_layers, num_e, hidden, inter, vocab, dtype=torch.bfloat16)
    ckpt = tmp_path / "hybrid_gpu.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=128 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers, num_e, hidden, inter, vocab, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device=device,
        offload_blocks=(shell.layers,),
        offload_slices=[layer.experts for layer in shell.layers],
        offload_tables=[layer.ple for layer in shell.layers],
        max_active_slices=4,
        resident_slices=(num_e - 1,),
        num_block_buffers=2,
    )
    mid_budget = (loader.min_vram_bytes + loader.full_vram_bytes) // 2
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded and loader.num_streamed_blocks == n_layers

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
            lookup_rows(shell.layers[1].ple, loader, ple_ids),
            ref_gpu.layers[1].ple.weight[ple_ids.to(device)],
        )

    loader.load(max_vram_bytes=mid_budget)
    with torch.inference_mode():
        # Layer 2's experts start non-resident at mid_budget; in-step promote=True warms and promotes them.
        hot_ids = torch.tensor([[9, 10], [9, 10]], dtype=torch.int32, device=device)
        for _ in range(5):
            _run_slice_moe(x_dec, shell.layers[2].experts, loader, hot_ids, w_dec, promote=True)
    with torch.inference_mode():
        torch.testing.assert_close(
            _run_hybrid_model(shell, loader, x_dec, ids_dec, w_dec), ref_dec, rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(
            _run_hybrid_model(shell, loader, x_pre, ids_pre, w_pre), ref_pre, rtol=2e-2, atol=2e-2
        )
    loader.load(max_vram_bytes=None)
    assert loader.is_offloaded and loader.num_streamed_blocks == 0
    assert not any(sl.is_offloaded for sl in loader._bound.slice_loaders)
    with torch.inference_mode():
        torch.testing.assert_close(
            _run_hybrid_model(shell, loader, x_dec, ids_dec, w_dec), ref_dec, rtol=2e-2, atol=2e-2
        )
    loader.close()


@GPU
def test_gpu_mixed_bitrate_trellis_slices_offload_and_waves(tmp_path: Path) -> None:
    """Mixed-bitrate variable-row Trellis + pinned shared expert at min_vram_bytes and mid_vram_bytes."""
    device = torch.device("cuda:0")
    torch.manual_seed(320)
    hidden, inter, num_routed = 256, 256, 6
    r_gu, r_dn, _ = make_varrow_trellis_experts(num_routed, hidden_size=hidden, intermediate_size=inter, seed=321)
    sh_gu = make_uniform_trellis(rows=2 * inter, cols=hidden, bytes_per_block=144, seed=322)
    sh_dn = make_uniform_trellis(rows=hidden, cols=inter, bytes_per_block=144, seed=323)

    flat, meta = unfold_quantized_checkpoint(
        {"r_gu": r_gu, "r_dn": r_dn, "sh_gu": sh_gu, "sh_dn": sh_dn}
    )
    ckpt = tmp_path / "trellis_slices.safetensors"
    save_file(flat, ckpt, metadata=meta)
    opened = open_checkpoint(ckpt)
    r_gu_sp, r_dn_sp = opened["r_gu"], opened["r_dn"]
    sh_gu_sp, sh_dn_sp = opened["sh_gu"], opened["sh_dn"]
    assert isinstance(r_gu_sp, QuantizedWeightSpec) and isinstance(r_dn_sp, QuantizedWeightSpec)
    assert isinstance(sh_gu_sp, QuantizedWeightSpec) and isinstance(sh_dn_sp, QuantizedWeightSpec)
    weights: dict[str, CheckpointValue] = {
        "gate_up": stack_checkpoint_values((*r_gu_sp.unbind(0), sh_gu_sp.align_storage_layout(r_gu_sp))),
        "down": stack_checkpoint_values((*r_dn_sp.unbind(0), sh_dn_sp.align_storage_layout(r_dn_sp))),
    }
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        mod = _MoeExperts(num_routed + 1, hidden, inter, dtype=torch.bfloat16)
    loader = ModelLoader(
        mod,
        weights,
        store=host,
        device=device,
        offload_slices=(mod,),
        max_active_slices=2,
        resident_slices=(num_routed,),
    )
    x = torch.randn((3, hidden), dtype=torch.bfloat16, device=device) * 1e-3
    ids_dec = torch.tensor([[0, num_routed]], dtype=torch.int32, device=device)
    w_dec = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)
    ids_pre = torch.tensor([[0, 2], [3, 5], [1, num_routed]], dtype=torch.int32, device=device)
    w_pre = torch.full((3, 2), 0.5, dtype=torch.bfloat16, device=device)

    loader.load(max_vram_bytes=None)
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
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded
    with torch.inference_mode():
        assert torch.equal(_run_slice_moe(x[:1], mod, loader, ids_dec, w_dec), ref_dec)
        _assert_wave_close(_run_slice_moe(x, mod, loader, ids_pre, w_pre))

    # Odd max_active_slices=3 automatically exercises single-buffered waves and matches reference.
    with torch.device("meta"):
        mod_sb = _MoeExperts(num_routed + 1, hidden, inter, dtype=torch.bfloat16)
    with (
        ModelLoader(
            mod_sb,
            weights,
            store=host,
            device=device,
            offload_slices=(mod_sb,),
            max_active_slices=3,
            resident_slices=(num_routed,),
        ) as sb_loader,
        torch.inference_mode(),
    ):
        sb_loader.load(max_vram_bytes=sb_loader.min_vram_bytes)
        _assert_wave_close(_run_slice_moe(x, mod_sb, sb_loader, ids_pre, w_pre))

    # Mid VRAM -> in-step promotion serves mixed-bitrate experts cleanly.
    loader.load(max_vram_bytes=(loader.min_vram_bytes + loader.full_vram_bytes) // 2)
    with torch.inference_mode():
        _run_slice_moe(x, mod, loader, ids_pre, w_pre)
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

    rt = GpuRuntime.create_auto()
    budgets = {
        "pageable_only": (0, 64 << 20, 4 << 20),
        "nvme_only": (0, 0, 4 << 20),
        "partial_eviction": (4 << 20, 4 << 20, 2 << 20),
    }
    pin_b, page_b, slab_b = budgets[tier_mode]
    host = HostStore(rt, max_pinned_bytes=pin_b, max_pageable_bytes=page_b, chunk_bytes=slab_b)
    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers, num_e, hidden, inter, vocab, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device=device,
        offload_blocks=(shell.layers,),
        offload_slices=[layer.experts for layer in shell.layers],
        max_active_slices=4,
        num_block_buffers=2,
    ).load(max_vram_bytes=None)
    loader.load(max_vram_bytes=loader.min_vram_bytes)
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
def test_gpu_offload_slices_compiled_kernel_and_captured_wave_bound(tmp_path: Path) -> None:
    """`stream_slices()` works with compiled inner MoE kernels and bounds captured CUDA Graph waves."""
    device = torch.device("cuda:0")
    torch.manual_seed(340)
    num_e, hidden, inter = 8, 256, 256
    ref = _MoeExperts(num_e, hidden, inter, dtype=torch.bfloat16)
    ckpt = tmp_path / "compile_slices.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=32 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        mod = _MoeExperts(num_e, hidden, inter, dtype=torch.bfloat16)
    loader = ModelLoader(mod, idx, store=host, device=device, offload_slices=(mod,), max_active_slices=4)
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded

    ref_gpu = ref.to(device)
    compiled_moe = torch.compile(moe_ffn, fullgraph=True)

    def _run_step(x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for views, ids_p, smap, acc in stream_slices(mod, loader, ids):
            compiled_moe(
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
            got = _run_step(x_dec, ids, w_dec)
            exp = moe_ffn(x_dec, ref_gpu.gate_up, ref_gpu.down, ids, w_dec)
            torch.testing.assert_close(got, exp, rtol=2e-2, atol=2e-2)

        for batch in ([[0, 1], [2, 3], [4, 5], [6, 7]], [[7, 4], [2, 0], [5, 1], [6, 3]]):
            ids = torch.tensor(batch, dtype=torch.int32, device=device)
            got = _run_step(x_pre, ids, w_pre)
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


def _warm_slice_pairs(
    x: torch.Tensor,
    mod: nn.Module,
    loader: ModelLoader,
    w_dec: torch.Tensor,
    pairs: tuple[tuple[int, int], ...],
    *,
    repeats: int,
) -> None:
    for _ in range(repeats):
        for pair in pairs:
            ids = torch.tensor([pair], dtype=torch.int32, device=x.device)
            _run_slice_moe(x, mod, loader, ids, w_dec)


def _build_gpu_mixed_bitrate_fixture(
    tmp_path: Path, host: HostStore, device: torch.device, *, num_routed: int = 12, hidden: int = 256, inter: int = 256
) -> tuple[nn.Embedding, _MoeExperts, ModelLoader, torch.Tensor]:
    r_gu, r_dn, _ = make_varrow_trellis_experts(
        num_routed,
        hidden_size=hidden,
        intermediate_size=inter,
        widths_pattern=(64, 128),
        mixed_per_expert=True,
        seed=361,
    )
    sh_gu = make_uniform_trellis(rows=2 * inter, cols=hidden, bytes_per_block=144, seed=362)
    sh_dn = make_uniform_trellis(rows=hidden, cols=inter, bytes_per_block=144, seed=363)
    ple_w = torch.randn((16, hidden), dtype=torch.bfloat16)
    flat, meta = unfold_quantized_checkpoint(
        {"r_gu": r_gu, "r_dn": r_dn, "sh_gu": sh_gu, "sh_dn": sh_dn, "ple.weight": ple_w}
    )
    ckpt = tmp_path / "trellis_rebal.safetensors"
    save_file(flat, ckpt, metadata=meta)
    opened = open_checkpoint(ckpt)
    r_gu_sp, r_dn_sp = opened["r_gu"], opened["r_dn"]
    sh_gu_sp, sh_dn_sp = opened["sh_gu"], opened["sh_dn"]
    assert isinstance(r_gu_sp, QuantizedWeightSpec)
    assert isinstance(r_dn_sp, QuantizedWeightSpec)
    assert isinstance(sh_gu_sp, QuantizedWeightSpec)
    assert isinstance(sh_dn_sp, QuantizedWeightSpec)
    weights: dict[str, CheckpointValue] = {
        "experts.gate_up": stack_checkpoint_values((*r_gu_sp.unbind(0), sh_gu_sp.align_storage_layout(r_gu_sp))),
        "experts.down": stack_checkpoint_values((*r_dn_sp.unbind(0), sh_dn_sp.align_storage_layout(r_dn_sp))),
        "ple.weight": opened["ple.weight"],
    }
    with torch.device("meta"):
        container = nn.Module()
        experts = _MoeExperts(num_routed + 1, hidden, inter, dtype=torch.bfloat16)
        ple = nn.Embedding(16, hidden, dtype=torch.bfloat16)
        container.experts = experts
        container.ple = ple
    loader = ModelLoader(
        container,
        weights,
        store=host,
        device=device,
        offload_slices=(experts,),
        offload_tables=(ple,),
        max_active_slices=2,
        resident_slices=(num_routed,),
    )
    return ple, experts, loader, ple_w


@GPU
def test_gpu_rebalance_uniform_noop_and_graph_preserve(tmp_path: Path) -> None:
    """Single-tier uniform MoE short-circuits `rebalance()` as zero-alloc no-op keeping CUDA Graph valid."""
    device = torch.device("cuda:0")
    torch.manual_seed(360)
    hidden, inter = 256, 256
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)

    u_ref = _MoeExperts(8, hidden, inter, dtype=torch.bfloat16)
    u_ckpt = tmp_path / "uniform_rebal.safetensors"
    save_file({k: v.detach().clone() for k, v in u_ref.state_dict().items()}, u_ckpt)
    u_idx = SafetensorsIndex.open(u_ckpt)
    with torch.device("meta"):
        u_mod = _MoeExperts(8, hidden, inter, dtype=torch.bfloat16)
    with ModelLoader(u_mod, u_idx, store=host, device=device, offload_slices=(u_mod,), max_active_slices=2) as u_ldr:
        u_ldr.load(max_vram_bytes=(u_ldr.min_vram_bytes + u_ldr.full_vram_bytes) // 2)
        u_ptr = int(u_mod.gate_up.data_ptr())
        x_u = torch.randn((1, hidden), dtype=torch.bfloat16, device=device) * 0.1
        ids_u = torch.tensor([[0, 3]], dtype=torch.int32, device=device)
        w_u = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)
        out_u = torch.empty_like(x_u)
        with torch.inference_mode():
            out_u.copy_(_run_slice_moe(x_u, u_mod, u_ldr, ids_u, w_u))
            torch.cuda.synchronize(device)
            g_u = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_u):
                out_u.copy_(_run_slice_moe(x_u, u_mod, u_ldr, ids_u, w_u))
            g_bad = torch.cuda.CUDAGraph()
            with pytest.raises(RuntimeError, match="during CUDA/HIP Graph capture"):
                with torch.cuda.graph(g_bad):
                    out_u.zero_()
                    u_ldr.rebalance()
            del g_bad
            assert u_ldr.rebalance() is False
            assert int(u_mod.gate_up.data_ptr()) == u_ptr
            ids_u.copy_(torch.tensor([[5, 7]], dtype=torch.int32, device=device))
            g_u.replay()
            torch.cuda.synchronize(device)
            u_ref_gpu = u_ref.to(device)
            torch.testing.assert_close(
                out_u, moe_ffn(x_u, u_ref_gpu.gate_up, u_ref_gpu.down, ids_u, w_u), rtol=2e-2, atol=2e-2
            )
            del g_u


def _assert_rebalance_balanced_and_capture_guard(
    mod: _MoeExperts,
    loader: ModelLoader,
    x1: torch.Tensor,
    w_dec: torch.Tensor,
    ids_4b: torch.Tensor,
    ref_dec_4b: torch.Tensor,
) -> None:
    out_g = torch.empty_like(x1)
    ptr_before = int(mod.gate_up.bitstreams.data_ptr())
    out_g.copy_(_run_slice_moe(x1, mod, loader, ids_4b, w_dec))
    torch.cuda.synchronize(x1.device)
    g_keep = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_keep):
        out_g.copy_(_run_slice_moe(x1, mod, loader, ids_4b, w_dec))
    g_bad = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="during CUDA/HIP Graph capture"):
        with torch.cuda.graph(g_bad):
            out_g.zero_()
            loader.rebalance()
    del g_bad
    _warm_slice_pairs(x1, mod, loader, w_dec, ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)), repeats=1)
    assert loader.rebalance() is False
    assert int(mod.gate_up.bitstreams.data_ptr()) == ptr_before
    g_keep.replay()
    torch.cuda.synchronize(x1.device)
    assert torch.equal(out_g, ref_dec_4b)
    del g_keep


def _assert_rebalance_oom_cleanup(
    mod: _MoeExperts,
    loader: ModelLoader,
    x1: torch.Tensor,
    w_dec: torch.Tensor,
    ids_4b: torch.Tensor,
    ref_dec_4b: torch.Tensor,
    mid_budget: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sl = loader._bound.slice_loaders[0]
    _warm_slice_pairs(x1, mod, loader, w_dec, ((1, 3), (5, 7), (9, 11)), repeats=40)
    orig_alloc = sl._allocate_slabs
    monkeypatch.setattr(
        sl,
        "_allocate_slabs",
        lambda *a, **kw: (_ for _ in ()).throw(torch.OutOfMemoryError("injected OOM")),
    )
    with pytest.raises(torch.OutOfMemoryError, match="injected OOM"):
        loader.rebalance()
    monkeypatch.setattr(sl, "_allocate_slabs", orig_alloc)
    assert not loader.is_loaded
    assert loader.vram_bytes == 0
    assert mod.gate_up.device.type == "meta"
    assert mod.down.device.type == "meta"
    loader.load(max_vram_bytes=mid_budget)
    assert torch.equal(_run_slice_moe(x1, mod, loader, ids_4b, w_dec), ref_dec_4b)


def _assert_rebalance_4b_continuity_and_graph(
    mod: _MoeExperts,
    loader: ModelLoader,
    x: torch.Tensor,
    weights_pair: tuple[torch.Tensor, torch.Tensor],
    ids_triple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    refs_quad: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    num_routed: int,
    after_4b: tuple[int, ...],
) -> None:
    w_dec, w_pre = weights_pair
    ids_4b, ids_2b, ids_pre = ids_triple
    ref_dec_4b, ref_dec_2b, ref_pre, ref_pre_abs = refs_quad
    sl = loader._bound.slice_loaders[0]
    assert sl._state is not None
    assert sl._state.offload is not None
    dir_4b = sl._state.offload.directory
    res_set = set(dir_4b.slot_to_item.cpu().tolist())
    hot_resident = {1, 3, 5, 7, 9} & res_set
    assert num_routed in res_set and len(hot_resident) == min(5, after_4b[1])
    _run_slice_moe(x[:1], mod, loader, torch.tensor([[11, num_routed]], dtype=torch.int32, device=x.device), w_dec)
    assert hot_resident.issubset(set(dir_4b.slot_to_item.cpu().tolist()))
    ptr_after_4b = int(mod.gate_up.bitstreams.data_ptr())
    assert loader.rebalance() is False
    assert int(mod.gate_up.bitstreams.data_ptr()) == ptr_after_4b

    assert torch.equal(_run_slice_moe(x[:1], mod, loader, ids_4b, w_dec), ref_dec_4b)
    assert torch.equal(_run_slice_moe(x[:1], mod, loader, ids_2b, w_dec), ref_dec_2b)
    got_pre = _run_slice_moe(x, mod, loader, ids_pre, w_pre)
    assert bool(((got_pre.float() - ref_pre.float()).abs() <= 0.02 * ref_pre_abs + 1e-2).all())

    g_post = torch.cuda.CUDAGraph()
    out_post = torch.empty_like(x[:1])
    out_post.copy_(_run_slice_moe(x[:1], mod, loader, ids_4b, w_dec))
    torch.cuda.synchronize(x.device)
    with torch.cuda.graph(g_post):
        out_post.copy_(_run_slice_moe(x[:1], mod, loader, ids_4b, w_dec))
    g_post.replay()
    torch.cuda.synchronize(x.device)
    assert torch.equal(out_post, ref_dec_4b)
    del g_post


@GPU
def test_gpu_rebalance_mixed_bitrate_skew_bidirectional_graphs_and_oom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end GPU mixed-bitrate `ModelLoader.rebalance()`: balanced no-op, bidirectional skew, graphs, OOM."""
    device = torch.device("cuda:0")
    torch.manual_seed(365)
    hidden, num_routed = 256, 12
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)
    ple, mod, loader, ple_ref = _build_gpu_mixed_bitrate_fixture(
        tmp_path, host, device, num_routed=num_routed, hidden=hidden
    )

    x = torch.randn((3, hidden), dtype=torch.bfloat16, device=device) * 1e-3
    w_dec = torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device)
    ids_4b = torch.tensor([[1, num_routed]], dtype=torch.int32, device=device)
    ids_2b = torch.tensor([[0, num_routed]], dtype=torch.int32, device=device)
    ids_pre = torch.tensor([[0, 1], [3, 5], [7, num_routed]], dtype=torch.int32, device=device)
    w_pre = torch.full((3, 2), 0.5, dtype=torch.bfloat16, device=device)

    loader.load(max_vram_bytes=None)
    with torch.inference_mode():
        ref_pre = _run_slice_moe(x, mod, loader, ids_pre, w_pre)
        ref_pre_abs = sum(
            _run_slice_moe(x, mod, loader, ids_pre[:, k : k + 1].contiguous(), w_pre[:, k : k + 1].contiguous())
            .float()
            .abs()
            for k in range(2)
        )
        ref_dec_4b = _run_slice_moe(x[:1], mod, loader, ids_4b, w_dec)
        ref_dec_2b = _run_slice_moe(x[:1], mod, loader, ids_2b, w_dec)

    sl = loader._bound.slice_loaders[0]
    assert loader._bound.table_loader is not None
    mid_budget = offload_vram_bytes(sl._budget, (3, 3, 1)) + loader._bound.table_loader.min_vram_bytes
    loader.load(max_vram_bytes=mid_budget)
    assert sl.current_tier_num_resident == (3, 3, 1) and loader._bound.table_loader.is_offloaded
    assert loader.vram_bytes <= mid_budget
    assert loader._bound.table_loader._state is not None
    tbl_mailbox_before = loader._bound.table_loader._state.mailbox
    ple_ids = torch.tensor([0, 7, 15], dtype=torch.int64, device=device)
    ple_ref_gpu = ple_ref.to(device)

    with torch.inference_mode():
        _assert_rebalance_balanced_and_capture_guard(mod, loader, x[:1], w_dec, ids_4b, ref_dec_4b)

        _warm_slice_pairs(x[:1], mod, loader, w_dec, ((1, 3), (5, 7), (9, 1)), repeats=12)
        assert loader.rebalance() is True
        assert loader._bound.table_loader._state is not None
        assert loader._bound.table_loader._state.mailbox is tbl_mailbox_before
        after_4b = sl.current_tier_num_resident
        assert after_4b is not None and after_4b[1] > 3 and after_4b[0] < 3 and after_4b[2] == 1
        assert loader.vram_bytes <= mid_budget

        _assert_rebalance_4b_continuity_and_graph(
            mod,
            loader,
            x,
            (w_dec, w_pre),
            (ids_4b, ids_2b, ids_pre),
            (ref_dec_4b, ref_dec_2b, ref_pre, ref_pre_abs),
            num_routed=num_routed,
            after_4b=after_4b,
        )

        # Bidirectional shift: heat up 2-bit experts -> shifts slots back to tier 0.
        _warm_slice_pairs(x[:1], mod, loader, w_dec, ((0, 2), (4, 6), (8, 10)), repeats=40)
        assert loader.rebalance() is True
        assert loader._bound.table_loader._state is not None
        assert loader._bound.table_loader._state.mailbox is tbl_mailbox_before
        after_2b = sl.current_tier_num_resident
        assert after_2b is not None and after_2b[0] > after_4b[0] and after_2b[1] < after_4b[1] and after_2b[2] == 1
        assert loader.vram_bytes <= mid_budget
        assert torch.equal(_run_slice_moe(x[:1], mod, loader, ids_2b, w_dec), ref_dec_2b)
        assert torch.equal(lookup_rows(ple, loader, ple_ids), ple_ref_gpu[ple_ids])

        _assert_rebalance_oom_cleanup(mod, loader, x[:1], w_dec, ids_4b, ref_dec_4b, mid_budget, monkeypatch)
        assert torch.equal(lookup_rows(ple, loader, ple_ids), ple_ref_gpu[ple_ids])
    loader.close()


def _assert_multi_pool_outputs(
    loader: ModelLoader,
    mods: tuple[_MoeExperts, _MoeExperts],
    x: torch.Tensor,
    weights_pair: tuple[torch.Tensor, torch.Tensor],
    ids_triple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    refs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    mod_a, mod_b = mods
    w_dec, w_pre = weights_pair
    ids_4b, ids_2b, ids_pre = ids_triple
    ref_a_4b, ref_a_2b, ref_b_4b, ref_b_2b, ref_a_pre, ref_a_abs = refs
    assert torch.equal(_run_slice_moe(x[:1], mod_a, loader, ids_4b, w_dec), ref_a_4b)
    assert torch.equal(_run_slice_moe(x[:1], mod_a, loader, ids_2b, w_dec), ref_a_2b)
    assert torch.equal(_run_slice_moe(x[:1], mod_b, loader, ids_4b, w_dec), ref_b_4b)
    assert torch.equal(_run_slice_moe(x[:1], mod_b, loader, ids_2b, w_dec), ref_b_2b)
    got_pre = _run_slice_moe(x, mod_a, loader, ids_pre, w_pre)
    assert bool(((got_pre.float() - ref_a_pre.float()).abs() <= 0.02 * ref_a_abs + 1e-2).all())


@GPU
def test_gpu_rebalance_full_tier_scratch_shrink_reexpand_and_multi_pool() -> None:
    """Verify live GPU full-tier saturation (scratch shrink -> re-expand) and multi-pool rebalance."""
    device = torch.device("cuda:0")
    torch.manual_seed(370)
    hidden, num_routed = 256, 12
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=64 << 20, max_pageable_bytes=0)

    w_a = _make_mixed_bitrate_trellis_weights(num_routed, hidden=hidden, inter=256, widths_pattern=(64, 128), seed=371)
    w_b = _make_mixed_bitrate_trellis_weights(num_routed, hidden=hidden, inter=512, widths_pattern=(64, 128), seed=375)
    weights: dict[str, CheckpointValue] = {
        **{f"a.{k}": v for k, v in w_a.items()},
        **{f"b.{k}": v for k, v in w_b.items()},
    }
    with torch.device("meta"):
        root = nn.Module()
        mod_a = _MoeExperts(num_routed + 1, hidden, 256, dtype=torch.bfloat16)
        mod_b = _MoeExperts(num_routed + 1, hidden, 512, dtype=torch.bfloat16)
        root.a, root.b = mod_a, mod_b

    with ModelLoader(
        root,
        weights,
        store=host,
        device=device,
        offload_slices=(mod_a, mod_b),
        max_active_slices=4,
        resident_slices=(num_routed,),
    ) as loader:
        assert len(loader._bound.slice_loaders) == 2
        sl_a, sl_b = loader._bound.slice_loaders
        x = torch.randn((3, hidden), dtype=torch.bfloat16, device=device) * 1e-3
        w_dec, w_pre = (
            torch.full((1, 2), 0.5, dtype=torch.bfloat16, device=device),
            torch.full((3, 2), 0.5, dtype=torch.bfloat16, device=device),
        )
        ids_4b = torch.tensor([[1, num_routed]], dtype=torch.int32, device=device)
        ids_2b = torch.tensor([[0, num_routed]], dtype=torch.int32, device=device)
        ids_pre = torch.tensor([[0, 1], [2, 3], [5, num_routed]], dtype=torch.int32, device=device)

        loader.load(max_vram_bytes=None)
        with torch.inference_mode():
            refs = (
                _run_slice_moe(x[:1], mod_a, loader, ids_4b, w_dec),
                _run_slice_moe(x[:1], mod_a, loader, ids_2b, w_dec),
                _run_slice_moe(x[:1], mod_b, loader, ids_4b, w_dec),
                _run_slice_moe(x[:1], mod_b, loader, ids_2b, w_dec),
                _run_slice_moe(x, mod_a, loader, ids_pre, w_pre),
                sum(
                    _run_slice_moe(
                        x, mod_a, loader, ids_pre[:, k : k + 1].contiguous(), w_pre[:, k : k + 1].contiguous()
                    )
                    .float()
                    .abs()
                    for k in range(2)
                ),
            )

        budget = offload_vram_bytes(sl_a._budget, (3, 3, 1)) + offload_vram_bytes(sl_b._budget, (3, 3, 1))
        loader.load(max_vram_bytes=budget)
        assert sl_a._state is not None and sl_a._state.offload is not None
        init_scratch_a = sl_a._state.offload.slab_transfer_bytes

        with torch.inference_mode():
            # Pool A saturates tier 1 (6/6 -> scratch shrinks from 4-bit to 2-bit); pool B shifts to tier 0.
            _warm_slice_pairs(x[:1], mod_a, loader, w_dec, ((1, 3), (5, 7), (9, 11)), repeats=16)
            _warm_slice_pairs(x[:1], mod_b, loader, w_dec, ((0, 2), (4, 6), (8, 10)), repeats=16)
            assert loader.rebalance() is True and loader.vram_bytes <= budget
            assert sl_a.current_tier_num_resident is not None and sl_a.current_tier_num_resident[1] == 6
            assert sl_b.current_tier_num_resident is not None and sl_b.current_tier_num_resident[0] == 6
            assert sl_a._state is not None and sl_a._state.offload is not None
            assert sum(sl_a._state.offload.slab_transfer_bytes[1:]) < sum(init_scratch_a[1:])
            item_tier_a = sl_a._state.offload.directory.item_tier
            assert item_tier_a is not None
            assert all(int(item_tier_a[e].item()) == -1 for e in (1, 3, 5, 7, 9, 11))
            _assert_multi_pool_outputs(loader, (mod_a, mod_b), x, (w_dec, w_pre), (ids_4b, ids_2b, ids_pre), refs)

            # Heat 2-bit experts on pool A -> tier 1 drops < 6 and scratch re-expands to 4-bit!
            _warm_slice_pairs(x[:1], mod_a, loader, w_dec, ((0, 2), (4, 6), (8, 10)), repeats=40)
            assert loader.rebalance() is True and loader.vram_bytes <= budget
            assert sl_a.current_tier_num_resident is not None and sl_a.current_tier_num_resident[1] < 6
            assert sl_a._state is not None and sl_a._state.offload is not None
            assert sl_a._state.offload.slab_transfer_bytes == init_scratch_a
            _assert_multi_pool_outputs(loader, (mod_a, mod_b), x, (w_dec, w_pre), (ids_4b, ids_2b, ids_pre), refs)


def _run_prefetched_moe(
    x: torch.Tensor,
    experts: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    intervening_w: torch.Tensor | None = None,
    promote: bool = True,
) -> torch.Tensor:
    with prefetch_slices(experts, loader, ids, promote=promote) as take_slices:
        h = x if intervening_w is None else x + (x @ intervening_w) * 0.05
        out: torch.Tensor | None = None
        for views, slot_ids, slot_map, accumulate in take_slices():
            out = moe_ffn(
                h,
                views["gate_up"],
                views["down"],
                slot_ids,
                weights,
                expert_to_slot=slot_map,
                out=out,
                accumulate=accumulate,
            )
        assert out is not None
        return out


def test_prefetch_slices_guards_and_resident_fallback(tmp_path: Path) -> None:
    """`prefetch_slices` enforces one-shot, active-scope, resident fallback, and overlap guards."""
    torch.manual_seed(380)
    ref = _HybridMoeModel(n_layers=2, num_experts=6, hidden=32, inter=32, vocab=8, dtype=torch.float32)
    ckpt = tmp_path / "prefetch_guards.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, host = make_fake_host()
    ids = torch.tensor([0, 2], dtype=torch.int32)

    with prefetch_slices(ref.layers[0].experts, None, ids) as take_standalone:
        passes = list(take_standalone())
        assert len(passes) == 1 and passes[0][0]["gate_up"] is ref.layers[0].experts.gate_up
        with pytest.raises(RuntimeError, match="already been taken"):
            take_standalone()
    with prefetch_slices(ref.layers[0].experts, None, ids) as take_unconsumed:
        pass
    with pytest.raises(RuntimeError, match="after exiting prefetch_slices"):
        take_unconsumed()

    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=2, num_experts=6, hidden=32, inter=32, vocab=8, dtype=torch.float32)
    loader = ModelLoader(
        shell, idx, store=host, device="cpu", offload_slices=(shell.layers[0].experts,), max_active_slices=2
    )
    with pytest.raises(RuntimeError, match="not loaded"), prefetch_slices(shell.layers[0].experts, loader, ids):
        pass
    loader.load()

    with prefetch_slices(shell.layers[0].experts, loader, ids) as take_res:
        views = next(iter(take_res()))[0]
        assert torch.equal(views["gate_up"], ref.layers[0].experts.gate_up)
        # Active lock remains held after take_slices() until exiting the `with` block (borrowed views).
        for op in (loader.unload, loader.close, lambda: loader.load(max_vram_bytes=None)):
            with pytest.raises(RuntimeError, match=r"prefetch_slices\(\) is active"):
                op()
        with pytest.raises(RuntimeError, match=r"Cannot nest stream_slices\(\)"):
            next(iter(stream_slices(shell.layers[0].experts, loader, ids)))
        with pytest.raises(RuntimeError, match=r"Cannot nest prefetch_slices\(\)"):
            with prefetch_slices(shell.layers[0].experts, loader, ids):
                pass

    # Unregistered own submodule falls back cleanly; overlapping ancestor & foreign module reject.
    with prefetch_slices(shell.layers[1].experts, loader, ids) as take_fb:
        assert next(iter(take_fb()))[0]["gate_up"] is shell.layers[1].experts.gate_up
    for bad, pattern in (
        (shell.layers[0], "overlaps with an offload_slices entry"),
        (_MoeExperts(6, 32, 32, dtype=torch.float32), "does not belong to this ModelLoader's model"),
    ):
        with pytest.raises(ValueError, match=pattern), prefetch_slices(bad, loader, ids):
            pass
    loader.close()
    with pytest.raises(RuntimeError, match="closed"), prefetch_slices(shell.layers[0].experts, loader, ids):
        pass


def test_prefetch_slices_offloaded_meta_decode_wave_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offloaded `device='meta'` covers non-blocking decode, wave deferral, early break, and cleanup."""
    torch.manual_seed(3801)
    ref = _HybridMoeModel(n_layers=2, num_experts=6, hidden=32, inter=32, vocab=8, dtype=torch.float32)
    ckpt = tmp_path / "prefetch_meta.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, host = make_fake_host()
    meta_ids = torch.empty((2,), dtype=torch.int32, device="meta")

    with torch.device("meta"):
        ms = _HybridMoeModel(n_layers=2, num_experts=6, hidden=32, inter=32, vocab=8, dtype=torch.float32)
    with ModelLoader(
        ms, idx, store=host, device="meta", offload_slices=[layer.experts for layer in ms.layers], max_active_slices=2
    ) as m_ldr:
        m_ldr.load(max_vram_bytes=m_ldr.min_vram_bytes)
        sl = m_ldr._bound.slice_loaders[0]
        with monkeypatch.context() as mp:
            mp.setattr(sl, "get_views", lambda _span: (_ for _ in ()).throw(RuntimeError("view_boom")))
            with pytest.raises(RuntimeError, match="view_boom"), prefetch_slices(ms.layers[0].experts, m_ldr, meta_ids):
                pass
        assert not sl.has_active_stream
        with prefetch_slices(ms.layers[0].experts, m_ldr, meta_ids) as take_dec:
            assert len(list(take_dec())) == 1
        with prefetch_slices(ms.layers[0].experts, m_ldr, torch.empty((0,), dtype=torch.int32, device="meta")) as t0:
            assert len(list(t0())) == 1
        with prefetch_slices(ms.layers[0].experts, m_ldr, meta_ids):
            pass
        with pytest.raises(KeyError, match="boom"), prefetch_slices(ms.layers[0].experts, m_ldr, meta_ids):
            raise KeyError("boom")
        wave_meta_ids = torch.empty((4,), dtype=torch.int32, device="meta")
        with prefetch_slices(ms.layers[0].experts, m_ldr, wave_meta_ids) as take_waves:
            assert len(list(take_waves())) == 3
        with prefetch_slices(ms.layers[0].experts, m_ldr, wave_meta_ids) as take_early:
            assert next(iter(take_early()))[3] is False
        with prefetch_slices(ms.layers[0].experts, m_ldr, meta_ids) as take_after:
            assert len(list(take_after())) == 1


def _build_gpu_prefetch_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str,
    mode: str,
    n_layers: int,
    seed: int,
    resident_slices: tuple[int, ...] = (),
) -> tuple[_HybridMoeModel, _HybridMoeModel, ModelLoader]:
    device = torch.device("cuda:0")
    torch.manual_seed(seed)
    ref = _HybridMoeModel(n_layers=n_layers, num_experts=8, hidden=64, inter=64, vocab=8, dtype=torch.bfloat16)
    ckpt = tmp_path / f"{name}_{mode}.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=32 << 20, max_pageable_bytes=0)
    if mode == "single_stream":
        monkeypatch.setattr(GpuRuntime, "backend", property(lambda _self: "hip"))
    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=n_layers, num_experts=8, hidden=64, inter=64, vocab=8, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device=device,
        offload_slices=[layer.experts for layer in shell.layers],
        max_active_slices=4,
        resident_slices=resident_slices,
    )
    return ref.to(device), shell, loader


@GPU
@pytest.mark.parametrize("mode", ["copy_stream", "single_stream"])
def test_gpu_prefetch_slices_cuda_graph_both_backends_and_waves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Live GPU `prefetch_slices` matches reference across CUDA copy_stream & HIP single-stream graphs/waves."""
    device = torch.device("cuda:0")
    ref_gpu, shell, loader = _build_gpu_prefetch_fixture(
        tmp_path, monkeypatch, name="gpu_prefetch_slices", mode=mode, n_layers=2, seed=381, resident_slices=(0, 1)
    )
    with loader:
        x_dec = torch.randn((1, 64), dtype=torch.bfloat16, device=device) * 0.1
        x_pre = torch.randn((3, 64), dtype=torch.bfloat16, device=device) * 0.1
        w_attn = torch.randn((64, 64), dtype=torch.bfloat16, device=device) * 0.05
        w_dec = torch.full((1, 4), 0.25, dtype=torch.bfloat16, device=device)
        w_pre = torch.full((3, 2), 0.5, dtype=torch.bfloat16, device=device)
        ids_a = torch.tensor([[0, 1, 4, 6]], dtype=torch.int32, device=device)
        ids_b = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=device)
        ids_pre = torch.tensor([[0, 4], [1, 5], [2, 7]], dtype=torch.int32, device=device)

        def _two_layer_step(model: _HybridMoeModel, active_loader: ModelLoader | None) -> torch.Tensor:
            h = _run_prefetched_moe(x_dec, model.layers[0].experts, active_loader, ids_a, w_dec, intervening_w=w_attn)
            return _run_prefetched_moe(h, model.layers[1].experts, active_loader, ids_b, w_dec, intervening_w=w_attn)

        sl = loader._bound.slice_loaders[0]
        loader.load(max_vram_bytes=sl.min_vram_bytes + 4 * sl.layout.record_stride_bytes)
        out_buf, out_pre = torch.empty_like(x_dec), torch.empty_like(x_pre)

        with torch.inference_mode():
            ref_pre = _run_prefetched_moe(x_pre, ref_gpu.layers[0].experts, None, ids_pre, w_pre, intervening_w=w_attn)
            torch.testing.assert_close(
                _two_layer_step(shell, loader), _two_layer_step(ref_gpu, None), rtol=2e-2, atol=2e-2
            )
            # Capture two prefetched MoE layers (and a prefetched wave pass) into CUDA Graphs.
            torch.cuda.synchronize(device)
            graph, graph_pre = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out_buf.copy_(_two_layer_step(shell, loader))
            with torch.cuda.graph(graph_pre):
                out_pre.copy_(
                    _run_prefetched_moe(x_pre, shell.layers[0].experts, loader, ids_pre, w_pre, intervening_w=w_attn)
                )
            for step_a, step_b in (
                ([[0, 1, 4, 6]], [[0, 2, 5, 7]]),
                ([[0, 1, 0, 1]], [[1, 0, 1, 0]]),
                ([[3, 5, 6, 7]], [[2, 4, 6, 7]]),
            ):
                ids_a.copy_(torch.tensor(step_a, dtype=torch.int32, device=device))
                ids_b.copy_(torch.tensor(step_b, dtype=torch.int32, device=device))
                graph.replay()
                torch.cuda.synchronize(device)
                expected = _two_layer_step(ref_gpu, None)
                torch.testing.assert_close(out_buf, expected, rtol=2e-2, atol=2e-2)

            graph_pre.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_pre, ref_pre, rtol=2e-2, atol=2e-2)
            del graph, graph_pre
            torch.testing.assert_close(
                _run_prefetched_moe(x_pre, shell.layers[0].experts, loader, ids_pre, w_pre, intervening_w=w_attn),
                ref_pre, rtol=2e-2, atol=2e-2,
            )
            with prefetch_slices(shell.layers[0].experts, loader, ids_pre) as take_early_wave:
                assert next(iter(take_early_wave()))[3] is False
            torch.testing.assert_close(_two_layer_step(shell, loader), expected, rtol=2e-2, atol=2e-2)


@GPU
@pytest.mark.parametrize("mode", ["copy_stream", "single_stream"])
def test_gpu_prefetch_slices_error_recovery_streams_and_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Live GPU `prefetch_slices` recovers cleanly on unconsumed, exception, stream-mismatch, and oversized."""
    device = torch.device("cuda:0")
    ref_gpu, shell, loader = _build_gpu_prefetch_fixture(
        tmp_path, monkeypatch, name="gpu_prefetch_err", mode=mode, n_layers=1, seed=382
    )
    with loader:
        x = torch.randn((1, 64), dtype=torch.bfloat16, device=device) * 0.1
        w = torch.full((1, 4), 0.25, dtype=torch.bfloat16, device=device)
        ids = torch.tensor([[2, 3, 5, 7]], dtype=torch.int32, device=device)
        sl = loader._bound.slice_loaders[0]
        loader.load(max_vram_bytes=sl.min_vram_bytes + 2 * sl.layout.record_stride_bytes)
        other_stream = torch.cuda.Stream(device=device)

        with torch.inference_mode():
            ref_out = _run_prefetched_moe(x, ref_gpu.layers[0].experts, None, ids, w)
            # Unconsumed exit (with promotion!) must still populate promoted slots coherently.
            with prefetch_slices(shell.layers[0].experts, loader, ids, promote=True):
                pass
            torch.testing.assert_close(
                _run_prefetched_moe(x, shell.layers[0].experts, loader, ids, w), ref_out, rtol=2e-2, atol=2e-2
            )
            # Exception before take_slices(), exception inside another stream, and wrong-stream take_slices().
            with pytest.raises(RuntimeError, match="layer_boom"), prefetch_slices(shell.layers[0].experts, loader, ids):
                raise RuntimeError("layer_boom")
            with pytest.raises(RuntimeError, match="stream_boom"):
                with prefetch_slices(shell.layers[0].experts, loader, ids), torch.cuda.stream(other_stream):
                    raise RuntimeError("stream_boom")
            empty_ids = torch.empty((0,), dtype=torch.int32, device=device)
            wave_ids = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32, device=device)
            with prefetch_slices(shell.layers[0].experts, loader, empty_ids) as take_empty:
                assert len(list(take_empty())) == 1
            for bad_ids in (ids, empty_ids, wave_ids):
                with pytest.raises(RuntimeError, match="same CUDA/HIP stream"):
                    with (
                        prefetch_slices(shell.layers[0].experts, loader, bad_ids) as take_wrong,
                        torch.cuda.stream(other_stream),
                    ):
                        take_wrong()
            # Early setup failure (e.g. capture probe) must release active stream scope cleanly.
            import piper_loader._slices as slices_mod

            with monkeypatch.context() as mp:
                mp.setattr(
                    slices_mod,
                    "is_current_stream_capturing",
                    lambda _rt, _dev: (_ for _ in ()).throw(RuntimeError("probe_boom")),
                )
                with pytest.raises(RuntimeError, match="probe_boom"), prefetch_slices(
                    shell.layers[0].experts, loader, ids
                ):
                    pass
            assert not sl.has_active_stream

            # Alternating eager streams s_a / s_b serialize cleanly on the single HostMailbox.
            s_a, s_b = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
            outputs: list[torch.Tensor] = []
            for step in range(6):
                with torch.cuda.stream(s_a if step % 2 == 0 else s_b):
                    run_fn = _run_prefetched_moe if step % 2 == 0 else _run_slice_moe
                    outputs.append(run_fn(x, shell.layers[0].experts, loader, ids, w))
            torch.cuda.synchronize(device)
            for got in outputs:
                torch.testing.assert_close(got, ref_out, rtol=2e-2, atol=2e-2)

            # Single-stream oversized (max_misses > mailbox.max_entries) defers cleanly to blocking stage_slices
            # and preserves SlotDirectory <-> device_slabs coherence on unconsumed exit (both promote=True/False).
            if mode == "single_stream":
                assert sl._state is not None and sl._state.offload is not None
                monkeypatch.setattr(sl._state.offload.mailbox, "max_entries", 2)
                for promote_flag in (True, False):
                    with prefetch_slices(shell.layers[0].experts, loader, ids, promote=promote_flag):
                        pass
                    torch.testing.assert_close(
                        _run_prefetched_moe(x, shell.layers[0].experts, loader, ids, w, promote=promote_flag),
                        ref_out,
                        rtol=2e-2,
                        atol=2e-2,
                    )


def test_strided_initial_vram_slots_meta(tmp_path: Path) -> None:
    """Multi-layer SliceLoader strides initial VRAM slots evenly across layers."""
    torch.manual_seed(383)
    ref = _HybridMoeModel(n_layers=4, num_experts=8, hidden=32, inter=32, vocab=8, dtype=torch.float32)
    ckpt = tmp_path / "strided_vram_meta.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, host = make_fake_host()

    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=4, num_experts=8, hidden=32, inter=32, vocab=8, dtype=torch.float32)
    with ModelLoader(
        shell, idx, store=host, device="meta",
        offload_slices=[layer.experts for layer in shell.layers], max_active_slices=4,
    ) as loader:
        sl = loader._bound.slice_loaders[0]
        for expected_total, expected_per_layer in (
            (8, [2, 2, 2, 2]),
            (2, [0, 1, 0, 1]),
            (6, [1, 2, 1, 2]),
        ):
            budget = loader.min_vram_bytes + sl.compute_vram_bytes((expected_total,)) - sl.min_vram_bytes
            loader.load(max_vram_bytes=budget)
            assert sl._state is not None
            resident = sl._state.initial_resident_slices
            assert len(resident) == expected_total
            per_layer = [
                sum(1 for s in resident if layer_idx * 8 <= s < (layer_idx + 1) * 8)
                for layer_idx in range(4)
            ]
            assert per_layer == expected_per_layer
            assert len(sl.collect_offloaded_entry_groups()) == 32 - expected_total


def _assert_wave0_meta_abort_paths(
    experts: nn.Module, loader: ModelLoader, wave_ids: torch.Tensor, events: list[str]
) -> None:
    events.clear()
    with prefetch_slices(experts, loader, wave_ids):
        assert events == ["stage:async=True"]
    assert events == ["stage:async=True", "complete"]

    events.clear()
    with pytest.raises(RuntimeError, match="attn_boom"), prefetch_slices(experts, loader, wave_ids):
        raise RuntimeError("attn_boom")
    assert events == ["stage:async=True", "complete"]

    events.clear()
    with prefetch_slices(experts, loader, wave_ids) as take_early:
        assert next(iter(take_early()))[3] is False
    assert events == ["stage:async=True", "complete"]

    # Calling `take_slices()` and exiting/raising BEFORE iterating `next(it)` must still
    # complete the non-blocking HostMailbox doorbell deterministically (never leak!).
    events.clear()
    with prefetch_slices(experts, loader, wave_ids) as take_uniterated:
        _ = take_uniterated()
    assert events == ["stage:async=True", "complete"]

    events.clear()
    with pytest.raises(RuntimeError, match="pre_iter_boom"), prefetch_slices(
        experts, loader, wave_ids
    ) as take_uniterated_err:
        _ = take_uniterated_err()
        raise RuntimeError("pre_iter_boom")
    assert events == ["stage:async=True", "complete"]


def test_prefetch_slices_wave0_meta_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-0 prefetch on `device='meta'` submits early and completes on all exit paths."""
    torch.manual_seed(3831)
    ref = _HybridMoeModel(n_layers=2, num_experts=8, hidden=32, inter=32, vocab=8, dtype=torch.float32)
    ckpt = tmp_path / "wave0_meta.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, host = make_fake_host()

    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=2, num_experts=8, hidden=32, inter=32, vocab=8, dtype=torch.float32)
    with ModelLoader(
        shell, idx, store=host, device="meta",
        offload_slices=[layer.experts for layer in shell.layers], max_active_slices=4,
    ) as loader:
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        sl = loader._bound.slice_loaders[0]
        assert sl._state is not None and sl._state.offload is not None
        runtime = sl._state.offload
        events: list[str] = []
        runtime_cls = type(runtime)
        orig_stage = runtime_cls.stage_slices

        def _spy_stage(self_rt: object, *args: object, **kwargs: object) -> None:
            is_async = bool(kwargs.get("is_async", False))
            events.append(f"stage:async={is_async}")
            before = len(runtime.mailbox._in_flight)
            orig_stage(self_rt, *args, **kwargs)  # type: ignore[arg-type]
            if len(runtime.mailbox._in_flight) > before:
                ring, pending = runtime.mailbox._in_flight.pop()

                def _complete() -> None:
                    events.append("complete")
                    pending()

                runtime.mailbox._in_flight.append((ring, _complete))

        wave_ids = torch.empty((6,), dtype=torch.int32, device="meta")
        with monkeypatch.context() as mp:
            mp.setattr(runtime_cls, "stage_slices", _spy_stage)
            events.clear()
            with prefetch_slices(shell.layers[0].experts, loader, wave_ids) as take_waves:
                assert events == ["stage:async=True"]
                events.append("attn")
                assert len(list(take_waves())) == 3
            assert events == ["stage:async=True", "attn", "complete", "stage:async=False"]

            _assert_wave0_meta_abort_paths(shell.layers[0].experts, loader, wave_ids, events)

            events.clear()
            mp.setattr(runtime.mailbox, "max_entries", 2)
            with prefetch_slices(shell.layers[0].experts, loader, wave_ids) as take_big:
                assert events == []
                assert len(list(take_big())) == 3
            assert events == ["stage:async=False", "stage:async=False"]


def test_prefetch_slices_wave_max_misses_zero_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`max_misses == 0` on an offloaded SliceLoader skips Wave-0 staging and yields Pass 0 only."""
    _, host = make_fake_host()

    class _AsymMoe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e0 = _MoeExperts(4, 32, 32, dtype=torch.float32)
            self.e1 = _MoeExperts(12, 32, 32, dtype=torch.float32)

    asym_ref = _AsymMoe()
    asym_ckpt = tmp_path / "asym_max_misses_zero.safetensors"
    save_file({k: v.detach().clone() for k, v in asym_ref.state_dict().items()}, asym_ckpt)
    asym_idx = SafetensorsIndex.open(asym_ckpt)
    with torch.device("meta"):
        asym_shell = _AsymMoe()
    with ModelLoader(
        asym_shell, asym_idx, store=host, device="meta",
        offload_slices=(asym_shell.e0, asym_shell.e1),
        max_active_slices=4, resident_slices=(0, 1, 2, 3),
    ) as loader_res:
        loader_res.load(max_vram_bytes=loader_res.min_vram_bytes)
        sl_res = loader_res._bound.slice_loaders[0]
        assert sl_res._state is not None and sl_res._state.offload is not None
        staged: list[object] = []
        wave_ids = torch.empty((6,), dtype=torch.int32, device="meta")
        with monkeypatch.context() as mp:
            mp.setattr(type(sl_res._state.offload), "stage_slices", lambda *a, **k: staged.append((a, k)))
            with prefetch_slices(asym_shell.e0, loader_res, wave_ids) as take_res:
                passes = list(take_res())
                assert len(passes) == 1 and passes[0][3] is False
        assert staged == []


def _patch_fake_hip_env(monkeypatch: pytest.MonkeyPatch) -> list[torch.device]:
    """Patch PyTorch/runtime to emulate ROCm/HIP (`device.type=='cuda'`, `backend=='hip'`)."""
    import contextlib
    from types import SimpleNamespace

    from piper_loader import _slice_runtime

    monkeypatch.setattr(GpuRuntime, "backend", property(lambda _self: "hip"))
    stream_creates: list[torch.device] = []
    monkeypatch.setattr(
        _slice_runtime.WaveStreams,
        "create",
        classmethod(
            lambda cls, dev: stream_creates.append(dev)
            or SimpleNamespace(copy_stream=SimpleNamespace(synchronize=lambda: None))
        ),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda **_kw: SimpleNamespace(record=lambda _s: None, synchronize=lambda: None),
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _dev=None: SimpleNamespace(cuda_stream=1, synchronize=lambda: None),
    )
    return stream_creates


def _open_fake_cuda_offload_runtime(
    loader: ModelLoader[nn.Module],
) -> tuple[object, object]:
    """Open a `SliceOffloadRuntime` for `device='cuda:0'` using only constructor ops under `FakeTensorMode`."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from piper_loader import _slice_runtime

    sl = loader._bound.slice_loaders[0]
    assert sl._state is not None and sl._state.offload is not None
    meta_offload = sl._state.offload
    storage_ids = _slice_runtime.SliceStorageIds(
        sl._fixed_entry_ids, sl._payload_entry_ids, sl._slice_payload_bytes
    )
    with FakeTensorMode():
        runtime = _slice_runtime.open_offload_runtime(
            sl.store,
            torch.device("cuda:0"),
            sl._guard,
            sl.budget,
            storage_ids,
            meta_offload.tier_num_resident,
            (),
            meta_offload.directory,
            sl._state.device_slabs,
            sl._state.device_offsets,
        )
    # Keep wave_maps on `meta` so `stream_passes()` slicing never invokes CUDA ops on CPU-only torch builds.
    object.__setattr__(
        runtime,
        "wave_maps",
        (
            torch.empty((sl.budget.num_slices,), dtype=torch.int32, device="meta"),
            torch.empty((sl.budget.num_slices,), dtype=torch.int32, device="meta"),
        ),
    )
    return sl, runtime


def _patch_mock_cuda_wave_env(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[str], object, object, list[object]]:
    """Patch CUDA stream/event hooks to trace `WaveStreams` ordering without a live GPU."""
    import contextlib
    from collections.abc import Iterator
    from types import SimpleNamespace

    from piper_loader import _slice_runtime

    trace: list[str] = []
    active_stream = ["compute"]

    class _MockEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: object) -> None:
            trace.append(f"record:{self.name}@{getattr(stream, 'name', '?')}")

        def synchronize(self) -> None:
            pass

    class _MockStream:
        def __init__(self, name: str, handle: int) -> None:
            self.name = name
            self.cuda_stream = handle

        def wait_event(self, event: _MockEvent) -> None:
            trace.append(f"wait:{self.name}<-{event.name}")

        def synchronize(self) -> None:
            pass

    compute_stream = _MockStream("compute", 10)
    other_stream = _MockStream("other", 20)
    copy_stream = _MockStream("copy", 30)
    cur_stream_box: list[object] = [compute_stream]
    mock_wave_streams = SimpleNamespace(
        copy_stream=copy_stream,
        plan_ready=_MockEvent("plan_ready"),
        wave_ready=(_MockEvent("wave_ready0"), _MockEvent("wave_ready1")),
        wave_done=(_MockEvent("wave_done0"), _MockEvent("wave_done1")),
        copy_join=_MockEvent("copy_join"),
    )

    @contextlib.contextmanager
    def _track_stream(stream_obj: object) -> Iterator[None]:
        prev = active_stream[0]
        active_stream[0] = getattr(stream_obj, "name", "?")
        try:
            yield
        finally:
            active_stream[0] = prev

    monkeypatch.setattr(GpuRuntime, "backend", property(lambda _self: "cuda"))
    monkeypatch.setattr(_slice_runtime.WaveStreams, "create", classmethod(lambda cls, _dev: mock_wave_streams))
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda **_kw: _MockEvent("d2h"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: cur_stream_box[0])
    monkeypatch.setattr(torch.cuda, "stream", _track_stream)
    return trace, active_stream, compute_stream, other_stream, cur_stream_box


def test_hip_backend_never_allocates_wave_streams_and_stays_single_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ROCm/HIP (`device.type=='cuda'`, `backend=='hip'`) never allocates `WaveStreams`; CUDA does."""
    import contextlib
    from types import SimpleNamespace

    from piper_loader import _slice_runtime

    ref = _MoeExperts(8, 32, 32, dtype=torch.float32)
    ckpt = tmp_path / "hip_single_stream.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, host = make_fake_host()
    stream_creates = _patch_fake_hip_env(monkeypatch)

    with torch.device("meta"):
        shell = _MoeExperts(8, 32, 32, dtype=torch.float32)
    with ModelLoader(
        shell, idx, store=host, device="meta", offload_slices=(shell,), max_active_slices=4
    ) as loader:
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        sl, runtime = _open_fake_cuda_offload_runtime(loader)
        assert isinstance(runtime, _slice_runtime.SliceOffloadRuntime)
        assert stream_creates == [] and runtime.streams is None

        events: list[str] = []

        def _fake_stage(
            _self: object, _plan: object, start: int, end: int, dst: int, *, is_async: bool = False
        ) -> None:
            events.append(f"stage:{start}..{end}@dst={dst}:async={is_async}")
            if is_async:
                ring = runtime.mailbox._rings[len(runtime.mailbox._in_flight)]
                runtime.mailbox._in_flight.append(
                    (ring, lambda _s=start, _e=end: events.append(f"complete:{_s}..{_e}"))
                )

        with monkeypatch.context() as mp:
            mp.setattr(type(runtime), "stage_slices", _fake_stage)
            mp.setattr(type(runtime), "_record_control_d2h", lambda *a, **k: None)
            mp.setattr(type(runtime), "_resolve_num_waves", lambda _self, w, *, capturing: w.max_waves)
            mp.setattr(
                _slice_runtime,
                "cache_plan_waves_",
                lambda *a, **k: SimpleNamespace(num_ops=runtime.num_operations_gpu),
            )
            mp.setattr(_slice_runtime, "cache_build_wave_map_", lambda *a, **k: None)
            mp.setattr(
                runtime.mailbox,
                "_rings",
                (SimpleNamespace(stager=None, orphaned=False), SimpleNamespace(stager=None, orphaned=False)),
            )
            compute_stream = torch.cuda.current_stream()

            def _assert_compute_stream(stream_obj: object) -> contextlib.AbstractContextManager[None]:
                assert stream_obj is compute_stream, f"HIP must not switch to side stream: {stream_obj}"
                return contextlib.nullcontext()

            mp.setattr(torch.cuda, "stream", _assert_compute_stream)
            span = loader._bound.slices_by_module_id[id(shell)].span
            wave_ids = torch.empty((6,), dtype=torch.int32, device="meta")
            views = sl.get_views(span)  # type: ignore[attr-defined]
            passes = list(
                runtime.stream_passes(
                    span, views, wave_ids,
                    max_active=4, promote=True, decay=0.99, capturing=False,
                    compute_stream=compute_stream,
                )
            )
            assert len(passes) == 4
            assert events == [
                "stage:0..2@dst=0:async=True", "complete:0..2",
                "stage:2..4@dst=2:async=True", "complete:2..4",
                "stage:4..6@dst=0:async=True", "complete:4..6",
            ]

            events.clear()
            for pass_index, _ in enumerate(
                runtime.stream_passes(
                    span, views, wave_ids,
                    max_active=4, promote=True, decay=0.99, capturing=False,
                    compute_stream=compute_stream,
                )
            ):
                if pass_index == 1:
                    break
            assert events == [
                "stage:0..2@dst=0:async=True", "complete:0..2",
                "stage:2..4@dst=2:async=True", "complete:2..4",
            ]

        # Negative control: NVIDIA CUDA (`backend == "cuda"`) DOES allocate WaveStreams.
        monkeypatch.setattr(GpuRuntime, "backend", property(lambda _self: "cuda"))
        _, cuda_runtime = _open_fake_cuda_offload_runtime(loader)
        assert isinstance(cuda_runtime, _slice_runtime.SliceOffloadRuntime)
        assert stream_creates == [torch.device("cuda:0")] and cuda_runtime.streams is not None


def test_slice_runtime_wave0_error_drains_on_copy_stream_and_rejects_stream_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NVIDIA `WaveStreams` drains `_start_wave0` errors on `copy_stream` and rejects stream switches."""
    from types import SimpleNamespace

    from piper_loader import _slice_runtime

    ref = _MoeExperts(8, 32, 32, dtype=torch.float32)
    ckpt = tmp_path / "cuda_wave_err.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    _, host = make_fake_host()
    trace, active_stream, compute_stream, other_stream, cur_stream_box = _patch_mock_cuda_wave_env(monkeypatch)

    with torch.device("meta"):
        shell = _MoeExperts(8, 32, 32, dtype=torch.float32)
    with ModelLoader(
        shell, idx, store=host, device="meta", offload_slices=(shell,), max_active_slices=4
    ) as loader:
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        sl, runtime = _open_fake_cuda_offload_runtime(loader)
        assert isinstance(runtime, _slice_runtime.SliceOffloadRuntime)
        span = loader._bound.slices_by_module_id[id(shell)].span
        views = sl.get_views(span)  # type: ignore[attr-defined]
        wave_ids = torch.empty((6,), dtype=torch.int32, device="meta")

        def _fake_stage(
            _self: object, _plan: object, start: int, end: int, dst: int, *, is_async: bool = False
        ) -> None:
            if is_async:
                ring = runtime.mailbox._rings[len(runtime.mailbox._in_flight)]
                runtime.mailbox._in_flight.append(
                    (ring, lambda _s=start, _e=end: trace.append(f"complete:{_s}..{_e}@{active_stream[0]}"))
                )

        with monkeypatch.context() as mp:
            mp.setattr(type(runtime), "stage_slices", _fake_stage)
            mp.setattr(type(runtime), "_record_control_d2h", lambda *a, **k: None)
            mp.setattr(type(runtime), "_resolve_num_waves", lambda _self, w, *, capturing: w.max_waves)
            mp.setattr(
                _slice_runtime,
                "cache_plan_waves_",
                lambda *a, **k: SimpleNamespace(num_ops=runtime.num_operations_gpu),
            )
            mp.setattr(_slice_runtime, "cache_build_wave_map_", lambda *a, **k: None)
            mp.setattr(
                runtime.mailbox,
                "_rings",
                (SimpleNamespace(stager=None, orphaned=False), SimpleNamespace(stager=None, orphaned=False)),
            )

            # 1. Error in `_start_wave0` after pushing pending async work drains on `copy_stream` before `copy_join`.
            with monkeypatch.context() as mp_err:
                mp_err.setattr(
                    type(runtime),
                    "_finish_wave_into",
                    lambda *a, **k: (_ for _ in ()).throw(RuntimeError("wave0 boom")),
                )
                with pytest.raises(RuntimeError, match="wave0 boom"):
                    list(
                        runtime.stream_passes(
                            span, views, wave_ids,
                            max_active=4, promote=True, decay=0.99, capturing=False,
                            compute_stream=compute_stream,  # type: ignore[arg-type]
                        )
                    )
            assert not runtime.mailbox.has_pending and "complete:0..2@copy" in trace
            assert trace.index("complete:0..2@copy") < trace.index("record:copy_join@copy")
            assert trace.index("record:copy_join@copy") < trace.index("wait:compute<-copy_join")

            # 2. Switching current CUDA stream between Pass 0 and Wave 0 fails closed and joins `copy_stream`.
            trace.clear()
            gen = runtime.stream_passes(
                span, views, wave_ids,
                max_active=4, promote=True, decay=0.99, capturing=False,
                compute_stream=compute_stream,  # type: ignore[arg-type]
            )
            assert next(gen)[3] is False
            cur_stream_box[0] = other_stream
            with pytest.raises(RuntimeError, match="same CUDA/HIP stream"):
                next(gen)
            assert not runtime.mailbox.has_pending
            assert "record:copy_join@copy" in trace and "wait:compute<-copy_join" in trace



def _verify_gpu_wave_pipeline_interrupts(
    ref_gpu: _HybridMoeModel,
    shell: _HybridMoeModel,
    loader: ModelLoader,
    x: torch.Tensor,
    all_ids: torch.Tensor,
) -> None:
    """Verify mid-wave early break, mid-wave exception, and partial-miss 0-op Wave-1 drain."""
    sl = loader._bound.slice_loaders[0]
    assert sl._state is not None and sl._state.offload is not None
    mb = sl._state.offload.mailbox
    for pass_index, (views, _, slot_map, is_wave) in enumerate(
        stream_slices(shell.layers[0].experts, loader, all_ids)
    ):
        if is_wave:
            assert pass_index == 1 and slot_map is not None
            _ = next(iter(views.values())).index_select(0, slot_map.clamp(min=0))
            break
    assert mb.num_free_rings == mb.num_rings
    with pytest.raises(RuntimeError, match="mid_wave_boom"):
        for _, _, _, is_wave in stream_slices(shell.layers[0].experts, loader, all_ids):
            if is_wave:
                raise RuntimeError("mid_wave_boom")
    assert mb.num_free_rings == mb.num_rings
    partial_ids = torch.tensor([[0, 1], [0, 2], [1, 2]], dtype=torch.int32, device=x.device)
    w_partial = torch.full((3, 2), 0.5, dtype=torch.bfloat16, device=x.device)
    ref_partial = _run_slice_moe(x[:3], ref_gpu.layers[0].experts, None, partial_ids, w_partial)
    torch.testing.assert_close(
        _run_slice_moe(x[:3], shell.layers[0].experts, loader, partial_ids, w_partial),
        ref_partial, rtol=2e-2, atol=2e-2,
    )
    assert mb.num_free_rings == mb.num_rings


def _verify_gpu_wave_graph_and_edge_cases(
    ref_gpu: _HybridMoeModel,
    shell: _HybridMoeModel,
    loader: ModelLoader,
    x: torch.Tensor,
    all_ids: torch.Tensor,
    expected: torch.Tensor,
    forward_fn: Callable[[_HybridMoeModel, ModelLoader | None], torch.Tensor],
    *,
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = x.device
    torch.cuda.synchronize(device)
    out_graph, graph = torch.empty_like(x), torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph.copy_(forward_fn(shell, loader))
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_graph, expected, rtol=2e-2, atol=2e-2)
    del graph

    with prefetch_slices(shell.layers[0].experts, loader, all_ids):
        pass
    with pytest.raises(RuntimeError, match="wave_boom"), prefetch_slices(
        shell.layers[0].experts, loader, all_ids
    ):
        raise RuntimeError("wave_boom")
    with prefetch_slices(shell.layers[0].experts, loader, all_ids) as take_early:
        assert next(iter(take_early()))[3] is False
    _verify_gpu_wave_pipeline_interrupts(ref_gpu, shell, loader, x, all_ids)
    # Calling `take_slices()` and exiting/raising BEFORE iterating must join `copy_stream` /
    # complete `HostMailbox` cleanly so subsequent eager + CUDA Graph passes stay healthy.
    with prefetch_slices(shell.layers[0].experts, loader, all_ids) as take_uniterated:
        _ = take_uniterated()
    with pytest.raises(RuntimeError, match="uniterated_boom"), prefetch_slices(
        shell.layers[0].experts, loader, all_ids
    ) as take_uniterated_err:
        _ = take_uniterated_err()
        raise RuntimeError("uniterated_boom")
    other_stream = torch.cuda.Stream(device=device)
    with pytest.raises(RuntimeError, match="same CUDA/HIP stream"), prefetch_slices(
        shell.layers[0].experts, loader, all_ids
    ) as take_wrong_stream:
        with torch.cuda.stream(other_stream):
            take_wrong_stream()
    # All-resident wave (ids.numel()=6 > max_active=4, all pointing at resident slices 0 & 1):
    all_res_ids = torch.tensor([[0, 1], [0, 1], [0, 1]], dtype=torch.int32, device=device)
    w_res = torch.full((3, 2), 0.5, dtype=torch.bfloat16, device=device)
    ref_res = _run_prefetched_moe(x[:3], ref_gpu.layers[0].experts, None, all_res_ids, w_res)
    torch.testing.assert_close(
        _run_prefetched_moe(x[:3], shell.layers[0].experts, loader, all_res_ids, w_res),
        ref_res, rtol=2e-2, atol=2e-2,
    )
    if mode == "single_stream":
        sl = loader._bound.slice_loaders[0]
        assert sl._state is not None and sl._state.offload is not None
        with monkeypatch.context() as mp:
            mp.setattr(sl._state.offload.mailbox, "max_entries", 1)
            torch.testing.assert_close(forward_fn(shell, loader), expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(forward_fn(shell, loader), expected, rtol=2e-2, atol=2e-2)


@GPU
@pytest.mark.parametrize("mode", ["copy_stream", "single_stream"])
def test_gpu_strided_all_expert_waves_and_wave0_prefetch_both_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """All-experts-every-step (Magi-2 regime): strided VRAM + RAM/Disk tiers and Wave-0 prefetch."""
    device = torch.device("cuda:0")
    torch.manual_seed(384)
    n_layers, num_experts, hidden, inter = 4, 8, 64, 64
    ref = _HybridMoeModel(
        n_layers=n_layers, num_experts=num_experts, hidden=hidden, inter=inter, vocab=8, dtype=torch.bfloat16
    )
    ckpt = tmp_path / f"strided_gpu_{mode}.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    if mode == "single_stream":
        monkeypatch.setattr(GpuRuntime, "backend", property(lambda _self: "hip"))

    with torch.device("meta"):
        probe_shell = _HybridMoeModel(
            n_layers=n_layers, num_experts=num_experts, hidden=hidden, inter=inter, vocab=8, dtype=torch.bfloat16
        )
    slice_bytes = 24 * 1024
    # 32 slices = 8 VRAM (2/layer) + 8 Pinned (2/layer) + 8 Pageable (2/layer) + 8 Disk (2/layer).
    host = HostStore(
        GpuRuntime.create_auto(),
        max_pinned_bytes=8 * slice_bytes,
        max_pageable_bytes=8 * slice_bytes,
        chunk_bytes=8 * slice_bytes,
    )
    ref_gpu = ref.to(device)
    with ModelLoader(
        probe_shell, idx, store=host, device=device,
        offload_slices=[layer.experts for layer in probe_shell.layers], max_active_slices=4,
    ) as loader:
        sl = loader._bound.slice_loaders[0]
        assert sl.layout.record_stride_bytes == slice_bytes
        loader.load(max_vram_bytes=loader.min_vram_bytes + sl.compute_vram_bytes((8,)) - sl.min_vram_bytes)

        assert sl._state is not None and sl._state.offload is not None
        resident = sl._state.initial_resident_slices
        per_layer_vram = [
            sum(1 for s in resident if layer_idx * num_experts <= s < (layer_idx + 1) * num_experts)
            for layer_idx in range(n_layers)
        ]
        assert per_layer_vram == [2, 2, 2, 2]

        x = torch.randn((4, hidden), dtype=torch.bfloat16, device=device) * 0.1
        w_attn = torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device) * 0.05
        all_ids = torch.arange(num_experts, dtype=torch.int32, device=device).reshape(4, 2)
        weights = torch.full((4, 2), 0.5, dtype=torch.bfloat16, device=device)

        def _forward(model: _HybridMoeModel, active_loader: ModelLoader | None) -> torch.Tensor:
            h = x
            for layer in model.layers:
                h = _run_prefetched_moe(h, layer.experts, active_loader, all_ids, weights, intervening_w=w_attn)
            return h

        with torch.inference_mode():
            expected = _forward(ref_gpu, None)
            torch.testing.assert_close(_forward(probe_shell, loader), expected, rtol=2e-2, atol=2e-2)
            assert host.stats.num_pinned_entries == 8 and host.stats.num_pageable_entries == 8

            for _ in range(3):
                before, per_layer_deltas, h = host.stats, [], x
                for layer in probe_shell.layers:
                    lb = host.stats
                    h = _run_prefetched_moe(h, layer.experts, loader, all_ids, weights, intervening_w=w_attn)
                    torch.cuda.synchronize(device)
                    la = host.stats
                    per_layer_deltas.append((
                        la.pinned_hits - lb.pinned_hits,
                        la.pageable_hits - lb.pageable_hits,
                        la.disk_reads - lb.disk_reads,
                    ))
                torch.testing.assert_close(h, expected, rtol=2e-2, atol=2e-2)
                after = host.stats
                assert after.promotions == before.promotions and after.demotions == before.demotions
                assert per_layer_deltas == [(2, 2, 2)] * n_layers

            _verify_gpu_wave_graph_and_edge_cases(
                ref_gpu, probe_shell, loader, x, all_ids, expected, _forward, mode=mode, monkeypatch=monkeypatch
            )


@GPU
def test_gpu_prefetch_slices_odd_scratch_wave0_copy_stream(tmp_path: Path) -> None:
    """Odd `max_active_slices=3` exercises single-buffered Wave-0 copy_stream prefetch & cleanup."""
    device = torch.device("cuda:0")
    torch.manual_seed(385)
    ref = _HybridMoeModel(n_layers=1, num_experts=8, hidden=64, inter=64, vocab=8, dtype=torch.bfloat16)
    ckpt = tmp_path / "odd_wave0.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=32 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=1, num_experts=8, hidden=64, inter=64, vocab=8, dtype=torch.bfloat16)
    ref_gpu = ref.to(device)
    with ModelLoader(
        shell, idx, store=host, device=device, offload_slices=(shell.layers[0].experts,), max_active_slices=3
    ) as loader:
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        x = torch.randn((4, 64), dtype=torch.bfloat16, device=device) * 0.1
        w_attn = torch.randn((64, 64), dtype=torch.bfloat16, device=device) * 0.05
        ids = torch.arange(8, dtype=torch.int32, device=device).reshape(4, 2)
        weights = torch.full((4, 2), 0.5, dtype=torch.bfloat16, device=device)
        with torch.inference_mode():
            expected = _run_prefetched_moe(x, ref_gpu.layers[0].experts, None, ids, weights, intervening_w=w_attn)
            torch.testing.assert_close(
                _run_prefetched_moe(x, shell.layers[0].experts, loader, ids, weights, intervening_w=w_attn),
                expected, rtol=2e-2, atol=2e-2,
            )
            with prefetch_slices(shell.layers[0].experts, loader, ids):
                pass
            with prefetch_slices(shell.layers[0].experts, loader, ids) as take_early:
                assert next(iter(take_early()))[3] is False
            torch.testing.assert_close(
                _run_prefetched_moe(x, shell.layers[0].experts, loader, ids, weights, intervening_w=w_attn),
                expected, rtol=2e-2, atol=2e-2,
            )


def test_slice_loader_view_cache_small_slice_mailbox_scaling_and_unload_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """O(1) view cache, >256 mailbox scaling, and safe unload retention."""
    import piper_loader._slices as slices_mod

    _, host = make_fake_host(max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    # 1. [P1].5: All-VRAM multi-layer SliceLoader caches views_by_span at load() time (0 build_weight_views calls).
    ref = _HybridMoeModel(n_layers=2, num_experts=4, hidden=16, inter=16, vocab=8, dtype=torch.float32)
    sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    with torch.device("meta"):
        shell = _HybridMoeModel(n_layers=2, num_experts=4, hidden=16, inter=16, vocab=8, dtype=torch.float32)
    with ModelLoader(
        shell, sd, store=host, device="cpu", offload_slices=[layer.experts for layer in shell.layers]
    ) as loader:
        loader.load()
        sl = loader._bound.slice_loaders[0]
        span0 = loader._bound.slices_by_module_id[id(shell.layers[0].experts)].span
        span1 = loader._bound.slices_by_module_id[id(shell.layers[1].experts)].span
        calls = 0
        orig_build = slices_mod.build_weight_views

        def _spy_build(*args: object, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            return orig_build(*args, **kwargs)  # type: ignore[arg-type]

        with monkeypatch.context() as mp:
            mp.setattr(slices_mod, "build_weight_views", _spy_build)
            v0a = sl.get_views(span0)
            v0b = sl.get_views(span0)
            v1a = sl.get_views(span1)
        assert calls == 0 and v0a is v0b and v0a is not v1a

        # 2. [P0].3: SliceLoader.unload() keeps self._state if stream sync fails.
        with monkeypatch.context() as mp:
            mp.setattr(
                sl,
                "_synchronize_cuda_streams",
                lambda _st: (_ for _ in ()).throw(RuntimeError("injected slice sync fail")),
            )
            with pytest.raises(RuntimeError, match="injected slice sync fail"):
                sl.unload()
            assert sl._state is not None
        sl.unload()
        assert sl._state is None

    # 3. Small-slice models with max_active > 256 scale MailboxHandle.max_entries above 256.
    with torch.device("meta"):
        big_moe = nn.Module()
        big_moe.register_parameter("w", nn.Parameter(torch.empty((2048, 32, 16), dtype=torch.float32)))
    with ModelLoader(
        big_moe,
        {"w": torch.zeros((2048, 32, 16), dtype=torch.float32)},
        store=host,
        device="meta",
        offload_slices=(big_moe,),
        max_active_slices=512,
    ) as big_loader:
        big_loader.load(max_vram_bytes=big_loader.min_vram_bytes)
        sl_big = big_loader._bound.slice_loaders[0]
        assert sl_big._state is not None and sl_big._state.offload is not None
        assert sl_big._state.offload.mailbox.max_entries == 512
