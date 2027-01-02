"""Core contract tests for `ModelLoader`, `stream_blocks()`, `use_block()`, ties, and RAII cleanup."""

from __future__ import annotations

import gc
import threading
import weakref
from pathlib import Path

import pytest
import torch
from torch import nn

from piper_loader import (
    Adapter,
    GpuRuntime,
    HostStore,
    ModelLoader,
    SafetensorsIndex,
    stream_blocks,
    use_block,
)
from tests._helpers import make_fake_host as _fake_host, save_file
from tests._model_loader_fixtures import (
    FeedForwardBlock as _FeedForwardBlock,
    HybridDit as _HybridDit,
    save_model_weights as _save_model_weights,
)


def test_nonstrict_binding_sizing_hybrid_budget_and_chained_stream(tmp_path: Path) -> None:
    torch.manual_seed(101)
    ref = _HybridDit(dim=16, n_double=3, n_single=3)
    # Include extra unrelated checkpoint keys (e.g. weights outside this model).
    idx = _save_model_weights(ref, tmp_path / "hybrid.safetensors", {"moe.experts.0.w": torch.randn(4, 4)})
    x = torch.randn(3, 16)
    expected = ref(x, loader=None)

    _, host = _fake_host()
    with torch.device("meta"):
        shell = _HybridDit(dim=16, n_double=3, n_single=3)
    # Restore non-weight runtime buffer (e.g. RoPE cache).
    shell.rope_scale = ref.rope_scale.clone()

    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(shell.double_blocks, shell.single_blocks),
    )

    # Exact byte math:
    # embed + head = 2 * (16*16*4) = 2048 B
    # each double block = 2 * (16*32*4) = 4096 B (x3 = 12288 B)
    # each single block = 2 * (16*16*4) = 2048 B (x3 = 6144 B)
    assert loader.full_vram_bytes == 2048 + 3 * 4096 + 3 * 2048
    # min_vram_bytes = resident (2048) + 2*4096 (double ping-pong) + 2*2048 (single ping-pong)
    assert loader.min_vram_bytes == 2048 + 2 * 4096 + 2 * 2048
    assert not loader.is_loaded and not loader.is_offloaded
    assert "rope_scale" not in loader.parameter_names
    assert "moe.experts.0.w" not in loader.parameter_names

    # Unloaded forward fails loudly instead of hitting meta tensors.
    with pytest.raises(RuntimeError, match="not loaded"):
        shell(x, loader=loader)

    # 1) Hybrid budget: pin 3 double blocks, stream remaining 3 single blocks.
    # K=3 needs: resident(2048) + 3*double(12288) + 2*single_slots(4096) = 18432 B.
    assert loader.load(max_vram_bytes=18432) is loader
    assert loader.is_loaded and loader.is_offloaded
    assert loader.num_resident_blocks == 3  # all 3 double_blocks pinned!
    assert loader.num_streamed_blocks == 3  # all 3 single_blocks streamed!
    assert shell.double_blocks[0].fc1.weight.device.type == "cpu"
    assert shell.single_blocks[0].fc1.weight.device.type == "meta"
    torch.testing.assert_close(shell(x, loader=loader), expected, rtol=1e-5, atol=1e-5)
    # Second pass runs from warmed pinned RAM -> cross-list + intra-list GPU prefetches hit!
    torch.testing.assert_close(shell(x, loader=loader), expected, rtol=1e-5, atol=1e-5)
    assert loader.block_stats.prefetches >= 3
    assert loader.block_stats.hits >= 3

    # 2) Shrink budget to min_vram_bytes -> streams all 6 blocks; embed & head stay resident!
    #    Strict cap rejects budgets below min_vram_bytes (including 0) without disturbing state.
    with pytest.raises(ValueError, match="below minimum required"):
        loader.load(max_vram_bytes=0)
    with pytest.raises(ValueError, match="below minimum required"):
        loader.load(max_vram_bytes=loader.min_vram_bytes - 1)
    assert loader.num_resident_blocks == 3
    embed_ptr = shell.embed.weight.data_ptr()
    assert loader.load(max_vram_bytes=loader.min_vram_bytes) is loader
    assert shell.embed.weight.data_ptr() == embed_ptr  # in-place resize keeps resident weights intact
    assert loader.num_resident_blocks == 0
    assert loader.num_streamed_blocks == 6
    assert loader.vram_bytes == loader.min_vram_bytes
    assert shell.embed.weight.device.type == "cpu"
    assert shell.head.weight.device.type == "cpu"
    assert shell.double_blocks[0].fc1.weight.device.type == "meta"
    torch.testing.assert_close(shell(x, loader=loader), expected, rtol=1e-5, atol=1e-5)

    # 3) Grow back to all-resident from pinned RAM with 0 additional disk reads!
    reads_before = host.stats.disk_reads
    assert loader.load(max_vram_bytes=None) is loader
    assert not loader.is_offloaded
    assert loader.num_resident_blocks == 6
    assert loader.num_streamed_blocks == 0
    assert host.stats.disk_reads == reads_before
    torch.testing.assert_close(shell(x, loader=loader), expected, rtol=1e-5, atol=1e-5)


def test_hybrid_partial_pinning_adapters_and_meta_slot_reset(tmp_path: Path) -> None:
    torch.manual_seed(202)

    class _FourBlockModel(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.embed = nn.Linear(dim, dim, bias=False)
            self.blocks = nn.ModuleList(
                [_FeedForwardBlock(dim, dim, opt_bias=True) for _ in range(4)]
            )
            self.requires_grad_(False)

        def forward(self, x: torch.Tensor, loader: ModelLoader | None = None) -> torch.Tensor:
            h = self.embed(x)
            for blk in stream_blocks(self.blocks, loader):
                h = h + blk(h)
            return h

    ref = _FourBlockModel(dim=16)
    save_file(
        {k: v for k, v in ref.state_dict().items() if v.device.type != "meta"},
        tmp_path / "four.safetensors",
    )
    idx = SafetensorsIndex.open(tmp_path / "four.safetensors")

    weights: dict[str, object] = {k: idx[k] for k in idx}
    for i in range(4):
        weights[f"blocks.{i}.extra_bias"] = None

    x = torch.randn(2, 16)
    base_out = ref(x)

    # Adapter modifies resident embed, pinned blocks.0, AND streamed blocks.3 (including meta extra_bias!).
    lora_a = torch.randn(4, 16) * 0.1
    lora_b = torch.randn(16, 4) * 0.1
    bias0 = torch.randn(16) * 0.2
    bias3 = torch.randn(16) * 0.3
    adapter = Adapter(
        {
            "embed.lora_A.weight": lora_a,
            "embed.lora_B.weight": lora_b,
            "blocks.0.fc1.lora_A.weight": lora_a,
            "blocks.0.fc1.lora_B.weight": lora_b,
            "blocks.0.extra_bias": bias0,
            "blocks.3.fc2.lora_A.weight": lora_a,
            "blocks.3.fc2.lora_B.weight": lora_b,
            "blocks.3.extra_bias": bias3,
        }
    )

    ref_lora = _FourBlockModel(dim=16)
    ref_lora.load_state_dict(ref.state_dict())
    ref_lora.embed.weight.addmm_(lora_b, lora_a)
    ref_lora.blocks[0].fc1.weight.addmm_(lora_b, lora_a)
    ref_lora.blocks[0].extra_bias = nn.Parameter(bias0.clone(), requires_grad=False)
    ref_lora.blocks[3].fc2.weight.addmm_(lora_b, lora_a)
    ref_lora.blocks[3].extra_bias = nn.Parameter(bias3.clone(), requires_grad=False)
    lora_out = ref_lora(x)

    _, host = _fake_host()
    shell = _FourBlockModel(dim=16)
    loader = ModelLoader(
        shell,
        weights,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_blocks=(shell.blocks,),
    )
    # embed = 1024B; each block = 2048B.
    # K=1 pinned + 2 ping-pong slots (for blocks 1..3) = 1024 + 2048 + 4096 = 7168 B.
    loader.load(max_vram_bytes=7168)
    assert loader.num_resident_blocks == 1
    assert loader.num_streamed_blocks == 3
    torch.testing.assert_close(shell(x, loader=loader), base_out, rtol=1e-5, atol=1e-5)

    # Apply adapter in hybrid mode -> updates resident embed, pinned blocks.0, and streamed blocks.3.
    # Also verify streaming meta materialization succeeds inside torch.inference_mode().
    loader.set_adapters([adapter], [1.0])
    with torch.inference_mode():
        torch.testing.assert_close(shell(x, loader=loader), lora_out, rtol=1e-5, atol=1e-5)

    # Grow budget while adapter is active -> newly pinned blocks keep merged adapter weights!
    loader.load(max_vram_bytes=None)
    assert not loader.is_offloaded
    torch.testing.assert_close(shell(x, loader=loader), lora_out, rtol=1e-5, atol=1e-5)

    # Shrink back to streaming and clear adapter -> streamed meta slot resets cleanly to meta!
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    loader.set_adapters([])
    torch.testing.assert_close(shell(x, loader=loader), base_out, rtol=1e-5, atol=1e-5)


class _TiedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8, bias=False)
        self.block = nn.Linear(8, 8, bias=False)
        self.lm_head = nn.Linear(8, 8, bias=False)
        self.lm_head.weight = self.embed.weight  # tied!
        self.requires_grad_(False)


def test_tied_weights_preserved_and_cross_boundary_ties_rejected(tmp_path: Path) -> None:
    torch.manual_seed(303)
    w_emb = torch.randn(8, 8)
    w_blk = torch.randn(8, 8)
    save_file({"embed.weight": w_emb, "block.weight": w_blk}, tmp_path / "tied.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "tied.safetensors")

    _, host = _fake_host()
    shell = _TiedModel()
    loader = ModelLoader(shell, idx, store=host, device="cpu", offload_blocks=(shell.block,))
    # Tied lm_head does not double-count VRAM sizing.
    assert loader.full_vram_bytes == w_emb.nbytes + w_blk.nbytes
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert shell.lm_head.weight is shell.embed.weight
    torch.testing.assert_close(shell.lm_head.weight.data, w_emb)
    with use_block(shell.block, loader):
        torch.testing.assert_close(shell.block.weight.data, w_blk)

    # Unload restores BOTH tied endpoints to meta and releases loaded weight tensor!
    weight_ref = weakref.ref(shell.embed.weight)
    loader.unload()
    gc.collect()
    assert weight_ref() is None
    assert shell.embed.weight.device.type == "meta"
    assert shell.lm_head.weight.device.type == "meta"

    # Re-loading serves BOTH weights from warm HostStore RAM with 0 disk reads!
    reads_before = host.stats.disk_reads
    loader.load(max_vram_bytes=None)
    assert host.stats.disk_reads == reads_before
    assert shell.lm_head.weight is shell.embed.weight

    # Splitting tied weights across offload boundary must fail loudly.
    bad_shell = _TiedModel()
    with pytest.raises(ValueError, match="Tied parameter/buffer"):
        ModelLoader(
            bad_shell, idx, store=host, device="cpu", offload_blocks=(bad_shell.lm_head,)
        )


def test_tied_state_dict_coalescing_and_alias_adapters() -> None:
    torch.manual_seed(304)
    _, host = _fake_host()
    ref_tied = _TiedModel()
    sd = ref_tied.state_dict()
    assert "embed.weight" in sd and "lm_head.weight" in sd
    w_emb = sd["embed.weight"]

    sd_shell = _TiedModel()
    sd_loader = ModelLoader(
        sd_shell, sd, store=host, device="cpu", offload_blocks=(sd_shell.block,)
    )
    assert sd_loader.full_vram_bytes == w_emb.nbytes + sd["block.weight"].nbytes
    sd_loader.load(max_vram_bytes=None)
    assert sd_shell.lm_head.weight is sd_shell.embed.weight

    delta = torch.ones_like(w_emb)
    sd_loader.set_adapters([Adapter({"embed.weight": delta})], [0.5])
    assert sd_shell.lm_head.weight is sd_shell.embed.weight
    torch.testing.assert_close(sd_shell.lm_head.weight.data, w_emb + 0.5 * delta)

    # Secondary tied alias (`lm_head.weight`) resolves under both strict & partial adapters.
    sd_loader.set_adapters([Adapter({"lm_head.weight": delta})], [0.75])
    assert sd_shell.lm_head.weight is sd_shell.embed.weight
    torch.testing.assert_close(sd_shell.embed.weight.data, w_emb + 0.75 * delta)

    sd_loader.set_adapters(
        [Adapter({"lm_head.weight": delta}, allow_partial_targets=True)],
        [{"lm_head": 0.25}],
    )
    assert sd_shell.lm_head.weight is sd_shell.embed.weight
    torch.testing.assert_close(sd_shell.embed.weight.data, w_emb + 0.25 * delta)
    sd_loader.set_adapters([])
    torch.testing.assert_close(sd_shell.embed.weight.data, w_emb)

    bad_sd_shell = _TiedModel()
    with pytest.raises(ValueError, match="cannot cross an offload boundary"):
        ModelLoader(
            bad_sd_shell, sd, store=host, device="cpu", offload_blocks=(bad_sd_shell.lm_head,)
        )

    conflict_sd = {
        "embed.weight": w_emb.clone(),
        "lm_head.weight": (w_emb + 1.0).clone(),
        "block.weight": sd["block.weight"].clone(),
    }
    conflict_shell = _TiedModel()
    with pytest.raises(ValueError, match="distinct weight sources"):
        ModelLoader(
            conflict_shell,
            conflict_sd,
            store=host,
            device="cpu",
            offload_blocks=(conflict_shell.block,),
        )


def test_stream_rejects_one_shot_next_iterator_and_prefetch_reserves_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(409)
    ref = _HybridDit(dim=16, n_double=2, n_single=2)
    idx = _save_model_weights(ref, tmp_path / "next_and_prefetch.safetensors")
    _, host = _fake_host()

    loader = ModelLoader(
        ref,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(ref.double_blocks, ref.single_blocks),
        num_block_buffers=1,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)

    # One-shot generator passed to `prefetch=` must be rejected loudly without consuming block 0.
    gen = (b for b in ref.single_blocks)
    with pytest.raises(TypeError, match="one-shot iterators"):
        list(stream_blocks(ref.double_blocks, loader, prefetch=gen))  # type: ignore[arg-type]
    assert list(gen) == list(ref.single_blocks)

    # Warm block 0 into HostStore pinned RAM (then evict its GPU slot with block 1) so
    # prefetching block 0 takes the inline GPU-slot staging path while GIL is released.
    with use_block(ref.double_blocks[0], loader):
        pass
    with use_block(ref.double_blocks[1], loader):
        pass
    hits_before = loader.block_stats.hits

    # While a prefetch transfer is in flight (GIL released), another thread MUST NOT treat
    # the staging slot as a cache hit or evict it, and unload() must reject as active.
    started, release = threading.Event(), threading.Event()
    orig_transfer = host._transfer_batch_to_gpu

    def blocking_transfer(*args, **kwargs):
        if kwargs.get("pinned_only"):
            started.set()
            assert release.wait(timeout=5.0)
        return orig_transfer(*args, **kwargs)

    monkeypatch.setattr(host, "_transfer_batch_to_gpu", blocking_transfer)
    prefetch_err: list[BaseException] = []

    def run_prefetch() -> None:
        try:
            with use_block(ref.embed, loader, prefetch=ref.double_blocks[0]):
                pass
        except BaseException as exc:  # pragma: no cover - asserted empty
            prefetch_err.append(exc)

    t = threading.Thread(target=run_prefetch)
    t.start()
    try:
        assert started.wait(timeout=5.0)
        for blocked in (ref.double_blocks[0], ref.double_blocks[1]):
            with pytest.raises(RuntimeError, match="No idle GPU streaming buffer"):
                with use_block(blocked, loader):
                    pass
        with pytest.raises(RuntimeError, match="while a streamed block is active"):
            loader.unload()
    finally:
        release.set()
        t.join(timeout=5.0)
        monkeypatch.undo()

    assert not prefetch_err
    with use_block(ref.double_blocks[0], loader):
        pass
    assert loader.block_stats.hits == hits_before + 1
    loader.unload()


def test_prefetch_reserves_buffer_before_gil_release_and_clears_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lock-free `_stage_buffer` marks `in_use=True; current_key=None` before DMA and recovers on error."""
    torch.manual_seed(410)
    ref = _HybridDit(dim=16, n_double=2, n_single=2)
    idx = _save_model_weights(ref, tmp_path / "atomic_claim.safetensors")
    _, host = _fake_host()

    loader = ModelLoader(
        ref,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(ref.double_blocks, ref.single_blocks),
        num_block_buffers=1,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    pool = loader._bound.blocks.stream_pool
    assert pool is not None

    with use_block(ref.double_blocks[0], loader):
        pass
    with use_block(ref.double_blocks[1], loader):
        pass
    # Simulate an error mid-DMA during prefetch: `in_use` is cleared and victim key is invalidated.
    orig_transfer = host._transfer_batch_to_gpu
    observed_during_dma: list[tuple[bool, object]] = []

    def failing_pinned_transfer(*args: object, **kwargs: object) -> object:
        if kwargs.get("pinned_only"):
            bufs = [b for group in pool._buffers_by_layout.values() for b in group]
            observed_during_dma.extend((b.in_use, b.current_key) for b in bufs if b.in_use)
            raise RuntimeError("injected dma failure")
        return orig_transfer(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(host, "_transfer_batch_to_gpu", failing_pinned_transfer)
    with pytest.raises(RuntimeError, match="injected dma failure"):
        with use_block(ref.embed, loader, prefetch=ref.double_blocks[0]):
            pass
    monkeypatch.undo()
    assert observed_during_dma == [(True, None)]
    assert not loader._bound.blocks.has_active_stream
    expected_w0 = idx["double_blocks.0.fc1.weight"].read_cpu()
    with use_block(ref.double_blocks[0], loader):
        torch.testing.assert_close(ref.double_blocks[0].fc1.weight.data, expected_w0)
    loader.close()


def test_negative_validation_early_break_and_abort_staging_recovery(tmp_path: Path) -> None:
    torch.manual_seed(404)
    ref = _HybridDit(dim=16, n_double=2, n_single=2)
    idx = _save_model_weights(ref, tmp_path / "neg.safetensors")
    _, host = _fake_host()

    # Duplicate / overlapping / foreign offload entries rejected.
    with pytest.raises(ValueError, match="Duplicate offload"):
        ModelLoader(ref, idx, store=host, device="cpu", offload_blocks=(ref.double_blocks, ref.double_blocks))
    with pytest.raises(ValueError, match="Overlapping offload"):
        ModelLoader(
            ref, idx, store=host, device="cpu", offload_blocks=(ref.double_blocks, ref.double_blocks[0])
        )
    unrelated = nn.Linear(16, 16, bias=False)
    with pytest.raises(ValueError, match="not a registered submodule"):
        ModelLoader(ref, idx, store=host, device="cpu", offload_blocks=(unrelated,))

    loader = ModelLoader(
        ref,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(ref.double_blocks,),
        num_block_buffers=1,
    )
    with pytest.raises(ValueError, match="max_vram_bytes"):
        loader.load(max_vram_bytes=-1)
    with pytest.raises(TypeError, match="max_vram_bytes"):
        loader.load(max_vram_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="below minimum required"):
        loader.load(max_vram_bytes=0)

    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded
    # Invalid reload on an already-loaded loader must leave existing loaded state intact.
    with pytest.raises(ValueError, match="below minimum required"):
        loader.load(max_vram_bytes=loader.min_vram_bytes - 1)
    assert loader.is_loaded and loader.is_offloaded

    # Foreign module passed to use_block() rejected.
    with pytest.raises(ValueError, match="does not belong"), use_block(unrelated, loader):
        pass

    # Mutating lifecycle mid-stream rejected, and early break releases the active slot cleanly!
    for blk in stream_blocks(ref.double_blocks, loader):
        with pytest.raises(RuntimeError, match="while a streamed block is active"):
            loader.unload()
        with pytest.raises(RuntimeError, match="while a streamed block is active"):
            loader.load(max_vram_bytes=None)
        with pytest.raises(RuntimeError, match="while a streamed block is active"):
            loader.set_adapters([])
        _ = blk(torch.randn(1, 16))
        break  # early exit must release slot via generator close!

    # Slot was cleanly released -> subsequent forward & unload work!
    x = torch.randn(2, 16)
    _ = ref(x, loader=loader)

    # Simulate failed post-copy staging (bad LoRA shape) -> abort_staging must NOT wedge streamer!
    bad_adapter = Adapter(
        {
            "double_blocks.0.fc1.lora_A.weight": torch.randn(4, 99),
            "double_blocks.0.fc1.lora_B.weight": torch.randn(32, 4),
        }
    )
    loader.set_adapters([bad_adapter], [1.0])
    with pytest.raises((ValueError, RuntimeError), match=r"expand|broadcast|shapes"):
        ref(x, loader=loader)

    # Streamer is NOT wedged: clearing adapter and unloading / reloading both succeed!
    loader.set_adapters([])
    _ = ref(x, loader=loader)
    loader.unload()
    assert not loader.is_loaded


class _DualLayoutModel(nn.Module):
    def __init__(self, n_blocks: int = 3) -> None:
        super().__init__()
        self.stem = nn.Linear(16, 16, bias=False)
        self.a_blocks = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(n_blocks)])
        self.b_blocks = nn.ModuleList([nn.Linear(16, 32, bias=False) for _ in range(n_blocks)])


def test_use_prefetch_sequence_multi_layout_and_self_eviction_guard() -> None:
    """`use_block(..., prefetch=[...])` prefetches multi-layout targets and prevents self-eviction."""
    torch.manual_seed(77)
    ref = _DualLayoutModel(n_blocks=4)
    weights = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    x = torch.randn(2, 16)

    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _DualLayoutModel(n_blocks=4)
    loader = ModelLoader(
        shell,
        weights,
        store=host,
        device="cpu",
        offload_blocks=[shell.a_blocks, shell.b_blocks],
        num_block_buffers=2,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)

    # Warm all offloaded blocks into pinned RAM, then clear GPU buffer residency via reload.
    for blk in (*shell.a_blocks, *shell.b_blocks):
        with use_block(blk, loader):
            pass
    assert loader._bound.blocks.stream_pool is not None
    loader._bound.blocks.stream_pool.invalidate_idle_buffers()
    st0 = loader.block_stats

    # 1. Resident module entering with a multi-layout prefetch list stages both layouts as hits.
    with use_block(shell.stem, loader, prefetch=[shell.a_blocks[0], shell.b_blocks[0]]):
        y_stem = shell.stem(x)
    torch.testing.assert_close(y_stem, ref.stem(x))
    assert loader.block_stats.prefetches == st0.prefetches + 2
    assert loader.block_stats.misses == st0.misses

    with use_block(shell.a_blocks[0], loader):
        y_a0 = shell.a_blocks[0](x)
    with use_block(shell.b_blocks[0], loader):
        y_b0 = shell.b_blocks[0](x)
    torch.testing.assert_close(y_a0, ref.a_blocks[0](x))
    torch.testing.assert_close(y_b0, ref.b_blocks[0](x))
    assert loader.block_stats.hits == st0.hits + 2
    assert loader.block_stats.misses == st0.misses

    # 2. Same-layout 2-slot pool: prefetch=[a1, a2] stages a1 and skips a2 (never evicts a1!).
    #    Duplicate & current-module entries are safely ignored.
    st = loader.block_stats
    with use_block(
        shell.a_blocks[0],
        loader,
        prefetch=[shell.a_blocks[0], shell.a_blocks[1], shell.a_blocks[1], shell.a_blocks[2]],
    ):
        _ = shell.a_blocks[0](x)
    assert loader.block_stats.prefetches == st.prefetches + 1
    assert loader.block_stats.evictions == st.evictions

    # Calling again while a1 is already resident in slot 1 must STILL protect a1 from a2!
    st = loader.block_stats
    with use_block(shell.a_blocks[0], loader, prefetch=[shell.a_blocks[1], shell.a_blocks[2]]):
        _ = shell.a_blocks[0](x)
    assert loader.block_stats.prefetches == st.prefetches
    assert loader.block_stats.evictions == st.evictions

    with use_block(shell.a_blocks[1], loader):
        torch.testing.assert_close(shell.a_blocks[1](x), ref.a_blocks[1](x))
    assert loader.block_stats.misses == st.misses
    loader.unload()


def test_use_prefetch_three_streaming_slots_stages_two_ahead() -> None:
    """With `num_block_buffers=3` on 4 blocks, `prefetch=(a1, a2)` stages both as hits."""
    torch.manual_seed(78)
    ref = _DualLayoutModel(n_blocks=4)
    weights = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    x = torch.randn(2, 16)
    host = HostStore(GpuRuntime.create_fake(), max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell2 = _DualLayoutModel(n_blocks=4)
        shell3 = _DualLayoutModel(n_blocks=4)
    loader2 = ModelLoader(
        shell2, weights, store=host, device="cpu", offload_blocks=[shell2.a_blocks, shell2.b_blocks]
    )
    loader3 = ModelLoader(
        shell3,
        weights,
        store=host,
        device="cpu",
        offload_blocks=[shell3.a_blocks, shell3.b_blocks],
        num_block_buffers=3,
    )
    assert loader3.min_vram_bytes > loader2.min_vram_bytes
    assert loader3.min_vram_bytes < loader3.full_vram_bytes
    with loader3.load(max_vram_bytes=loader3.min_vram_bytes):
        # Warm blocks into pinned RAM, then clear GPU slots so prefetch stages 2 ahead from pinned.
        for blk in shell3.a_blocks[:3]:
            with use_block(blk, loader3):
                pass
        assert loader3._bound.blocks.stream_pool is not None
        loader3._bound.blocks.stream_pool.invalidate_idle_buffers()
        with use_block(shell3.a_blocks[0], loader3, prefetch=(shell3.a_blocks[1], shell3.a_blocks[2])):
            torch.testing.assert_close(shell3.a_blocks[0](x), ref.a_blocks[0](x))
        st = loader3.block_stats
        with use_block(shell3.a_blocks[1], loader3):
            torch.testing.assert_close(shell3.a_blocks[1](x), ref.a_blocks[1](x))
        with use_block(shell3.a_blocks[2], loader3):
            torch.testing.assert_close(shell3.a_blocks[2](x), ref.a_blocks[2](x))
        assert loader3.block_stats.hits == st.hits + 2
        assert loader3.block_stats.misses == st.misses
    assert not loader3.is_loaded and loader3.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        _ = loader3.block_stats


def test_use_prefetch_sequence_validation() -> None:
    """`use_block(..., prefetch=...)` rejects ModuleList, generators, non-modules, and foreign modules."""
    ref = _DualLayoutModel()
    weights = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    host = HostStore(GpuRuntime.create_fake(), max_pinned_bytes=4 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _DualLayoutModel()
    loader = ModelLoader(
        shell,
        weights,
        store=host,
        device="cpu",
        offload_blocks=[shell.a_blocks, shell.b_blocks],
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)

    foreign = nn.Linear(16, 16)
    for bad in (
        shell.a_blocks,
        [shell.a_blocks],
        [shell.a_blocks[0], "not_a_module"],
        (m for m in shell.a_blocks),
        "blocks.0",
    ):
        with pytest.raises(TypeError):
            with use_block(shell.stem, loader, prefetch=bad):  # type: ignore[arg-type]
                pass
        with pytest.raises(TypeError):
            with use_block(shell.stem, None, prefetch=bad):  # type: ignore[arg-type]
                pass
    with pytest.raises(ValueError, match="does not belong"):
        with use_block(shell.stem, loader, prefetch=[shell.a_blocks[0], foreign]):
            pass
    loader.unload()


def test_model_loader_close_unregisters_private_memory_and_drops_quantized_refs(tmp_path: Path) -> None:
    """#62: close() frees private CPU HostStore entries, preserves shared FileTensor IDs, and drops refs."""
    from piper_kernels.weights import ConvRotInt8Tensor

    from piper_loader import open_checkpoint, unfold_quantized_checkpoint

    class _Mini(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.file_lin = nn.Linear(16, 16, bias=False)
            self.mem_lin = nn.Linear(16, 16, bias=False)
            self.quant_lin = nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)

    torch.manual_seed(620)
    w_file, w_mem = torch.randn(16, 16), torch.randn(16, 16)
    q_w = ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    flat, meta = unfold_quantized_checkpoint({"file_lin.weight": w_file, "quant_lin.weight": q_w})
    save_file(flat, tmp_path / "shared_62.safetensors", metadata=meta)
    opened = open_checkpoint(tmp_path / "shared_62.safetensors")

    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    def _make_loader1() -> tuple[ModelLoader, _Mini, weakref.ref[torch.Tensor]]:
        local_q = ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
        qdata_ref = weakref.ref(local_q.as_storage()[0]["qdata"])
        with torch.device("meta"):
            m1 = _Mini()
        ldr = ModelLoader(
            m1,
            {
                "file_lin.weight": opened["file_lin.weight"],
                "mem_lin.weight": w_mem.clone(),
                "quant_lin.weight": local_q,
            },
            store=host,
            device="cpu",
        )
        return ldr, m1, qdata_ref

    loader1, m1, qdata_ref = _make_loader1()
    gc.collect()
    assert qdata_ref() is None

    with torch.device("meta"):
        m2 = _Mini()
    loader2 = ModelLoader(
        m2,
        {
            "file_lin.weight": opened["file_lin.weight"],
            "mem_lin.weight": w_mem.clone(),
            "quant_lin.weight": opened["quant_lin.weight"],
        },
        store=host,
        device="cpu",
    )

    loader1.load()
    assert torch.equal(m1.file_lin.weight, w_file)
    assert host.stats.num_pinned_entries == 4  # 1 shared file + 1 mem + 2 private quantized slots
    loader2.load()
    st_both = host.stats
    assert st_both.num_pinned_entries == 7  # +2 file-backed quant slots + 1 private mem slot

    # Close loader1: its 3 private CPU entries disappear from HostStore; shared FileTensor stays warm!
    loader1.close()
    assert loader1.is_closed and not loader1.is_loaded
    assert host.stats.num_pinned_entries == 4 and host.stats.pinned_used_bytes < st_both.pinned_used_bytes
    for op in (
        loader1.load,
        lambda: loader1.load(max_vram_bytes=0),
        lambda: loader1.set_adapters([]),
        lambda: loader1.block_stats,
        lambda: loader1.table_stats,
        loader1.__enter__,
    ):
        with pytest.raises(RuntimeError, match="closed"):
            op()

    reads_before = host.stats.disk_reads
    loader2.unload()
    assert loader2.block_stats.hits == 0 and loader2.table_stats is None
    loader2.load()
    assert host.stats.disk_reads == reads_before
    assert torch.equal(m2.file_lin.weight, w_file) and torch.equal(m2.mem_lin.weight, w_mem)
    assert isinstance(m2.quant_lin.weight, ConvRotInt8Tensor)
    loader2.close()
    assert host.stats.num_pinned_entries == 3  # only the 3 shared FileTensor entries remain


def test_model_loader_partial_init_rollback_unregisters_private_memory() -> None:
    """#62: Atomic partial-init rollback unregisters early private Memory IDs on later failure."""
    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    class _Pair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(16, 16, bias=False)
            self.b = nn.Linear(16, 16, bias=False)

    probe = torch.zeros(1, dtype=torch.float32)
    wid_before = host._register(probe)
    with torch.device("meta"):
        shell = _Pair()
    with pytest.raises((TypeError, ValueError), match="CPU"):
        ModelLoader(
            shell,
            {"a.weight": torch.randn(16, 16), "b.weight": torch.empty((16, 16), device="meta")},
            store=host,
            device="cpu",
        )
    wid_after = host._register(probe)
    assert wid_after > wid_before + 1
    scratch = torch.zeros(16, dtype=torch.uint8)
    for leaked_wid in range(wid_before + 1, wid_after):
        with pytest.raises((KeyError, ValueError, RuntimeError)):
            host._read_cpu_region([leaked_wid], scratch, [0])
    host._unregister(wid_before)
    host._unregister(wid_after)


def test_model_loader_generic_model_property_and_type_params() -> None:
    """ModelLoader[M] exposes a read-only typed `model` property and supports specialization."""
    import typing

    tp = ModelLoader.__type_params__
    assert len(tp) == 1
    assert isinstance(tp[0], typing.TypeVar)
    assert tp[0].__name__ == "M"
    assert tp[0].__bound__ is nn.Module
    assert tp[0].has_default() and tp[0].__default__ is nn.Module
    assert typing.get_origin(ModelLoader[nn.Linear]) is ModelLoader
    assert typing.get_args(ModelLoader[nn.Linear]) == (nn.Linear,)

    store = HostStore(GpuRuntime.create_fake())
    with torch.device("meta"):
        shell = nn.Linear(4, 4, bias=False)
    weights = {"weight": torch.eye(4)}
    loader: ModelLoader[nn.Linear] = ModelLoader(shell, weights, store=store, device="cpu")
    assert loader.model is shell
    with pytest.raises(AttributeError):
        loader.model = nn.Linear(4, 4, bias=False)  # type: ignore[misc]
    with loader.load():
        torch.testing.assert_close(loader.model(torch.ones(1, 4)), torch.ones(1, 4))
    assert loader.is_closed and store.stats.num_pinned_entries == 0
    loader.close()

    # Compiled-style wrapper with `_orig_mod`: `loader.model` preserves the wrapper while binding unwraps it.
    class _Wrapper(nn.Module):
        def __init__(self, orig: nn.Module) -> None:
            super().__init__()
            self._orig_mod = orig

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._orig_mod(x)

    with torch.device("meta"):
        inner = nn.Linear(4, 4, bias=False)
    wrapped = _Wrapper(inner)
    w_loader: ModelLoader[_Wrapper] = ModelLoader(wrapped, weights, store=store, device="cpu")
    assert w_loader.model is wrapped
    with w_loader.load():
        torch.testing.assert_close(w_loader.model(torch.ones(1, 4)), torch.ones(1, 4))
    assert w_loader.is_closed


def test_unclosed_model_loader_rust_raii_cleanup_drains_tickets_and_unregisters_weights() -> None:
    """Dropping an unclosed ModelLoader syncs pending DMA tickets and unregisters owned weights via Rust RAII."""
    rt, host = _fake_host()

    class _Hybrid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(3)])
            self.experts = nn.Module()
            self.experts.w = nn.Parameter(torch.empty((4, 8, 8)))

    with torch.device("meta"):
        mod = _Hybrid()
    weights = {
        **{f"blocks.{i}.weight": torch.randn((16, 16)) for i in range(3)},
        "experts.w": torch.randn((4, 8, 8)),
    }
    block_bytes = weights["blocks.0.weight"].nbytes
    ldr = ModelLoader(
        mod,
        weights,
        store=host,
        device="cpu",
        offload_blocks=mod.blocks,
        offload_slices=(mod.experts,),
        max_active_slices=2,
    )
    ad = Adapter({"blocks.0.weight": torch.randn((16, 16))})
    # Leave slices resident on CPU fake runtime while offloading all 3 blocks (2 ping-pong buffers).
    ldr.set_adapters([ad])
    ldr.load(max_vram_bytes=ldr.full_vram_bytes - block_bytes)
    assert ldr.num_streamed_blocks == 3

    # Stream blocks to stamp async DMA tickets without closing/unloading afterward.
    slot_refs: list[weakref.ref[torch.Tensor]] = []
    for blk in stream_blocks(mod.blocks, ldr):
        slot_refs.append(weakref.ref(blk.weight.data))

    assert rt._get_fake_stats()["events_recorded"] > 0
    assert host.stats.num_pinned_entries > 0
    assert host.stats.pinned_used_bytes > 0
    del blk, ldr, ad, mod
    gc.collect()

    assert all(ref() is None for ref in slot_refs)
    assert host.stats.num_pinned_entries == 0
    assert host.stats.pinned_used_bytes == 0
    del host
    gc.collect()
    st = rt._get_fake_stats()
    assert st["events_created"] > 0 and st["events_created"] == st["events_destroyed"]
    assert st["registered_regions"] == 0


def test_entry_guard_unregister_all_rejects_pending_tickets() -> None:
    """EntryGuard refuses unregister_all with pending tickets (with or without owned IDs)."""
    _, host = _fake_host()
    guard = host._create_guard(torch.device("cpu"))
    shared = host._register(torch.ones((8, 8), dtype=torch.float32))
    dst = torch.empty((8, 8), dtype=torch.float32)
    tk1 = host._transfer_batch_to_gpu([shared], [int(dst.data_ptr())], stream=1, guard=guard, keep_alive=(dst,))
    assert tk1 > 0 and guard.has_pending_tickets()
    with pytest.raises(RuntimeError, match="pending"):
        guard.unregister_all()
    guard.drain_tickets()
    assert not guard.has_pending_tickets()

    wid = host._register(torch.ones((8, 8), dtype=torch.float32))
    wid2 = host._register(torch.zeros((8, 8), dtype=torch.float32))
    guard.track_entries((wid, wid2))
    tk2 = host._transfer_batch_to_gpu([wid], [int(dst.data_ptr())], stream=1, guard=guard, keep_alive=(dst,))
    assert tk2 > tk1 and guard.has_pending_tickets()
    with pytest.raises(RuntimeError, match="pending"):
        guard.unregister_all()
    with pytest.raises(RuntimeError, match="pending"):
        guard.unregister_entries((wid,))
    guard.unregister_entries(())  # empty selection is a no-op
    assert host._raw.get_entry_bytes(wid) == 8 * 8 * 4
    guard.drain_tickets()
    guard.unregister_entries((wid,))
    with pytest.raises(ValueError, match="unknown EntryId"):
        host._raw.get_entry_bytes(wid)
    assert host._raw.get_entry_bytes(wid2) == 8 * 8 * 4
    guard.unregister_all()
    with pytest.raises(ValueError, match="unknown EntryId"):
        host._raw.get_entry_bytes(wid2)


def test_close_and_unload_leak_over_uaf_through_gc_on_sync_failure() -> None:
    """Failed GPU sync during close() or unload() poisons EntryGuard so repeat close/GC never deadlocks."""
    rt, host = _fake_host()

    class _TwoBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(8, 8, bias=False)
            self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(2)])

    def _make_loader() -> ModelLoader[_TwoBlock]:
        with torch.device("meta"):
            mod = _TwoBlock()
        weights = {
            "head.weight": torch.randn((8, 8)),
            "blocks.0.weight": torch.randn((8, 8)),
            "blocks.1.weight": torch.randn((8, 8)),
        }
        return ModelLoader(
            mod, weights, store=host, device="cpu", offload_blocks=(mod.blocks,), num_block_buffers=1
        )

    ldr = _make_loader()
    assert ldr._bound.blocks.vram_bytes == 0  # unloaded _SubLoader reports 0 VRAM
    ldr.load(max_vram_bytes=ldr.min_vram_bytes)
    assert ldr.is_offloaded and host.stats.num_pinned_entries > 0
    pinned_before = host.stats.num_pinned_entries

    rt._raw.set_fake_fail_device_synchronize(True)
    try:
        with pytest.raises(RuntimeError, match="synchronize_device"):
            ldr.close()
        assert ldr.is_closed
        assert host.stats.num_pinned_entries == pinned_before
    finally:
        rt._raw.set_fake_fail_device_synchronize(False)

    # Repeat close() and GC drop must NOT unregister leaked entries or hang on leaked pins.
    ldr.close()
    del ldr
    gc.collect()
    assert host.stats.num_pinned_entries == pinned_before

    # Failed unload() with an active CPU adapter followed by set_adapters([]) + close() + GC
    # must NOT unregister leaked base or adapter entries (prevents leaked-pin deadlocks).
    ldr2 = _make_loader()
    ldr2.set_adapters([Adapter({"head.weight": torch.ones((8, 8))})])
    ldr2.load(max_vram_bytes=ldr2.min_vram_bytes)
    pinned_after_ldr2 = host.stats.num_pinned_entries
    assert pinned_after_ldr2 > pinned_before
    rt._raw.set_fake_fail_device_synchronize(True)
    try:
        with pytest.raises(RuntimeError, match="synchronize_device"):
            ldr2.unload()
        assert not ldr2.is_loaded
    finally:
        rt._raw.set_fake_fail_device_synchronize(False)
    ldr2.set_adapters([])
    assert host.stats.num_pinned_entries == pinned_after_ldr2
    ldr2.close()
    del ldr2
    gc.collect()
    assert host.stats.num_pinned_entries == pinned_after_ldr2


def test_load_live_resize_unchanged_adapters_and_failed_adapter_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`load()` live-resizes with unchanged adapters and recovers via full reload after failed `set_adapters()`."""
    _, host = _fake_host()

    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(8, 8, bias=False)
            self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(2)])
            self.requires_grad_(False)

    base_head = torch.eye(8)
    sd = {
        "head.weight": base_head.clone(),
        "blocks.0.weight": torch.randn(8, 8),
        "blocks.1.weight": torch.randn(8, 8),
    }
    with torch.device("meta"):
        shell = _Net()
    ldr = ModelLoader(
        shell, sd, store=host, device="cpu", offload_blocks=(shell.blocks,), num_block_buffers=1
    )
    ad = Adapter({"head.weight": torch.ones(8, 8)})

    # 1) load(vram_bytes=...) resizes in place cleanly while adapters are active (and rejects adapters= kwarg).
    ldr.set_adapters([ad])
    ldr.load(max_vram_bytes=ldr.min_vram_bytes)
    head_param = shell.head.weight
    head_ptr = head_param.data_ptr()
    assert ldr.load(max_vram_bytes=None) is ldr
    assert shell.head.weight is head_param and shell.head.weight.data_ptr() == head_ptr
    assert not ldr.is_offloaded
    assert ldr.load(max_vram_bytes=ldr.min_vram_bytes) is ldr
    assert shell.head.weight is head_param and shell.head.weight.data_ptr() == head_ptr
    assert ldr.is_offloaded
    for bad_kw in ({"adapters": [ad]}, {"strengths": [1.0]}):
        with pytest.raises(TypeError):
            ldr.load(max_vram_bytes=None, **bad_kw)  # type: ignore[call-arg]

    # 2) After a failed set_adapters() leaves dirty params / closed mailbox, load() does a full recovery reload.
    ldr.set_adapters([])
    pool = ldr._bound.blocks.stream_pool
    assert pool is not None
    orig_setup, failed_once = pool.open_mailbox, False

    def _boom_once(*args: object, **kwargs: object) -> None:
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise RuntimeError("injected mailbox restore failure")
        orig_setup(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pool, "open_mailbox", _boom_once)
    with pytest.raises(RuntimeError, match="injected mailbox restore failure"):
        ldr.set_adapters([Adapter(values={"head.weight": torch.full((8, 8), 5.0)})])

    assert ldr._bound.blocks.needs_adapter_refresh
    ldr.load(max_vram_bytes=ldr.min_vram_bytes)
    assert (
        not ldr._bound.blocks.needs_adapter_refresh
        and ldr._bound.blocks.stream_pool is not None
        and ldr._bound.blocks.stream_pool.has_open_mailbox
    )
    torch.testing.assert_close(shell.head.weight.data, base_head)
    ldr.close()

    # 3) On device="cpu" with a real GPU HostStore, offloaded blocks need no mailbox -> live resize stays in-place.
    if torch.cuda.is_available():
        gpu_host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=4 << 20, max_pageable_bytes=0)
        with torch.device("meta"):
            cpu_shell = _Net()
        cpu_ldr = ModelLoader(
            cpu_shell, sd, store=gpu_host, device="cpu", offload_blocks=(cpu_shell.blocks,), num_block_buffers=1
        )
        cpu_ldr.load(max_vram_bytes=cpu_ldr.min_vram_bytes)
        assert cpu_ldr.is_offloaded and not cpu_ldr._bound.blocks.needs_adapter_refresh
        cpu_head = cpu_shell.head.weight
        cpu_ldr.load(max_vram_bytes=None)
        assert cpu_shell.head.weight is cpu_head and not cpu_ldr.is_offloaded
        cpu_ldr.close()


def test_model_loader_context_exit_closes_on_exception_and_guards_active_stream() -> None:
    """`ModelLoader.__exit__` closes cleanly on exceptions and refuses to close while a stream is active."""
    _, host = _fake_host()

    class _Blocks(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(3)])
            self.requires_grad_(False)

    def _make_loader() -> tuple[_Blocks, ModelLoader[_Blocks]]:
        with torch.device("meta"):
            mod = _Blocks()
        weights = {f"blocks.{i}.weight": torch.randn((8, 8)) for i in range(3)}
        return mod, ModelLoader(
            mod, weights, store=host, device="cpu", offload_blocks=(mod.blocks,), num_block_buffers=1
        )

    # 1) Exception before load() closes loader and unregisters private base + adapter entries.
    _, ldr0 = _make_loader()
    with pytest.raises(ValueError, match="pre-load boom"), ldr0:
        ldr0.set_adapters([Adapter({"blocks.0.weight": torch.ones((8, 8))})])
        raise ValueError("pre-load boom")
    assert ldr0.is_closed and not ldr0.is_loaded and host.stats.num_pinned_entries == 0
    with pytest.raises(RuntimeError, match="block_stats"):
        _ = ldr0.block_stats

    # 2) Exception inside use_block() and stream_blocks() releases slots first, then closes cleanly.
    mod1, ldr1 = _make_loader()
    with pytest.raises(ValueError, match="use_block boom"), ldr1.load(max_vram_bytes=ldr1.min_vram_bytes):
        with use_block(mod1.blocks[0], ldr1):
            raise ValueError("use_block boom")
    assert ldr1.is_closed and not ldr1.is_loaded and host.stats.num_pinned_entries == 0

    mod2, ldr2 = _make_loader()
    with pytest.raises(ValueError, match="stream_blocks boom"), ldr2.load(max_vram_bytes=ldr2.min_vram_bytes):
        for blk in stream_blocks(mod2.blocks, ldr2):
            _ = blk(torch.ones(1, 8))
            raise ValueError("stream_blocks boom")
    assert ldr2.is_closed and not ldr2.is_loaded and host.stats.num_pinned_entries == 0

    # 3) Exiting `with` while an explicit stream generator is still suspended refuses to close (no UAF).
    mod3, ldr3 = _make_loader()
    it = None
    with pytest.raises(RuntimeError, match=r"ModelLoader\.close\(\) while a streamed block is active"):
        with ldr3.load(max_vram_bytes=ldr3.min_vram_bytes):
            it = stream_blocks(mod3.blocks, ldr3)
            _ = next(it)
    assert not ldr3.is_closed and ldr3.is_loaded
    assert it is not None
    it.close()
    ldr3.close()
    assert ldr3.is_closed and not ldr3.is_loaded and host.stats.num_pinned_entries == 0


def _build_offloaded_hybrid(
    tmp_path: Path,
    name: str,
    *,
    seed: int,
    pinned: int,
    pageable: int = 0,
    n_double: int = 3,
    n_single: int = 2,
) -> tuple[_HybridDit, _HybridDit, Path, GpuRuntime, HostStore, ModelLoader[_HybridDit]]:
    torch.manual_seed(seed)
    ref = _HybridDit(dim=16, n_double=n_double, n_single=n_single)
    ckpt_path = tmp_path / f"{name}.safetensors"
    idx = _save_model_weights(ref, ckpt_path)
    rt, host = _fake_host(max_pinned_bytes=pinned, max_pageable_bytes=pageable)
    with torch.device("meta"):
        shell = _HybridDit(dim=16, n_double=n_double, n_single=n_single)
    shell.rope_scale = ref.rope_scale.clone()
    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(shell.double_blocks, shell.single_blocks),
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    return ref, shell, ckpt_path, rt, host, loader


def test_cold_stream_blocks_warms_pinned_ram_and_warm_reuses_pinned_dma(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold eager blocks stage via HostStore (warming pinned RAM); warm hits reuse pinned DMA."""
    ref, shell, _, _, host, loader = _build_offloaded_hybrid(
        tmp_path, "overlap_warm", seed=1310, pinned=64 * 1024 * 1024
    )
    x = torch.randn(2, 16)
    expected = ref(x)
    transfer_calls = 0
    orig_transfer = host._transfer_batch_to_gpu

    def observing_transfer(*args, **kwargs):
        nonlocal transfer_calls
        res = orig_transfer(*args, **kwargs)
        if res is not None:
            transfer_calls += 1
        return res

    monkeypatch.setattr(host, "_transfer_batch_to_gpu", observing_transfer)
    try:
        torch.testing.assert_close(shell(x, loader=loader), expected)
        assert transfer_calls == 5
        reads_after_cold = host.stats.disk_reads
        assert reads_after_cold > 0 and host.stats.num_pinned_entries > 0

        transfer_calls = 0
        hits_before = host.stats.pinned_hits
        st_before = loader.block_stats
        torch.testing.assert_close(shell(x, loader=loader), expected)
        # 2 single_blocks stay in their 2 GPU buffers; only the 3 double_blocks restage (2 via pinned prefetch).
        assert transfer_calls == 3
        assert loader.block_stats.prefetches >= st_before.prefetches + 2
        assert loader.block_stats.hits >= st_before.hits + 4
        assert host.stats.disk_reads == reads_after_cold
        assert host.stats.pinned_hits > hits_before

        # Clearing idle RAM lets subsequent eager staging regrow pinned chunks automatically.
        host.clear_idle()
        assert host.stats.pinned_reserved_bytes == 0
        with use_block(shell.double_blocks[0], loader):
            pass
        reserved_after_first = host.stats.pinned_reserved_bytes
        used_after_first = host.stats.pinned_used_bytes
        assert reserved_after_first > used_after_first > 0
        torch.testing.assert_close(shell(x, loader=loader), expected)
        assert host.stats.pinned_reserved_bytes == reserved_after_first
        assert host.stats.pinned_used_bytes > used_after_first
        reads_after_rewarm = host.stats.disk_reads
        torch.testing.assert_close(shell(x, loader=loader), expected)
        assert host.stats.disk_reads == reads_after_rewarm
    finally:
        loader.close()


def test_eager_stream_blocks_bypasses_mailbox_and_uses_single_capture_ring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eager blocks (cold, warm, and uncached) route via HostStore DMA; mailbox stays 1-ring for capture."""
    for pinned in (64 * 1024 * 1024, 0):
        ref, shell, _, rt, host, loader = _build_offloaded_hybrid(
            tmp_path, f"eager_no_mailbox_{pinned}", seed=1399 + int(pinned > 0), pinned=pinned
        )
        x = torch.randn(2, 16)
        expected = ref(x)
        try:
            assert loader._bound.blocks.stream_pool is not None
            mailbox = loader._bound.blocks.stream_pool._mailbox
            assert mailbox is not None and mailbox.num_rings == 1
            preregistered_tags = len(mailbox._tag_map)
            assert preregistered_tags > 0

            mailbox_fetches = 0
            orig_fetch = mailbox.fetch_segmented_stage

            def _spy_fetch(*args: object, _orig: object = orig_fetch, **kwargs: object) -> None:
                nonlocal mailbox_fetches
                mailbox_fetches += 1
                _orig(*args, **kwargs)  # type: ignore[operator]

            monkeypatch.setattr(mailbox, "fetch_segmented_stage", _spy_fetch)
            for _ in range(2):
                torch.testing.assert_close(shell(x, loader=loader), expected)
            # Eager passes must never invoke HostMailbox staging (route via HostStore DMA).
            assert mailbox_fetches == 0

            # Capture mode stages through the 1-ring HostMailbox with zero additional tag growth.
            rt._raw.set_fake_capturing(True)
            try:
                torch.testing.assert_close(shell(x, loader=loader), expected)
            finally:
                rt._raw.set_fake_capturing(False)
            assert mailbox_fetches > 0
            assert len(mailbox._tag_map) == preregistered_tags
        finally:
            loader.close()


def test_eager_tail_prefetch_exception_and_capture_transition_zero_gpu_syncs(
    tmp_path: Path,
) -> None:
    """Mid-stream exceptions release buffers, tail prefetch hits, and capture does zero GPU syncs."""
    _, shell, _, rt, host, loader = _build_offloaded_hybrid(
        tmp_path, "cancel_tail_capture", seed=1311, pinned=64 * 1024 * 1024
    )
    x = torch.randn(2, 16)
    try:
        with pytest.raises(RuntimeError, match="abort_mid_stream"):
            for _ in stream_blocks(shell.double_blocks, loader):
                raise RuntimeError("abort_mid_stream")
        assert not loader._bound.blocks.has_active_stream

        # Normal exit keeps warm tail-prefetched block in its GPU buffer for the next block.
        with use_block(shell.single_blocks[0], loader):
            pass
        assert loader._bound.blocks.stream_pool is not None
        loader._bound.blocks.stream_pool.invalidate_idle_buffers()
        h = shell.embed(x)
        for blk in stream_blocks(shell.double_blocks, loader, prefetch=shell.single_blocks[0]):
            h = blk(h)
        hits_before = loader.block_stats.hits
        with use_block(shell.single_blocks[0], loader):
            _ = shell.single_blocks[0](h)
        assert loader.block_stats.hits == hits_before + 1

        # Entering capture after an eager cold prefetch performs ZERO GPU synchronizations.
        host.clear_idle()
        with use_block(shell.embed, loader, prefetch=shell.double_blocks[0]):
            pass
        st_before = rt._get_fake_stats()
        rt._raw.set_fake_capturing(True)
        try:
            with use_block(shell.embed, loader):
                pass
            with use_block(shell.double_blocks[0], loader):
                pass
            st_after = rt._get_fake_stats()
            for key in (
                "event_synchronizations",
                "stream_synchronizations",
                "stream_queries",
                "device_synchronizations",
            ):
                assert st_after[key] == st_before[key], key
        finally:
            rt._raw.set_fake_capturing(False)
    finally:
        loader.close()


def test_abandoned_loader_with_open_mailbox_gc_is_safe(tmp_path: Path) -> None:
    """Abandoning ModelLoader with an open capture mailbox after eager prefetch GCs without cycle or leak."""
    import gc
    import weakref

    _, shell, _, _, host, loader = _build_offloaded_hybrid(
        tmp_path, "abandoned_gc", seed=1316, pinned=0, n_double=3, n_single=1
    )
    with use_block(shell.embed, loader, prefetch=shell.double_blocks[0]):
        pass
    loader_ref = weakref.ref(loader)
    del loader
    gc.collect()
    assert loader_ref() is None
    assert host.stats.num_pinned_entries == 0


def test_cold_block_staging_surfaces_checkpoint_error_and_recovers_on_unload(
    tmp_path: Path,
) -> None:
    """Truncated checkpoint surfaces errors on both eager DMA and capture mailbox staging and unloads cleanly."""
    from piper_loader import CheckpointError

    _, shell, ckpt_path, rt, _, loader = _build_offloaded_hybrid(
        tmp_path, "prefetch_err", seed=1313, pinned=0
    )
    try:
        with ckpt_path.open("r+b") as handle:
            handle.truncate(16)
        with pytest.raises(CheckpointError, match="checkpoint"):
            with use_block(shell.double_blocks[0], loader):
                pass
        assert not loader._bound.blocks.has_active_stream

        rt._raw.set_fake_capturing(True)
        try:
            with pytest.raises(RuntimeError, match="checkpoint"):
                with use_block(shell.double_blocks[0], loader):
                    pass
        finally:
            rt._raw.set_fake_capturing(False)
        assert not loader._bound.blocks.has_active_stream
        loader.unload()
    finally:
        loader.close()


def test_streaming_block_slab_padding_included_in_vram_budget_and_reporting(
    tmp_path: Path,
) -> None:
    """64B raw_buffer padding is reflected in min_vram_bytes, vram_bytes, and plan_num_resident."""
    torch.manual_seed(1392)

    class _MixedScalarBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)  # 2048 B
            self.s0 = nn.Parameter(torch.randn((), dtype=torch.bfloat16))  # 2 B -> 64 B in slab
            self.s1 = nn.Parameter(torch.randn((), dtype=torch.bfloat16))  # 2 B -> 64 B in slab
            self.s2 = nn.Parameter(torch.randn((), dtype=torch.bfloat16))  # 2 B -> 64 B in slab
            self.s3 = nn.Parameter(torch.randn((), dtype=torch.bfloat16))  # 2 B -> 64 B in slab

    class _MixedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_MixedScalarBlock() for _ in range(4)])

    ref = _MixedModel()
    idx = _save_model_weights(ref, tmp_path / "mixed_scalar.safetensors")
    _, host = _fake_host()
    with torch.device("meta"):
        shell = _MixedModel()
    loader = ModelLoader(
        shell, idx, store=host, device="cpu", offload_blocks=shell.blocks, num_block_buffers=2
    )
    try:
        # Each block has 2048 + 8 = 2056B resident, and 2048 + 4*64 = 2304B streaming slab.
        assert loader.full_vram_bytes == 4 * 2056
        assert loader.min_vram_bytes == 2 * 2304
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        assert loader.num_resident_blocks == 0 and loader.num_streamed_blocks == 4
        assert loader.vram_bytes == 2 * 2304
        assert loader._bound.blocks.stream_pool is not None
        buffers = [
            buf
            for bufs in loader._bound.blocks.stream_pool._buffers_by_layout.values()
            for buf in bufs
        ]
        assert sum(int(b.raw_buffer.nbytes) for b in buffers if b.raw_buffer is not None) == loader.vram_bytes
    finally:
        loader.close()

    # Tiny scalar-only blocks: resident (4 * 8B = 32B) < streaming slab (2 * 256B = 512B),
    # so min_vram_bytes <= full_vram_bytes and loading at min_vram_bytes keeps all blocks resident.
    class _ScalarOnlyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for i in range(4):
                setattr(self, f"s{i}", nn.Parameter(torch.randn((), dtype=torch.bfloat16)))

    class _ScalarOnlyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_ScalarOnlyBlock() for _ in range(4)])

    ref_s = _ScalarOnlyModel()
    idx_s = _save_model_weights(ref_s, tmp_path / "scalar_only.safetensors")
    with torch.device("meta"):
        shell_s = _ScalarOnlyModel()
    loader_s = ModelLoader(
        shell_s, idx_s, store=host, device="cpu", offload_blocks=shell_s.blocks, num_block_buffers=2
    )
    try:
        assert loader_s.full_vram_bytes == 32
        assert loader_s.min_vram_bytes == 32
        loader_s.load(max_vram_bytes=loader_s.min_vram_bytes)
        assert loader_s.num_resident_blocks == 4 and loader_s.num_streamed_blocks == 0
        assert loader_s.vram_bytes == 32
    finally:
        loader_s.close()


def test_dual_ring_slice_split_exception_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU CI: split-wave ring-0 fault drains ring 1 without masking, even inside an active `except`."""
    import contextlib
    from collections import deque
    from types import SimpleNamespace

    from piper_loader._slice_runtime import SliceOffloadRuntime, _WavePlan
    from piper_loader._staging import MailboxHandle

    calls: list[str] = []
    submits = 0
    fake_mailbox = object.__new__(MailboxHandle)
    fake_mailbox.device = torch.device("cpu")
    fake_mailbox._rings = (
        SimpleNamespace(mailbox=object(), orphaned=False),
        SimpleNamespace(mailbox=object(), orphaned=False),
    )  # type: ignore[assignment]
    fake_mailbox._in_flight = deque()
    fake_mailbox.max_entries = 16
    object.__setattr__(fake_mailbox, "validate_status", lambda: None)

    fake_runtime = object.__new__(SliceOffloadRuntime)
    for attr, val in (("mailbox", fake_mailbox), ("slab_transfer_bytes", (4 * 1024 * 1024,))):
        object.__setattr__(fake_runtime, attr, val)
    orig_stage = SliceOffloadRuntime.stage_slices

    def _fail_ring(name: str) -> None:
        calls.append(name)
        raise RuntimeError(f"{name} boom")

    def _fake_stage(plan: object, s: int, e: int, d: int, *, is_async: bool = False) -> None:
        nonlocal submits
        if is_async:
            name, ring = f"ring{submits}", fake_mailbox._rings[submits]
            submits += 1
            fake_mailbox._in_flight.append((ring, lambda _n=name: _fail_ring(_n)))
            return
        orig_stage(fake_runtime, plan, s, e, d, is_async=False)  # type: ignore[arg-type]

    object.__setattr__(fake_runtime, "stage_slices", _fake_stage)
    with pytest.raises(RuntimeError, match="ring0 boom"):
        orig_stage(fake_runtime, SimpleNamespace(dst_slots=None), 0, 4, 0)  # type: ignore[arg-type]
    assert calls == ["ring0", "ring1"] and not fake_mailbox.has_pending

    calls.clear()
    submits = 0
    for ring in fake_mailbox._rings:
        ring.orphaned = False
    try:
        raise ValueError("outer handled exception")
    except ValueError:
        with pytest.raises(RuntimeError, match="ring0 boom"):
            orig_stage(fake_runtime, SimpleNamespace(dst_slots=None), 0, 4, 0)  # type: ignore[arg-type]
    assert calls == ["ring0", "ring1"] and not fake_mailbox.has_pending

    # _finish_wave must still drain pending mailbox rings even if plan_ready.record raises.
    drained_wave: list[str] = []
    fake_mailbox._in_flight.append((fake_mailbox._rings[0], lambda: drained_wave.append("wave1")))
    fake_stream = SimpleNamespace(wait_event=lambda _e: None)
    fake_streams = SimpleNamespace(
        plan_ready=SimpleNamespace(record=lambda _s: (_ for _ in ()).throw(RuntimeError("event boom"))),
        copy_stream=fake_stream,
        copy_join=SimpleNamespace(record=lambda _s: None),
    )
    wave_obj = _WavePlan(
        plan=SimpleNamespace(), max_misses=4, wave_slots=2, use_double_buffer=True,  # type: ignore[arg-type]
        can_async_wave=True, can_pipeline_copy=True, compute_stream=fake_stream, on_copy_stream=True,  # type: ignore[arg-type]
    )
    for attr, val in (
        ("device", torch.device("cpu")),
        ("streams", fake_streams),
        ("_stream_cleanup", lambda _s, *, exception_active: contextlib.nullcontext()),
    ):
        object.__setattr__(fake_runtime, attr, val)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    with pytest.raises(RuntimeError, match="event boom"):
        SliceOffloadRuntime._finish_wave(fake_runtime, wave_obj, exception_active=False)
    assert drained_wave == ["wave1"] and not fake_mailbox.has_pending


def test_num_block_buffers_1_strided_blocks_and_host_prefetch_scan_ahead(tmp_path: Path) -> None:
    """`num_block_buffers=1` strides offloaded blocks and scans past VRAM/RAM blocks to prefetch Disk."""
    torch.manual_seed(1460)
    # 6 blocks x 16 KiB (64x64 f32) = 96 KiB total; pinned RAM budget = 48 KiB (3 blocks):
    # 2 strided cached blocks + 1 rolling prefetch block.
    block_bytes = 64 * 64 * 4
    ref = nn.Module()
    ref.blocks = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in range(6)])
    ckpt = tmp_path / "strided_prefetch.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    x = torch.randn(2, 64)
    expected = x
    for blk in ref.blocks:
        expected = blk(expected)

    rt = GpuRuntime.create_fake()
    host = HostStore(
        rt,
        max_pinned_bytes=3 * block_bytes,
        max_pageable_bytes=0,
        chunk_bytes=block_bytes,
    )
    with torch.device("meta"):
        shell = nn.Module()
        shell.blocks = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in range(6)])

    loader = ModelLoader(
        shell,
        SafetensorsIndex.open(ckpt),
        store=host,
        device="cpu",
        offload_blocks=(shell.blocks,),
        num_block_buffers=1,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    try:
        # Must pre-reserve all 3 pinned chunks (2 strided cached + 1 rolling Disk prefetch).
        assert host.stats.pinned_reserved_bytes == 3 * block_bytes

        # Pass 1: warm cached blocks and exercise rolling prefetch.
        out1 = x
        for blk in stream_blocks(shell.blocks, loader):
            out1 = blk(out1)
        torch.testing.assert_close(out1, expected)
        assert host.stats.pinned_reserved_bytes == 3 * block_bytes

        # Passes 2 and 3: cached strided blocks MUST stay in pinned RAM (no Belady thrash),
        # and Disk blocks must still read cleanly without evicting cached blocks.
        for _ in range(2):
            reads_before = host.stats.disk_reads
            hits_before = host.stats.pinned_hits
            out_next = x
            for blk in stream_blocks(shell.blocks, loader):
                out_next = blk(out_next)
            torch.testing.assert_close(out_next, expected)
            assert host.stats.disk_reads - reads_before <= 4
            assert host.stats.pinned_hits > hits_before
            assert host.stats.pinned_reserved_bytes == 3 * block_bytes
        assert host.stats.pinned_hits >= 4
    finally:
        loader.close()


def test_num_block_buffers_1_scan_ahead_vram_prefix_nonuniform_and_early_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scan-ahead skips VRAM-resident prefix blocks, handles non-uniform blocks, and cancels on break."""
    torch.manual_seed(1461)
    # 1. VRAM-resident prefix [0, 1] + offloaded [2, 3, 4, 5] with num_block_buffers=1:
    #    entering resident block 0 must already scan ahead to offloaded blocks [2..5].
    block_bytes = 64 * 64 * 4
    ref = nn.Module()
    ref.blocks = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in range(6)])
    ckpt = tmp_path / "vram_prefix.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    x = torch.randn(2, 64)
    expected = x
    for blk in ref.blocks:
        expected = blk(expected)

    host = HostStore(
        GpuRuntime.create_fake(),
        max_pinned_bytes=3 * block_bytes,
        max_pageable_bytes=0,
        chunk_bytes=block_bytes,
    )
    with torch.device("meta"):
        shell = nn.Module()
        shell.blocks = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in range(6)])
    loader = ModelLoader(
        shell, SafetensorsIndex.open(ckpt), store=host, device="cpu",
        offload_blocks=(shell.blocks,), num_block_buffers=1,
    )
    # Budget fits 2 resident blocks + 1 streaming buffer = 3 * block_bytes.
    loader.load(max_vram_bytes=3 * block_bytes)
    assert loader.num_resident_blocks == 2 and loader.num_streamed_blocks == 4

    seen_host_prefetches: list[tuple[int, ...]] = []
    clear_calls = 0
    streamer = loader._bound.blocks.stream_pool
    assert streamer is not None
    orig_prefetch_host = streamer._prefetch_host_blocks
    orig_guard = loader._guard

    class _SpyGuard:
        def clear_prefetch(self) -> None:
            nonlocal clear_calls
            clear_calls += 1
            orig_guard.clear_prefetch()

        def __getattr__(self, name: str) -> object:
            return getattr(orig_guard, name)

    def spy_prefetch(next_blocks, *, start=0, skip_block_id=None, plan):
        seen_host_prefetches.append(
            tuple(b.block_id for b in next_blocks[start:] if b.block_id != skip_block_id)
        )
        orig_prefetch_host(next_blocks, start=start, skip_block_id=skip_block_id, plan=plan)

    spy_guard = _SpyGuard()
    monkeypatch.setattr(streamer, "_prefetch_host_blocks", spy_prefetch)
    monkeypatch.setattr(loader, "_guard", spy_guard)
    try:
        h = x
        for i, blk in enumerate(stream_blocks(shell.blocks, loader)):
            if i == 0:
                # While computing resident block 0, scan-ahead already saw offloaded blocks 2..5!
                assert len(seen_host_prefetches) == 1 and len(seen_host_prefetches[0]) == 4
            h = blk(h)
        torch.testing.assert_close(h, expected)
        assert clear_calls == 0

        # Early break and exception must cancel abandoned background prefetch cleanly.
        for _blk in stream_blocks(shell.blocks, loader):
            break
        assert clear_calls == 1

        with pytest.raises(RuntimeError, match="abort-prefetch"):
            for i, blk in enumerate(stream_blocks(shell.blocks, loader)):
                _ = blk(x)
                if i == 2:
                    raise RuntimeError("abort-prefetch")
        assert clear_calls == 2
    finally:
        monkeypatch.undo()
        loader.close()


def test_num_block_buffers_1_nonuniform_blocks_prefetch_bounded_ram(tmp_path: Path) -> None:
    """Non-uniform HybridDit blocks with `num_block_buffers=1` stream cleanly within RAM budget."""
    torch.manual_seed(1462)
    ref_h = _HybridDit(dim=32, n_double=3, n_single=2)
    idx_h = _save_model_weights(ref_h, tmp_path / "nonuniform_1buf.safetensors")
    xh = torch.randn(2, 32)
    expected_h = ref_h(xh)
    host_h = HostStore(GpuRuntime.create_fake(), max_pinned_bytes=64 * 1024, max_pageable_bytes=0)
    with torch.device("meta"):
        shell_h = _HybridDit(dim=32, n_double=3, n_single=2)
    shell_h.rope_scale = ref_h.rope_scale.clone()
    loader_h = ModelLoader(
        shell_h, idx_h, store=host_h, device="cpu",
        offload_blocks=(shell_h.double_blocks, shell_h.single_blocks), num_block_buffers=1,
    )
    loader_h.load(max_vram_bytes=loader_h.min_vram_bytes)
    try:
        for _ in range(3):
            torch.testing.assert_close(shell_h(xh, loader=loader_h), expected_h)
        assert host_h.stats.pinned_reserved_bytes <= 64 * 1024
    finally:
        loader_h.close()


def test_eager_prefetch_skips_cold_and_cold_adapter_blocks_and_stages_pinned(tmp_path: Path) -> None:
    """#149: Eager `_prefetch_blocks` skips cold/cold-adapter blocks and stages warm pinned blocks."""
    torch.manual_seed(1490)
    ref = _HybridDit(dim=32, n_double=2, n_single=2)
    idx = _save_model_weights(ref, tmp_path / "issue149.safetensors")
    x = torch.randn(2, 32)
    expected = ref(x)

    # Cross-layout (`num_block_buffers=1`): entering double_blocks[0] while single_blocks[0] is
    # cold on disk must NOT read single_blocks[0] synchronously before yielding double_blocks[0].
    host = HostStore(GpuRuntime.create_fake(), max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _HybridDit(dim=32, n_double=2, n_single=2)
    shell.rope_scale = ref.rope_scale.clone()
    loader = ModelLoader(
        shell, idx, store=host, device="cpu",
        offload_blocks=(shell.double_blocks, shell.single_blocks), num_block_buffers=1,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    try:
        with use_block(shell.double_blocks[0], loader, prefetch=shell.single_blocks[0]):
            assert loader.block_stats.prefetches == 0 and loader.block_stats.misses == 1
        # Warm single_blocks[0] into pinned RAM, then evict its GPU slot via single_blocks[1].
        with use_block(shell.single_blocks[0], loader):
            _ = shell.single_blocks[0](x)
        with use_block(shell.single_blocks[1], loader):
            _ = shell.single_blocks[1](x)
        st_before = loader.block_stats
        with use_block(shell.double_blocks[0], loader, prefetch=shell.single_blocks[0]):
            assert loader.block_stats.prefetches == st_before.prefetches + 1
        with use_block(shell.single_blocks[0], loader):
            # Both double_blocks[0] (already in its GPU slot) and prefetched single_blocks[0] hit!
            assert loader.block_stats.hits == st_before.hits + 2

        # Cold file-backed LoRA adapter on warm pinned base weights must also skip eager GPU prefetch.
        lora_path = tmp_path / "issue149_lora.safetensors"
        save_file(
            {
                "single_blocks.0.fc1.lora_A.weight": torch.randn(4, 32) * 0.05,
                "single_blocks.0.fc1.lora_B.weight": torch.randn(32, 4) * 0.05,
            },
            lora_path,
        )
        lora_idx = SafetensorsIndex.open(lora_path)
        loader.set_adapters([Adapter({k: lora_idx[k] for k in lora_idx})], [1.0])
        st_lora = loader.block_stats
        with use_block(shell.double_blocks[0], loader, prefetch=shell.single_blocks[0]):
            assert loader.block_stats.prefetches == st_lora.prefetches
        loader.set_adapters([])
        torch.testing.assert_close(shell(x, loader=loader), expected)
    finally:
        loader.close()


def test_eager_prefetch_skips_pageable_ram_blocks(tmp_path: Path) -> None:
    """#149: Eager `_prefetch_blocks` skips blocks cached only in pageable RAM (sync H2D path)."""
    torch.manual_seed(1491)
    ref = _HybridDit(dim=32, n_double=2, n_single=2)
    idx = _save_model_weights(ref, tmp_path / "issue149_pg.safetensors")
    x = torch.randn(2, 32)
    expected = ref(x)

    host_pg = HostStore(GpuRuntime.create_fake(), max_pinned_bytes=0, max_pageable_bytes=64 * 1024 * 1024)
    with torch.device("meta"):
        shell_pg = _HybridDit(dim=32, n_double=2, n_single=2)
    shell_pg.rope_scale = ref.rope_scale.clone()
    loader_pg = ModelLoader(
        shell_pg, idx, store=host_pg, device="cpu",
        offload_blocks=(shell_pg.double_blocks, shell_pg.single_blocks), num_block_buffers=2,
    )
    loader_pg.load(max_vram_bytes=loader_pg.min_vram_bytes)
    try:
        torch.testing.assert_close(shell_pg(x, loader=loader_pg), expected)
        assert host_pg.stats.num_pageable_entries > 0 and host_pg.stats.num_pinned_entries == 0
        st_pg = loader_pg.block_stats
        torch.testing.assert_close(shell_pg(x, loader=loader_pg), expected)
        assert loader_pg.block_stats.prefetches == st_pg.prefetches
    finally:
        loader_pg.close()


def test_eager_prefetch_toctou_rollback_preserves_buffer_and_num_buffers_2_skips_cold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#149: TOCTOU miss rolls back buffer without clobbering `current_key`; `num_block_buffers=2` skips cold."""
    torch.manual_seed(1492)
    ref = _HybridDit(dim=32, n_double=3, n_single=2)
    idx = _save_model_weights(ref, tmp_path / "issue149_toctou.safetensors")
    x = torch.randn(2, 32)
    host = HostStore(GpuRuntime.create_fake(), max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _HybridDit(dim=32, n_double=3, n_single=2)
    shell.rope_scale = ref.rope_scale.clone()
    loader = ModelLoader(
        shell, idx, store=host, device="cpu",
        offload_blocks=(shell.double_blocks, shell.single_blocks), num_block_buffers=2,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    try:
        # 1. Cold `num_block_buffers=2`: yielding double_blocks[0] must NOT prefetch cold double_blocks[1].
        for index, blk in enumerate(stream_blocks(shell.double_blocks, loader)):
            if index == 0:
                assert loader.block_stats.prefetches == 0 and loader.block_stats.misses == 1
            _ = blk(x)
            break

        # 2. Simulate concurrent multi-GPU TOCTOU eviction between `is_all_pinned` (True) and
        #    `_transfer_batch_to_gpu(..., pinned_only=True)` (returns None): `current_key` stays a hit!
        with use_block(shell.double_blocks[0], loader):
            pass
        with use_block(shell.double_blocks[1], loader):
            pass
        st_before = loader.block_stats
        orig_transfer = host._transfer_batch_to_gpu
        monkeypatch.setattr(host, "_is_all_pinned", lambda _ids: True)
        monkeypatch.setattr(
            host,
            "_transfer_batch_to_gpu",
            lambda *a, **k: None if k.get("pinned_only") else orig_transfer(*a, **k),
        )
        with use_block(shell.double_blocks[0], loader, prefetch=shell.double_blocks[2]):
            pass
        monkeypatch.undo()
        assert loader.block_stats.prefetches == st_before.prefetches
        assert loader.block_stats.evictions == st_before.evictions
        # double_blocks[1] was NOT evicted from its GPU buffer -> still a cache hit!
        hits_after = loader.block_stats.hits
        with use_block(shell.double_blocks[1], loader):
            pass
        assert loader.block_stats.hits == hits_after + 1
    finally:
        loader.close()


def test_eager_prefetch_protects_buffered_hit_and_active_value_adapter(tmp_path: Path) -> None:
    """#149: Protects buffered blocks evicted from host RAM and stages active `value` replacements."""
    torch.manual_seed(1493)
    ref = _HybridDit(dim=32, n_double=3, n_single=2)
    idx = _save_model_weights(ref, tmp_path / "issue149_edge.safetensors")

    host = HostStore(GpuRuntime.create_fake(), max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _HybridDit(dim=32, n_double=3, n_single=2)
        shell_warmer = _HybridDit(dim=32, n_double=3, n_single=2)
    shell.rope_scale, shell_warmer.rope_scale = ref.rope_scale.clone(), ref.rope_scale.clone()
    loader = ModelLoader(
        shell, idx, store=host, device="cpu",
        offload_blocks=(shell.double_blocks, shell.single_blocks), num_block_buffers=2,
    )
    warmer = ModelLoader(
        shell_warmer, idx, store=host, device="cpu",
        offload_blocks=(shell_warmer.double_blocks, shell_warmer.single_blocks), num_block_buffers=1,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    warmer.load(max_vram_bytes=warmer.min_vram_bytes)
    try:
        # 1. Self-eviction guard when `prefetch=[b1, b2]` has `b1` already in a GPU buffer (evicted
        #    from host pinned RAM) and `b2` warm in pinned RAM: `b2` MUST NOT evict `b1`!
        with use_block(shell.double_blocks[0], loader), use_block(shell.double_blocks[1], loader):
            pass
        host.clear_idle()
        with use_block(shell_warmer.double_blocks[2], warmer):
            pass
        st_before = loader.block_stats
        with use_block(
            shell.double_blocks[0], loader, prefetch=[shell.double_blocks[1], shell.double_blocks[2]]
        ):
            pass
        assert loader.block_stats.prefetches == st_before.prefetches
        assert loader.block_stats.evictions == st_before.evictions
        hits_before = loader.block_stats.hits
        with use_block(shell.double_blocks[1], loader):
            pass
        assert loader.block_stats.hits == hits_before + 1

        # 2. Complete-`value` adapter replacement: active replacement warm in pinned RAM while
        #    replaced base weight is cold on disk must STILL eager-prefetch cleanly!
        repl_path = tmp_path / "issue149_value_repl.safetensors"
        repl_w = torch.randn_like(ref.single_blocks[0].fc1.weight)
        save_file({"single_blocks.0.fc1.weight": repl_w}, repl_path)
        repl_idx = SafetensorsIndex.open(repl_path)
        loader.set_adapters(
            [Adapter(values={"single_blocks.0.fc1.weight": repl_idx["single_blocks.0.fc1.weight"]})]
        )
        host.clear_idle()
        with use_block(shell.single_blocks[0], loader):
            torch.testing.assert_close(shell.single_blocks[0].fc1.weight.data, repl_w)
        assert loader._bound.blocks.stream_pool is not None
        loader._bound.blocks.stream_pool.invalidate_idle_buffers()
        st_val = loader.block_stats
        with use_block(shell.double_blocks[0], loader, prefetch=shell.single_blocks[0]):
            assert loader.block_stats.prefetches == st_val.prefetches + 1
        with use_block(shell.single_blocks[0], loader):
            assert loader.block_stats.hits == st_val.hits + 1
            torch.testing.assert_close(shell.single_blocks[0].fc1.weight.data, repl_w)
    finally:
        warmer.close()
        loader.close()


def test_eager_block_with_lora_batches_into_single_transfer_and_atomic_toctou(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Block + LoRA eager staging batches base + adapter entries into 1 FFI transfer (atomic TOCTOU)."""
    torch.manual_seed(1494)
    ref = _HybridDit(dim=32, n_double=3, n_single=2)
    idx = _save_model_weights(ref, tmp_path / "issue149_post_toctou_base.safetensors")
    x = torch.randn(2, 32)
    out_dim, in_dim = ref.double_blocks[2].fc1.weight.shape
    lora_a, lora_b = torch.randn(4, in_dim) * 0.05, torch.randn(out_dim, 4) * 0.05
    lora_path = tmp_path / "issue149_post_toctou.safetensors"
    save_file(
        {"double_blocks.2.fc1.lora_A.weight": lora_a, "double_blocks.2.fc1.lora_B.weight": lora_b},
        lora_path,
    )
    lora_idx = SafetensorsIndex.open(lora_path)

    host = HostStore(GpuRuntime.create_fake(), max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _HybridDit(dim=32, n_double=3, n_single=2)
    shell.rope_scale = ref.rope_scale.clone()
    loader = ModelLoader(
        shell, idx, store=host, device="cpu",
        offload_blocks=(shell.double_blocks, shell.single_blocks), num_block_buffers=2,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    try:
        # 1. Eager miss with LoRA issues EXACTLY 1 batched `_transfer_batch_to_gpu` call (base + A + B).
        loader.set_adapters([Adapter({k: lora_idx[k] for k in lora_idx})], [1.0])
        orig_transfer = host._transfer_batch_to_gpu
        batch_sizes: list[int] = []
        monkeypatch.setattr(
            host,
            "_transfer_batch_to_gpu",
            lambda eids, *a, **k: (batch_sizes.append(len(eids)), orig_transfer(eids, *a, **k))[1],
        )
        with use_block(shell.double_blocks[2], loader):
            out = shell.double_blocks[2](x)
        monkeypatch.undo()
        assert len(batch_sizes) == 1 and batch_sizes[0] > 2
        ref.double_blocks[2].fc1.weight.data.addmm_(lora_b, lora_a)
        torch.testing.assert_close(out, ref.double_blocks[2](x))

        # 2. Concurrent `pinned_only=True` TOCTOU miss on block+LoRA prefetch returns None before
        #    writing any bytes -> victim buffer (`double_blocks[1]`) stays an intact cache hit!
        with use_block(shell.double_blocks[0], loader), use_block(shell.double_blocks[1], loader):
            pass
        pinned_calls = 0

        def fail_pinned(*args: object, **kwargs: object) -> object:
            nonlocal pinned_calls
            if kwargs.get("pinned_only"):
                pinned_calls += 1
                return None
            return orig_transfer(*args, **kwargs)  # type: ignore[arg-type]

        st_before = loader.block_stats
        monkeypatch.setattr(host, "_is_all_pinned", lambda _ids: True)
        monkeypatch.setattr(host, "_transfer_batch_to_gpu", fail_pinned)
        with use_block(shell.double_blocks[0], loader, prefetch=shell.double_blocks[2]):
            pass
        monkeypatch.undo()
        assert pinned_calls == 1 and not loader._bound.blocks.has_active_stream
        assert (loader.block_stats.prefetches, loader.block_stats.evictions) == (
            st_before.prefetches, st_before.evictions
        )
        hits_before = loader.block_stats.hits
        with use_block(shell.double_blocks[1], loader):
            _ = shell.double_blocks[1](x)
        assert loader.block_stats.hits == hits_before + 1
    finally:
        loader.close()


def _make_hybrid_capture_loader() -> tuple[GpuRuntime, HostStore, nn.Module, nn.Module, ModelLoader[nn.Module]]:
    rt, host = _fake_host()

    class _Hybrid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.prefix = nn.ModuleList([nn.Linear(16, 16, bias=False)])
            self.tail = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(2)])
            self.requires_grad_(False)

    ref = _Hybrid()
    sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    with torch.device("meta"):
        shell = _Hybrid()
    loader = ModelLoader(
        shell, sd, store=host, device="cpu",
        offload_blocks=(*shell.prefix, *shell.tail), num_block_buffers=1,
    )
    loader.load(max_vram_bytes=2 * 16 * 16 * 4)
    assert loader.num_resident_blocks == 1 and loader.num_streamed_blocks == 2
    return rt, host, ref, shell, loader


def test_block_stream_capture_scope_isolation_does_not_wait_uncaptured_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hybrid capture prefix scope invalidates idle buffers and skips uncaptured ready_event wait."""
    import piper_loader._block_stream as bs_mod
    from piper_loader._block_stream import _CaptureState

    _, host, _, shell, loader = _make_hybrid_capture_loader()
    pool = loader._bound.blocks.stream_pool
    assert pool is not None
    x = torch.randn(2, 16)
    try:
        pool._capture_state = _CaptureState.CAPTURED
        with use_block(shell.tail[0], loader):  # type: ignore[index]
            _ = shell.tail[0](x)  # type: ignore[index]
        buf0 = next(iter(pool._buffers_by_layout.values()))[0]
        assert buf0.current_key is not None

        waited_events: list[object] = []

        class _FakeStream:
            def __init__(self, handle: int) -> None:
                self.cuda_stream = handle

            def wait_event(self, ev: object) -> None:
                waited_events.append(ev)

        class _FakeEvent:
            def record(self, _stream: object) -> None:
                pass

        fake_compute, fake_copy = _FakeStream(101), _FakeStream(202)
        with monkeypatch.context() as mp:
            mp.setattr(pool._streams, "_cuda", (fake_copy, _FakeEvent()))
            mp.setattr(buf0, "ready_event", _FakeEvent())
            mp.setattr(bs_mod, "is_current_stream_capturing", lambda _rt, _dev: True)
            mp.setattr(host.runtime, "is_stream_capturing", lambda handle: handle == 101)
            mp.setattr(torch.cuda, "current_stream", lambda _dev=None: fake_compute)
            pool.enter_stream_scope()
            assert buf0.current_key is None
            buf0.current_key = (999, 0)
            pool.exit_stream_scope(exception_active=False)
            assert waited_events == [] and buf0.current_key is None
    finally:
        loader.close()


def test_block_stream_fake_capture_epochs_and_single_capture_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Back-to-back standalone use_block() captures miss in Capture 2; same capture stays a hit."""
    from piper_loader._block_stream import _CaptureState

    rt, host, ref, shell, loader = _make_hybrid_capture_loader()
    pool = loader._bound.blocks.stream_pool
    assert pool is not None and pool._mailbox is not None
    x = torch.randn(2, 16)
    epoch_box = [0]
    orig_get_fake_stats = host.runtime._get_fake_stats
    modes = (False, True)

    try:
        for use_native in modes:
            pool.invalidate_idle_buffers(clear_readers=True)
            pool._capture_state, pool._capture_epoch = _CaptureState.IDLE, None
            mb = pool._mailbox
            assert mb is not None
            fetch_calls, orig_fetch = [0], mb.fetch_segmented_stage
            with monkeypatch.context() as mp:
                mp.setattr(
                    mb,
                    "fetch_segmented_stage",
                    lambda *a, _f=orig_fetch, _c=fetch_calls, **kw: (_c.__setitem__(0, _c[0] + 1), _f(*a, **kw))[1],
                )
                if not use_native:
                    mp.setattr(
                        host.runtime,
                        "_get_fake_stats",
                        lambda: {**orig_get_fake_stats(), "capture_epochs": epoch_box[0]},
                    )
                epoch_box[0] += 1
                rt._raw.set_fake_capturing(True)
                try:
                    for idx in (0, 1):
                        with use_block(shell.tail[idx], loader):  # type: ignore[index]
                            torch.testing.assert_close(shell.tail[idx](x), ref.tail[idx](x))  # type: ignore[index]
                finally:
                    rt._raw.set_fake_capturing(False)
                assert fetch_calls[0] == 2

                epoch_box[0] += 1
                rt._raw.set_fake_capturing(True)
                try:
                    with use_block(shell.tail[1], loader):  # type: ignore[index]
                        torch.testing.assert_close(shell.tail[1](x), ref.tail[1](x))  # type: ignore[index]
                    assert fetch_calls[0] == 3
                    hits_before = loader.block_stats.hits
                    for blk in stream_blocks((shell.tail[1], shell.tail[0]), loader):  # type: ignore[index]
                        _ = blk(x)
                    assert loader.block_stats.hits == hits_before + 1
                finally:
                    rt._raw.set_fake_capturing(False)
    finally:
        loader.close()


def _make_meta_and_concrete_loader() -> tuple[GpuRuntime, HostStore, nn.Module, ModelLoader[nn.Module]]:
    rt, host = _fake_host(max_pinned_bytes=2 << 20, max_pageable_bytes=0)

    class _MetaAndConcrete(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(16, 16, bias=False)
            self.blocks = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(3)])
            self.requires_grad_(False)

    weights = {
        "head.weight": torch.eye(16, dtype=torch.bfloat16),
        "blocks.0.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "blocks.1.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "blocks.2.weight": None,
    }
    with torch.device("meta"):
        shell = _MetaAndConcrete().to(dtype=torch.bfloat16)
    loader = ModelLoader(
        shell, weights, store=host, device="cpu", offload_blocks=(shell.blocks,), num_block_buffers=1
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.num_resident_blocks == 0 and loader.num_streamed_blocks == 3
    return rt, host, shell, loader


def test_block_stream_capture_guards_and_fast_copy_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture guards reject step-boundary mutations; unadapted blocks skip copy context."""
    rt, _, shell, loader = _make_meta_and_concrete_loader()
    pool = loader._bound.blocks.stream_pool
    assert pool is not None
    try:
        rt._raw.set_fake_capturing(True)
        try:
            for fn in (
                lambda: loader.load(max_vram_bytes=None),
                lambda: loader.set_adapters([]),
                loader.unload,
                loader.close,
            ):
                with pytest.raises(RuntimeError, match="during CUDA/HIP Graph capture"):
                    fn()
            assert loader.is_loaded and not loader.is_closed
        finally:
            rt._raw.set_fake_capturing(False)

        ad_lora = Adapter(
            {
                "blocks.2.lora_A.weight": torch.randn(2, 16, dtype=torch.bfloat16),
                "blocks.2.lora_B.weight": torch.randn(16, 2, dtype=torch.bfloat16),
            }
        )
        loader.set_adapters([ad_lora], [1.0])
        copy_ctx_calls = [0]
        orig_enter = pool._enter_copy_context
        with monkeypatch.context() as mp:
            mp.setattr(
                pool,
                "_enter_copy_context",
                lambda stream: (copy_ctx_calls.__setitem__(0, copy_ctx_calls[0] + 1), orig_enter(stream))[1],
            )
            with use_block(shell.blocks[0], loader):  # type: ignore[index]
                _ = shell.blocks[0](torch.randn(2, 16, dtype=torch.bfloat16))  # type: ignore[index]
        assert copy_ctx_calls[0] == 0
    finally:
        loader.close()


def test_block_stream_synthesized_meta_adapter_keep_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture retains synthesized LoRA and quantized `values=` tensors for `is_meta` weights."""
    from piper_kernels.weights import ConvRotInt8Tensor

    rt, _, shell, loader = _make_meta_and_concrete_loader()
    pool = loader._bound.blocks.stream_pool
    assert pool is not None
    try:
        ad_lora = Adapter(
            {
                "blocks.2.lora_A.weight": torch.randn(2, 16, dtype=torch.bfloat16),
                "blocks.2.lora_B.weight": torch.randn(16, 2, dtype=torch.bfloat16),
            }
        )
        q_w = ConvRotInt8Tensor.from_hp(torch.randn(16, 16, dtype=torch.bfloat16), group_size=16)
        ad_quant = Adapter(values={"blocks.2.weight": q_w})
        for adapter, expect_quant in ((ad_lora, False), (ad_quant, True)):
            loader.set_adapters([adapter], [1.0])
            assert pool._mailbox is not None
            kept: list[object] = []
            orig_keep = pool._mailbox.register_keep_alive
            with monkeypatch.context() as mp:
                mp.setattr(
                    pool._mailbox,
                    "register_keep_alive",
                    lambda objs, _k=kept, _o=orig_keep: (_k.extend(objs), _o(objs))[1],
                )
                rt._raw.set_fake_capturing(True)
                try:
                    with use_block(shell.blocks[2], loader):  # type: ignore[index]
                        if expect_quant:
                            assert any(isinstance(obj, ConvRotInt8Tensor) for obj in kept)
                        else:
                            w_ptr = shell.blocks[2].weight.data_ptr()  # type: ignore[index]
                            assert any(isinstance(o, torch.Tensor) and o.data_ptr() == w_ptr for o in kept)
                finally:
                    rt._raw.set_fake_capturing(False)
    finally:
        loader.close()


def test_block_stream_open_mailbox_rollback_and_unloaded_ticket_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed open_mailbox preserves active_plan; unloaded set_adapters drains tickets."""
    _, _, shell, loader = _make_meta_and_concrete_loader()
    pool = loader._bound.blocks.stream_pool
    assert pool is not None
    try:
        old_plan = pool.active_plan
        ad_next = Adapter({"head.weight": torch.ones(16, 16, dtype=torch.bfloat16)})
        with monkeypatch.context() as mp:
            mp.setattr(
                pool,
                "_register_mailbox_stages",
                lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected stage boom")),
            )
            with pytest.raises(RuntimeError, match="injected stage boom"):
                loader.set_adapters([ad_next], [1.0])
        assert pool.active_plan is old_plan
        with monkeypatch.context() as mp:
            mp.setattr(
                loader._bound.blocks,
                "_refresh_resident_adapters",
                lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("root cause refresh fail")),
            )
            with pytest.raises(ValueError, match="root cause refresh fail"):
                loader.set_adapters([ad_next], [1.0])
        assert pool.has_open_mailbox and pool.active_plan is old_plan

        good_lora = Adapter(
            {
                "blocks.1.lora_A.weight": torch.randn(2, 16, dtype=torch.bfloat16),
                "blocks.1.lora_B.weight": torch.randn(16, 2, dtype=torch.bfloat16),
            }
        )
        loader.set_adapters([good_lora], [1.0])
        for blk in (shell.blocks[1], shell.blocks[0], shell.blocks[1]):  # type: ignore[index]
            with use_block(blk, loader):
                pass
        assert loader._guard.has_pending_tickets()
        with monkeypatch.context() as mp:
            mp.setattr(
                loader._bound.blocks,
                "_drain_streams",
                lambda **_kw: (_ for _ in ()).throw(RuntimeError("transient sync fail")),
            )
            with pytest.raises(RuntimeError, match="transient sync fail"):
                loader.unload()
        assert not loader.is_loaded and loader._guard.has_pending_tickets()
        loader.set_adapters([])
        assert not loader._guard.has_pending_tickets()
    finally:
        loader.close()


def test_block_stream_capture_stage_error_joins_copy_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mid-capture `_stage_buffer` exception joins forked `copy_stream` onto `compute_stream`."""
    import contextlib

    rt, _, shell, loader = _make_meta_and_concrete_loader()
    pool = loader._bound.blocks.stream_pool
    assert pool is not None
    recorded: list[object] = []
    waited: list[object] = []

    class _MockStream:
        def __init__(self, handle: int) -> None:
            self.cuda_stream = handle

        def wait_event(self, ev: object) -> None:
            waited.append(ev)

    class _MockEvent:
        def record(self, stream: object) -> None:
            recorded.append(stream)

    try:
        bad_delta = Adapter({"blocks.1.weight": torch.randn(1, 16, 16, dtype=torch.bfloat16)})
        loader.set_adapters([bad_delta], [1.0])
        buf = next(iter(pool._buffers_by_layout.values()))[0]
        mock_copy, mock_compute, mock_ready = _MockStream(55), _MockStream(66), _MockEvent()
        with monkeypatch.context() as mp:
            mp.setattr(pool._streams, "_cuda", (mock_copy, _MockEvent()))
            mp.setattr(buf, "ready_event", mock_ready)
            mp.setattr(torch.cuda, "current_stream", lambda _dev=None: mock_compute)
            mp.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
            rt._raw.set_fake_capturing(True)
            try:
                with pytest.raises(ValueError, match="would expand target shape"), use_block(
                    shell.blocks[1], loader  # type: ignore[index]
                ):
                    pass
            finally:
                rt._raw.set_fake_capturing(False)
        assert recorded == [mock_copy] and waited == [mock_ready]
    finally:
        loader.close()


def test_block_stream_resident_prefix_active_scope_and_meta_adapter_mailbox_sizing() -> None:
    """`has_active_stream()` covers resident prefixes, and `open_mailbox()` sizes meta-only adapter entries."""
    _, _, _, shell, loader = _make_hybrid_capture_loader()
    pool = loader._bound.blocks.stream_pool
    assert pool is not None
    try:
        # 1. During resident-prefix iteration inside stream_blocks(), has_active_stream() is True.
        for blk in stream_blocks((shell.prefix[0], shell.tail[0]), loader):  # type: ignore[index]
            assert pool.has_active_stream()
            with pytest.raises(RuntimeError, match="while a streamed block is active"):
                loader.unload()
            if blk is shell.prefix[0]:  # type: ignore[index]
                break  # triggers GeneratorExit; must exit stream scope cleanly
        assert not pool.has_active_stream()
    finally:
        loader.close()

    # 2. Offloaded meta block with a large adapter value sizes mailbox segments from adapter entry bytes.
    _, host = _fake_host(max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    class _MetaAndTiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                [nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False), nn.Linear(256, 256, bias=False)]
            )
            self.requires_grad_(False)

    with torch.device("meta"):
        meta_shell = _MetaAndTiny().to(dtype=torch.float32)
    with ModelLoader(
        meta_shell,
        {
            "blocks.0.weight": torch.ones(4, 4, dtype=torch.float32),
            "blocks.1.weight": torch.ones(4, 4, dtype=torch.float32),
            "blocks.2.weight": None,
        },
        store=host,
        device="cpu",
        offload_blocks=(meta_shell.blocks,),
        num_block_buffers=1,
    ) as meta_loader:
        meta_loader.load(max_vram_bytes=meta_loader.min_vram_bytes)
        meta_pool = meta_loader._bound.blocks.stream_pool
        assert meta_pool is not None and meta_pool.has_open_mailbox
        assert meta_pool._mailbox_segment_bytes == 64  # base blocks are 4*4*4 = 64B each
        big_val = torch.randn(256, 256, dtype=torch.float32)  # 262_144 bytes
        meta_loader.set_adapters([Adapter(values={"blocks.2.weight": big_val})], [1.0])
        assert meta_pool._mailbox_segment_bytes == big_val.nbytes

