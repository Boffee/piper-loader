"""Contract tests for module-first `ModelLoader`, `stream_blocks()`, `use_block()`, compile, and multi-GPU."""

from __future__ import annotations

import gc
import os
import threading
import weakref
from pathlib import Path

import pytest
import torch
from torch import nn

from piper_loader import (
    Adapter,
    CheckpointError,
    GpuRuntime,
    WeightStore,
    ModelLoader,
    QuantizedSpec,
    SafetensorsIndex,
    TableStats,
    lookup_rows,
    stream_blocks,
    stream_rows,
    use_block,
)
from tests._helpers import GPU, MULTI_GPU, make_fake_host as _fake_host, save_file, transfer_one


class _FeedForwardBlock(nn.Module):
    def __init__(self, dim: int, hidden: int | None = None, *, opt_bias: bool = False) -> None:
        super().__init__()
        h = dim if hidden is None else hidden
        self.fc1 = nn.Linear(dim, h, bias=False)
        self.fc2 = nn.Linear(h, dim, bias=False)
        if opt_bias:
            self.extra_bias = nn.Parameter(torch.empty(dim, device="meta"), requires_grad=False)
        else:
            self.extra_bias = None
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc2(torch.relu(self.fc1(x)))
        if self.extra_bias is not None and self.extra_bias.device.type != "meta":
            out = out + self.extra_bias
        return out


class _HybridDit(nn.Module):
    def __init__(self, dim: int = 16, n_double: int = 3, n_single: int = 3) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim, bias=False)
        self.double_blocks = nn.ModuleList(
            [_FeedForwardBlock(dim, dim * 2) for _ in range(n_double)]
        )
        self.single_blocks = nn.ModuleList([_FeedForwardBlock(dim, dim) for _ in range(n_single)])
        self.head = nn.Linear(dim, dim, bias=False)
        # Unbound buffer (e.g. precomputed RoPE table) that ModelLoader must leave untouched.
        self.register_buffer("rope_scale", torch.full((1, dim), 0.75))
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor, loader: ModelLoader | None = None) -> torch.Tensor:
        with use_block(self.embed, loader):
            h = self.embed(x) * self.rope_scale
        for blk in stream_blocks(self.double_blocks, loader, prefetch=self.single_blocks):
            h = h + blk(h)
        for blk in stream_blocks(self.single_blocks, loader, prefetch=self.head):
            h = h + blk(h)
        with use_block(self.head, loader):
            return self.head(h)


def _save_model_weights(model: nn.Module, path: Path, extra: dict[str, torch.Tensor] | None = None) -> SafetensorsIndex:
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k != "rope_scale"}
    if extra:
        sd.update(extra)
    save_file(sd, path)
    return SafetensorsIndex.open(path)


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
    assert "rope_scale" not in loader.bound_names
    assert "moe.experts.0.w" not in loader.bound_names

    # Unloaded forward fails loudly instead of hitting meta tensors.
    with pytest.raises(RuntimeError, match="not loaded"):
        shell(x, loader=loader)

    # 1) Hybrid budget: pin 3 double blocks, stream remaining 3 single blocks.
    # K=3 needs: resident(2048) + 3*double(12288) + 2*single_slots(4096) = 18432 B.
    assert loader.load(vram_bytes=18432) is loader
    assert loader.is_loaded and loader.is_offloaded
    assert loader.num_resident_blocks == 3  # all 3 double_blocks pinned!
    assert loader.num_streamed_blocks == 3  # all 3 single_blocks streamed!
    assert shell.double_blocks[0].fc1.weight.device.type == "cpu"
    assert shell.single_blocks[0].fc1.weight.device.type == "meta"
    torch.testing.assert_close(shell(x, loader=loader), expected, rtol=1e-5, atol=1e-5)
    # Cross-list boundary prefetch (double_blocks[2] -> single_blocks[0]) + intra-list prefetches!
    assert loader.block_stats.prefetches >= 3
    assert loader.block_stats.hits >= 3

    # 2) Shrink budget to min_vram_bytes -> streams all 6 blocks; embed & head stay resident!
    #    Strict cap rejects budgets below min_vram_bytes (including 0) without disturbing state.
    with pytest.raises(ValueError, match="below minimum required"):
        loader.set_vram_bytes(0)
    with pytest.raises(ValueError, match="below minimum required"):
        loader.set_vram_bytes(loader.min_vram_bytes - 1)
    assert loader.num_resident_blocks == 3
    loader.set_vram_bytes(loader.min_vram_bytes)
    assert loader.num_resident_blocks == 0
    assert loader.num_streamed_blocks == 6
    assert loader.vram_bytes == loader.min_vram_bytes
    assert shell.embed.weight.device.type == "cpu"
    assert shell.head.weight.device.type == "cpu"
    assert shell.double_blocks[0].fc1.weight.device.type == "meta"
    torch.testing.assert_close(shell(x, loader=loader), expected, rtol=1e-5, atol=1e-5)

    # 3) Grow back to all-resident from pinned RAM RAM with 0 additional disk reads!
    reads_before = host.stats.disk_reads
    loader.set_vram_bytes(None)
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
    loader.load(vram_bytes=7168)
    assert loader.num_resident_blocks == 1
    assert loader.num_streamed_blocks == 3
    torch.testing.assert_close(shell(x, loader=loader), base_out, rtol=1e-5, atol=1e-5)

    # Apply adapter in hybrid mode -> updates resident embed, pinned blocks.0, and streamed blocks.3.
    # Also verify streaming meta materialization succeeds inside torch.inference_mode().
    loader.set_adapters([adapter], [1.0])
    with torch.inference_mode():
        torch.testing.assert_close(shell(x, loader=loader), lora_out, rtol=1e-5, atol=1e-5)

    # Grow budget while adapter is active -> newly pinned blocks keep merged adapter weights!
    loader.set_vram_bytes(None)
    assert not loader.is_offloaded
    torch.testing.assert_close(shell(x, loader=loader), lora_out, rtol=1e-5, atol=1e-5)

    # Shrink back to streaming and clear adapter -> streamed meta slot resets cleanly to meta!
    loader.set_vram_bytes(loader.min_vram_bytes)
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
    loader.load(vram_bytes=loader.min_vram_bytes)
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

    # Re-loading serves BOTH weights from warm WeightStore RAM with 0 disk reads!
    reads_before = host.stats.disk_reads
    loader.load(vram_bytes=None)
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
    sd_loader.load(vram_bytes=None)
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


def test_stream_rejects_one_shot_next_iterator_and_prefetch_reserves_slot(tmp_path: Path) -> None:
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
    loader.load(vram_bytes=loader.min_vram_bytes)

    # One-shot generator passed to `prefetch=` must be rejected loudly without consuming block 0.
    gen = (b for b in ref.single_blocks)
    with pytest.raises(TypeError, match="one-shot iterators"):
        list(stream_blocks(ref.double_blocks, loader, prefetch=gen))  # type: ignore[arg-type]
    assert list(gen) == list(ref.single_blocks)

    # While a prefetch transfer is in flight (GIL released), another thread MUST NOT treat
    # the staging slot as a cache hit or evict it, and unload() must reject as active.
    started = threading.Event()
    release = threading.Event()
    orig_transfer_batch = host._transfer_batch_to_gpu

    def blocking_transfer_batch(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5.0)
        return orig_transfer_batch(*args, **kwargs)

    host._transfer_batch_to_gpu = blocking_transfer_batch  # type: ignore[method-assign]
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
        # Single slot is reserved mid-prefetch: entering block 0 must NOT hit ticket 0,
        # entering block 1 must NOT evict it, and unload() must refuse.
        with pytest.raises(RuntimeError, match="No idle GPU streaming slot"):
            with use_block(ref.double_blocks[0], loader):
                pass
        with pytest.raises(RuntimeError, match="No idle GPU streaming slot"):
            with use_block(ref.double_blocks[1], loader):
                pass
        with pytest.raises(RuntimeError, match="while a streamed block is active"):
            loader.unload()
    finally:
        release.set()
        t.join(timeout=5.0)
        host._transfer_batch_to_gpu = orig_transfer_batch  # type: ignore[method-assign]

    assert not prefetch_err
    # Once prefetch finishes, entering block 0 hits the completed slot cleanly!
    with use_block(ref.double_blocks[0], loader):
        pass
    assert loader.block_stats.hits == 1


def test_prefetch_slot_claim_is_atomic_across_device_ctx(tmp_path: Path) -> None:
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
    loader.load(vram_bytes=loader.min_vram_bytes)

    from piper_loader import _blocks

    expected_w0 = idx["double_blocks.0.fc1.weight"].read_cpu()
    ctx_entered = threading.Event()
    ctx_release = threading.Event()
    orig_device_ctx = _blocks._device_ctx
    block_prefetch_thread = threading.local()

    def gating_device_ctx(device: torch.device, *, enabled: bool = True):
        if getattr(block_prefetch_thread, "pause", False):
            ctx_entered.set()
            assert ctx_release.wait(timeout=5.0)
        return orig_device_ctx(device, enabled=enabled)

    _blocks._device_ctx = gating_device_ctx
    racer_err: list[BaseException] = []

    def run_paused_prefetch() -> None:
        block_prefetch_thread.pause = True
        try:
            with use_block(ref.embed, loader, prefetch=ref.double_blocks[1]):
                pass
        except BaseException as exc:  # pragma: no cover - asserted empty
            racer_err.append(exc)

    racer = threading.Thread(target=run_paused_prefetch)
    racer.start()
    try:
        assert ctx_entered.wait(timeout=5.0)
        with use_block(ref.double_blocks[0], loader):
            ctx_release.set()
            racer.join(timeout=5.0)
            torch.testing.assert_close(ref.double_blocks[0].fc1.weight.data, expected_w0)
            with pytest.raises(RuntimeError, match="while a streamed block is active"):
                loader.unload()
    finally:
        ctx_release.set()
        racer.join(timeout=5.0)
        _blocks._device_ctx = orig_device_ctx
    assert not racer_err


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
    with pytest.raises(ValueError, match="vram_bytes"):
        loader.load(vram_bytes=-1)
    with pytest.raises(TypeError, match="vram_bytes"):
        loader.load(vram_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="below minimum required"):
        loader.load(vram_bytes=0)
    with pytest.raises(RuntimeError, match="not loaded"):
        loader.set_vram_bytes(loader.min_vram_bytes)

    loader.load(vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded
    # Invalid reload on an already-loaded loader must leave existing loaded state intact.
    with pytest.raises(ValueError, match="below minimum required"):
        loader.load(vram_bytes=loader.min_vram_bytes - 1)
    assert loader.is_loaded and loader.is_offloaded

    # Foreign module passed to use_block() rejected.
    with pytest.raises(ValueError, match="does not belong"), use_block(unrelated, loader):
        pass

    # Mutating lifecycle mid-stream rejected, and early break releases the active slot cleanly!
    for blk in stream_blocks(ref.double_blocks, loader):
        with pytest.raises(RuntimeError, match="while a streamed block is active"):
            loader.unload()
        with pytest.raises(RuntimeError, match="while a streamed block is active"):
            loader.set_vram_bytes(None)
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


def test_host_store_owns_ticket_rings_and_loaders_sync_only_own_tickets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TicketRing is internal to WeightStore; loaders share per-device rings and sync only own tickets."""
    import piper_loader

    assert not hasattr(piper_loader, "TicketRing") and not hasattr(piper_loader._core, "TicketRing")

    rt, host = _fake_host()
    with torch.device("meta"):
        m_a, m_b = (
            nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)),
            nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)),
        )
    sd_a = {"0.weight": torch.randn(8, 8), "1.weight": torch.randn(8, 8)}
    sd_b = {"0.weight": torch.randn(8, 8), "1.weight": torch.randn(8, 8)}

    with pytest.raises(TypeError, match="tickets"):
        ModelLoader(m_a, sd_a, store=host, device="cpu", tickets=None)  # type: ignore[call-arg]

    # Shared WeightStore assigns monotonic tickets across loaders on the same device.
    ldr_a = ModelLoader(
        m_a, sd_a, store=host, device="cpu", offload_blocks=(m_a[0], m_a[1]), num_block_buffers=1
    )
    ldr_b = ModelLoader(
        m_b, sd_b, store=host, device="cpu", offload_blocks=(m_b[0], m_b[1]), num_block_buffers=1
    )
    ldr_a.load(vram_bytes=ldr_a.min_vram_bytes)
    ldr_b.load(vram_bytes=ldr_b.min_vram_bytes)
    assert ldr_a.is_offloaded and ldr_b.is_offloaded

    x = torch.randn(2, 8)
    with use_block(m_a[0], ldr_a):
        _ = m_a[0](x)
    with use_block(m_b[0], ldr_b):
        _ = m_b[0](x)

    synced: list[tuple[int, object]] = []
    orig_sync = WeightStore._sync_ticket
    monkeypatch.setattr(
        WeightStore,
        "_sync_ticket",
        lambda self, ticket, *, device=None: (
            synced.append((ticket, device)),
            orig_sync(self, ticket, device=device),
        )[1],
    )

    # Unloading ldr_a syncs only ldr_a's own pending ticket (not ldr_b's higher ticket).
    ldr_a.unload()
    assert len(synced) == 1 and synced[0][0] > 0 and synced[0][1] == torch.device("cpu")
    tk_a = synced[0][0]

    # Reloading resident-only and unloading again performs zero extra _sync_ticket calls.
    synced.clear()
    ldr_a.load()
    assert len(synced) == 1
    synced.clear()
    ldr_a.unload()
    assert synced == []

    # Failed _sync_ticket during unload() still tears down GPU state and retains the failed ticket
    # so subsequent close() retries and drains it cleanly.
    ldr_b_tickets: list[int] = []
    monkeypatch.setattr(
        WeightStore,
        "_sync_ticket",
        lambda _self, ticket, *, device=None: (
            ldr_b_tickets.append(ticket),
            (_ for _ in ()).throw(RuntimeError("injected sync_ticket failure")),
        )[1],
    )
    with pytest.raises(RuntimeError, match="injected sync_ticket failure"):
        ldr_b.unload()
    assert not ldr_b.is_loaded and m_b[0].weight.device.type == "meta"
    assert len(ldr_b_tickets) == 1 and ldr_b_tickets[0] > tk_a

    synced.clear()
    monkeypatch.setattr(
        WeightStore,
        "_sync_ticket",
        lambda self, ticket, *, device=None: (
            synced.append((ticket, device)),
            orig_sync(self, ticket, device=device),
        )[1],
    )
    ldr_b.close()
    assert synced == [(ldr_b_tickets[0], torch.device("cpu"))]

    monkeypatch.undo()
    ldr_a.close()
    del ldr_a, ldr_b, host
    gc.collect()
    st = rt.fake_stats()
    assert st["events_created"] > 0 and st["events_created"] == st["events_destroyed"]


def test_failed_adapter_apply_still_tracks_and_drains_stamped_tickets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-merge exceptions in apply_param_plan still record earlier stamped tickets for unload()."""
    _, host = _fake_host()
    with torch.device("meta"):
        mod = nn.Sequential(nn.Linear(8, 1, bias=False))
    ldr = ModelLoader(mod, {"0.weight": torch.randn(1, 8)}, store=host, device="cpu").load()

    # Valid LoRA A/B shapes (rank 2 -> 4x8) that broadcast-expand (1, 8) inside _check_update_shape
    # *after* both A and B tensors are transferred via WeightStore.
    bad_lora = Adapter({"0.lora_A.weight": torch.randn(2, 8), "0.lora_B.weight": torch.randn(4, 2)})
    with pytest.raises(ValueError, match="would expand target shape"):
        ldr.set_adapters([bad_lora], [1.0])

    synced: list[int] = []
    orig_sync = host._sync_ticket
    monkeypatch.setattr(
        host,
        "_sync_ticket",
        lambda ticket, *, device=None: (synced.append(ticket), orig_sync(ticket, device=device))[1],
    )
    ldr.unload()
    assert len(synced) == 1 and synced[0] > 0
    monkeypatch.undo()
    ldr.close()


def test_register_cached_distinguishes_reopened_and_distinct_files_and_o1_unregister(
    tmp_path: Path,
) -> None:
    _, host = _fake_host()
    p1 = tmp_path / "a.safetensors"
    p2 = tmp_path / "b.safetensors"
    t1 = torch.full((4, 4), 1.0)
    t2 = torch.full((4, 4), 2.0)
    save_file({"w": t1}, p1)
    save_file({"w": t2}, p2)

    idx1a = SafetensorsIndex.open(p1)
    idx1b = SafetensorsIndex.open(p1)
    w1a = host._register_cached_file(idx1a["w"])
    w1b = host._register_cached_file(idx1b["w"])
    assert w1a == w1b  # Same OS file identity deduplicates even across separate opens!

    del idx1a, idx1b
    gc.collect()
    idx2 = SafetensorsIndex.open(p2)
    w2 = host._register_cached_file(idx2["w"])
    assert w2 != w1a  # Distinct file at identical offset never collides on recycled Python id()!
    dst = torch.empty_like(t2)
    transfer_one(host, w2, dst, stream=1)
    torch.testing.assert_close(dst, t2)

    # _unregister removes the cached entry so reading the old wid fails and re-registering yields a fresh wid.
    host._unregister(w1a)
    with pytest.raises(ValueError, match="unknown WeightId"):
        host._read_cpu_tensor(w1a, dtype=t1.dtype, shape=tuple(t1.shape))
    w1_re = host._register_cached_file(SafetensorsIndex.open(p1)["w"])
    assert w1_re != w1a
    torch.testing.assert_close(host._read_cpu_tensor(w1_re, dtype=t1.dtype, shape=tuple(t1.shape)), t1)


def test_set_adapters_recovers_resident_weights_and_stager_after_stager_restore_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If GraphStager restoration fails after resident refresh, retrying old adapters restores weights & stager."""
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
    ldr.load(vram_bytes=ldr.min_vram_bytes)
    assert ldr.is_offloaded

    new_head = torch.full((8, 8), 5.0)
    orig_open = ldr._blocks._stager.open
    fail_once = True

    def _boom_once(slot_bytes: int) -> bool:
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise RuntimeError("injected stager restore failure")
        return orig_open(slot_bytes)

    monkeypatch.setattr(ldr._blocks._stager, "open", _boom_once)
    with pytest.raises(RuntimeError, match="injected stager restore failure"):
        ldr.set_adapters([Adapter(values={"head.weight": new_head})], [1.0])

    # Retrying previous (empty) adapters must NOT no-op: it restores base resident weight and stager.
    ldr.set_adapters([])
    torch.testing.assert_close(shell.head.weight.data, base_head)
    assert ldr._blocks._stager.is_open
    ldr.close()


def test_quantized_layout_sig_separates_storage_shapes_and_meta_swap_and_failed_adapter_rollback(
    tmp_path: Path,
) -> None:
    """Verify Findings 2.2, 2.3, 2.4, and 2.5 on deterministic fake runtime."""

    from piper_kernels.weights import QuantizedWeight, WeightCapabilities

    class _FakeActiveTensor(QuantizedWeight):
        tensor_data_names = ("dense",)
        tensor_attribute_names = ()

        @staticmethod
        def __new__(cls, dense: torch.Tensor) -> _FakeActiveTensor:
            obj = torch.Tensor._make_wrapper_subclass(
                cls, tuple(dense.shape), dtype=dense.dtype, device=dense.device
            )
            obj.dense = dense
            return obj

        def _validate_storage_for_export(self) -> None:
            pass

    class _FakeQuantWrapper(QuantizedWeight):
        tensor_data_names = ("packed",)
        tensor_attribute_names = ()
        optional_tensor_attribute_names = ("fill",)

        @staticmethod
        def __new__(cls, packed: torch.Tensor, *, fill: float = 0.0) -> _FakeQuantWrapper:
            obj = torch.Tensor._make_wrapper_subclass(
                cls, tuple(packed.shape), dtype=packed.dtype, device=packed.device
            )
            obj.packed = packed
            obj.fill = fill
            return obj

        def _validate_storage_for_export(self) -> None:
            pass

        @property
        def capabilities(self) -> WeightCapabilities:
            return WeightCapabilities(direct_execution=True, addmm_update=False, add_update=False)

        def empty_active(self, target_type: type[torch.Tensor], *, device: torch.device | str) -> torch.Tensor:
            assert target_type is _FakeActiveTensor
            return _FakeActiveTensor(torch.empty((8, 8), dtype=torch.float32, device=device))

        def transcode_into(self, target: torch.Tensor) -> None:
            assert isinstance(target, _FakeActiveTensor)
            target.dense.fill_(self.fill)

    # 1) Explicit `active_type` transcoding counted in full_vram_bytes,
    #    AND offloaded blocks with different compressed payload sizes get distinct layout_sigs!
    class _FourQBlocks(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(4)])
            self.opt = nn.Linear(8, 8, bias=False)
            self.opt.weight = nn.Parameter(torch.empty(8, 8, device="meta"), requires_grad=False)
            self.requires_grad_(False)

    _, host = _fake_host()
    m = _FourQBlocks()
    spec0 = QuantizedSpec(
        _FakeQuantWrapper,
        {"packed": torch.zeros(16, dtype=torch.uint8)},
        {"fill": 1.0},
        active_type=_FakeActiveTensor,
    )
    spec1 = QuantizedSpec(
        _FakeQuantWrapper,
        {"packed": torch.zeros(32, dtype=torch.uint8)},
        {"fill": 2.0},
        active_type=_FakeActiveTensor,
    )
    loader = ModelLoader(
        m,
        {
            "blocks.0.weight": spec0,
            "blocks.1.weight": spec1,
            "blocks.2.weight": spec0,
            "blocks.3.weight": spec1,
            "opt.weight": None,
        },
        store=host,
        device="cpu",
        offload_blocks=(m.blocks,),
        num_block_buffers=1,
    )
    # Active target is (8, 8) float32 = 256B each; raw is 16B and 32B (2 blocks of each layout).
    assert loader.min_vram_bytes == (16 + 256) + (32 + 256)
    assert loader.full_vram_bytes == 2 * ((16 + 256) + (32 + 256))
    loader.load(vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded

    # Streaming block 0 then block 1 must NOT overflow block 0's 16B slot with block 1's 32B payload!
    with use_block(m.blocks[0], loader):
        assert isinstance(m.blocks[0].weight, _FakeActiveTensor)
        assert float(m.blocks[0].weight.dense[0, 0].item()) == 1.0
    with use_block(m.blocks[1], loader):
        assert isinstance(m.blocks[1].weight, _FakeActiveTensor)
        assert float(m.blocks[1].weight.dense[0, 0].item()) == 2.0

    # 2) Swapping a QuantizedSpec adapter on an is_meta slot to a second QuantizedSpec must cleanly
    #    re-materialize instead of routing into _apply_quantized_terms!
    qa = QuantizedSpec(_FakeQuantWrapper, {"packed": torch.full((16,), 7, dtype=torch.uint8)}, {})
    qb = QuantizedSpec(_FakeQuantWrapper, {"packed": torch.full((16,), 9, dtype=torch.uint8)}, {})
    loader.set_adapters([Adapter(values={"opt.weight": qa})], [1.0])
    assert isinstance(m.opt.weight, _FakeQuantWrapper)
    assert int(m.opt.weight.packed[0].item()) == 7
    loader.set_adapters([Adapter(values={"opt.weight": qb})], [1.0])
    assert isinstance(m.opt.weight, _FakeQuantWrapper)
    assert int(m.opt.weight.packed[0].item()) == 9

    # 3) Failed resident set_adapters must NOT commit the failed plan (retrying still raises, recovery works!).
    bad = Adapter({"opt.weight": torch.randn(3, 3)})
    with pytest.raises((ValueError, RuntimeError)):
        loader.set_adapters([bad], [1.0])
    # Retrying the same bad adapter must still raise (not silently short-circuit on cached epoch!).
    with pytest.raises((ValueError, RuntimeError)):
        loader.set_adapters([bad], [1.0])
    # Recovering to empty adapters restores meta cleanly!
    loader.set_adapters([])
    assert m.opt.weight.device.type == "meta"


# --- Live GPU (`torch.compile` + VRAM release + 2-GPU scoping) Tests --------


class _CompileDit(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
        self.blocks = nn.ModuleList(
            [_FeedForwardBlock(64, 64).to(torch.bfloat16) for _ in range(4)]
        )
        self.head = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor, loader: ModelLoader | None = None) -> torch.Tensor:
        h = self.embed(x)
        for blk in stream_blocks(self.blocks, loader):
            h = h + blk(h)
        return self.head(h)


def _build_compile_checkpoint(
    ref: _CompileDit, tmp_path: Path, *, quantized: bool
) -> dict[str, object]:
    if not quantized:
        save_file(
            {k: v.detach().cpu() for k, v in ref.state_dict().items()},
            tmp_path / "compile.safetensors",
        )
        idx = SafetensorsIndex.open(tmp_path / "compile.safetensors")
        return {k: idx[k] for k in idx}

    from piper_kernels.weights import ConvRotInt8Tensor

    flat: dict[str, torch.Tensor] = {
        "embed.weight": ref.embed.weight.detach().cpu(),
        "head.weight": ref.head.weight.detach().cpu(),
    }
    q_specs: dict[str, tuple[type[object], tuple[str, ...], dict[str, object]]] = {}
    for i in range(4):
        for proj in ("fc1", "fc2"):
            lin: nn.Linear = getattr(ref.blocks[i], proj)
            qw = ConvRotInt8Tensor.from_hp(lin.weight.detach().cpu(), group_size=64)
            lin._parameters["weight"] = nn.Parameter(qw, requires_grad=False)
            st, meta = qw.as_storage()
            key = f"blocks.{i}.{proj}.weight"
            for slot_name, tensor in st.items():
                flat[f"{key}.{slot_name}"] = tensor.cpu()
            q_specs[key] = (ConvRotInt8Tensor, tuple(st.keys()), dict(meta))
    save_file(flat, tmp_path / "compile_q.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "compile_q.safetensors")
    weights: dict[str, object] = {
        "embed.weight": idx["embed.weight"],
        "head.weight": idx["head.weight"],
    }
    for key, (wtype, slot_names, meta) in q_specs.items():
        weights[key] = QuantizedSpec(wtype, {s: idx[f"{key}.{s}"] for s in slot_names}, meta)
    return weights


@GPU
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("wrap_style", ["in_place", "replace"])
def test_gpu_torch_compile_fullgraph_dynamic_zero_recompiles_on_ping_pong(
    tmp_path: Path,
    quantized: bool,
    wrap_style: str,
) -> None:
    """Prove `torch.compile(block, fullgraph=True, dynamic=True)` compiles ONCE per block across ping-pong swaps."""
    import torch._inductor.compile_fx

    torch._dynamo.reset()
    torch.manual_seed(505)
    device = torch.device("cuda")

    ref = _CompileDit()
    weights = _build_compile_checkpoint(ref, tmp_path, quantized=quantized)

    # Reference outputs on GPU for three distinct dynamic batch sizes!
    ref_gpu = ref.to(device)
    inputs = [
        torch.randn(2, 64, device=device, dtype=torch.bfloat16),
        torch.randn(5, 64, device=device, dtype=torch.bfloat16),
        torch.randn(3, 64, device=device, dtype=torch.bfloat16),
    ]
    with torch.inference_mode():
        expected = [ref_gpu(inp) for inp in inputs]
    del ref_gpu
    torch.cuda.empty_cache()

    rt = GpuRuntime.auto()
    host = WeightStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _CompileDit()

    loader = ModelLoader(
        shell,
        weights,  # type: ignore[arg-type]
        store=host,
        device=device,
        offload_blocks=(shell.blocks,),
    )
    loader.load(vram_bytes=loader.min_vram_bytes)  # 2 ping-pong slots shared across 4 blocks!

    compile_counts = [0] * 4

    def _make_counting_backend(block_idx: int):
        def _backend(gm, example_inputs):
            compile_counts[block_idx] += 1
            return torch._inductor.compile_fx.compile_fx(gm, example_inputs)

        return _backend

    for i in range(4):
        backend = _make_counting_backend(i)
        if wrap_style == "in_place":
            shell.blocks[i].compile(backend=backend, fullgraph=True, dynamic=True)
        else:
            shell.blocks[i] = torch.compile(
                shell.blocks[i], backend=backend, fullgraph=True, dynamic=True
            )

    with torch.inference_mode():
        for step, (inp, exp) in enumerate(zip(inputs, expected, strict=True)):
            out = shell(inp, loader=loader)
            torch.testing.assert_close(out, exp, rtol=2e-2, atol=2e-2)
            assert compile_counts == [1, 1, 1, 1], (
                f"recompiled on step {step}: counts={compile_counts}"
            )

    torch.cuda.synchronize(device)
    mem_loaded = torch.cuda.memory_allocated(device)
    loader.unload()
    gc.collect()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_allocated(device) < mem_loaded
    assert shell.embed.weight.device.type == "meta"


def _make_mgpu_reference(
    tmp_path: Path,
) -> tuple[_HybridDit, SafetensorsIndex, Adapter, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(606)
    ref = _HybridDit(dim=32, n_double=3, n_single=2)
    idx = _save_model_weights(ref, tmp_path / "mgpu.safetensors")
    x_cpu = torch.randn(4, 32)
    expected = ref(x_cpu)

    lora_a = torch.randn(4, 32) * 0.05
    lora_b = torch.randn(32, 4) * 0.05
    adapter = Adapter(
        {
            "embed.lora_A.weight": lora_a,
            "embed.lora_B.weight": lora_b,
            "single_blocks.1.fc1.lora_A.weight": lora_a,
            "single_blocks.1.fc1.lora_B.weight": lora_b,
        }
    )
    ref_lora = _HybridDit(dim=32, n_double=3, n_single=2)
    ref_lora.load_state_dict(ref.state_dict())
    ref_lora.embed.weight.addmm_(lora_b, lora_a)
    ref_lora.single_blocks[1].fc1.weight.addmm_(lora_b, lora_a)
    return ref, idx, adapter, x_cpu, expected, ref_lora(x_cpu)


@MULTI_GPU
def test_multi_gpu_model_loader_strict_device_scoping_and_shared_host_store(
    tmp_path: Path,
) -> None:
    """Two ModelLoaders on cuda:0 & cuda:1 sharing one WeightStore while active device stays cuda:0."""
    ref, idx, adapter, x_cpu, expected, expected_lora = _make_mgpu_reference(tmp_path)
    rt = GpuRuntime.auto()
    host = WeightStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")

    with torch.cuda.device(d0):
        with torch.device("meta"):
            m0 = _HybridDit(dim=32, n_double=3, n_single=2)
            m1 = _HybridDit(dim=32, n_double=3, n_single=2)
        m0.rope_scale = ref.rope_scale.to(d0)
        m1.rope_scale = ref.rope_scale.to(d1)

        loader0 = ModelLoader(
            m0, idx, store=host, device=d0, offload_blocks=(m0.double_blocks, m0.single_blocks)
        )
        loader1 = ModelLoader(
            m1, idx, store=host, device=d1, offload_blocks=(m1.double_blocks, m1.single_blocks)
        )
        loader0.load(vram_bytes=None)
        loader1.load(vram_bytes=loader1.min_vram_bytes)
        assert torch.cuda.current_device() == 0
        assert not loader0.is_offloaded and loader1.is_offloaded
        assert m0.embed.weight.device == d0 and m1.embed.weight.device == d1

        x0, x1 = x_cpu.to(d0), x_cpu.to(d1)
        with torch.inference_mode():
            y0 = m0(x0, loader=loader0)
            with torch.cuda.device(d1):
                y1 = m1(x1, loader=loader1)
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(y0.cpu(), expected, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(y1.cpu(), expected, rtol=1e-4, atol=1e-4)
        assert host.stats.disk_reads == len(loader0.bound_names)

        loader0.set_adapters([adapter], [1.0])
        loader1.set_adapters([adapter], [1.0])
        assert torch.cuda.current_device() == 0
        with torch.inference_mode():
            y0_lora = m0(x0, loader=loader0)
            with torch.cuda.device(d1):
                y1_lora = m1(x1, loader=loader1)
        torch.testing.assert_close(y0_lora.cpu(), expected_lora, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(y1_lora.cpu(), expected_lora, rtol=1e-4, atol=1e-4)

        loader1.set_vram_bytes(None)
        assert not loader1.is_offloaded and torch.cuda.current_device() == 0
        loader0.unload()
        loader1.unload()
        assert torch.cuda.current_device() == 0


def _make_direct_trellis_spec(
    row_offsets: torch.Tensor,
    bitstream_bytes: int,
    path: Path,
    *,
    rows: int = 16,
    blocks: int = 1,
    block_size: int = 64,
    group_size: int = 64,
) -> QuantizedSpec:
    from piper_kernels.weights import ConvRotTrellisTensor

    save_file(
        {
            "bitstreams": torch.zeros(bitstream_bytes, dtype=torch.uint8),
            "block_scales": torch.ones((rows, blocks), dtype=torch.uint8),
            "scale": torch.ones((rows, 1), dtype=torch.float32),
            "row_offsets": row_offsets.to(torch.int32),
        },
        path,
    )
    idx = SafetensorsIndex.open(path)
    return QuantizedSpec(
        ConvRotTrellisTensor,
        {k: idx[k] for k in ("bitstreams", "block_scales", "scale", "row_offsets")},
        {"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16},
        active_type=ConvRotTrellisTensor,
    )


class _ThreeBlockLinear(nn.Module):
    def __init__(self, in_f: int = 64, rows: int = 16) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(in_f, rows, bias=False) for _ in range(3)])


def test_direct_trellis_validates_row_offsets_and_rejects_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct 4-bit ConvRotTrellisTensor execution validates row_offsets and catches disk mutation."""
    from piper_kernels.weights import ConvRotTrellisTensor

    rows, in_f = 16, 64
    valid_ro = torch.arange(0, (rows + 1) * 24, 24, dtype=torch.int32)
    valid_bytes = int(valid_ro[-1].item())
    non_mono = torch.tensor([0, 24, 0] + [24 * i for i in range(3, rows + 1)])
    bad_cases: list[tuple[str, torch.Tensor, int, str]] = [
        ("oob_capacity", valid_ro, valid_bytes - 4, "shorter than row_offsets"),
        ("non_monotonic", non_mono, valid_bytes, "multiples of 4"),
        ("unaligned_width", torch.arange(0, (rows + 1) * 18, 18, dtype=torch.int32), rows * 18, "multiples of 4"),
        ("below_2bpw", torch.arange(0, (rows + 1) * 4, 4, dtype=torch.int32), (rows + 1) * 4, "multiples of 4"),
        ("above_6bpw", torch.arange(0, (rows + 1) * 64, 64, dtype=torch.int32), (rows + 1) * 64, "multiples of 4"),
        ("negative_base", valid_ro - 24, valid_bytes, "non-negative"),
    ]

    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    # 1. Every malformed direct-execution Trellis weight must fail closed on resident & streamed load.
    for tag, bad_ro, nbytes, match in bad_cases:
        good_spec, bad_spec = (
            _make_direct_trellis_spec(valid_ro, valid_bytes, tmp_path / f"{tag}_good.safetensors"),
            _make_direct_trellis_spec(bad_ro, nbytes, tmp_path / f"{tag}_bad.safetensors"),
        )
        for offloaded in (False, True):
            with torch.device("meta"):
                shell = _ThreeBlockLinear(in_f, rows)
            with ModelLoader(
                shell,
                {
                    "blocks.0.weight": good_spec,
                    "blocks.1.weight": good_spec,
                    "blocks.2.weight": bad_spec,
                },
                store=host,
                device="cpu",
                offload_blocks=shell.blocks,
                num_block_buffers=1,
            ) as loader:
                assert not offloaded or loader.min_vram_bytes < loader.full_vram_bytes
                with pytest.raises(ValueError, match=match):
                    loader.load(vram_bytes=loader.min_vram_bytes if offloaded else None)
                assert not loader.is_loaded

        # Malformed quantized meta adapter must also fail closed when materialized on load().
        with torch.device("meta"):
            ad_shell = _ThreeBlockLinear(in_f, rows)
        with ModelLoader(
            ad_shell,
            {"blocks.0.weight": good_spec, "blocks.1.weight": good_spec, "blocks.2.weight": None},
            store=host,
            device="cpu",
            offload_blocks=ad_shell.blocks,
            num_block_buffers=1,
        ) as ad_ldr:
            with pytest.raises(ValueError, match=match):
                ad_ldr.load(
                    vram_bytes=None,
                    adapters=[Adapter(values={"blocks.2.weight": bad_spec})],
                )
            assert not ad_ldr.is_loaded

    # 2. Valid resident load validates once per weight and performs zero CPU reads during forward.
    p0, p1 = tmp_path / "valid_0.safetensors", tmp_path / "valid_1.safetensors"
    s0, s1 = (
        _make_direct_trellis_spec(valid_ro, valid_bytes, p0),
        _make_direct_trellis_spec(valid_ro, valid_bytes, p1),
    )
    read_calls = 0
    orig_read = host._read_cpu_tensor

    def _counting_read(
        weight_id: int, *, dtype: torch.dtype, shape: tuple[int, ...]
    ) -> torch.Tensor:
        nonlocal read_calls
        read_calls += 1
        return orig_read(weight_id, dtype=dtype, shape=shape)

    monkeypatch.setattr(host, "_read_cpu_tensor", _counting_read)
    with torch.device("meta"):
        shell = _ThreeBlockLinear(in_f, rows)
    loader = ModelLoader(
        shell,
        {"blocks.0.weight": s0, "blocks.1.weight": s1},
        store=host,
        device="cpu",
        offload_blocks=shell.blocks,
    )
    loader.load(vram_bytes=None)
    assert read_calls == 2
    for blk in shell.blocks[:2]:
        with use_block(blk, loader):
            assert isinstance(blk.weight, ConvRotTrellisTensor)
    assert read_calls == 2
    loader.unload()
    host.clear_idle()

    # 3. Mutating row_offsets in place between unload/reload (with cold RAM) fails closed
    # both when mtime is preserved (same-tick overwrite -> ValueError) and when mtime changes
    # (cached DirectFileReader handle -> CheckpointError).
    st_orig = p1.stat()
    _make_direct_trellis_spec(torch.zeros(rows + 1, dtype=torch.int32), valid_bytes, p1)
    for dt_ns, exc_type, msg in (
        (0, ValueError, "multiples of 4"),
        (1_000_000_000, CheckpointError, "changed on disk"),
    ):
        os.utime(p1, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns + dt_ns))
        with pytest.raises(exc_type, match=msg):
            loader.load(vram_bytes=None)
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

    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)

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
    loader.load(vram_bytes=loader.min_vram_bytes)

    # 1. Resident module entering with a multi-layout prefetch list stages both layouts as hits.
    with use_block(shell.stem, loader, prefetch=[shell.a_blocks[0], shell.b_blocks[0]]):
        y_stem = shell.stem(x)
    torch.testing.assert_close(y_stem, ref.stem(x))
    assert loader.block_stats.prefetches == 2
    assert loader.block_stats.misses == 0

    with use_block(shell.a_blocks[0], loader):
        y_a0 = shell.a_blocks[0](x)
    with use_block(shell.b_blocks[0], loader):
        y_b0 = shell.b_blocks[0](x)
    torch.testing.assert_close(y_a0, ref.a_blocks[0](x))
    torch.testing.assert_close(y_b0, ref.b_blocks[0](x))
    assert loader.block_stats.hits == 2
    assert loader.block_stats.misses == 0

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
    host = WeightStore(GpuRuntime.fake(), max_pinned_bytes=4 << 20, max_pageable_bytes=0)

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
    with loader3.load(vram_bytes=loader3.min_vram_bytes):
        with use_block(shell3.a_blocks[0], loader3, prefetch=(shell3.a_blocks[1], shell3.a_blocks[2])):
            torch.testing.assert_close(shell3.a_blocks[0](x), ref.a_blocks[0](x))
        st = loader3.block_stats
        with use_block(shell3.a_blocks[1], loader3):
            torch.testing.assert_close(shell3.a_blocks[1](x), ref.a_blocks[1](x))
        with use_block(shell3.a_blocks[2], loader3):
            torch.testing.assert_close(shell3.a_blocks[2](x), ref.a_blocks[2](x))
        assert loader3.block_stats.hits == st.hits + 2
        assert loader3.block_stats.misses == st.misses
    assert not loader3.is_loaded


def test_use_prefetch_sequence_validation() -> None:
    """`use_block(..., prefetch=...)` rejects ModuleList, generators, non-modules, and foreign modules."""
    ref = _DualLayoutModel()
    weights = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    host = WeightStore(GpuRuntime.fake(), max_pinned_bytes=4 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _DualLayoutModel()
    loader = ModelLoader(
        shell,
        weights,
        store=host,
        device="cpu",
        offload_blocks=[shell.a_blocks, shell.b_blocks],
    )
    loader.load(vram_bytes=loader.min_vram_bytes)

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
    """#62: close() frees private CPU WeightStore entries, preserves shared FileSlice IDs, and drops refs."""
    import gc
    import weakref

    from piper_kernels.weights import ConvRotInt8Tensor

    from piper_loader import open_checkpoint, prepare_quantized_export

    class _Mini(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.file_lin = nn.Linear(16, 16, bias=False)
            self.mem_lin = nn.Linear(16, 16, bias=False)
            self.quant_lin = nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)

    torch.manual_seed(620)
    w_file, w_mem = torch.randn(16, 16), torch.randn(16, 16)
    q_w = ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    flat, meta = prepare_quantized_export({"file_lin.weight": w_file, "quant_lin.weight": q_w})
    save_file(flat, tmp_path / "shared_62.safetensors", metadata=meta)
    opened = open_checkpoint(tmp_path / "shared_62.safetensors")

    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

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

    # Close loader1: its 3 private CPU entries disappear from WeightStore; shared FileSlice stays warm!
    loader1.close()
    assert loader1.is_closed and not loader1.is_loaded
    assert host.stats.num_pinned_entries == 4 and host.stats.pinned_used_bytes < st_both.pinned_used_bytes
    for op in (loader1.load, lambda: loader1.set_vram_bytes(None), lambda: loader1.set_adapters([])):
        with pytest.raises(RuntimeError, match="closed"):
            op()

    reads_before = host.stats.disk_reads
    loader2.unload()
    loader2.load()
    assert host.stats.disk_reads == reads_before
    assert torch.equal(m2.file_lin.weight, w_file) and torch.equal(m2.mem_lin.weight, w_mem)
    assert isinstance(m2.quant_lin.weight, ConvRotInt8Tensor)
    loader2.close()
    assert host.stats.num_pinned_entries == 3  # only the 3 shared FileSlice entries remain


def test_model_loader_partial_init_rollback_unregisters_private_memory() -> None:
    """#62: Atomic partial-init rollback unregisters early private Memory IDs on later failure."""
    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)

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
    scratch = torch.empty(16, dtype=torch.uint8)
    for leaked_wid in range(wid_before + 1, wid_after):
        with pytest.raises((KeyError, ValueError, RuntimeError)):
            host._read_cpu_region([leaked_wid], scratch, [0])
    host._unregister(wid_before)
    host._unregister(wid_after)


class _LayerWithPle(nn.Module):
    def __init__(self, dim: int = 32, vocab: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.ple = nn.Embedding(vocab, dim)


class _HybridPleModel(nn.Module):
    def __init__(self, n_layers: int = 3, dim: int = 32, vocab: int = 16) -> None:
        super().__init__()
        self.stem = nn.Linear(dim, dim, bias=False)
        self.layers = nn.ModuleList([_LayerWithPle(dim=dim, vocab=vocab) for _ in range(n_layers)])


def _assert_offload_table_validation(opened: dict[str, object], host: WeightStore) -> None:
    with torch.device("meta"):
        s_bad = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    with pytest.raises(ValueError, match="contained in offload_tables"):
        ModelLoader(
            s_bad,
            opened,  # type: ignore[arg-type]
            store=host,
            device="cpu",
            offload_blocks=(s_bad.layers[0].ple,),
            offload_tables=(s_bad.layers[0],),
        )
    with pytest.raises(ValueError, match="exactly 1 bound weight"):
        ModelLoader(
            s_bad,
            opened,  # type: ignore[arg-type]
            store=host,
            device="cpu",
            offload_tables=(s_bad.layers[0],),
        )
    mem_w = dict(opened.items())
    mem_w["layers.0.ple.weight"] = torch.randn(16, 64)
    with pytest.raises(ValueError, match="disk-backed"):
        ModelLoader(
            s_bad,
            mem_w,  # type: ignore[arg-type]
            store=host,
            device="cpu",
            offload_tables=(s_bad.layers[0].ple,),
        )
    s_bad.layers[1].ple.weight = s_bad.layers[0].ple.weight
    with pytest.raises(ValueError, match="cannot cross an offload boundary"):
        ModelLoader(
            s_bad,
            opened,  # type: ignore[arg-type]
            store=host,
            device="cpu",
            offload_tables=(s_bad.layers[0].ple,),
        )


def test_model_loader_offload_tables_auto_exclusion_lifecycle_and_validation(tmp_path: Path) -> None:
    """`offload_tables` auto-excludes tables from `offload`, participates in `vram_bytes`, and cleans up."""
    from piper_kernels.weights import ConvRotInt8Tensor
    from piper_loader import open_checkpoint, prepare_quantized_export

    torch.manual_seed(204)
    ref = _HybridPleModel(n_layers=3, dim=64, vocab=16)
    q_ple = ConvRotInt8Tensor.from_hp(ref.layers[1].ple.weight.detach().to(torch.bfloat16), group_size=64)
    raw_weights: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    raw_weights["layers.1.ple.weight"] = q_ple
    flat, meta = prepare_quantized_export(raw_weights)
    save_file(flat, tmp_path / "ple_model.safetensors", metadata=meta)
    opened = open_checkpoint(tmp_path / "ple_model.safetensors")

    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _HybridPleModel(n_layers=3, dim=64, vocab=16)
    loader = ModelLoader(
        shell,
        opened,
        store=host,
        device="cpu",
        offload_blocks=(shell.layers,),
        offload_tables=[layer.ple for layer in shell.layers],
        num_block_buffers=1,
    )

    proj_bytes = ref.layers[0].proj.weight.nbytes
    q_ple_bytes = sum(t.nbytes for t in q_ple.as_storage()[0].values())
    tables_full = ref.layers[0].ple.weight.nbytes + q_ple_bytes + ref.layers[2].ple.weight.nbytes
    assert (loader.min_vram_bytes, loader.full_vram_bytes) == (
        ref.stem.weight.nbytes + proj_bytes,
        ref.stem.weight.nbytes + 3 * proj_bytes + tables_full,
    )
    assert all(f"layers.{i}.ple.weight" in loader.bound_names for i in range(3))

    loader.load(vram_bytes=loader.min_vram_bytes)
    tstats = loader.table_stats
    assert isinstance(tstats, TableStats) and (
        tstats.num_tables,
        tstats.num_resident_tables,
        tstats.num_streamed_tables,
    ) == (
        3,
        0,
        3,
    )
    ids = torch.tensor([0, 5, 11], dtype=torch.int64)
    ples = [layer.ple for layer in shell.layers]
    refs = [ref.layers[0].ple.weight[ids], q_ple.dequantize()[ids], ref.layers[2].ple.weight[ids]]
    for layer, ple, expected in zip(shell.layers, stream_rows(ples, loader, ids), refs, strict=True):
        assert layer.ple.weight.device.type == "meta"
        torch.testing.assert_close(ple, expected)

    loader.set_vram_bytes(None)
    assert not loader.is_offloaded and loader.table_stats is not None
    assert (loader.table_stats.num_resident_tables, loader.table_stats.num_streamed_tables) == (3, 0)
    assert isinstance(shell.layers[1].ple.weight, ConvRotInt8Tensor)
    for ple, expected in zip(stream_rows(ples, loader, ids), refs, strict=True):
        torch.testing.assert_close(ple, expected)

    x = torch.randn(2, 64)
    h, h_ref = shell.stem(x), ref.stem(x)
    for layer, ref_layer in zip(stream_blocks(shell.layers, loader), ref.layers, strict=True):
        h, h_ref = layer.proj(h), ref_layer.proj(h_ref)
    torch.testing.assert_close(h, h_ref)

    with pytest.raises(ValueError, match="offload_tables"):
        loader.set_adapters([Adapter({"layers.0.ple.weight": torch.zeros(16, 64)})], [1.0])
    loader.set_adapters(
        [Adapter({"layers.0.ple.weight": torch.zeros(16, 64)}, allow_partial_targets=True)], [1.0]
    )
    with pytest.raises(ValueError, match="does not belong"):
        lookup_rows(nn.Embedding(4, 4), loader, ids[:1])

    loader.unload()
    assert shell.layers[0].ple.weight.device.type == "meta" and loader.table_stats is not None
    assert loader.table_stats.num_resident_tables == 0
    loader.close()
    with pytest.raises(RuntimeError, match="closed"):
        lookup_rows(shell.layers[0].ple, loader, ids)
    _assert_offload_table_validation(dict(opened.items()), host)


class _TwoTableModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(64, 64, bias=False)
        self.big_tbl = nn.Embedding(256, 64, dtype=torch.bfloat16)  # 32,768 B dense
        self.small_tbl = nn.Embedding(64, 64, dtype=torch.bfloat16)  # 8,192 B dense (4:1 ratio)


def test_model_loader_table_cache_bytes_validation_caching_and_meta(tmp_path: Path) -> None:
    """`table_cache_bytes` validates strictly, caches rows, clears on unload, and skips meta RAM."""
    torch.manual_seed(209)
    ref = _TwoTableModel()
    ckpt = tmp_path / "two_tables.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        s_bad = _TwoTableModel()
    with pytest.raises(ValueError, match="table_cache_bytes"):
        ModelLoader(
            s_bad, idx, store=host, device="cpu",
            offload_tables=(s_bad.big_tbl,), table_cache_bytes=-1,
        )
    with pytest.raises(TypeError, match="table_cache_bytes"):
        ModelLoader(
            s_bad, idx, store=host, device="cpu",
            offload_tables=(s_bad.big_tbl,), table_cache_bytes=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="table_cache_bytes requires offload_tables"):
        ModelLoader(s_bad, idx, store=host, device="cpu", table_cache_bytes=4096)

    # Single table: cache hits avoid repeated disk reads; unload() clears cached rows while preserving capacity.
    with torch.device("meta"):
        s_one = _TwoTableModel()
    with ModelLoader(
        s_one, idx, store=host, device="cpu", offload_tables=(s_one.big_tbl,), table_cache_bytes=8192
    ) as ldr_one:
        ldr_one.load(vram_bytes=ldr_one.min_vram_bytes)
        st = ldr_one.table_stats
        assert st is not None
        cap = st.max_cached_rows
        assert 0 < cap < 256
        q = torch.tensor([0, 3, 7, 15], dtype=torch.int64)
        assert torch.equal(lookup_rows(s_one.big_tbl, ldr_one, q), ref.big_tbl.weight[q])
        assert ldr_one.table_stats is not None and ldr_one.table_stats.disk_reads == 4
        assert torch.equal(lookup_rows(s_one.big_tbl, ldr_one, q), ref.big_tbl.weight[q])
        st2 = ldr_one.table_stats
        assert st2 is not None and st2.disk_reads == 4 and st2.cache_hits == 4
        ldr_one.unload()
        st3 = ldr_one.table_stats
        assert st3 is not None and st3.num_cached_rows == 0 and st3.max_cached_rows == cap
        ldr_one.load(vram_bytes=ldr_one.min_vram_bytes)
        assert torch.equal(lookup_rows(s_one.big_tbl, ldr_one, q[:2]), ref.big_tbl.weight[q[:2]])
        st4 = ldr_one.table_stats
        assert st4 is not None and st4.disk_reads == 6 and st4.num_cached_rows == 2
        ldr_one.close()

    # Meta device validates table_cache_bytes without eagerly allocating RAM or pinned staging.
    with torch.device("meta"):
        s_meta = _TwoTableModel()
    regs_before = rt.fake_stats()["registered_regions"]
    with ModelLoader(
        s_meta, idx, store=host, device="meta",
        offload_tables=(s_meta.big_tbl,), table_cache_bytes=512 << 20,
    ) as ldr_meta:
        assert ldr_meta.table_stats is not None and ldr_meta.table_stats.max_cached_rows == 0
        assert rt.fake_stats()["registered_regions"] == regs_before
        ldr_meta.close()


def test_model_loader_table_cache_bytes_unified_and_proportional_split(tmp_path: Path) -> None:
    """Same-`row_bytes` tables share one unified cache; distinct `row_bytes` groups split proportionally."""
    from piper_kernels.weights import ConvRotInt8Tensor
    from piper_loader import open_checkpoint, prepare_quantized_export

    torch.manual_seed(210)
    ref = _TwoTableModel()
    ckpt = tmp_path / "two_tables_split.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    total_budget = 10_000
    with torch.device("meta"):
        s_two = _TwoTableModel()
    with ModelLoader(
        s_two, idx, store=host, device="cpu",
        offload_tables=(s_two.big_tbl, s_two.small_tbl),
        table_cache_bytes=total_budget,
    ) as ldr_two:
        ldr_two.load(vram_bytes=ldr_two.min_vram_bytes)
        st_two = ldr_two.table_stats
        assert st_two is not None and st_two.num_open_files == 1
        assert 0 < st_two.max_cached_rows * 128 < total_budget
        q = torch.tensor([0, 5, 11], dtype=torch.int64)
        outs = list(stream_rows((s_two.big_tbl, s_two.small_tbl), ldr_two, q))
        assert torch.equal(outs[0], ref.big_tbl.weight[q])
        assert torch.equal(outs[1], ref.small_tbl.weight[q])
        # Repeat hits the shared unified cache for both tables.
        outs2 = list(stream_rows((s_two.big_tbl, s_two.small_tbl), ldr_two, q))
        assert torch.equal(outs2[0], ref.big_tbl.weight[q])
        assert torch.equal(outs2[1], ref.small_tbl.weight[q])
        assert ldr_two.table_stats is not None and ldr_two.table_stats.cache_hits == 6
        ldr_two.close()

    q_big = ConvRotInt8Tensor.from_hp(ref.big_tbl.weight.detach(), group_size=64)
    q_weights: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    q_weights["big_tbl.weight"] = q_big
    flat, meta = prepare_quantized_export(q_weights)
    q_ckpt = tmp_path / "two_tables_quant.safetensors"
    save_file(flat, q_ckpt, metadata=meta)
    q_opened = open_checkpoint(q_ckpt)
    with torch.device("meta"):
        s_q = _TwoTableModel()
    with ModelLoader(
        s_q, q_opened, store=host, device="cpu",
        offload_tables=(s_q.big_tbl, s_q.small_tbl),
        table_cache_bytes=8192,
    ) as ldr_q:
        ldr_q.load(vram_bytes=ldr_q.min_vram_bytes)
        assert ldr_q.table_stats is not None and ldr_q.table_stats.max_cached_rows > 0
        q_ids = torch.tensor([1, 4], dtype=torch.int64)
        torch.testing.assert_close(lookup_rows(s_q.big_tbl, ldr_q, q_ids), q_big.dequantize()[q_ids])
        reads_q = ldr_q.table_stats.disk_reads
        torch.testing.assert_close(lookup_rows(s_q.big_tbl, ldr_q, q_ids), q_big.dequantize()[q_ids])
        st_q = ldr_q.table_stats
        assert st_q is not None and st_q.disk_reads == reads_q and st_q.cache_hits == 2
        ldr_q.close()


def test_model_loader_cpu_graphed_offload_fake_capture_and_lora(tmp_path: Path) -> None:
    """CPU FakeGpuRuntime exercises graphed ModelLoader offload, LoRA staging, and eager interleave."""
    torch.manual_seed(205)
    dim = 32
    ref = _ThreeBlockLinear(in_f=dim, rows=dim)
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, tmp_path / "three_lin.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "three_lin.safetensors")

    rt = GpuRuntime.fake()
    host = WeightStore(
        rt, max_pinned_bytes=64 * 1024, max_pageable_bytes=64 * 1024, chunk_bytes=32 * 1024
    )

    with torch.device("meta"):
        shell = _ThreeBlockLinear(in_f=dim, rows=dim)
    loader = ModelLoader(
        shell, idx, store=host, device="cpu", offload_blocks=(shell.blocks,), num_block_buffers=2
    )
    loader.load(vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded

    x = torch.randn(4, dim)
    expected = ref.blocks[2](ref.blocks[1](ref.blocks[0](x)))

    def forward_stream() -> torch.Tensor:
        h = x
        for blk in stream_blocks(shell.blocks, loader):
            h = blk(h)
        return h

    torch.testing.assert_close(forward_stream(), expected)
    rt._raw.fake_set_capturing(True)
    hf_before = rt.fake_stats()["host_func_calls"]
    y_cap = forward_stream()
    rt._raw.fake_set_capturing(False)
    torch.testing.assert_close(y_cap, expected)
    assert rt.fake_stats()["host_func_calls"] > hf_before
    torch.testing.assert_close(forward_stream(), expected)

    lora_a, lora_b = torch.randn(4, dim) * 0.1, torch.randn(dim, 4) * 0.1
    ad = Adapter({"blocks.1.lora_A.weight": lora_a, "blocks.1.lora_B.weight": lora_b})
    loader.set_adapters([ad], [0.5])
    w1_lora = ref.blocks[1].weight + 0.5 * (lora_b @ lora_a)
    expected_lora = ref.blocks[2](torch.nn.functional.linear(ref.blocks[0](x), w1_lora))

    rt._raw.fake_set_capturing(True)
    hf_before = rt.fake_stats()["host_func_calls"]
    y_lora = forward_stream()
    rt._raw.fake_set_capturing(False)
    torch.testing.assert_close(y_lora, expected_lora, atol=1e-5, rtol=1e-5)
    assert rt.fake_stats()["host_func_calls"] > hf_before
    loader.close()

    rt._raw.fake_set_supports_host_func(False)
    with torch.device("meta"):
        shell2 = _ThreeBlockLinear(in_f=dim, rows=dim)
    ldr2 = ModelLoader(shell2, idx, store=host, device="cpu", offload_blocks=(shell2.blocks,))
    ldr2.load(vram_bytes=ldr2.min_vram_bytes)
    rt._raw.fake_set_capturing(True)
    with pytest.raises(RuntimeError, match="supports_host_func"):
        for blk in stream_blocks(shell2.blocks, ldr2):
            _ = blk(x)
    rt._raw.fake_set_capturing(False)
    rt._raw.fake_set_supports_host_func(True)
    ldr2.close()


class _StemAndBlocks(nn.Module):
    def __init__(self, n_blocks: int = 4, dim: int = 512) -> None:
        super().__init__()
        self.stem = nn.Linear(dim, dim, bias=False)
        self.blocks = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(n_blocks)])


def _capture_stream_graph(
    model: _StemAndBlocks, loader: ModelLoader, x_gpu: torch.Tensor, out_gpu: torch.Tensor
) -> torch.cuda.CUDAGraph:
    def step() -> None:
        h = model.stem(x_gpu)
        for blk in stream_blocks(model.blocks, loader):
            h = blk(h)
        out_gpu.copy_(h)

    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    torch.cuda.synchronize()
    return graph


def _replay_stream_graph(
    graph: torch.cuda.CUDAGraph, out_gpu: torch.Tensor, expected: torch.Tensor, count: int = 3
) -> None:
    out_gpu.zero_()
    for _ in range(count):
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_gpu, expected, atol=1e-4, rtol=1e-4)


@GPU
def test_live_gpu_model_loader_offload_cuda_graph_survives_eviction_and_lora(tmp_path: Path) -> None:
    """Capture ONE offloaded ModelLoader CUDA Graph and replay across Pinned -> Pageable -> Direct NVMe + LoRA."""
    rt = GpuRuntime.auto()
    assert rt.supports_host_func is True

    torch.manual_seed(206)
    dim = 512  # 1 MiB per float32 linear
    ref = _StemAndBlocks(n_blocks=4, dim=dim)
    ckpt_a, ckpt_b = tmp_path / "model_a.safetensors", tmp_path / "rival_b.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt_a)
    rival = torch.randn((2048, dim), dtype=torch.float32)  # 4 MiB rival to evict pinned RAM
    save_file({"rival": rival}, ckpt_b)

    host = WeightStore(
        rt,
        max_pinned_bytes=4 * 1024 * 1024,
        max_pageable_bytes=8 * 1024 * 1024,
        chunk_bytes=2 * 1024 * 1024,
        direct_io=True,
    )
    idx_a, idx_b = SafetensorsIndex.open(ckpt_a), SafetensorsIndex.open(ckpt_b)
    wid_rival = host._register(idx_b["rival"])

    with torch.device("meta"):
        shell = _StemAndBlocks(n_blocks=4, dim=dim)
    loader = ModelLoader(
        shell, idx_a, store=host, device="cuda:0", offload_blocks=(shell.blocks,), num_block_buffers=2
    )
    loader.load(vram_bytes=loader.min_vram_bytes + (dim * dim * 4))
    assert loader.num_resident_blocks == 1 and loader.num_streamed_blocks == 3

    x_gpu, out_gpu = torch.randn((4, dim), dtype=torch.float32, device="cuda:0"), torch.empty((4, dim), device="cuda:0")
    ref_gpu = ref.cuda()
    expected = ref_gpu.stem(x_gpu)
    for b in ref_gpu.blocks:
        expected = b(expected)

    graph = _capture_stream_graph(shell, loader, x_gpu, out_gpu)

    # Tier 1: Pinned RAM -> Tier 2: Demote to Pageable RAM -> Tier 3: Direct NVMe O_DIRECT.
    p0 = host.stats.pinned_hits
    _replay_stream_graph(graph, out_gpu, expected)
    assert host.stats.pinned_hits > p0

    # Shrink pinned budget to 0 to demote Model A's active offloaded blocks into Pageable RAM
    # without recapturing the CUDA Graph, then verify rival loads without affecting replay.
    host.set_budgets(0, 8 * 1024 * 1024)
    cur_s = int(torch.cuda.current_stream().cuda_stream)
    host._sync_ticket(
        transfer_one(host, wid_rival, torch.empty_like(rival, device="cuda:0"), stream=cur_s),
        device="cuda:0",
    )
    pg0, d0 = host.stats.pageable_hits, host.stats.disk_reads
    _replay_stream_graph(graph, out_gpu, expected)
    assert host.stats.pageable_hits > pg0 and host.stats.disk_reads == d0

    host.set_budgets(0, 0)
    host.clear_idle()
    d0 = host.stats.disk_reads
    _replay_stream_graph(graph, out_gpu, expected)
    assert host.stats.disk_reads > d0

    # Async replay immediately followed by eager stream_blocks() without explicit sync (no race / false hit).
    graph.replay()
    h_eager = shell.stem(x_gpu)
    for blk in stream_blocks(shell.blocks, loader):
        h_eager = blk(h_eager)
    torch.cuda.synchronize()
    torch.testing.assert_close(h_eager, expected, atol=1e-4, rtol=1e-4)

    # Online LoRA merge inside captured offloaded CUDA Graph.
    del graph
    lora_a, lora_b = torch.randn((8, dim)) * 0.05, torch.randn((dim, 8)) * 0.05
    loader.set_adapters(
        [Adapter({"blocks.2.lora_A.weight": lora_a, "blocks.2.lora_B.weight": lora_b})],
        [1.0],
    )
    expected_lora = ref_gpu.blocks[3](
        torch.nn.functional.linear(
            ref_gpu.blocks[1](ref_gpu.blocks[0](ref_gpu.stem(x_gpu))),
            ref_gpu.blocks[2].weight + lora_b.cuda() @ lora_a.cuda(),
        )
    )
    _replay_stream_graph(_capture_stream_graph(shell, loader, x_gpu, out_gpu), out_gpu, expected_lora)
    loader.close()


@GPU
def test_live_gpu_model_loader_offload_tables_dense_and_quantized(tmp_path: Path) -> None:
    """Live GPU test for ModelLoader(offload_tables=...) with stream_rows and lookup_rows."""
    from piper_kernels.weights import ConvRotInt8Tensor
    from piper_loader import open_checkpoint, prepare_quantized_export

    rt = GpuRuntime.auto()
    torch.manual_seed(207)
    ref = _HybridPleModel(n_layers=2, dim=64, vocab=32)
    q_ple = ConvRotInt8Tensor.from_hp(ref.layers[1].ple.weight.detach().to(torch.bfloat16), group_size=64)
    raw_weights: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    raw_weights["layers.1.ple.weight"] = q_ple
    flat, meta = prepare_quantized_export(raw_weights)
    ckpt = tmp_path / "gpu_ple.safetensors"
    save_file(flat, ckpt, metadata=meta)
    opened = open_checkpoint(ckpt)

    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _HybridPleModel(n_layers=2, dim=64, vocab=32)
    loader = ModelLoader(
        shell,
        opened,
        store=host,
        device="cuda:0",
        offload_blocks=(shell.layers,),
        offload_tables=[layer.ple for layer in shell.layers],
        num_block_buffers=1,
    )
    loader.load(vram_bytes=loader.min_vram_bytes)
    ids = torch.tensor([1, 7, 19, 31], dtype=torch.int64)

    got_list = [t.clone() for t in stream_rows([layer.ple for layer in shell.layers], loader, ids)]
    got_d, got_q = got_list
    assert got_d.device == torch.device("cuda:0")
    assert torch.equal(got_d.cpu(), ref.layers[0].ple.weight[ids])
    assert got_q.device == torch.device("cuda:0") and got_q.dtype == torch.bfloat16
    torch.testing.assert_close(got_q.cpu(), q_ple.dequantize()[ids])

    got_d2 = lookup_rows(shell.layers[0].ple, loader, ids.to("cuda:0"))
    got_q2 = lookup_rows(shell.layers[1].ple, loader, ids.to("cuda:0"))
    assert torch.equal(got_d2.cpu(), ref.layers[0].ple.weight[ids])
    torch.testing.assert_close(got_q2.cpu(), q_ple.dequantize()[ids])

    loader.unload()
    assert loader.vram_bytes == 0
    loader.close()


def test_model_loader_unload_after_close_and_resident_capture_without_host_func(tmp_path: Path) -> None:
    """unload() after close() and resident capture without host_func stay safe."""
    torch.manual_seed(208)
    ref = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    ckpt = tmp_path / "ple_close.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        s1 = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    with ModelLoader(
        s1, idx, store=host, device="cpu", offload_blocks=(s1.layers,), offload_tables=[s1.layers[0].ple]
    ) as ldr1:
        ldr1.load(vram_bytes=ldr1.min_vram_bytes)
        ldr1.close()
    assert ldr1.is_closed and not ldr1.is_loaded
    ldr1.unload()

    rt._raw.fake_set_supports_host_func(False)
    with torch.device("meta"):
        s3 = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    ldr3 = ModelLoader(s3, idx, store=host, device="cpu", offload_blocks=(s3.layers,))
    ldr3.load(vram_bytes=ldr3.min_vram_bytes)
    rt._raw.fake_set_capturing(True)
    with use_block(s3.stem, ldr3):
        _ = s3.stem(torch.randn(1, 64))
    rt._raw.fake_set_capturing(False)
    rt._raw.fake_set_supports_host_func(True)
    ldr3.close()


def test_model_loader_quantized_meta_adapter_zero_leak_and_zero_capture_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #6: QuantizedSpec meta adapter registers/validates once at step boundary (zero leak & capture I/O)."""
    from piper_kernels.weights import ConvRotInt8Tensor

    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    valid_ro = torch.arange(0, 17 * 24, 24, dtype=torch.int32)
    t_spec = _make_direct_trellis_spec(valid_ro, int(valid_ro[-1].item()), tmp_path / "meta_tr.safetensors")
    q_spec = QuantizedSpec.from_weight(
        ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    )
    with torch.device("meta"):
        m_meta = _ThreeBlockLinear(in_f=64, rows=16)
    ldr = ModelLoader(
        m_meta,
        {"blocks.0.weight": None, "blocks.1.weight": None, "blocks.2.weight": t_spec},
        store=host,
        device="cpu",
        offload_blocks=(m_meta.blocks,),
        num_block_buffers=1,
    )
    ldr.load(vram_bytes=ldr.min_vram_bytes)

    read_calls = 0
    orig_read = host._read_cpu_tensor

    def _cnt_read(wid: int, *, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal read_calls
        read_calls += 1
        return orig_read(wid, dtype=dtype, shape=shape)

    monkeypatch.setattr(host, "_read_cpu_tensor", _cnt_read)
    ldr.set_adapters([Adapter(values={"blocks.0.weight": q_spec, "blocks.1.weight": t_spec})], [1.0])
    assert read_calls == 1
    wid_mark = host._register(torch.zeros(1))
    host._unregister(wid_mark)

    rt._raw.fake_set_capturing(True)
    for _ in range(3):
        for blk in stream_blocks(m_meta.blocks, ldr):
            assert blk.weight is not None
    rt._raw.fake_set_capturing(False)
    assert read_calls == 1
    wid_after = host._register(torch.zeros(1))
    host._unregister(wid_after)
    assert wid_after == wid_mark + 1
    ldr.close()


def test_model_loader_offload_tables_allows_zero_strength_adapter_targets(tmp_path: Path) -> None:
    """Zero effective strength on an `offload_tables` target must not raise in `set_adapters` or `load`."""
    torch.manual_seed(215)
    ref = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    ckpt = tmp_path / "ple_zero_strength.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(shell.layers,),
        offload_tables=[layer.ple for layer in shell.layers],
        num_block_buffers=1,
    )
    delta = torch.full((64, 64), 0.25)
    combo = Adapter(
        {"layers.0.proj.weight": delta, "layers.0.ple.weight": torch.ones(16, 64)}
    )

    loader.load(vram_bytes=loader.min_vram_bytes, adapters=[combo], strengths=[0.0])
    x = torch.randn(2, 64)
    with use_block(shell.layers[0], loader):
        torch.testing.assert_close(shell.layers[0].proj(x), ref.layers[0].proj(x))

    loader.set_adapters([combo], [{"layers.0.proj": 1.0}])
    with use_block(shell.layers[0], loader):
        expected = torch.nn.functional.linear(x, ref.layers[0].proj.weight + delta)
        torch.testing.assert_close(shell.layers[0].proj(x), expected)

    loader.load(vram_bytes=loader.min_vram_bytes, adapters=[combo], strengths=[{"": 1.0, "layers.0.ple": 0.0}])
    with use_block(shell.layers[0], loader):
        torch.testing.assert_close(shell.layers[0].proj(x), expected)

    with pytest.raises(ValueError, match="offload_tables"):
        loader.set_adapters([combo], [1.0])
    with pytest.raises(ValueError, match="offload_tables"):
        loader.set_adapters([combo], [{"layers.0.ple": 0.5}])
    loader.close()


def test_model_loader_load_failure_does_not_leak_adapter_wids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`load()` must validate VRAM budget before registering adapter weights and release on cleanup error."""
    from piper_kernels.weights import ConvRotInt8Tensor
    from piper_loader.checkpoint import WeightSource

    rt = GpuRuntime.fake()
    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    q_spec = QuantizedSpec.from_weight(
        ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    )
    q_adapter = Adapter(values={"blocks.0.weight": q_spec})

    with torch.device("meta"):
        shell = _ThreeBlockLinear(in_f=64, rows=16)
    ldr = ModelLoader(
        shell,
        {
            "blocks.0.weight": None,
            "blocks.1.weight": torch.randn((16, 64)),
            "blocks.2.weight": torch.randn((16, 64)),
        },
        store=host,
        device="cpu",
        offload_blocks=(shell.blocks,),
        num_block_buffers=1,
    )
    ldr.load(vram_bytes=ldr.min_vram_bytes)

    registered: list[int] = []
    unregistered: list[int] = []
    orig_reg = host._register
    orig_unreg = host._unregister

    def _track_reg(src: WeightSource) -> int:
        wid = orig_reg(src)
        registered.append(wid)
        return wid

    def _track_unreg(wid: int) -> None:
        unregistered.append(wid)
        orig_unreg(wid)

    monkeypatch.setattr(host, "_register", _track_reg)
    monkeypatch.setattr(host, "_unregister", _track_unreg)

    with pytest.raises(ValueError, match="vram_bytes"):
        ldr.load(vram_bytes=0, adapters=[q_adapter], strengths=[1.0])
    assert registered == []
    assert unregistered == []

    orig_cleanup = ldr._cleanup_gpu_state
    failed_once = False

    def _boom_cleanup() -> None:
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise RuntimeError("boom during cleanup")
        orig_cleanup()

    monkeypatch.setattr(ldr, "_cleanup_gpu_state", _boom_cleanup)
    with pytest.raises(RuntimeError, match="boom during cleanup"):
        ldr.load(vram_bytes=ldr.min_vram_bytes, adapters=[q_adapter], strengths=[1.0])
    assert len(registered) > 0
    assert set(registered).issubset(set(unregistered))
    ldr.close()


@GPU
def test_live_gpu_model_loader_no_false_hits_after_replay_or_set_adapters(tmp_path: Path) -> None:
    """P0 #1/#2: Eager prefetch or set_adapters A->B->A across graph.replay() never causes false hits."""
    rt = GpuRuntime.auto()
    torch.manual_seed(209)
    dim = 128
    ref = _StemAndBlocks(n_blocks=4, dim=dim)
    ckpt = tmp_path / "reg_gpu_p0.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _StemAndBlocks(n_blocks=4, dim=dim)
    loader = ModelLoader(
        shell, idx, store=host, device="cuda:0", offload_blocks=(shell.blocks,), num_block_buffers=2
    )
    loader.load(vram_bytes=loader.min_vram_bytes)
    x_gpu, out_gpu = torch.randn((2, dim), device="cuda:0"), torch.empty((2, dim), device="cuda:0")
    ref_gpu = ref.cuda()
    graph = _capture_stream_graph(shell, loader, x_gpu, out_gpu)

    # P0 #1: Stale eager prefetch before `graph.replay()` must NEVER cause a false hit after replay.
    with use_block(shell.blocks[0], loader, prefetch=shell.blocks[1]):
        _ = shell.blocks[0](x_gpu)
    graph.replay()
    torch.cuda.synchronize()
    with use_block(shell.blocks[1], loader):
        got_b1 = shell.blocks[1](x_gpu)
    torch.testing.assert_close(got_b1, ref_gpu.blocks[1](x_gpu), atol=1e-4, rtol=1e-4)

    # P0 #2: `set_adapters` A -> B -> A after `graph.replay()` must invalidate slot residency.
    with use_block(shell.blocks[0], loader):
        _ = shell.blocks[0](x_gpu)
    graph.replay()
    torch.cuda.synchronize()
    ad = Adapter(
        {"blocks.3.lora_A.weight": torch.zeros((4, dim)), "blocks.3.lora_B.weight": torch.zeros((dim, 4))}
    )
    loader.set_adapters([ad], [1.0])
    loader.set_adapters([], [])
    with use_block(shell.blocks[0], loader):
        got_b0 = shell.blocks[0](x_gpu)
    torch.testing.assert_close(got_b0, ref_gpu.blocks[0](x_gpu), atol=1e-4, rtol=1e-4)
    del graph
    loader.close()


@GPU
def test_live_gpu_model_loader_capture_unjoined_prefetches_and_invalidation_recovery(tmp_path: Path) -> None:
    """P1 #3/#4: Unconsumed prefetch/next/early-break capture cleanly; capture-invalidation still releases slots."""
    rt = GpuRuntime.auto()
    torch.manual_seed(210)
    dim = 128
    ref = _StemAndBlocks(n_blocks=4, dim=dim)
    ckpt = tmp_path / "reg_gpu_p1.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    host = WeightStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _StemAndBlocks(n_blocks=4, dim=dim)
    loader = ModelLoader(
        shell, idx, store=host, device="cuda:0", offload_blocks=(shell.blocks,), num_block_buffers=2
    )
    loader.load(vram_bytes=loader.min_vram_bytes)
    x_gpu, out_gpu = torch.randn((2, dim), device="cuda:0"), torch.empty((2, dim), device="cuda:0")
    ref_gpu = ref.cuda()

    for mode in ("use_prefetch", "stream_next", "early_break", "two_streams"):
        g_case = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_case):
            if mode == "use_prefetch":
                with use_block(shell.blocks[0], loader, prefetch=shell.blocks[1]):
                    out_gpu.copy_(shell.blocks[0](x_gpu))
            elif mode == "stream_next":
                h = x_gpu
                for blk in stream_blocks(shell.blocks[:2], loader, prefetch=shell.blocks[2]):
                    h = blk(h)
                out_gpu.copy_(h)
            elif mode == "two_streams":
                h = x_gpu
                for blk in stream_blocks(shell.blocks[:2], loader):
                    h = blk(h)
                for blk in stream_blocks(shell.blocks[2:], loader):
                    h = blk(h)
                out_gpu.copy_(h)
            else:
                for blk in stream_blocks(shell.blocks, loader):
                    out_gpu.copy_(blk(x_gpu))
                    break
        g_case.replay()
        torch.cuda.synchronize()
        exp_case = x_gpu
        for b in (
            ref_gpu.blocks
            if mode == "two_streams"
            else (ref_gpu.blocks[:2] if mode == "stream_next" else ref_gpu.blocks[:1])
        ):
            exp_case = b(exp_case)
        torch.testing.assert_close(out_gpu, exp_case, atol=1e-4, rtol=1e-4)
        del g_case

    # Capture-invalidating CUDA error inside `use_block()` must still release `slot.in_use` so unload/close succeed.
    g_bad = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError):
        with torch.cuda.graph(g_bad):
            with use_block(shell.blocks[0], loader):
                torch.cuda.synchronize()
    del g_bad
    loader.unload()
    loader.close()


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

    store = WeightStore(GpuRuntime.fake())
    with torch.device("meta"):
        shell = nn.Linear(4, 4, bias=False)
    weights = {"weight": torch.eye(4)}
    loader: ModelLoader[nn.Linear] = ModelLoader(shell, weights, store=store, device="cpu")
    assert loader.model is shell
    with pytest.raises(AttributeError):
        loader.model = nn.Linear(4, 4, bias=False)  # type: ignore[misc]
    with loader.load():
        torch.testing.assert_close(loader.model(torch.ones(1, 4)), torch.ones(1, 4))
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
    w_loader.close()


def test_model_loader_exclusive_cooling_tight_and_plentiful_ram(tmp_path: Path) -> None:
    """Resident cooling lets VRAM + RAM fit models larger than RAM alone, yet keeps them warm if RAM fits."""
    torch.manual_seed(8401)
    ref = nn.Module()
    ref.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(5)])
    ref.requires_grad_(False)
    ckpt = tmp_path / "m5.safetensors"
    save_file(ref.state_dict(), ckpt)
    idx = SafetensorsIndex.open(ckpt)
    x = torch.randn(2, 32)
    ref_out = x
    for blk in ref.blocks:
        ref_out = blk(ref_out)

    # 1. Tight RAM: 5 blocks (20 KiB total), VRAM holds 2 resident + 2 streaming slots (16 KiB),
    #    RAM holds ONLY 3 blocks (12 KiB < 20 KiB model!). Cooling resident blocks on load lets
    #    the 3 offloaded blocks evict them on Step 1 -> 0 disk reads on Steps 2..5!
    rt = GpuRuntime.fake()
    store_tight = WeightStore(
        rt, max_pinned_bytes=3 * 4096, max_pageable_bytes=0, chunk_bytes=4096, io_buffer_bytes=4096
    )
    with torch.device("meta"):
        shell = nn.Module()
        shell.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(5)])
    loader = ModelLoader(shell, idx, store=store_tight, device="cpu", offload_blocks=shell.blocks)
    loader.load(vram_bytes=4 * 4096)
    assert loader.num_resident_blocks == 2 and loader.num_streamed_blocks == 3
    assert store_tight.stats.pinned_reserved_bytes == 3 * 4096

    def _run(m: nn.Module, ldr: ModelLoader[nn.Module]) -> torch.Tensor:
        h = x
        for blk in stream_blocks(m.blocks, ldr):  # type: ignore[arg-type]
            h = blk(h)
        return h

    torch.testing.assert_close(_run(shell, loader), ref_out)
    reads_after_step1 = store_tight.stats.disk_reads
    for _ in range(4):
        torch.testing.assert_close(_run(shell, loader), ref_out)
    assert store_tight.stats.disk_reads == reads_after_step1
    loader.close()

    # 2. Plentiful RAM: cooled resident weights stay warm -> unload + reload hits RAM with 0 disk reads.
    store_big = WeightStore(
        rt, max_pinned_bytes=16 * 4096, max_pageable_bytes=0, chunk_bytes=4096, io_buffer_bytes=4096
    )
    with torch.device("meta"):
        shell2 = nn.Module()
        shell2.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(5)])
    loader2 = ModelLoader(shell2, idx, store=store_big, device="cpu", offload_blocks=shell2.blocks)
    loader2.load(vram_bytes=None)
    reads_first = store_big.stats.disk_reads
    loader2.unload()
    loader2.load(vram_bytes=None)
    assert store_big.stats.disk_reads == reads_first
    loader2.close()


def test_model_loader_auto_pinned_reserve_tables_and_all_vram_skip(tmp_path: Path) -> None:
    """Auto pinned pre-growth skips RowStore-only offload_tables and all-VRAM models."""
    rt = GpuRuntime.fake()
    store_tbl = WeightStore(
        rt, max_pinned_bytes=16 * 4096, max_pageable_bytes=0, chunk_bytes=4096, io_buffer_bytes=4096
    )
    save_file({"weight": torch.randn(16, 32)}, tmp_path / "emb.safetensors")
    emb_idx = SafetensorsIndex.open(tmp_path / "emb.safetensors")
    with torch.device("meta"):
        emb = nn.Embedding(16, 32)
    tbl_loader = ModelLoader(emb, emb_idx, store=store_tbl, device="cpu", offload_tables=(emb,))
    tbl_loader.load(vram_bytes=tbl_loader.min_vram_bytes)
    assert store_tbl.stats.pinned_reserved_bytes == 0
    tbl_loader.close()

    # All-VRAM blocks (`vram_bytes=None`): only the transferred weights use slabs (no extra reserve).
    store_all = WeightStore(
        rt, max_pinned_bytes=16 * 4096, max_pageable_bytes=0, chunk_bytes=4096, io_buffer_bytes=4096
    )
    save_file({"blocks.0.weight": torch.randn(32, 32)}, tmp_path / "one.safetensors")
    one_idx = SafetensorsIndex.open(tmp_path / "one.safetensors")
    with torch.device("meta"):
        one_mod = nn.Module()
        one_mod.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False)])
    all_loader = ModelLoader(
        one_mod, one_idx, store=store_all, device="cpu", offload_blocks=one_mod.blocks
    )
    all_loader.load(vram_bytes=None)
    assert store_all.stats.pinned_reserved_bytes == 4096
    all_loader.close()


@GPU
def test_live_gpu_offload_slices_auto_pinned_reserve_and_host_node_caching(tmp_path: Path) -> None:
    """Offloaded slices auto-reserve pinned slabs on load and cache Host-Node misses with 0 disk re-reads."""
    from piper_loader import stream_slices

    torch.manual_seed(8403)
    rt = GpuRuntime.auto()
    store = WeightStore(
        rt, max_pinned_bytes=16 * 4096, max_pageable_bytes=0, chunk_bytes=4096, io_buffer_bytes=4096
    )
    w_cpu = torch.randn(4, 32, 32, dtype=torch.float32)  # 4 slices × 4096 B
    save_file({"w": w_cpu}, tmp_path / "experts.safetensors")
    exp_idx = SafetensorsIndex.open(tmp_path / "experts.safetensors")
    with torch.device("meta"):
        exp_mod = nn.Module()
        exp_mod.register_buffer("w", torch.empty(4, 32, 32, dtype=torch.float32))
    loader = ModelLoader(
        exp_mod, exp_idx, store=store, device="cuda:0", offload_slices=(exp_mod,), max_active_slices=1
    )
    loader.load(vram_bytes=loader.min_vram_bytes)
    # 4 slices × 4096 B = 16384 B pre-reserved BEFORE any slice is streamed!
    assert store.stats.pinned_reserved_bytes == 4 * 4096

    # Stream all 4 slices one at a time (1 VRAM slot -> forces miss every call):
    # pass 1 reads each slice from NVMe and admits it into the pre-reserved pinned slabs!
    for sid in range(4):
        ids = torch.tensor([sid], dtype=torch.int32, device="cuda:0")
        for views, slots, _, _ in stream_slices(exp_mod, loader, ids):
            torch.testing.assert_close(views["w"][slots[0]].cpu(), w_cpu[sid])
    torch.cuda.synchronize()
    reads_after_pass1 = store.stats.disk_reads
    assert store.stats.num_pinned_entries == 4

    # Pass 2 misses VRAM every call (1 slot), yet hits pinned RAM with ZERO disk re-reads!
    for sid in range(4):
        ids = torch.tensor([sid], dtype=torch.int32, device="cuda:0")
        for views, slots, _, _ in stream_slices(exp_mod, loader, ids):
            torch.testing.assert_close(views["w"][slots[0]].cpu(), w_cpu[sid])
    torch.cuda.synchronize()
    assert store.stats.disk_reads == reads_after_pass1
    assert store.stats.pinned_hits >= 4
    loader.close()


def test_model_loader_model_switch_unload_cools_into_pageable_and_admits_model_b_step1(
    tmp_path: Path,
) -> None:
    """Model A unload() cools weights so Model B enters pinned on Step 1 and demotes A to pageable."""
    torch.manual_seed(8402)
    wa = {f"blocks.{i}.weight": torch.randn(32, 32) for i in range(4)}
    wb = {f"blocks.{i}.weight": torch.randn(32, 32) for i in range(4)}
    save_file(wa, tmp_path / "ma.safetensors")
    save_file(wb, tmp_path / "mb.safetensors")
    idx_a = SafetensorsIndex.open(tmp_path / "ma.safetensors")
    idx_b = SafetensorsIndex.open(tmp_path / "mb.safetensors")

    rt = GpuRuntime.fake()
    store = WeightStore(
        rt,
        max_pinned_bytes=4 * 4096,
        max_pageable_bytes=4 * 4096,
        chunk_bytes=4096,
        io_buffer_bytes=4096,
    )
    with torch.device("meta"):
        mod_a = nn.Module()
        mod_a.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])
        mod_b = nn.Module()
        mod_b.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])

    la = ModelLoader(mod_a, idx_a, store=store, device="cpu", offload_blocks=mod_a.blocks)
    lb = ModelLoader(mod_b, idx_b, store=store, device="cpu", offload_blocks=mod_b.blocks)

    la.load(vram_bytes=None)
    assert store.stats.num_pinned_entries == 4
    la.unload()

    # Loading B on Step 1 immediately enters pinned and demotes cooled A into pageable!
    lb.load(vram_bytes=None)
    assert store.stats.num_pinned_entries == 4
    assert store.stats.num_pageable_entries == 4
    assert store.stats.demotions == 4
    lb.unload()

    # Reloading A hits pageable (0 new disk reads) and promotes A back to pinned!
    reads_before = store.stats.disk_reads
    la.load(vram_bytes=None)
    assert store.stats.disk_reads == reads_before
    assert store.stats.promotions == 4
    for i in range(4):
        torch.testing.assert_close(mod_a.blocks[i].weight, wa[f"blocks.{i}.weight"])
    la.close()
    lb.close()


def test_default_ram_budgets_linux_zero_pageable() -> None:
    """On Linux, default_ram_budgets() allocates 80% pinned and 0 pageable."""
    import sys

    from piper_loader import default_ram_budgets

    pinned, pageable = default_ram_budgets()
    assert pinned > 0
    if sys.platform == "linux":
        assert pageable == 0


@GPU
def test_live_gpu_captured_stream_blocks_caches_large_weights_over_4mib(tmp_path: Path) -> None:
    """Captured stream_blocks weights > 4 MiB admit full payloads into pre-reserved pinned RAM."""
    torch.manual_seed(8405)
    # Each block weight is 6.25 MiB (> 4 MiB GraphStager bounce slot -> split across 2 chunks).
    weights = {f"blocks.{i}.weight": torch.randn(1280, 1280, dtype=torch.float32) for i in range(4)}
    save_file(weights, tmp_path / "big_blocks.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "big_blocks.safetensors")

    rt = GpuRuntime.auto()
    store = WeightStore(
        rt,
        max_pinned_bytes=64 * 1024 * 1024,
        max_pageable_bytes=0,
        chunk_bytes=16 * 1024 * 1024,
    )
    with torch.device("meta"):
        model = nn.Module()
        model.blocks = nn.ModuleList([nn.Linear(1280, 1280, bias=False) for _ in range(4)])

    loader = ModelLoader(model, idx, store=store, device="cuda:0", offload_blocks=model.blocks)
    loader.load(vram_bytes=loader.min_vram_bytes)
    assert loader.num_resident_blocks == 0
    assert store.stats.pinned_reserved_bytes >= 25 * 1024 * 1024

    x = torch.randn(1, 1280, device="cuda:0")
    expected = x.cpu()
    for i in range(4):
        expected = expected @ weights[f"blocks.{i}.weight"].T

    out = torch.empty_like(x)
    s = torch.cuda.Stream(device="cuda:0")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        h = x
        for blk in stream_blocks(model.blocks, loader):
            h = blk(h)
        out.copy_(h)
    torch.cuda.synchronize()

    # Replay 1 admits all 4 large weights into pre-reserved pinned slabs (1 disk read per weight).
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)
    assert store.stats.num_pinned_entries == 4
    reads_after_r1 = store.stats.disk_reads

    # Replay 2 & 3 hit pinned RAM for every chunk with ZERO additional disk reads!
    for _ in range(2):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)
    assert store.stats.disk_reads == reads_after_r1
    assert store.stats.pinned_hits >= 16

    del graph
    loader.close()


@GPU
def test_live_gpu_coresident_offloaded_models_reserve_on_top_of_active_pinned(tmp_path: Path) -> None:
    """Loading offloaded Model B while Model A is active grows pinned slabs instead of starving."""
    torch.manual_seed(8406)
    dev_b = "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"
    wa = {f"blocks.{i}.weight": torch.randn(768, 768, dtype=torch.float32) for i in range(4)}  # 4 x 2.25 MiB = 9 MiB
    wb = {f"blocks.{i}.weight": torch.randn(768, 768, dtype=torch.float32) for i in range(4)}  # 9 MiB
    save_file(wa, tmp_path / "a.safetensors")
    save_file(wb, tmp_path / "b.safetensors")
    idx_a = SafetensorsIndex.open(tmp_path / "a.safetensors")
    idx_b = SafetensorsIndex.open(tmp_path / "b.safetensors")

    rt = GpuRuntime.auto()
    store = WeightStore(
        rt,
        max_pinned_bytes=32 * 1024 * 1024,
        max_pageable_bytes=0,
        chunk_bytes=8 * 1024 * 1024,
    )
    with torch.device("meta"):
        ma = nn.Module()
        ma.blocks = nn.ModuleList([nn.Linear(768, 768, bias=False) for _ in range(4)])
        mb = nn.Module()
        mb.blocks = nn.ModuleList([nn.Linear(768, 768, bias=False) for _ in range(4)])

    la = ModelLoader(ma, idx_a, store=store, device="cuda:0", offload_blocks=ma.blocks)
    la.load(vram_bytes=la.min_vram_bytes)
    xa = torch.randn(1, 768, device="cuda:0")
    for _ in range(3):
        for blk in stream_blocks(ma.blocks, la):
            _ = blk(xa)
    torch.cuda.synchronize("cuda:0")
    assert store.stats.num_pinned_entries == 4

    # Model B loads offloaded on dev_b: must pre-reserve slabs on top of active Model A!
    lb = ModelLoader(mb, idx_b, store=store, device=dev_b, offload_blocks=mb.blocks)
    lb.load(vram_bytes=lb.min_vram_bytes)
    assert store.stats.pinned_reserved_bytes >= 18 * 1024 * 1024

    xb = torch.randn(1, 768, device=dev_b)
    sb = torch.cuda.Stream(device=dev_b)
    torch.cuda.synchronize(dev_b)
    gb = torch.cuda.CUDAGraph()
    with torch.cuda.device(dev_b), torch.cuda.graph(gb, stream=sb):
        for blk in stream_blocks(mb.blocks, lb):
            _ = blk(xb)
    torch.cuda.synchronize(dev_b)

    with torch.cuda.device(dev_b):
        gb.replay()
    torch.cuda.synchronize(dev_b)
    assert store.stats.num_pinned_entries == 8
    reads_after_r1 = store.stats.disk_reads

    for _ in range(2):
        with torch.cuda.device(dev_b):
            gb.replay()
        torch.cuda.synchronize(dev_b)
    assert store.stats.disk_reads == reads_after_r1

    del gb
    lb.close()
    la.close()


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
    # Keep slices all-VRAM on CPU fake runtime while offloading blocks to stream async DMA tickets.
    slice_full = ldr._slice_loaders[0].full_vram_bytes
    ldr.load(vram_bytes=slice_full + ldr._blocks.vram_for(0), adapters=[ad])
    assert ldr.num_streamed_blocks == 3
    tracked_wids = [
        *ldr._blocks._owned_mem_wids,
        *ldr._slice_loaders[0].all_weight_ids(),
        *ldr._adapter_plan.owned_mem_wids,
    ]
    assert tracked_wids

    # Stream blocks to stamp async DMA tickets without closing/unloading afterward.
    for blk in stream_blocks(mod.blocks, ldr):
        _ = blk.weight.shape

    assert ldr._guard.has_pending_tickets()
    assert host.stats.num_pinned_entries > 0
    slot_pool = next(iter(ldr._blocks._slots_by_layout.values()))
    slot_buf_ref = weakref.ref(slot_pool[0].raw_by_weight[0][0])
    del slot_pool, blk
    del ldr, ad, mod
    gc.collect()

    assert slot_buf_ref() is None
    assert host.stats.num_pinned_entries == 0
    for wid in tracked_wids:
        with pytest.raises(ValueError, match="unknown WeightId"):
            host._raw.weight_nbytes(wid)
    del host
    gc.collect()
    st = rt.fake_stats()
    assert st["events_created"] > 0 and st["events_created"] == st["events_destroyed"]


def test_adapter_epoch_deduplicates_and_increments_monotonically(tmp_path: Path) -> None:
    """Adapter epoch deduplicates active plans, increments monotonically, and distinguishes reshaped FileSlices."""
    _, host = _fake_host()
    with torch.device("meta"):
        mod = nn.Sequential(nn.Linear(8, 8, bias=False))
    base = torch.zeros((8, 8))
    ldr = ModelLoader(mod, {"0.weight": base}, store=host, device="cpu").load()
    assert ldr.adapter_epoch == 0

    d1 = torch.ones((8, 8))
    d2 = torch.full((8, 8), 2.0)
    a1 = Adapter({"0.weight": d1})
    a2 = Adapter({"0.weight": d2})

    ldr.set_adapters([a1], [0.5])
    assert ldr.adapter_epoch == 1
    torch.testing.assert_close(mod[0].weight.detach(), torch.full((8, 8), 0.5))

    # Identical active plan is a no-op with the same epoch.
    ldr.set_adapters([a1], [0.5])
    assert ldr.adapter_epoch == 1

    # Clearing returns to epoch 0; re-applying a1 gets a fresh monotonic epoch (never reusing 1).
    ldr.set_adapters([])
    assert ldr.adapter_epoch == 0
    ldr.set_adapters([a1], [0.5])
    assert ldr.adapter_epoch == 2

    # Swapping to a2 advances epoch and updates weights cleanly.
    ldr.set_adapters([a2], [1.0])
    assert ldr.adapter_epoch == 3
    torch.testing.assert_close(mod[0].weight.detach(), d2)

    # Distinct reshaped views of the same backing FileSlice must NOT deduplicate as a no-op.
    ckpt = tmp_path / "reshaped_adapter.safetensors"
    raw = torch.arange(64, dtype=torch.float32)
    save_file({"w": raw}, ckpt)
    sl = SafetensorsIndex.open(ckpt)["w"]
    r_4x16 = Adapter(values={"0.weight": sl.reshape(4, 16)})
    r_8x8 = Adapter(values={"0.weight": sl.reshape(8, 8)})

    ldr.set_adapters([r_4x16])
    assert ldr.adapter_epoch == 4 and tuple(mod[0].weight.shape) == (4, 16)
    ldr.set_adapters([r_8x8])
    assert ldr.adapter_epoch == 5 and tuple(mod[0].weight.shape) == (8, 8)
    torch.testing.assert_close(mod[0].weight.detach(), raw.reshape(8, 8))
    ldr.close()
