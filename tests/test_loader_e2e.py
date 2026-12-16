"""End-to-end tests for piper-loader (safetensors, HostStore, ModelLoader, adapters, stream_slices)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from piper_loader import (
    Adapter,
    GpuRuntime,
    HostStore,
    ModelLoader,
    ModelLoaderStats,
    SafetensorsIndex,
    TicketRing,
    stream,
    stream_slices,
    use,
)
from tests._helpers import GPU, make_fake_host as _make_fake_host, save_file


def test_safetensors_sharded_index_and_dim0_sharding(tmp_path: Path) -> None:
    w0 = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    w1 = torch.arange(100, 116, dtype=torch.float32).reshape(2, 8)
    save_file({"a": w0}, tmp_path / "shard0.safetensors")
    save_file({"b": w1}, tmp_path / "shard1.safetensors")
    idx_file = tmp_path / "model.safetensors.index.json"
    idx_file.write_text(
        json.dumps({"weight_map": {"a": "shard0.safetensors", "b": "shard1.safetensors"}})
    )

    idx = SafetensorsIndex.open(idx_file, allow_external_symlinks=False)
    assert len(idx) == 2
    torch.testing.assert_close(idx["a"].read_cpu(), w0)
    torch.testing.assert_close(idx["b"].read_cpu(), w1)

    # Zero-copy dim-0 sharding (e.g. TP=2 split across 2 GPUs).
    rank0, rank1 = idx["a"].split((2, 2), dim=0)
    torch.testing.assert_close(rank0.read_cpu(), w0[:2])
    torch.testing.assert_close(rank1.read_cpu(), w0[2:])


def test_host_store_pinned_pageable_and_sp_multi_gpu_fanout(tmp_path: Path) -> None:
    t0 = torch.randn(32, 32, dtype=torch.float32)  # 4096 bytes
    t1 = torch.randn(32, 32, dtype=torch.float32)  # 4096 bytes
    t2 = torch.randn(32, 32, dtype=torch.float32)  # 4096 bytes
    ckpt = tmp_path / "dit.safetensors"
    save_file({"b0": t0, "b1": t1, "b2": t2}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt, ring, host = _make_fake_host(
        max_pinned_bytes=4096,
        max_pageable_bytes=8192,
        slab_bytes=4096,
    )
    w0 = host.register(idx["b0"])
    w1 = host.register(idx["b1"])
    w2 = host.register(idx["b2"])

    # Simulate SP=2 (two GPUs fanning out from ONE shared HostStore copy!).
    gpu0_dst = torch.empty_like(t0)
    gpu1_dst = torch.empty_like(t0)
    host.transfer_to_gpu(w0, gpu0_dst, stream=1, tickets=ring, cache_in_ram=True)
    host.transfer_to_gpu(w0, gpu1_dst, stream=2, tickets=ring, cache_in_ram=True)
    torch.testing.assert_close(gpu0_dst, t0)
    torch.testing.assert_close(gpu1_dst, t0)
    assert host.stats.disk_reads == 1
    assert host.stats.pinned_hits == 1

    # Loading w1 demotes w0 to pageable RAM; reloading w0 promotes back with 0 disk reads.
    dst = torch.empty_like(t1)
    host.transfer_to_gpu(w1, dst, stream=1, tickets=ring, cache_in_ram=True)
    torch.testing.assert_close(dst, t1)
    assert host.stats.demotions == 1

    reads_before = host.stats.disk_reads
    host.transfer_to_gpu(w0, dst, stream=1, tickets=ring, cache_in_ram=True)
    torch.testing.assert_close(dst, t0)
    assert host.stats.disk_reads == reads_before
    assert host.stats.promotions == 1

    # cache_in_ram=False streams via bounce ring without evicting pinned/pageable.
    host.transfer_to_gpu(w2, dst, stream=1, tickets=ring, cache_in_ram=False)
    torch.testing.assert_close(dst, t2)
    assert rt.fake_stats()["h2d_calls"] >= 5


class _MiniDit(nn.Module):
    def __init__(self, dim: int = 16, num_blocks: int = 4) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim, bias=False)
        self.blocks = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_blocks)])
        self.head = nn.Linear(dim, dim, bias=False)
        self.requires_grad_(False)


def test_model_loader_dit_streaming_resident_and_lora_hotswap(tmp_path: Path) -> None:
    torch.manual_seed(7)
    ref = _MiniDit(dim=16, num_blocks=4)
    ckpt = tmp_path / "mini_dit.safetensors"
    save_file(ref.state_dict(), ckpt)
    idx = SafetensorsIndex.open(ckpt)

    x = torch.randn(2, 16)

    def _run_model(m: _MiniDit, inp: torch.Tensor, loader: ModelLoader | None = None) -> torch.Tensor:
        with use(m.embed, loader):
            h = m.embed(inp)
        for blk in stream(m.blocks, loader, next=m.head):
            h = torch.relu(blk(h))
        with use(m.head, loader):
            return m.head(h)

    base_out = _run_model(ref, x)

    # Build file-backed LoRA with per-path strength map + full-rank broadcast delta.
    lora_a0 = torch.randn(4, 16) * 0.1
    lora_b0 = torch.randn(16, 4) * 0.1
    lora_a2 = torch.randn(4, 16) * 0.1
    lora_b2 = torch.randn(16, 4) * 0.1
    row_bcast = torch.randn(1, 16) * 0.05  # broadcasts onto (16, 16)
    lora_ckpt = tmp_path / "mini_dit_lora.safetensors"
    save_file(
        {
            "blocks.0.lora_A.weight": lora_a0,
            "blocks.0.lora_B.weight": lora_b0,
            "blocks.0.alpha": torch.tensor(8.0),
            "blocks.2.lora_A.weight": lora_a2,
            "blocks.2.lora_B.weight": lora_b2,
            "head.weight": row_bcast,
        },
        lora_ckpt,
    )
    lora_idx = SafetensorsIndex.open(lora_ckpt)
    adapter = Adapter({k: lora_idx[k] for k in lora_idx})
    strengths = {"": 1.0, "blocks.0": 0.5, "blocks.2": 0.0}

    # Exact reference with adapter applied.
    ref_lora = _MiniDit(dim=16, num_blocks=4)
    ref_lora.load_state_dict(ref.state_dict())
    ref_lora.blocks[0].weight.addmm_(lora_b0, lora_a0, alpha=0.5 * (8.0 / 4.0))
    ref_lora.head.weight.add_(row_bcast, alpha=1.0)
    lora_out = _run_model(ref_lora, x)

    # Bind shell model via module-first ModelLoader (embed & head stay resident; blocks stream).
    _, ring, host = _make_fake_host()
    shell = _MiniDit(dim=16, num_blocks=4)
    loader = ModelLoader(
        shell,
        idx,
        host=host,
        device="cpu",
        offload=(shell.blocks,),
        tickets=ring,
    )

    # 1) Streaming mode (`vram_bytes=min_vram_bytes` pins embed+head resident, streams all 4 blocks).
    assert loader.load(vram_bytes=loader.min_vram_bytes) is loader
    assert loader.is_offloaded
    assert loader.pinned_block_count == 0
    assert loader.streamed_block_count == 4

    torch.testing.assert_close(_run_model(shell, x, loader), base_out, rtol=1e-5, atol=1e-5)
    assert isinstance(loader.stats, ModelLoaderStats)
    assert loader.stats.prefetches >= 3
    assert loader.stats.hits >= 3

    # Hot-swap LoRA in streaming mode -> updates resident head + invalidates streamed blocks!
    loader.set_adapters([adapter], [strengths])
    torch.testing.assert_close(_run_model(shell, x, loader), lora_out, rtol=1e-5, atol=1e-5)

    # 2) Full-VRAM all-resident mode + selective LoRA hot-swap (only dirty weights reload).
    loader.load(vram_bytes=None, adapters=[])
    assert not loader.is_offloaded
    torch.testing.assert_close(_run_model(shell, x, loader), base_out, rtol=1e-5, atol=1e-5)

    reads_before = host.stats.disk_reads
    loader.set_adapters([adapter], [strengths])
    assert host.stats.disk_reads == reads_before  # zero disk reloads — served from pinned RAM!
    torch.testing.assert_close(_run_model(shell, x, loader), lora_out, rtol=1e-5, atol=1e-5)

    # Swap back to no adapter -> restores exact pristine base weights!
    loader.set_adapters([])
    torch.testing.assert_close(_run_model(shell, x, loader), base_out, rtol=1e-5, atol=1e-5)


def test_model_loader_offload_slices_plain_and_reload(tmp_path: Path) -> None:
    torch.manual_seed(11)
    up = torch.randint(0, 255, (4, 128), dtype=torch.uint8)
    scale = torch.randn(4, 8, dtype=torch.float32)
    ckpt = tmp_path / "moe.safetensors"
    save_file({"experts.up": up, "experts.scale": scale}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    class _SliceMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Module()
            self.experts.register_buffer("up", torch.empty((4, 128), dtype=torch.uint8))
            self.experts.register_buffer("scale", torch.empty((4, 8), dtype=torch.float32))

    _, ring, host = _make_fake_host()
    with torch.device("meta"):
        shell = _SliceMod()
    loader = ModelLoader(
        shell, idx, host=host, device="cpu", offload_slices=(shell.experts,), tickets=ring
    ).load()
    assert not loader.is_offloaded
    ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    passes = list(stream_slices(shell.experts, loader, ids))
    assert len(passes) == 1
    views, out_ids, smap, acc = passes[0]
    assert smap is None and acc is False and out_ids.tolist() == [0, 1, 2, 3]
    torch.testing.assert_close(views["up"], up)
    torch.testing.assert_close(views["scale"], scale)
    loader.unload()
    assert not loader.is_loaded and not loader.is_closed
    loader.load()
    assert loader.is_loaded
    loader.close()
    assert loader.is_closed


@GPU
def test_gpu_cuda_graph_capture_and_replay_resident_modes(tmp_path: Path) -> None:
    torch.manual_seed(99)
    device = torch.device("cuda")
    ref = _MiniDit(dim=32, num_blocks=3).to(device)
    ckpt = tmp_path / "gpu_dit.safetensors"
    save_file({k: v.cpu() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.auto()
    ring = TicketRing(rt, device=device)
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)

    shell = _MiniDit(dim=32, num_blocks=3)
    loader = ModelLoader(shell, idx, host=host, device=device, offload=(shell.blocks,), tickets=ring)
    loader.load(vram_bytes=None)

    x_buf = torch.randn(2, 32, device=device)
    out_buf = torch.empty_like(x_buf)

    def _step() -> None:
        h = shell.embed(x_buf)
        for blk in stream(shell.blocks, loader):
            h = torch.relu(blk(h))
        out_buf.copy_(shell.head(h))

    _step()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _step()

    fresh = torch.randn(2, 32, device=device)
    x_buf.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize(device)
    expected = ref.head(
        torch.relu(ref.blocks[2](torch.relu(ref.blocks[1](torch.relu(ref.blocks[0](ref.embed(fresh)))))))
    )
    torch.testing.assert_close(out_buf, expected, rtol=1e-5, atol=1e-5)
