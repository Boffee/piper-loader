"""End-to-end tests for piper-loader (safetensors, HostStore, UnitLoader, adapters, ExpertPool)."""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from torch import nn

from piper_loader import (
    Adapter,
    ExpertPool,
    GpuRuntime,
    HostStore,
    SafetensorsIndex,
    SlotSchema,
    TicketRing,
    UnitLoader,
)
from piper_loader.host_store import tensor_to_bytes

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")

_ST_DTYPE = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}


def save_file(tensors: Mapping[str, torch.Tensor], path: Path) -> None:
    """Minimal numpy-free `.safetensors` writer for tests."""
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, t in tensors.items():
        raw = tensor_to_bytes(t.detach().cpu().contiguous())
        header[name] = {
            "dtype": _ST_DTYPE[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _make_fake_host(
    *,
    max_pinned_bytes: int = 16 * 1024 * 1024,
    max_private_bytes: int = 16 * 1024 * 1024,
    slab_bytes: int = 64 * 1024,
) -> tuple[GpuRuntime, TicketRing, HostStore]:
    rt = GpuRuntime.fake()
    ring = TicketRing(rt, capacity=128)
    host = HostStore(
        rt,
        max_pinned_bytes=max_pinned_bytes,
        max_private_bytes=max_private_bytes,
        slab_bytes=slab_bytes,
        bounce_slots=2,
        bounce_slot_bytes=64 * 1024,
    )
    return rt, ring, host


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


def test_host_store_tier2a_tier2b_and_sp_multi_gpu_fanout(tmp_path: Path) -> None:
    t0 = torch.randn(32, 32, dtype=torch.float32)  # 4096 bytes
    t1 = torch.randn(32, 32, dtype=torch.float32)  # 4096 bytes
    t2 = torch.randn(32, 32, dtype=torch.float32)  # 4096 bytes
    ckpt = tmp_path / "dit.safetensors"
    save_file({"b0": t0, "b1": t1, "b2": t2}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt, ring, host = _make_fake_host(
        max_pinned_bytes=4096,
        max_private_bytes=8192,
        slab_bytes=4096,
    )
    w0 = host.register(idx["b0"])
    w1 = host.register(idx["b1"])
    w2 = host.register(idx["b2"])

    # Simulate SP=2 (two GPUs fanning out from ONE shared HostStore copy!).
    gpu0_dst = torch.empty_like(t0)
    gpu1_dst = torch.empty_like(t0)
    host.transfer_to_tensor(w0, gpu0_dst, stream=1, tickets=ring, cache_in_ram=True)
    host.transfer_to_tensor(w0, gpu1_dst, stream=2, tickets=ring, cache_in_ram=True)
    torch.testing.assert_close(gpu0_dst, t0)
    torch.testing.assert_close(gpu1_dst, t0)
    assert host.stats.disk_reads == 1
    assert host.stats.tier2a_hits == 1

    # Loading w1 demotes w0 to Tier 2b private RAM; reloading w0 promotes back with 0 disk reads.
    dst = torch.empty_like(t1)
    host.transfer_to_tensor(w1, dst, stream=1, tickets=ring, cache_in_ram=True)
    torch.testing.assert_close(dst, t1)
    assert host.stats.demotions == 1

    reads_before = host.stats.disk_reads
    host.transfer_to_tensor(w0, dst, stream=1, tickets=ring, cache_in_ram=True)
    torch.testing.assert_close(dst, t0)
    assert host.stats.disk_reads == reads_before
    assert host.stats.promotions == 1

    # cache_in_ram=False streams via bounce ring without evicting Tier 2a/2b.
    host.transfer_to_tensor(w2, dst, stream=1, tickets=ring, cache_in_ram=False)
    torch.testing.assert_close(dst, t2)
    assert rt.fake_stats()["h2d_calls"] >= 5


class _MiniDit(nn.Module):
    def __init__(self, dim: int = 16, num_blocks: int = 4) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim, bias=False)
        self.blocks = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_blocks)])
        self.head = nn.Linear(dim, dim, bias=False)
        self.requires_grad_(False)


def test_unit_loader_dit_streaming_install_all_and_lora_hotswap(tmp_path: Path) -> None:
    torch.manual_seed(7)
    ref = _MiniDit(dim=16, num_blocks=4)
    ckpt = tmp_path / "mini_dit.safetensors"
    save_file(ref.state_dict(), ckpt)
    idx = SafetensorsIndex.open(ckpt)

    x = torch.randn(2, 16)

    def _run_ref(m: _MiniDit, inp: torch.Tensor) -> torch.Tensor:
        h = m.embed(inp)
        for blk in m.blocks:
            h = torch.relu(blk(h))
        return m.head(h)

    base_out = _run_ref(ref, x)

    # Build LoRA with per-path strength map + dense bias/delta + broadcast update.
    lora_a0 = torch.randn(4, 16) * 0.1
    lora_b0 = torch.randn(16, 4) * 0.1
    lora_a2 = torch.randn(4, 16) * 0.1
    lora_b2 = torch.randn(16, 4) * 0.1
    row_bcast = torch.randn(1, 16) * 0.05  # broadcasts onto (16, 16)
    adapter = Adapter.from_state_dict(
        {
            "blocks.0.lora_A.weight": lora_a0,
            "blocks.0.lora_B.weight": lora_b0,
            "blocks.0.alpha": torch.tensor(8.0),
            "blocks.2.lora_A.weight": lora_a2,
            "blocks.2.lora_B.weight": lora_b2,
            "head.weight": row_bcast,
        }
    )
    strengths = {"": 1.0, "blocks.0": 0.5, "blocks.2": 0.0}

    # Exact reference with adapter applied.
    ref_lora = _MiniDit(dim=16, num_blocks=4)
    ref_lora.load_state_dict(ref.state_dict())
    ref_lora.blocks[0].weight.addmm_(lora_b0, lora_a0, alpha=0.5 * (8.0 / 4.0))
    ref_lora.head.weight.add_(row_bcast, alpha=1.0)
    lora_out = _run_ref(ref_lora, x)

    # Bind shell model via UnitLoader.
    _, ring, host = _make_fake_host()
    shell = _MiniDit(dim=16, num_blocks=4)
    loader = UnitLoader(host, device="cpu", tickets=ring)
    loader.register_unit("embed", shell.embed, {"weight": idx["embed.weight"]})
    for i in range(4):
        loader.register_unit(
            f"blocks.{i}",
            shell.blocks[i],
            {"weight": idx[f"blocks.{i}.weight"]},
        )
    loader.register_unit("head", shell.head, {"weight": idx["head.weight"]})

    # 1) Streaming mode with explicit prefetch across embed -> blocks -> head.
    loader.prepare_streaming(slots_per_layout=2)

    def _run_streamed(inp: torch.Tensor) -> torch.Tensor:
        with loader.use_unit("embed", prefetch="blocks.0"):
            h = shell.embed(inp)
        for i in range(4):
            nxt = f"blocks.{i + 1}" if i + 1 < 4 else "head"
            with loader.use_unit(f"blocks.{i}", prefetch=nxt):
                h = torch.relu(shell.blocks[i](h))
        with loader.use_unit("head"):
            return shell.head(h)

    torch.testing.assert_close(_run_streamed(x), base_out, rtol=1e-5, atol=1e-5)
    assert loader.streamer_stats()["prefetches"] >= 4
    assert loader.streamer_stats()["hits"] >= 4

    # Hot-swap LoRA in streaming mode -> adapter_epoch bumps and re-merges automatically!
    loader.set_adapters([adapter], [strengths])
    torch.testing.assert_close(_run_streamed(x), lora_out, rtol=1e-5, atol=1e-5)

    # 2) Full-VRAM all-resident mode + selective LoRA hot-swap (only dirty weights reload).
    loader.install_all()
    assert loader.is_all_resident
    torch.testing.assert_close(_run_ref(shell, x), base_out, rtol=1e-5, atol=1e-5)

    reads_before = host.stats.disk_reads
    loader.set_adapters([adapter], [strengths])
    assert host.stats.disk_reads == reads_before  # zero disk reloads — served from Tier 2a!
    torch.testing.assert_close(_run_ref(shell, x), lora_out, rtol=1e-5, atol=1e-5)

    # Swap back to no adapter -> restores exact pristine base weights!
    loader.set_adapters([])
    torch.testing.assert_close(_run_ref(shell, x), base_out, rtol=1e-5, atol=1e-5)


def test_expert_pool_full_vram_miss_list_waves_policies_and_resize(tmp_path: Path) -> None:
    torch.manual_seed(11)
    schema = SlotSchema({"up": 128, "scale": (torch.float32, (8,))})

    # Write 2 layers x 4 experts into a safetensors checkpoint.
    raw_tensors: dict[str, torch.Tensor] = {}
    for layer in range(2):
        for eid in range(4):
            raw_tensors[f"L{layer}.e{eid}.up"] = torch.randint(
                0, 255, (96 + 8 * eid,), dtype=torch.uint8
            )
            raw_tensors[f"L{layer}.e{eid}.scale"] = torch.randn(8, dtype=torch.float32)
    ckpt = tmp_path / "moe.safetensors"
    save_file(raw_tensors, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    for policy in ("s3_fifo", "w_tinylfu", "lru"):
        rt, ring, host = _make_fake_host()
        pool = ExpertPool(
            host,
            schema,
            max_slots=8,
            device="cpu",
            scratch_slots=2,
            policy=policy,
            tickets=ring,
        )
        for layer in range(2):
            pool.register_group(
                f"L{layer}",
                [
                    {
                        "up": idx[f"L{layer}.e{eid}.up"],
                        "scale": idx[f"L{layer}.e{eid}.scale"],
                    }
                    for eid in range(4)
                ],
            )

        # Full-VRAM resident_views(): 0 per-layer calls, exact contents, 1 exit event!
        with pool.resident_views() as res:
            assert pool.is_resident()
            for layer in range(2):
                smap = res.expert_to_slot[f"L{layer}"]
                for eid in range(4):
                    sid = int(smap[eid].item())
                    assert sid >= 0
                    expected_up = raw_tensors[f"L{layer}.e{eid}.up"]
                    torch.testing.assert_close(
                        res.views["up"][sid, : expected_up.nbytes], expected_up
                    )
                    torch.testing.assert_close(
                        res.views["scale"][sid], raw_tensors[f"L{layer}.e{eid}.scale"]
                    )
            with pytest.raises(RuntimeError, match="cannot resize"):
                pool.resize(4)
            ev_before = rt.fake_stats()["events_recorded"]
        assert rt.fake_stats()["events_recorded"] - ev_before == 1

        # Step-boundary shrink to 3 slots (50/50 partial offload simulation!).
        pool.resize(3, new_scratch_slots=2)
        assert pool.stats()["max_slots"] == 3
        assert pool.stats()["resident_slots"] == 3

        # Pin an expert, run prefill bypass in scratch, and run zero-stall miss-list path.
        pool.prefetch("L0", [0, 1])
        pinned = pool.pin("L0", [0])
        assert pinned == 1
        with pool.waves("L1", [0, 1, 2, 3], bypass=True) as ws:
            waves = list(ws)
            assert any(w.in_scratch for w in waves)
        # Pinned L0 expert 0 survived prefill & eviction!
        assert int(pool.gpu_slot_maps["L0"][0].item()) >= 0

        # Zero-stall miss-list path updates live gpu_slot_maps automatically.
        pairs, in_scratch, rem = pool.stage_misses("L1", [2, 3], bypass=False)
        assert not in_scratch and pairs and not rem
        for eid, sid in pairs:
            assert int(pool.gpu_slot_maps["L1"][eid].item()) == sid
            torch.testing.assert_close(
                pool.views["scale"][sid], raw_tensors[f"L1.e{eid}.scale"]
            )
        pool.release_wave([s for _, s in pairs], in_scratch=False)
        pool.unpin("L0", [0])


@GPU
def test_gpu_cuda_graph_capture_and_replay_resident_modes(tmp_path: Path) -> None:
    torch.manual_seed(99)
    device = torch.device("cuda")
    ref = _MiniDit(dim=32, num_blocks=3).to(device)
    ckpt = tmp_path / "gpu_dit.safetensors"
    save_file({k: v.cpu() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.auto()
    ring = TicketRing(rt)
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)

    shell = _MiniDit(dim=32, num_blocks=3)
    loader = UnitLoader(host, device=device, tickets=ring)
    loader.register_unit("embed", shell.embed, {"weight": idx["embed.weight"]})
    for i in range(3):
        loader.register_unit(f"blocks.{i}", shell.blocks[i], {"weight": idx[f"blocks.{i}.weight"]})
    loader.register_unit("head", shell.head, {"weight": idx["head.weight"]})
    loader.install_all()

    x_buf = torch.randn(2, 32, device=device)
    out_buf = torch.empty_like(x_buf)

    def _step() -> None:
        h = shell.embed(x_buf)
        for blk in shell.blocks:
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
