"""Hardening, concurrency, piper-kernels quantized, and 2x GPU (CUDA/ROCm) tests."""

from __future__ import annotations

import concurrent.futures
import gc
import threading
from pathlib import Path

import pytest
import torch
from torch import nn

import piper_loader
from piper_loader import (
    Adapter,
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedSpec,
    SafetensorsIndex,
    TicketRing,
    resolve_device,
    resolve_path_strength,
    stream_slices,
)
from tests._helpers import GPU, MULTI_GPU, make_fake_host as _fake_stack, save_file


def test_adapter_routes_file_backed_lora_through_host_store_pinned(tmp_path: Path) -> None:
    torch.manual_seed(1)
    base_w = torch.randn(16, 16)
    lora_a = torch.randn(4, 16) * 0.1
    lora_b = torch.randn(16, 4) * 0.1
    save_file({"lin.weight": base_w}, tmp_path / "base.safetensors")
    save_file(
        {
            "lin.lora_A.weight": lora_a,
            "lin.lora_B.weight": lora_b,
            "lin.alpha": torch.tensor(4.0),
        },
        tmp_path / "lora.safetensors",
    )
    base_idx = SafetensorsIndex.open(tmp_path / "base.safetensors")
    lora_idx = SafetensorsIndex.open(tmp_path / "lora.safetensors")
    adapter = Adapter.from_state_dict(
        {
            "lin.lora_A.weight": lora_idx["lin.lora_A.weight"],
            "lin.lora_B.weight": lora_idx["lin.lora_B.weight"],
            "lin.alpha": lora_idx["lin.alpha"],
        }
    )

    _, ring, host = _fake_stack()

    class _LinWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False).requires_grad_(False)

    mod = _LinWrap()
    loader = ModelLoader(mod, base_idx, host=host, device="cpu", tickets=ring)
    loader.load(adapters=[adapter], strengths=[1.0])

    expected = base_w + (lora_b @ lora_a)
    torch.testing.assert_close(mod.lin.weight.data, expected, rtol=1e-5, atol=1e-5)
    reads_after_first = host.stats.disk_reads
    assert reads_after_first == 3  # base + lora_A + lora_B read once into pinned RAM!

    # Repeated hot-swaps (1.0 -> 0.5 -> 1.0) hit pinned RAM with 0 additional disk reads!
    loader.set_adapters([adapter], [0.5])
    torch.testing.assert_close(mod.lin.weight.data, base_w + 0.5 * (lora_b @ lora_a), rtol=1e-5, atol=1e-5)
    loader.set_adapters([adapter], [1.0])
    torch.testing.assert_close(mod.lin.weight.data, expected, rtol=1e-5, atol=1e-5)
    assert host.stats.disk_reads == reads_after_first
    assert host.stats.pinned_hits >= 6


def test_optional_meta_parameter_materialization_and_clear(tmp_path: Path) -> None:
    torch.manual_seed(2)
    base_w = torch.randn(8, 8)
    extra_bias = torch.randn(8)
    save_file({"lin.weight": base_w}, tmp_path / "m.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "m.safetensors")

    class _OptBiasLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(8, 8), requires_grad=False)
            self.bias = nn.Parameter(torch.empty(8, device="meta"), requires_grad=False)

    class _Wrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = _OptBiasLinear()

    _, ring, host = _fake_stack()
    mod = _Wrap()
    loader = ModelLoader(
        mod,
        {"lin.weight": idx["lin.weight"], "lin.bias": None},
        host=host,
        device="cpu",
        tickets=ring,
    )
    loader.load()
    assert mod.lin.bias.device.type == "meta"

    adapter = Adapter.from_state_dict({"lin.bias": extra_bias})
    loader.set_adapters([adapter], [1.0])
    assert mod.lin.bias.device.type == "cpu"
    torch.testing.assert_close(mod.lin.bias.data, extra_bias)

    # Clearing adapters restores optional meta placeholder cleanly.
    loader.set_adapters([])
    assert mod.lin.bias.device.type == "meta"


def test_direct_io_large_unaligned_multi_chunk_and_live_budget_shrink(tmp_path: Path) -> None:
    # > 5 MiB payload at an unaligned offset exercises multi-chunk DirectFileReader + BounceRing.
    prefix = torch.randint(0, 255, (137,), dtype=torch.uint8)
    big = torch.randint(0, 255, (5 * 1024 * 1024 + 777,), dtype=torch.uint8)
    ckpt = tmp_path / "big.safetensors"
    save_file({"pad": prefix, "big": big}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    _, ring, host = _fake_stack(
        max_pinned_bytes=8 * 1024 * 1024,
        max_pageable_bytes=8 * 1024 * 1024,
        slab_bytes=8 * 1024 * 1024,
    )
    wid = host.register(idx["big"])
    dst = torch.empty_like(big)
    host.transfer_to_gpu(wid, dst, stream=1, tickets=ring, cache_in_ram=True)
    torch.testing.assert_close(dst, big)

    # Shrink budgets to 0 -> demotes/evicts cleanly and subsequent read still succeeds via bounce/direct!
    host.set_budgets(0, 0)
    assert host.stats.pinned_entries == 0 and host.stats.pageable_entries == 0
    dst2 = torch.empty_like(big)
    host.transfer_to_gpu(wid, dst2, stream=1, tickets=ring, cache_in_ram=False)
    torch.testing.assert_close(dst2, big)


def test_multithreaded_sp_fanout_from_single_host_store(tmp_path: Path) -> None:
    torch.manual_seed(3)
    w = torch.randn(128, 128)
    ckpt = tmp_path / "sp.safetensors"
    save_file({"block.w": w}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    _, ring, host = _fake_stack()
    wid = host.register(idx["block.w"])
    # Warm once then fan out concurrently across 4 simulated GPU streams.
    warm = torch.empty_like(w)
    host.transfer_to_gpu(wid, warm, stream=1, tickets=ring, cache_in_ram=True)
    torch.testing.assert_close(warm, w)

    def _copy(rank: int) -> torch.Tensor:
        out = torch.empty_like(w)
        host.transfer_to_gpu(wid, out, stream=10 + rank, tickets=ring, cache_in_ram=True)
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_copy, range(4)))
    for out in results:
        torch.testing.assert_close(out, w)
    assert host.stats.disk_reads == 1
    assert host.stats.pinned_hits == 4


def test_host_store_register_cached_thread_safety_and_exported_helpers(tmp_path: Path) -> None:
    torch.manual_seed(17)
    ckpt = tmp_path / "shared.safetensors"
    save_file({"w": torch.randn(32, 32)}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    fslice = idx["w"]
    cpu_t = torch.randn(16, 16)

    _, _, host = _fake_stack()

    # 8 threads racing on the same FileSlice and CPU tensor must register only 1 weight_id each.
    for src in (fslice, cpu_t):
        bar = threading.Barrier(8)

        def _reg(s: object = src, b: threading.Barrier = bar) -> int:
            b.wait()
            return host.register_cached(s)  # type: ignore[arg-type]

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            wids = list(ex.map(lambda _: _reg(), range(8)))
        assert len(set(wids)) == 1

    # Concurrent register_cached + unregister + GC finalizers must never raise dict-mutation errors.
    def _churn(tid: int) -> None:
        for i in range(40):
            t = torch.full((8, 8), float(tid * 100 + i))
            wid = host.register_cached(t)
            if i % 2 == 0:
                host.unregister(wid)
            del t
            if i % 10 == 0:
                gc.collect()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_churn, range(4)))

    # Re-exported downstream ergonomics helpers are in __all__ and behave as expected.
    assert "resolve_device" in piper_loader.__all__
    assert "resolve_path_strength" in piper_loader.__all__
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_path_strength("blocks.0.attn.q", {"blocks": 0.5, "blocks.0.attn": 1.25}) == 1.25


def test_model_loader_offload_slices_populate_and_stream_cpu() -> None:
    torch.manual_seed(4)
    _, ring, host = _fake_stack(ring_capacity=4)
    w = torch.stack([torch.full((8,), float(i)) for i in range(6)])
    with torch.device("meta"):
        mod = nn.Module()
        mod.register_buffer("w", torch.empty((6, 8)))
    ldr = ModelLoader(mod, {"w": w}, host=host, device="cpu", offload_slices=(mod,), tickets=ring).load()
    ids = torch.tensor([0, 3, 5], dtype=torch.int32)
    passes = list(stream_slices(mod, ldr, ids))
    assert len(passes) == 1
    views, out_ids, smap, acc = passes[0]
    assert smap is None and acc is False and out_ids.tolist() == [0, 3, 5]
    for eid in (0, 3, 5):
        torch.testing.assert_close(views["w"][eid], torch.full((8,), float(eid)))
    ldr.close()


# --- Real GPU (NVIDIA CUDA / AMD ROCm) Hardware Tests -----------------------


@GPU
def test_gpu_dynamic_runtime_auto_detects_hip_or_cuda() -> None:
    rt = GpuRuntime.auto()
    expected = "hip" if getattr(torch.version, "hip", None) is not None else "cuda"
    assert rt.backend == expected


@GPU
def test_gpu_quantized_convrot_int8_and_trellis_transcode_with_lora(tmp_path: Path) -> None:
    from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

    torch.manual_seed(55)
    device = torch.device("cuda")
    hp_w = torch.randn(64, 64, dtype=torch.bfloat16)
    q_int8 = ConvRotInt8Tensor.from_hp(hp_w, group_size=64)
    # Build 4-byte-aligned 1-D ConvRotTrellisTensor storage directly (works on both NVIDIA & AMD).
    q_trellis = ConvRotTrellisTensor.from_quantized(
        bitstreams=torch.randint(0, 255, (64 * 4 * 8,), dtype=torch.uint8),
        block_scales=torch.randint(1, 200, (64, 4), dtype=torch.uint8),
        scale=torch.ones((64, 1), dtype=torch.float32) * 0.5,
        row_offsets=torch.arange(0, 65 * 8, 8, dtype=torch.int32),
        block_size=16,
        group_size=64,
    )

    # Save raw storage tensors to .safetensors (handle-free QuantizedSpec!).
    i8_storage, i8_meta = q_int8.as_storage()
    tr_storage, tr_meta = q_trellis.as_storage()
    flat_save: dict[str, torch.Tensor] = {}
    for k, v in i8_storage.items():
        flat_save[f"i8.{k}"] = v.cpu()
    for k, v in tr_storage.items():
        flat_save[f"tr.{k}"] = v.cpu()
    ckpt = tmp_path / "quant.safetensors"
    save_file(flat_save, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    i8_spec = QuantizedSpec(
        ConvRotInt8Tensor,
        {k: idx[f"i8.{k}"] for k in i8_storage},
        i8_meta,
    )
    tr_spec = QuantizedSpec(
        ConvRotTrellisTensor,
        {k: idx[f"tr.{k}"] for k in tr_storage},
        tr_meta,
        active_type=ConvRotInt8Tensor,
    )

    rt = GpuRuntime.auto()
    ring = TicketRing(rt, device=device)
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)

    class _QuantModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l0 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
            self.l1 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
            self.requires_grad_(False)

    model = _QuantModel()
    loader = ModelLoader(
        model,
        {"l0.weight": i8_spec, "l1.weight": tr_spec},
        host=host,
        device=device,
        tickets=ring,
    )
    assert loader.resident_bytes == loader.full_vram_bytes
    # Transcoded Trellis->ConvRotInt8 accounts for both staging and active target bytes.
    raw_sum = sum(v.nbytes for v in i8_storage.values()) + sum(v.nbytes for v in tr_storage.values())
    assert loader.full_vram_bytes > raw_sum
    loader.load()

    assert isinstance(model.l0.weight, ConvRotInt8Tensor)
    assert isinstance(model.l1.weight, ConvRotInt8Tensor)  # transcoded from Trellis on GPU!

    x = torch.randn(4, 64, dtype=torch.bfloat16, device=device)
    y0 = model.l0(x)
    y1 = model.l1(x)
    assert y0.shape == (4, 64) and torch.isfinite(y0).all()
    assert y1.shape == (4, 64) and torch.isfinite(y1).all()

    # Apply LoRA in-place onto BOTH direct ConvRotInt8 and transcoded Trellis->ConvRotInt8!
    lora_a = torch.randn(4, 64, dtype=torch.bfloat16) * 0.05
    lora_b = torch.randn(64, 4, dtype=torch.bfloat16) * 0.05
    adapter = Adapter.from_state_dict(
        {
            "l0.lora_A.weight": lora_a,
            "l0.lora_B.weight": lora_b,
            "l1.lora_A.weight": lora_a,
            "l1.lora_B.weight": lora_b,
        }
    )
    loader.set_adapters([adapter], [1.0])
    y0_lora = model.l0(x)
    y1_lora = model.l1(x)
    assert not torch.allclose(y0_lora, y0)
    assert not torch.allclose(y1_lora, y1)
    assert torch.isfinite(y0_lora).all() and torch.isfinite(y1_lora).all()


@GPU
def test_gpu_model_loader_offload_slices_resident_and_offloaded_graph(tmp_path: Path) -> None:
    torch.manual_seed(77)
    device = torch.device("cuda")

    up = torch.randint(0, 255, (8, 256), dtype=torch.uint8)
    scale = torch.randn((8, 8), dtype=torch.float32)
    ckpt = tmp_path / "gpu_moe.safetensors"
    save_file({"experts.up": up, "experts.scale": scale}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.auto()
    ring = TicketRing(rt)
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)

    class _SliceHost(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Module()
            self.experts.register_buffer("up", torch.empty((8, 256), dtype=torch.uint8))
            self.experts.register_buffer("scale", torch.empty((8, 8), dtype=torch.float32))

    # Both all-VRAM and offloaded modes execute identical Graph-captured stream_slices() + gather!
    with torch.device("meta"):
        m_all = _SliceHost()
        m_off = _SliceHost()
    ldr_all = ModelLoader(
        m_all, idx, host=host, device=device, offload_slices=(m_all.experts,), max_active=2, tickets=ring
    ).load(vram_bytes=None)
    assert not ldr_all.is_offloaded
    mid_budget = (ldr_all.min_vram_bytes + ldr_all.full_vram_bytes) // 2
    ldr_off = ModelLoader(
        m_off, idx, host=host, device=device, offload_slices=(m_off.experts,), max_active=2, tickets=ring
    ).load(vram_bytes=mid_budget)
    assert ldr_off.is_offloaded

    for mod, ldr in ((m_all.experts, ldr_all), (m_off.experts, ldr_off)):
        idx_buf = torch.tensor([0, 7], dtype=torch.int32, device=device)
        out_buf = torch.empty((2, 8), dtype=torch.float32, device=device)

        def _step(
            m: nn.Module = mod,
            loader: ModelLoader = ldr,
            ib: torch.Tensor = idx_buf,
            ob: torch.Tensor = out_buf,
        ) -> None:
            for views, slots, _, _ in stream_slices(m, loader, ib):
                ob.copy_(views["scale"].index_select(0, slots.to(torch.int64)))

        with torch.inference_mode():
            _step()
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _step()

            for pair in ([0, 7], [1, 6], [5, 2], [7, 0]):
                idx_buf.copy_(torch.tensor(pair, dtype=torch.int32, device=device))
                graph.replay()
                torch.cuda.synchronize(device)
                expected = scale[pair].to(device)
                torch.testing.assert_close(out_buf, expected, rtol=1e-5, atol=1e-5)
        ldr.close()


@MULTI_GPU
def test_multi_gpu_sp_fanout_one_portable_host_store(tmp_path: Path) -> None:
    """Verify 2-GPU SP fan-out from ONE portable-pinned HostStore copy (zero duplicate RAM)."""
    torch.manual_seed(88)
    w = torch.randn(512, 512, dtype=torch.float32)  # 1 MiB
    ckpt = tmp_path / "sp_2gpu.safetensors"
    save_file({"block.w": w}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.auto()
    ring0 = TicketRing(rt, device="cuda:0")
    ring1 = TicketRing(rt, device="cuda:1")
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    wid = host.register(idx["block.w"])

    d0 = torch.device("cuda:0")
    d1 = torch.device("cuda:1")
    t0 = torch.empty_like(w, device=d0)
    t1 = torch.empty_like(w, device=d1)
    s0 = int(torch.cuda.current_stream(d0).cuda_stream)
    s1 = int(torch.cuda.current_stream(d1).cuda_stream)

    # Deliberately keep thread current device pinned to cuda:0; ring1's Rust
    # DeviceGuard must handle cuda:1 DMA + event recording transparently.
    with torch.cuda.device(d0):
        tk0 = host.transfer_to_gpu(wid, t0, stream=s0, tickets=ring0, cache_in_ram=True)
        tk1 = host.transfer_to_gpu(wid, t1, stream=s1, tickets=ring1, cache_in_ram=True)
        assert torch.cuda.current_device() == 0

    ring0.sync_host(tk0)
    ring1.sync_host(tk1)
    torch.testing.assert_close(t0.cpu(), w)
    torch.testing.assert_close(t1.cpu(), w)
    assert host.stats.disk_reads == 1
    assert host.stats.pinned_hits == 1


def test_register_cpu_ptr_rejects_null_and_overflow_bounds() -> None:
    from piper_loader import _core

    rt = _core.GpuRuntime.fake()
    store = _core.HostStore(rt, 0, 0, 4096, 1, 4096, False)
    with pytest.raises(ValueError, match="non-null"):
        store.register_cpu_ptr(0, 16)
    with pytest.raises(ValueError, match="isize::MAX"):
        store.register_cpu_ptr(4096, (1 << 63))
    wid = store.register_cpu_ptr(0, 0)
    assert store.read_cpu_bytes(wid) == b""


def test_transfer_to_gpu_validates_dst_and_model_loader_resets_budget() -> None:
    _, ring, host = _fake_stack()
    src = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    wid = host.register(src)

    non_contig = torch.empty((4, 4), dtype=torch.float32).t()
    with pytest.raises(ValueError, match="contiguous"):
        host.transfer_to_gpu(wid, non_contig, stream=1, tickets=ring)

    grad_dst = torch.empty((4, 4), dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="gradients"):
        host.transfer_to_gpu(wid, grad_dst, stream=1, tickets=ring)

    undersized_dst = torch.empty((2, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="smaller than weight"):
        host.transfer_to_gpu(wid, undersized_dst, stream=1, tickets=ring)

    other_ring = TicketRing(GpuRuntime.fake(), capacity=8)
    valid_dst = torch.empty((4, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="FakeGpuRuntime"):
        host.transfer_to_gpu(wid, valid_dst, stream=1, tickets=other_ring)

    with pytest.raises(ValueError, match="record_stride"):
        host._raw.register_packed_record(1 << 63, [], [])

    # ModelLoader validates streaming_slots_per_layout in __init__, enforces strict vram_bytes
    # even without offload blocks, and unloads cleanly on context-manager exit.
    m = nn.Linear(4, 4, bias=False)
    m.requires_grad_(False)
    with pytest.raises(TypeError, match="streaming_slots_per_layout"):
        ModelLoader(
            m, {"weight": src}, host=host, device="cpu", tickets=ring, streaming_slots_per_layout=True  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="streaming_slots_per_layout"):
        ModelLoader(
            m, {"weight": src}, host=host, device="cpu", tickets=ring, streaming_slots_per_layout=0
        )
    with ModelLoader(m, {"weight": src}, host=host, device="cpu", tickets=ring) as loader:
        with pytest.raises(ValueError, match="below minimum required"):
            loader.load(vram_bytes=loader.min_vram_bytes - 1)
        assert not loader.is_loaded
        assert loader.load(vram_bytes=1024) is loader
        assert loader.is_loaded and not loader.is_offloaded
        assert loader.vram_bytes == loader.full_vram_bytes
    assert not loader.is_loaded and loader.vram_bytes == 0


def test_quantized_spec_active_type_and_inference_mode_probe() -> None:
    from piper_kernels.weights import QuantizedWeight

    class _Active(torch.Tensor):
        pass

    class _PropWrapper(QuantizedWeight):
        @staticmethod
        def __new__(cls, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> _PropWrapper:
            return torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device=device)

        @classmethod
        def from_storage(
            cls, slots: dict[str, torch.Tensor], meta: dict[str, object]
        ) -> _PropWrapper:
            del meta
            assert not slots["q"].is_inference()
            return cls(tuple(slots["q"].shape), slots["q"].dtype, slots["q"].device)

        def empty_active(
            self, target_type: type[torch.Tensor], *, device: str | torch.device
        ) -> torch.Tensor:
            del target_type
            assert not torch.is_inference_mode_enabled()
            return torch.empty(self.shape, dtype=self.dtype, device=device)

    q = torch.zeros((4, 4), dtype=torch.uint8)
    spec = QuantizedSpec(wrapper_type=_PropWrapper, storage={"q": q}, metadata={}, active_type=_Active)
    assert spec.resolved_active_type is _Active
    assert spec.needs_transcode is True

    from piper_loader.quantized import register_quantized

    _, _, host = _fake_stack()
    with torch.inference_mode():
        reg = register_quantized(host, spec)
    assert reg.resolved_active_type is _Active
    assert reg.gpu_bytes == 32
