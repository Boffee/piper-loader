"""Hardening, concurrency, piper-kernels quantized, and 2x GPU (CUDA/ROCm) tests."""

from __future__ import annotations

import concurrent.futures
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
    QuantizedWeightSpec,
    SafetensorsIndex,
    resolve_device,
    resolve_path_strength,
    stream_slices,
)
from tests._helpers import GPU, MULTI_GPU, make_fake_host as _fake_stack, save_file, transfer_one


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
    adapter = Adapter(
        {
            "lin.lora_A.weight": lora_idx["lin.lora_A.weight"],
            "lin.lora_B.weight": lora_idx["lin.lora_B.weight"],
            "lin.alpha": lora_idx["lin.alpha"],
        }
    )

    _, host = _fake_stack()

    class _LinWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False).requires_grad_(False)

    mod = _LinWrap()
    loader = ModelLoader(mod, base_idx, store=host, device="cpu")
    loader.set_adapters([adapter], [1.0])
    loader.load()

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

    _, host = _fake_stack()
    mod = _Wrap()
    loader = ModelLoader(
        mod,
        {"lin.weight": idx["lin.weight"], "lin.bias": None},
        store=host,
        device="cpu",
    )
    loader.load()
    assert mod.lin.bias.device.type == "meta"

    adapter = Adapter({"lin.bias": extra_bias})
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

    _, host = _fake_stack(
        max_pinned_bytes=8 * 1024 * 1024,
        max_pageable_bytes=8 * 1024 * 1024,
        chunk_bytes=8 * 1024 * 1024,
    )
    wid = host._register(idx["big"])
    dst = torch.empty_like(big)
    transfer_one(host, wid, dst, stream=1)
    torch.testing.assert_close(dst, big)

    # Shrink budgets to 0 -> demotes/evicts cleanly and subsequent read still succeeds via bounce/direct!
    host.set_budgets(0, 0)
    assert host.stats.num_pinned_entries == 0 and host.stats.num_pageable_entries == 0
    dst2 = torch.empty_like(big)
    transfer_one(host, wid, dst2, stream=1)
    torch.testing.assert_close(dst2, big)


def test_multithreaded_sp_fanout_from_single_host_store(tmp_path: Path) -> None:
    torch.manual_seed(3)
    w = torch.randn(128, 128)
    ckpt = tmp_path / "sp.safetensors"
    save_file({"block.w": w}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    _, host = _fake_stack()
    wid = host._register(idx["block.w"])
    # Warm once then fan out concurrently across 4 simulated GPU streams.
    warm = torch.empty_like(w)
    transfer_one(host, wid, warm, stream=1)
    torch.testing.assert_close(warm, w)

    def _copy(rank: int) -> torch.Tensor:
        out = torch.empty_like(w)
        transfer_one(host, wid, out, stream=10 + rank)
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
    save_file({f"w{i}": torch.randn(32, 32) for i in range(8)}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    fslice = idx["w0"]

    _, host = _fake_stack()

    # Public HostStore surface is strictly resource management (no low-level DMA/registration methods).
    for private_name in (
        "register",
        "register_cached",
        "register_packed_record",
        "unregister",
        "read_cpu_tensor",
        "read_cpu_region",
        "transfer_to_gpu",
        "transfer_batch_to_gpu",
        "synchronize_ticket",
    ):
        assert not hasattr(HostStore, private_name), f"HostStore should not expose {private_name}"
    for public_name in ("set_budgets", "clear_idle", "stats"):
        assert hasattr(HostStore, public_name)

    # 8 threads racing on the same FileTensor must register only 1 weight_id.
    bar = threading.Barrier(8)

    def _reg() -> int:
        bar.wait()
        return host._register_cached_file(fslice)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        wids = list(ex.map(lambda _: _reg(), range(8)))
    assert len(set(wids)) == 1
    expected_w0 = fslice.read_cpu()
    host._unregister(wids[0])
    with pytest.raises(ValueError, match="unknown EntryId"):
        host._read_cpu_tensor(wids[0], dtype=fslice.dtype, shape=fslice.shape)
    wid_re = host._register_cached_file(fslice)
    assert wid_re != wids[0]
    torch.testing.assert_close(
        host._read_cpu_tensor(wid_re, dtype=fslice.dtype, shape=fslice.shape), expected_w0
    )
    host._unregister(wid_re)

    # Concurrent _register_cached_file + _unregister across distinct slices remains usable.
    def _churn(tid: int) -> int:
        sl = idx[f"w{tid}"]
        last_wid = 0
        for _ in range(30):
            last_wid = host._register_cached_file(sl)
            host._unregister(last_wid)
        return last_wid

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        last_wids = list(ex.map(_churn, range(4)))
    for tid, prev_wid in enumerate(last_wids):
        sl = idx[f"w{tid}"]
        fresh_wid = host._register_cached_file(sl)
        assert fresh_wid != prev_wid
        torch.testing.assert_close(
            host._read_cpu_tensor(fresh_wid, dtype=sl.dtype, shape=sl.shape), sl.read_cpu()
        )
        host._unregister(fresh_wid)

    # Re-exported downstream ergonomics helpers are in __all__ and behave as expected.
    assert "resolve_device" in piper_loader.__all__
    assert "resolve_path_strength" in piper_loader.__all__
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_path_strength("blocks.0.attn.q", {"blocks": 0.5, "blocks.0.attn": 1.25}) == 1.25


def test_model_loader_offload_slices_populate_and_stream_cpu() -> None:
    torch.manual_seed(4)
    _, host = _fake_stack()
    w = torch.stack([torch.full((8,), float(i)) for i in range(6)])
    with torch.device("meta"):
        mod = nn.Module()
        mod.register_buffer("w", torch.empty((6, 8)))
    ldr = ModelLoader(mod, {"w": w}, store=host, device="cpu", offload_slices=(mod,)).load()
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
    rt = GpuRuntime.create_auto()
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

    # Save raw storage tensors to .safetensors (handle-free QuantizedWeightSpec!).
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

    i8_spec = QuantizedWeightSpec(
        ConvRotInt8Tensor,
        {k: idx[f"i8.{k}"] for k in i8_storage},
        i8_meta,
    )
    tr_spec = QuantizedWeightSpec(
        ConvRotTrellisTensor,
        {k: idx[f"tr.{k}"] for k in tr_storage},
        tr_meta,
        active_type=ConvRotInt8Tensor,
    )

    rt = GpuRuntime.create_auto()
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
        store=host,
        device=device,
    )
    assert loader.min_vram_bytes == loader.full_vram_bytes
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
    adapter = Adapter(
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

    rt = GpuRuntime.create_auto()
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
        m_all, idx, store=host, device=device, offload_slices=(m_all.experts,), max_active_slices=2
    ).load(max_vram_bytes=None)
    assert not ldr_all.is_offloaded
    mid_budget = (ldr_all.min_vram_bytes + ldr_all.full_vram_bytes) // 2
    ldr_off = ModelLoader(
        m_off, idx, store=host, device=device, offload_slices=(m_off.experts,), max_active_slices=2
    ).load(max_vram_bytes=mid_budget)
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

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    wid = host._register(idx["block.w"])

    d0 = torch.device("cuda:0")
    d1 = torch.device("cuda:1")
    t0 = torch.empty_like(w, device=d0)
    t1 = torch.empty_like(w, device=d1)
    s0 = int(torch.cuda.current_stream(d0).cuda_stream)
    s1 = int(torch.cuda.current_stream(d1).cuda_stream)

    # Deliberately keep thread current device pinned to cuda:0; HostStore's per-device
    # Rust DeviceGuard must handle cuda:1 DMA + event recording transparently.
    with torch.cuda.device(d0):
        tk0 = transfer_one(host, wid, t0, stream=s0)
        tk1 = transfer_one(host, wid, t1, stream=s1)
        assert torch.cuda.current_device() == 0

    host._synchronize_ticket(tk0, device=d0)
    host._synchronize_ticket(tk1, device=d1)
    torch.testing.assert_close(t0.cpu(), w)
    torch.testing.assert_close(t1.cpu(), w)
    assert host.stats.disk_reads == 1
    assert host.stats.pinned_hits == 1


@GPU
def test_gpu_host_store_owned_ticket_sync_and_device_validation() -> None:
    """Verify default active-device _synchronize_ticket and CPU/meta rejection on real CUDA/ROCm."""
    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)
    src = torch.randn((32, 32), dtype=torch.float32)
    wid = host._register(src)

    dst = torch.empty_like(src, device="cuda")
    stream = int(torch.cuda.current_stream(dst.device).cuda_stream)
    tk = transfer_one(host, wid, dst, stream=stream)
    assert tk > 0
    host._synchronize_ticket(tk)
    torch.testing.assert_close(dst.cpu(), src)

    with pytest.raises(ValueError, match="requires a CUDA/HIP device"):
        host._transfer_batch_to_gpu([wid], [int(dst.data_ptr())], stream=stream, device="cpu")
    with pytest.raises(ValueError, match="Unsupported device type"):
        host._transfer_batch_to_gpu([wid], [int(dst.data_ptr())], stream=stream, device="meta")
    with pytest.raises(ValueError, match="requires a CUDA/HIP device"):
        host._synchronize_ticket(tk, device="cpu")
    with pytest.raises(ValueError, match="Unsupported device type"):
        host._synchronize_ticket(tk, device="meta")


def test_register_cpu_ptr_rejects_null_and_overflow_bounds() -> None:
    from piper_loader import _core

    rt = _core.GpuRuntime.create_fake()
    store = _core.HostStore(rt, 0, 0, 4096, False)
    with pytest.raises(ValueError, match="non-null"):
        store.register_cpu_pointer(0, 16)
    with pytest.raises(ValueError, match="isize::MAX"):
        store.register_cpu_pointer(4096, (1 << 63))
    wid = store.register_cpu_pointer(0, 0)
    store.read_cpu_region([wid], [0], 0, 0)


def test_transfer_to_gpu_validates_dst_and_model_loader_resets_budget() -> None:
    _, host = _fake_stack()
    src = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    wid = host._register(src)

    non_contig = torch.empty((4, 4), dtype=torch.float32).t()
    with pytest.raises(ValueError, match="contiguous"):
        host._read_cpu_region([wid], non_contig, [0])

    grad_dst = torch.empty((4, 4), dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="gradients"):
        host._read_cpu_region([wid], grad_dst, [0])

    undersized_dst = torch.zeros((2, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="exceeds buffer length"):
        host._read_cpu_region([wid], undersized_dst, [0])

    with pytest.raises(TypeError, match="ticket must be an int"):
        host._synchronize_ticket(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ticket must be >= 0"):
        host._synchronize_ticket(-1)
    with pytest.raises(TypeError, match="device must be"):
        host._synchronize_ticket(0, device=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="device index must be >= 0"):
        host._synchronize_ticket(0, device=-1)
    with pytest.raises(ValueError, match="Unsupported device type"):
        host._synchronize_ticket(0, device="mps")
    with pytest.raises(ValueError, match="Unsupported device type"):
        host._synchronize_ticket(0, device="meta")
    with pytest.raises(OverflowError):
        host._synchronize_ticket(0, device=1 << 40)
    with pytest.raises(ValueError, match="device index must be >= 0"):
        host._transfer_batch_to_gpu([], [], stream=1, device=-1)
    with pytest.raises(ValueError, match="Unsupported device type"):
        host._transfer_batch_to_gpu([], [], stream=1, device="meta")

    with pytest.raises(ValueError, match="isize::MAX"):
        host._raw.register_packed_record(1 << 63, [], [])
    # Single-boundary packed-record overlap rejection at registration time.
    with pytest.raises(ValueError, match="overlap"):
        host._register_packed_record(128, [(0, src), (32, src)])

    # ModelLoader validates num_block_buffers in __init__, enforces strict vram_bytes
    # even without offload blocks, and unloads cleanly on context-manager exit.
    m = nn.Linear(4, 4, bias=False)
    m.requires_grad_(False)
    with pytest.raises(TypeError, match="num_block_buffers"):
        ModelLoader(
            m, {"weight": src}, store=host, device="cpu", num_block_buffers=True  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="num_block_buffers"):
        ModelLoader(
            m, {"weight": src}, store=host, device="cpu", num_block_buffers=0
        )
    with ModelLoader(m, {"weight": src}, store=host, device="cpu") as loader:
        with pytest.raises(ValueError, match="below minimum required"):
            loader.load(max_vram_bytes=loader.min_vram_bytes - 1)
        assert not loader.is_loaded
        assert loader.load(max_vram_bytes=1024) is loader
        assert loader.is_loaded and not loader.is_offloaded
        assert loader.vram_bytes == loader.full_vram_bytes
    assert not loader.is_loaded and loader.vram_bytes == 0


def test_quantized_weight_spec_active_type_and_inference_mode_probe() -> None:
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
    spec = QuantizedWeightSpec(weight_type=_PropWrapper, storage={"q": q}, metadata={}, active_type=_Active)
    assert not hasattr(spec, "resolved_active_type")
    assert not hasattr(spec, "needs_transcode")

    from piper_loader._quantized import register_quantized, resolve_active_type

    assert resolve_active_type(spec) is _Active
    _, host = _fake_stack()
    with torch.inference_mode():
        reg = register_quantized(host, spec)
    assert reg.resolved_active_type is _Active
    assert reg.needs_transcode is True
    assert reg.vram_bytes == 32


def test_read_cpu_copy_host_bytes_and_pointer_bounds(tmp_path: Path) -> None:
    from piper_loader import _core
    from piper_loader.host_store import copy_tensor_bytes as tensor_to_bytes

    cases = [
        ("empty", torch.empty((0,), dtype=torch.uint8)),
        ("bf16", torch.arange(32).to(torch.bfloat16).reshape(4, 8)),
        ("f32", torch.arange(15).to(torch.float32).reshape(3, 5)),
        ("i64", torch.arange(4).to(torch.int64).reshape(2, 2)),
    ]
    ckpt = tmp_path / "read_cpu_dtypes.safetensors"
    save_file(dict(cases), ckpt)
    idx = SafetensorsIndex.open(ckpt)

    for name, src in cases:
        with torch.inference_mode():
            out = idx[name].read_cpu()
        assert not out.is_inference()
        assert out.dtype == src.dtype and tuple(out.shape) == tuple(src.shape)
        assert torch.equal(out, src)
        assert len(tensor_to_bytes(src)) == src.nbytes

    sliced = torch.arange(16, dtype=torch.int32)[4:10]
    assert len(tensor_to_bytes(sliced)) == sliced.nbytes
    with pytest.raises(ValueError, match="non-null"):
        _core.copy_host_bytes(0, 16)
    with pytest.raises(ValueError, match="isize::MAX"):
        _core.copy_host_bytes(4096, 1 << 63)

    f32_ft = idx["f32"]
    with pytest.raises(ValueError, match="non-null"):
        f32_ft._raw.read_into_pointer(0, f32_ft.nbytes)
    with pytest.raises(ValueError, match="isize::MAX"):
        f32_ft._raw.read_into_pointer(4096, 1 << 63)
    short_buf = torch.zeros((4,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="destination byte length"):
        f32_ft._raw.read_into_pointer(int(short_buf.data_ptr()), int(short_buf.nbytes))


def test_host_store_validation_fake_stats_and_mailbox_close_leak_over_uaf() -> None:
    from piper_loader._staging import MailboxHandle

    rt, host = _fake_stack()
    wid_empty = host._register(torch.empty((0,), dtype=torch.uint8))
    wid_short = host._register(torch.arange(4, dtype=torch.uint8))
    with pytest.raises(ValueError, match="does not match"):
        host._read_cpu_tensor(wid_empty, dtype=torch.float32, shape=(1,))
    with pytest.raises(ValueError, match="does not match"):
        host._read_cpu_tensor(wid_short, dtype=torch.float32, shape=(2,))
    with pytest.raises(ValueError, match="non-null"):
        host._raw.register_packed_record(64, [], [(0, 0, 16)])
    with pytest.raises(ValueError, match="isize::MAX"):
        host._raw.register_packed_record(64, [], [(0, 4096, 1 << 63)])
    with pytest.raises(ValueError, match="fake runtime"):
        host._transfer_batch_to_gpu([], [], stream=1, device="cuda:0")
    with pytest.raises(ValueError, match="fake runtime"):
        host._synchronize_ticket(0, device="cuda:0")
    m = nn.Linear(4, 4, bias=False)
    with pytest.raises(ValueError, match="fake HostStore"):
        ModelLoader(m, {"weight": torch.zeros(4, 4)}, store=host, device="cuda:0")

    fake_stats = rt._get_fake_stats()
    for required_key in ("event_queries", "host_register_calls", "host_unregister_calls"):
        assert required_key in fake_stats

    mb = MailboxHandle(
        host.runtime,
        torch.device("cpu"),
        store=host,
        max_entries=4,
        max_slabs=1,
        max_slab_bytes=(256,),
    )
    assert mb.is_open
    rt._raw.set_fake_fail_device_synchronize(True)
    try:
        with pytest.raises(RuntimeError, match="synchronize_device"):
            mb.close()
        assert not mb.is_open
    finally:
        rt._raw.set_fake_fail_device_synchronize(False)
    mb.close()
    assert not mb.is_open


def test_fused_transfer_entry_guard_drain_and_multistream_clear() -> None:
    import gc
    import weakref

    rt, host = _fake_stack()
    _, other_host = _fake_stack()
    src = torch.arange(16, dtype=torch.float32)
    wid = host._register(src)

    other_guard = other_host._create_guard(torch.device("cpu"))
    dst = torch.empty_like(src)
    with pytest.raises(ValueError, match="does not belong"):
        host._transfer_batch_to_gpu([wid], [int(dst.data_ptr())], stream=1, guard=other_guard)
    with pytest.raises(ValueError, match="requires a guard"):
        host._transfer_batch_to_gpu([wid], [int(dst.data_ptr())], stream=1, keep_alive=(dst,))

    guard = host._create_guard(torch.device("cpu"))
    assert not hasattr(guard, "record_ticket")
    assert not hasattr(guard, "clear_ticket")
    assert not hasattr(guard, "collect_pending_tickets")

    queries_before = rt._get_fake_stats()["event_queries"]
    ticket_sync = host._transfer_batch_to_gpu(
        [wid], [int(dst.data_ptr())], stream=1, guard=guard, keep_alive=(dst,), synchronize=True
    )
    assert ticket_sync == 0
    assert torch.equal(dst, src)
    assert not guard.has_pending_tickets()
    assert rt._get_fake_stats()["event_queries"] > queries_before

    class _Holder:
        pass

    # Fused async transfer atomically retains keep_alive until drain_tickets() completes.
    holder_fused = _Holder()
    ref_fused = weakref.ref(holder_fused)
    dst_fused = torch.empty_like(src)
    tk_fused = host._transfer_batch_to_gpu(
        [wid], [int(dst_fused.data_ptr())], stream=10, guard=guard, keep_alive=(holder_fused, dst_fused)
    )
    assert tk_fused > 0 and guard.has_pending_tickets()
    del holder_fused
    gc.collect()
    assert ref_fused() is not None
    guard.drain_tickets()
    gc.collect()
    assert not guard.has_pending_tickets() and ref_fused() is None
    assert torch.equal(dst_fused, src)


def test_entry_guard_multistream_completion_and_watermark_pruning() -> None:
    import gc
    import weakref

    class _Holder:
        pass

    _, host = _fake_stack()
    src_a = torch.arange(16, dtype=torch.float32)
    src_b = src_a + 100.0
    src_c = src_a + 200.0
    wid_a, wid_b, wid_c = host._register(src_a), host._register(src_b), host._register(src_c)
    guard = host._create_guard(torch.device("cpu"))

    # Multi-stream completion: syncing stream 10 via fused synchronize=True frees stream 10's
    # retained keep_alive immediately while unrelated stream 20 stays pending.
    holder_a, holder_b, holder_c = _Holder(), _Holder(), _Holder()
    ref_a, ref_b, ref_c = weakref.ref(holder_a), weakref.ref(holder_b), weakref.ref(holder_c)
    dst_a, dst_b, dst_c = torch.empty_like(src_a), torch.empty_like(src_b), torch.empty_like(src_c)
    tk_a = host._transfer_batch_to_gpu(
        [wid_a], [int(dst_a.data_ptr())], stream=10, guard=guard, keep_alive=(holder_a, dst_a)
    )
    tk_b = host._transfer_batch_to_gpu(
        [wid_b], [int(dst_b.data_ptr())], stream=20, guard=guard, keep_alive=(holder_b, dst_b)
    )
    assert tk_b > tk_a > 0
    del holder_a, holder_b
    gc.collect()
    assert ref_a() is not None and ref_b() is not None

    # Completing stream 10 synchronously releases stream 10 only; stream 20 remains retained.
    assert (
        host._transfer_batch_to_gpu(
            [wid_a], [int(dst_a.data_ptr())], stream=10, guard=guard, keep_alive=(dst_a,), synchronize=True
        )
        == 0
    )
    gc.collect()
    assert ref_a() is None and ref_b() is not None and guard.has_pending_tickets()

    # Watermark-based pruning: once tk_b completes on the store, the next fused async transfer
    # on stream 30 reclaims stream 20's completed retention while keeping stream 30 retained.
    host._synchronize_ticket(tk_b)
    tk_c = host._transfer_batch_to_gpu(
        [wid_c], [int(dst_c.data_ptr())], stream=30, guard=guard, keep_alive=(holder_c, dst_c)
    )
    assert tk_c > tk_b
    del holder_c
    gc.collect()
    assert ref_b() is None and ref_c() is not None and guard.has_pending_tickets()

    guard.drain_tickets()
    gc.collect()
    assert ref_c() is None and not guard.has_pending_tickets()
    assert torch.equal(dst_a, src_a) and torch.equal(dst_b, src_b) and torch.equal(dst_c, src_c)


def test_entry_guard_rejects_invalid_and_mismatched_device_id() -> None:
    from piper_loader import _core

    _, host = _fake_stack()
    src = torch.arange(16, dtype=torch.float32)
    wid = host._register(src)

    with pytest.raises(ValueError, match="device_id"):
        _core.EntryGuard(host._raw, -1)

    # A guard bound to device 1 must reject transfers whose device_id=None resolves to device 0.
    guard_dev1 = _core.EntryGuard(host._raw, 1)
    dst = torch.empty_like(src)
    with pytest.raises(ValueError, match="device_id"):
        host._raw.transfer_batch_to_gpu([wid], [int(dst.data_ptr())], 10, None, False, guard_dev1, [dst], False)
    assert not guard_dev1.has_pending_tickets()


def test_entry_guard_multidevice_drain_drop_and_watermark_isolation() -> None:
    import gc
    import weakref

    from piper_loader import _core

    class _Holder:
        pass

    rt, host = _fake_stack()
    src_a, src_b = torch.arange(16, dtype=torch.float32), torch.arange(16, dtype=torch.float32) + 10.0
    wid_a, wid_b = host._register(src_a), host._register(src_b)

    # Unbound guard (device_id=None) tracks tickets per resolved device: syncing device 0 must
    # not prune device 1's pending ticket, and drain_tickets() must sync device 1's TicketRing.
    guard_any = _core.EntryGuard(host._raw, None)
    holder_dev0, holder_dev1 = _Holder(), _Holder()
    ref_dev0, ref_dev1 = weakref.ref(holder_dev0), weakref.ref(holder_dev1)
    dst_dev0, dst_dev1, dst_dev0_next = torch.empty_like(src_a), torch.empty_like(src_b), torch.empty_like(src_a)

    tk_dev1 = host._raw.transfer_batch_to_gpu(
        [wid_b], [int(dst_dev1.data_ptr())], 10, 1, False, guard_any, [holder_dev1, dst_dev1], False
    )
    tk_dev0 = host._raw.transfer_batch_to_gpu(
        [wid_a], [int(dst_dev0.data_ptr())], 10, 0, False, guard_any, [holder_dev0, dst_dev0], False
    )
    assert tk_dev1 and tk_dev0
    del holder_dev0, holder_dev1
    gc.collect()
    assert ref_dev0() is not None and ref_dev1() is not None

    host._raw.synchronize_ticket(tk_dev0, 0)
    tk_dev0_next = host._raw.transfer_batch_to_gpu(
        [wid_a], [int(dst_dev0_next.data_ptr())], 20, 0, False, guard_any, [dst_dev0_next], False
    )
    assert tk_dev0_next and tk_dev0_next > tk_dev0
    gc.collect()
    assert ref_dev0() is None and ref_dev1() is not None

    host._raw.synchronize_ticket(tk_dev0_next, 0)
    queries_before = rt._raw.get_fake_stats()["event_queries"]
    guard_any.drain_tickets()
    gc.collect()
    assert rt._raw.get_fake_stats()["event_queries"] == queries_before + 1
    assert ref_dev1() is None and not guard_any.has_pending_tickets()
    assert torch.equal(dst_dev0, src_a) and torch.equal(dst_dev1, src_b)

    # Dropping an unbound guard with pending device-1 DMA must also synchronize device 1's ring.
    guard_drop = _core.EntryGuard(host._raw, None)
    holder_drop = _Holder()
    ref_drop = weakref.ref(holder_drop)
    dst_drop = torch.empty_like(src_b)
    tk_drop = host._raw.transfer_batch_to_gpu(
        [wid_b], [int(dst_drop.data_ptr())], 30, 1, False, guard_drop, [holder_drop, dst_drop], False
    )
    assert tk_drop and tk_drop > tk_dev1
    del holder_drop
    gc.collect()
    assert ref_drop() is not None
    drop_queries_before = rt._raw.get_fake_stats()["event_queries"]
    del guard_drop
    gc.collect()
    assert rt._raw.get_fake_stats()["event_queries"] == drop_queries_before + 1
    assert ref_drop() is None and torch.equal(dst_drop, src_b)


def test_row_store_gather_packed_i64_rejects_overlap_and_misaligned_indices(tmp_path: Path) -> None:
    from piper_loader import _core

    table = torch.arange(32, dtype=torch.int64).reshape(8, 4)
    ckpt = tmp_path / "row_overlap.safetensors"
    save_file({"t": table}, ckpt)
    ft = SafetensorsIndex.open(ckpt)["t"]
    rs = _core.RowStore([[ft._raw]], False, 0)
    try:
        buf = torch.tensor([0, 2, 0, 0, 0, 0, 0, 0], dtype=torch.int64)
        ptr = int(buf.data_ptr())
        with pytest.raises(ValueError, match="overlap"):
            rs.gather_packed_i64(0, ptr, 2, ptr, int(buf.nbytes), [0])
        with pytest.raises(ValueError, match="overlap"):
            rs.gather_packed_i64(0, ptr, 2, ptr + 8, 64, [0])
        with pytest.raises(ValueError, match="8-byte aligned"):
            rs.gather_packed_i64(0, ptr + 1, 2, ptr + 64, 64, [0])
        ids_ok = torch.tensor([3, 1], dtype=torch.int64)
        out_ok = torch.zeros((2, 4), dtype=torch.int64)
        rs.gather_packed_i64(0, int(ids_ok.data_ptr()), 2, int(out_ok.data_ptr()), int(out_ok.nbytes), [0])
        assert torch.equal(out_ok, table[ids_ok])
    finally:
        rs.close()


@GPU
def test_gpu_lazy_streams_not_allocated_for_all_resident_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piper_loader._staging import StreamPair

    # Failure inside StreamPair.prepare_cuda() leaves state untouched so retry succeeds atomically.
    pair = StreamPair(torch.device("cuda:0"))
    orig_event = torch.cuda.Event

    def _fail_event(*args: object, **kwargs: object) -> torch.cuda.Event:
        raise RuntimeError("injected fork event creation failure")

    monkeypatch.setattr(torch.cuda, "Event", _fail_event)
    with pytest.raises(RuntimeError, match="injected fork event creation failure"):
        pair.prepare_cuda()
    assert pair.copy is None
    monkeypatch.undo()
    assert orig_event is torch.cuda.Event
    pair.prepare_cuda()
    assert pair.copy is not None and pair.fork_copy_from_compute() is not None

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    class _SmallNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(3)])
            self.emb = nn.Embedding(16, 32)
            self.requires_grad_(False)

    ref = _SmallNet()
    ckpt = tmp_path / "lazy_streams.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    with torch.device("meta"):
        shell = _SmallNet()

    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device="cuda:0",
        offload_blocks=(shell.blocks,),
        offload_tables=(shell.emb,),
        num_block_buffers=1,
    )
    # Before load(), blocks allocate no copy stream and offload_tables never allocates one.
    assert loader._bound.blocks._streams.copy is None
    assert not hasattr(loader._bound.table_loader, "_streams")

    # With max_vram_bytes=None, blocks stay resident (no copy stream) while offload_tables
    # stays offloaded on the caller's single compute stream (still zero side streams).
    loader.load(max_vram_bytes=None)
    assert loader.is_offloaded and loader.num_streamed_blocks == 0
    assert loader._bound.blocks._streams.copy is None
    assert not hasattr(loader._bound.table_loader, "_streams")

    # Shrinking to min_vram_bytes lazily creates the blocks copy stream, and reloading back stays clean.
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded and loader.num_streamed_blocks == 3
    assert loader._bound.blocks._streams.copy is not None
    assert not hasattr(loader._bound.table_loader, "_streams")
    loader.load(max_vram_bytes=None)
    assert loader.is_offloaded and loader.num_streamed_blocks == 0
    loader.close()


def test_quantized_weight_spec_immutability_and_mixed_merge_dim_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`QuantizedWeightSpec` freezes `storage`/`metadata` and mixed checkpoint merges validate `dim` before disk I/O."""
    from piper_kernels.weights import ConvRotInt8Tensor

    from piper_loader import QuantizedWeightSpec, cat_checkpoint_values, stack_checkpoint_values

    qw = ConvRotInt8Tensor.from_hp(torch.randn(16, 16, dtype=torch.bfloat16), group_size=16)
    raw_storage, raw_meta = qw.as_storage()
    caller_storage = dict(raw_storage)
    caller_meta = dict(raw_meta)
    spec = QuantizedWeightSpec(ConvRotInt8Tensor, caller_storage, caller_meta)
    orig_shape, orig_dtype = spec.shape, spec.dtype

    # Mutating caller dicts post-init must not affect the frozen spec; direct item assignment fails.
    caller_storage.clear()
    caller_meta["mutated"] = True
    assert set(spec.storage.keys()) == set(raw_storage.keys())
    assert "mutated" not in spec.metadata
    assert (spec.shape, spec.dtype) == (orig_shape, orig_dtype)
    with pytest.raises(TypeError):
        spec.storage["extra"] = torch.zeros(1)  # type: ignore[index]
    with pytest.raises(TypeError):
        spec.metadata["extra"] = 1  # type: ignore[index]

    # Mixed [FileTensor, Tensor] with invalid dim must fail BEFORE calling FileTensor.read_cpu().
    ckpt = tmp_path / "merge_dim.safetensors"
    save_file({"a": torch.randn(4, 4)}, ckpt)
    ft = SafetensorsIndex.open(ckpt)["a"]
    reads = 0
    orig_read_cpu = ft.read_cpu

    def _spy_read_cpu(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal reads
        reads += 1
        return orig_read_cpu(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ft, "read_cpu", _spy_read_cpu)
    with pytest.raises(IndexError):
        cat_checkpoint_values([ft, torch.zeros(4, 4)], dim=5)
    with pytest.raises(IndexError):
        stack_checkpoint_values([ft, torch.zeros(4, 4)], dim=5)
    assert reads == 0


def test_host_store_create_guard_normalizes_unindexed_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """`HostStore._create_guard` resolves unindexed `torch.device('cuda')` to a concrete device index."""
    import piper_loader.host_store as hs_mod

    _, host = _fake_stack()
    seen_device_ids: list[int | None] = []
    orig_guard = hs_mod._core.EntryGuard

    def _capture_guard(raw_store: object, device_id: int | None = None) -> object:
        seen_device_ids.append(device_id)
        return orig_guard(raw_store, device_id)  # type: ignore[arg-type]

    monkeypatch.setattr(hs_mod._core, "EntryGuard", _capture_guard)
    _ = host._create_guard(torch.device("cuda"))
    _ = host._create_guard(torch.device("cpu"))
    assert seen_device_ids[0] is not None and isinstance(seen_device_ids[0], int)
    assert seen_device_ids[1] is None


def test_entry_guard_watermark_pruning_after_unpinned_and_synced_transfers() -> None:
    """#59 [P2].7: Host-synced unpinned transfer and explicit synchronize_ticket prune EntryGuard immediately."""
    rt, host = _fake_stack(max_pinned_bytes=0, max_pageable_bytes=64 * 1024)
    if "capture_epochs" not in rt._get_fake_stats():
        pytest.skip("Requires review/fix-rust Rust EntryGuard watermark pruning")
    src = torch.arange(32, dtype=torch.float32)
    wid = host._register(src)
    guard = host._create_guard(torch.device("cpu"))
    guard.track_entries([wid])
    dst = torch.zeros_like(src)

    # 1. Host-synchronized unpinned transfer (max_pinned_bytes=0) with synchronize=False:
    #    ticket already completed on host -> EntryGuard must not retain pending state or block unregister.
    host._transfer_batch_to_gpu([wid], [int(dst.data_ptr())], stream=1, device="cpu", guard=guard, synchronize=False)
    assert torch.equal(dst, src)
    assert not guard.has_pending_tickets()
    guard.unregister_entries([wid])

    # 2. Pinned async transfer followed by explicit store._synchronize_ticket():
    #    EntryGuard must prune completed watermarks before rejecting unregister_entries().
    host.set_budgets(64 * 1024, 0)
    wid2 = host._register(src)
    guard.track_entries([wid2])
    # Warm into pinned tier first, then issue async pinned transfer.
    host._transfer_batch_to_gpu([wid2], [int(dst.data_ptr())], stream=1, device="cpu", synchronize=True)
    tk = host._transfer_batch_to_gpu(
        [wid2], [int(dst.data_ptr())], stream=1, device="cpu", guard=guard, synchronize=False
    )
    host._synchronize_ticket(tk, device="cpu")
    assert not guard.has_pending_tickets()
    guard.unregister_entries([wid2])
