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
        "try_transfer_pinned_batch_to_gpu",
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

    undersized_dst = torch.empty((2, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="exceeds buffer length"):
        host._read_cpu_region([wid], undersized_dst, [0])

    with pytest.raises(ValueError, match="device index must be >= 0"):
        host._try_transfer_pinned_batch_to_gpu([], [], stream=1, device=-1)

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
    assert spec.resolved_active_type is _Active
    assert spec.needs_transcode is True

    from piper_loader._quantized import register_quantized

    _, host = _fake_stack()
    with torch.inference_mode():
        reg = register_quantized(host, spec)
    assert reg.resolved_active_type is _Active
    assert reg.vram_bytes == 32


def test_copy_bytes_to_cpu_tensor_and_mailbox_close_leak_over_uaf() -> None:
    from piper_loader._safetensors import _copy_bytes_to_cpu_tensor as bytes_to_cpu_tensor
    from piper_loader._staging import MailboxHandle
    from piper_loader.host_store import copy_tensor_bytes as tensor_to_bytes

    for dtype, shape in (
        (torch.uint8, (0,)),
        (torch.bfloat16, (4, 8)),
        (torch.float32, (3, 5)),
        (torch.int64, (2, 2)),
    ):
        src = (
            torch.empty(shape, dtype=dtype)
            if 0 in shape
            else torch.arange(int(torch.tensor(shape).prod().item())).to(dtype).reshape(shape)
        )
        raw = tensor_to_bytes(src)
        with torch.inference_mode():
            out = bytes_to_cpu_tensor(raw, dtype=dtype, shape=shape)
        assert not out.is_inference()
        assert out.dtype == dtype and tuple(out.shape) == shape
        assert torch.equal(out, src)

    with pytest.raises(ValueError, match="does not match"):
        bytes_to_cpu_tensor(b"\x00\x01", dtype=torch.float32, shape=(1,))
    with pytest.raises(TypeError, match="expects bytes"):
        bytes_to_cpu_tensor("abcd", dtype=torch.uint8, shape=(4,))  # type: ignore[arg-type]

    rt, host = _fake_stack()
    # _read_cpu_tensor rejects short/oversized weights instead of returning zero-padded tails.
    wid_empty = host._register(torch.empty((0,), dtype=torch.uint8))
    wid_short = host._register(torch.arange(4, dtype=torch.uint8))
    with pytest.raises(ValueError, match="does not match"):
        host._read_cpu_tensor(wid_empty, dtype=torch.float32, shape=(1,))
    with pytest.raises(ValueError, match="does not match"):
        host._read_cpu_tensor(wid_short, dtype=torch.float32, shape=(2,))
    # Fake runtime rejects CUDA device specs to prevent CPU copy onto VRAM pointers.
    with pytest.raises(ValueError, match="fake runtime"):
        host._transfer_batch_to_gpu([], [], stream=1, device="cuda:0")
    with pytest.raises(ValueError, match="fake runtime"):
        host._synchronize_ticket(0, device="cuda:0")
    m = nn.Linear(4, 4, bias=False)
    with pytest.raises(ValueError, match="fake HostStore"):
        ModelLoader(m, {"weight": torch.zeros(4, 4)}, store=host, device="cuda:0")

    # MailboxHandle.close() enforces leak-over-UAF on synchronize_device failure and marks closed.
    mb = MailboxHandle(
        host.runtime,
        torch.device("cpu"),
        store=host,
        num_slots=2,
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
    assert loader._blocks._streams.copy is None
    assert not hasattr(loader._table_loader, "_streams")

    # With max_vram_bytes=None, blocks stay resident (no copy stream) while offload_tables
    # stays offloaded on the caller's single compute stream (still zero side streams).
    loader.load(max_vram_bytes=None)
    assert loader.is_offloaded and loader.num_streamed_blocks == 0
    assert loader._blocks._streams.copy is None
    assert not hasattr(loader._table_loader, "_streams")

    # Shrinking to min_vram_bytes lazily creates the blocks copy stream, and reloading back stays clean.
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded and loader.num_streamed_blocks == 3
    assert loader._blocks._streams.copy is not None
    assert not hasattr(loader._table_loader, "_streams")
    loader.load(max_vram_bytes=None)
    assert loader.is_offloaded and loader.num_streamed_blocks == 0
    loader.close()
