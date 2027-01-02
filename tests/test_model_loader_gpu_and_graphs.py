"""Live GPU, `torch.compile`, multi-GPU, and CUDA/HIP Graph capture tests for `ModelLoader`."""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch
from torch import nn

from piper_loader import (
    Adapter,
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedWeightSpec,
    SafetensorsIndex,
    lookup_rows,
    stream_blocks,
    stream_rows,
    use_block,
)
from tests._helpers import GPU, MULTI_GPU, save_file, transfer_one
from tests._model_loader_fixtures import (
    FeedForwardBlock as _FeedForwardBlock,
    HybridDit as _HybridDit,
    HybridPleModel as _HybridPleModel,
    ThreeBlockLinear as _ThreeBlockLinear,
    save_model_weights as _save_model_weights,
)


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
        weights[key] = QuantizedWeightSpec(wtype, {s: idx[f"{key}.{s}"] for s in slot_names}, meta)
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

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _CompileDit()

    loader = ModelLoader(
        shell,
        weights,  # type: ignore[arg-type]
        store=host,
        device=device,
        offload_blocks=(shell.blocks,),
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)  # 2 ping-pong slots shared across 4 blocks!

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
    """Two ModelLoaders on cuda:0 & cuda:1 sharing one HostStore while active device stays cuda:0."""
    ref, idx, adapter, x_cpu, expected, expected_lora = _make_mgpu_reference(tmp_path)
    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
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
        loader0.load(max_vram_bytes=None)
        loader1.load(max_vram_bytes=loader1.min_vram_bytes)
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
        assert host.stats.disk_reads == len(loader0.parameter_names)

        loader0.set_adapters([adapter], [1.0])
        loader1.set_adapters([adapter], [1.0])
        assert torch.cuda.current_device() == 0
        with torch.inference_mode():
            y0_lora = m0(x0, loader=loader0)
            with torch.cuda.device(d1):
                y1_lora = m1(x1, loader=loader1)
        torch.testing.assert_close(y0_lora.cpu(), expected_lora, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(y1_lora.cpu(), expected_lora, rtol=1e-4, atol=1e-4)

        loader1.load(max_vram_bytes=None)
        assert not loader1.is_offloaded and torch.cuda.current_device() == 0
        loader0.unload()
        loader1.unload()
        assert torch.cuda.current_device() == 0


def test_model_loader_cpu_graphed_offload_fake_capture_and_lora(tmp_path: Path) -> None:
    """CPU FakeGpuRuntime exercises graphed ModelLoader offload, LoRA staging, and eager interleave."""
    torch.manual_seed(205)
    dim = 32
    ref = _ThreeBlockLinear(in_f=dim, rows=dim)
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, tmp_path / "three_lin.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "three_lin.safetensors")

    rt = GpuRuntime.create_fake()
    host = HostStore(
        rt, max_pinned_bytes=64 * 1024, max_pageable_bytes=64 * 1024, chunk_bytes=32 * 1024
    )

    with torch.device("meta"):
        shell = _ThreeBlockLinear(in_f=dim, rows=dim)
    loader = ModelLoader(
        shell, idx, store=host, device="cpu", offload_blocks=(shell.blocks,), num_block_buffers=2
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded

    x = torch.randn(4, dim)
    expected = ref.blocks[2](ref.blocks[1](ref.blocks[0](x)))

    def forward_stream() -> torch.Tensor:
        h = x
        for blk in stream_blocks(shell.blocks, loader):
            h = blk(h)
        return h

    torch.testing.assert_close(forward_stream(), expected)
    rt._raw.set_fake_capturing(True)
    y_cap = forward_stream()
    rt._raw.set_fake_capturing(False)
    torch.testing.assert_close(y_cap, expected)
    torch.testing.assert_close(forward_stream(), expected)

    lora_a, lora_b = torch.randn(4, dim) * 0.1, torch.randn(dim, 4) * 0.1
    ad = Adapter({"blocks.1.lora_A.weight": lora_a, "blocks.1.lora_B.weight": lora_b})
    loader.set_adapters([ad], [0.5])
    w1_lora = ref.blocks[1].weight + 0.5 * (lora_b @ lora_a)
    expected_lora = ref.blocks[2](torch.nn.functional.linear(ref.blocks[0](x), w1_lora))

    rt._raw.set_fake_capturing(True)
    y_lora = forward_stream()
    rt._raw.set_fake_capturing(False)
    torch.testing.assert_close(y_lora, expected_lora, atol=1e-5, rtol=1e-5)
    loader.close()

    # Bounce-fallback path (no mapped pinned UVA) still captures and streams identically.
    rt._raw.set_fake_fail_register_mapped_host(True)
    try:
        with torch.device("meta"):
            shell2 = _ThreeBlockLinear(in_f=dim, rows=dim)
        ldr2 = ModelLoader(shell2, idx, store=host, device="cpu", offload_blocks=(shell2.blocks,))
        ldr2.load(max_vram_bytes=ldr2.min_vram_bytes)
        rt._raw.set_fake_capturing(True)
        h2 = x
        for blk in stream_blocks(shell2.blocks, ldr2):
            h2 = blk(h2)
        rt._raw.set_fake_capturing(False)
        torch.testing.assert_close(h2, expected)
        ldr2.close()
    finally:
        rt._raw.set_fake_capturing(False)
        rt._raw.set_fake_fail_register_mapped_host(False)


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
    rt = GpuRuntime.create_auto()

    torch.manual_seed(206)
    dim = 512  # 1 MiB per float32 linear
    ref = _StemAndBlocks(n_blocks=4, dim=dim)
    ckpt_a, ckpt_b = tmp_path / "model_a.safetensors", tmp_path / "rival_b.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt_a)
    rival = torch.randn((2048, dim), dtype=torch.float32)  # 4 MiB rival to evict pinned RAM
    save_file({"rival": rival}, ckpt_b)

    host = HostStore(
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
    loader.load(max_vram_bytes=loader.min_vram_bytes + (dim * dim * 4))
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
    host._synchronize_ticket(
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
    from piper_loader import open_checkpoint, unfold_quantized_checkpoint

    rt = GpuRuntime.create_auto()
    torch.manual_seed(207)
    ref = _HybridPleModel(n_layers=2, dim=64, vocab=32)
    q_ple = ConvRotInt8Tensor.from_hp(ref.layers[1].ple.weight.detach().to(torch.bfloat16), group_size=64)
    raw_weights: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    raw_weights["layers.1.ple.weight"] = q_ple
    flat, meta = unfold_quantized_checkpoint(raw_weights)
    ckpt = tmp_path / "gpu_ple.safetensors"
    save_file(flat, ckpt, metadata=meta)
    opened = open_checkpoint(ckpt)

    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)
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
    loader.load(max_vram_bytes=loader.min_vram_bytes)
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


def test_model_loader_unload_after_close_and_resident_capture_bounce_fallback(tmp_path: Path) -> None:
    """unload() after close() and resident capture under bounce fallback stay safe."""
    torch.manual_seed(208)
    ref = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    ckpt = tmp_path / "ple_close.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        s1 = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    with ModelLoader(
        s1, idx, store=host, device="cpu", offload_blocks=(s1.layers,), offload_tables=[s1.layers[0].ple]
    ) as ldr1:
        ldr1.load(max_vram_bytes=ldr1.min_vram_bytes)
        ldr1.close()
    assert ldr1.is_closed and not ldr1.is_loaded
    ldr1.unload()

    rt._raw.set_fake_fail_register_mapped_host(True)
    try:
        with torch.device("meta"):
            s3 = _HybridPleModel(n_layers=2, dim=64, vocab=16)
        ldr3 = ModelLoader(s3, idx, store=host, device="cpu", offload_blocks=(s3.layers,))
        ldr3.load(max_vram_bytes=ldr3.min_vram_bytes)
        rt._raw.set_fake_capturing(True)
        with use_block(s3.stem, ldr3):
            _ = s3.stem(torch.randn(1, 64))
        rt._raw.set_fake_capturing(False)
        ldr3.close()
    finally:
        rt._raw.set_fake_capturing(False)
        rt._raw.set_fake_fail_register_mapped_host(False)


@GPU
def test_live_gpu_model_loader_no_false_hits_after_replay_or_set_adapters(tmp_path: Path) -> None:
    """P0 #1/#2: Eager prefetch or set_adapters A->B->A across graph.replay() never causes false hits."""
    rt = GpuRuntime.create_auto()
    torch.manual_seed(209)
    dim = 128
    ref = _StemAndBlocks(n_blocks=4, dim=dim)
    ckpt = tmp_path / "reg_gpu_p0.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _StemAndBlocks(n_blocks=4, dim=dim)
    loader = ModelLoader(
        shell, idx, store=host, device="cuda:0", offload_blocks=(shell.blocks,), num_block_buffers=2
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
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
    rt = GpuRuntime.create_auto()
    torch.manual_seed(210)
    dim = 128
    ref = _StemAndBlocks(n_blocks=4, dim=dim)
    ckpt = tmp_path / "reg_gpu_p1.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _StemAndBlocks(n_blocks=4, dim=dim)
    loader = ModelLoader(
        shell, idx, store=host, device="cuda:0", offload_blocks=(shell.blocks,), num_block_buffers=2
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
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


@GPU
def test_live_gpu_offload_slices_auto_pinned_reserve_and_host_node_caching(tmp_path: Path) -> None:
    """Offloaded slices auto-reserve pinned slabs on load and cache Host-Node misses with 0 disk re-reads."""
    from piper_loader import stream_slices

    torch.manual_seed(8403)
    rt = GpuRuntime.create_auto()
    store = HostStore(rt, max_pinned_bytes=16 * 4096, max_pageable_bytes=0, chunk_bytes=4096)
    w_cpu = torch.randn(4, 32, 32, dtype=torch.float32)  # 4 slices × 4096 B
    save_file({"w": w_cpu}, tmp_path / "experts.safetensors")
    exp_idx = SafetensorsIndex.open(tmp_path / "experts.safetensors")
    with torch.device("meta"):
        exp_mod = nn.Module()
        exp_mod.register_buffer("w", torch.empty(4, 32, 32, dtype=torch.float32))
    loader = ModelLoader(
        exp_mod, exp_idx, store=store, device="cuda:0", offload_slices=(exp_mod,), max_active_slices=1
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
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


@GPU
def test_live_gpu_captured_stream_blocks_caches_large_weights_over_4mib(tmp_path: Path) -> None:
    """Captured stream_blocks weights > 4 MiB admit full payloads into pre-reserved pinned RAM."""
    torch.manual_seed(8405)
    # Each block weight is 6.25 MiB (split across multiple 1 MiB mailbox chunks).
    weights = {f"blocks.{i}.weight": torch.randn(1280, 1280, dtype=torch.float32) for i in range(4)}
    save_file(weights, tmp_path / "big_blocks.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "big_blocks.safetensors")

    rt = GpuRuntime.create_auto()
    store = HostStore(
        rt,
        max_pinned_bytes=64 * 1024 * 1024,
        max_pageable_bytes=0,
        chunk_bytes=16 * 1024 * 1024,
    )
    with torch.device("meta"):
        model = nn.Module()
        model.blocks = nn.ModuleList([nn.Linear(1280, 1280, bias=False) for _ in range(4)])

    loader = ModelLoader(model, idx, store=store, device="cuda:0", offload_blocks=model.blocks)
    loader.load(max_vram_bytes=loader.min_vram_bytes)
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
    assert store.stats.disk_reads == 4

    # Replay 2 & 3 hit pinned RAM for every chunk with ZERO additional disk reads
    # and 1 logical pinned hit per weight per replay (identical on CUDA UVA and ROCm bounce).
    for _ in range(2):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)
    assert store.stats.disk_reads == 4
    assert store.stats.pinned_hits == 8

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

    rt = GpuRuntime.create_auto()
    store = HostStore(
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
    la.load(max_vram_bytes=la.min_vram_bytes)
    xa = torch.randn(1, 768, device="cuda:0")
    for _ in range(3):
        for blk in stream_blocks(ma.blocks, la):
            _ = blk(xa)
    torch.cuda.synchronize("cuda:0")
    assert store.stats.num_pinned_entries == 4

    # Model B loads offloaded on dev_b: must pre-reserve slabs on top of active Model A!
    lb = ModelLoader(mb, idx_b, store=store, device=dev_b, offload_blocks=mb.blocks)
    lb.load(max_vram_bytes=lb.min_vram_bytes)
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


def _count_gpu_transfers(host: HostStore, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    counts = [0]
    orig_transfer = host._transfer_batch_to_gpu

    def observing_transfer(*args, **kwargs):
        res = orig_transfer(*args, **kwargs)
        if res is not None:
            counts[0] += 1
        return res

    monkeypatch.setattr(host, "_transfer_batch_to_gpu", observing_transfer)
    return counts


def _count_mailbox_fetches(mailbox: object, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    counts = [0]
    orig_fetch = mailbox.fetch_segmented_stage  # type: ignore[attr-defined]

    def _observing_fetch(*args: object, **kwargs: object) -> object:
        counts[0] += 1
        return orig_fetch(*args, **kwargs)

    monkeypatch.setattr(mailbox, "fetch_segmented_stage", _observing_fetch)
    return counts


@GPU
@pytest.mark.parametrize("max_pinned_bytes", [0, 64 * 1024 * 1024])
def test_gpu_eager_block_staging_and_immediate_graph_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_pinned_bytes: int
) -> None:
    """Live GPU: eager blocks route through HostStore DMA (0 mailbox use); capture uses 1-ring mailbox."""
    torch.manual_seed(1314 + int(max_pinned_bytes > 0))
    device = torch.device("cuda:0")
    ref = _HybridDit(dim=32, n_double=3, n_single=2)
    idx = _save_model_weights(ref, tmp_path / f"gpu_async_{max_pinned_bytes}.safetensors")
    x_cpu = torch.randn(4, 32)
    expected = ref(x_cpu)

    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=max_pinned_bytes, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _HybridDit(dim=32, n_double=3, n_single=2)
    shell.rope_scale = ref.rope_scale.to(device)
    loader = ModelLoader(
        shell, idx, store=host, device=device, offload_blocks=(shell.double_blocks, shell.single_blocks)
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    transfer_calls = _count_gpu_transfers(host, monkeypatch)
    x_gpu = x_cpu.to(device)
    try:
        with torch.inference_mode():
            assert loader._bound.blocks.stream_pool is not None
            mailbox = loader._bound.blocks.stream_pool._mailbox
            assert mailbox is not None and mailbox.num_rings == 1
            preregistered_tags = len(mailbox._tag_map)
            assert preregistered_tags == 5
            mailbox_fetches = _count_mailbox_fetches(mailbox, monkeypatch)

            out_cold = shell(x_gpu, loader=loader)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_cold.cpu(), expected, rtol=1e-4, atol=1e-4)
            assert transfer_calls[0] == 5 and mailbox_fetches[0] == 0

            reads_after_cold, hits_before, transfer_calls[0] = host.stats.disk_reads, host.stats.pinned_hits, 0
            out_warm = shell(x_gpu, loader=loader)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_warm.cpu(), expected, rtol=1e-4, atol=1e-4)
            # 2 single_blocks stay in their 2 GPU slots; only the 3 double_blocks restage.
            assert transfer_calls[0] == 3 and mailbox_fetches[0] == 0
            assert max_pinned_bytes == 0 or (
                host.stats.disk_reads == reads_after_cold and host.stats.pinned_hits > hits_before
            )

            # Cold eager prefetch skips blocking GPU DMA (0 calls); immediate CUDA Graph capture works cleanly.
            host.clear_idle()
            transfer_calls[0] = 0
            with use_block(shell.embed, loader, prefetch=shell.double_blocks[0]):
                pass
            assert transfer_calls[0] == 0 and mailbox_fetches[0] == 0
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.device(device), torch.cuda.graph(graph, stream=torch.cuda.Stream(device=device)):
                out_graph = shell(x_gpu, loader=loader)
            assert mailbox_fetches[0] == 5 and len(mailbox._tag_map) == preregistered_tags
            _replay_stream_graph(graph, out_graph, expected.to(device))
            del graph
    finally:
        loader.close()


class _WideBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(128, 192, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)[:, :128]


def _capture_and_assert_graph(device: torch.device, fn, ref_out: torch.Tensor) -> None:
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.device(device), torch.cuda.graph(graph, stream=torch.cuda.Stream(device=device)):
        captured = fn()
    _replay_stream_graph(graph, captured, ref_out)


@GPU
def test_live_gpu_multi_segment_blocks_early_break_and_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live GPU: multi-batch non-aligned blocks stream cleanly in eager and capture across break/error."""
    import piper_loader._block_stream as block_stream_mod

    # 4096 B segments * 16 entries = 64 KiB/batch; (192, 128) f32 weight + bias = 97 KiB (25 segs -> 2 batches).
    monkeypatch.setattr(block_stream_mod, "_BLOCK_MAILBOX_SEGMENT_BYTES", 4096)
    torch.manual_seed(9102)
    device = torch.device("cuda:0")

    ref = nn.Module()
    ref.blocks = nn.ModuleList([_WideBlock() for _ in range(4)])
    ckpt = tmp_path / "multi_segment_blocks.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    x_cpu = torch.randn((2, 128), dtype=torch.float32)
    expected = x_cpu
    for blk in ref.blocks:
        expected = blk(expected)

    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=0, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = nn.Module()
        shell.blocks = nn.ModuleList([_WideBlock() for _ in range(4)])
    loader = ModelLoader(
        shell, SafetensorsIndex.open(ckpt), store=host, device=device,
        offload_blocks=(shell.blocks,), num_block_buffers=2,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    x_gpu = x_cpu.to(device)

    def _run_all() -> torch.Tensor:
        h = x_gpu
        for blk in stream_blocks(shell.blocks, loader):
            h = blk(h)
        return h

    def _run_first_break() -> torch.Tensor:
        for blk in stream_blocks(shell.blocks, loader):
            out_first = blk(x_gpu)
            break
        return out_first

    try:
        streamer = loader._bound.blocks.stream_pool
        assert streamer is not None
        assert streamer._mailbox is not None and streamer._mailbox.num_rings == 1

        out = _run_all()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out.cpu(), expected, atol=1e-4, rtol=1e-4)

        _run_first_break()

        with pytest.raises(RuntimeError, match="boom"):
            for i, blk in enumerate(stream_blocks(shell.blocks, loader)):
                _ = blk(x_gpu)
                if i == 1:
                    raise RuntimeError("boom")

        _capture_and_assert_graph(device, _run_all, expected.to(device))
        # Early break inside a CUDA Graph + post-graph eager exception with lookahead
        # must join copy_stream cleanly without unjoined-capture errors.
        _capture_and_assert_graph(device, _run_first_break, ref.blocks[0](x_cpu).to(device))
        with pytest.raises(RuntimeError, match="post-graph boom"):
            for i, blk in enumerate(stream_blocks(shell.blocks, loader)):
                _ = blk(x_gpu)
                if i == 0:
                    raise RuntimeError("post-graph boom")
    finally:
        loader.close()


@GPU
@pytest.mark.parametrize("num_block_buffers", [1, 2])
def test_live_gpu_strided_prefetch_and_immediate_capture(
    tmp_path: Path,
    num_block_buffers: int,
) -> None:
    """Live GPU: num_block_buffers=1 and 2 overlap Disk->RAM prefetch, preserve strided RAM, and capture cleanly."""
    torch.manual_seed(1462)
    device = torch.device("cuda:0")
    block_bytes = 512 * 512 * 4  # 1 MiB per block; 6 MiB total -> 3 MiB budget (2 strided + 1 prefetch)

    ref = nn.Module()
    ref.blocks = nn.ModuleList([nn.Linear(512, 512, bias=False) for _ in range(6)])
    ckpt = tmp_path / f"gpu_{num_block_buffers}buf_strided.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    x_cpu = torch.randn(16, 512, dtype=torch.float32)
    expected = x_cpu
    for blk in ref.blocks:
        expected = blk(expected)

    host = HostStore(
        GpuRuntime.create_auto(),
        max_pinned_bytes=3 * block_bytes,
        max_pageable_bytes=0,
        chunk_bytes=block_bytes,
    )
    with torch.device("meta"):
        shell = nn.Module()
        shell.blocks = nn.ModuleList([nn.Linear(512, 512, bias=False) for _ in range(6)])
    loader = ModelLoader(
        shell, SafetensorsIndex.open(ckpt), store=host, device=device,
        offload_blocks=(shell.blocks,), num_block_buffers=num_block_buffers,
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    x_gpu = x_cpu.to(device)

    def _run_forward() -> torch.Tensor:
        h = x_gpu
        for blk in stream_blocks(shell.blocks, loader):
            h = blk(h)
        return h

    try:
        assert host.stats.pinned_reserved_bytes == 3 * block_bytes
        with torch.inference_mode():
            for pass_index in range(3):
                reads_before = host.stats.disk_reads
                out = _run_forward()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out.cpu(), expected, atol=1e-3, rtol=1e-3)
                assert host.stats.pinned_reserved_bytes == 3 * block_bytes
                if pass_index >= 1:
                    # 2 cached strided blocks never re-read from disk across passes 2 and 3.
                    assert host.stats.disk_reads - reads_before <= 4
            assert host.stats.pinned_hits >= 4

            # Immediate CUDA Graph capture after eager background prefetch must not invalidate capture.
            _capture_and_assert_graph(device, _run_forward, expected.to(device))
    finally:
        loader.close()


@GPU
def test_live_gpu_hybrid_capture_prefix_guards_and_error_join(tmp_path: Path) -> None:
    """#61 [P0].1, [P0].3, [P1].2: Live CUDA/HIP Graph prefix scope, capture guards, and error join."""
    device = torch.device("cuda:0")
    torch.manual_seed(9201)

    class _HybridNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.prefix = nn.ModuleList([nn.Linear(64, 64, bias=False)])
            self.tail = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in range(2)])
            self.requires_grad_(False)

    ref = _HybridNet().to(dtype=torch.bfloat16)
    ckpt = tmp_path / "hybrid_gpu.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _HybridNet().to(dtype=torch.bfloat16)
    loader = ModelLoader(
        shell, idx, store=host, device=device,
        offload_blocks=(*shell.prefix, *shell.tail), num_block_buffers=1,
    )
    loader.load(max_vram_bytes=2 * 64 * 64 * 2)
    assert loader.num_resident_blocks == 1 and loader.num_streamed_blocks == 2
    x = torch.randn((4, 64), dtype=torch.bfloat16, device=device)
    ref_gpu = ref.to(device)
    expected = ref_gpu.tail[1](ref_gpu.tail[0](ref_gpu.prefix[0](x)))
    try:
        def _forward_all() -> torch.Tensor:
            h = x
            for blk in stream_blocks(shell.prefix, loader):
                h = blk(h)
            for blk in stream_blocks(shell.tail, loader):
                h = blk(h)
            return h

        _capture_and_assert_graph(device, _forward_all, expected)
        with use_block(shell.tail[0], loader):
            _ = shell.tail[0](x)
        torch.cuda.synchronize(device)
        _capture_and_assert_graph(device, _forward_all, expected)

        g_err = torch.cuda.CUDAGraph()
        with torch.cuda.device(device), torch.cuda.graph(g_err, stream=torch.cuda.Stream(device=device)):
            for op in (
                lambda: loader.load(max_vram_bytes=None),
                lambda: loader.set_adapters([]),
                loader.unload,
                loader.close,
            ):
                with pytest.raises(RuntimeError, match="during CUDA/HIP Graph capture"):
                    op()
        torch.cuda.synchronize(device)
        assert loader.is_loaded and not loader.is_closed
        torch.testing.assert_close(_forward_all(), expected, atol=1e-2, rtol=1e-2)

        bad_delta = Adapter({"tail.0.weight": torch.randn(1, 64, 64, dtype=torch.bfloat16)})
        loader.set_adapters([bad_delta], [1.0])
        g_bad = torch.cuda.CUDAGraph()
        with pytest.raises(ValueError, match="would expand target shape"):
            with torch.cuda.device(device), torch.cuda.graph(g_bad, stream=torch.cuda.Stream(device=device)):
                with use_block(shell.tail[0], loader):
                    _ = shell.tail[0](x)
        torch.cuda.synchronize(device)
    finally:
        loader.close()


@GPU
def test_live_gpu_meta_adapter_synthesized_keep_alive_shared_graph_pool() -> None:
    """#61 [P0].2: Live CUDAGraph retains synthesized `{key: None}` LoRA weights across eager + shared pool."""
    device = torch.device("cuda:0")
    torch.manual_seed(9202)
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    x = torch.randn((4, 64), dtype=torch.bfloat16, device=device)
    with torch.device("meta"):
        meta_shell = nn.Module()
        meta_shell.blocks = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in range(3)]).to(dtype=torch.bfloat16)
    lora_a = torch.randn(4, 64, dtype=torch.bfloat16) * 0.2
    lora_b = torch.randn(64, 4, dtype=torch.bfloat16) * 0.2
    ad_meta = Adapter({"blocks.2.lora_A.weight": lora_a, "blocks.2.lora_B.weight": lora_b})
    w0, w1 = torch.randn(64, 64, dtype=torch.bfloat16), torch.randn(64, 64, dtype=torch.bfloat16)
    meta_loader = ModelLoader(
        meta_shell,
        {"blocks.0.weight": w0, "blocks.1.weight": w1, "blocks.2.weight": None},
        store=host,
        device=device,
        offload_blocks=(meta_shell.blocks,),
        num_block_buffers=1,
    )
    meta_loader.load(max_vram_bytes=meta_loader.min_vram_bytes)
    assert meta_loader.num_resident_blocks == 0 and meta_loader.num_streamed_blocks == 3
    meta_loader.set_adapters([ad_meta], [1.0])
    try:
        h_ref = torch.nn.functional.linear(torch.nn.functional.linear(x, w0.to(device)), w1.to(device))
        expected_meta = torch.nn.functional.linear(h_ref, (lora_b @ lora_a).to(device))
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.device(device), torch.cuda.graph(g1, stream=torch.cuda.Stream(device=device)):
            h = x
            for blk in stream_blocks(meta_shell.blocks, meta_loader):
                h = blk(h)
            out1 = h
        torch.cuda.synchronize(device)
        for blk in stream_blocks(meta_shell.blocks, meta_loader):
            _ = blk(x)
        torch.cuda.synchronize(device)
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.device(device), torch.cuda.graph(g2, pool=g1.pool(), stream=torch.cuda.Stream(device=device)):
            _ = torch.ones((64, 64), dtype=torch.bfloat16, device=device) * 7.0
        torch.cuda.synchronize(device)
        g2.replay()
        g1.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out1, expected_meta, atol=1e-2, rtol=1e-2)
    finally:
        meta_loader.close()
