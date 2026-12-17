"""CPU (`FakeGpuRuntime`) and live CUDA Graph tests for unified `GraphStager`."""

from __future__ import annotations

import gc
import weakref
from pathlib import Path

import pytest
import torch

from piper_loader import GpuRuntime, HostStore, TicketRing, _core, open_checkpoint

from ._helpers import GPU, make_fake_host, save_file


def _register_indexed(
    stager: _core.GraphStager,
    wids: list[int],
    bounce_stride: int,
    chunk_slots: int,
    *,
    pin_memory: bool = False,
) -> tuple[int, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    miss_items = torch.zeros((len(wids),), dtype=torch.int32, pin_memory=pin_memory)
    num_misses = torch.zeros((1,), dtype=torch.int32, pin_memory=pin_memory)
    b0 = torch.zeros((chunk_slots, bounce_stride), dtype=torch.uint8, pin_memory=pin_memory)
    b1 = torch.zeros((chunk_slots, bounce_stride), dtype=torch.uint8, pin_memory=pin_memory)
    gid = stager.register_indexed(
        len(wids),
        int(miss_items.data_ptr()),
        int(miss_items.numel()),
        int(num_misses.data_ptr()),
        [(wids, bounce_stride, (int(b0.data_ptr()), int(b1.data_ptr())), (int(b0.nbytes), int(b1.nbytes)))],
        [miss_items, num_misses, b0, b1],
    )
    return gid, miss_items, num_misses, (b0, b1)


# --- Deterministic CPU (FakeGpuRuntime) tests -------------------------------


def test_graph_stager_cpu_indexed_keep_alive_and_error_latching(tmp_path: Path) -> None:
    ckpt = tmp_path / "experts.safetensors"
    raw = torch.randn((8, 256), dtype=torch.float32)  # 1024 B/item
    save_file({"experts": raw}, ckpt)

    rt, ring, host = make_fake_host(
        max_pinned_bytes=4 * 1024, max_pageable_bytes=4 * 1024, slab_bytes=4 * 1024
    )
    assert rt.supports_host_func is True
    wids = [host.register(sl) for sl in open_checkpoint(ckpt)["experts"].unbind(dim=0)]
    tmp_dst = torch.empty((256,), dtype=torch.float32)
    for wid in wids[:6]:
        host.transfer_to_gpu(wid, tmp_dst, stream=0, tickets=ring, cache_in_ram=True)

    stager = _core.GraphStager(host._raw, 0)
    gid, miss_items, num_misses, (b0, b1) = _register_indexed(stager, wids, 256 * 4, chunk_slots=2)
    weak_b0 = weakref.ref(b0)

    # Stage 3 misses spanning Pageable (0), Pinned (5), and Cold Disk (7).
    miss_items[:3] = torch.tensor([0, 5, 7], dtype=torch.int32)
    num_misses[0] = 3
    stager.stage_indexed_chunk(1, 2, gid, 0, 0, 2)
    stager.stage_indexed_chunk(1, 2, gid, 1, 2, 2)
    stager.check_error()
    assert torch.equal(b0.view(torch.float32)[0], raw[0])
    assert torch.equal(b0.view(torch.float32)[1], raw[5])
    assert torch.equal(b1.view(torch.float32)[0], raw[7])
    assert rt.fake_stats()["host_func_calls"] == 2

    # OOB item ID latches callback error cleanly without panicking.
    miss_items[0], num_misses[0] = 99, 1
    stager.stage_indexed_chunk(1, 2, gid, 0, 0, 2)
    with pytest.raises(RuntimeError, match="out of range"):
        stager.check_error()

    del b0, b1
    gc.collect()
    assert weak_b0() is not None
    stager.close()
    assert stager.is_closed is True
    gc.collect()
    assert weak_b0() is None


def test_graph_stager_cpu_batch_eviction_retry_sync_and_disabled_host_func(tmp_path: Path) -> None:
    ckpt_a, ckpt_b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    a0 = torch.randn((256, 256), dtype=torch.float32)  # 256 KiB
    a1 = torch.randn((512, 256), dtype=torch.float32)  # 512 KiB (> parallel memcpy threshold)
    rival = torch.randn((512, 256), dtype=torch.float32)
    save_file({"w0": a0, "w1": a1}, ckpt_a)
    save_file({"rival": rival}, ckpt_b)

    rt, ring, host = make_fake_host(
        max_pinned_bytes=768 * 1024, max_pageable_bytes=1024 * 1024, slab_bytes=256 * 1024
    )
    rt._raw.fake_set_supports_host_func(False)
    with pytest.raises(RuntimeError, match="LaunchHostFunc"):
        _core.GraphStager(host._raw)
    rt._raw.fake_set_supports_host_func(True)

    idx_a, idx_b = open_checkpoint(ckpt_a), open_checkpoint(ckpt_b)
    w_a0, w_a1, w_b0 = host.register(idx_a["w0"]), host.register(idx_a["w1"]), host.register(idx_b["rival"])
    dst0, dst1 = torch.empty_like(a0), torch.empty_like(a1)
    host.transfer_to_gpu(w_a0, dst0, stream=0, tickets=ring, cache_in_ram=True)
    host.transfer_to_gpu(w_a1, dst1, stream=0, tickets=ring, cache_in_ram=True)

    stager = _core.GraphStager(host._raw, None)
    assert stager.device_id == 0
    b0, b1 = torch.zeros((128 * 1024,), dtype=torch.uint8), torch.zeros((128 * 1024,), dtype=torch.uint8)
    weak_b0 = weakref.ref(b0)

    def run_batch(buf0: torch.Tensor, buf1: torch.Tensor) -> None:
        dst0.zero_()
        dst1.zero_()
        stager.stage_batch(
            1, 2, [w_a0, w_a1], [int(dst0.data_ptr()), int(dst1.data_ptr())],
            (int(buf0.data_ptr()), int(buf1.data_ptr())),
            (int(buf0.nbytes), int(buf1.nbytes)),
            [buf0, buf1],
        )
        stager.check_error()
        assert torch.equal(dst0, a0) and torch.equal(dst1, a1)

    # Pinned -> Pageable (after rival eviction) -> Disk (after set_budgets(0, 0)).
    p0 = host.stats.pinned_hits
    run_batch(b0, b1)
    assert host.stats.pinned_hits > p0

    host.transfer_to_gpu(w_b0, torch.empty_like(rival), stream=0, tickets=ring, cache_in_ram=True)
    pg0, d0 = host.stats.pageable_hits, host.stats.disk_reads
    run_batch(b0, b1)
    assert host.stats.pageable_hits > pg0 and host.stats.disk_reads == d0

    host.set_budgets(0, 0)
    host.clear_idle()
    d0 = host.stats.disk_reads
    run_batch(b0, b1)
    assert host.stats.disk_reads > d0

    # Failed device_synchronize retains keep_alive and retries on second close().
    del b0, b1
    rt._raw.fake_set_fail_device_sync(True)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="device_synchronize"):
            stager.close()
    gc.collect()
    assert weak_b0() is not None
    rt._raw.fake_set_fail_device_sync(False)
    stager.close()
    gc.collect()
    assert weak_b0() is None


def test_graph_stager_cpu_table_gather_keep_alive_and_error_latching(tmp_path: Path) -> None:
    ckpt = tmp_path / "table_stage.safetensors"
    f0 = torch.arange(32 * 16, dtype=torch.int16).reshape(32, 16)
    f1 = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)
    save_file({"f0": f0, "f1": f1}, ckpt)
    idx = open_checkpoint(ckpt)

    rt, _ring, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0)
    pool = _core.TablePool(
        [[idx["f0"]._raw, idx["f1"]._raw]],
        direct_io=False,
        cache_bytes=4096,
    )
    stager = _core.GraphStager(host._raw, 0)
    ids_host = torch.tensor([31, 0, 7, 15, 7], dtype=torch.int32)
    # Packed 64B-aligned single-DMA backing: 5*32 = 160 -> align 192; f1 at [192..192+80) -> 272 B.
    backing = torch.zeros((272,), dtype=torch.uint8)
    dst0 = backing[: 5 * 32].view(torch.int16).view(5, 16)
    dst1 = backing[192 : 192 + 5 * 16].view(torch.float32).view(5, 4)
    b0 = torch.zeros((512,), dtype=torch.uint8)
    b1 = torch.zeros((512,), dtype=torch.uint8)
    weak_b0 = weakref.ref(b0)

    stager.stage_table(
        1,
        2,
        pool,
        0,
        int(ids_host.data_ptr()),
        True,
        False,
        5,
        [int(dst0.data_ptr()), int(dst1.data_ptr())],
        272,
        (int(b0.data_ptr()), int(b1.data_ptr())),
        (int(b0.nbytes), int(b1.nbytes)),
        [ids_host, b0, b1, pool, backing],
    )
    stager.check_error()
    q = ids_host.to(torch.int64)
    assert torch.equal(dst0, f0[q]) and torch.equal(dst1, f1[q])
    assert rt.fake_stats()["host_func_calls"] == 1

    # Eager owned CPU int64 ids: rejects ids_is_i32=True and validates OOB synchronously.
    bad_cpu = torch.tensor([0, 99], dtype=torch.int64)
    with pytest.raises(ValueError, match="ids_owned_cpu"):
        stager.stage_table(
            1, 2, pool, 0, int(ids_host.data_ptr()), True, True, 2,
            [int(dst0.data_ptr()), int(dst1.data_ptr())], None,
            (int(b0.data_ptr()), int(b1.data_ptr())), (int(b0.nbytes), int(b1.nbytes)),
            [b0, b1, pool],
        )
    with pytest.raises(ValueError, match="out of bounds"):
        stager.stage_table(
            1,
            2,
            pool,
            0,
            int(bad_cpu.data_ptr()),
            False,
            True,
            2,
            [int(dst0.data_ptr()), int(dst1.data_ptr())],
            None,
            (int(b0.data_ptr()), int(b1.data_ptr())),
            (int(b0.nbytes), int(b1.nbytes)),
            [b0, b1, pool],
        )

    # OOB row id in HostPtr Host Node latches cleanly without panicking.
    ids_host[2] = 99
    stager.stage_table(
        1,
        2,
        pool,
        0,
        int(ids_host.data_ptr()),
        True,
        False,
        5,
        [int(dst0.data_ptr()), int(dst1.data_ptr())],
        272,
        (int(b0.data_ptr()), int(b1.data_ptr())),
        (int(b0.nbytes), int(b1.nbytes)),
        [ids_host, b0, b1, pool, backing],
    )
    with pytest.raises(RuntimeError, match="out of bounds"):
        stager.check_error()

    del b0, b1
    gc.collect()
    assert weak_b0() is not None
    stager.close()
    pool.close()
    gc.collect()
    assert weak_b0() is None


# --- Live CUDA / ROCm Hardware Graph Tests ----------------------------------


def _replay_and_check(
    graph: torch.cuda.CUDAGraph,
    stager: _core.GraphStager,
    out_gpu: torch.Tensor,
    expected: torch.Tensor,
    count: int = 3,
) -> None:
    out_gpu.zero_()
    for _ in range(count):
        graph.replay()
    torch.cuda.synchronize()
    stager.check_error()
    assert torch.equal(out_gpu, expected)


def _capture_3layer_graph(
    stager: _core.GraphStager,
    wids: list[int],
    slots: list[torch.Tensor],
    x_gpu: torch.Tensor,
    h_gpu: torch.Tensor,
    out_gpu: torch.Tensor,
) -> torch.cuda.CUDAGraph:
    b0 = torch.zeros((256 * 1024,), dtype=torch.uint8, pin_memory=True)
    b1 = torch.zeros((256 * 1024,), dtype=torch.uint8, pin_memory=True)
    host_stream = torch.cuda.Stream(device="cuda:0")

    def run_step() -> None:
        comp_s, host_s = int(torch.cuda.current_stream().cuda_stream), int(host_stream.cuda_stream)
        b_args = ((int(b0.data_ptr()), int(b1.data_ptr())), (int(b0.nbytes), int(b1.nbytes)), [b0, b1])
        stager.stage_batch(comp_s, host_s, [wids[0]], [int(slots[0].data_ptr())], *b_args)
        torch.mm(x_gpu, slots[0].T, out=out_gpu)
        stager.stage_batch(comp_s, host_s, [wids[1]], [int(slots[1].data_ptr())], *b_args)
        torch.mm(out_gpu, slots[1].T, out=h_gpu)
        stager.stage_batch(comp_s, host_s, [wids[2]], [int(slots[0].data_ptr())], *b_args)
        torch.mm(h_gpu, slots[0].T, out=out_gpu)

    run_step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_step()
    torch.cuda.synchronize()
    return graph


@GPU
def test_live_gpu_batch_cuda_graph_survives_pinned_pageable_nvme_eviction(tmp_path: Path) -> None:
    """Capture ONE 3-layer CUDA Graph and replay across Pinned -> Pageable -> Direct NVMe."""
    rt = GpuRuntime.auto()
    assert rt.supports_host_func is True

    ckpt_a, ckpt_b = tmp_path / "dense_a.safetensors", tmp_path / "dense_b.safetensors"
    torch.manual_seed(42)
    layers_cpu = [torch.randn((512, 512), dtype=torch.float32) for _ in range(3)]  # 3 x 1 MiB
    rival_cpu = torch.randn((1536, 512), dtype=torch.float32)
    save_file({f"w{i}": w for i, w in enumerate(layers_cpu)}, ckpt_a)
    save_file({"rival": rival_cpu}, ckpt_b)

    host = HostStore(
        rt,
        max_pinned_bytes=3 * 1024 * 1024,
        max_pageable_bytes=6 * 1024 * 1024,
        slab_bytes=3 * 1024 * 1024,
        direct_io=True,
    )
    ring = TicketRing(rt, device="cuda:0")
    idx_a, idx_b = open_checkpoint(ckpt_a), open_checkpoint(ckpt_b)
    wids = [host.register(idx_a[f"w{i}"]) for i in range(3)]
    wid_rival = host.register(idx_b["rival"])

    slots = [torch.empty((512, 512), dtype=torch.float32, device="cuda:0") for _ in range(2)]
    x_gpu = torch.randn((8, 512), dtype=torch.float32, device="cuda:0")
    h_gpu, out_gpu = torch.empty_like(x_gpu), torch.empty_like(x_gpu)
    expected = ((x_gpu @ layers_cpu[0].cuda().T) @ layers_cpu[1].cuda().T) @ layers_cpu[2].cuda().T

    cur_s = int(torch.cuda.current_stream().cuda_stream)
    for wid in wids:
        ring.sync_host(host.transfer_to_gpu(wid, slots[0], stream=cur_s, tickets=ring))

    stager = _core.GraphStager(host._raw, 0)
    graph = _capture_3layer_graph(stager, wids, slots, x_gpu, h_gpu, out_gpu)

    # Tier 1: Pinned RAM (back-to-back async replays).
    p0 = host.stats.pinned_hits
    _replay_and_check(graph, stager, out_gpu, expected, count=3)
    assert host.stats.pinned_hits > p0

    # Tier 2: Rival model evicts Model A -> Pageable RAM (ZERO graph recapture!).
    rival_gpu = torch.empty((1536, 512), dtype=torch.float32, device="cuda:0")
    ring.sync_host(host.transfer_to_gpu(wid_rival, rival_gpu, stream=cur_s, tickets=ring))
    pg0, d0 = host.stats.pageable_hits, host.stats.disk_reads
    _replay_and_check(graph, stager, out_gpu, expected, count=3)
    assert host.stats.pageable_hits > pg0 and host.stats.disk_reads == d0

    # Tier 3: Evict all RAM -> Direct NVMe O_DIRECT (ZERO graph recapture!).
    host.set_budgets(0, 0)
    host.clear_idle()
    d0 = host.stats.disk_reads
    _replay_and_check(graph, stager, out_gpu, expected, count=4)
    assert host.stats.disk_reads > d0

    del graph
    stager.close()


@GPU
def test_live_gpu_indexed_4chunk_ping_pong_graph_and_torch_compile(tmp_path: Path) -> None:
    """Verify 4-chunk ping-pong GraphStager inside CUDA Graph + torch.compile(fullgraph=True)."""
    rt = GpuRuntime.auto()
    ckpt = tmp_path / "moe_experts.safetensors"
    num_experts, rows, cols = 16, 64, 128  # 32 KiB/expert in float32
    torch.manual_seed(7)
    experts_cpu = torch.randn((num_experts, rows, cols), dtype=torch.float32)
    save_file({"experts": experts_cpu}, ckpt)

    host = HostStore(rt, max_pinned_bytes=0, max_pageable_bytes=0, direct_io=True)
    wids = [host.register(sl) for sl in open_checkpoint(ckpt)["experts"].unbind(dim=0)]
    stager = _core.GraphStager(host._raw, 0)
    gid, miss_items, num_misses, bufs = _register_indexed(
        stager, wids, rows * cols * 4, chunk_slots=2, pin_memory=True
    )
    host_stream = torch.cuda.Stream(device="cuda:0")

    @torch.library.custom_op("piper_loader_test::_stage_8_indexed", mutates_args=("scratch",))
    def stage_8_indexed(ids_gpu: torch.Tensor, cnt_gpu: torch.Tensor, scratch: torch.Tensor) -> None:
        comp_s, host_s = int(torch.cuda.current_stream().cuda_stream), int(host_stream.cuda_stream)
        miss_items[:8].copy_(ids_gpu, non_blocking=True)
        num_misses.copy_(cnt_gpu, non_blocking=True)
        for chunk in range(4):
            start = chunk * 2
            stager.stage_indexed_chunk(comp_s, host_s, gid, chunk, start, 2)
            scratch[start : start + 2].copy_(
                bufs[chunk & 1].view(torch.float32).view(2, rows, cols), non_blocking=True
            )

    @stage_8_indexed.register_fake
    def _fake_stage_8_indexed(ids_gpu: torch.Tensor, cnt_gpu: torch.Tensor, scratch: torch.Tensor) -> None:
        del ids_gpu, cnt_gpu, scratch

    def compiled_fn(
        x: torch.Tensor, ids_gpu: torch.Tensor, cnt_gpu: torch.Tensor, scratch: torch.Tensor
    ) -> torch.Tensor:
        stage_8_indexed(ids_gpu, cnt_gpu, scratch)
        return torch.einsum("bh,erh->ber", x, scratch)

    compiled = torch.compile(compiled_fn, fullgraph=True)
    gpu_ids = torch.arange(8, dtype=torch.int32, device="cuda:0")
    gpu_count = torch.tensor([8], dtype=torch.int32, device="cuda:0")
    dev_scratch = torch.empty((8, rows, cols), dtype=torch.float32, device="cuda:0")
    x_gpu = torch.randn((2, cols), dtype=torch.float32, device="cuda:0")

    _ = compiled(x_gpu, gpu_ids, gpu_count, dev_scratch)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_gpu = compiled(x_gpu, gpu_ids, gpu_count, dev_scratch)
    torch.cuda.synchronize()

    experts_gpu = experts_cpu.cuda()
    for step in range(20):
        chosen = [(step * 3 + k * 5) % num_experts for k in range(8)]
        gpu_ids.copy_(torch.tensor(chosen, dtype=torch.int32, device="cuda:0"))
        gpu_count.fill_(8)
        graph.replay()
        torch.cuda.synchronize()
        stager.check_error()
        assert torch.allclose(out_gpu, torch.einsum("bh,erh->ber", x_gpu, experts_gpu[chosen]), atol=0.0, rtol=0.0)

    # Zero-miss and back-to-back async replays inside the same captured graph.
    gpu_count.fill_(0)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    stager.check_error()

    del graph
    stager.close()
