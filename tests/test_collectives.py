"""Unit and live multi-GPU tests for `piper_loader.collectives.CollectiveGroup`."""

from __future__ import annotations

import gc
import sys
import threading
import weakref
from collections.abc import Callable
from contextlib import nullcontext

import pytest
import torch
from piper_kernels.collectives import (
    all_gather,
    all_reduce,
    barrier,
    collective_capabilities,
    reduce_scatter,
)
from piper_kernels.ops import Norm
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_loader import CollectiveGroup, GpuRuntime
from piper_loader._staging import pack_u64_to_i64


def _supported_gpu_indices() -> list[int]:
    if not torch.cuda.is_available():
        return []
    return [
        idx
        for idx in range(torch.cuda.device_count())
        if collective_capabilities(idx).supported and collective_capabilities(idx).default_enabled
    ]


SUPPORTED_GPUS = _supported_gpu_indices()
REQUIRES_MULTI_GPU = pytest.mark.skipif(
    len(SUPPORTED_GPUS) < 2,
    reason="requires at least 2 physical GPUs supported by piper_kernels.collectives",
)


def _stub_cuda_platform(
    monkeypatch: pytest.MonkeyPatch,
    *,
    platform: str = "linux",
    capability: tuple[int, int] = (12, 0),
) -> None:
    """Stub only public Python/PyTorch hardware probes so upstream capability checks run unmodified."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "device", lambda _device=None: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: capability)


def _run_parallel(worker: Callable[[int], None], world_size: int) -> None:
    errors: list[BaseException] = []

    def _wrapped(rank: int) -> None:
        try:
            worker(rank)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_wrapped, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


# ---------------------------------------------------------------------------
# CPU / FakeGpuRuntime unit tests (run in GPU-free CI on Linux & Windows)
# ---------------------------------------------------------------------------


def test_fake_runtime_mapped_host_buffer_and_peer_ffi() -> None:
    rt = GpuRuntime.create_fake()
    buf = rt.allocate_mapped_host(4096)
    assert buf.size_bytes == 4096
    assert buf.host_pointer % 128 == 0
    assert buf.get_device_pointer(0) == buf.host_pointer
    assert buf.get_device_pointer(1) == buf.host_pointer
    assert not buf.is_closed
    assert rt._get_fake_stats()["live_mapped_allocations"] == 1

    buf.zero()
    buf.close()
    buf.close()  # idempotent
    assert buf.is_closed
    assert rt._get_fake_stats()["live_mapped_allocations"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        buf.get_device_pointer(0)
    with pytest.raises(RuntimeError, match="closed"):
        buf.zero()

    # RAII drop without explicit close frees automatically.
    buf2 = rt.allocate_mapped_host(1024)
    assert rt._get_fake_stats()["live_mapped_allocations"] == 1
    del buf2
    gc.collect()
    assert rt._get_fake_stats()["live_mapped_allocations"] == 0
    assert rt._get_fake_stats()["mapped_frees"] == 2

    # Peer access + is_stream_complete telemetry.
    assert not rt.can_access_peer(0, 1)
    rt._raw.set_fake_peer_access(0, 1, True)
    assert rt.can_access_peer(0, 1)
    rt.enable_peer_access(0, 1)
    assert rt._get_fake_stats()["enabled_peer_pairs"] == 1
    assert rt.is_stream_complete(0) is True
    assert rt._get_fake_stats()["stream_queries"] == 1


def test_collective_group_validation_and_transport_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = GpuRuntime.create_fake()
    _stub_cuda_platform(monkeypatch, platform="linux", capability=(12, 0))

    # Input device validation.
    with pytest.raises(ValueError, match="at least 2"):
        CollectiveGroup([0], runtime=rt)
    with pytest.raises(ValueError, match="Duplicate"):
        CollectiveGroup([0, 0], runtime=rt)
    with pytest.raises(ValueError, match="CUDA/HIP"):
        CollectiveGroup(["cpu", "cpu"], runtime=rt)
    with pytest.raises(ValueError, match="explicit device indices"):
        CollectiveGroup(["cuda", "cuda:1"], runtime=rt)
    with pytest.raises(ValueError, match="transport"):
        CollectiveGroup([0, 1], transport="invalid", runtime=rt)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="world_size"):
        CollectiveGroup([0, 1, 2, 3, 4], runtime=rt)

    # Unvalidated target gate (real Windows WDDM capability report requires allow_unvalidated=True).
    _stub_cuda_platform(monkeypatch, platform="win32", capability=(12, 0))
    with pytest.raises(ValueError, match="allow_unvalidated=True"):
        CollectiveGroup([0, 1], runtime=rt)

    # Unsupported target (NVIDIA SM61 < SM75).
    _stub_cuda_platform(monkeypatch, platform="linux", capability=(6, 1))
    with pytest.raises(ValueError, match="unsupported"):
        CollectiveGroup([0, 1], allow_unvalidated=True, runtime=rt)

    # Restore supported Linux SM120 for transport selection checks under FakeTensorMode.
    _stub_cuda_platform(monkeypatch, platform="linux", capability=(12, 0))
    with FakeTensorMode():
        # Auto without P2P selects host_mapped.
        with CollectiveGroup([0, 1], transport="auto", runtime=rt) as group:
            assert group.transport == "host_mapped"
            assert group.world_size == 2
            assert len(group) == 2
            assert rt._get_fake_stats()["live_mapped_allocations"] == 4  # 2 data + 2 flag
            assert group[0].rank == 0
            assert group[1].rank == 1
        assert group.is_closed
        assert rt._get_fake_stats()["live_mapped_allocations"] == 0
        with pytest.raises(RuntimeError, match="closed"):
            _ = group[0]

        # Explicit p2p_push raises when P2P is unavailable (no silent downgrade).
        with pytest.raises(RuntimeError, match="p2p_push transport is unavailable"):
            CollectiveGroup([0, 1], transport="p2p_push", runtime=rt)

        # Auto falls back to host_mapped when can_access_peer is true but enable fails.
        rt._raw.set_fake_peer_access(0, 1, True)
        rt._raw.set_fake_peer_access(1, 0, True)
        rt._raw.set_fake_fail_enable_peer(True)
        with CollectiveGroup([0, 1], transport="auto", runtime=rt) as group:
            assert group.transport == "host_mapped"
        assert rt._get_fake_stats()["live_mapped_allocations"] == 0

        # Auto picks p2p_push once symmetric P2P enables cleanly.
        rt._raw.set_fake_fail_enable_peer(False)
        with CollectiveGroup([0, 1], transport="auto", runtime=rt) as group:
            assert group.transport == "p2p_push"
            assert rt._get_fake_stats()["enabled_peer_pairs"] == 2
            assert rt._get_fake_stats()["live_mapped_allocations"] == 0


def test_collective_group_wddm_flush_del_and_partial_init_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = GpuRuntime.create_fake()
    _stub_cuda_platform(monkeypatch, platform="linux", capability=(12, 0))

    # Unsigned 64-bit pointer packing preserves bit-63 addresses cleanly in torch.int64.
    high_ptr = (1 << 63) + 0x180
    packed = pack_u64_to_i64(high_ptr)
    assert packed < 0
    assert (packed & ((1 << 64) - 1)) == high_ptr
    t_ptr = torch.tensor([packed], dtype=torch.int64)
    assert int(t_ptr.item()) == packed

    with FakeTensorMode():
        # Invalid rank must raise IndexError even when requires_host_stream_flush is False.
        with CollectiveGroup([0, 1], transport="host_mapped", runtime=rt) as group_linux:
            assert group_linux.requires_host_stream_flush is False
            with pytest.raises(IndexError):
                group_linux.flush_stream(99)

        # Windows WDDM reports requires_host_stream_flush=True via real upstream capabilities.
        _stub_cuda_platform(monkeypatch, platform="win32", capability=(12, 0))
        with CollectiveGroup(
            [0, 1], transport="host_mapped", allow_unvalidated=True, runtime=rt
        ) as group:
            assert group.requires_host_stream_flush is True
            before = rt._get_fake_stats()["stream_queries"]
            group.flush_stream(0, stream=1234)
            assert rt._get_fake_stats()["stream_queries"] == before + 1

            # Must skip is_stream_complete during CUDA/HIP Graph capture.
            rt._raw.set_fake_capturing(True)
            group.flush_stream(0, stream=1234)
            assert rt._get_fake_stats()["stream_queries"] == before + 1
            rt._raw.set_fake_capturing(False)

        # Rust RAII DeviceSynchronizeGuard releases buffers if caller drops group without close().
        leaked = CollectiveGroup([0, 1], transport="host_mapped", allow_unvalidated=True, runtime=rt)
        assert rt._get_fake_stats()["live_mapped_allocations"] == 4
        del leaked
        gc.collect()
        assert rt._get_fake_stats()["live_mapped_allocations"] == 0

        # Public invalid timeout_nanoseconds=-1 triggers CollectiveMailbox validation failure after
        # mapped host buffers are allocated, verifying deterministic rollback with zero leaks.
        with pytest.raises(ValueError, match="timeout_ns"):
            CollectiveGroup(
                [0, 1],
                transport="host_mapped",
                timeout_nanoseconds=-1,
                allow_unvalidated=True,
                runtime=rt,
            )
        assert rt._get_fake_stats()["live_mapped_allocations"] == 0

        # Mid-allocation failure inside _allocate_mapped_host_buffers cleans up partial buffers.
        alloc_calls = 0
        orig_alloc = rt.allocate_mapped_host

        def _fail_third_alloc(size_bytes: int):
            nonlocal alloc_calls
            alloc_calls += 1
            if alloc_calls == 3:
                raise RuntimeError("injected mapped host OOM")
            return orig_alloc(size_bytes)

        monkeypatch.setattr(rt, "allocate_mapped_host", _fail_third_alloc)
        with pytest.raises(RuntimeError, match="injected mapped host OOM"):
            CollectiveGroup([0, 1], transport="host_mapped", allow_unvalidated=True, runtime=rt)
        monkeypatch.undo()
        assert rt._get_fake_stats()["live_mapped_allocations"] == 0


def test_collective_group_close_retains_buffers_on_sync_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = GpuRuntime.create_fake()
    _stub_cuda_platform(monkeypatch, platform="linux", capability=(12, 0))

    with FakeTensorMode():
        group = CollectiveGroup([0, 1], transport="host_mapped", runtime=rt)
        group_control_refs = [
            weakref.ref(t)
            for mb in group.mailboxes
            for t in (mb.state, mb.data_ptrs, mb.flag_ptrs)
        ]
        assert rt._get_fake_stats()["live_mapped_allocations"] == 4
        assert rt._get_fake_stats()["device_synchronizations"] == 2  # initial sync on 2 ranks

        # If synchronize_device fails (e.g. active graph capture), close() must raise, keep the
        # group open/retryable, and retain all mapped host buffers rather than risking GPU UAF.
        rt._raw.set_fake_fail_device_synchronize(True)
        with pytest.raises(RuntimeError, match="injected synchronize_device failure"):
            group.close()
        assert not group.is_closed
        assert rt._get_fake_stats()["live_mapped_allocations"] == 4
        assert group[0].rank == 0

        # Once synchronization succeeds, retrying close() releases both buffers and control tensors.
        rt._raw.set_fake_fail_device_synchronize(False)
        group.close()
        gc.collect()
        assert group.is_closed
        assert rt._get_fake_stats()["live_mapped_allocations"] == 0
        assert all(ref() is None for ref in group_control_refs)

        # If synchronization still fails during Rust Drop, both mapped buffers and mailbox
        # control tensors (state, data_ptrs, flag_ptrs) must stay alive without any caller strong
        # references rather than being recycled while GPU kernels may still access them.
        rt2 = GpuRuntime.create_fake()
        group2 = CollectiveGroup(
            [0, 1],
            transport="host_mapped",
            slot_bytes=256,
            num_slots=2,
            max_blocks=1,
            runtime=rt2,
        )
        control_refs = [
            weakref.ref(t)
            for mb in group2.mailboxes
            for t in (mb.state, mb.data_ptrs, mb.flag_ptrs)
        ]
        assert rt2._get_fake_stats()["live_mapped_allocations"] == 4
        rt2._raw.set_fake_fail_device_synchronize(True)
        del group2
        gc.collect()
        assert rt2._get_fake_stats()["live_mapped_allocations"] == 4
        assert all(ref() is not None for ref in control_refs)


# ---------------------------------------------------------------------------
# Live multi-GPU tests (e.g. 2x AMD Radeon RX 9070 XT / 2x NVIDIA RTX)
# ---------------------------------------------------------------------------


@REQUIRES_MULTI_GPU
@pytest.mark.parametrize("transport", ["host_mapped", "auto"])
def test_live_2gpu_all_reduce_and_fused_epilogue(transport: str) -> None:
    devs = [torch.device("cuda", SUPPORTED_GPUS[0]), torch.device("cuda", SUPPORTED_GPUS[1])]
    with (
        torch.inference_mode(),
        CollectiveGroup(devs, transport=transport, warmup=True) as group,  # type: ignore[arg-type]
    ):
        assert group.world_size == 2
        if transport == "host_mapped":
            assert group.transport == "host_mapped"
        else:
            assert group.transport in ("p2p_push", "host_mapped")

        # 1. Small decode all_reduce (non-power-of-two hidden=2304, BF16) + large multi-chunk (FP32)
        for shape, dtype, atol, rtol in [
            ((1, 2304), torch.bfloat16, 2e-2, 2e-2),
            ((1, 5120), torch.float16, 5e-3, 5e-3),
            ((512, 1024), torch.float32, 1e-4, 1e-4),
        ]:
            torch.manual_seed(42)
            xs_cpu = [torch.randn(shape, dtype=dtype) for _ in range(2)]
            expected = (xs_cpu[0].float() + xs_cpu[1].float()).to(dtype)
            xs_gpu = [xs_cpu[r].to(devs[r]) for r in range(2)]
            outs: list[torch.Tensor | None] = [None, None]
            streams = [torch.cuda.Stream(device=d) for d in devs]
            for d in devs:
                torch.cuda.synchronize(d)

            def _ar_worker(
                rank: int,
                _xs: list[torch.Tensor] = xs_gpu,
                _outs: list[torch.Tensor | None] = outs,
                _streams: list[torch.cuda.Stream] = streams,
            ) -> None:
                with torch.cuda.device(devs[rank]), torch.cuda.stream(_streams[rank]):
                    _outs[rank] = all_reduce(_xs[rank], group[rank])
                    group.flush_stream(rank)
                _streams[rank].synchronize()

            _run_parallel(_ar_worker, 2)
            for r in range(2):
                out_r = outs[r]
                assert out_r is not None
                torch.testing.assert_close(out_r.cpu(), expected, atol=atol, rtol=rtol)

        # 2. Fused all_reduce + residual + RMSNorm epilogue
        torch.manual_seed(7)
        xs_cpu = [torch.randn((2, 2048), dtype=torch.bfloat16) for _ in range(2)]
        res_cpu = torch.randn((2, 2048), dtype=torch.bfloat16)
        w_cpu = torch.randn((2048,), dtype=torch.bfloat16)
        summed = xs_cpu[0].float() + xs_cpu[1].float() + res_cpu.float()
        rms = torch.rsqrt(summed.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        expected_norm = (summed * rms * w_cpu.float()).to(torch.bfloat16)

        xs_gpu = [xs_cpu[r].to(devs[r]) for r in range(2)]
        res_gpu = [res_cpu.to(devs[r]) for r in range(2)]
        w_gpu = [w_cpu.to(devs[r]) for r in range(2)]
        fused_outs: list[torch.Tensor | None] = [None, None]
        streams = [torch.cuda.Stream(device=d) for d in devs]

        for r in range(2):
            with group.warmup_only(r):
                _ = all_reduce(
                    xs_gpu[r],
                    group[r],
                    residual=res_gpu[r],
                    norm=Norm.rms(w_gpu[r], eps=1e-6),
                )
        for d in devs:
            torch.cuda.synchronize(d)

        def _fused_worker(rank: int) -> None:
            with (
                torch.inference_mode(),
                torch.cuda.device(devs[rank]),
                torch.cuda.stream(streams[rank]),
            ):
                fused_outs[rank] = all_reduce(
                    xs_gpu[rank],
                    group[rank],
                    residual=res_gpu[rank],
                    norm=Norm.rms(w_gpu[rank], eps=1e-6),
                )
                group.flush_stream(rank)
            streams[rank].synchronize()

        _run_parallel(_fused_worker, 2)
        for r in range(2):
            out_r = fused_outs[r]
            assert out_r is not None
            torch.testing.assert_close(out_r.cpu(), expected_norm, atol=3e-2, rtol=3e-2)
        assert group.read_poisoned_ranks() == ()


@REQUIRES_MULTI_GPU
@pytest.mark.parametrize("transport", ["host_mapped", "auto"])
def test_live_2gpu_reduce_scatter_all_gather_and_barrier(transport: str) -> None:
    devs = [torch.device("cuda", SUPPORTED_GPUS[0]), torch.device("cuda", SUPPORTED_GPUS[1])]
    with (
        torch.inference_mode(),
        CollectiveGroup(devs, transport=transport, warmup=True) as group,  # type: ignore[arg-type]
    ):
        torch.manual_seed(99)
        rs_cpu = [torch.randn((8, 512), dtype=torch.bfloat16) for _ in range(2)]
        rs_sum = (rs_cpu[0].float() + rs_cpu[1].float()).to(torch.bfloat16)
        rs_gpu = [rs_cpu[r].to(devs[r]) for r in range(2)]
        rs_outs: list[torch.Tensor | None] = [None, None]
        ag_outs: list[torch.Tensor | None] = [None, None]
        streams = [torch.cuda.Stream(device=d) for d in devs]
        for d in devs:
            torch.cuda.synchronize(d)

        def _rs_ag_worker(rank: int) -> None:
            with torch.cuda.device(devs[rank]), torch.cuda.stream(streams[rank]):
                shard = reduce_scatter(rs_gpu[rank], group[rank], dim=0)
                group.flush_stream(rank)
                rs_outs[rank] = shard
                barrier(group[rank])
                group.flush_stream(rank)
                ag_outs[rank] = all_gather(shard, group[rank], dim=0)
                group.flush_stream(rank)
            streams[rank].synchronize()

        _run_parallel(_rs_ag_worker, 2)
        for r in range(2):
            shard_r = rs_outs[r]
            ag_r = ag_outs[r]
            assert shard_r is not None and ag_r is not None
            torch.testing.assert_close(shard_r.cpu(), rs_sum[r * 4 : (r + 1) * 4], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(ag_r.cpu(), rs_sum, atol=2e-2, rtol=2e-2)
        assert group.read_poisoned_ranks() == ()


@REQUIRES_MULTI_GPU
@pytest.mark.parametrize("transport", ["host_mapped", "auto"])
def test_live_2gpu_hip_or_cuda_graph_capture_and_poison_reset(transport: str) -> None:
    devs = [torch.device("cuda", SUPPORTED_GPUS[0]), torch.device("cuda", SUPPORTED_GPUS[1])]
    with (
        torch.inference_mode(),
        CollectiveGroup(devs, transport=transport, warmup=True) as group,  # type: ignore[arg-type]
    ):
        # 1. Capture a multi-op collective graph on each GPU and replay 10 times.
        in_bufs = [torch.zeros((4, 1024), dtype=torch.bfloat16, device=d) for d in devs]
        out_bufs = [torch.empty((4, 1024), dtype=torch.bfloat16, device=d) for d in devs]
        graphs = [torch.cuda.CUDAGraph() for _ in devs]
        streams = [torch.cuda.Stream(device=d) for d in devs]

        # Warmup once on capture streams (required before graph capture).
        for d in devs:
            torch.cuda.synchronize(d)

        def _warmup_stream(rank: int) -> None:
            with (
                torch.inference_mode(),
                torch.cuda.device(devs[rank]),
                torch.cuda.stream(streams[rank]),
            ):
                all_reduce(in_bufs[rank], group[rank], out=out_bufs[rank])
                barrier(group[rank])
                group.flush_stream(rank)
            streams[rank].synchronize()

        _run_parallel(_warmup_stream, 2)

        # Capture independently on each rank (capture records kernel args without launching).
        for r in range(2):
            with torch.cuda.device(devs[r]), torch.cuda.graph(graphs[r], stream=streams[r]):
                all_reduce(in_bufs[r], group[r], out=out_bufs[r])
                barrier(group[r])
                group.flush_stream(r)

        # Replay 10 times with fresh inputs every step.
        for step in range(1, 11):
            in_bufs[0].fill_(float(step))
            in_bufs[1].fill_(float(step * 2))
            for d in devs:
                torch.cuda.synchronize(d)

            def _replay(rank: int) -> None:
                with torch.cuda.device(devs[rank]), torch.cuda.stream(streams[rank]):
                    graphs[rank].replay()
                streams[rank].synchronize()

            _run_parallel(_replay, 2)
            expected = torch.full((4, 1024), float(step * 3), dtype=torch.bfloat16)
            for r in range(2):
                torch.testing.assert_close(out_bufs[r].cpu(), expected, atol=1e-2, rtol=1e-2)

        assert group.read_poisoned_ranks() == ()

        # 2. Trigger a short timeout on rank 0 only, verify poison detection, reset inside
        # torch.inference_mode(), and confirm live collective recovery on both transports.
        with torch.cuda.device(devs[0]):
            barrier(group[0], timeout_ns=1_000_000)  # 1 ms timeout with idle peer -> poisons rank 0
        assert group.read_poisoned_ranks() == (0,)

        group.reset()
        assert group.read_poisoned_ranks() == ()

        # Confirm healthy live collective after reset.
        x0 = torch.full((2, 512), 1.5, dtype=torch.bfloat16, device=devs[0])
        x1 = torch.full((2, 512), 2.5, dtype=torch.bfloat16, device=devs[1])
        xs = [x0, x1]
        recovered: list[torch.Tensor | None] = [None, None]
        for d in devs:
            torch.cuda.synchronize(d)

        def _after_reset(rank: int) -> None:
            with (
                torch.inference_mode(),
                torch.cuda.device(devs[rank]),
                torch.cuda.stream(streams[rank]),
            ):
                recovered[rank] = all_reduce(xs[rank], group[rank])
                group.flush_stream(rank)
            streams[rank].synchronize()

        _run_parallel(_after_reset, 2)
        expected_rec = torch.full((2, 512), 4.0, dtype=torch.bfloat16)
        for r in range(2):
            rec_r = recovered[r]
            assert rec_r is not None
            torch.testing.assert_close(rec_r.cpu(), expected_rec, atol=1e-2, rtol=1e-2)
        assert group.read_poisoned_ranks() == ()


def test_collective_group_validates_runtime_and_flush_stream_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject non-GpuRuntime in __init__ and bool/non-int stream in flush_stream."""
    _stub_cuda_platform(monkeypatch, platform="linux", capability=(12, 0))
    with pytest.raises(TypeError, match="GpuRuntime"):
        CollectiveGroup(["cuda:0", "cuda:1"], runtime="not_a_runtime")  # type: ignore[arg-type]

    rt = GpuRuntime.create_fake()
    with FakeTensorMode():
        group = CollectiveGroup(["cuda:0", "cuda:1"], transport="host_mapped", runtime=rt)
        try:
            with pytest.raises(TypeError, match="stream must be an int"):
                group.flush_stream(0, stream=True)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="stream must be an int"):
                group.flush_stream(0, stream="0")  # type: ignore[arg-type]
        finally:
            group.close()


def test_collective_group_rejects_capture_and_leaks_via_guard_on_init_sync_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`CollectiveGroup.__init__` rejects Graph capture and leaks host buffers via guard if init sync fails."""
    _stub_cuda_platform(monkeypatch, platform="linux", capability=(12, 0))
    rt_cap = GpuRuntime.create_fake()
    rt_cap._raw.set_fake_capturing(True)
    try:
        with FakeTensorMode(), pytest.raises(RuntimeError, match="CUDA/HIP Graph capture"):
            CollectiveGroup(["cuda:0", "cuda:1"], transport="host_mapped", runtime=rt_cap)
        assert rt_cap._get_fake_stats()["live_mapped_allocations"] == 0
    finally:
        rt_cap._raw.set_fake_capturing(False)

    # When initial device synchronization fails after allocating host_mapped buffers,
    # DeviceSynchronizeGuard owns the leak-over-UAF contract (no unsynchronized _close_host_buffers).
    rt_sync = GpuRuntime.create_fake()
    rt_sync._raw.set_fake_fail_device_synchronize(True)
    try:
        with FakeTensorMode(), pytest.raises(RuntimeError, match="synchronize_device"):
            CollectiveGroup(["cuda:0", "cuda:1"], transport="host_mapped", runtime=rt_sync)
        assert rt_sync._get_fake_stats()["live_mapped_allocations"] == 4
    finally:
        rt_sync._raw.set_fake_fail_device_synchronize(False)
