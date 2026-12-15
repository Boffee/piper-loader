"""Unit and live GPU tests for disk-backed `RowTable` batched/async `index_select`."""

from __future__ import annotations

import gc
import struct
import sys
from pathlib import Path

import pytest
import torch
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

from piper_loader import (
    CheckpointError,
    FileSlice,
    GatherTicket,
    GpuRuntime,
    HostStore,
    RowTable,
    RowTableStats,
    QuantizedSpec,
    SafetensorsIndex,
    TicketRing,
    open_checkpoint,
    prepare_quantized_export,
)
from tests._helpers import GPU, MULTI_GPU, save_file


def _write_sharded_table(
    tmp_path: Path,
    *,
    num_shards: int,
    row_shape: tuple[int, ...],
    dtype: torch.dtype,
    seed: int = 11,
) -> tuple[torch.Tensor, list[FileSlice]]:
    """Create `num_shards` distinct `.safetensors` files with asymmetric row counts."""
    gen = torch.Generator().manual_seed(seed)
    chunks: list[torch.Tensor] = []
    slices: list[FileSlice] = []
    for s in range(num_shards):
        rows = (s % 5) + 2
        if dtype is torch.float8_e4m3fn:
            t = torch.randint(0, 120, (rows, *row_shape), dtype=torch.uint8, generator=gen).view(dtype)
        elif dtype.is_floating_point:
            t = torch.randn((rows, *row_shape), dtype=dtype, generator=gen)
        else:
            t = torch.randint(0, 255, (rows, *row_shape), dtype=dtype, generator=gen)
        ckpt = tmp_path / f"shard_{s:03d}.safetensors"
        save_file({"emb": t}, ckpt)
        idx = SafetensorsIndex.open(ckpt)
        chunks.append(t)
        slices.append(idx["emb"])
    return torch.cat(chunks, dim=0), slices


def test_row_table_single_multi_shard_strided_and_direct_modes(tmp_path: Path) -> None:
    # 40 distinct shard files (>32 handle cap) with BF16 256-byte rows (128 dims, Qwen4 PLE row size).
    ref, slices = _write_sharded_table(
        tmp_path, num_shards=40, row_shape=(128,), dtype=torch.bfloat16, seed=17
    )
    total_rows = int(ref.shape[0])

    # Single-shard and multi-shard across both direct_io=True and direct_io=False.
    for direct_io in (True, False):
        with RowTable(
            slices,
            direct_io=direct_io,
            cache_bytes=0,
        ) as table:
            assert table.shape == (total_rows, 128)
            assert table.dtype is torch.bfloat16
            assert table.ndim == 2
            assert table.row_bytes == 256
            assert table.numel() == total_rows * 128
            assert isinstance(table.stats, RowTableStats)
            assert table.stats.open_files == 40

            # Duplicate, out-of-order, cross-shard indices (both Tensor and Python list).
            idx_list = [total_rows - 1, 0, 19, 0, 77, 19, total_rows - 1, 5, 42]
            out_list = table.index_select(idx_list)
            expected = torch.index_select(ref, 0, torch.tensor(idx_list, dtype=torch.int64))
            assert torch.equal(out_list, expected)
            assert table.stats.deduped_rows == 3

            # Pre-allocated out= buffer + int32 Tensor indices + empty indices.
            dst = torch.empty((len(idx_list), 128), dtype=torch.bfloat16)
            ret = table.index_select(torch.tensor(idx_list, dtype=torch.int32), out=dst)
            assert ret is dst and torch.equal(dst, expected)

            empty = table.index_select([])
            assert empty.shape == (0, 128) and empty.dtype is torch.bfloat16

    # Single FileSlice + dim-1 TP-sharded Strided2D slices + 3-D and 1-D shapes.
    tp_left_slices = [s.narrow(1, 0, 64) for s in slices[:6]]
    tp_right_slices = [s.narrow(1, 64, 64) for s in slices[:6]]
    ref_6 = ref[: sum(s.shape[0] for s in slices[:6])]
    q = torch.tensor([0, 7, 15, 7, ref_6.shape[0] - 1], dtype=torch.int64)
    with (
        RowTable(tp_left_slices, direct_io=True) as t_left,
        RowTable(tp_right_slices, direct_io=False) as t_right,
    ):
        assert torch.equal(t_left.index_select(q), torch.index_select(ref_6[:, :64], 0, q))
        assert torch.equal(t_right.index_select(q), torch.index_select(ref_6[:, 64:], 0, q))

    # Single 3-D FP8 shard and in-place aliased 1-D int64 (`out=idx` must not UB/corrupt).
    ref_3d, slices_3d = _write_sharded_table(
        tmp_path / "fp8", num_shards=1, row_shape=(4, 32), dtype=torch.float8_e4m3fn, seed=23
    )
    with RowTable(slices_3d[0], direct_io=True) as t3:
        assert t3.shape == tuple(ref_3d.shape) and t3.dtype is torch.float8_e4m3fn and t3.ndim == 3
        got3 = t3.index_select([ref_3d.shape[0] - 1, 0, 1])
        assert torch.equal(got3.view(torch.uint8), ref_3d[[ref_3d.shape[0] - 1, 0, 1]].view(torch.uint8))

    i64_table = torch.tensor([100, 200, 300, 400, 500], dtype=torch.int64)
    i64_ckpt = tmp_path / "i64.safetensors"
    save_file({"vals": i64_table}, i64_ckpt)
    with RowTable(SafetensorsIndex.open(i64_ckpt)["vals"]) as ti64:
        aliased = torch.tensor([4, 1, 3, 1, 0], dtype=torch.int64)
        expected_i64 = i64_table[aliased.clone()]
        assert ti64.index_select(aliased, out=aliased) is aliased
        assert torch.equal(aliased, expected_i64)


def test_row_table_bounded_s3_fifo_cache_hits_and_evictions(tmp_path: Path) -> None:
    ref, slices = _write_sharded_table(
        tmp_path, num_shards=8, row_shape=(64,), dtype=torch.bfloat16, seed=31
    )
    row_bytes = 64 * 2

    # Oversized cache_bytes clamps capacity_rows to total_rows instead of allocating unused slots.
    with RowTable(slices, direct_io=False, cache_bytes=1 << 20) as clamped:
        assert clamped.stats.cache_capacity_rows == ref.shape[0]

    # Tiny budget smaller than 1 row + metadata cleanly disables caching instead of overshooting.
    with RowTable(slices, direct_io=True, cache_bytes=row_bytes) as tiny:
        assert tiny.stats.cache_capacity_rows == 0

    # Strict RAM budget (~3200 B holds ~21 128-B rows including compact flat index + queues).
    with RowTable(
        slices,
        direct_io=True,
        cache_bytes=3200,
    ) as table:
        cap = table.stats.cache_capacity_rows
        assert 16 < cap < 3200 // row_bytes
        small_cap = max(1, cap // 4)
        main_cap = cap - small_cap

        hot = list(range(main_cap - 1))
        # Warm hot rows in small_cap-sized windows so each row hits in Small and promotes to Main.
        for start in range(0, len(hot), small_cap):
            win = hot[start : start + small_cap]
            assert torch.equal(table.index_select(win), ref[win])
            assert torch.equal(table.index_select(win), ref[win])
        reads_after_promote = table.stats.disk_reads
        hits_before = table.stats.cache_hits
        assert torch.equal(table.index_select(hot), ref[hot])
        assert table.stats.disk_reads == reads_after_promote
        assert table.stats.cache_hits == hits_before + len(hot)

        # One-hit cold scan over remaining rows must not evict hot Main rows.
        cold = list(range(len(hot), ref.shape[0]))
        assert torch.equal(table.index_select(cold), ref[cold])
        assert table.stats.cache_cached_rows <= cap
        assert table.stats.cache_evictions > 0

        reads_before_hot = table.stats.disk_reads
        assert torch.equal(table.index_select(hot), ref[hot])
        assert table.stats.disk_reads == reads_before_hot

        # clear_idle() drops cached rows while keeping shard FDs open and capacity intact.
        table.clear_idle()
        assert table.stats.cache_cached_rows == 0
        assert table.stats.cache_capacity_rows == cap
        assert table.stats.open_files == 8
        reads_after_clear = table.stats.disk_reads
        assert torch.equal(table.index_select(hot[:2]), ref[hot[:2]])
        assert table.stats.disk_reads == reads_after_clear + 2
        assert table.stats.cache_cached_rows == 2


def test_row_table_validation_errors_and_file_mutation(tmp_path: Path) -> None:
    t0 = torch.randn(6, 16, dtype=torch.bfloat16)
    t_bad_dtype = torch.randn(6, 16, dtype=torch.float32)
    t_bad_shape = torch.randn(6, 8, dtype=torch.bfloat16)
    t_scalar = torch.tensor(1.0, dtype=torch.float32)
    ckpt = tmp_path / "val.safetensors"
    save_file(
        {"ok": t0, "bad_dt": t_bad_dtype, "bad_sh": t_bad_shape, "scalar": t_scalar},
        ckpt,
    )
    idx = SafetensorsIndex.open(ckpt)

    # Non-uniform 3-span Gather layout cannot collapse to Strided2D and must be rejected.
    gather_sl = FileSlice._create(
        idx["ok"]._raw.slice_gather_elems([0, 16, 48], [16, 16, 16], [3, 16]),
    )
    for bad_args, match in (
        ([], "non-empty"),
        ([idx["ok"], idx["bad_dt"]], "dtype"),
        ([idx["ok"], idx["bad_sh"]], "shape"),
        (idx["scalar"], "ndim >= 1"),
        (gather_sl, "row-contiguous"),
    ):
        with pytest.raises(ValueError, match=match):
            RowTable(bad_args)
    with pytest.raises(ValueError, match="cache_bytes"):
        RowTable(idx["ok"], cache_bytes=-1)
    with pytest.raises(ValueError, match="staging_bytes"):
        RowTable(idx["ok"], staging_bytes=0)
    with pytest.raises(TypeError, match="direct_io"):
        RowTable(idx["ok"], direct_io=1)  # type: ignore[arg-type]

    with RowTable(idx["ok"]) as table:
        with pytest.raises(ValueError, match="out of bounds"):
            table.index_select([-1])
        with pytest.raises(ValueError, match="out of bounds"):
            table.index_select([6])
        with pytest.raises(ValueError, match="1-D"):
            table.index_select(torch.zeros((2, 2), dtype=torch.int64))
        with pytest.raises(TypeError, match="integer"):
            table.index_select(torch.zeros((2,), dtype=torch.float32))
        with pytest.raises(ValueError, match="out dtype"):
            table.index_select([0, 1], out=torch.empty((2, 16), dtype=torch.float32))
        with pytest.raises(ValueError, match="out shape"):
            table.index_select([0, 1], out=torch.empty((3, 16), dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="contiguous"):
            table.index_select([0, 1], out=torch.empty((2, 32), dtype=torch.bfloat16)[:, ::2])
        with pytest.raises(ValueError, match="gradients"):
            table.index_select([0, 1], out=torch.empty((2, 16), dtype=torch.bfloat16, requires_grad=True))

        rt_fake = GpuRuntime.fake()
        with RowTable(idx["ok"], tickets=TicketRing(rt_fake)) as other:
            tk = other.index_select_async([0, 1])
            with pytest.raises(ValueError, match="does not belong"):
                table.wait(tk)
            assert torch.equal(other.wait(tk), t0[[0, 1]])

    # Closed table rejects new calls; close() is idempotent.
    assert table.stats.closed is True
    table.close()
    with pytest.raises(RuntimeError, match="closed"):
        table.index_select([0])

    # File mutation after indexing is caught on open via FileFingerprint.
    ckpt.write_bytes(b"short")
    with pytest.raises(CheckpointError):
        RowTable(idx["ok"])


def test_row_table_out_view_hygiene(tmp_path: Path) -> None:
    t0 = torch.randn(6, 16, dtype=torch.bfloat16)
    ckpt = tmp_path / "views.safetensors"
    save_file({"ok": t0}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    with RowTable(idx["ok"]) as table:
        neg_view = torch._neg_view(torch.empty((2, 16), dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="negated or conjugated"):
            table.index_select([0, 1], out=neg_view)

        # Negated indices view must resolve sign before Rust reads raw memory.
        neg_oob = torch._neg_view(torch.tensor([1, 2], dtype=torch.int64))
        with pytest.raises(ValueError, match="out of bounds"):
            table.index_select(neg_oob)
        neg_valid = torch._neg_view(torch.tensor([-3, -1], dtype=torch.int64))
        assert torch.equal(table.index_select(neg_valid), t0[[3, 1]])

        # Unaligned CPU int64 buffer view (offset=1) is cloned safely instead of failing alignment.
        raw_buf = bytearray(1 + 2 * 8)
        raw_buf[1:] = struct.pack("<2q", 4, 2)
        unaligned_idx = torch.frombuffer(raw_buf, dtype=torch.int64, count=2, offset=1)
        assert torch.equal(table.index_select(unaligned_idx), t0[[4, 2]])

        # Expanded (zero-stride) and strided 1-D index views are valid and materialize cleanly.
        expanded_idx = torch.tensor([2], dtype=torch.int64).expand(4)
        assert torch.equal(table.index_select(expanded_idx), t0[[2, 2, 2, 2]])
        strided_idx = torch.tensor([5, 0, 4, 1, 3, 2], dtype=torch.int64)[::2]
        assert torch.equal(table.index_select(strided_idx), t0[[5, 4, 3]])

        # Shrunk untyped_storage on out= or indices must be rejected before crossing FFI.
        shrunk_out = torch.empty((2, 16), dtype=torch.bfloat16)
        shrunk_out.untyped_storage().resize_(8)
        with pytest.raises(ValueError, match="storage is smaller"):
            table.index_select([0, 1], out=shrunk_out)
        shrunk_idx = torch.tensor([0, 1], dtype=torch.int64)
        shrunk_idx.untyped_storage().resize_(4)
        with pytest.raises(ValueError, match="storage is smaller"):
            table.index_select(shrunk_idx)
        shrunk_exp = torch.tensor([0], dtype=torch.int64).expand(4)
        shrunk_exp.untyped_storage().resize_(4)
        with pytest.raises(ValueError, match="storage is smaller"):
            table.index_select(shrunk_exp)

        # Malicious custom Sequence resizing `out` during __iter__ must be materialized BEFORE
        # `_prepare_out` snapshots `out.data_ptr()` (prevents re-entrant UAF).
        reentrant_out = torch.empty((2, 16), dtype=torch.bfloat16)

        class _EvilSeq(list[int]):
            def __iter__(self):
                reentrant_out.untyped_storage().resize_(0)
                return super().__iter__()

        with pytest.raises(ValueError, match="storage is smaller"):
            table.index_select(_EvilSeq([0, 1]), out=reentrant_out)

        for bad_seq in ([True], "01", b"\x00\x01", bytearray(b"\x00"), 3):
            with pytest.raises(TypeError):
                table.index_select(bad_seq)  # type: ignore[arg-type]
        with pytest.raises((ValueError, OverflowError)):
            table.index_select([1 << 80])
        assert torch.equal(table.index_select((3, 0, 3)), t0[[3, 0, 3]])
        assert torch.equal(table.index_select(range(3)), t0[:3])

        with torch.inference_mode():
            inf_out = torch.empty((2, 16), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="inference tensor"):
            table.index_select([0, 1], out=inf_out)
        with torch.inference_mode():
            assert torch.equal(table.index_select([0, 1], out=inf_out), t0[[0, 1]])


def test_row_table_async_fake_gpu_double_buffer_and_lifecycle(tmp_path: Path) -> None:
    ref, slices = _write_sharded_table(
        tmp_path, num_shards=6, row_shape=(32,), dtype=torch.float32, seed=41
    )
    rt = GpuRuntime.fake()
    host = HostStore(rt, max_pinned_bytes=1 << 20, max_pageable_bytes=0)
    ring = TicketRing(rt)

    with pytest.raises(ValueError, match="real GpuRuntime"):
        RowTable(slices, device="cuda:0", tickets=ring)

    # staging_bytes = 4 rows forces multi-chunk double-buffered H2D for 13-row batch.
    row_bytes = 32 * 4
    table = RowTable(
        slices,
        host=host,
        device="cpu",
        tickets=ring,
        direct_io=True,
        cache_bytes=8192,
        staging_bytes=4 * row_bytes,
    )
    assert table.staging_rows == 4
    # Unified double-buffered StagingPool pins only 2 regions even when cache_bytes > 0.
    assert rt.fake_stats()["registered_regions"] == 2

    # Capturing compute stream rejects index_select_async cleanly.
    rt._raw.fake_set_capturing(True)
    with pytest.raises(RuntimeError, match="capturing"):
        table.index_select_async([0, 1])
    rt._raw.fake_set_capturing(False)

    # Capturing compute stream rejects wait() without consuming the ticket.
    tk_cap = table.index_select_async([2, 3])
    rt._raw.fake_set_capturing(True)
    with pytest.raises(RuntimeError, match="capturing"):
        table.wait(tk_cap)
    rt._raw.fake_set_capturing(False)
    assert torch.equal(table.wait(tk_cap), ref[[2, 3]])

    # Multi-chunk async gather under inference_mode -> non-inference output tensor!
    h2d_before = rt.fake_stats()["h2d_calls"]
    q = torch.tensor([(i * 3) % ref.shape[0] for i in range(13)], dtype=torch.int64)
    with torch.inference_mode():
        tk = table.index_select_async(q)
    assert isinstance(tk, GatherTicket) and not tk.out.is_inference()
    out = table.wait(tk)
    assert out is tk.out and torch.equal(out, torch.index_select(ref, 0, q))
    # Idempotent second wait returns same tensor.
    assert table.wait(tk) is out
    assert rt.fake_stats()["h2d_calls"] - h2d_before == 4

    # Reusing the same destination buffer across sequential async gathers works cleanly.
    reused = torch.empty((4, 32), dtype=torch.float32)
    for start in (0, 4, 8):
        idx_step = list(range(start, start + 4))
        assert table.wait(table.index_select_async(idx_step, out=reused)) is reused
        assert torch.equal(reused, ref[idx_step])
    assert table.stats.io_ops <= table.stats.disk_reads

    # Dropping an unawaited ticket drains safely via __del__ (abandon) without UAF!
    dst_drop = torch.empty((4, 32), dtype=torch.float32)
    tk_drop = table.index_select_async([1, 2, 3, 4], out=dst_drop)
    del tk_drop
    gc.collect()
    assert torch.equal(dst_drop, ref[[1, 2, 3, 4]])

    assert not table.is_closed
    table.close()
    assert table.is_closed
    assert rt.fake_stats()["registered_regions"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        with table:
            pass


def test_row_table_clear_idle_fake_gpu(tmp_path: Path) -> None:
    ref, slices = _write_sharded_table(
        tmp_path, num_shards=4, row_shape=(32,), dtype=torch.float32, seed=44
    )
    rt = GpuRuntime.fake()
    ring = TicketRing(rt)
    table = RowTable(
        slices,
        device="cpu",
        tickets=ring,
        direct_io=True,
        cache_bytes=8192,
        staging_bytes=4 * 32 * 4,
    )
    assert rt.fake_stats()["registered_regions"] == 2
    assert torch.equal(table.wait(table.index_select_async([0, 1, 2, 3])), ref[[0, 1, 2, 3]])
    assert table.stats.cache_cached_rows > 0

    # clear_idle() drops cached rows AND unpins staging, then recovers lazily on next gather.
    table.clear_idle()
    assert table.stats.cache_cached_rows == 0
    assert rt.fake_stats()["registered_regions"] == 0
    assert not table.is_closed
    table.clear_idle()  # idempotent

    tk_after = table.index_select_async([0, 2, 5])
    assert torch.equal(table.wait(tk_after), ref[[0, 2, 5]])
    assert rt.fake_stats()["registered_regions"] == 2
    assert table.stats.cache_cached_rows == 3

    table.close()
    assert rt.fake_stats()["registered_regions"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        table.clear_idle()


def test_row_table_cpu_async_rejection_and_context_manager(tmp_path: Path) -> None:
    _, slices = _write_sharded_table(
        tmp_path, num_shards=2, row_shape=(16,), dtype=torch.float32, seed=42
    )
    with RowTable(slices, device="cpu", direct_io=False) as cpu_table:
        assert not cpu_table.is_closed
        with pytest.raises(ValueError, match="index_select_async"):
            cpu_table.index_select_async([0, 2])
    assert cpu_table.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        with cpu_table:
            pass


def test_row_table_cached_cross_chunk_dedup_and_gc_teardown(tmp_path: Path) -> None:
    ref, slices = _write_sharded_table(
        tmp_path, num_shards=6, row_shape=(32,), dtype=torch.float32, seed=43
    )
    rt = GpuRuntime.fake()
    ring = TicketRing(rt)
    row_bytes = 32 * 4

    # S3-FIFO RAM cache deduplicates repeated rows across chunks so each unique row reads once
    # from disk, and GC teardown without explicit close() cleanly unpins staging via __del__.
    gc_table = RowTable(
        slices,
        device="cpu",
        tickets=ring,
        direct_io=True,
        cache_bytes=4096,
        staging_bytes=4 * row_bytes,
    )
    assert gc_table.staging_rows == 4
    assert rt.fake_stats()["registered_regions"] == 2
    q_dup = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0]
    h2d_dup_before = rt.fake_stats()["h2d_calls"]
    got_dup = gc_table.wait(gc_table.index_select_async(q_dup))
    assert torch.equal(got_dup, ref[q_dup])
    assert rt.fake_stats()["h2d_calls"] - h2d_dup_before == 4
    assert gc_table.stats.disk_reads == 4
    del gc_table
    gc.collect()
    assert rt.fake_stats()["registered_regions"] == 0


@GPU
def test_gpu_row_table_async_overlap_chunked_and_split_graph(tmp_path: Path) -> None:
    """Verify live CUDA/ROCm async gather, multi-chunk prefill, reused dst, and split Graph A/B."""
    device = torch.device("cuda:0")
    ref_bf16, slices_bf16 = _write_sharded_table(
        tmp_path / "bf16", num_shards=16, row_shape=(128,), dtype=torch.bfloat16, seed=53
    )
    ref_fp8, slices_fp8 = _write_sharded_table(
        tmp_path / "fp8", num_shards=8, row_shape=(128,), dtype=torch.float8_e4m3fn, seed=59
    )
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=32 << 20, max_pageable_bytes=0)

    # Reject mismatched runtime/device TicketRing combinations before touching GPU FFI.
    for dev_arg, bad_ring, match in (
        (device, TicketRing(GpuRuntime.fake()), "real GpuRuntime"),
        (device, TicketRing(host.runtime, device=None), "bound to"),
        ("cpu", TicketRing(host.runtime, device=device), "FakeGpuRuntime"),
    ):
        with pytest.raises(ValueError, match=match):
            RowTable(slices_bf16, host=host, device=dev_arg, tickets=bad_ring)

    # 1. FP8 synchronous & async GPU parity (128 B rows, Qwen4 PLE FP8 size).
    with RowTable(
        slices_fp8,
        host=host,
        device=device,
        direct_io=True,
        cache_bytes=16 * 1024,
        staging_bytes=8 * 128,
    ) as t_fp8:
        assert t_fp8.staging_rows == 8
        q_fp8 = torch.tensor([0, 5, 11, 5, ref_fp8.shape[0] - 1], dtype=torch.int64)
        got_fp8 = t_fp8.index_select(q_fp8)
        assert got_fp8.device == device and got_fp8.dtype is torch.float8_e4m3fn
        assert torch.equal(
            got_fp8.cpu().view(torch.uint8),
            torch.index_select(ref_fp8, 0, q_fp8).view(torch.uint8),
        )

    # 2. BF16 overlapped prefill chunking (25 rows > staging_rows=8) + split CUDA/HIP Graph A/B!
    with RowTable(
        slices_bf16,
        host=host,
        device=device,
        direct_io=True,
        cache_bytes=32 * 1024,
        staging_bytes=8 * 256,
    ) as table:
        assert table.staging_rows == 8
        q_prefill = torch.tensor([(i * 7) % ref_bf16.shape[0] for i in range(25)], dtype=torch.int64)
        w_dummy = torch.randn((256, 256), dtype=torch.bfloat16, device=device)
        x_dummy = torch.randn((32, 256), dtype=torch.bfloat16, device=device)

        tk_pre = table.index_select_async(q_prefill)
        # Overlap independent GPU work on compute_stream while Rust gathers + H2Ds in background!
        _ = x_dummy @ w_dummy
        y_pre = table.wait(tk_pre)
        assert y_pre.device == device
        assert torch.equal(y_pre.cpu(), torch.index_select(ref_bf16, 0, q_prefill))

        # Split Graph pattern: static dst_gpu reused across steps:
        #   index_select_async -> Graph A (early layer) -> wait(ticket) -> Graph B (PLE consumer).
        static_ple = torch.zeros((16, 128), dtype=torch.bfloat16, device=device)
        static_h0 = torch.randn((16, 128), dtype=torch.bfloat16, device=device)
        static_out = torch.empty((16, 128), dtype=torch.bfloat16, device=device)
        w_l0 = torch.randn((128, 128), dtype=torch.bfloat16, device=device) * 0.05

        cap_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(cap_stream):
            h_mid = static_h0 @ w_l0
            static_out.copy_(h_mid + static_ple)
        torch.cuda.synchronize(device)

        graph_a = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_a, stream=cap_stream):
            h_mid.copy_(static_h0 @ w_l0)
        graph_b = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_b, stream=cap_stream):
            static_out.copy_(h_mid + static_ple)
        torch.cuda.synchronize(device)

        expected_mid = (static_h0 @ w_l0).cpu()
        for step in range(4):
            step_ids = [(step * 11 + k) % ref_bf16.shape[0] for k in range(16)]
            with torch.cuda.stream(cap_stream):
                tk_step = table.index_select_async(step_ids, out=static_ple)
                graph_a.replay()
                table.wait(tk_step)
                graph_b.replay()
            torch.cuda.synchronize(device)
            expected = expected_mid + ref_bf16[step_ids]
            assert torch.equal(static_out.cpu(), expected)


@GPU
def test_gpu_row_table_cpu_indices_only_and_io_ops(tmp_path: Path) -> None:
    """Live GPU strict CPU-only indices contract and coalesced `io_ops` accounting."""
    device = torch.device("cuda:0")
    ref, slices = _write_sharded_table(
        tmp_path / "cpu_idx", num_shards=4, row_shape=(128,), dtype=torch.bfloat16, seed=67
    )
    with RowTable(
        slices, device=device, direct_io=True, cache_bytes=64 * 1024, staging_bytes=8 * 256
    ) as table:
        q_gpu = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
        for fn in (table.index_select, table.index_select_async):
            with pytest.raises(ValueError, match="must be on CPU"):
                fn(q_gpu)
        out = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
        warm_ids = [0, 3, 1, 3, 2, 0, 4, 5]
        for _ in range(2):
            table.wait(table.index_select_async(warm_ids, out=out))
            torch.cuda.synchronize(device)
            assert torch.equal(out.cpu(), ref[warm_ids])
        assert table.stats.io_ops <= table.stats.disk_reads

        # Live GPU clear_idle() releases cached rows & pinned staging, then recovers cleanly.
        assert table.stats.cache_cached_rows > 0
        table.clear_idle()
        assert table.stats.cache_cached_rows == 0
        table.wait(table.index_select_async(warm_ids, out=out))
        torch.cuda.synchronize(device)
        assert torch.equal(out.cpu(), ref[warm_ids])
        assert table.stats.cache_cached_rows > 0


@GPU
def test_gpu_row_table_gc_teardown(tmp_path: Path) -> None:
    """Live CUDA GC teardown without explicit close() joins runner before destroying copy stream."""
    device = torch.device("cuda:0")
    ref_bf16, slices_bf16 = _write_sharded_table(
        tmp_path / "gc_gpu", num_shards=4, row_shape=(128,), dtype=torch.bfloat16, seed=61
    )
    gc_gpu = RowTable(
        slices_bf16,
        device=device,
        direct_io=True,
        staging_bytes=8 * 256,
    )
    tk_gc = gc_gpu.index_select_async([0, 3, 6])
    assert torch.equal(gc_gpu.wait(tk_gc).cpu(), ref_bf16[[0, 3, 6]])
    del tk_gc, gc_gpu
    gc.collect()
    torch.cuda.synchronize(device)


@MULTI_GPU
def test_multi_gpu_row_table_strict_device_scoping(tmp_path: Path) -> None:
    """Two RowTables on cuda:0 and cuda:1 stay isolated under opposite global devices."""
    ref, slices = _write_sharded_table(
        tmp_path, num_shards=6, row_shape=(64,), dtype=torch.bfloat16, seed=71
    )
    host = HostStore(GpuRuntime.auto(), max_pinned_bytes=32 << 20, max_pageable_bytes=0)

    try:
        torch.cuda.set_device(1)
        t0 = RowTable(slices, host=host, device="cuda:0", staging_bytes=8 * 128)
        torch.cuda.set_device(0)
        t1 = RowTable(slices, host=host, device="cuda:1", staging_bytes=8 * 128)

        q0 = [0, 3, 7, 11]
        q1 = [1, 4, 8, 12]
        torch.cuda.set_device(1)
        tk0 = t0.index_select_async(q0)
        y0 = t0.wait(tk0)
        assert y0.device == torch.device("cuda:0") and torch.equal(y0.cpu(), ref[q0])

        torch.cuda.set_device(0)
        tk1 = t1.index_select_async(q1)
        y1 = t1.wait(tk1)
        assert y1.device == torch.device("cuda:1") and torch.equal(y1.cpu(), ref[q1])

        # Wrong device out= rejected cleanly.
        with pytest.raises(ValueError, match="does not match"):
            t0.index_select(q0, out=torch.empty((4, 64), dtype=torch.bfloat16, device="cuda:1"))

        t0.close()
        t1.close()
    finally:
        torch.cuda.set_device(0)


def _save_quantized_shards(
    tmp_path: Path,
    weights: list[ConvRotTrellisTensor | ConvRotInt8Tensor],
    name: str = "ple",
) -> list[QuantizedSpec]:
    specs: list[QuantizedSpec] = []
    for i, w in enumerate(weights):
        flat, meta = prepare_quantized_export({name: w})
        ckpt = tmp_path / f"{name}_shard_{i}.safetensors"
        save_file(flat, ckpt, metadata=meta)
        folded = open_checkpoint(ckpt)
        sp = folded[name]
        assert isinstance(sp, QuantizedSpec)
        specs.append(sp)
    return specs


def _make_uniform_trellis(
    rows: int,
    *,
    blocks: int = 16,
    bytes_per_block: int = 8,
    seed: int = 0,
    act_scale: float | None = None,
) -> ConvRotTrellisTensor:
    gen = torch.Generator().manual_seed(seed)
    storage: dict[str, torch.Tensor] = {
        "bitstreams": torch.randint(0, 256, (rows, blocks * bytes_per_block), dtype=torch.uint8, generator=gen),
        "block_scales": torch.randint(1, 200, (rows, blocks), dtype=torch.uint8, generator=gen),
        "scale": torch.rand((rows, 1), dtype=torch.float32, generator=gen) * 0.1 + 0.01,
    }
    if act_scale is not None:
        storage["act_per_tensor_scale"] = torch.tensor(act_scale, dtype=torch.float32)
    return ConvRotTrellisTensor.from_storage(
        storage,
        {"block_size": 16, "group_size": 16, "dtype": torch.bfloat16},
    )


def _make_convrot_int8(rows: int, cols: int = 256, *, seed: int = 0) -> ConvRotInt8Tensor:
    gen = torch.Generator().manual_seed(seed)
    return ConvRotInt8Tensor.from_storage(
        {
            "qdata": torch.randint(-120, 120, (rows, cols), dtype=torch.int8, generator=gen),
            "scale": torch.rand((rows, 1), dtype=torch.float32, generator=gen) * 0.05 + 0.01,
        },
        {"group_size": 16, "dtype": torch.bfloat16},
    )


def test_row_table_quantized_trellis_and_int8_cpu_and_fake_gpu(tmp_path: Path) -> None:
    """Uniform sharded ConvRotTrellisTensor + ConvRotInt8Tensor gather via single-DMA FakeGPU & CPU."""
    tr_shards = [
        _make_uniform_trellis(5, seed=71, act_scale=0.25),
        _make_uniform_trellis(7, seed=72, act_scale=0.25),
    ]
    tr_specs = _save_quantized_shards(tmp_path / "tr", tr_shards, name="ple")
    ref_tr_deq = torch.cat([w.dequantize() for w in tr_shards], dim=0)

    # 1. CPU sharded uniform Trellis with shared act_per_tensor_scale.
    with RowTable(tr_specs, device="cpu", cache_bytes=8192) as table:
        assert table.shape == (12, 256) and table.dtype is torch.bfloat16 and table.ndim == 2
        assert table.numel() == 12 * 256
        assert table.row_bytes == 128 + 16 + 4
        assert table.stats.open_files == 2  # shared FDs deduped across all 3 fields

        q = [11, 0, 5, 0, 4, 11, 8]
        got = table.index_select(q)
        assert isinstance(got, ConvRotTrellisTensor)
        assert torch.equal(got.dequantize(), ref_tr_deq[q])

        # Empty index_select returns valid 0-row ConvRotTrellisTensor.
        empty = table.index_select([])
        assert isinstance(empty, ConvRotTrellisTensor) and empty.shape == (0, 256)

        # User-supplied separate-storage out= works cleanly on CPU.
        custom_out = _make_uniform_trellis(len(q), seed=99, act_scale=0.25)
        assert table.index_select(q, out=custom_out) is custom_out
        assert torch.equal(custom_out.dequantize(), ref_tr_deq[q])

    # 2. FakeGpuRuntime async: packed single-DMA (h2d_calls == 1) on out=None & reused out=.
    rt = GpuRuntime.fake()
    ring = TicketRing(rt)
    with RowTable(
        tr_specs,
        device="cpu",
        tickets=ring,
        cache_bytes=8192,
        staging_bytes=4 * (128 + 16 + 4) + 128,
    ) as gpu_table:
        assert gpu_table.staging_rows == 4
        h2d_before = rt.fake_stats()["h2d_calls"]
        static_q = gpu_table.wait(gpu_table.index_select_async([11, 5, 0]))
        assert isinstance(static_q, ConvRotTrellisTensor)
        assert rt.fake_stats()["h2d_calls"] - h2d_before == 1
        assert torch.equal(static_q.dequantize(), ref_tr_deq[[11, 5, 0]])

        # Reusing returned QuantizedWeight as out= still hits single-DMA fast path!
        h2d_reuse = rt.fake_stats()["h2d_calls"]
        assert gpu_table.wait(gpu_table.index_select_async([2, 7, 9], out=static_q)) is static_q
        assert rt.fake_stats()["h2d_calls"] - h2d_reuse == 1
        assert torch.equal(static_q.dequantize(), ref_tr_deq[[2, 7, 9]])

        # Multi-chunk (> staging_rows=4) & clear_idle recovery.
        big_q = [11, 0, 5, 2, 8, 10, 1]
        big_got = gpu_table.wait(gpu_table.index_select_async(big_q))
        assert torch.equal(big_got.dequantize(), ref_tr_deq[big_q])
        gpu_table.clear_idle()
        assert gpu_table.stats.cache_cached_rows == 0 and rt.fake_stats()["registered_regions"] == 0
        assert torch.equal(gpu_table.wait(gpu_table.index_select_async([0, 6])).dequantize(), ref_tr_deq[[0, 6]])

    # 3. ConvRotInt8Tensor works identically through the same format-agnostic row_slice_plan path.
    i8_shards = [_make_convrot_int8(4, seed=81), _make_convrot_int8(6, seed=82)]
    i8_specs = _save_quantized_shards(tmp_path / "i8", i8_shards, name="emb")
    ref_i8_deq = torch.cat([w.dequantize() for w in i8_shards], dim=0)
    with RowTable(i8_specs, device="cpu", cache_bytes=4096) as i8_table:
        got_i8 = i8_table.index_select([9, 3, 4, 0, 9])
        assert isinstance(got_i8, ConvRotInt8Tensor)
        assert torch.equal(got_i8.dequantize(), ref_i8_deq[[9, 3, 4, 0, 9]])


def test_row_table_quantized_validation_errors(tmp_path: Path) -> None:
    tr_ok = _save_quantized_shards(
        tmp_path / "ok", [_make_uniform_trellis(4, seed=1, act_scale=0.5)], name="ple"
    )[0]
    tr_diff_shared = _save_quantized_shards(
        tmp_path / "diff", [_make_uniform_trellis(4, seed=2, act_scale=0.75)], name="ple"
    )[0]
    i8_spec = _save_quantized_shards(tmp_path / "i8", [_make_convrot_int8(4, seed=3)], name="emb")[0]

    # Variable-row Trellis (with row_offsets) must be rejected cleanly up front.
    var_trellis = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.zeros((28 * 16,), dtype=torch.uint8),
            "block_scales": torch.ones((4, 16), dtype=torch.uint8),
            "scale": torch.ones((4, 1), dtype=torch.float32),
            "row_offsets": torch.tensor([0, 8, 12, 20, 28], dtype=torch.int32),
        },
        {"block_size": 16, "group_size": 16, "dtype": torch.bfloat16},
    )
    var_spec = _save_quantized_shards(tmp_path / "var", [var_trellis], name="var")[0]
    with pytest.raises(ValueError, match="fixed-row"):
        RowTable(var_spec)

    # Reject mixed FileSlice/QuantizedSpec, active_type transcode, mismatched shards, and bad out=.
    raw_slice = tr_ok.storage["bitstreams"]
    assert isinstance(raw_slice, FileSlice)
    with pytest.raises(ValueError, match="cannot mix"):
        RowTable([raw_slice, tr_ok])  # type: ignore[list-item]
    transcode_spec = QuantizedSpec(
        wrapper_type=tr_ok.wrapper_type,
        storage=tr_ok.storage,
        metadata=tr_ok.metadata,
        active_type=torch.Tensor,
    )
    with pytest.raises(ValueError, match="zero-copy"):
        RowTable(transcode_spec)
    with pytest.raises(ValueError, match="shared slot"):
        RowTable([tr_ok, tr_diff_shared])
    with pytest.raises(ValueError, match="does not match"):
        RowTable([tr_ok, i8_spec])

    with RowTable(tr_ok) as q_table, RowTable(raw_slice) as p_table:
        with pytest.raises(TypeError, match="ConvRotTrellisTensor"):
            q_table.index_select([0, 1], out=torch.empty((2, 256), dtype=torch.bfloat16))
        with pytest.raises(TypeError, match=r"dense torch\.Tensor"):
            p_table.index_select([0, 1], out=_make_uniform_trellis(2, act_scale=0.5))
        with pytest.raises(ValueError, match="shared slot"):
            q_table.index_select([0, 1], out=_make_uniform_trellis(2, act_scale=0.9))
        # Outer QuantizedWeight requires_grad and inference_mode guards.
        grad_out = _make_uniform_trellis(2, act_scale=0.5).detach().requires_grad_(True)
        with pytest.raises(ValueError, match="gradients"):
            q_table.index_select([0, 1], out=grad_out)
        with torch.inference_mode():
            inf_out = _make_uniform_trellis(2, act_scale=0.5)
        with pytest.raises(ValueError, match="inference tensor"):
            q_table.index_select([0, 1], out=inf_out)

        # Shared slot aliasing bytes of a writable per-row field (e.g. act_per_tensor_scale = scale[0, 0])
        # must be rejected before either CPU copy or GPU DMA can overwrite it!
        aliased_scale = torch.tensor([[0.5]], dtype=torch.float32)
        aliased_out = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": torch.zeros((1, 128), dtype=torch.uint8),
                "block_scales": torch.ones((1, 16), dtype=torch.uint8),
                "scale": aliased_scale,
                "act_per_tensor_scale": aliased_scale.view(()),
            },
            {"block_size": 16, "group_size": 16, "dtype": torch.bfloat16},
        )
        with pytest.raises(ValueError, match="overlaps writable"):
            q_table.index_select([0], out=aliased_out)

    # Shared tensor packed inside 64B alignment gap of user-supplied out= must NOT be overwritten
    # by single_dma on FakeGpuRuntime, while aliasing a writable field is rejected!
    rt = GpuRuntime.fake()
    ring = TicketRing(rt)
    with RowTable(tr_ok, device="cpu", tickets=ring) as g_table:
        with pytest.raises(ValueError, match="overlaps writable"):
            g_table.index_select_async([0], out=aliased_out)
        # 1-row offsets: bitstreams [0..128), block_scales [128..144), gap [144..192), scale [192..196).
        arena = torch.zeros((196,), dtype=torch.uint8)
        gap_act = arena[144:148].view(torch.float32).view(())
        gap_act.fill_(0.5)
        packed_with_gap = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": arena[0:128].view(1, 128),
                "block_scales": arena[128:144].view(1, 16),
                "scale": arena[192:196].view(torch.float32).view(1, 1),
                "act_per_tensor_scale": gap_act,
            },
            {"block_size": 16, "group_size": 16, "dtype": torch.bfloat16},
        )
        # Warm staging with non-zero bytes first, then gather into packed_with_gap.
        _ = g_table.index_select([0, 1])
        h2d_before = rt.fake_stats()["h2d_calls"]
        g_table.wait(g_table.index_select_async([2], out=packed_with_gap))
        # Must fall back to per-field DMAs (3 calls) rather than overwriting gap_act!
        assert rt.fake_stats()["h2d_calls"] - h2d_before == 3
        assert float(gap_act.item()) == 0.5


@GPU
def test_gpu_row_table_quantized_trellis_and_int8_split_graph(tmp_path: Path) -> None:
    """Live CUDA/ROCm sharded uniform Trellis + Int8 gather, multi-chunk prefill, and split Graph A/B."""
    device = torch.device("cuda:0")
    tr_shards = [
        _make_uniform_trellis(10, seed=91, act_scale=0.25),
        _make_uniform_trellis(14, seed=92, act_scale=0.25),
    ]
    tr_specs = _save_quantized_shards(tmp_path / "gpu_tr", tr_shards, name="ple")
    ref_tr = torch.cat([w.dequantize() for w in tr_shards], dim=0)

    i8_spec = _save_quantized_shards(tmp_path / "gpu_i8", [_make_convrot_int8(12, seed=93)], name="emb")[0]
    ref_i8 = _make_convrot_int8(12, seed=93).dequantize()

    with RowTable(i8_spec, device=device, cache_bytes=16 * 1024) as i8_table:
        got_i8 = i8_table.index_select([11, 0, 5, 11])
        assert isinstance(got_i8, ConvRotInt8Tensor) and got_i8.device == device
        assert torch.equal(got_i8.dequantize().cpu(), ref_i8[[11, 0, 5, 11]])

    with RowTable(
        tr_specs,
        device=device,
        direct_io=True,
        cache_bytes=32 * 1024,
        staging_bytes=8 * (128 + 16 + 4) + 128,
    ) as table:
        assert table.staging_rows == 8
        # Multi-chunk overlapped prefill (> staging_rows=8).
        q_pre = [(i * 5) % 24 for i in range(19)]
        got_pre = table.wait(table.index_select_async(q_pre))
        assert isinstance(got_pre, ConvRotTrellisTensor) and got_pre.device == device
        assert torch.equal(got_pre.dequantize().cpu(), ref_tr[q_pre])

        # Split CUDA Graph A/B reusing static packed ConvRotTrellisTensor as out=!
        static_q = table.index_select([0] * 6)
        static_x = torch.randn((6, 256), dtype=torch.bfloat16, device=device)
        static_w = torch.randn((256, 256), dtype=torch.bfloat16, device=device) * 0.05
        static_out = torch.empty((6, 256), dtype=torch.bfloat16, device=device)

        cap_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(cap_stream):
            h_mid = static_x @ static_w
            static_out.copy_(h_mid + static_q.dequantize())
        torch.cuda.synchronize(device)

        graph_a = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_a, stream=cap_stream):
            h_mid.copy_(static_x @ static_w)
        graph_b = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_b, stream=cap_stream):
            static_out.copy_(h_mid + static_q.dequantize())
        torch.cuda.synchronize(device)

        expected_mid = (static_x @ static_w).cpu()
        for step in range(3):
            step_ids = [(step * 7 + k) % 24 for k in range(6)]
            with torch.cuda.stream(cap_stream):
                tk = table.index_select_async(step_ids, out=static_q)
                graph_a.replay()
                table.wait(tk)
                graph_b.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(static_out.cpu(), expected_mid + ref_tr[step_ids])

        # clear_idle() + recovery on live GPU.
        table.clear_idle()
        assert table.stats.cache_cached_rows == 0
        assert torch.equal(table.index_select([23, 0]).dequantize().cpu(), ref_tr[[23, 0]])


def test_row_table_alloc_staging_materialize_gather_wait_lazy_and_meta(tmp_path: Path) -> None:
    """Verify alloc_staging (zero I/O), ticket.wait(), materialize(), gather(), lazy shared_dev, and meta."""
    ring = TicketRing(GpuRuntime.fake())

    ref_dense, dense_slices = _write_sharded_table(
        tmp_path / "dense", num_shards=4, row_shape=(8,), dtype=torch.bfloat16
    )
    with RowTable(dense_slices, direct_io=False, tickets=ring) as table:
        staging = table.alloc_staging(4)
        assert staging.shape == (4, 8) and staging.dtype == torch.bfloat16 and table.stats.disk_reads == 0
        assert table.index_select_async([11, 0, 5, 2], out=staging).wait() is staging
        assert torch.equal(staging, ref_dense[[11, 0, 5, 2]])
        assert table.materialize(staging) is staging and table.materialize(staging, out=staging) is staging
        dst = torch.empty_like(staging)
        assert table.materialize(staging, out=dst) is dst and torch.equal(dst, ref_dense[[11, 0, 5, 2]])
        assert torch.equal(table.gather([3, 9]), ref_dense[[3, 9]])
        assert table.alloc_staging(0).shape == (0, 8)
        with pytest.raises(ValueError, match="n_rows"):
            table.alloc_staging(-1)

    q_tr = _make_uniform_trellis(12, seed=105)
    q_spec = _save_quantized_shards(tmp_path / "qtr", [q_tr], name="emb")[0]
    ref_q = q_tr.dequantize()
    with RowTable(q_spec, direct_io=False, tickets=ring) as q_table:
        assert q_table.vram_bytes == 0
        q_staging = q_table.alloc_staging(3)
        assert isinstance(q_staging, ConvRotTrellisTensor) and q_staging.shape == (3, 256)
        assert q_table.stats.disk_reads == 0
        q_table.index_select_async([11, 2, 7], out=q_staging).wait()
        mat = q_table.materialize(q_staging)
        assert type(mat) is torch.Tensor and torch.equal(mat, ref_q[[11, 2, 7]])
        out_mat = torch.empty_like(mat)
        assert q_table.materialize(q_staging, out=out_mat) is out_mat
        assert torch.equal(out_mat, ref_q[[11, 2, 7]]) and torch.equal(q_table.gather([4, 1]), ref_q[[4, 1]])
        q_table.clear_idle()
        assert q_table.vram_bytes == 0

    with RowTable(dense_slices, device="meta", direct_io=False, cache_bytes=1 << 20) as meta_t:
        assert meta_t.stats.cache_capacity_rows == 0
        assert meta_t.alloc_staging(3).device.type == "meta" and meta_t.gather([0, 1]).device.type == "meta"
    with pytest.raises(ValueError, match="cache_bytes"):
        RowTable(dense_slices, device="meta", cache_bytes=-1)
    with RowTable(q_spec, device="meta", direct_io=False) as meta_q:
        assert meta_q.vram_bytes == 0
        ms = meta_q.alloc_staging(2)
        assert isinstance(ms, ConvRotTrellisTensor) and ms.device.type == "meta"
        assert meta_q.materialize(ms).device.type == "meta"
        meta_q.clear_idle()
        assert meta_q.vram_bytes == 0

    # Quantized table with non-empty shared slot (act_per_tensor_scale) reusing meta staging via out=.
    q_shared = ConvRotInt8Tensor.from_hp(
        torch.randn((8, 128), dtype=torch.bfloat16),
        group_size=64,
        act_per_tensor_scale=torch.tensor(0.25, dtype=torch.float32),
    )
    q_shared_spec = _save_quantized_shards(tmp_path / "qshared", [q_shared], name="emb")[0]
    with RowTable(q_shared_spec, device="meta", direct_io=False) as meta_qs:
        st_m = meta_qs.alloc_staging(2)
        assert meta_qs.index_select([0, 3], out=st_m) is st_m
        assert meta_qs.index_select_async([1, 2], out=st_m).wait() is st_m


def test_row_table_meta_skips_staging_and_validates_bounds(tmp_path: Path) -> None:
    """`device='meta'` never allocates pinned staging/tickets and validates `cache_bytes <= isize::MAX`."""
    _, dense_slices = _write_sharded_table(
        tmp_path / "meta_bounds", num_shards=2, row_shape=(8,), dtype=torch.bfloat16
    )
    rt = GpuRuntime.fake()
    ring = TicketRing(rt)
    host = HostStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    regs_before = rt.fake_stats()["registered_regions"]
    with RowTable(
        dense_slices,
        device="meta",
        direct_io=False,
        cache_bytes=1 << 20,
        host=host,
        tickets=ring,
    ) as meta_t:
        assert meta_t.tickets is None
        assert meta_t.stats.cache_capacity_rows == 0
        assert rt.fake_stats()["registered_regions"] == regs_before

    with pytest.raises(ValueError, match="isize::MAX"):
        RowTable(dense_slices, device="meta", cache_bytes=sys.maxsize + 1)

    if torch.cuda.is_available():
        gpu_rt = GpuRuntime.auto()
        gpu_host = HostStore(gpu_rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)
        gpu_ring = TicketRing(gpu_rt, device="cuda:0")
        with RowTable(
            dense_slices,
            device="meta",
            direct_io=False,
            cache_bytes=1 << 20,
            host=gpu_host,
            tickets=gpu_ring,
        ) as meta_gpu:
            assert meta_gpu.tickets is None
            assert meta_gpu.stats.cache_capacity_rows == 0
