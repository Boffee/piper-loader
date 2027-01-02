"""CPU (`FakeGpuRuntime`) and live CUDA Graph tests for unified `MailboxStager` + `HostMailbox`."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable, Generator
from pathlib import Path

import pytest
import torch
from piper_kernels.cache import ExchangePlan, HostMailbox, cache_exchange_slabs_, host_mailbox_specs

from piper_loader import GpuRuntime, HostStore, _core, open_checkpoint
from piper_loader._staging import MailboxHandle, SlabLayout

from ._helpers import GPU, make_fake_host, save_file, transfer_one


# --- Deterministic CPU (FakeGpuRuntime) tests -------------------------------


@pytest.mark.parametrize("fail_mapped", [False, True])
def test_mailbox_stager_cpu_indexed_mapped_vs_bounce_and_error_latching(
    tmp_path: Path, fail_mapped: bool
) -> None:
    ckpt = tmp_path / "experts.safetensors"
    raw = torch.randn((8, 256), dtype=torch.float32)  # 1024 B/item
    save_file({"experts": raw}, ckpt)

    rt, host = make_fake_host(
        max_pinned_bytes=4 * 1024, max_pageable_bytes=4 * 1024, chunk_bytes=4 * 1024
    )
    rt._raw.set_fake_fail_register_mapped_host(fail_mapped)
    try:
        wids = [host._register(sl) for sl in open_checkpoint(ckpt)["experts"].unbind(dim=0)]
        tmp_dst = torch.empty((256,), dtype=torch.float32)
        for wid in wids[:6]:
            transfer_one(host, wid, tmp_dst, stream=0)

        stager = _core.MailboxStager(rt._raw, 2, 16, 1, [1024], 4, False, 0, host._raw)
        keep_obj = torch.zeros((4,), dtype=torch.uint8)
        weak_keep = weakref.ref(keep_obj)
        tag = stager.register_weight_slabs([wids], [1024], [keep_obj])

        # Stage 3 misses spanning Pageable (0), Pinned (5), and Cold Disk (7).
        dst = torch.zeros((3, 256), dtype=torch.float32)
        ptrs = [int(dst[i].data_ptr()) for i in range(3)]
        stager.simulate_gpu_exchange(
            tag,
            [0, 5, 7],
            [],
            (),
            [1024],
            [ptrs],
            [],
        )
        stager.validate_status()
        assert torch.equal(dst[0], raw[0])
        assert torch.equal(dst[1], raw[5])
        assert torch.equal(dst[2], raw[7])

        # OOB item ID NACKs and latches error cleanly without hanging or panicking.
        with pytest.raises(RuntimeError, match="out of bounds"):
            stager.simulate_gpu_exchange(
                tag, [99], [], (), [1024], [[int(dst[0].data_ptr())]], []
            )
        with pytest.raises(RuntimeError, match="out of bounds"):
            stager.validate_status()

        del keep_obj
        gc.collect()
        assert weak_keep() is not None
        stager.close()
        assert stager.is_closed is True
        gc.collect()
        assert weak_keep() is None
    finally:
        rt._raw.set_fake_fail_register_mapped_host(False)


def test_mailbox_stager_cpu_chunked_batch_eviction_and_leak_over_uaf(tmp_path: Path) -> None:
    ckpt_a, ckpt_b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    a0, a1, rival = (
        torch.randn((256, 256), dtype=torch.float32),
        torch.randn((512, 256), dtype=torch.float32),
        torch.randn((512, 256), dtype=torch.float32),
    )
    save_file({"w0": a0, "w1": a1}, ckpt_a)
    save_file({"rival": rival}, ckpt_b)

    rt, host = make_fake_host(
        max_pinned_bytes=768 * 1024, max_pageable_bytes=1024 * 1024, chunk_bytes=256 * 1024
    )
    idx_a, idx_b = open_checkpoint(ckpt_a), open_checkpoint(ckpt_b)
    w_a0, w_a1, w_b0 = (
        host._register(idx_a["w0"]),
        host._register(idx_a["w1"]),
        host._register(idx_b["rival"]),
    )
    dst0, dst1 = torch.empty_like(a0), torch.empty_like(a1)
    transfer_one(host, w_a0, dst0, stream=0)
    transfer_one(host, w_a1, dst1, stream=0)

    chunk_bytes = 128 * 1024
    stager: _core.MailboxStager | None = _core.MailboxStager(
        rt._raw, 2, 16, 1, [chunk_bytes], 8, False, 0, host._raw
    )
    assert stager.device_id == 0
    keep_obj = torch.zeros((16,), dtype=torch.uint8)
    weak_keep = weakref.ref(keep_obj)
    chunks = [[(w_a0, c * chunk_bytes, 0, chunk_bytes)] for c in range(2)] + [
        [(w_a1, c * chunk_bytes, 0, chunk_bytes)] for c in range(4)
    ]
    tag = stager.register_weight_slabs([chunks], [chunk_bytes], [keep_obj])
    ptrs = [int(dst0.data_ptr()) + c * chunk_bytes for c in range(2)] + [
        int(dst1.data_ptr()) + c * chunk_bytes for c in range(4)
    ]

    def run_batch(s: _core.MailboxStager) -> None:
        dst0.zero_()
        dst1.zero_()
        s.simulate_gpu_exchange(tag, [0, 1, 2, 3, 4, 5], [], (), [chunk_bytes], [ptrs], [])
        s.validate_status()
        assert torch.equal(dst0, a0) and torch.equal(dst1, a1)

    # Pinned -> Pageable (after rival eviction) -> Disk (after set_budgets(0, 0)).
    # Each multi-segment weight counts as 1 logical access across all tiers (2 weights total).
    p0 = host.stats.pinned_hits
    run_batch(stager)
    assert host.stats.pinned_hits == p0 + 2

    host._cool_entries([w_a0, w_a1])
    transfer_one(host, w_b0, torch.empty_like(rival), stream=0)
    p1, pg0, d0 = host.stats.pinned_hits, host.stats.pageable_hits, host.stats.disk_reads
    run_batch(stager)
    assert (
        host.stats.pinned_hits == p1 + 1
        and host.stats.pageable_hits == pg0 + 1
        and host.stats.disk_reads == d0
    )

    host.set_budgets(0, 0)
    host.clear_idle()
    d0 = host.stats.disk_reads
    run_batch(stager)
    assert host.stats.disk_reads == d0 + 2

    # Leak-over-UAF: failed synchronize_device intentionally leaks keep_alive EVEN AFTER
    # repeat close() calls and `PyMailboxStager` garbage collection!
    del keep_obj
    rt._raw.set_fake_fail_device_synchronize(True)
    try:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="synchronize_device"):
                stager.close()
            assert stager.is_closed is True
        stager = None
        gc.collect()
        assert weak_keep() is not None
    finally:
        rt._raw.set_fake_fail_device_synchronize(False)


def test_mailbox_handle_segmented_slab_validation_and_inference_mode() -> None:
    _, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)
    raw_small = torch.arange(10, dtype=torch.uint8)
    wid_small = host._register(raw_small)
    handle = MailboxHandle(
        host.runtime, torch.device("cpu"), store=host, max_slab_bytes=(64,), max_entries=16
    )
    try:
        dst_small = torch.zeros((10,), dtype=torch.uint8)
        with pytest.raises(ValueError, match="out of bounds"):
            handle.register_segmented_stage(((wid_small, 4, 8),), 10, 64)
        with pytest.raises(ValueError, match="segment_bytes"):
            handle.register_segmented_stage(((wid_small, 0, 10),), 10, 0)
        with pytest.raises(ValueError, match="segment_bytes"):
            handle.register_segmented_stage(((wid_small, 0, 10),), 10, 6)
        with torch.inference_mode():
            stage = handle.register_segmented_stage(((wid_small, 0, 10),), 10, 64)
            assert stage is not None
            handle.fetch_segmented_stage(stage, dst_small, keep_alive=(dst_small,))
        assert torch.equal(dst_small, raw_small)
        dst_small2 = torch.zeros((10,), dtype=torch.uint8)
        handle.fetch_segmented_stage(stage, dst_small2, keep_alive=(dst_small2,))
        assert torch.equal(dst_small2, raw_small)
    finally:
        handle.close()
        host._unregister(wid_small)


def test_compute_mailbox_max_entries_clamps_both_up_and_down() -> None:
    """`compute_mailbox_max_entries` scales small entries up to 2048 and clamps >80 KiB entries below 256."""
    from piper_loader._staging import compute_mailbox_max_entries

    assert compute_mailbox_max_entries(2048, entry_bytes=None) == 256
    assert compute_mailbox_max_entries(2048, entry_bytes=0) == 2048
    assert compute_mailbox_max_entries(2048, entry_bytes=81_920) == 256
    assert compute_mailbox_max_entries(2048, entry_bytes=81_920, num_rings=2) == 128
    assert compute_mailbox_max_entries(2048, entry_bytes=81_920, enable_evict=True) == 128
    assert compute_mailbox_max_entries(2048, entry_bytes=81_920, num_rings=2, enable_evict=True) == 64
    assert compute_mailbox_max_entries(2048, entry_bytes=81_984) == 128
    assert compute_mailbox_max_entries(2048, entry_bytes=131_072) == 128
    assert compute_mailbox_max_entries(2048, entry_bytes=262_144) == 64
    assert compute_mailbox_max_entries(2048, entry_bytes=2 << 20) == 16
    assert compute_mailbox_max_entries(100, entry_bytes=262_144) == 64
    assert compute_mailbox_max_entries(2048, entry_bytes=262_144, bounce_budget_bytes=16 << 20) == 64

    mb_evict = MailboxHandle(
        None, torch.device("meta"), max_entries=2048, max_slabs=1, max_slab_bytes=(81_920,), enable_evict=True
    )
    mb_dual = MailboxHandle(
        None, torch.device("meta"), max_entries=2048, max_slabs=1, max_slab_bytes=(81_920,), num_rings=2
    )
    mb_both = MailboxHandle(
        None, torch.device("meta"), max_entries=2048, max_slabs=1, max_slab_bytes=(81_920,),
        num_rings=2, enable_evict=True,
    )
    try:
        assert (mb_evict.max_entries, mb_dual.max_entries, mb_both.max_entries) == (128, 128, 64)
    finally:
        mb_evict.close()
        mb_dual.close()
        mb_both.close()


def test_mailbox_handle_segmented_stage_reuses_tag_and_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated segmented fetches on `MailboxHandle` reuse one registered tag and control set."""
    _, host = make_fake_host(max_pinned_bytes=256 * 1024, max_pageable_bytes=0, chunk_bytes=32 * 1024)
    raw = torch.arange(192, dtype=torch.uint8)
    wid = host._register(raw)
    handle = MailboxHandle(
        host.runtime, torch.device("cpu"), store=host, max_slab_bytes=(64,), max_entries=16
    )
    reg_calls = 0
    orig_reg = handle.register_weight_slabs

    def _spy_reg(*args: object, **kwargs: object) -> int:
        nonlocal reg_calls
        reg_calls += 1
        return orig_reg(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(handle, "register_weight_slabs", _spy_reg)
    try:
        dst = torch.zeros((192,), dtype=torch.uint8)
        for _ in range(5):
            dst.zero_()
            stage = handle.register_segmented_stage(((wid, 0, 192),), 192, 64)
            assert stage is not None
            handle.fetch_segmented_stage(stage, dst, keep_alive=(dst,))
            assert torch.equal(dst, raw)
        assert reg_calls == 1
    finally:
        handle.close()
        host._unregister(wid)


def _run_captured_blocks_and_assert_zero_growth(
    monkeypatch: pytest.MonkeyPatch,
    rt: GpuRuntime,
    shell: object,
    loader: object,
    x: torch.Tensor,
    expected: torch.Tensor,
    steps: int,
    *,
    expect_adapter_keep_alive: bool,
) -> None:
    from piper_loader import stream_blocks

    pool = loader._bound.blocks.stream_pool  # type: ignore[attr-defined]
    assert pool is not None and pool._mailbox is not None
    mb = pool._mailbox
    counts = {"reg": 0, "alloc": 0, "adapter_keep_alive": 0}
    orig_reg, orig_fetch = mb.register_weight_slabs, mb.fetch_segmented_stage
    orig_arange, orig_full = torch.arange, torch.full

    def _spy(key: str, fn: object, *args: object, **kwargs: object) -> object:
        counts[key] += 1
        return fn(*args, **kwargs)  # type: ignore[operator]

    def _spy_fetch(stage: object, slab: torch.Tensor, *, keep_alive: tuple[object, ...] = ()) -> None:
        counts["adapter_keep_alive"] += len(keep_alive)
        orig_fetch(stage, slab, keep_alive=keep_alive)

    with monkeypatch.context() as mp:
        mp.setattr(mb, "register_weight_slabs", lambda *a, **kw: _spy("reg", orig_reg, *a, **kw))
        mp.setattr(mb, "fetch_segmented_stage", _spy_fetch)
        mp.setattr(torch, "arange", lambda *a, **kw: _spy("alloc", orig_arange, *a, **kw))
        mp.setattr(torch, "full", lambda *a, **kw: _spy("alloc", orig_full, *a, **kw))
        rt._raw.set_fake_capturing(True)
        try:
            for _ in range(steps):
                h = x
                for blk in stream_blocks(shell.blocks, loader):  # type: ignore[attr-defined,arg-type]
                    h = blk(h)
                torch.testing.assert_close(h, expected, atol=1e-5, rtol=1e-5)
        finally:
            rt._raw.set_fake_capturing(False)
    assert counts["reg"] == 0 and counts["alloc"] == 0
    assert (counts["adapter_keep_alive"] > 0) is expect_adapter_keep_alive


def test_model_loader_captured_blocks_and_adapters_zero_tag_growth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offloaded blocks + LoRA pre-register segmented stages at load()/set_adapters() with 0 capture growth."""
    from torch import nn

    from piper_loader import Adapter, ModelLoader

    torch.manual_seed(909)
    dim = 32
    rt, host = make_fake_host(max_pinned_bytes=256 * 1024, max_pageable_bytes=0, chunk_bytes=32 * 1024)
    ref = nn.Module()
    ref.blocks = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(3)])
    base_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    lora_a, lora_b = torch.randn(4, dim) * 0.1, torch.randn(dim, 4) * 0.1
    ad = Adapter({"blocks.1.lora_A.weight": lora_a, "blocks.1.lora_B.weight": lora_b})

    with torch.device("meta"):
        shell = nn.Module()
        shell.blocks = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(3)])
    loader = ModelLoader(
        shell, base_sd, store=host, device="cpu", offload_blocks=(shell.blocks,), num_block_buffers=2
    )
    x = torch.randn(4, dim)
    w1_lora = ref.blocks[1].weight + 0.5 * (lora_b @ lora_a)
    expected_lora = ref.blocks[2](torch.nn.functional.linear(ref.blocks[0](x), w1_lora))
    expected_base = ref.blocks[2](ref.blocks[1](ref.blocks[0](x)))
    try:
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        loader.set_adapters([ad], [0.5])
        _run_captured_blocks_and_assert_zero_growth(
            monkeypatch, rt, shell, loader, x, expected_lora, steps=5, expect_adapter_keep_alive=True
        )
        loader.set_adapters([], [])
        _run_captured_blocks_and_assert_zero_growth(
            monkeypatch, rt, shell, loader, x, expected_base, steps=3, expect_adapter_keep_alive=False
        )
    finally:
        loader.close()


def test_register_weight_slabs_python_input_edge_cases() -> None:
    rt, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)
    wid = host._register(torch.full((16,), 0x5A, dtype=torch.uint8))
    stager = _core.MailboxStager(rt._raw, 2, 16, 1, [64], 4, False, 0, host._raw)
    try:
        # Empty slab (`[[]]`) registers cleanly (0 entries); all-empty span segment (`[[[]]]`)
        # stages a zero-filled slot.
        empty_tag = stager.register_weight_slabs([[]], [64])
        assert empty_tag > 0
        zero_span_tag = stager.register_weight_slabs([[[]]], [64])
        dst = torch.full((64,), 0xCC, dtype=torch.uint8)
        stager.simulate_gpu_exchange(zero_span_tag, [0], [], (), [64], [[int(dst.data_ptr())]], [])
        assert torch.equal(dst, torch.zeros((64,), dtype=torch.uint8))

        # Length mismatch raises ValueError; malformed PyWeightSlab shapes raise TypeError.
        with pytest.raises(ValueError, match="slab_slot_bytes"):
            stager.register_weight_slabs([[wid]], [64, 64])
        for bad_slabs in (
            [[(wid, 0, 0, 16)]],  # missing outer item list for Spans
            [[-1]],  # negative entry_id
            [[wid, [(wid, 0, 0, 16)]]],  # mixed Entries + Spans
        ):
            with pytest.raises(TypeError):
                stager.register_weight_slabs(bad_slabs, [64])  # type: ignore[arg-type]
    finally:
        stager.close()
        host._unregister(wid)


def test_mailbox_stager_cpu_row_table_and_exclusive_state(tmp_path: Path) -> None:
    ckpt = tmp_path / "table_stage.safetensors"
    f0 = torch.arange(32 * 16, dtype=torch.int16).reshape(32, 16)  # 32 B/row
    f1 = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)  # 16 B/row
    save_file({"f0": f0, "f1": f1}, ckpt)
    idx = open_checkpoint(ckpt)

    rt, _ = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=64 * 1024)
    pool = _core.RowStore([[idx["f0"]._raw, idx["f1"]._raw]], direct_io=False, max_cache_bytes=4096)
    stager = _core.MailboxStager(rt._raw, 2, 16, 2, [64, 64], 8, True, 0)
    row_tag = stager.register_row_table(pool, [0], [32, 16], [pool])

    ids = [31, 0, 7, 15, 7]
    dst0 = torch.zeros((5, 16), dtype=torch.int16)
    dst1 = torch.zeros((5, 4), dtype=torch.float32)
    stager.simulate_gpu_exchange(
        row_tag,
        ids,
        [],
        (),
        [32, 16],
        [[int(dst0[i].data_ptr()) for i in range(5)], [int(dst1[i].data_ptr()) for i in range(5)]],
        [],
    )
    q = torch.tensor(ids, dtype=torch.int64)
    assert torch.equal(dst0, f0[q]) and torch.equal(dst1, f1[q])

    # ExclusiveState: evict 2 entries, fetch with promoted_flags[0]==1 (deletes item 1, retains item 2).
    state_map = _core.HostStateMap(rt._raw, 8, 64)
    st_tag = stager.register_exclusive_state(state_map, [state_map])
    e1 = torch.full((64,), 11, dtype=torch.uint8)
    e2 = torch.full((64,), 22, dtype=torch.uint8)
    stager.simulate_gpu_exchange(
        st_tag,
        [],
        [1, 2],
        (),
        [64],
        [],
        [[int(e1.data_ptr()), int(e2.data_ptr())]],
    )
    assert state_map.ram_bytes == 128 and state_map.num_entries == 2

    out1 = torch.zeros((64,), dtype=torch.uint8)
    out2 = torch.zeros((64,), dtype=torch.uint8)
    # flag 0 set -> item 1 promoted (deleted from HostStateMap); flag 1 clear -> item 2 scratch (retained!).
    stager.simulate_gpu_exchange(
        st_tag,
        [1, 2],
        [],
        [1, 0],
        [64],
        [[int(out1.data_ptr()), int(out2.data_ptr())]],
        [],
    )
    assert torch.equal(out1, e1) and torch.equal(out2, e2)
    assert state_map.ram_bytes == 64 and state_map.num_entries == 1
    assert state_map.live_ids() == [2]

    # OOB row id latches cleanly on RowTable.
    with pytest.raises(RuntimeError, match="out of bounds"):
        stager.simulate_gpu_exchange(
            row_tag, [99], [], (), [32, 16], [[int(dst0[0].data_ptr())], [int(dst1[0].data_ptr())]], []
        )
    stager.close()
    pool.close()
    state_map.clear()
    assert state_map.num_entries == 0 and state_map.ram_bytes == 0


def test_mailbox_stager_cpu_row_table_multi_table_batch(tmp_path: Path) -> None:
    ckpt = tmp_path / "table_batch.safetensors"
    f0 = torch.arange(32 * 16, dtype=torch.int16).reshape(32, 16)  # 32 B/row (non-64B multi-field)
    f1 = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)  # 16 B/row
    save_file({"f0": f0, "f1": f1}, ckpt)
    idx = open_checkpoint(ckpt)

    rt, _ = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=64 * 1024)
    pool = _core.RowStore(
        [[idx["f0"]._raw, idx["f1"]._raw], [idx["f0"]._raw, idx["f1"]._raw]],
        direct_io=False,
        max_cache_bytes=4096,
    )
    stager = _core.MailboxStager(rt._raw, 2, 16, 2, [64, 64], 8, False, 0)
    batch_tag = stager.register_row_table(pool, [0, 1], [32, 16], [pool])

    bdst0 = torch.zeros((4, 16), dtype=torch.int16)
    bdst1 = torch.zeros((4, 4), dtype=torch.float32)
    ptrs = [[int(bdst0[i].data_ptr()) for i in range(4)], [int(bdst1[i].data_ptr()) for i in range(4)]]
    stager.simulate_gpu_exchange(batch_tag, [3, 19, 3, 19], [], (), [32, 16], ptrs, [])
    bq = torch.tensor([3, 19], dtype=torch.int64)
    assert torch.equal(bdst0[:2], f0[bq]) and torch.equal(bdst0[2:], f0[bq])
    assert torch.equal(bdst1[:2], f1[bq]) and torch.equal(bdst1[2:], f1[bq])

    # Registration rejects empty table_ids and table_ids exceeding max_bounce_entries.
    with pytest.raises(ValueError, match="table_ids length"):
        stager.register_row_table(pool, [], [32, 16], [pool])
    with pytest.raises(ValueError, match="table_ids length"):
        stager.register_row_table(pool, [0] * 9, [32, 16], [pool])

    # All-negative batch skips cleanly; mismatched per-table IDs latch error.
    bdst0.zero_()
    stager.simulate_gpu_exchange(batch_tag, [-1, -1, -1, -1], [], (), [32, 16], ptrs, [])
    assert torch.equal(bdst0, torch.zeros_like(bdst0))
    with pytest.raises(RuntimeError, match="repeat identical row IDs"):
        stager.simulate_gpu_exchange(batch_tag, [3, 19, 3, 20], [], (), [32, 16], ptrs, [])
    stager.close()
    pool.close()


# --- Live CUDA / ROCm Hardware Graph Tests ----------------------------------


def _ptr_i64(ptr_u64: int) -> int:
    return ptr_u64 - (1 << 64) if ptr_u64 >= (1 << 63) else ptr_u64


def _replay_and_check(
    graph: torch.cuda.CUDAGraph,
    stager: _core.MailboxStager,
    out_gpu: torch.Tensor,
    expected: torch.Tensor,
    count: int = 3,
) -> None:
    out_gpu.zero_()
    for _ in range(count):
        graph.replay()
    torch.cuda.synchronize()
    stager.validate_status()
    assert torch.equal(out_gpu, expected)


def _capture_3layer_mailbox_graph(
    stager: _core.MailboxStager,
    mb: HostMailbox,
    tags: list[int],
    slots: list[torch.Tensor],
    chunk_bytes: int,
    x_gpu: torch.Tensor,
    h_gpu: torch.Tensor,
    out_gpu: torch.Tensor,
    fetch_ids: torch.Tensor,
    num_ops: torch.Tensor,
) -> torch.cuda.CUDAGraph:
    def run_step() -> None:
        plan = ExchangePlan(num_ops=num_ops, fetch_items=fetch_ids)
        for layer_i, (slot_i, inp, dst) in enumerate(((0, x_gpu, out_gpu), (1, out_gpu, h_gpu), (0, h_gpu, out_gpu))):
            cache_exchange_slabs_(
                (slots[slot_i].view(torch.uint8).reshape(4, chunk_bytes),),
                mb,
                plan=plan,
                tag=tags[layer_i],
            )
            torch.mm(inp, slots[slot_i].T, out=dst)

    run_step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_step()
    torch.cuda.synchronize()
    return graph


@GPU
def test_live_gpu_chunked_batch_cuda_graph_survives_pinned_pageable_nvme_eviction(tmp_path: Path) -> None:
    """Capture ONE 3-layer HostMailbox CUDA Graph and replay across Pinned -> Pageable -> Direct NVMe."""
    rt = GpuRuntime.create_auto()
    device = torch.device("cuda:0")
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
        chunk_bytes=3 * 1024 * 1024,
        direct_io=True,
    )
    idx_a, idx_b = open_checkpoint(ckpt_a), open_checkpoint(ckpt_b)
    wids = [host._register(idx_a[f"w{i}"]) for i in range(3)]
    wid_rival = host._register(idx_b["rival"])

    slots = [torch.empty((512, 512), dtype=torch.float32, device=device) for _ in range(2)]
    x_gpu = torch.randn((8, 512), dtype=torch.float32, device=device)
    h_gpu, out_gpu = torch.empty_like(x_gpu), torch.empty_like(x_gpu)
    expected = ((x_gpu @ layers_cpu[0].cuda().T) @ layers_cpu[1].cuda().T) @ layers_cpu[2].cuda().T

    cur_s = int(torch.cuda.current_stream().cuda_stream)
    for wid in wids:
        host._synchronize_ticket(transfer_one(host, wid, slots[0], stream=cur_s), device="cuda:0")

    chunk_bytes = 256 * 1024  # 4 chunks per 1 MiB layer
    specs = host_mailbox_specs(num_slots=2, max_items=16, max_slabs=1)
    stager = _core.MailboxStager(rt._raw, 2, 16, 1, [chunk_bytes], 4, False, 0, host._raw)
    ring_ptr = torch.tensor([_ptr_i64(stager.ring_device_pointer)], dtype=torch.int64, device=device)
    mb = HostMailbox(device=device, ring_ptr=ring_ptr, specs=specs)
    fetch_ids = torch.arange(4, dtype=torch.int32, device=device)
    num_ops = torch.tensor([4], dtype=torch.int32, device=device)
    tags = [
        stager.register_weight_slabs(
            [[[(wid, c * chunk_bytes, 0, chunk_bytes)] for c in range(4)]],
            [chunk_bytes],
            [ring_ptr, mb.state, mb.scratch_ptrs, fetch_ids, num_ops, *slots],
        )
        for wid in wids
    ]

    graph = _capture_3layer_mailbox_graph(
        stager, mb, tags, slots, chunk_bytes, x_gpu, h_gpu, out_gpu, fetch_ids, num_ops
    )

    # Tier 1: Pinned RAM (zero-copy mapped UVA!).
    p0 = host.stats.pinned_hits
    _replay_and_check(graph, stager, out_gpu, expected, count=3)
    assert host.stats.pinned_hits > p0

    # Tier 2: Cool Model A and load rival -> demotes Model A to Pageable RAM (ZERO graph recapture!).
    host._cool_entries(wids)
    rival_gpu = torch.empty((1536, 512), dtype=torch.float32, device=device)
    host._synchronize_ticket(transfer_one(host, wid_rival, rival_gpu, stream=cur_s), device="cuda:0")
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
def test_live_gpu_indexed_mailbox_graph_and_torch_compile(tmp_path: Path) -> None:
    """Verify WeightSlabs over HostMailbox inside CUDA Graph + torch.compile(fullgraph=True)."""
    rt = GpuRuntime.create_auto()
    device = torch.device("cuda:0")
    ckpt = tmp_path / "moe_experts.safetensors"
    num_experts, rows, cols = 16, 64, 128  # 32 KiB/expert in float32
    expert_bytes = rows * cols * 4
    torch.manual_seed(7)
    experts_cpu = torch.randn((num_experts, rows, cols), dtype=torch.float32)
    save_file({"experts": experts_cpu}, ckpt)

    host = HostStore(rt, max_pinned_bytes=0, max_pageable_bytes=0, direct_io=True)
    wids = [host._register(sl) for sl in open_checkpoint(ckpt)["experts"].unbind(dim=0)]
    specs = host_mailbox_specs(num_slots=2, max_items=16, max_slabs=1)
    stager = _core.MailboxStager(rt._raw, 2, 16, 1, [expert_bytes], 8, False, 0, host._raw)
    ring_ptr = torch.tensor([_ptr_i64(stager.ring_device_pointer)], dtype=torch.int64, device=device)
    mb = HostMailbox(device=device, ring_ptr=ring_ptr, specs=specs)
    tag = stager.register_weight_slabs([wids], [expert_bytes], [ring_ptr, mb.state, mb.scratch_ptrs])

    def compiled_fn(
        x: torch.Tensor, ids_gpu: torch.Tensor, cnt_gpu: torch.Tensor, scratch: torch.Tensor
    ) -> torch.Tensor:
        cache_exchange_slabs_(
            (scratch.view(torch.uint8).reshape(8, expert_bytes),),
            mb,
            plan=ExchangePlan(num_ops=cnt_gpu, fetch_items=ids_gpu),
            tag=tag,
        )
        return torch.einsum("bh,erh->ber", x, scratch)

    compiled = torch.compile(compiled_fn, fullgraph=True)
    gpu_ids = torch.arange(8, dtype=torch.int32, device=device)
    gpu_count = torch.tensor([8], dtype=torch.int32, device=device)
    dev_scratch = torch.empty((8, rows, cols), dtype=torch.float32, device=device)
    x_gpu = torch.randn((2, cols), dtype=torch.float32, device=device)

    _ = compiled(x_gpu, gpu_ids, gpu_count, dev_scratch)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_gpu = compiled(x_gpu, gpu_ids, gpu_count, dev_scratch)
    torch.cuda.synchronize()

    experts_gpu = experts_cpu.cuda()
    for step in range(20):
        chosen = [(step * 3 + k * 5) % num_experts for k in range(8)]
        gpu_ids.copy_(torch.tensor(chosen, dtype=torch.int32, device=device))
        gpu_count.fill_(8)
        graph.replay()
        torch.cuda.synchronize()
        stager.validate_status()
        assert torch.allclose(out_gpu, torch.einsum("bh,erh->ber", x_gpu, experts_gpu[chosen]), atol=0.0, rtol=0.0)

    # Zero-miss GPU short-circuit (0 host wakeups!) and back-to-back async replays inside the same graph.
    gpu_count.fill_(0)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    stager.validate_status()

    del graph
    stager.close()


def test_mailbox_handle_dual_ring_async_ping_pong_and_close_leak_guard() -> None:
    rt, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)
    guard = host._create_guard(torch.device("cpu"))
    raw0 = torch.arange(64, dtype=torch.uint8)
    raw1 = (torch.arange(64, dtype=torch.uint8) + 77) % 251
    wid0, wid1 = host._register(raw0), host._register(raw1)
    guard.track_entries([wid0, wid1])
    handle = MailboxHandle(
        host.runtime,
        torch.device("cpu"),
        store=host,
        max_entries=16,
        max_slabs=1,
        max_slab_bytes=(64,),
        guard=guard,
        num_rings=2,
    )
    try:
        assert handle.num_rings == 2 and handle.num_free_rings == 2 and handle.can_pipeline and not handle.has_pending
        tag = handle.register_weight_slabs([[wid0, wid1]], [64], (guard,))
        dst0 = torch.zeros((1, 64), dtype=torch.uint8)
        dst1 = torch.zeros((1, 64), dtype=torch.uint8)
        ids0 = torch.tensor([0], dtype=torch.int32)
        ids1 = torch.tensor([1], dtype=torch.int32)

        # Ring-opaque submit: MailboxHandle auto-assigns both rings, rejects a 3rd concurrent submit,
        # and drains its internal FIFO queue while freeing rings cleanly.
        handle.fetch_slabs((dst0,), ids0, 1, tag, is_async=True)
        assert handle.has_pending and handle.num_free_rings == 1
        handle.fetch_slabs((dst1,), ids1, 1, tag, is_async=True)
        assert handle.has_pending and handle.num_free_rings == 0
        with pytest.raises(RuntimeError, match="already has a pending"):
            handle.fetch_slabs((dst0,), ids0, 1, tag, is_async=True)
        assert torch.equal(dst0[0], torch.zeros_like(raw0))
        assert handle.finish_next() and handle.num_free_rings == 1
        handle.drain_pending()
        assert not handle.has_pending and handle.num_free_rings == 2 and not handle.finish_next()
        assert torch.equal(dst0[0], raw0) and torch.equal(dst1[0], raw1)

        # MailboxHandle.drain_pending() executes every remaining completion and preserves first_error.
        drain_events: list[str] = []

        def _fail(name: str) -> None:
            drain_events.append(name)
            raise RuntimeError(f"{name} boom")

        handle._in_flight.append((handle._rings[0], lambda: _fail("first")))
        handle._in_flight.append((handle._rings[1], lambda: _fail("second")))
        with pytest.raises(RuntimeError, match="first boom"):
            handle.drain_pending()
        assert drain_events == ["first", "second"] and not handle.has_pending and handle.num_free_rings == 0
        drain_events.clear()
        handle._in_flight.append((handle._rings[0], lambda: _fail("suppressed")))
        handle.drain_pending(exception_active=True)
        assert drain_events == ["suppressed"] and not handle.has_pending and handle.num_free_rings == 0

        # Tier-1 leak-over-UAF: device sync failure during close() poisons EntryGuard across rings
        # so guard.unregister_all() becomes a no-op instead of deadlocking/failing on leased wid.
        rt._raw.set_fake_fail_device_synchronize(True)
        with pytest.raises(RuntimeError, match="synchronize_device"):
            handle.close()
        assert not handle.is_open
        guard.unregister_all()
    finally:
        rt._raw.set_fake_fail_device_synchronize(False)
        if handle.is_open:
            handle.close()


def test_mailbox_handle_drain_drains_all_rings_on_error() -> None:
    _, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)
    handle = MailboxHandle(
        host.runtime, torch.device("cpu"), store=host,
        max_entries=16, max_slabs=1, max_slab_bytes=(64,), num_rings=2,
    )
    drain_calls: list[int] = []
    orig_stagers = [ring.stager for ring in handle._rings]

    class _DrainProbe:
        def __init__(self, idx: int, fail: bool) -> None:
            self._idx = idx
            self._fail = fail

        def drain(self) -> None:
            drain_calls.append(self._idx)
            if self._fail:
                raise RuntimeError(f"ring{self._idx} drain boom")

    try:
        for idx, ring in enumerate(handle._rings):
            ring.stager = _DrainProbe(idx, fail=(idx == 0))  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="ring0 drain boom"):
            handle.drain()
        assert drain_calls == [0, 1]
    finally:
        for ring, orig in zip(handle._rings, orig_stagers, strict=True):
            ring.stager = orig
        handle.close()


@GPU
def test_live_gpu_mailbox_fault_trailer_surfaces_ack_timeout_and_protocol_fault() -> None:
    """Verify real GPU HostMailbox faults in ring[off_fault] surface via validate_status() and drain()."""
    rt = GpuRuntime.create_auto()
    device = torch.device("cuda:0")
    entry_bytes = 4096
    specs = host_mailbox_specs(num_slots=2, max_items=16, max_slabs=1)
    assert specs.off_fault == 1408 and specs.ring_bytes == 1472 and specs.state_shape == (3,)

    host = HostStore(rt, max_pinned_bytes=64 * 1024, max_pageable_bytes=0, direct_io=False)
    wid = host._register(torch.full((entry_bytes,), 0x5A, dtype=torch.uint8))

    # 1. Real GPU `ack_timeout` (code=1) via 1 ns timeout: surfaces immediately on drain() and validate_status().
    stager_timeout = _core.MailboxStager(rt._raw, 2, 16, 1, [entry_bytes], 4, False, 0, host._raw)
    try:
        ring_ptr = torch.tensor([_ptr_i64(stager_timeout.ring_device_pointer)], dtype=torch.int64, device=device)
        mb = HostMailbox(device=device, ring_ptr=ring_ptr, specs=specs, timeout_ns=1)
        assert mb.state.shape == (3,)
        tag = stager_timeout.register_weight_slabs([[wid]], [entry_bytes], [ring_ptr, mb.state, mb.scratch_ptrs])
        dst = torch.empty((1, entry_bytes), dtype=torch.uint8, device=device)
        ids = torch.zeros((1,), dtype=torch.int32, device=device)
        num_ops = torch.ones((1,), dtype=torch.int32, device=device)
        cache_exchange_slabs_((dst,), mb, plan=ExchangePlan(num_ops=num_ops, fetch_items=ids), tag=tag)
        with pytest.raises(RuntimeError, match="ack_timeout"):
            stager_timeout.drain()
        with pytest.raises(RuntimeError, match="ack_timeout"):
            stager_timeout.validate_status()
    finally:
        stager_timeout.close()

    # 2. Real GPU `active_in_flight` (code=4): submitting a 2nd non-blocking exchange before completing the 1st.
    stager_proto = _core.MailboxStager(rt._raw, 2, 16, 1, [entry_bytes], 4, False, 0, host._raw)
    try:
        ring_ptr = torch.tensor([_ptr_i64(stager_proto.ring_device_pointer)], dtype=torch.int64, device=device)
        mb = HostMailbox(device=device, ring_ptr=ring_ptr, specs=specs)
        tag = stager_proto.register_weight_slabs([[wid]], [entry_bytes], [ring_ptr, mb.state, mb.scratch_ptrs])
        dst = torch.empty((1, entry_bytes), dtype=torch.uint8, device=device)
        ids = torch.zeros((1,), dtype=torch.int32, device=device)
        num_ops = torch.ones((1,), dtype=torch.int32, device=device)
        plan = ExchangePlan(num_ops=num_ops, fetch_items=ids)
        pending1 = cache_exchange_slabs_((dst,), mb, plan=plan, tag=tag, non_blocking=True)
        pending2 = cache_exchange_slabs_((dst,), mb, plan=plan, tag=tag, non_blocking=True)
        assert pending1 is not None and pending2 is not None
        pending1.complete_()
        pending2.complete_()
        with pytest.raises(RuntimeError, match="active_in_flight"):
            stager_proto.drain()
        with pytest.raises(RuntimeError, match="active_in_flight"):
            stager_proto.validate_status()
    finally:
        stager_proto.close()


def test_staging_raw_pointer_destination_validation_negative_cases() -> None:
    """Tier-1 raw-pointer staging boundaries reject expanded, strided, grad, wrong-device/dtype, and undersized dsts."""
    from piper_loader._staging import transfer_tensors

    _, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)
    raw = torch.arange(192, dtype=torch.uint8)
    wid = host._register(raw)
    handle = MailboxHandle(
        host.runtime, torch.device("cpu"), store=host, max_entries=16, max_slabs=1, max_slab_bytes=(64,), num_rings=2
    )
    try:
        # 1. transfer_tensors on FakeGpuRuntime.
        expanded = torch.zeros((1,), dtype=torch.uint8).expand(192)
        strided = torch.zeros((16, 12), dtype=torch.uint8).t()
        grad_buf = torch.zeros((48,), dtype=torch.float32, requires_grad=True)
        wrong_dev = torch.empty((192,), dtype=torch.uint8, device="meta")
        undersized = torch.zeros((64,), dtype=torch.uint8)
        for bad_buf, match in (
            (expanded, "contiguous"),
            (strided, "contiguous"),
            (grad_buf, "gradients"),
            (wrong_dev, "must live on"),
            (undersized, "does not match destination buffer size"),
        ):
            with pytest.raises(ValueError, match=match):
                transfer_tensors(host, (wid,), (bad_buf,), device=torch.device("cpu"), stream=0)
        good_buf = torch.zeros((192,), dtype=torch.uint8)
        with pytest.raises(ValueError, match="pointer does not match"):
            transfer_tensors(
                host,
                (wid,),
                (good_buf,),
                device=torch.device("cpu"),
                stream=0,
                pointers=(int(good_buf.data_ptr()) + 4,),
            )
        transfer_tensors(host, (wid,), (good_buf,), device=torch.device("cpu"), stream=0)
        assert torch.equal(good_buf, raw)

        # 2. fetch_slabs validation (applies uniformly to both live GPU and CPU-fake rings).
        raw64 = torch.arange(64, dtype=torch.uint8)
        wid64 = host._register(raw64)
        tag = handle.register_weight_slabs([[wid64]], [64])
        ids1 = torch.tensor([0], dtype=torch.int32)
        ids2 = torch.tensor([0, 0], dtype=torch.int32)
        for bad_slab, num_ent, ids_t, match in (
            (torch.zeros((1, 1), dtype=torch.uint8).expand(1, 64), 1, ids1, "contiguous"),
            (torch.zeros((64, 2), dtype=torch.uint8).t(), 2, ids2, "contiguous"),
            (torch.zeros((1, 16), dtype=torch.float32), 1, ids1, "torch.uint8"),
            (torch.zeros((64,), dtype=torch.uint8), 1, ids1, "2-D"),
            (torch.zeros((1, 64), dtype=torch.uint8), 2, ids2, "exceeds destination slab rows"),
            (torch.zeros((2, 64), dtype=torch.uint8), 2, ids1, "ids_int32 length"),
            (torch.zeros((1, 64), dtype=torch.uint8), 1, torch.tensor([0], dtype=torch.int64), "torch.int32"),
            (torch.empty((1, 64), dtype=torch.uint8, device="meta"), 1, ids1, "must live on"),
        ):
            with pytest.raises(ValueError, match=match):
                handle.fetch_slabs((bad_slab,), ids_t, num_ent, tag)

        # 3. fetch_segmented_stage validation.
        stage = handle.register_segmented_stage(((wid, 0, 192),), 192, 64)
        assert stage is not None
        for bad_seg, match in (
            (torch.zeros((1,), dtype=torch.uint8).expand(192), "contiguous"),
            (torch.zeros((12, 16), dtype=torch.uint8).t(), "contiguous"),
            (torch.zeros((96,), dtype=torch.int16), "torch.uint8"),
            (torch.empty((192,), dtype=torch.uint8, device="meta"), "must live on"),
            (torch.zeros((128,), dtype=torch.uint8), "registered stage size"),
        ):
            with pytest.raises(ValueError, match=match):
                handle.fetch_segmented_stage(stage, bad_seg)

        # 4. stage_slabs rejects CPU-fake handles without mutating ring state; _simulate_stage enforces bounds.
        fake_plan = ExchangePlan(num_ops=torch.tensor([1], dtype=torch.int32), fetch_items=ids1)
        with pytest.raises(RuntimeError, match="CPU fake HostMailbox"):
            handle.stage_slabs((torch.zeros((1, 64), dtype=torch.uint8),), fake_plan, tag=tag)
        assert not handle.has_pending and handle.num_free_rings == 2

        stager = handle.stager
        assert stager is not None
        good_slab = torch.zeros((2, 64), dtype=torch.uint8)
        with pytest.raises(ValueError, match="Slice range"):
            handle._simulate_stage(stager, (good_slab,), ids1, layout=None, slot_start=0, slice_range=(0, 2), tag=tag)
        with pytest.raises(ValueError, match="exceed slab rows"):
            handle._simulate_stage(stager, (good_slab,), ids2, layout=None, slot_start=1, slice_range=(0, 2), tag=tag)
        with pytest.raises(ValueError, match="per-slab slot_offsets and item_bytes"):
            handle._simulate_stage(
                stager,
                (good_slab,),
                ids1,
                layout=SlabLayout((None,), (64,), (torch.tensor([64], dtype=torch.int32),)),
                slot_start=0,
                slice_range=(0, 1),
                tag=tag,
            )
        with pytest.raises(ValueError, match="exceeds slab size"):
            handle._simulate_stage(
                stager,
                (torch.zeros((64,), dtype=torch.uint8),),
                ids1,
                layout=SlabLayout(
                    (torch.tensor([32], dtype=torch.int64),),
                    (64,),
                    (torch.tensor([64], dtype=torch.int32),),
                ),
                slot_start=0,
                slice_range=(0, 1),
                tag=tag,
            )
        host._unregister(wid64)
    finally:
        handle.close()
        host._unregister(wid)


def test_mailbox_handle_drain_completes_pending_async_and_enforces_sync_fifo() -> None:
    """`drain()` completes pending `is_async=True` exchanges first; sync cannot leapfrog pending async."""
    _, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)
    raw0 = torch.arange(64, dtype=torch.uint8)
    raw1 = (torch.arange(64, dtype=torch.uint8) + 33) % 251
    wid0, wid1 = host._register(raw0), host._register(raw1)
    handle = MailboxHandle(
        host.runtime, torch.device("cpu"), store=host, max_entries=16, max_slabs=1, max_slab_bytes=(64,), num_rings=2
    )
    try:
        tag = handle.register_weight_slabs([[wid0, wid1]], [64])
        dst0 = torch.zeros((1, 64), dtype=torch.uint8)
        dst1 = torch.zeros((1, 64), dtype=torch.uint8)
        ids0 = torch.tensor([0], dtype=torch.int32)
        ids1 = torch.tensor([1], dtype=torch.int32)

        # 1 pending async exchange on a 2-ring handle: sync call must NOT leapfrog on ring 1!
        handle.fetch_slabs((dst0,), ids0, 1, tag, is_async=True)
        assert handle.has_pending and handle.num_free_rings == 1
        with pytest.raises(RuntimeError, match="already has a pending"):
            handle.fetch_slabs((dst1,), ids1, 1, tag, is_async=False)

        # Queue 2nd async exchange, then call drain() directly without drain_pending():
        # both pending exchanges complete in FIFO order and rings drain cleanly.
        handle.fetch_slabs((dst1,), ids1, 1, tag, is_async=True)
        assert torch.equal(dst0[0], torch.zeros_like(raw0))
        handle.drain()
        assert not handle.has_pending and handle.num_free_rings == 2
        assert torch.equal(dst0[0], raw0) and torch.equal(dst1[0], raw1)

        # If ring 0's pending completion fails during drain(), ring 0 calls validate_status()
        # (avoiding live-GPU drain deadlock) while ring 1 still completes and drains.
        events: list[str] = []
        orig_stagers = [ring.stager for ring in handle._rings]

        class _Probe:
            def __init__(self, idx: int) -> None:
                self._idx = idx

            def drain(self) -> None:
                events.append(f"drain:{self._idx}")

            def validate_status(self) -> None:
                events.append(f"validate:{self._idx}")

        try:
            for idx, ring in enumerate(handle._rings):
                ring.stager = _Probe(idx)  # type: ignore[assignment]
            handle._in_flight.append((handle._rings[0], lambda: (_ for _ in ()).throw(RuntimeError("ring0 fail"))))
            handle._in_flight.append((handle._rings[1], lambda: events.append("finish:1")))
            with pytest.raises(RuntimeError, match="ring0 fail"):
                handle.drain()
            assert events == ["finish:1", "validate:0", "drain:1"]
            assert not handle.has_pending
        finally:
            for ring, orig in zip(handle._rings, orig_stagers, strict=True):
                ring.stager = orig
    finally:
        handle.close()
        host._unregister(wid0)
        host._unregister(wid1)


def test_mailbox_handle_multi_batch_segmented_stage_full_and_partial_trailing() -> None:
    """Multi-batch `fetch_segmented_stage` (`num_segments > max_entries`) handles full and partial tails."""
    _, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)
    handle = MailboxHandle(
        host.runtime, torch.device("cpu"), store=host, max_entries=16, max_slabs=1, max_slab_bytes=(64,), num_rings=1
    )
    assert handle.max_entries == 16
    wids: list[int] = []
    try:
        for total_bytes in (20 * 64, 20 * 64 + 17):
            raw = torch.arange(total_bytes, dtype=torch.int64).remainder(251).to(torch.uint8)
            wid = host._register(raw)
            wids.append(wid)
            stage = handle.register_segmented_stage(((wid, 0, total_bytes),), total_bytes, 64)
            assert stage is not None and int(stage.control.ids.numel()) > handle.max_entries
            dst = torch.zeros((total_bytes,), dtype=torch.uint8)
            handle.fetch_segmented_stage(stage, dst, keep_alive=(dst,))
            assert torch.equal(dst, raw)
    finally:
        handle.close()
        for wid in wids:
            host._unregister(wid)


def test_mailbox_handle_normalizes_cuda_device_orphans_failed_ring_and_flattens_2d_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unindexed `cuda` normalizes, failed `finish_next()` orphans its ring, and 2-D `ids` flatten cleanly."""
    import contextlib

    from torch._subclasses.fake_tensor import FakeTensorMode

    _, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)

    # 1. Unindexed torch.device("cuda") resolves to cuda:<current_device> (works on CPU-only torch too).
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    with FakeTensorMode():
        h_cuda = MailboxHandle(
            host.runtime, torch.device("cuda"), store=host, max_entries=8, max_slabs=1, max_slab_bytes=(64,)
        )
    try:
        assert h_cuda.device == torch.device("cuda:0")
    finally:
        h_cuda.close()

    # 2. Failed finish_next() marks the ring orphaned so drain() calls validate_status() and re-acquire fails.
    raw0 = torch.arange(64, dtype=torch.uint8)
    raw1 = (torch.arange(64, dtype=torch.uint8) + 7) % 251
    wid0, wid1 = host._register(raw0), host._register(raw1)
    handle = MailboxHandle(
        host.runtime, torch.device("cpu"), store=host, max_entries=8, max_slabs=1, max_slab_bytes=(64,), num_rings=1
    )
    try:
        tag = handle.register_weight_slabs([[wid0, wid1]], [64])
        # 3. 2-D ids tensor flattens cleanly to match count.
        dst_2d = torch.zeros((2, 64), dtype=torch.uint8)
        ids_2d = torch.tensor([[0], [1]], dtype=torch.int32)
        handle.fetch_slabs((dst_2d,), ids_2d, 2, tag)
        assert torch.equal(dst_2d[0], raw0) and torch.equal(dst_2d[1], raw1)

        events: list[str] = []
        orig_stager = handle._rings[0].stager

        class _Probe:
            def drain(self) -> None:
                events.append("drain")

            def validate_status(self) -> None:
                events.append("validate")

        try:
            handle._rings[0].stager = _Probe()  # type: ignore[assignment]
            handle._in_flight.append(
                (handle._rings[0], lambda: (_ for _ in ()).throw(RuntimeError("complete fail")))
            )
            with pytest.raises(RuntimeError, match="complete fail"):
                handle.finish_next()
            assert handle._rings[0].orphaned is True
            assert not handle.has_pending
            assert handle.num_free_rings == 0
            assert not handle.can_pipeline
            with pytest.raises(RuntimeError, match="orphaned"):
                handle.drain()
            assert events == ["validate"]
            with pytest.raises(RuntimeError, match="incomplete async exchange"):
                handle.fetch_slabs((dst_2d,), ids_2d, 2, tag)
        finally:
            handle._rings[0].stager = orig_stager
    finally:
        handle.close()
        host._unregister(wid0)
        host._unregister(wid1)


def test_mailbox_handle_dual_ring_orphan_and_cpu_fake_guard_leak() -> None:
    """Dual-ring orphan updates `num_free_rings`/`can_pipeline` and CPU fake poisons `EntryGuard` on sync failure."""
    _, host = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)
    dual = MailboxHandle(
        host.runtime, torch.device("cpu"), store=host, max_entries=8, max_slabs=1, max_slab_bytes=(64,), num_rings=2
    )
    try:
        assert dual.num_free_rings == 2 and dual.can_pipeline
        dual._in_flight.append((dual._rings[0], lambda: (_ for _ in ()).throw(RuntimeError("ring0 fail"))))
        with pytest.raises(RuntimeError, match="ring0 fail"):
            dual.finish_next()
        assert dual.num_free_rings == 1 and not dual.can_pipeline
    finally:
        dual.close()

    rt_fail, host_fail = make_fake_host(max_pinned_bytes=64 * 1024, max_pageable_bytes=0, chunk_bytes=4096)
    wid_leak = host_fail._register(torch.arange(64, dtype=torch.uint8))
    guard = host_fail._create_guard(torch.device("cpu"))
    guard.track_entries([wid_leak])
    mb_fail = MailboxHandle(
        rt_fail, torch.device("cpu"), store=host_fail, max_entries=8, max_slabs=1, max_slab_bytes=(64,), guard=guard
    )
    rt_fail._raw.set_fake_fail_device_synchronize(True)
    try:
        with pytest.raises(RuntimeError, match="synchronize_device"):
            mb_fail.close()
    finally:
        rt_fail._raw.set_fake_fail_device_synchronize(False)
    # Guard was poisoned by PyMailboxStager::finish_close, so unregister_all() leaves entry registered.
    guard.unregister_all()
    assert host_fail._raw.get_entry_bytes(wid_leak) == 64


def test_shared_lifecycle_helpers_generator_exit_and_run_unload() -> None:
    """`with_finish_scope`/`enter_prefetch_scope` treat `GeneratorExit` as normal; `run_unload` guards reset."""
    from piper_loader._packing import enter_prefetch_scope, run_unload, with_finish_scope

    # 1. `enter_prefetch_scope` passes exception_active=False on GeneratorExit (early break in caller generator).
    seen_flags: list[bool] = []

    def _gen() -> Generator[Callable[[], int]]:
        with enter_prefetch_scope(
            lambda: 42,
            label="prefetch_test()",
            take_label="take_test()",
            on_finish=seen_flags.append,
        ) as take:
            yield take

    g = _gen()
    assert callable(next(g))
    g.close()
    assert seen_flags == [False]

    # Real exception still passes exception_active=True.
    seen_flags.clear()
    with pytest.raises(ValueError, match="boom"), with_finish_scope(seen_flags.append):
        raise ValueError("boom")
    assert seen_flags == [True]

    # 2. `run_unload` runs all synchronize_steps and `after`, skipping `on_synchronized` on any failure.
    events: list[str] = []
    with pytest.raises(RuntimeError, match="sync1"):
        run_unload(
            (
                lambda: (_ for _ in ()).throw(RuntimeError("sync1")),
                lambda: events.append("sync2"),
            ),
            lambda: events.append("reset"),
            after=(lambda: events.append("after"),),
        )
    assert events == ["sync2", "after"]

    events.clear()
    run_unload(
        (lambda: events.append("sync1"), lambda: events.append("sync2")),
        lambda: events.append("reset"),
        after=(lambda: events.append("after"),),
    )
    assert events == ["sync1", "sync2", "reset", "after"]
