"""Tests for standalone exclusive StateCache over GPU VRAM, owned host slabs, and HostMailbox."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention,
    trellis_kv_storage_specs,
)
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_loader import (
    GpuRuntime,
    HostStore,
    ModelLoader,
    SafetensorsIndex,
    StateBuffer,
    StateCache,
    stream_blocks,
)
from tests._helpers import GPU, make_fake_host, save_file


# --- Deterministic CPU & FakeTensorMode Tests -------------------------------


def _trellis_entry_fields(
    *, kv_heads: int, head_dim: int, page_tokens: int = 16, key_bpw: int = 4, value_bpw: int = 4
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    full = trellis_kv_storage_specs(
        num_pages=1,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=page_tokens,
        key_bpw=key_bpw,
        value_bpw=value_bpw,
    )
    return {name: (shape[1:], dtype) for name, (shape, dtype) in full.items()}


def test_state_cache_all_vram_plain_and_trellis_entry_fields_cpu() -> None:
    torch.manual_seed(1)
    # 1. Plain BF16 KV per-entry fields (CPU-only, runtime=None, zero HostStore!)
    fields = {
        "k": ((2, 16, 32), torch.bfloat16),
        "v": ((2, 16, 32), torch.bfloat16),
    }
    cache = StateCache(fields, max_entries=8, max_active=4, device="cpu")
    assert cache.runtime is None
    assert not cache.is_loaded and not cache.is_offloaded
    assert cache.vram_bytes == 0 and cache.ram_bytes == 0
    assert cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes == 0
    with pytest.raises(RuntimeError, match="not loaded"):
        cache.fetch(torch.tensor([0], dtype=torch.int32))
    assert cache.load(max_vram_bytes=None) is cache
    assert cache.is_loaded and not cache.is_offloaded
    assert cache.max_entries == 8 and cache.num_vram_slots == 8
    assert cache.ram_bytes == 0
    assert cache.slot_map.tolist() == list(range(8))

    # Staging zero-copy put + sentinel -1 must NOT clobber page 0!
    k0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    v0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    cache.put(torch.tensor([0], dtype=torch.int32), {"k": k0, "v": v0})

    staging = cache.allocate_buffer(num_entries=2)
    assert isinstance(staging, StateBuffer)
    k_new = torch.randn((2, 2, 16, 32), dtype=torch.bfloat16)
    v_new = torch.randn((2, 2, 16, 32), dtype=torch.bfloat16)
    staging.views["k"].copy_(k_new)
    staging.views["v"].copy_(v_new)
    # Mix valid page 3 and sentinel -1 in the same put() call!
    cache.put(torch.tensor([3, -1], dtype=torch.int32), staging)
    torch.testing.assert_close(cache.views["k"][0], k0[0])
    torch.testing.assert_close(cache.views["v"][0], v0[0])
    torch.testing.assert_close(cache.views["k"][3], k_new[0])
    torch.testing.assert_close(cache.views["v"][3], v_new[0])

    # fetch() returns identity on valid IDs and -1 on sentinel/OOB IDs.
    slots = cache.fetch(torch.tensor([-1, 0, 3, 8], dtype=torch.int32))
    assert slots.tolist() == [-1, 0, 3, -1]
    cache.unload()

    # 2. Trellis KV per-entry fields -> zero-copy TrellisKVPagePool.from_tensors!
    t_fields = _trellis_entry_fields(kv_heads=2, head_dim=128, page_tokens=16, key_bpw=4, value_bpw=4)
    with StateCache(t_fields, max_entries=6, max_active=2, device="cpu").load() as t_cache:
        pool = TrellisKVPagePool.from_tensors(**t_cache.views, head_dim=128)
        assert pool.num_pages == 6 and pool.page_tokens == 16
    assert t_cache.is_closed and not t_cache.is_loaded and t_cache.vram_bytes == 0 and t_cache.ram_bytes == 0


def test_state_cache_preserve_occupied_only_discard_reset_and_context_cpu() -> None:
    torch.manual_seed(2)
    fields = {"k": ((2, 16, 32), torch.bfloat16), "v": ((2, 16, 32), torch.bfloat16)}
    cache = StateCache(fields, max_entries=8, max_active=4, device="cpu", runtime=GpuRuntime.create_fake()).load()
    k0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    v0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    cache.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    one_entry_bytes = cache.entry_bytes

    # Same-layout load() is a no-op that preserves the live backing allocation and data.
    k_ptr = cache.views["k"].data_ptr()
    cache.load()
    assert cache.views["k"].data_ptr() == k_ptr
    torch.testing.assert_close(cache.views["k"][3], k0[0])

    # unload(preserve=True) saves ONLY occupied entries into pageable RAM (0 pinned RAM) and is idempotent.
    cache.unload(preserve=True)
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == one_entry_bytes
    assert cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes >= one_entry_bytes
    cache.unload(preserve=True)
    assert cache.ram_bytes == one_entry_bytes
    with pytest.raises(RuntimeError, match="not loaded"):
        cache.fetch(torch.tensor([3], dtype=torch.int32))
    cache.load()
    assert cache.is_loaded and cache.ram_bytes == 0
    assert cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes == 0
    torch.testing.assert_close(cache.views["k"][3], k0[0])
    torch.testing.assert_close(cache.views["v"][3], v0[0])

    # reset() while unloaded discards saved host slabs cleanly.
    cache.unload(preserve=True)
    assert cache.ram_bytes == one_entry_bytes
    cache.reset()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == 0
    assert cache.pageable_ram_bytes == 0

    # Default unload() (preserve=False) from already-unloaded saved state also clears host slabs.
    cache.load()
    cache.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    cache.unload(preserve=True)
    assert cache.ram_bytes == one_entry_bytes
    cache.unload()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == 0
    assert cache.pageable_ram_bytes == 0

    # Context manager exits via close() (freeing VRAM + host slabs and marking closed).
    assert not cache.is_closed
    with cache.load():
        assert cache.is_loaded and not cache.is_closed and cache.vram_bytes == cache.full_vram_bytes
        cache.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    assert cache.is_closed and not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == 0
    assert cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes == 0


def test_state_cache_close_guards_and_idempotency_cpu() -> None:
    """`close()` is idempotent across loaded/preserved states and rejects all guarded calls."""
    fields = {"k": ((2, 8), torch.float32)}

    # 1. Closing directly while loaded frees VRAM cleanly.
    loaded_cache = StateCache(fields, max_entries=4, max_active=2, device="cpu").load()
    loaded_cache.put(torch.tensor([0], dtype=torch.int32), {"k": torch.ones((1, 2, 8))})
    assert loaded_cache.is_loaded and not loaded_cache.is_closed and loaded_cache.vram_bytes > 0
    loaded_cache.close()
    assert loaded_cache.is_closed and not loaded_cache.is_loaded
    assert loaded_cache.vram_bytes == 0 and loaded_cache.ram_bytes == 0
    loaded_cache.close()

    # 2. Closing from unloaded-preserved state frees preserved host slabs.
    cache = StateCache(fields, max_entries=4, max_active=2, device="cpu").load()
    cache.put(torch.tensor([0], dtype=torch.int32), {"k": torch.ones((1, 2, 8))})
    cache.unload(preserve=True)
    assert cache.ram_bytes == cache.entry_bytes and not cache.is_closed

    cache.close()
    assert cache.is_closed and not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == 0
    assert cache.pageable_ram_bytes == 0
    cache.close()
    cache.unload()

    ids = torch.tensor([0], dtype=torch.int32)
    src = {"k": torch.zeros((1, 2, 8))}
    for op in (
        lambda: cache.unload(preserve=True),
        cache.load,
        lambda: cache.put(ids, src),
        lambda: cache.fetch(ids),
        lambda: cache.delete([0]),
        cache.reset,
        lambda: cache.views,
        lambda: cache.slot_map,
        lambda: cache.num_vram_slots,
        cache.allocate_buffer,
        cache.__enter__,
    ):
        with pytest.raises(RuntimeError, match="closed"):
            op()


def test_state_cache_close_failure_retains_vram_and_stays_retryable_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-VRAM sync failure retains buffers & stays open for retry; mailbox failure detaches & clears host."""
    import piper_loader.state_cache as sc_mod

    fields = {"k": ((2, 8), torch.float32)}

    # 1. All-VRAM close when synchronize_if_live_cuda raises must retain VRAM buffers (no UAF) and stay retryable.
    cache = StateCache(fields, max_entries=4, max_active=2, device="cpu").load()
    expected = torch.ones((1, 2, 8))
    cache.put(torch.tensor([0], dtype=torch.int32), {"k": expected})
    monkeypatch.setattr(
        sc_mod,
        "synchronize_if_live_cuda",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected sync failure")),
    )
    with pytest.raises(RuntimeError, match="injected sync failure"):
        cache.close()
    monkeypatch.undo()
    assert not cache.is_closed and cache.is_loaded and cache.vram_bytes == cache.full_vram_bytes
    torch.testing.assert_close(cache.views["k"][0], expected[0])
    # Once GPU work quiesces, retrying close() frees VRAM and marks closed cleanly.
    cache.close()
    assert cache.is_closed and not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == 0

    # 2. Mailbox-backed close failure still detaches `_state` & clears host slabs (PyMailboxStager leaks VRAM);
    #    retrying close() finishes cleanly and marks closed.
    cache2 = StateCache(fields, max_entries=4, max_active=2, device="cpu").load()
    cache2.put(torch.tensor([0], dtype=torch.int32), {"k": expected})
    cache2.unload(preserve=True)
    assert cache2.ram_bytes == cache2.entry_bytes
    all_vram_state = cache2._load_all_vram()
    cache2._save_slots_to_host(all_vram_state.device_buffer, [(0, 0)], pageable=False)
    assert cache2.ram_bytes == cache2.entry_bytes

    class _FailingMailbox:
        def close(self) -> None:
            raise RuntimeError("injected mailbox close failure")

    meta_dir = sc_mod.SlotDirectory.empty(
        num_items=4, num_resident=2, num_scratch=2, policy="s3_fifo", device=torch.device("meta")
    )
    cache2._state = sc_mod._OffloadedState(
        device_buffer=all_vram_state.device_buffer,
        directory=meta_dir,
        mailbox=_FailingMailbox(),  # type: ignore[arg-type]
        plan_buffers=(
            torch.empty((2,), dtype=torch.int32),
            torch.empty((2,), dtype=torch.int32),
            torch.empty((2,), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
        ),
        tag=0,
        views=all_vram_state.views,
        vram_bytes=all_vram_state.vram_bytes,
    )
    with pytest.raises(RuntimeError, match="injected mailbox close failure"):
        cache2.close()
    assert not cache2.is_closed and not cache2.is_loaded and cache2.vram_bytes == 0 and cache2.ram_bytes == 0
    cache2.close()
    assert cache2.is_closed


def test_state_cache_oom_unload_and_host_budget_exhaustion_recovery_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host capacity OOM during unload(preserve=True) keeps live state; failed load() keeps preserved state."""
    torch.manual_seed(3)
    # Budget holds 0 host bytes -> unload(preserve=True) fails closed without losing live state!
    fields = {"k": ((2, 16, 32), torch.bfloat16), "v": ((2, 16, 32), torch.bfloat16)}
    cache = StateCache(
        fields, max_entries=8, max_active=4, device="cpu", max_pinned_bytes=0, max_pageable_bytes=0
    ).load()
    k0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    v0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    cache.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})

    with pytest.raises(RuntimeError, match="capacity exhausted"):
        cache.unload(preserve=True)
    assert cache.is_loaded and cache.vram_bytes == cache.full_vram_bytes and cache.ram_bytes == 0
    torch.testing.assert_close(cache.views["k"][3], k0[0])
    cache.unload()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == 0

    # Failed fresh load() from preserved host state keeps entries intact for later retry.
    cache2 = StateCache(fields, max_entries=8, max_active=4, device="cpu").load()
    cache2.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    cache2.unload(preserve=True)
    assert cache2.ram_bytes == cache2.entry_bytes
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("load OOM")))
    with pytest.raises(RuntimeError, match="load OOM"):
        cache2.load()
    monkeypatch.undo()
    assert not cache2.is_loaded and cache2.vram_bytes == 0 and cache2.ram_bytes == cache2.entry_bytes
    cache2.load()
    assert cache2.ram_bytes == 0
    torch.testing.assert_close(cache2.views["k"][3], k0[0])
    torch.testing.assert_close(cache2.views["v"][3], v0[0])
    cache2.unload()

    # Failed offloaded load() after `reserve_pinned()` promoted preserved pageable entries must
    # release pinned slabs back to pageable RAM (zero stranded pinned RAM) while keeping data intact.
    import piper_loader.state_cache as sc_mod

    cache3 = StateCache(fields, max_entries=8, max_active=4, device="cpu", runtime=GpuRuntime.create_fake()).load()
    cache3.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    cache3.unload(preserve=True)
    assert cache3.pinned_ram_bytes == 0 and cache3.ram_bytes == cache3.entry_bytes
    real_slot_empty = sc_mod.SlotDirectory.empty
    monkeypatch.setattr(
        sc_mod.SlotDirectory,
        "empty",
        classmethod(lambda cls, **kw: real_slot_empty(**{**kw, "device": "meta"})),
    )
    monkeypatch.setattr(
        sc_mod,
        "synchronize_if_live_cuda",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sync failed after reserve")),
    )
    with pytest.raises(RuntimeError, match="sync failed after reserve"):
        cache3._load_offloaded(num_resident=2)
    monkeypatch.undo()
    assert cache3.pinned_ram_bytes == 0 and cache3.ram_bytes == cache3.entry_bytes
    cache3.load()
    torch.testing.assert_close(cache3.views["k"][3], k0[0])
    torch.testing.assert_close(cache3.views["v"][3], v0[0])
    cache3.close()


def test_state_cache_save_slots_prechecks_multibatch_host_capacity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-batch host capacity pre-check fails BEFORE any partial batch mutates HostStateMap."""
    import piper_loader.state_cache as sc_mod

    fields = {"k": ((2, 16, 32), torch.bfloat16), "v": ((2, 16, 32), torch.bfloat16)}
    entry_bytes = StateCache.compute_entry_bytes(fields)
    monkeypatch.setattr(sc_mod, "_SAVE_BATCH_BYTES", entry_bytes)
    cache = StateCache(
        fields,
        max_entries=8,
        max_active=4,
        device="cpu",
        max_pinned_bytes=0,
        max_pageable_bytes=2 * entry_bytes,
    ).load()
    try:
        ones = torch.ones((3, 2, 16, 32), dtype=torch.bfloat16)
        cache.put(torch.tensor([0, 1, 2], dtype=torch.int32), {"k": ones, "v": ones})
        with pytest.raises(RuntimeError, match="capacity exhausted"):
            cache.unload(preserve=True)
        assert cache.is_loaded and cache.ram_bytes == 0
    finally:
        cache.close()

    # Non-page-multiple entry_bytes (3072B): each 1-entry batch allocates a 4096B OS-page chunk,
    # so 4 entries pass the coarse upper-bound check (12288 // 3072 == 4) yet batch 3 hits Capacity.
    # Rollback must delete batches 0..2 while preserving any pre-existing host entry.
    unaligned_fields = {"x": ((3072,), torch.uint8)}
    assert StateCache.compute_entry_bytes(unaligned_fields) == 3072
    monkeypatch.setattr(sc_mod, "_SAVE_BATCH_BYTES", 3072)
    cache_unaligned = StateCache(
        unaligned_fields,
        max_entries=8,
        max_active=4,
        device="cpu",
        max_pinned_bytes=0,
        max_pageable_bytes=3 * 4096,
    ).load()
    try:
        payload = torch.arange(4 * 3072, dtype=torch.int64).remainder(251).to(torch.uint8).reshape(4, 3072)
        cache_unaligned.put(torch.tensor([0, 1, 2, 3], dtype=torch.int32), {"x": payload})
        with pytest.raises(RuntimeError, match="capacity exhausted"):
            cache_unaligned.unload(preserve=True)
        assert cache_unaligned.is_loaded and cache_unaligned.ram_bytes == 0

        # Pre-existing host entry (entry 7) must survive rollback of newly inserted entries.
        pre = torch.full((1, 3072), 77, dtype=torch.uint8)
        cache_unaligned._save_slots_to_host(pre, [(0, 7)], pageable=True)
        assert cache_unaligned._state_map.live_ids() == [7]
        with pytest.raises(RuntimeError, match="capacity exhausted"):
            cache_unaligned.unload(preserve=True)
        assert cache_unaligned.is_loaded and cache_unaligned._state_map.live_ids() == [7]
    finally:
        cache_unaligned.close()

    # Split pinned + pageable budgets where each tier fits 1 page-aligned entry (2 total, not 3).
    cache_split = StateCache(
        fields,
        max_entries=8,
        max_active=4,
        device="cpu",
        runtime=GpuRuntime.create_fake(),
        max_pinned_bytes=entry_bytes + 2048,
        max_pageable_bytes=entry_bytes + 2048,
    ).load()
    try:
        ones = torch.ones((3, 2, 16, 32), dtype=torch.bfloat16)
        cache_split.put(torch.tensor([0, 1, 2], dtype=torch.int32), {"k": ones, "v": ones})
        with pytest.raises(RuntimeError, match="capacity exhausted"):
            cache_split.unload(preserve=True)
        assert cache_split.is_loaded and cache_split.ram_bytes == 0
    finally:
        cache_split.close()


def test_state_cache_validation_cpu() -> None:
    fake_rt = GpuRuntime.create_fake()
    fields = _trellis_entry_fields(kv_heads=2, head_dim=128, page_tokens=16)

    with pytest.raises(TypeError, match="GpuRuntime"):
        StateCache(fields, max_entries=32, device="cpu", runtime="cuda")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_entries"):
        StateCache(fields, max_entries=0, device="cpu")
    with pytest.raises(ValueError, match="max_entries"):
        StateCache(fields, max_entries=(1 << 31), device="cpu")
    with pytest.raises(TypeError, match="max_entries"):
        StateCache(fields, max_entries=True, device="cpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_pinned_bytes"):
        StateCache(fields, max_entries=4, device="cpu", max_pinned_bytes=-1)
    with pytest.raises(ValueError, match="max_pageable_bytes"):
        StateCache(fields, max_entries=4, device="cpu", max_pageable_bytes=-1)
    with pytest.raises(ValueError, match="at least one field"):
        StateCache({}, max_entries=4, device="cpu")
    with pytest.raises(ValueError, match="non-empty str"):
        StateCache({"": ((2,), torch.float32)}, max_entries=4, device="cpu")
    with pytest.raises(TypeError, match=r"torch\.dtype"):
        StateCache({"k": ((2,), "float32")}, max_entries=4, device="cpu")  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be >= 1"):
        StateCache({"k": ((0, 2), torch.float32)}, max_entries=4, device="cpu")
    with pytest.raises(ValueError, match="fake GpuRuntime"):
        StateCache(fields, max_entries=32, max_active=4, device="cuda:0", runtime=fake_rt)

    cpu_cache = StateCache(fields, max_entries=32, max_active=4, device="cpu")
    min_b, full_b = cpu_cache.min_vram_bytes, cpu_cache.full_vram_bytes
    with pytest.raises(ValueError, match=f"below minimum required \\({min_b}\\)"):
        cpu_cache.load(max_vram_bytes=0)
    with pytest.raises(ValueError, match=f"below minimum required \\({min_b}\\)"):
        cpu_cache.load(max_vram_bytes=1)
    with pytest.raises(ValueError, match="CUDA/ROCm GPU"):
        cpu_cache.load(max_vram_bytes=min_b)
    with pytest.raises(TypeError, match="preserve"):
        cpu_cache.unload(preserve=0)  # type: ignore[arg-type]

    cpu_cache.load()
    with pytest.raises(ValueError, match="below minimum required"):
        cpu_cache.load(max_vram_bytes=min_b - 1)
    assert cpu_cache.is_loaded and cpu_cache.vram_bytes == full_b
    with pytest.raises(TypeError, match="preserve"):
        cpu_cache.unload(preserve=1)  # type: ignore[arg-type]
    assert cpu_cache.is_loaded
    cpu_cache.unload()


def test_state_cache_scalar_fields_and_int32_bounds_cpu() -> None:
    """0-D scalar fields (`shape=()`) work end-to-end and planner stays within signed int32."""
    import piper_loader.state_cache as sc_mod

    scalar_fields = {"s": ((), torch.float32)}
    tiny_c = StateCache(scalar_fields, max_entries=4, max_active=4, device="cpu")
    t_min, t_full = tiny_c.min_vram_bytes, tiny_c.full_vram_bytes
    assert t_min == t_full
    with pytest.raises(ValueError, match=f"below minimum required \\({t_min}\\)"):
        tiny_c.load(max_vram_bytes=t_min - 1)
    tiny_c.load(max_vram_bytes=None)
    assert tiny_c.views["s"].shape == (4,)
    tiny_c.put(torch.tensor([2], dtype=torch.int32), {"s": torch.tensor([3.5])})
    assert float(tiny_c.views["s"][2].item()) == 3.5
    s_buf = tiny_c.allocate_buffer(num_entries=2)
    assert s_buf.views["s"].shape == (2,)
    s_buf.views["s"].copy_(torch.tensor([1.25, -4.5]))
    tiny_c.put(torch.tensor([0, 3], dtype=torch.int32), s_buf)
    tiny_c.put(torch.empty((0,), dtype=torch.int32), {"s": torch.empty((0,), dtype=torch.float32)})
    tiny_c.unload(preserve=True)
    tiny_c.load()
    assert tiny_c.views["s"][[0, 2, 3]].tolist() == [1.25, 3.5, -4.5]
    with pytest.raises(TypeError, match="admit"):
        tiny_c.put(torch.tensor([0], dtype=torch.int32), {"s": torch.zeros(1)}, admit=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="StateBuffer or Mapping"):
        tiny_c.put(torch.tensor([0], dtype=torch.int32), None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        tiny_c.put(torch.tensor([0], dtype=torch.int32), {"s": [1.0]})  # type: ignore[dict-item]
    tiny_c.unload()

    int32_max = (1 << 31) - 1
    _, max_full = sc_mod._compute_budget_limits(int32_max, 64, 1 << 40)
    r_max = sc_mod._plan_resident_slots(
        max_entries=int32_max, num_scratch=64, entry_bytes=1 << 40, max_vram_bytes=max_full - 1
    )
    assert 0 <= r_max <= int32_max - 64


def test_state_cache_max_active_equals_max_entries_disables_degenerate_offload() -> None:
    """When `max_active >= max_entries`, `min_vram_bytes == full_vram_bytes` (no 0-resident offload)."""
    large_fields = {"x": ((33792,), torch.uint8)}
    for dev in ("meta", "cpu"):
        cache = StateCache(large_fields, max_entries=512, max_active=512, device=dev)
        assert cache.min_vram_bytes == cache.full_vram_bytes
        with pytest.raises(ValueError, match="below minimum required"):
            cache.load(max_vram_bytes=cache.full_vram_bytes - 1)
        cache.load(max_vram_bytes=cache.min_vram_bytes)
        assert cache.is_loaded and not cache.is_offloaded
        cache.close()


def test_state_cache_entry_subrange_all_vram_and_offloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """`entry_offset` / `num_entries` bound plan capacity on duplicate-heavy IDs and match all-VRAM."""
    import piper_loader.state_cache as sc_mod

    fields = {"x": ((8,), torch.int32)}
    cache = StateCache(fields, max_entries=16, max_active=4, device="cpu").load()

    layer1_data = torch.arange(8 * 8, dtype=torch.int32).view(8, 8) + 100
    cache.put(
        torch.tensor([0, 3, 7, -1, 8, 99], dtype=torch.int32),
        {"x": torch.cat((layer1_data[[0, 3, 7]], torch.full((3, 8), -999, dtype=torch.int32)))},
        entry_offset=8,
        num_entries=8,
    )
    slots = cache.fetch(
        torch.tensor([-1, 0, 3, 7, 8, 15, 0, 3], dtype=torch.int32),
        entry_offset=8,
        num_entries=8,
    )
    assert slots.tolist() == [-1, 8, 11, 15, -1, -1, 8, 11]
    assert torch.equal(cache.views["x"][8], layer1_data[0])
    assert torch.equal(cache.views["x"][11], layer1_data[3])
    assert torch.equal(cache.views["x"][15], layer1_data[7])

    # Validation edge cases (bad types / bounds) for both fetch() and put().
    one_src = {"x": torch.zeros((1, 8), dtype=torch.int32)}
    for kwargs, pattern in (
        ({"entry_offset": -1}, "must be >= 0"),
        ({"entry_offset": 17}, "exceeds max_entries"),
        ({"entry_offset": 10, "num_entries": 7}, "exceeds max_entries"),
        ({"num_entries": -1}, "must be >= 0"),
        ({"num_entries": 17}, "exceeds max_entries"),
    ):
        with pytest.raises(ValueError, match=pattern):
            cache.fetch(torch.tensor([0], dtype=torch.int32), **kwargs)
        with pytest.raises(ValueError, match=pattern):
            cache.put(torch.tensor([0], dtype=torch.int32), one_src, **kwargs)
    with pytest.raises(TypeError, match="must be an int"):
        cache.fetch(torch.tensor([0], dtype=torch.int32), entry_offset=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        cache.fetch(torch.tensor([0], dtype=torch.int32), num_entries=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        cache.put(torch.tensor([0], dtype=torch.int32), one_src, entry_offset=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        cache.put(torch.tensor([0], dtype=torch.int32), one_src, num_entries=True)  # type: ignore[arg-type]
    cache.close()

    # Offloaded meta mode: verify `cache_plan_fetch_` and `cache_plan_put_` receive
    # `item_offset`/`item_count` and cap plan buffers to `num_entries=8` on 32-element IDs.
    seen_fetch_caps: list[tuple[int, int | None, int]] = []
    seen_put_caps: list[tuple[int, int | None, int]] = []
    real_plan_fetch = sc_mod.cache_plan_fetch_
    real_plan_put = sc_mod.cache_plan_put_

    def _spy_plan_fetch(*args: object, **kwargs: object) -> object:
        plan = real_plan_fetch(*args, **kwargs)  # type: ignore[misc]
        assert plan.fetch_items is not None
        seen_fetch_caps.append(
            (int(kwargs["item_offset"]), kwargs["item_count"], int(plan.fetch_items.shape[0]))  # type: ignore[arg-type]
        )
        return plan

    def _spy_plan_put(*args: object, **kwargs: object) -> object:
        plan = real_plan_put(*args, **kwargs)  # type: ignore[misc]
        assert plan.evict_items is not None
        seen_put_caps.append(
            (int(kwargs["item_offset"]), kwargs["item_count"], int(plan.evict_items.shape[0]))  # type: ignore[arg-type]
        )
        return plan

    monkeypatch.setattr(sc_mod, "cache_plan_fetch_", _spy_plan_fetch)
    monkeypatch.setattr(sc_mod, "cache_plan_put_", _spy_plan_put)
    off = StateCache({"x": ((2048,), torch.uint8)}, max_entries=80, max_active=8, device="meta")
    off.load(max_vram_bytes=off.min_vram_bytes + 16 * off.entry_bytes)
    assert off.is_offloaded
    dup_ids = torch.empty((4, 8), dtype=torch.int32, device="meta")
    off.put(
        dup_ids,
        {"x": torch.empty((32, 2048), dtype=torch.uint8, device="meta")},
        entry_offset=16,
        num_entries=8,
    )
    out = off.fetch(dup_ids, entry_offset=16, num_entries=8)
    assert tuple(out.shape) == (4, 8)
    assert seen_put_caps == [(16, 8, 8)]
    assert seen_fetch_caps == [(16, 8, 8)]
    off.close()


def test_state_cache_mailbox_max_entries_byte_cap_and_max_ops_reusable_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Byte-capped mailbox sizing scales small entries to 2048 and reuses plan buffers across fetch/put."""
    import piper_loader._staging as staging_mod
    import piper_loader.state_cache as sc_mod
    from piper_loader._staging import MailboxHandle, compute_mailbox_max_entries

    assert [compute_mailbox_max_entries(2048, entry_bytes=eb) for eb in (None, 2176, 8448, 16896, 33792, 262144)] == [
        256,
        2048,
        2048,
        1024,
        512,
        64,
    ]

    # Multi-slab MailboxHandle aligns each slab up to 64B before byte-capping (10177B + 1B -> 10304B/entry -> 1024).
    mb = MailboxHandle(None, torch.device("meta"), max_entries=2048, max_slabs=2, max_slab_bytes=(10177, 1))
    assert mb.max_entries == 1024
    mb.close()

    seen_fetch: list[tuple[int | None, int, int]] = []
    seen_put: list[tuple[int, int, int]] = []
    exchange_slices: list[int | None] = []
    real_plan_fetch, real_plan_put, real_exchange = (
        sc_mod.cache_plan_fetch_,
        sc_mod.cache_plan_put_,
        staging_mod.cache_exchange_slabs_,
    )

    def _spy_plan_fetch(*args: object, **kwargs: object) -> object:
        plan = real_plan_fetch(*args, **kwargs)  # type: ignore[misc]
        assert plan.fetch_items is not None
        seen_fetch.append((kwargs.get("max_ops"), int(plan.fetch_items.shape[0]), id(plan.fetch_items)))  # type: ignore[arg-type]
        return plan

    def _spy_plan_put(*args: object, **kwargs: object) -> object:
        plan = real_plan_put(*args, **kwargs)  # type: ignore[misc]
        assert plan.src_indices is not None
        seen_put.append((int(plan.src_indices.shape[0]), id(plan.src_indices), id(plan.num_ops)))
        return plan

    def _spy_exchange(*args: object, **kwargs: object) -> None:
        exchange_slices.append(kwargs.get("slice_len"))  # type: ignore[arg-type]
        real_exchange(*args, **kwargs)  # type: ignore[misc]

    monkeypatch.setattr(sc_mod, "cache_plan_fetch_", _spy_plan_fetch)
    monkeypatch.setattr(sc_mod, "cache_plan_put_", _spy_plan_put)
    monkeypatch.setattr(staging_mod, "cache_exchange_slabs_", _spy_exchange)
    cache = StateCache({"x": ((2176,), torch.uint8)}, max_entries=128, max_active=8, device="meta")
    cache.load(max_vram_bytes=cache.min_vram_bytes + 16 * cache.entry_bytes)
    assert cache.is_offloaded and isinstance(cache._state, sc_mod._OffloadedState)
    plan_id, num_id = id(cache._state.plan_buffers[0]), id(cache._state.plan_buffers[3])
    dup_ids = torch.empty((4, 16), dtype=torch.int32, device="meta")
    small_ids = torch.empty((3,), dtype=torch.int32, device="meta")
    src64 = {"x": torch.empty((64, 2176), dtype=torch.uint8, device="meta")}
    for fetch_ids, kwargs in (
        (dup_ids, {}),
        (small_ids, {}),
        (dup_ids, {"entry_offset": 0, "num_entries": 5}),
        (torch.empty((0,), dtype=torch.int32, device="meta"), {}),
        (dup_ids, {"entry_offset": 0, "num_entries": 0}),
    ):
        cache.fetch(fetch_ids, **kwargs)
    assert seen_fetch == [(8, 8, plan_id)] * 5
    cache.put(dup_ids, src64, entry_offset=0, num_entries=8)
    cache.put(dup_ids, src64, entry_offset=0, num_entries=0)
    cache.put(dup_ids, src64)
    assert seen_put[:2] == [(8, plan_id, num_id), (8, plan_id, num_id)]
    assert seen_put[2][0] == 64 and seen_put[2][1] != plan_id and seen_put[2][2] == num_id
    assert exchange_slices == [8, 3, 5, 8, 64]
    cache.close()


def test_state_cache_fetch_symint_slice_len_no_specialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """SymInt ids.numel() keeps concrete slice_len = min(count, max_active) without specializing."""
    import piper_loader._staging as staging_mod
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    sym_slices: list[int | None] = []
    real_exchange = staging_mod.cache_exchange_slabs_
    monkeypatch.setattr(
        staging_mod,
        "cache_exchange_slabs_",
        lambda *args, **kwargs: sym_slices.append(kwargs.get("slice_len")) or real_exchange(*args, **kwargs),  # type: ignore[misc]
    )
    raw_ids = torch.empty((12,), dtype=torch.int32, device="meta")
    mode = FakeTensorMode(shape_env=ShapeEnv())
    with mode:
        sym_cache = StateCache({"x": ((2176,), torch.uint8)}, max_entries=128, max_active=8, device="meta")
        sym_cache.load(max_vram_bytes=sym_cache.min_vram_bytes + 16 * sym_cache.entry_bytes)
        sym_ids = mode.from_tensor(raw_ids)
        assert isinstance(sym_ids.numel(), torch.SymInt)
        sym_out = sym_cache.fetch(sym_ids)
        sym_out_sub = sym_cache.fetch(sym_ids, entry_offset=0, num_entries=5)
        assert tuple(sym_out.shape) == tuple(sym_ids.shape) and tuple(sym_out_sub.shape) == tuple(sym_ids.shape)
        assert sym_slices == [8, 5] and all(type(x) is int for x in sym_slices)
        sym_cache.close()


def test_state_cache_llm_kv_preserve_releases_pinned_and_diffusion_streams_cpu(tmp_path: Path) -> None:
    """Unloaded LLM KV releases pinned RAM to pageable while independent Diffusion ModelLoader streams."""
    torch.manual_seed(41)
    rt, store = make_fake_host(
        max_pinned_bytes=64 * 1024,
        max_pageable_bytes=128 * 1024,
        chunk_bytes=64 * 1024,
    )
    kv_fields = {"k": ((2, 16, 128), torch.bfloat16), "v": ((2, 16, 128), torch.bfloat16)}
    k_ref = torch.randn((4, 2, 16, 128), dtype=torch.bfloat16)
    v_ref = torch.randn((4, 2, 16, 128), dtype=torch.bfloat16)
    kv = StateCache(kv_fields, max_entries=4, max_active=2, device="cpu", runtime=rt).load()
    kv.put(torch.arange(4, dtype=torch.int32), {"k": k_ref, "v": v_ref})
    assert kv.ram_bytes == 0 and kv.pinned_ram_bytes == 0 and kv.pageable_ram_bytes == 0

    # LLM unloads with preserve=True -> preserved KV lives in pageable RAM (0 pinned RAM held!).
    kv.unload(preserve=True)
    expected_kv_bytes = 4 * kv.entry_bytes
    assert kv.ram_bytes == expected_kv_bytes
    assert kv.pinned_ram_bytes == 0 and kv.pageable_ram_bytes >= expected_kv_bytes

    # Active diffusion model streams 64 KiB weights through its own HostStore with zero interference.
    class _MiniDiff(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in range(4)])  # 4 * 16 KiB

    diff_ref = _MiniDiff()
    ckpt = tmp_path / "diff.safetensors"
    save_file(diff_ref.state_dict(), ckpt)
    idx = SafetensorsIndex.open(ckpt)
    with torch.device("meta"):
        diff_shell = _MiniDiff()
    x = torch.randn((2, 64), dtype=torch.float32)
    with ModelLoader(
        diff_shell, idx, store=store, device="cpu", offload_blocks=(diff_shell.blocks,), num_block_buffers=1
    ) as diff_loader:
        diff_loader.load(max_vram_bytes=diff_loader.min_vram_bytes)
        h = x
        for blk in stream_blocks(diff_shell.blocks, diff_loader):
            h = blk(h)
        h_ref = x
        for blk in diff_ref.blocks:
            h_ref = blk(h_ref)
        torch.testing.assert_close(h, h_ref)

    # Preserved KV survived intact and LLM reloads bit-exact while releasing host slabs!
    assert kv.ram_bytes == expected_kv_bytes
    kv.load()
    assert kv.ram_bytes == 0 and kv.pinned_ram_bytes == 0 and kv.pageable_ram_bytes == 0
    torch.testing.assert_close(kv.views["k"], k_ref)
    torch.testing.assert_close(kv.views["v"], v_ref)
    kv.unload()


def test_state_cache_fake_cuda_offload_and_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm runtime required for FakeTensorMode cuda:0 tracing")
    fields = _trellis_entry_fields(kv_heads=2, head_dim=128, page_tokens=16)
    rt = GpuRuntime.create_auto()

    with FakeTensorMode():
        probe = StateCache(fields, max_entries=32, max_active=4, device="cuda:0", runtime=rt)
        min_b, full_b = probe.min_vram_bytes, probe.full_vram_bytes
        assert min_b < full_b
        probe.load(max_vram_bytes=None)
        full_view = next(iter(probe.views.values()))
        probe.load(max_vram_bytes=full_b)
        assert not probe.is_offloaded and probe.vram_bytes == full_b and next(iter(probe.views.values())) is full_view

        probe.load(max_vram_bytes=full_b - 1)
        assert probe.is_offloaded and probe.vram_bytes <= full_b - 1
        off_slots_hi, off_view_hi = probe.num_vram_slots, next(iter(probe.views.values()))
        probe.load(max_vram_bytes=full_b - 1)
        assert next(iter(probe.views.values())) is off_view_hi

        real_empty, pinned_empty_calls = torch.empty, 0

        def _count_pinned_empty(*args: object, **kwargs: object) -> torch.Tensor:
            nonlocal pinned_empty_calls
            if kwargs.get("pin_memory"):
                pinned_empty_calls += 1
            return real_empty(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(torch, "empty", _count_pinned_empty)
        probe.load(max_vram_bytes=min_b)
        assert pinned_empty_calls == 0 and probe.is_offloaded and probe.num_vram_slots < off_slots_hi
        probe.load(max_vram_bytes=None)
        assert pinned_empty_calls == 0 and not probe.is_offloaded and probe.vram_bytes == full_b
        monkeypatch.undo()
        probe.unload()
        assert not probe.is_loaded and probe.vram_bytes == 0 and probe.ram_bytes == 0

        off = StateCache(fields, max_entries=32, max_active=4, device="cuda:0", runtime=rt)
        with pytest.raises(ValueError, match="below minimum required"):
            off.load(max_vram_bytes=64)
        mid = full_b // 2
        off.load(max_vram_bytes=mid)
        assert off.is_offloaded and off.vram_bytes <= mid and off.num_vram_slots < 32 and off.ram_bytes == 0
        assert TrellisKVPagePool.from_tensors(**off.views, head_dim=128).num_pages == off.num_vram_slots
        staging = off.allocate_buffer(num_entries=2)
        off.put(torch.tensor([0, 1], dtype=torch.int32, device="cuda:0"), staging)
        slots = off.fetch(torch.tensor([0, 1, -1], dtype=torch.int32, device="cuda:0"))
        assert slots.shape == (3,) and slots.dtype is torch.int32
        off.delete([0])
        off.delete(torch.tensor([1, -1], dtype=torch.int32, device="cuda:0"))
        off.reset()
        off.unload()


def test_state_cache_meta_resize_and_unload() -> None:
    fields = _trellis_entry_fields(kv_heads=2, head_dim=128, page_tokens=16)
    meta_cache = StateCache(fields, max_entries=32, max_active=4, device="meta")
    assert StateCache.compute_entry_bytes(fields) == meta_cache.entry_bytes
    meta_cache.load(max_vram_bytes=None)
    assert meta_cache.is_loaded and not meta_cache.is_offloaded
    meta_cache.delete([0, 2])
    meta_cache.delete(torch.empty((2,), dtype=torch.int32, device="meta"))
    meta_cache.load(max_vram_bytes=meta_cache.full_vram_bytes // 2)
    assert meta_cache.is_offloaded
    meta_cache.delete([1, 3])
    meta_cache.delete(torch.empty((2,), dtype=torch.int32, device="meta"))
    meta_cache.load(max_vram_bytes=meta_cache.min_vram_bytes)
    assert meta_cache.is_offloaded
    meta_cache.unload(preserve=True)
    assert not meta_cache.is_loaded and meta_cache.vram_bytes == 0 and meta_cache.ram_bytes == 0
    meta_cache.delete([0])
    meta_cache.delete(torch.empty((1,), dtype=torch.int32, device="meta"))
    meta_cache.unload()
    meta_cache.load(max_vram_bytes=None)
    assert meta_cache.is_loaded and not meta_cache.is_offloaded
    meta_cache.unload()


def test_state_cache_entry_bytes_for_cpu() -> None:
    plain = {"k": ((2, 16, 32), torch.bfloat16), "v": ((2, 16, 32), torch.bfloat16)}
    unaligned = {"a": ((3,), torch.uint8), "b": ((5,), torch.float16)}
    scalar = {"s": ((), torch.float32)}
    trellis = _trellis_entry_fields(kv_heads=2, head_dim=128, page_tokens=16, key_bpw=4, value_bpw=4)

    for fields in (plain, unaligned, scalar, trellis):
        cache = StateCache(fields, max_entries=8, max_active=1, device="meta")
        assert StateCache.compute_entry_bytes(fields) == cache.entry_bytes
    assert StateCache.compute_entry_bytes(unaligned) == 128
    assert StateCache.compute_entry_bytes(scalar) == 64

    with pytest.raises(TypeError, match="Mapping"):
        StateCache.compute_entry_bytes(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one field"):
        StateCache.compute_entry_bytes({})
    with pytest.raises(ValueError, match="non-empty str"):
        StateCache.compute_entry_bytes({"": ((2,), torch.float32)})
    with pytest.raises(TypeError, match=r"torch\.dtype"):
        StateCache.compute_entry_bytes({"k": ((2,), "float32")})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match=r"2-tuple.*1-tuple"):
        StateCache.compute_entry_bytes({"k": (torch.float32,)})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match=r"2-tuple.*list"):
        StateCache.compute_entry_bytes({"k": [(2,), torch.float32]})  # type: ignore[dict-item]
    for bad_shape in (4, "2", b"\x02", bytearray(b"\x02"), memoryview(b"\x02")):
        with pytest.raises(TypeError, match="Sequence"):
            StateCache.compute_entry_bytes({"k": (bad_shape, torch.float32)})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="must be an int"):
        StateCache.compute_entry_bytes({"k": ((True,), torch.float32)})
    with pytest.raises(ValueError, match="must be >= 1"):
        StateCache.compute_entry_bytes({"k": ((0,), torch.float32)})


def test_state_cache_delete_all_vram_unloaded_and_validation_cpu() -> None:
    torch.manual_seed(55)
    fields = {"k": ((2, 16, 32), torch.bfloat16), "v": ((2, 16, 32), torch.bfloat16)}
    k_all = torch.randn((8, 2, 16, 32), dtype=torch.bfloat16)
    v_all = torch.randn((8, 2, 16, 32), dtype=torch.bfloat16)
    cache = StateCache(fields, max_entries=8, max_active=4, device="cpu").load()
    cache.put(torch.arange(6, dtype=torch.int32), {"k": k_all[:6], "v": v_all[:6]})

    # Empty / absent / duplicate / sentinel deletes in all-VRAM mode (including under inference_mode).
    cache.delete([])
    cache.delete(torch.empty((0,), dtype=torch.int32))
    cache.delete([7])  # unwritten no-op
    with torch.inference_mode():
        cache.delete([1, 3, 1])
        cache.delete(torch.tensor([[-1, 4, 99, 4]], dtype=torch.int32))

    # unload(preserve=True) saves ONLY remaining live entries {0, 2, 5}.
    cache.unload(preserve=True)
    assert cache.ram_bytes == 3 * cache.entry_bytes

    # Delete while unloaded removes preserved host entries directly.
    cache.delete([2])
    assert cache.ram_bytes == 2 * cache.entry_bytes
    cache.delete(torch.tensor([5, -1, 99], dtype=torch.int32))
    assert cache.ram_bytes == cache.entry_bytes

    # Reload into all-VRAM restores only entry 0; re-unloading preserves only entry 0.
    cache.load()
    assert cache.ram_bytes == 0 and cache.pageable_ram_bytes == 0
    torch.testing.assert_close(cache.views["k"][0], k_all[0])
    torch.testing.assert_close(cache.views["v"][0], v_all[0])
    cache.unload(preserve=True)
    assert cache.ram_bytes == cache.entry_bytes

    # Validation checks (bad container types, non-int/bool elements, OOB sequences, bad tensors).
    for bad in ("01", b"01", bytearray(b"\x00"), memoryview(b"\x00"), 0, None, {0}):
        with pytest.raises(TypeError, match="Sequence"):
            cache.delete(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        cache.delete([True])
    with pytest.raises(ValueError, match="out of range"):
        cache.delete([-1])
    with pytest.raises(ValueError, match="out of range"):
        cache.delete([8])
    with pytest.raises(ValueError, match="dtype int32 or int64"):
        cache.delete(torch.tensor([0], dtype=torch.float32))
    with pytest.raises(ValueError, match="must be on cpu"):
        cache.delete(torch.empty((1,), dtype=torch.int32, device="meta"))
    assert cache.ram_bytes == cache.entry_bytes
    cache.unload()


# --- Live GPU (NVIDIA CUDA / AMD ROCm) Hardware Tests -----------------------


def _populate_trellis_pages(
    cache: StateCache,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    head_dim: int,
) -> tuple[TrellisKVPagePool, StateBuffer]:
    pool = TrellisKVPagePool.from_tensors(**cache.views, head_dim=head_dim)
    staging = cache.allocate_buffer(num_entries=1)
    stage_pool = TrellisKVPagePool.from_tensors(**staging.views, head_dim=head_dim)
    zero_slot = torch.tensor([0], dtype=torch.int32, device=cache.device)
    for pid in range(int(k_all.shape[0])):
        pid_t = torch.tensor([pid], dtype=torch.int32, device=cache.device)
        freeze_trellis_kv_pages_(k_all[pid : pid + 1], v_all[pid : pid + 1], stage_pool, zero_slot)
        cache.put(pid_t, staging)
    return pool, staging


@GPU
def test_gpu_state_cache_exclusive_invariant_and_scratch_retention() -> None:
    """Prove exclusive residency: 0 host RAM for VRAM entries, promotion deletes host copy, scratch retains it."""
    device = torch.device("cuda:0")
    torch.manual_seed(111)
    max_entries = 16
    fields = {"k": ((2, 16, 64), torch.bfloat16), "v": ((2, 16, 64), torch.bfloat16)}
    k_all = torch.randn((max_entries, 2, 16, 64), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((max_entries, 2, 16, 64), dtype=torch.bfloat16, device=device)

    # 1. Offloaded cache with num_resident > 0: strictly exclusive VRAM <-> owned host slabs!
    cache = StateCache(fields, max_entries=max_entries, max_active=2, device=device)
    cache.load(max_vram_bytes=cache.full_vram_bytes // 2)
    assert cache.is_offloaded
    num_res = cache.num_vram_slots - cache.max_active
    assert num_res > 0 and num_res < max_entries

    with torch.inference_mode():
        # Fill resident VRAM slots -> ZERO logical host bytes used!
        for i in range(num_res):
            cache.put(
                torch.tensor([i], dtype=torch.int32, device=device),
                {"k": k_all[i : i + 1], "v": v_all[i : i + 1]},
            )
        torch.cuda.synchronize(device)
        assert cache.ram_bytes == 0

        # Overflow remaining pages -> exact (max_entries - num_res) entries live in host slabs!
        for i in range(num_res, max_entries):
            cache.put(
                torch.tensor([i], dtype=torch.int32, device=device),
                {"k": k_all[i : i + 1], "v": v_all[i : i + 1]},
            )
        torch.cuda.synchronize(device)
        expected_spilled = (max_entries - num_res) * cache.entry_bytes
        assert cache.ram_bytes == expected_spilled

        # Repeatedly fetch host-resident pages -> promotions delete from host via promoted_flags,
        # while evictions insert victims into host, keeping total host occupancy strictly constant!
        for probe in ([0, 1], [max_entries - 2, max_entries - 1], [0, max_entries - 1], [3, 7]):
            pids = torch.tensor(probe, dtype=torch.int32, device=device)
            slots = cache.fetch(pids).to(torch.int64)
            torch.cuda.synchronize(device)
            idx = pids.to(torch.int64)
            torch.testing.assert_close(cache.views["k"].index_select(0, slots), k_all.index_select(0, idx))
            torch.testing.assert_close(cache.views["v"].index_select(0, slots), v_all.index_select(0, idx))
            assert cache.ram_bytes == expected_spilled

    cache.unload()
    assert cache.ram_bytes == 0 and cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes == 0

    # 2. Scratch-only mode (`min_vram_bytes`, num_resident == 0): fetch lands in scratch -> host retains!
    scratch_cache = StateCache(fields, max_entries=max_entries, max_active=2, device=device)
    scratch_cache.load(max_vram_bytes=scratch_cache.min_vram_bytes)
    assert scratch_cache.num_vram_slots == scratch_cache.max_active
    with torch.inference_mode():
        for i in range(4):
            scratch_cache.put(
                torch.tensor([i], dtype=torch.int32, device=device),
                {"k": k_all[i : i + 1], "v": v_all[i : i + 1]},
            )
        torch.cuda.synchronize(device)
        assert scratch_cache.ram_bytes == 4 * scratch_cache.entry_bytes

        # Fetch the same pages twice into scratch slots -> promoted_flags==0 keeps all 4 entries in host!
        for _ in range(2):
            pids = torch.tensor([0, 3], dtype=torch.int32, device=device)
            slots = scratch_cache.fetch(pids).to(torch.int64)
            torch.cuda.synchronize(device)
            idx = pids.to(torch.int64)
            torch.testing.assert_close(scratch_cache.views["k"].index_select(0, slots), k_all.index_select(0, idx))
            assert scratch_cache.ram_bytes == 4 * scratch_cache.entry_bytes
    scratch_cache.unload()
    assert scratch_cache.pinned_ram_bytes == 0 and scratch_cache.pageable_ram_bytes == 0


@GPU
def test_gpu_state_cache_offloaded_trellis_kv_with_live_tail_and_graph() -> None:
    """End-to-end StateCache (all-VRAM vs offloaded S3-FIFO) + TrellisKVPagePool + live BF16 tail."""
    device = torch.device("cuda:0")
    torch.manual_seed(101)
    max_entries, page_tokens, kv_heads, q_heads, head_dim = 32, 16, 2, 4, 128
    blocks_per_page = page_tokens // 4  # 4-token micro-blocks

    fields = _trellis_entry_fields(
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=page_tokens,
        key_bpw=4,
        value_bpw=4,
    )
    ref_cache = StateCache(fields, max_entries=max_entries, max_active=4, device=device).load(max_vram_bytes=None)
    tight_budget = ref_cache.full_vram_bytes // 3
    off_cache = StateCache(fields, max_entries=max_entries, max_active=4, device=device).load(
        max_vram_bytes=tight_budget
    )
    assert not ref_cache.is_offloaded and off_cache.is_offloaded
    assert off_cache.num_vram_slots < max_entries and off_cache.vram_bytes <= tight_budget

    k_all, v_all = (
        torch.randn((max_entries, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device),
        torch.randn((max_entries, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device),
    )
    tail_k, tail_v = (
        torch.randn((1, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device),
        torch.randn((1, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device),
    )
    tail_len, q = (
        torch.tensor([7], dtype=torch.int32, device=device),
        torch.randn((1, 1, q_heads, head_dim), dtype=torch.bfloat16, device=device),
    )
    num_entries_t, num_blocks = (
        torch.tensor([max_entries], dtype=torch.int32, device=device),
        torch.tensor([[4]], dtype=torch.int32, device=device),
    )

    with torch.inference_mode():
        ref_pool, _ = _populate_trellis_pages(ref_cache, k_all, v_all, head_dim)
        off_pool, off_staging = _populate_trellis_pages(off_cache, k_all, v_all, head_dim)
        assert (off_cache.slot_map < 0).any().item()

        def _decode(pool: TrellisKVPagePool, cache: StateCache, block_ids: torch.Tensor) -> torch.Tensor:
            return trellis_attention(
                q,
                pool,
                cache.slot_map.unsqueeze(0),
                num_pages=num_entries_t,
                block_indices=block_ids,
                num_blocks=num_blocks,
                block_tokens=4,
                tail_key=tail_k,
                tail_value=tail_v,
                tail_len=tail_len,
            )

        for chosen_pages in ([0, 2, 30, 31], [1, 5, 14, 29], [0, 1, 2, 3]):
            page_ids = torch.tensor(chosen_pages, dtype=torch.int32, device=device)
            block_ids = torch.tensor(
                [[[p * blocks_per_page + (i % blocks_per_page) for i, p in enumerate(chosen_pages)]]],
                dtype=torch.int32,
                device=device,
            )
            ref_cache.fetch(page_ids)
            off_cache.fetch(page_ids)
            assert torch.equal(_decode(off_pool, off_cache, block_ids), _decode(ref_pool, ref_cache, block_ids))

        put_id_buf = torch.tensor([-1], dtype=torch.int32, device=device)
        fetch_pages_buf = torch.tensor([0, 3, 17, 31], dtype=torch.int32, device=device)
        block_ids_buf = (fetch_pages_buf * blocks_per_page).reshape(1, 1, -1).contiguous()
        out_buf = torch.empty((1, 1, q_heads, head_dim), dtype=torch.bfloat16, device=device)

        def _graph_step() -> None:
            off_cache.put(put_id_buf, off_staging)
            off_cache.fetch(fetch_pages_buf)
            out_buf.copy_(_decode(off_pool, off_cache, block_ids_buf))

        _graph_step()
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _graph_step()

        for chosen_pages in ([0, 4, 12, 28], [2, 9, 21, 31], [0, 1, 15, 30]):
            fetch_pages_buf.copy_(torch.tensor(chosen_pages, dtype=torch.int32, device=device))
            block_ids_buf.copy_((fetch_pages_buf * blocks_per_page).reshape(1, 1, -1))
            g.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(out_buf, _decode(ref_pool, ref_cache, block_ids_buf))

        off_cache.reset()
        assert (off_cache.slot_map == -1).all().item() and off_cache.ram_bytes == 0

    ref_cache.unload()
    off_cache.unload()


@GPU
def test_gpu_state_cache_preserve_across_vram_and_offload_modes() -> None:
    """Verify unload(preserve=True/False) and load() restore across all VRAM/offload transitions."""
    device = torch.device("cuda:0")
    torch.manual_seed(202)
    max_entries, page_tokens, kv_heads, q_heads, head_dim = 24, 16, 2, 4, 128
    fields = _trellis_entry_fields(
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=page_tokens,
        key_bpw=4,
        value_bpw=4,
    )
    k_all = torch.randn((max_entries, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((max_entries, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    tail_k = torch.randn((1, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    tail_v = torch.randn((1, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    tail_len = torch.tensor([5], dtype=torch.int32, device=device)
    q = torch.randn((1, 1, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    num_entries_t = torch.tensor([max_entries], dtype=torch.int32, device=device)
    num_blocks = torch.tensor([[4]], dtype=torch.int32, device=device)
    chosen = [0, 7, 15, 23]
    page_ids = torch.tensor(chosen, dtype=torch.int32, device=device)
    block_ids = torch.tensor([[[p * (page_tokens // 4) for p in chosen]]], dtype=torch.int32, device=device)

    def _run_decode(cache: StateCache) -> torch.Tensor:
        with torch.inference_mode():
            pool = TrellisKVPagePool.from_tensors(**cache.views, head_dim=head_dim)
            cache.fetch(page_ids)
            return trellis_attention(
                q,
                pool,
                cache.slot_map.unsqueeze(0),
                num_pages=num_entries_t,
                block_indices=block_ids,
                num_blocks=num_blocks,
                block_tokens=4,
                tail_key=tail_k,
                tail_value=tail_v,
                tail_len=tail_len,
            )

    with StateCache(fields, max_entries=max_entries, max_active=4, device=device).load(
        max_vram_bytes=None
    ) as ref_cache:
        tight = ref_cache.full_vram_bytes // 3
        with torch.inference_mode():
            _populate_trellis_pages(ref_cache, k_all, v_all, head_dim)
        expected = _run_decode(ref_cache)

        cache = StateCache(fields, max_entries=max_entries, max_active=4, device=device).load(max_vram_bytes=None)
        saved_bytes = cache.max_entries * cache.entry_bytes
        with torch.inference_mode():
            _populate_trellis_pages(cache, k_all, v_all, head_dim)

        # Exercise all 4 unload(preserve=True) -> load transitions (including under inference_mode):
        # all-VRAM -> all-VRAM, all-VRAM -> offloaded, offloaded -> offloaded, offloaded -> all-VRAM.
        for budget, expect_offload in (
            (None, False),
            (tight, True),
            (cache.min_vram_bytes, True),
            (None, False),
        ):
            with torch.inference_mode():
                cache.unload(preserve=True)
            assert not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == saved_bytes
            assert cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes >= saved_bytes
            cache.load(max_vram_bytes=budget)
            assert cache.is_offloaded is expect_offload
            assert cache.ram_bytes == (saved_bytes if expect_offload else 0)
            if expect_offload:
                assert cache.pinned_ram_bytes >= saved_bytes and cache.pageable_ram_bytes == 0
            if budget is not None:
                assert cache.vram_bytes <= budget
            assert torch.equal(_run_decode(cache), expected)
        cache.unload()


def _make_gpu_kv_cache(
    device: torch.device,
    seed: int,
    *,
    runtime: GpuRuntime | None = None,
    max_pinned_bytes: int | None = None,
    max_pageable_bytes: int | None = None,
) -> tuple[StateCache, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    fields = {"k": ((2, 16, 64), torch.bfloat16), "v": ((2, 16, 64), torch.bfloat16)}
    k_all = torch.randn((24, 2, 16, 64), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((24, 2, 16, 64), dtype=torch.bfloat16, device=device)
    cache = StateCache(
        fields,
        max_entries=24,
        max_active=4,
        device=device,
        runtime=runtime,
        max_pinned_bytes=max_pinned_bytes,
        max_pageable_bytes=max_pageable_bytes,
    ).load(max_vram_bytes=None)
    cache.put(torch.arange(24, dtype=torch.int32, device=device), {"k": k_all, "v": v_all})
    return cache, k_all, v_all


def _assert_gpu_pages(
    cache: StateCache,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    probe: tuple[int, ...] = (0, 7, 15, 23),
) -> None:
    probe_ids = torch.tensor(probe, dtype=torch.int32, device=cache.device)
    slots = cache.fetch(probe_ids).to(torch.int64)
    idx = probe_ids.to(torch.int64)
    torch.testing.assert_close(cache.views["k"].index_select(0, slots), k_all.index_select(0, idx))
    torch.testing.assert_close(cache.views["v"].index_select(0, slots), v_all.index_select(0, idx))


@GPU
def test_gpu_state_cache_live_resize_and_discard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify live resize across all modes uses owned slabs (zero torch pin_memory) and discards cleanly."""
    device = torch.device("cuda:0")
    cache, k_all, v_all = _make_gpu_kv_cache(device, seed=203)
    tight = cache.full_vram_bytes // 3
    saved_bytes = cache.max_entries * cache.entry_bytes
    real_empty = torch.empty
    pinned_empty_calls = 0

    def _track_pinned_empty(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal pinned_empty_calls
        if kwargs.get("pin_memory"):
            pinned_empty_calls += 1
        return real_empty(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "empty", _track_pinned_empty)
    with torch.inference_mode():
        for budget, expect_offload in ((tight, True), (cache.min_vram_bytes, True), (tight, True), (None, False)):
            cache.load(max_vram_bytes=budget)
            assert cache.is_offloaded is expect_offload and pinned_empty_calls == 0
            _assert_gpu_pages(cache, k_all, v_all)

    # Default unload() (preserve=False) clears VRAM + owned host slabs cleanly.
    cache.load(max_vram_bytes=tight)
    cache.unload()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == 0
    assert cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes == 0
    monkeypatch.undo()

    cache.load(max_vram_bytes=None)
    cache.put(torch.arange(24, dtype=torch.int32, device=device), {"k": k_all, "v": v_all})
    cache.unload(preserve=True)
    assert cache.ram_bytes == saved_bytes and cache.pinned_ram_bytes == 0
    cache.unload(preserve=False)
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == 0
    assert cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes == 0


@GPU
def test_gpu_state_cache_live_resize_oom_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify host OOM keeps all-VRAM intact and VRAM OOM preserves live pages in pageable host RAM."""
    device = torch.device("cuda:0")
    rt = GpuRuntime.create_auto()

    # 1. Host capacity OOM during all-VRAM -> offloaded leaves all-VRAM cache intact.
    tiny_cache, k_tiny, v_tiny = _make_gpu_kv_cache(
        device, seed=204, runtime=rt, max_pinned_bytes=0, max_pageable_bytes=0
    )
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        tiny_cache.load(max_vram_bytes=tiny_cache.full_vram_bytes // 3)
    assert tiny_cache.is_loaded and not tiny_cache.is_offloaded and tiny_cache.ram_bytes == 0
    _assert_gpu_pages(tiny_cache, k_tiny, v_tiny)
    tiny_cache.unload()

    # 2. VRAM OOM during live resize preserves all 24 entries in pageable host RAM for later reload.
    cache, k_all, v_all = _make_gpu_kv_cache(device, seed=205, runtime=rt)
    tight = cache.full_vram_bytes // 3
    saved_bytes = cache.max_entries * cache.entry_bytes
    real_empty = torch.empty

    def _fail_gpu_empty(*args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") == device:
            raise RuntimeError("VRAM OOM")
        return real_empty(*args, **kwargs)  # type: ignore[arg-type]

    cache.load(max_vram_bytes=tight)
    _assert_gpu_pages(cache, k_all, v_all)
    monkeypatch.setattr(torch, "empty", _fail_gpu_empty)
    with pytest.raises(RuntimeError, match="VRAM OOM"):
        cache.load(max_vram_bytes=None)
    monkeypatch.undo()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == saved_bytes
    assert cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes >= saved_bytes
    cache.load(max_vram_bytes=tight)
    _assert_gpu_pages(cache, k_all, v_all)

    monkeypatch.setattr(torch, "empty", _fail_gpu_empty)
    with pytest.raises(RuntimeError, match="VRAM OOM"):
        cache.load(max_vram_bytes=cache.min_vram_bytes)
    monkeypatch.undo()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.ram_bytes == saved_bytes
    assert cache.pinned_ram_bytes == 0
    cache.load(max_vram_bytes=None)
    assert cache.ram_bytes == 0
    _assert_gpu_pages(cache, k_all, v_all)
    cache.unload()


@GPU
def test_gpu_llm_kv_preserve_releases_pinned_and_diffusion_model_loader(tmp_path: Path) -> None:
    """Live GPU LLM<->Diffusion handoff: unloaded KV releases pinned RAM to pageable and reloads cleanly."""
    device = torch.device("cuda:0")
    torch.manual_seed(209)
    rt = GpuRuntime.create_auto()
    store = HostStore(rt, max_pinned_bytes=2 << 20, max_pageable_bytes=8 << 20, chunk_bytes=1 << 20)
    # 16 pages * 64 KiB = 1 MiB KV state
    kv_fields = {"k": ((2, 16, 512), torch.bfloat16), "v": ((2, 16, 512), torch.bfloat16)}
    k_ref = torch.randn((16, 2, 16, 512), dtype=torch.bfloat16, device=device)
    v_ref = torch.randn((16, 2, 16, 512), dtype=torch.bfloat16, device=device)
    kv = StateCache(kv_fields, max_entries=16, max_active=4, device=device, runtime=rt).load(max_vram_bytes=None)
    kv.put(torch.arange(16, dtype=torch.int32, device=device), {"k": k_ref, "v": v_ref})
    kv.unload(preserve=True)
    assert kv.ram_bytes == 16 * kv.entry_bytes
    assert kv.pinned_ram_bytes == 0 and kv.pageable_ram_bytes >= kv.ram_bytes

    class _Diff(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(512, 512, bias=False) for _ in range(4)])  # 4 * 1 MiB

    diff_ref = _Diff()
    ckpt = tmp_path / "gpu_diff.safetensors"
    save_file({k: v.detach().cpu() for k, v in diff_ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    x = torch.randn((2, 512), dtype=torch.float32, device=device)
    with torch.device("meta"):
        diff_shell = _Diff()
    with (
        ModelLoader(
            diff_shell, idx, store=store, device=device, offload_blocks=(diff_shell.blocks,), num_block_buffers=2
        ) as diff_loader,
        torch.inference_mode(),
    ):
        diff_loader.load(max_vram_bytes=diff_loader.min_vram_bytes)
        h = x
        for blk in stream_blocks(diff_shell.blocks, diff_loader):
            h = blk(h)
        h_ref = x
        diff_gpu = diff_ref.to(device)
        for blk in diff_gpu.blocks:
            h_ref = blk(h_ref)
        torch.testing.assert_close(h, h_ref, rtol=1e-4, atol=1e-4)

    # Reload LLM KV offloaded -> promotes pageable slabs to mapped pinned slabs cleanly!
    kv.load(max_vram_bytes=kv.full_vram_bytes // 2)
    assert kv.pinned_ram_bytes >= 16 * kv.entry_bytes and kv.pageable_ram_bytes == 0
    _assert_gpu_pages(kv, k_ref, v_ref, probe=(0, 5, 11, 15))
    kv.load(max_vram_bytes=None)
    assert kv.ram_bytes == 0 and kv.pinned_ram_bytes == 0 and kv.pageable_ram_bytes == 0
    assert torch.equal(kv.views["k"], k_ref) and torch.equal(kv.views["v"], v_ref)
    kv.unload()


@GPU
def test_gpu_state_cache_compile_fullgraph() -> None:
    """Verify offloaded StateCache put + fetch traces cleanly under torch.compile(fullgraph=True)."""
    device = torch.device("cuda:0")
    fields = {"k": ((2, 16, 64), torch.bfloat16), "v": ((2, 16, 64), torch.bfloat16)}
    cache = StateCache(fields, max_entries=16, max_active=2, device=device)
    cache.load(max_vram_bytes=cache.full_vram_bytes // 2)
    assert cache.is_offloaded
    staging = cache.allocate_buffer(num_entries=1)

    @torch.compile(fullgraph=True)
    def _step(pid: torch.Tensor, fetch_ids: torch.Tensor) -> torch.Tensor:
        cache.put(pid, staging)
        slots = cache.fetch(fetch_ids)
        return cache.views["k"].index_select(0, slots.to(torch.int64))

    with torch.inference_mode():
        for i in range(6):
            staging.views["k"].fill_(float(i + 1))
            staging.views["v"].fill_(float(-(i + 1)))
            gathered_k = _step(
                torch.tensor([i], dtype=torch.int32, device=device),
                torch.tensor([0, i], dtype=torch.int32, device=device),
            )
            exp0 = torch.full((2, 16, 64), 1.0, dtype=torch.bfloat16, device=device)
            expi = torch.full((2, 16, 64), float(i + 1), dtype=torch.bfloat16, device=device)
            torch.testing.assert_close(gathered_k[0], exp0)
            torch.testing.assert_close(gathered_k[1], expi)
    # Only the 6 written pages are saved on unload(preserve=True)!
    cache.unload(preserve=True)
    assert cache.vram_bytes == 0 and cache.ram_bytes == 6 * cache.entry_bytes
    cache.load(max_vram_bytes=None)
    assert cache.ram_bytes == 0
    torch.testing.assert_close(
        cache.views["k"][5],
        torch.full((2, 16, 64), 6.0, dtype=torch.bfloat16, device=device),
    )
    cache.unload()


@GPU
def test_gpu_state_cache_cuda_graph_replay_and_admit_false_survive_unload() -> None:
    """Pages written only via CUDAGraph.replay() after reset() or put(admit=False) survive unload(preserve=True)."""
    device = torch.device("cuda:0")
    fields = {"k": ((2, 16, 64), torch.bfloat16), "v": ((2, 16, 64), torch.bfloat16)}
    cache = StateCache(fields, max_entries=16, max_active=2, device=device, max_pageable_bytes=0)
    cache.load(max_vram_bytes=cache.full_vram_bytes // 2)
    assert cache.is_offloaded
    staging = cache.allocate_buffer(num_entries=1)
    put_id = torch.tensor([0], dtype=torch.int32, device=device)

    with torch.inference_mode():
        staging.views["k"].fill_(3.0)
        staging.views["v"].fill_(-3.0)
        cache.put(put_id, staging, admit=False)
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cache.put(put_id, staging, admit=False)

        # Reset clears state while keeping pre-reserved pinned slabs warm, then replay writes page 5!
        cache.reset()
        put_id.fill_(5)
        staging.views["k"].fill_(7.5)
        staging.views["v"].fill_(-7.5)
        g.replay()
        torch.cuda.synchronize(device)

    cache.unload(preserve=True)
    assert cache.vram_bytes == 0 and cache.ram_bytes == cache.entry_bytes
    cache.load(max_vram_bytes=None)
    assert cache.ram_bytes == 0
    torch.testing.assert_close(
        cache.views["k"][5],
        torch.full((2, 16, 64), 7.5, dtype=torch.bfloat16, device=device),
    )
    torch.testing.assert_close(
        cache.views["v"][5],
        torch.full((2, 16, 64), -7.5, dtype=torch.bfloat16, device=device),
    )
    cache.unload()


@GPU
def test_gpu_multi_state_caches_independent_zero_pageable_pinned_slabs() -> None:
    """Two offloaded StateCaches with `max_pageable_bytes=0` own independent pinned slabs cleanly."""
    device = torch.device("cuda:0")
    torch.manual_seed(303)
    rt = GpuRuntime.create_auto()
    fields = {"k": ((2, 16, 512), torch.bfloat16), "v": ((2, 16, 512), torch.bfloat16)}  # 16 x 64 KiB = 1 MiB
    caches = [
        StateCache(
            fields,
            max_entries=16,
            max_active=4,
            device=device,
            runtime=rt,
            max_pinned_bytes=4 << 20,
            max_pageable_bytes=0,
        )
        for _ in range(2)
    ]
    try:
        for c in caches:
            c.load(max_vram_bytes=c.min_vram_bytes)
            assert c.is_offloaded
            assert c.pinned_ram_bytes >= 1 << 20 and c.pageable_ram_bytes == 0

        refs: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.inference_mode():
            for c in caches:
                k_ref = torch.randn((16, 2, 16, 512), dtype=torch.bfloat16, device=device)
                v_ref = torch.randn((16, 2, 16, 512), dtype=torch.bfloat16, device=device)
                refs.append((k_ref, v_ref))
                for i in range(16):
                    c.put(
                        torch.tensor([i], dtype=torch.int32, device=device),
                        {"k": k_ref[i : i + 1], "v": v_ref[i : i + 1]},
                    )
            torch.cuda.synchronize(device)
            for c, (k_ref, v_ref) in zip(caches, refs, strict=True):
                _assert_gpu_pages(c, k_ref, v_ref, probe=(0, 5, 10, 15))
    finally:
        for c in caches:
            c.unload()
    for c in caches:
        assert c.ram_bytes == 0 and c.pinned_ram_bytes == 0 and c.pageable_ram_bytes == 0


def _put_pages(cache: StateCache, k_all: torch.Tensor, v_all: torch.Tensor, page_ids: tuple[int, ...] | range) -> None:
    for idx in page_ids:
        cache.put(
            torch.tensor([idx], dtype=torch.int32, device=cache.device),
            {"k": k_all[idx : idx + 1], "v": v_all[idx : idx + 1]},
        )


@GPU
def test_gpu_state_cache_offloaded_delete_reclaims_vram_host_and_recycled_ids() -> None:
    """Verify delete() reclaims VRAM slots, host slabs, and recycled IDs without stale host copies."""
    device = torch.device("cuda:0")
    torch.manual_seed(404)
    max_entries = 16
    fields = {"k": ((2, 16, 512), torch.bfloat16), "v": ((2, 16, 512), torch.bfloat16)}
    k_all = torch.randn((max_entries, 2, 16, 512), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((max_entries, 2, 16, 512), dtype=torch.bfloat16, device=device)

    cache = StateCache(fields, max_entries=max_entries, max_active=2, device=device)
    cache.load(max_vram_bytes=cache.full_vram_bytes // 2)
    num_res = cache.num_vram_slots - cache.max_active
    assert cache.is_offloaded and 4 <= num_res <= max_entries - 5

    with torch.inference_mode():
        # 1. Reclaiming resident VRAM slots lets new puts reuse them with ZERO evictions to host!
        _put_pages(cache, k_all, v_all, range(num_res))
        torch.cuda.synchronize(device)
        cache.delete([0, 1])
        smap = cache.slot_map.detach().cpu().tolist()
        assert smap[0] == -1 and smap[1] == -1 and cache.ram_bytes == 0

        _put_pages(cache, k_all, v_all, (num_res, num_res + 1))
        torch.cuda.synchronize(device)
        assert cache.ram_bytes == 0

        # 2. Spill 3 pages into host slabs, then delete one host-resident and one VRAM-resident ID.
        live_ids = [*range(2, num_res + 5)]
        _put_pages(cache, k_all, v_all, range(num_res + 2, num_res + 5))
        torch.cuda.synchronize(device)
        assert cache.ram_bytes == 3 * cache.entry_bytes

        smap = cache.slot_map.detach().cpu().tolist()
        host_victim = next(i for i in live_ids if smap[i] < 0)
        vram_victim = next(i for i in live_ids if smap[i] >= 0)
        # Aliasing directory storage must fail closed without mutating host state.
        with pytest.raises(ValueError, match="alias"):
            cache.delete(cache.slot_map)
        assert cache.ram_bytes == 3 * cache.entry_bytes
        cache.delete(torch.tensor([[-1, host_victim, vram_victim, 999, host_victim]], dtype=torch.int32, device=device))
        live_ids = [i for i in live_ids if i not in (host_victim, vram_victim)]
        assert cache.ram_bytes == 2 * cache.entry_bytes and int(cache.slot_map[vram_victim].item()) == -1

        # 3. Recycle host_victim with new data: uses vacated VRAM slot, zero stale host entry!
        k_all[host_victim] = torch.randn((2, 16, 512), dtype=torch.bfloat16, device=device)
        v_all[host_victim] = torch.randn((2, 16, 512), dtype=torch.bfloat16, device=device)
        _put_pages(cache, k_all, v_all, (host_victim,))
        torch.cuda.synchronize(device)
        live_ids.append(host_victim)
        assert cache.ram_bytes == 2 * cache.entry_bytes
        _assert_gpu_pages(cache, k_all, v_all, probe=(host_victim,))

        # 4. unload(preserve=True) saves ONLY live entries; unloaded delete shrinks preserved state.
        cache.unload(preserve=True)
        assert cache.ram_bytes == len(live_ids) * cache.entry_bytes
        cache.delete([live_ids.pop()])
        assert cache.ram_bytes == len(live_ids) * cache.entry_bytes

        cache.load(max_vram_bytes=None)
        assert cache.ram_bytes == 0
        _assert_gpu_pages(cache, k_all, v_all, probe=tuple(live_ids))
    cache.unload()
    assert cache.pinned_ram_bytes == 0 and cache.pageable_ram_bytes == 0


@GPU
def test_gpu_state_cache_delete_warmup_and_tight_multiturn_recycling() -> None:
    """Verify delete() clears dummy warmup slots and keeps multi-turn recycled RAM bounded under tight budgets."""
    device = torch.device("cuda:0")
    torch.manual_seed(405)
    max_entries = 16
    fields = {"k": ((2, 16, 512), torch.bfloat16), "v": ((2, 16, 512), torch.bfloat16)}
    k_all = torch.randn((max_entries, 2, 16, 512), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((max_entries, 2, 16, 512), dtype=torch.bfloat16, device=device)

    # 1. Dummy warmup ID cleanup: fetching unwritten page 0 populates VRAM, and delete([0]) keeps it out of host.
    cache = StateCache(fields, max_entries=max_entries, max_active=2, device=device)
    cache.load(max_vram_bytes=cache.full_vram_bytes // 2)
    with torch.inference_mode():
        cache.put(torch.tensor([5], dtype=torch.int32, device=device), {"k": k_all[5:6], "v": v_all[5:6]})
        cache.fetch(torch.tensor([0], dtype=torch.int32, device=device))
        torch.cuda.synchronize(device)
        assert int(cache.slot_map[0].item()) >= 0
        cache.delete([0])
        assert int(cache.slot_map[0].item()) == -1
        cache.unload(preserve=True)
        assert cache.ram_bytes == cache.entry_bytes
    cache.unload()

    # 2. Multi-turn recycling under tight host RAM (512 KiB = 8 pages < 16 max_entries):
    #    pinned checkpoints (0, 1) stay intact while 10 turns rotate through all 14 other IDs.
    tight_cache = StateCache(
        fields,
        max_entries=max_entries,
        max_active=2,
        device=device,
        max_pinned_bytes=512 * 1024,
        max_pageable_bytes=0,
    )
    tight_cache.load(max_vram_bytes=tight_cache.min_vram_bytes)
    with torch.inference_mode():
        pinned = [0, 1]
        for pid in pinned:
            tight_cache.put(
                torch.tensor([pid], dtype=torch.int32, device=device),
                {"k": k_all[pid : pid + 1], "v": v_all[pid : pid + 1]},
            )
        pool = list(range(2, max_entries))
        for turn in range(10):
            turn_ids = [pool[(turn * 3 + j) % len(pool)] for j in range(3)]
            for tid in turn_ids:
                k_turn = torch.full((1, 2, 16, 512), float(turn + tid), dtype=torch.bfloat16, device=device)
                v_turn = torch.full((1, 2, 16, 512), float(-(turn + tid)), dtype=torch.bfloat16, device=device)
                tight_cache.put(torch.tensor([tid], dtype=torch.int32, device=device), {"k": k_turn, "v": v_turn})
            # Fetch two turn IDs into scratch slots; on turn 0 verify spill size, on subsequent
            # turns delete WITHOUT caller sync to prove delete() drains async GPU/mailbox work.
            tight_cache.fetch(torch.tensor(turn_ids[:2], dtype=torch.int32, device=device))
            if turn == 0:
                torch.cuda.synchronize(device)
                assert tight_cache.ram_bytes == (len(pinned) + len(turn_ids)) * tight_cache.entry_bytes
                assert all(int(tight_cache.slot_map[tid].item()) >= 0 for tid in turn_ids[:2])
            tight_cache.delete(turn_ids)
            assert tight_cache.ram_bytes == len(pinned) * tight_cache.entry_bytes
            assert all(int(tight_cache.slot_map[tid].item()) == -1 for tid in turn_ids)
        _assert_gpu_pages(tight_cache, k_all, v_all, probe=(0, 1))
    tight_cache.unload()
    assert tight_cache.pinned_ram_bytes == 0 and tight_cache.pageable_ram_bytes == 0


@GPU
def test_gpu_state_cache_entry_subrange_all_vram_and_offloaded() -> None:
    """Live GPU parity for multi-layer `entry_offset`/`num_entries` with duplicate-heavy IDs."""
    device = torch.device("cuda:0")
    torch.manual_seed(505)
    num_layers, pages_per_layer = 4, 8
    max_entries = num_layers * pages_per_layer
    fields = {"k": ((2, 16, 32), torch.bfloat16), "v": ((2, 16, 32), torch.bfloat16)}
    k_all = torch.randn((max_entries, 2, 16, 32), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((max_entries, 2, 16, 32), dtype=torch.bfloat16, device=device)

    all_vram = StateCache(fields, max_entries=max_entries, max_active=8, device=device).load()
    offloaded = StateCache(fields, max_entries=max_entries, max_active=8, device=device)
    offloaded.load(max_vram_bytes=offloaded.min_vram_bytes + 8 * offloaded.entry_bytes)
    assert not all_vram.is_offloaded and offloaded.is_offloaded

    try:
        with torch.inference_mode():
            # Populate all 4 layers using local IDs [0..8) + sentinels (-1, 8, 99) per layer.
            for layer in range(num_layers):
                offset = layer * pages_per_layer
                local_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, -1, 8], dtype=torch.int32, device=device)
                junk = torch.full((2, 2, 16, 32), -77.0, dtype=torch.bfloat16, device=device)
                src = {
                    "k": torch.cat((k_all[offset : offset + pages_per_layer], junk), dim=0),
                    "v": torch.cat((v_all[offset : offset + pages_per_layer], junk), dim=0),
                }
                all_vram.put(local_ids, src, entry_offset=offset, num_entries=pages_per_layer)
                offloaded.put(local_ids, src, entry_offset=offset, num_entries=pages_per_layer)

            # Duplicate-heavy 2D query (32 elements > max_active=8, > pages_per_layer=8) with OOB sentinels.
            dup_local = torch.tensor(
                [
                    [0, 3, 7, 0, 3, 7, -1, 8],
                    [7, 3, 0, 7, 3, 0, 1, 5],
                    [1, 5, 1, 5, 2, 6, 2, 6],
                    [4, 4, 4, 4, -1, 9, 0, 7],
                ],
                dtype=torch.int32,
                device=device,
            )
            valid_mask = (dup_local >= 0) & (dup_local < pages_per_layer)
            for layer in range(num_layers):
                offset = layer * pages_per_layer
                slots_ref = all_vram.fetch(dup_local, entry_offset=offset, num_entries=pages_per_layer)
                slots_off = offloaded.fetch(dup_local, entry_offset=offset, num_entries=pages_per_layer)
                assert torch.equal(slots_ref >= 0, valid_mask)
                assert torch.equal(slots_off >= 0, valid_mask)
                valid_ref = slots_ref[valid_mask].to(torch.int64)
                valid_off = slots_off[valid_mask].to(torch.int64)
                expected_global = (dup_local[valid_mask] + offset).to(torch.int64)
                torch.testing.assert_close(
                    all_vram.views["k"].index_select(0, valid_ref),
                    k_all.index_select(0, expected_global),
                )
                torch.testing.assert_close(
                    offloaded.views["k"].index_select(0, valid_off),
                    k_all.index_select(0, expected_global),
                )
                torch.testing.assert_close(
                    offloaded.views["v"].index_select(0, valid_off),
                    v_all.index_select(0, expected_global),
                )
    finally:
        all_vram.close()
        offloaded.close()
    assert offloaded.pinned_ram_bytes == 0 and offloaded.pageable_ram_bytes == 0


@GPU
def test_gpu_state_cache_2048_single_chunk_graph_swap() -> None:
    """Live GPU parity for 1-chunk 2048-entry HostMailbox swaps under CUDA/HIP Graph."""
    device = torch.device("cuda:0")
    torch.manual_seed(606)
    eb, max_entries, max_active = 2176, 4096, 2048
    big = StateCache({"k": ((eb,), torch.uint8)}, max_entries=max_entries, max_active=max_active, device=device)
    big.load(max_vram_bytes=big.min_vram_bytes + 1024 * big.entry_bytes)
    assert big.is_offloaded
    assert big._state is not None and big._state.mailbox is not None
    assert big._state.mailbox.max_entries == 2048
    num_res = big.num_vram_slots - max_active
    assert num_res > 256  # exercises promoted_flags past the legacy 256-bit mask limit
    expected_host_bytes = (max_entries - num_res) * big.entry_bytes
    ref = torch.randint(0, 251, (max_entries, eb), dtype=torch.uint8, device=device)
    try:
        with torch.inference_mode():
            for start in range(0, max_entries, max_active):
                ids = torch.arange(start, start + max_active, dtype=torch.int32, device=device)
                big.put(ids, {"k": ref[start : start + max_active]})
            big._state.mailbox.drain()
            assert big.ram_bytes == expected_host_bytes

            batch_a = torch.arange(0, max_active, dtype=torch.int32, device=device)
            batch_b = torch.arange(max_active, max_entries, dtype=torch.int32, device=device)
            slots_a = big.fetch(batch_a)
            assert torch.equal(big.views["k"].index_select(0, slots_a.to(torch.int64)), ref[:max_active])
            big._state.mailbox.drain()
            assert big.ram_bytes == expected_host_bytes
            slots_b = big.fetch(batch_b)
            assert torch.equal(big.views["k"].index_select(0, slots_b.to(torch.int64)), ref[max_active:])
            big._state.mailbox.drain()
            assert big.ram_bytes == expected_host_bytes

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g_slots_a = big.fetch(batch_a)
                g_slots_b = big.fetch(batch_b)
            g.replay()
            big._state.mailbox.drain()
            assert torch.equal(big.views["k"].index_select(0, g_slots_b.to(torch.int64)), ref[max_active:])
            assert g_slots_a.shape == (max_active,)
            assert big.ram_bytes == expected_host_bytes
    finally:
        big.close()
    assert big.pinned_ram_bytes == 0 and big.pageable_ram_bytes == 0


@GPU
def test_gpu_state_cache_duplicate_heavy_and_overflow_max_ops() -> None:
    """Live GPU parity for duplicate-heavy IDs (> max_active), empty/zero-count ranges, and max_ops capping."""
    device = torch.device("cuda:0")
    small = StateCache({"k": ((64,), torch.int32)}, max_entries=64, max_active=8, device=device)
    small.load(max_vram_bytes=small.min_vram_bytes + 16 * small.entry_bytes)
    assert small._state is not None and small._state.mailbox is not None
    num_res = small.num_vram_slots - small.max_active
    expected_host_bytes = (64 - num_res) * small.entry_bytes
    ref_small = torch.arange(64 * 64, dtype=torch.int32, device=device).reshape(64, 64)
    try:
        with torch.inference_mode():
            small.put(torch.arange(64, dtype=torch.int32, device=device), {"k": ref_small})
            small._state.mailbox.drain()
            assert small.ram_bytes == expected_host_bytes

            dup_8 = torch.tensor(
                [[0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, -1]] * 4,
                dtype=torch.int32,
                device=device,
            )
            slots = small.fetch(dup_8)
            valid = dup_8 >= 0
            assert torch.equal(slots >= 0, valid)
            assert torch.equal(
                small.views["k"].index_select(0, slots[valid].to(torch.int64)),
                ref_small.index_select(0, dup_8[valid].to(torch.int64)),
            )

            host_only = [i for i in range(64) if int(small.slot_map[i].item()) < 0][:12]
            assert len(host_only) == 12
            over_q = torch.tensor(host_only, dtype=torch.int32, device=device)
            over_slots = small.fetch(over_q)
            mapped = over_slots >= 0
            assert int(mapped.sum().item()) == 8
            assert torch.equal(
                small.views["k"].index_select(0, over_slots[mapped].to(torch.int64)),
                ref_small.index_select(0, over_q[mapped].to(torch.int64)),
            )

            # Empty IDs and zero-count subrange clear scratch cleanly without waking HostMailbox.
            empty_slots = small.fetch(torch.empty((0,), dtype=torch.int32, device=device))
            assert empty_slots.shape == (0,) and empty_slots.dtype is torch.int32
            zero_range = small.fetch(torch.tensor([0, 1], dtype=torch.int32, device=device), num_entries=0)
            assert zero_range.tolist() == [-1, -1]
            small.put(torch.tensor([0, 1], dtype=torch.int32, device=device), {"k": ref_small[:2]}, num_entries=0)
            small._state.mailbox.drain()
            assert small.ram_bytes == expected_host_bytes
    finally:
        small.close()
    assert small.pinned_ram_bytes == 0 and small.pageable_ram_bytes == 0


def test_state_cache_cpu_ignores_max_pinned_bytes_when_runtime_is_none() -> None:
    """`device='cpu'` (`runtime=None`) ignores `max_pinned_bytes` in `_max_host_entries`."""
    import mmap

    entry_bytes = 64
    page = mmap.PAGESIZE
    cache = StateCache(
        {"k": ((16,), torch.float32)},
        max_entries=256,
        max_active=16,
        device="cpu",
        max_pinned_bytes=64 * page,
        max_pageable_bytes=page,
    )
    try:
        expected_pageable = page // entry_bytes
        assert cache.runtime is None
        assert cache._max_host_entries == expected_pageable
        cache.load()
        ids = torch.arange(expected_pageable + 1, dtype=torch.int32)
        cache.put(ids, {"k": torch.ones((expected_pageable + 1, 16), dtype=torch.float32)})
        with pytest.raises(RuntimeError, match="host RAM capacity exhausted"):
            cache.unload(preserve=True)
        # Capacity check rejected upfront before inserting any partial batch into HostStateMap.
        assert cache.ram_bytes == 0
    finally:
        cache.close()


def test_state_cache_validates_mailbox_before_planning_without_duplicate_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offloaded `put()`/`fetch()` validate mailbox status once before mutating `SlotDirectory`."""
    import piper_loader.state_cache as sc_mod

    fields = {"k": ((2, 16, 32), torch.bfloat16)}
    cache = StateCache(fields, max_entries=32, max_active=4, device="meta")
    cache.load(max_vram_bytes=cache.min_vram_bytes)
    try:
        assert cache.is_offloaded and cache._state is not None and hasattr(cache._state, "mailbox")
        events: list[str] = []
        fail_validate = False

        def _validate() -> None:
            events.append("validate")
            if fail_validate:
                raise RuntimeError("latched mailbox fault")

        real_plan_put = sc_mod.cache_plan_put_
        real_plan_fetch = sc_mod.cache_plan_fetch_

        def _wrap_put(*args: object, **kwargs: object) -> object:
            events.append("plan_put")
            return real_plan_put(*args, **kwargs)  # type: ignore[arg-type]

        def _wrap_fetch(*args: object, **kwargs: object) -> object:
            events.append("plan_fetch")
            return real_plan_fetch(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(cache._state.mailbox, "validate_status", _validate)
        monkeypatch.setattr(sc_mod, "cache_plan_put_", _wrap_put)
        monkeypatch.setattr(sc_mod, "cache_plan_fetch_", _wrap_fetch)

        # Normal put/fetch: validate_status runs exactly once (no duplicate inside stage_slabs) before planning.
        ids = torch.empty((2,), dtype=torch.int32, device="meta")
        src = {"k": torch.empty((2, 2, 16, 32), dtype=torch.bfloat16, device="meta")}
        cache.put(ids, src)
        assert events == ["validate", "plan_put"]

        events.clear()
        _ = cache.fetch(ids)
        assert events == ["validate", "plan_fetch"]

        # Latched fault: put/fetch (including empty ids) fail BEFORE mutating SlotDirectory.
        fail_validate = True
        for op in (
            lambda: cache.put(ids, src),
            lambda: cache.put(
                torch.empty((0,), dtype=torch.int32, device="meta"),
                {"k": torch.empty((0, 2, 16, 32), dtype=torch.bfloat16, device="meta")},
            ),
            lambda: cache.fetch(ids),
            lambda: cache.fetch(torch.empty((0,), dtype=torch.int32, device="meta")),
        ):
            events.clear()
            with pytest.raises(RuntimeError, match="latched mailbox fault"):
                op()
            assert events == ["validate"]
    finally:
        cache.close()


def test_state_cache_rejects_step_boundary_mutations_during_capture() -> None:
    """`StateCache` rejects `load`/`delete`/`reset`/`unload`/`close` while Graph capture is active."""
    rt = GpuRuntime.create_fake()
    cache = StateCache(
        {"k": ((4, 8), torch.float32)},
        max_entries=16,
        max_active=4,
        device="cpu",
        runtime=rt,
    )
    try:
        cache.load()
        ids = torch.tensor([0, 1], dtype=torch.int32)
        src = {"k": torch.randn((2, 4, 8), dtype=torch.float32)}
        cache.put(ids, src)
        rt._raw.set_fake_capturing(True)
        try:
            for op in (
                lambda: cache.load(max_vram_bytes=None),
                lambda: cache.delete([0]),
                cache.reset,
                cache.unload,
                cache.close,
            ):
                with pytest.raises(RuntimeError, match="CUDA/HIP Graph capture"):
                    op()
            assert cache.is_loaded and not cache.is_closed
        finally:
            rt._raw.set_fake_capturing(False)
        slots = cache.fetch(ids)
        torch.testing.assert_close(cache.views["k"][slots], src["k"])
    finally:
        cache.close()
