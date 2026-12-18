"""Tests for attention-agnostic StateCache (CPU, FakeTensorMode, and live GPU Trellis KV)."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention_decode,
    trellis_kv_storage_specs,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_loader import StateCache, StateBuffer
from tests._helpers import GPU


# --- Deterministic CPU & FakeTensorMode Tests -------------------------------


def test_page_cache_all_vram_plain_and_trellis_specs_cpu() -> None:
    torch.manual_seed(1)
    # 1. Plain BF16 KV specs
    specs = {
        "k": ((8, 2, 16, 32), torch.bfloat16),
        "v": ((8, 2, 16, 32), torch.bfloat16),
    }
    cache = StateCache(specs, max_active=4, device="cpu")
    assert not cache.is_loaded and not cache.is_offloaded
    assert cache.vram_bytes == 0 and cache.host_bytes == 0
    with pytest.raises(RuntimeError, match="not loaded"):
        cache.fetch(torch.tensor([0], dtype=torch.int32))
    assert cache.load(vram_bytes=None) is cache
    assert cache.is_loaded and not cache.is_offloaded
    assert cache.max_entries == 8 and cache.num_vram_slots == 8
    assert cache.host_bytes == 0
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

    # 2. Direct trellis_kv_storage_specs compatibility -> zero-copy TrellisKVPagePool.from_tensors!
    t_specs = trellis_kv_storage_specs(num_pages=6, kv_heads=2, head_dim=128, page_tokens=16, key_bpw=4, value_bpw=4)
    with StateCache(t_specs, max_active=2, device="cpu").load() as t_cache:
        pool = TrellisKVPagePool.from_tensors(**t_cache.views, head_dim=128)
        assert pool.num_pages == 6 and pool.page_tokens == 16
    assert not t_cache.is_loaded and t_cache.vram_bytes == 0 and t_cache.host_bytes == 0


def test_page_cache_preserve_discard_reset_and_context_cpu() -> None:
    torch.manual_seed(2)
    specs = {"k": ((8, 2, 16, 32), torch.bfloat16), "v": ((8, 2, 16, 32), torch.bfloat16)}
    cache = StateCache(specs, max_active=4, device="cpu").load()
    k0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    v0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    cache.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    saved_bytes = cache.max_entries * cache.entry_bytes

    # Same-layout load() is a no-op that preserves the live backing allocation and data.
    k_ptr = cache.views["k"].data_ptr()
    cache.load()
    assert cache.views["k"].data_ptr() == k_ptr
    torch.testing.assert_close(cache.views["k"][3], k0[0])

    # unload(preserve=True) saves live pages in pageable CPU RAM and is idempotent.
    cache.unload(preserve=True)
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == saved_bytes
    cache.unload(preserve=True)
    assert cache.host_bytes == saved_bytes
    with pytest.raises(RuntimeError, match="not loaded"):
        cache.fetch(torch.tensor([3], dtype=torch.int32))
    cache.load()
    assert cache.is_loaded and cache.host_bytes == 0
    torch.testing.assert_close(cache.views["k"][3], k0[0])
    torch.testing.assert_close(cache.views["v"][3], v0[0])

    # reset() while unloaded discards saved CPU pages cleanly.
    cache.unload(preserve=True)
    assert cache.host_bytes == saved_bytes
    cache.reset()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == 0

    # Default unload() (preserve=False) from already-unloaded saved state also clears saved CPU RAM.
    cache.load()
    cache.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    cache.unload(preserve=True)
    assert cache.host_bytes == saved_bytes
    cache.unload()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == 0

    # Context manager exits via unload() (preserve=False) and leaves StateCache reusable.
    with cache.load():
        assert cache.is_loaded and cache.vram_bytes == cache.full_vram_bytes
        cache.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == 0
    cache.load()
    assert cache.is_loaded and cache.vram_bytes == cache.full_vram_bytes
    cache.unload()


def test_page_cache_cpu_oom_unload_recovery_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU OOM during unload(preserve=True) keeps live state; default unload() releases it."""
    torch.manual_seed(3)
    specs = {"k": ((8, 2, 16, 32), torch.bfloat16), "v": ((8, 2, 16, 32), torch.bfloat16)}
    cache = StateCache(specs, max_active=4, device="cpu").load()
    k0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    v0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    cache.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    real_empty = torch.empty
    cpu_empty_calls = 0

    def _oom_on_cpu_empty(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal cpu_empty_calls
        if kwargs.get("device") == "cpu":
            cpu_empty_calls += 1
            raise RuntimeError("simulated CPU OOM")
        return real_empty(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "empty", _oom_on_cpu_empty)
    with pytest.raises(RuntimeError, match="simulated CPU OOM"):
        cache.unload(preserve=True)
    assert cpu_empty_calls == 1
    assert cache.is_loaded and cache.vram_bytes == cache.full_vram_bytes
    torch.testing.assert_close(cache.views["k"][3], k0[0])

    cache.unload()
    assert cpu_empty_calls == 1
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == 0
    monkeypatch.undo()

    cache.load()
    assert cache.is_loaded and cache.vram_bytes == cache.full_vram_bytes

    # Failed fresh load() from saved CPU state keeps saved pages intact for a later retry.
    cache.put(torch.tensor([3], dtype=torch.int32), {"k": k0, "v": v0})
    saved_bytes = cache.max_entries * cache.entry_bytes
    cache.unload(preserve=True)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("load OOM")))
    with pytest.raises(RuntimeError, match="load OOM"):
        cache.load()
    monkeypatch.undo()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == saved_bytes
    cache.load()
    torch.testing.assert_close(cache.views["k"][3], k0[0])
    torch.testing.assert_close(cache.views["v"][3], v0[0])
    cache.unload()


def test_page_cache_validation_cpu() -> None:
    specs = trellis_kv_storage_specs(num_pages=32, kv_heads=2, head_dim=128, page_tokens=16)

    with pytest.raises(ValueError, match="at least one field"):
        StateCache({}, device="cpu")
    with pytest.raises(ValueError, match="non-empty str"):
        StateCache({"": ((4, 2), torch.float32)}, device="cpu")
    with pytest.raises(TypeError, match=r"torch\.dtype"):
        StateCache({"k": ((4, 2), "float32")}, device="cpu")  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="leading max_entries"):
        StateCache({"k": ((), torch.float32)}, device="cpu")
    with pytest.raises(ValueError, match="expected max_entries"):
        StateCache({"k": ((4, 2), torch.float32), "v": ((8, 2), torch.float32)}, device="cpu")
    cpu_cache = StateCache(specs, max_active=4, device="cpu")
    min_b, full_b = cpu_cache.min_vram_bytes, cpu_cache.full_vram_bytes
    with pytest.raises(ValueError, match=f"below minimum required \\({min_b}\\)"):
        cpu_cache.load(vram_bytes=0)
    with pytest.raises(ValueError, match=f"below minimum required \\({min_b}\\)"):
        cpu_cache.load(vram_bytes=1)
    with pytest.raises(ValueError, match="CUDA/ROCm GPU"):
        cpu_cache.load(vram_bytes=min_b)
    # preserve must be a bool even when unloaded.
    with pytest.raises(TypeError, match="preserve"):
        cpu_cache.unload(preserve=0)  # type: ignore[arg-type]
    # Invalid reload leaves an already-loaded StateCache intact.
    cpu_cache.load()
    with pytest.raises(ValueError, match="below minimum required"):
        cpu_cache.load(vram_bytes=min_b - 1)
    assert cpu_cache.is_loaded and cpu_cache.vram_bytes == full_b
    with pytest.raises(TypeError, match="preserve"):
        cpu_cache.unload(preserve=1)  # type: ignore[arg-type]
    assert cpu_cache.is_loaded
    cpu_cache.unload()

    # Tiny cache where min_vram_bytes == full_vram_bytes reports min_vram_bytes even on CPU,
    # and all-VRAM put() validates admit type consistently with offloaded mode.
    tiny_specs = {"s": ((4,), torch.float32)}
    tiny_c = StateCache(tiny_specs, max_active=4, device="cpu")
    t_min, t_full = tiny_c.min_vram_bytes, tiny_c.full_vram_bytes
    assert t_min == t_full
    with pytest.raises(ValueError, match=f"below minimum required \\({t_min}\\)"):
        tiny_c.load(vram_bytes=t_min - 1)
    tiny_c.load(vram_bytes=None)
    with pytest.raises(TypeError, match="admit"):
        tiny_c.put(torch.tensor([0], dtype=torch.int32), {"s": torch.zeros(1)}, admit=1)  # type: ignore[arg-type]
    tiny_c.unload()


def test_page_cache_fake_cuda_offload_and_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    specs = trellis_kv_storage_specs(num_pages=32, kv_heads=2, head_dim=128, page_tokens=16)

    with FakeTensorMode():
        probe = StateCache(specs, max_active=4, device="cuda:0")
        min_b, full_b = probe.min_vram_bytes, probe.full_vram_bytes
        assert min_b < full_b
        probe.load(vram_bytes=None)
        assert probe.vram_bytes == full_b

        # Budgeting exactly full_vram_bytes fits all-VRAM (no-op);
        # one byte below forces offloading and stays within budget (reloading in place!).
        full_view = next(iter(probe.views.values()))
        probe.load(vram_bytes=full_b)
        assert not probe.is_offloaded and probe.vram_bytes == full_b
        assert next(iter(probe.views.values())) is full_view

        probe.load(vram_bytes=full_b - 1)
        assert probe.is_offloaded and probe.vram_bytes <= full_b - 1
        off_slots_hi = probe.num_vram_slots
        off_view_hi = next(iter(probe.views.values()))

        # Same-budget offloaded reload is a no-op; resizing to a different offloaded budget
        # reuses the existing pinned host slab with zero new host allocations.
        probe.load(vram_bytes=full_b - 1)
        assert next(iter(probe.views.values())) is off_view_hi

        real_empty = torch.empty
        host_allocs = 0

        def _count_host_empty(*args: object, **kwargs: object) -> torch.Tensor:
            nonlocal host_allocs
            if kwargs.get("pin_memory") or kwargs.get("device") == "cpu":
                host_allocs += 1
            return real_empty(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(torch, "empty", _count_host_empty)
        probe.load(vram_bytes=min_b)
        assert host_allocs == 0
        assert probe.is_offloaded and probe.num_vram_slots < off_slots_hi and probe.vram_bytes <= min_b
        probe.load(vram_bytes=None)
        assert host_allocs == 0
        assert not probe.is_offloaded and probe.vram_bytes == full_b
        monkeypatch.undo()

        probe.unload()
        assert not probe.is_loaded and probe.vram_bytes == 0 and probe.host_bytes == 0

        off = StateCache(specs, max_active=4, device="cuda:0")
        with pytest.raises(ValueError, match="below minimum required"):
            off.load(vram_bytes=64)

        mid = full_b // 2
        off.load(vram_bytes=mid)
        assert off.is_offloaded and off.vram_bytes <= mid
        assert off.host_bytes == 32 * off.entry_bytes and off.num_vram_slots < 32

        pool = TrellisKVPagePool.from_tensors(**off.views, head_dim=128)
        assert pool.num_pages == off.num_vram_slots
        staging = off.allocate_buffer(num_entries=2)
        off.put(torch.tensor([0, 1], dtype=torch.int32, device="cuda:0"), staging)
        slots = off.fetch(torch.tensor([0, 1, -1], dtype=torch.int32, device="cuda:0"))
        assert slots.shape == (3,) and slots.dtype is torch.int32
        off.reset()
        off.unload()


def test_page_cache_meta_resize_and_unload() -> None:
    specs = trellis_kv_storage_specs(num_pages=32, kv_heads=2, head_dim=128, page_tokens=16)
    meta_cache = StateCache(specs, max_active=4, device="meta")
    meta_cache.load(vram_bytes=None)
    assert meta_cache.is_loaded and not meta_cache.is_offloaded
    meta_cache.load(vram_bytes=meta_cache.full_vram_bytes // 2)
    assert meta_cache.is_offloaded
    meta_cache.load(vram_bytes=meta_cache.min_vram_bytes)
    assert meta_cache.is_offloaded
    meta_cache.unload(preserve=True)
    assert not meta_cache.is_loaded and meta_cache.vram_bytes == 0 and meta_cache.host_bytes == 0
    meta_cache.unload()
    meta_cache.load(vram_bytes=None)
    assert meta_cache.is_loaded and not meta_cache.is_offloaded
    meta_cache.unload()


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
def test_gpu_page_cache_offloaded_trellis_kv_with_live_tail_and_graph() -> None:
    """End-to-end StateCache (all-VRAM vs offloaded S3-FIFO) + TrellisKVPagePool + live BF16 tail."""
    device = torch.device("cuda:0")
    torch.manual_seed(101)
    max_entries, page_tokens, kv_heads, q_heads, head_dim = 32, 16, 2, 4, 128
    blocks_per_page = page_tokens // 4  # 4-token micro-blocks

    specs = trellis_kv_storage_specs(
        num_pages=max_entries,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=page_tokens,
        key_bpw=4,
        value_bpw=4,
    )
    ref_cache = StateCache(specs, max_active=4, device=device).load(vram_bytes=None)
    tight_budget = ref_cache.full_vram_bytes // 3
    off_cache = StateCache(specs, max_active=4, device=device).load(vram_bytes=tight_budget)
    assert not ref_cache.is_offloaded and off_cache.is_offloaded
    assert off_cache.num_vram_slots < max_entries and off_cache.vram_bytes <= tight_budget

    k_all = torch.randn((max_entries, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((max_entries, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    tail_k = torch.randn((1, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    tail_v = torch.randn((1, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    tail_len = torch.tensor([7], dtype=torch.int32, device=device)
    q = torch.randn((1, 1, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    num_entries, num_blocks = (
        torch.tensor([max_entries], dtype=torch.int32, device=device),
        torch.tensor([4], dtype=torch.int32, device=device),
    )

    with torch.inference_mode():
        ref_pool, _ = _populate_trellis_pages(ref_cache, k_all, v_all, head_dim)
        off_pool, off_staging = _populate_trellis_pages(off_cache, k_all, v_all, head_dim)
        assert (off_cache.slot_map < 0).any().item()

        def _decode(pool: TrellisKVPagePool, cache: StateCache, block_ids: torch.Tensor) -> torch.Tensor:
            return trellis_attention_decode(
                q,
                pool,
                cache.slot_map.unsqueeze(0),
                num_pages=num_entries,
                block_indices=block_ids,
                num_blocks=num_blocks,
                tail_key=tail_k,
                tail_value=tail_v,
                tail_len=tail_len,
            )

        for chosen_pages in ([0, 2, 30, 31], [1, 5, 14, 29], [0, 1, 2, 3]):
            page_ids = torch.tensor(chosen_pages, dtype=torch.int32, device=device)
            block_ids = torch.tensor(
                [[p * blocks_per_page + (i % blocks_per_page) for i, p in enumerate(chosen_pages)]],
                dtype=torch.int32,
                device=device,
            )
            ref_cache.fetch(page_ids)
            off_cache.fetch(page_ids)
            assert torch.equal(_decode(off_pool, off_cache, block_ids), _decode(ref_pool, ref_cache, block_ids))

        put_id_buf = torch.tensor([-1], dtype=torch.int32, device=device)
        fetch_pages_buf = torch.tensor([0, 3, 17, 31], dtype=torch.int32, device=device)
        block_ids_buf = (fetch_pages_buf * blocks_per_page).unsqueeze(0).contiguous()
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
            block_ids_buf.copy_((fetch_pages_buf * blocks_per_page).unsqueeze(0))
            g.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(out_buf, _decode(ref_pool, ref_cache, block_ids_buf))

        off_cache.reset()
        assert (off_cache.slot_map == -1).all().item()

    ref_cache.unload()
    off_cache.unload()


@GPU
def test_gpu_page_cache_preserve_across_vram_and_offload_modes() -> None:
    """Verify unload(preserve=True/False) and load() restore across all VRAM/offload transitions."""
    device = torch.device("cuda:0")
    torch.manual_seed(202)
    max_entries, page_tokens, kv_heads, q_heads, head_dim = 24, 16, 2, 4, 128
    specs = trellis_kv_storage_specs(
        num_pages=max_entries,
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
    num_entries = torch.tensor([max_entries], dtype=torch.int32, device=device)
    num_blocks = torch.tensor([4], dtype=torch.int32, device=device)
    chosen = [0, 7, 15, 23]
    page_ids = torch.tensor(chosen, dtype=torch.int32, device=device)
    block_ids = torch.tensor([[p * (page_tokens // 4) for p in chosen]], dtype=torch.int32, device=device)

    def _run_decode(cache: StateCache) -> torch.Tensor:
        with torch.inference_mode():
            pool = TrellisKVPagePool.from_tensors(**cache.views, head_dim=head_dim)
            cache.fetch(page_ids)
            return trellis_attention_decode(
                q,
                pool,
                cache.slot_map.unsqueeze(0),
                num_pages=num_entries,
                block_indices=block_ids,
                num_blocks=num_blocks,
                tail_key=tail_k,
                tail_value=tail_v,
                tail_len=tail_len,
            )

    with StateCache(specs, max_active=4, device=device).load(vram_bytes=None) as ref_cache:
        tight = ref_cache.full_vram_bytes // 3
        with torch.inference_mode():
            _populate_trellis_pages(ref_cache, k_all, v_all, head_dim)
        expected = _run_decode(ref_cache)

        cache = StateCache(specs, max_active=4, device=device).load(vram_bytes=None)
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
            assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == saved_bytes
            cache.load(vram_bytes=budget)
            assert cache.is_offloaded is expect_offload
            assert cache.host_bytes == (saved_bytes if expect_offload else 0)
            if budget is not None:
                assert cache.vram_bytes <= budget
            assert torch.equal(_run_decode(cache), expected)
        cache.unload()


def _make_gpu_kv_cache(device: torch.device, seed: int) -> tuple[StateCache, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    specs = {"k": ((24, 2, 16, 64), torch.bfloat16), "v": ((24, 2, 16, 64), torch.bfloat16)}
    k_all = torch.randn((24, 2, 16, 64), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((24, 2, 16, 64), dtype=torch.bfloat16, device=device)
    cache = StateCache(specs, max_active=4, device=device).load(vram_bytes=None)
    cache.put(torch.arange(24, dtype=torch.int32, device=device), {"k": k_all, "v": v_all})
    return cache, k_all, v_all


def _assert_gpu_pages(cache: StateCache, k_all: torch.Tensor, v_all: torch.Tensor) -> None:
    probe_ids = torch.tensor([0, 7, 15, 23], dtype=torch.int32, device=cache.device)
    slots = cache.fetch(probe_ids).to(torch.int64)
    idx = probe_ids.to(torch.int64)
    torch.testing.assert_close(cache.views["k"].index_select(0, slots), k_all.index_select(0, idx))
    torch.testing.assert_close(cache.views["v"].index_select(0, slots), v_all.index_select(0, idx))


@GPU
def test_gpu_page_cache_live_resize_zero_bounce_and_discard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero-bounce live resize and zero-alloc unload(preserve=False) on live GPU."""
    device = torch.device("cuda:0")
    cache, k_all, v_all = _make_gpu_kv_cache(device, seed=203)
    tight = cache.full_vram_bytes // 3
    saved_bytes = cache.max_entries * cache.entry_bytes
    real_empty = torch.empty
    pageable_allocs = pinned_allocs = 0

    def _track_host_empty(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal pageable_allocs, pinned_allocs
        if kwargs.get("pin_memory"):
            pinned_allocs += 1
        elif kwargs.get("device") == "cpu":
            pageable_allocs += 1
        return real_empty(*args, **kwargs)  # type: ignore[arg-type]

    # all-VRAM -> offloaded (1 pinned alloc, 0 pageable), then offloaded <-> offloaded -> all-VRAM
    # (0 host allocs), including under torch.inference_mode().
    monkeypatch.setattr(torch, "empty", _track_host_empty)
    with torch.inference_mode():
        cache.load(vram_bytes=tight)
        assert cache.is_offloaded and pinned_allocs == 1 and pageable_allocs == 0
        _assert_gpu_pages(cache, k_all, v_all)
        for budget, expect_offload in ((cache.min_vram_bytes, True), (tight, True), (None, False)):
            cache.load(vram_bytes=budget)
            assert cache.is_offloaded is expect_offload and pinned_allocs == 1 and pageable_allocs == 0
            _assert_gpu_pages(cache, k_all, v_all)

    # Default unload() (preserve=False) from loaded (offloaded) and saved states does zero host allocations.
    cache.load(vram_bytes=tight)
    pageable_allocs = pinned_allocs = 0
    cache.unload()
    assert pageable_allocs == 0 and pinned_allocs == 0
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == 0
    monkeypatch.undo()

    cache.load(vram_bytes=None)
    cache.unload(preserve=True)
    assert cache.host_bytes == saved_bytes
    pageable_allocs = pinned_allocs = 0
    monkeypatch.setattr(torch, "empty", _track_host_empty)
    cache.unload(preserve=False)
    assert pageable_allocs == 0 and pinned_allocs == 0
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == 0


@GPU
def test_gpu_page_cache_live_resize_oom_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify live-resize OOM keeps all-VRAM intact or falls back to pageable CPU RAM cleanly."""
    device = torch.device("cuda:0")
    cache, k_all, v_all = _make_gpu_kv_cache(device, seed=204)
    tight = cache.full_vram_bytes // 3
    saved_bytes = cache.max_entries * cache.entry_bytes
    real_empty = torch.empty

    def _oom_empty(fail_pinned: bool = False, fail_gpu: bool = False, fail_cpu: bool = False):
        def _wrapped(*args: object, **kwargs: object) -> torch.Tensor:
            if fail_pinned and kwargs.get("pin_memory"):
                raise RuntimeError("pinned OOM")
            if fail_gpu and kwargs.get("device") == device:
                raise RuntimeError("VRAM OOM")
            if fail_cpu and kwargs.get("device") == "cpu":
                raise RuntimeError("secondary CPU OOM")
            return real_empty(*args, **kwargs)  # type: ignore[arg-type]

        return _wrapped

    # Pinned OOM during all-VRAM -> offloaded leaves the all-VRAM cache intact.
    monkeypatch.setattr(torch, "empty", _oom_empty(fail_pinned=True))
    with pytest.raises(RuntimeError, match="pinned OOM"):
        cache.load(vram_bytes=tight)
    monkeypatch.undo()
    assert cache.is_loaded and not cache.is_offloaded and cache.vram_bytes == cache.full_vram_bytes
    _assert_gpu_pages(cache, k_all, v_all)

    # VRAM OOM during offloaded -> all-VRAM and offloaded -> offloaded preserves pages in pageable
    # CPU RAM and drops the old pinned host slab even while exc_info holds the exception traceback.
    pinned_refs: list[weakref.ref[torch.Tensor]] = []

    def _capture_pinned(*args: object, **kwargs: object) -> torch.Tensor:
        out = real_empty(*args, **kwargs)  # type: ignore[arg-type]
        if kwargs.get("pin_memory"):
            pinned_refs.append(weakref.ref(out))
        return out

    monkeypatch.setattr(torch, "empty", _capture_pinned)
    cache.load(vram_bytes=tight)
    assert len(pinned_refs) == 1 and pinned_refs[0]() is not None
    monkeypatch.setattr(torch, "empty", _oom_empty(fail_gpu=True))
    with pytest.raises(RuntimeError, match="VRAM OOM") as exc_info:
        cache.load(vram_bytes=None)
    monkeypatch.undo()
    gc.collect()
    assert exc_info.value is not None and pinned_refs[0]() is None
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == saved_bytes
    cache.load(vram_bytes=tight)
    _assert_gpu_pages(cache, k_all, v_all)

    monkeypatch.setattr(torch, "empty", _oom_empty(fail_gpu=True))
    with pytest.raises(RuntimeError, match="VRAM OOM"):
        cache.load(vram_bytes=cache.min_vram_bytes)
    monkeypatch.undo()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == saved_bytes
    cache.load(vram_bytes=tight)
    _assert_gpu_pages(cache, k_all, v_all)

    # Secondary CPU OOM during that fallback does not mask the original VRAM OOM.
    monkeypatch.setattr(torch, "empty", _oom_empty(fail_gpu=True, fail_cpu=True))
    with pytest.raises(RuntimeError, match="VRAM OOM"):
        cache.load(vram_bytes=None)
    monkeypatch.undo()
    assert not cache.is_loaded and cache.vram_bytes == 0 and cache.host_bytes == 0


@GPU
def test_gpu_page_cache_compile_fullgraph() -> None:
    """Verify offloaded StateCache put + fetch traces cleanly under torch.compile(fullgraph=True)."""
    device = torch.device("cuda:0")
    specs = {"k": ((16, 2, 16, 64), torch.bfloat16), "v": ((16, 2, 16, 64), torch.bfloat16)}
    cache = StateCache(specs, max_active=2, device=device)
    cache.load(vram_bytes=cache.full_vram_bytes // 2)
    assert cache.is_offloaded
    staging = cache.allocate_buffer(num_entries=1)

    @torch.compile(fullgraph=True)
    def _step(pid: torch.Tensor, fetch_ids: torch.Tensor) -> torch.Tensor:
        cache.put(pid, staging)
        slots = cache.fetch(fetch_ids)
        # Reading typed bfloat16 views derived inside the same compiled graph after uint8 mutation.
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
    # Pages written inside compiled fullgraph step survive unload(preserve=True) -> load()!
    cache.unload(preserve=True)
    assert cache.vram_bytes == 0 and cache.host_bytes == cache.max_entries * cache.entry_bytes
    cache.load(vram_bytes=None)
    torch.testing.assert_close(
        cache.views["k"][5],
        torch.full((2, 16, 64), 6.0, dtype=torch.bfloat16, device=device),
    )
    cache.unload()


@GPU
def test_gpu_page_cache_cuda_graph_replay_and_admit_false_survive_unload() -> None:
    """Pages written only via CUDAGraph.replay() after reset() or put(admit=False) survive unload(preserve=True)."""
    device = torch.device("cuda:0")
    specs = {"k": ((16, 2, 16, 64), torch.bfloat16), "v": ((16, 2, 16, 64), torch.bfloat16)}
    cache = StateCache(specs, max_active=2, device=device)
    cache.load(vram_bytes=cache.full_vram_bytes // 2)
    assert cache.is_offloaded
    saved_bytes = cache.max_entries * cache.entry_bytes
    staging = cache.allocate_buffer(num_entries=1)
    put_id = torch.tensor([0], dtype=torch.int32, device=device)

    with torch.inference_mode():
        # Capture a CUDA graph that writes a page via put(..., admit=False) (host write-through only).
        staging.views["k"].fill_(3.0)
        staging.views["v"].fill_(-3.0)
        cache.put(put_id, staging, admit=False)
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cache.put(put_id, staging, admit=False)

        # Reset clears dirty state, then replay writes page 5 without re-entering Python put()!
        cache.reset()
        put_id.fill_(5)
        staging.views["k"].fill_(7.5)
        staging.views["v"].fill_(-7.5)
        g.replay()
        torch.cuda.synchronize(device)

    cache.unload(preserve=True)
    assert cache.vram_bytes == 0 and cache.host_bytes == saved_bytes
    cache.load(vram_bytes=None)
    torch.testing.assert_close(
        cache.views["k"][5],
        torch.full((2, 16, 64), 7.5, dtype=torch.bfloat16, device=device),
    )
    torch.testing.assert_close(
        cache.views["v"][5],
        torch.full((2, 16, 64), -7.5, dtype=torch.bfloat16, device=device),
    )
    cache.unload()
