"""Tests for attention-agnostic PageCache (CPU, FakeTensorMode, and live GPU Trellis KV)."""

from __future__ import annotations

import pytest
import torch
from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention_decode,
    trellis_kv_storage_specs,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_loader import PageCache, PageStaging, split_vram_budget
from tests._helpers import GPU


# --- Deterministic CPU & FakeTensorMode Tests -------------------------------


def test_page_cache_all_vram_plain_and_trellis_specs_cpu() -> None:
    torch.manual_seed(1)
    # 1. Plain BF16 KV specs
    specs = {
        "k": ((8, 2, 16, 32), torch.bfloat16),
        "v": ((8, 2, 16, 32), torch.bfloat16),
    }
    cache = PageCache(specs, max_active=4, device="cpu")
    assert not cache.is_loaded and not cache.is_offloaded
    assert cache.vram_bytes == 0 and cache.host_bytes == 0
    with pytest.raises(RuntimeError, match="not loaded"):
        cache.fetch(torch.tensor([0], dtype=torch.int32))
    assert cache.load(vram_bytes=None) is cache
    assert cache.is_loaded and not cache.is_offloaded
    assert cache.max_pages == 8 and cache.num_vram_slots == 8
    assert cache.host_bytes == 0
    assert cache.slot_map.tolist() == list(range(8))

    # Staging zero-copy put + sentinel -1 must NOT clobber page 0!
    k0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    v0 = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    cache.put(torch.tensor([0], dtype=torch.int32), {"k": k0, "v": v0})

    staging = cache.allocate_staging(num_pages=2)
    assert isinstance(staging, PageStaging)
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
    cache.reset()
    cache.unload()
    assert not cache.is_loaded and cache.vram_bytes == 0
    with pytest.raises(RuntimeError, match="not loaded"):
        cache.fetch(torch.tensor([0], dtype=torch.int32))
    # PageCache.unload() is reversible: reloading works and context manager unloads on exit.
    with cache.load():
        assert cache.is_loaded and cache.vram_bytes == cache.full_vram_bytes
        assert cache.fetch(torch.tensor([0], dtype=torch.int32)).tolist() == [0]
    assert not cache.is_loaded and cache.vram_bytes == 0

    # 2. Direct trellis_kv_storage_specs compatibility -> zero-copy TrellisKVPagePool.from_tensors!
    t_specs = trellis_kv_storage_specs(num_pages=6, kv_heads=2, head_dim=128, page_tokens=16, key_bpw=4, value_bpw=4)
    with PageCache(t_specs, max_active=2, device="cpu").load() as t_cache:
        pool = TrellisKVPagePool.from_tensors(**t_cache.views, head_dim=128)
        assert pool.num_pages == 6 and pool.page_tokens == 16
    assert not t_cache.is_loaded


def test_page_cache_validation_cpu() -> None:
    specs = trellis_kv_storage_specs(num_pages=32, kv_heads=2, head_dim=128, page_tokens=16)

    with pytest.raises(ValueError, match="at least one field"):
        PageCache({}, device="cpu")
    cpu_cache = PageCache(specs, max_active=4, device="cpu")
    min_b, full_b = cpu_cache.min_vram_bytes, cpu_cache.full_vram_bytes
    with pytest.raises(ValueError, match=f"below minimum required \\({min_b}\\)"):
        cpu_cache.load(vram_bytes=0)
    with pytest.raises(ValueError, match=f"below minimum required \\({min_b}\\)"):
        cpu_cache.load(vram_bytes=1)
    with pytest.raises(ValueError, match="CUDA/ROCm GPU"):
        cpu_cache.load(vram_bytes=min_b)
    # Invalid reload leaves an already-loaded PageCache intact.
    cpu_cache.load()
    with pytest.raises(ValueError, match="below minimum required"):
        cpu_cache.load(vram_bytes=min_b - 1)
    assert cpu_cache.is_loaded and cpu_cache.vram_bytes == full_b
    cpu_cache.unload()

    # Tiny cache where min_vram_bytes == full_vram_bytes reports min_vram_bytes even on CPU,
    # and all-VRAM put() validates admit type consistently with offloaded mode.
    tiny_specs = {"s": ((4,), torch.float32)}
    tiny_c = PageCache(tiny_specs, max_active=4, device="cpu")
    t_min, t_full = tiny_c.min_vram_bytes, tiny_c.full_vram_bytes
    assert t_min == t_full
    with pytest.raises(ValueError, match=f"below minimum required \\({t_min}\\)"):
        tiny_c.load(vram_bytes=t_min - 1)
    tiny_c.load(vram_bytes=None)
    with pytest.raises(TypeError, match="admit"):
        tiny_c.put(torch.tensor([0], dtype=torch.int32), {"s": torch.zeros(1)}, admit=1)  # type: ignore[arg-type]
    tiny_c.unload()


def test_page_cache_fake_cuda_offload_and_reload() -> None:
    specs = trellis_kv_storage_specs(num_pages=32, kv_heads=2, head_dim=128, page_tokens=16)

    with FakeTensorMode():
        probe = PageCache(specs, max_active=4, device="cuda:0")
        min_b, full_b = probe.min_vram_bytes, probe.full_vram_bytes
        assert min_b < full_b
        probe.load(vram_bytes=None)
        assert probe.vram_bytes == full_b

        # Budgeting exactly full_vram_bytes fits all-VRAM without exceeding budget;
        # one byte below forces offloading and still stays within budget (reloading in place!).
        probe.load(vram_bytes=full_b)
        assert not probe.is_offloaded and probe.vram_bytes == full_b

        probe.load(vram_bytes=full_b - 1)
        assert probe.is_offloaded and probe.vram_bytes <= full_b - 1
        probe.unload()

        # split_vram_budget accepts unloaded PageCache instances directly without budget_bounds().
        caches = [PageCache(specs, max_active=4, device="cuda:0") for _ in range(2)]
        budgets = split_vram_budget(caches, vram_bytes=2 * full_b)
        assert budgets == [None, None]
        for c, b in zip(caches, budgets, strict=True):
            c.load(vram_bytes=b)
        assert sum(c.vram_bytes for c in caches) == 2 * full_b
        for c in caches:
            c.unload()

        off = PageCache(specs, max_active=4, device="cuda:0")
        with pytest.raises(ValueError, match="below minimum required"):
            off.load(vram_bytes=64)

        mid = full_b // 2
        off.load(vram_bytes=mid)
        assert off.is_offloaded and off.vram_bytes <= mid
        assert off.host_bytes == 32 * off.record_stride and off.num_vram_slots < 32

        pool = TrellisKVPagePool.from_tensors(**off.views, head_dim=128)
        assert pool.num_pages == off.num_vram_slots
        staging = off.allocate_staging(num_pages=2)
        off.put(torch.tensor([0, 1], dtype=torch.int32, device="cuda:0"), staging)
        slots = off.fetch(torch.tensor([0, 1, -1], dtype=torch.int32, device="cuda:0"))
        assert slots.shape == (3,) and slots.dtype is torch.int32
        off.reset()
        off.unload()


# --- Live GPU (NVIDIA CUDA / AMD ROCm) Hardware Tests -----------------------


def _populate_trellis_pages(
    cache: PageCache,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    head_dim: int,
) -> tuple[TrellisKVPagePool, PageStaging]:
    pool = TrellisKVPagePool.from_tensors(**cache.views, head_dim=head_dim)
    staging = cache.allocate_staging(num_pages=1)
    stage_pool = TrellisKVPagePool.from_tensors(**staging.views, head_dim=head_dim)
    zero_slot = torch.tensor([0], dtype=torch.int32, device=cache.device)
    for pid in range(int(k_all.shape[0])):
        pid_t = torch.tensor([pid], dtype=torch.int32, device=cache.device)
        freeze_trellis_kv_pages_(k_all[pid : pid + 1], v_all[pid : pid + 1], stage_pool, zero_slot)
        cache.put(pid_t, staging)
    return pool, staging


@GPU
def test_gpu_page_cache_offloaded_trellis_kv_with_live_tail_and_graph() -> None:
    """End-to-end PageCache (all-VRAM vs offloaded S3-FIFO) + TrellisKVPagePool + live BF16 tail."""
    device = torch.device("cuda:0")
    torch.manual_seed(101)
    max_pages, page_tokens, kv_heads, q_heads, head_dim = 32, 16, 2, 4, 128
    blocks_per_page = page_tokens // 4  # 4-token micro-blocks

    specs = trellis_kv_storage_specs(
        num_pages=max_pages,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=page_tokens,
        key_bpw=4,
        value_bpw=4,
    )
    ref_cache = PageCache(specs, max_active=4, device=device).load(vram_bytes=None)
    tight_budget = ref_cache.full_vram_bytes // 3
    off_cache = PageCache(specs, max_active=4, device=device).load(vram_bytes=tight_budget)
    assert not ref_cache.is_offloaded and off_cache.is_offloaded
    assert off_cache.num_vram_slots < max_pages and off_cache.vram_bytes <= tight_budget

    k_all = torch.randn((max_pages, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((max_pages, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    tail_k = torch.randn((1, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    tail_v = torch.randn((1, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    tail_len = torch.tensor([7], dtype=torch.int32, device=device)
    q = torch.randn((1, 1, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    num_pages, num_blocks = (
        torch.tensor([max_pages], dtype=torch.int32, device=device),
        torch.tensor([4], dtype=torch.int32, device=device),
    )

    with torch.inference_mode():
        ref_pool, _ = _populate_trellis_pages(ref_cache, k_all, v_all, head_dim)
        off_pool, off_staging = _populate_trellis_pages(off_cache, k_all, v_all, head_dim)
        assert (off_cache.slot_map < 0).any().item()

        def _decode(pool: TrellisKVPagePool, cache: PageCache, block_ids: torch.Tensor) -> torch.Tensor:
            return trellis_attention_decode(
                q,
                pool,
                cache.slot_map.unsqueeze(0),
                num_pages=num_pages,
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
def test_gpu_page_cache_compile_fullgraph() -> None:
    """Verify offloaded PageCache put + fetch traces cleanly under torch.compile(fullgraph=True)."""
    device = torch.device("cuda:0")
    specs = {"k": ((16, 2, 16, 64), torch.bfloat16), "v": ((16, 2, 16, 64), torch.bfloat16)}
    cache = PageCache(specs, max_active=2, device=device)
    cache.load(vram_bytes=cache.full_vram_bytes // 2)
    assert cache.is_offloaded
    staging = cache.allocate_staging(num_pages=1)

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
    cache.unload()
